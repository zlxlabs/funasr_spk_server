"""FunASR 推理三联加速补丁 (Card B2).

包含两类可独立离线测试的纯优化实现与可重入的猴子补丁管理:
1. CTTransformer 标点推理加速:
   - ``torch.inference_mode()`` + 每批单次 ``.detach().cpu().tolist()`` 消除逐 token GPU→CPU 同步
   - ``expand_jieba_word_punc_ids`` 以 O(N) 线性展开取代倒序 ``list.insert``
   - 运行时可配 ``punc_split_size`` (默认 20, 调大至 100 可显著降标点耗时)
2. AutoModel.inference_with_vad 说话人嵌入跨段分批提取:
   - 在 ASR 批循环中收集各 VAD 段的 ``sv_chunk`` 切片, ASR 完成后统一按
     ``spk_batch_size`` 分批调用 ``self.spk_model`` 并按段切分回写 ``spk_embedding``
   - 剥离 ``cfg["batch_size"]`` 避免覆盖分批大小; ``spk_batch_size <= 0`` 时直接委托原实现
"""
from __future__ import annotations

import copy
import inspect
import logging
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import torch
from loguru import logger


# 运行时补丁配置与原始方法句柄 (由 apply_funasr_perf_patches / reset_funasr_perf_patches 维护)
_patch_state: Dict[str, Any] = {
    "punc_split_size": 20,
    "spk_batch_size": 256,
    "ct_cls": None,
    "orig_ct_inference": None,
    "patched_ct_inference": None,
    "am_cls": None,
    "orig_inference_with_vad": None,
    "patched_inference_with_vad": None,
}


def expand_jieba_word_punc_ids(tokens: list[str], punc_ids: list[int]) -> list[int]:
    """O(N) 线性展开 jieba 词级标点 ID，与上游倒序 ``list.insert(..., 1)`` 100% 等价。"""
    expanded: list[int] = []
    for token, pid in zip(tokens, punc_ids):
        if token and "\u0e00" <= token[0] <= "\u9fa5" and len(token) > 1:
            expanded.extend([1] * (len(token) - 1))
        expanded.append(pid)
    if len(punc_ids) > len(tokens):
        expanded.extend(punc_ids[len(tokens) :])
    return expanded


def _accepts_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    """检查函数签名是否显式接受指定关键字参数或 **kwargs。"""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD or param.name == kwarg_name:
            return True
    return False


def _default_to_device(data: Dict[str, Any], device: Any) -> Dict[str, Any]:
    """测试/回退用设备搬运函数，将 Tensor 移至目标设备。"""
    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in data.items()
    }


def _resolve_ct_helpers(
    load_fn: Optional[Callable[..., Any]],
    split_words_fn: Optional[Callable[..., Any]],
    split_mini_fn: Optional[Callable[..., Any]],
    to_device_fn: Optional[Callable[..., Any]],
):
    """解析 CTTransformer 辅助函数，显式传入优先，否则延迟导入 funasr 上游实现。"""
    if load_fn is None:
        from funasr.utils.load_utils import load_audio_text_image_video

        load_fn = load_audio_text_image_video
    if split_words_fn is None:
        from funasr.models.ct_transformer.utils import split_words

        split_words_fn = split_words
    if split_mini_fn is None:
        from funasr.models.ct_transformer.utils import split_to_mini_sentence

        split_mini_fn = split_to_mini_sentence
    if to_device_fn is None:
        try:
            from funasr.train_utils.device_funcs import to_device

            to_device_fn = to_device
        except ImportError:
            to_device_fn = _default_to_device
    return load_fn, split_words_fn, split_mini_fn, to_device_fn


def _load_text_input(load_fn: Callable[..., Any], data_in: Any, kwargs: Dict[str, Any]) -> str:
    """兼容 funasr load_audio_text_image_video 与测试桩的文本加载。"""
    item = data_in[0]
    # funasr 1.2.7 load_audio_text_image_video 对单元素列表仅递归回单条输入，
    # 直接传 data_in[0] 与上游语义 100% 等价且消除调用歧义与多余递归。
    if _accepts_kwarg(load_fn, "data_type"):
        loaded = load_fn(item, data_type=kwargs.get("kwargs", "text"))
    else:
        loaded = load_fn(item)
    if isinstance(loaded, (list, tuple)):
        return loaded[0] if loaded else ""
    return loaded


def _format_mini_sentence_with_punc(
    mini_sentence: list[str],
    punc_ids: list[int],
    punc_list: list[str],
) -> str:
    """基于纯 Python punc_ids 格式化英文大小写、空格与中英标点映射，零 GPU 同步。"""
    words_with_punc: list[str] = []
    local_words = list(mini_sentence)
    for idx in range(len(local_words)):
        word = local_words[idx]
        is_ascii = bool(word) and len(word[0].encode()) == 1
        if (
            idx == 0
            or punc_list[punc_ids[idx - 1]] == "。"
            or punc_list[punc_ids[idx - 1]] == "？"
        ) and is_ascii:
            word = word.capitalize()
        if idx == 0 and is_ascii:
            word = " " + word
        if idx > 0 and is_ascii and local_words[idx - 1] and len(local_words[idx - 1][0].encode()) == 1:
            word = " " + word
        local_words[idx] = word
        words_with_punc.append(word)

        punc_res = punc_list[punc_ids[idx]]
        if punc_res != "_":
            if word and len(word[0].encode()) == 1:
                if punc_res == "，":
                    punc_res = ","
                elif punc_res == "。":
                    punc_res = "."
                elif punc_res == "？":
                    punc_res = "?"
            words_with_punc.append(punc_res)
    return "".join(words_with_punc)


def _complete_sentence_end(new_mini_sentence: str, punc_ids: list[int]) -> str:
    """对齐 funasr 1.2.7 末尾句号补全全部 4 条分支。"""
    if not new_mini_sentence:
        return new_mini_sentence
    last_char = new_mini_sentence[-1]
    if last_char == "，" or last_char == "、":
        return new_mini_sentence[:-1] + "。"
    if last_char == ",":
        return new_mini_sentence[:-1] + "."
    if last_char != "。" and last_char != "？" and len(last_char.encode()) != 1:
        if punc_ids:
            punc_ids[-1] = 2
        return new_mini_sentence + "。"
    if last_char != "." and last_char != "?" and len(last_char.encode()) == 1:
        if punc_ids:
            punc_ids[-1] = 2
        return new_mini_sentence + "."
    return new_mini_sentence


def fast_ct_transformer_inference(
    self,
    data_in,
    data_lengths=None,
    key=None,
    tokenizer=None,
    frontend=None,
    *,
    default_split_size=20,
    load_fn=None,
    split_words_fn=None,
    split_mini_fn=None,
    to_device_fn=None,
    **kwargs,
):
    """加速版 CTTransformer.inference：去逐 token 同步 + inference_mode + O(N) jieba 展开。"""
    assert len(data_in) == 1
    key_val = key[0] if key else ""
    if not data_in[0] or (isinstance(data_in[0], str) and not data_in[0].strip()):
        return [{"key": key_val, "text": "", "punc_array": torch.tensor([], dtype=torch.long)}], {}

    load_fn, split_words_fn, split_mini_fn, to_device_fn = _resolve_ct_helpers(
        load_fn, split_words_fn, split_mini_fn, to_device_fn
    )
    text = _load_text_input(load_fn, data_in, kwargs)
    split_size = kwargs.get("split_size", default_split_size)
    jieba_dict = getattr(self, "jieba_usr_dict", None)

    if _accepts_kwarg(split_words_fn, "jieba_usr_dict"):
        tokens = split_words_fn(text, jieba_usr_dict=jieba_dict)
    else:
        tokens = split_words_fn(text)
    tok = tokenizer if tokenizer is not None else getattr(self, "tokenizer", None)
    tokens_int = tok.encode(tokens)

    mini_sentences = split_mini_fn(tokens, split_size)
    mini_sentences_id = split_mini_fn(tokens_int, split_size)
    assert len(mini_sentences) == len(mini_sentences_id)

    if not mini_sentences:
        return [{"key": key_val, "text": "", "punc_array": torch.tensor([], dtype=torch.long)}], {}

    cache_sent: list[str] = []
    cache_sent_id = np.array([], dtype="int32")
    new_mini_sentence = ""
    new_mini_sentence_out = ""
    cache_pop_trigger_limit = 200
    all_punc_ids: list[int] = []
    device = kwargs.get("device", "cpu")
    sentence_end_id = getattr(self, "sentence_end_id", 2)

    for mini_sentence_i in range(len(mini_sentences)):
        mini_sentence = cache_sent + list(mini_sentences[mini_sentence_i])
        mini_sentence_id = np.concatenate((cache_sent_id, mini_sentences_id[mini_sentence_i]), axis=0)
        data = {
            "text": torch.unsqueeze(torch.from_numpy(mini_sentence_id), 0),
            "text_lengths": torch.from_numpy(np.array([len(mini_sentence_id)], dtype="int32")),
        }
        data = to_device_fn(data, device)

        with torch.inference_mode():
            punc_out = self.punc_forward(**data)
            y = punc_out[0] if isinstance(punc_out, tuple) else punc_out
            _, indices = y.view(-1, y.shape[-1]).topk(1, dim=1)
            punctuations = torch.squeeze(indices, dim=1)
            # 每批仅执行一次设备到 CPU 批量同步，后续全部走纯 Python list[int]
            punc_ids: list[int] = punctuations.detach().cpu().tolist()

        if len(punc_ids) != len(mini_sentence):
            raise AssertionError(
                f"punc_ids length {len(punc_ids)} != mini_sentence length {len(mini_sentence)}"
            )

        if mini_sentence_i < len(mini_sentences) - 1:
            sentence_end = -1
            last_comma_index = -1
            for i in range(len(punc_ids) - 2, 1, -1):
                punc_tok = self.punc_list[punc_ids[i]]
                if punc_tok == "。" or punc_tok == "？":
                    sentence_end = i
                    break
                if last_comma_index < 0 and punc_tok == "，":
                    last_comma_index = i

            if (
                sentence_end < 0
                and len(mini_sentence) > cache_pop_trigger_limit
                and last_comma_index >= 0
            ):
                sentence_end = last_comma_index
                punc_ids[sentence_end] = sentence_end_id

            cache_sent = mini_sentence[sentence_end + 1 :]
            cache_sent_id = mini_sentence_id[sentence_end + 1 :]
            mini_sentence = mini_sentence[0 : sentence_end + 1]
            punc_ids = punc_ids[0 : sentence_end + 1]

        new_mini_sentence += _format_mini_sentence_with_punc(
            mini_sentence, punc_ids, self.punc_list
        )
        new_mini_sentence_out = new_mini_sentence
        if mini_sentence_i == len(mini_sentences) - 1:
            new_mini_sentence_out = _complete_sentence_end(new_mini_sentence, punc_ids)

        all_punc_ids.extend(punc_ids)

    if jieba_dict is not None:
        all_punc_ids = expand_jieba_word_punc_ids(tokens, all_punc_ids)

    punc_array = torch.tensor(all_punc_ids, dtype=torch.long)
    return [{"key": key_val, "text": new_mini_sentence_out, "punc_array": punc_array}], {}


def extract_batched_speaker_embeddings(
    auto_model,
    pending_chunks_per_vad: list[list[Any]],
    spk_batch_size: int,
    base_kwargs: Dict[str, Any],
    cfg: Dict[str, Any],
) -> list[Optional[torch.Tensor]]:
    """将多个 VAD 段的 sv_chunk 切片展平并按 spk_batch_size 批量提取说话人嵌入。"""
    flat_chunks: list[Any] = []
    chunk_counts: list[int] = []
    for chunks in pending_chunks_per_vad:
        if not chunks:
            chunk_counts.append(0)
        else:
            chunk_list = list(chunks)
            chunk_counts.append(len(chunk_list))
            flat_chunks.extend(chunk_list)

    if not flat_chunks:
        return [None] * len(pending_chunks_per_vad)

    # 剥离 cfg["batch_size"]，防止 AutoModel.inference 内部 deep_update 用 ASR 大 batch_size 覆盖分批大小
    spk_cfg = {k: v for k, v in cfg.items() if k != "batch_size"}
    step = max(int(spk_batch_size), 1)
    collected: list[torch.Tensor] = []

    with torch.inference_mode():
        for start in range(0, len(flat_chunks), step):
            batch_chunks = flat_chunks[start : start + step]
            spk_kwargs = dict(base_kwargs)
            spk_kwargs["batch_size"] = len(batch_chunks)
            spk_res = auto_model.inference(
                batch_chunks,
                input_len=None,
                model=auto_model.spk_model,
                kwargs=spk_kwargs,
                **spk_cfg,
            )
            items = [spk_res] if isinstance(spk_res, dict) else list(spk_res)
            for item in items:
                emb = item["spk_embedding"]
                if not isinstance(emb, torch.Tensor):
                    emb = torch.as_tensor(emb)
                emb = emb.detach().cpu()
                if emb.dim() == 1:
                    emb = emb.unsqueeze(0)
                collected.append(emb)

    all_embeddings = torch.cat(collected, dim=0)
    if all_embeddings.shape[0] != len(flat_chunks):
        raise ValueError(
            f"spk_embedding count mismatch: got {all_embeddings.shape[0]}, expected {len(flat_chunks)}"
        )

    per_vad: list[Optional[torch.Tensor]] = []
    offset = 0
    for count in chunk_counts:
        if count == 0:
            per_vad.append(None)
        else:
            per_vad.append(all_embeddings[offset : offset + count])
            offset += count
    return per_vad


def _batched_inference_with_vad(self, input, input_len=None, **cfg):
    """funasr 1.2.7 AutoModel.inference_with_vad 的批量说话人嵌入提取版本。"""
    spk_batch_size = int(_patch_state["spk_batch_size"])
    orig_fn = _patch_state["orig_inference_with_vad"]
    if spk_batch_size <= 0 or getattr(self, "spk_model", None) is None:
        return orig_fn(self, input, input_len=input_len, **cfg)

    import funasr.auto.auto_model as am_mod

    deep_update = am_mod.deep_update
    merge_vad = am_mod.merge_vad
    prepare_data_iterator = am_mod.prepare_data_iterator
    load_audio_text_image_video = am_mod.load_audio_text_image_video
    slice_padding_audio_samples = am_mod.slice_padding_audio_samples
    sv_chunk = am_mod.sv_chunk
    postprocess = am_mod.postprocess
    distribute_spk = am_mod.distribute_spk
    timestamp_sentence = am_mod.timestamp_sentence
    timestamp_sentence_en = am_mod.timestamp_sentence_en

    kwargs = self.kwargs
    deep_update(self.vad_kwargs, cfg)
    res = self.inference(
        input, input_len=input_len, model=self.vad_model, kwargs=self.vad_kwargs, **cfg
    )

    if cfg.get("merge_vad", False):
        for i in range(len(res)):
            res[i]["value"] = merge_vad(
                res[i]["value"], kwargs.get("merge_length_s", 15) * 1000
            )

    model = self.model
    deep_update(kwargs, cfg)
    batch_size = max(int(kwargs.get("batch_size_s", 300)) * 1000, 1)
    batch_size_threshold_ms = int(kwargs.get("batch_size_threshold_s", 60)) * 1000
    kwargs["batch_size"] = batch_size

    _, data_list = prepare_data_iterator(
        input, input_len=input_len, data_type=kwargs.get("data_type", None)
    )
    results_ret_list = []

    tqdm_cls = getattr(am_mod, "tqdm", None)
    pbar_total = (
        tqdm_cls(colour="red", total=len(res), dynamic_ncols=True)
        if tqdm_cls is not None and not kwargs.get("disable_pbar", False)
        else None
    )

    for i in range(len(res)):
        key = res[i]["key"]
        vadsegments = res[i]["value"]
        input_i = data_list[i]
        frontend_obj = kwargs.get("frontend")
        fs = frontend_obj.fs if hasattr(frontend_obj, "fs") else 16000
        speech = load_audio_text_image_video(input_i, fs=fs, audio_fs=kwargs.get("fs", 16000))
        speech_lengths = len(speech)
        n = len(vadsegments)
        data_with_index = [(vadsegments[idx], idx) for idx in range(n)]
        sorted_data = sorted(data_with_index, key=lambda x: x[0][1] - x[0][0])
        results_sorted: list[Dict[str, Any]] = []

        if not len(sorted_data):
            results_ret_list.append({"key": key, "text": "", "timestamp": []})
            logging.info("decoding, utt: {}, empty speech".format(key))
            continue

        if len(sorted_data) > 0 and len(sorted_data[0]) > 0:
            batch_size = max(batch_size, sorted_data[0][0][1] - sorted_data[0][0][0])
        if kwargs.get("device") == "cpu":
            batch_size = 0

        beg_idx = 0
        all_segments = []
        pending_chunks_per_vad: list[list[Any]] = []
        max_len_in_batch = 0
        end_idx = 1

        for j in range(0, n):
            sample_length = sorted_data[j][0][1] - sorted_data[j][0][0]
            potential_batch_length = max(max_len_in_batch, sample_length) * (j + 1 - beg_idx)
            if (
                j < n - 1
                and sample_length < batch_size_threshold_ms
                and potential_batch_length < batch_size
            ):
                max_len_in_batch = max(max_len_in_batch, sample_length)
                end_idx += 1
                continue

            speech_j, _ = slice_padding_audio_samples(
                speech, speech_lengths, sorted_data[beg_idx:end_idx]
            )
            results = self.inference(
                speech_j, input_len=None, model=model, kwargs=kwargs, **cfg
            )
            if not results:
                raise RuntimeError(
                    "FUNASR-EMPTY-ASR-BATCH: VAD produced speech segments, "
                    f"but ASR returned an empty batch for utt={key!r}"
                )
            if len(results) != len(speech_j):
                raise RuntimeError(
                    "FUNASR-ASR-BATCH-MISMATCH: VAD segment count differs from "
                    f"ASR result count for utt={key!r}: "
                    f"expected={len(speech_j)}, got={len(results)}"
                )
            for _b in range(len(speech_j)):
                vad_segments = [
                    [
                        sorted_data[beg_idx:end_idx][_b][0][0] / 1000.0,
                        sorted_data[beg_idx:end_idx][_b][0][1] / 1000.0,
                        np.asarray(speech_j[_b]),
                    ]
                ]
                segments = sv_chunk(vad_segments)
                all_segments.extend(segments)
                if len(results) >= 1 and _b < len(results):
                    pending_chunks_per_vad.append([seg[2] for seg in segments])

            beg_idx = end_idx
            end_idx += 1
            max_len_in_batch = sample_length
            if len(results) < 1:
                continue
            results_sorted.extend(results)

        if len(results_sorted) != len(vadsegments):
            raise RuntimeError(
                "FUNASR-ASR-BATCH-MISMATCH: final ASR result count differs from "
                f"VAD segment count for utt={key!r}: "
                f"expected={len(vadsegments)}, got={len(results_sorted)}"
            )

        batched_embeddings = extract_batched_speaker_embeddings(
            self, pending_chunks_per_vad, spk_batch_size, kwargs, cfg
        )
        for vad_idx, spk_emb in enumerate(batched_embeddings):
            if spk_emb is not None:
                results_sorted[vad_idx]["spk_embedding"] = spk_emb

        restored_data = [None] * n
        for j in range(n):
            index = sorted_data[j][1]
            restored_data[index] = results_sorted[j]

        result: Dict[str, Any] = {}
        for j in range(n):
            for k in restored_data[j]:
                if k.startswith("timestamp"):
                    if k not in result:
                        result[k] = []
                    for t in restored_data[j][k]:
                        t[0] += vadsegments[j][0]
                        t[1] += vadsegments[j][0]
                    result[k].extend(restored_data[j][k])
                elif k == "spk_embedding":
                    if k not in result:
                        result[k] = restored_data[j][k]
                    else:
                        result[k] = torch.cat([result[k], restored_data[j][k]], dim=0)
                elif "text" in k:
                    if k not in result:
                        result[k] = restored_data[j][k]
                    else:
                        result[k] += " " + restored_data[j][k]
                else:
                    if k not in result:
                        result[k] = restored_data[j][k]
                    else:
                        result[k] += restored_data[j][k]

        if not len(result["text"].strip()):
            continue
        return_raw_text = kwargs.get("return_raw_text", False)

        raw_text = None
        punc_res = None
        if getattr(self, "punc_model", None) is not None:
            deep_update(self.punc_kwargs, cfg)
            punc_res = self.inference(
                result["text"], model=self.punc_model, kwargs=self.punc_kwargs, **cfg
            )
            raw_text = copy.copy(result["text"])
            if return_raw_text:
                result["raw_text"] = raw_text
            result["text"] = punc_res[0]["text"]

        if kwargs.get("return_spk_res", True):
            if raw_text is None:
                logging.error("Missing punc_model, which is required by spk_model.")
            all_segments = sorted(all_segments, key=lambda x: x[0])
            spk_embedding = result["spk_embedding"]
            labels = self.cb_model(
                spk_embedding.cpu(), oracle_num=kwargs.get("preset_spk_num", None)
            )
            sv_output = postprocess(all_segments, None, labels, spk_embedding.cpu())
            if self.spk_mode == "vad_segment":
                sentence_list = []
                for rest, vadsegment in zip(restored_data, vadsegments):
                    sentence_list.append(
                        {
                            "start": vadsegment[0],
                            "end": vadsegment[1],
                            "sentence": rest["text"],
                            "timestamp": rest["timestamp"],
                        }
                    )
            else:
                ts_fn = timestamp_sentence_en if kwargs.get("en_post_proc", False) else timestamp_sentence
                sentence_list = ts_fn(
                    punc_res[0]["punc_array"],
                    result["timestamp"],
                    raw_text,
                    return_raw_text=return_raw_text,
                )
            distribute_spk(sentence_list, sv_output)
            result["sentence_info"] = sentence_list
        elif kwargs.get("sentence_timestamp", False):
            if not len(result["text"].strip()):
                sentence_list = []
            else:
                ts_fn = timestamp_sentence_en if kwargs.get("en_post_proc", False) else timestamp_sentence
                sentence_list = ts_fn(
                    punc_res[0]["punc_array"],
                    result["timestamp"],
                    raw_text,
                    return_raw_text=return_raw_text,
                )
            result["sentence_info"] = sentence_list

        if "spk_embedding" in result:
            del result["spk_embedding"]

        result["key"] = key
        results_ret_list.append(result)
        if pbar_total is not None:
            pbar_total.update(1)

    return results_ret_list


def apply_funasr_perf_patches(
    punc_split_size: int = 20,
    spk_batch_size: int = 256,
    enabled: bool = True,
) -> dict[str, bool]:
    """幂等挂载 FunASR 标点去同步与 cam++ 批量提取补丁；失败告警降级不阻断启动。"""
    if not enabled:
        return {"punc": False, "spk": False}

    _patch_state["punc_split_size"] = int(punc_split_size)
    _patch_state["spk_batch_size"] = int(spk_batch_size)
    status = {"punc": False, "spk": False}

    # 1. CTTransformer.inference 标点补丁
    try:
        from funasr.models.ct_transformer.model import CTTransformer

        if (
            _patch_state["ct_cls"] is CTTransformer
            and _patch_state["patched_ct_inference"] is not None
            and getattr(CTTransformer, "inference", None) is _patch_state["patched_ct_inference"]
        ):
            status["punc"] = True
        else:
            orig_ct = CTTransformer.inference

            def _patched_ct_inference(
                self,
                data_in,
                data_lengths=None,
                key=None,
                tokenizer=None,
                frontend=None,
                **kwargs,
            ):
                return fast_ct_transformer_inference(
                    self,
                    data_in,
                    data_lengths=data_lengths,
                    key=key,
                    tokenizer=tokenizer,
                    frontend=frontend,
                    default_split_size=_patch_state["punc_split_size"],
                    **kwargs,
                )

            _patch_state["ct_cls"] = CTTransformer
            _patch_state["orig_ct_inference"] = orig_ct
            _patch_state["patched_ct_inference"] = _patched_ct_inference
            CTTransformer.inference = _patched_ct_inference
            status["punc"] = True
    except Exception as exc:
        logger.warning("FUNASR-PERF-PATCH-FAILED component=punc err={!r}", exc)

    # 2. AutoModel.inference_with_vad 说话人嵌入分批补丁
    try:
        from funasr.auto.auto_model import AutoModel

        if (
            _patch_state["am_cls"] is AutoModel
            and _patch_state["patched_inference_with_vad"] is not None
            and getattr(AutoModel, "inference_with_vad", None)
            is _patch_state["patched_inference_with_vad"]
        ):
            status["spk"] = True
        else:
            orig_vad = AutoModel.inference_with_vad
            _patch_state["am_cls"] = AutoModel
            _patch_state["orig_inference_with_vad"] = orig_vad
            _patch_state["patched_inference_with_vad"] = _batched_inference_with_vad
            AutoModel.inference_with_vad = _batched_inference_with_vad
            status["spk"] = True
    except Exception as exc:
        logger.warning("FUNASR-PERF-PATCH-FAILED component=spk err={!r}", exc)

    return status


def reset_funasr_perf_patches() -> None:
    """恢复被 apply_funasr_perf_patches 替换的上游方法，供单元测试清理。"""
    ct_cls = _patch_state["ct_cls"]
    orig_ct = _patch_state["orig_ct_inference"]
    if ct_cls is not None and orig_ct is not None:
        ct_cls.inference = orig_ct

    am_cls = _patch_state["am_cls"]
    orig_vad = _patch_state["orig_inference_with_vad"]
    if am_cls is not None and orig_vad is not None:
        am_cls.inference_with_vad = orig_vad

    _patch_state["punc_split_size"] = 20
    _patch_state["spk_batch_size"] = 256
    _patch_state["ct_cls"] = None
    _patch_state["orig_ct_inference"] = None
    _patch_state["patched_ct_inference"] = None
    _patch_state["am_cls"] = None
    _patch_state["orig_inference_with_vad"] = None
    _patch_state["patched_inference_with_vad"] = None
