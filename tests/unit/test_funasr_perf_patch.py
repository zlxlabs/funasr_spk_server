"""Card B2: FunASR 推理三联加速配置、补丁正确性与生命周期单元测试。"""
from __future__ import annotations

import copy
import importlib
import json
import os
import re
import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest
from loguru import logger
from pydantic import ValidationError

import src.core.config as config_module
from src.core.config import Config, FunASRConfig


PUNC_LIST = ["<unk>", "_", "。", "，", "？", "、"]


def _stub_runtime_auto_model(monkeypatch, fallback_module):
    """将补丁实际导入的 auto_model 模块补齐，兼容真实/缺失 FunASR 环境。"""
    runtime_module = importlib.import_module("funasr.auto.auto_model")
    defaults = {
        "postprocess": lambda *args: [],
        "distribute_spk": lambda *args: None,
        "timestamp_sentence": lambda *args, **kwargs: [],
        "timestamp_sentence_en": lambda *args, **kwargs: [],
        "slice_padding_audio_samples": lambda speech, _length, batch: ([], None),
        "sv_chunk": lambda segments: [],
    }
    for name, default in defaults.items():
        value = getattr(fallback_module, name, default)
        monkeypatch.setattr(runtime_module, name, value, raising=False)
    auto_package = importlib.import_module("funasr.auto")
    monkeypatch.setattr(auto_package, "auto_model", runtime_module, raising=False)
    return runtime_module


class _SimpleTokenizer:
    def encode(self, tokens: list[str]) -> list[int]:
        return [sum(ord(ch) for ch in tok) % 97 + 1 for tok in tokens]


def _ref_split_words(text: str, jieba_usr_dict=None) -> list[str]:
    """测试专用独立分词器：英文整词、中文按字或模拟 jieba 多字词切分。"""
    if not text.strip():
        return []
    if jieba_usr_dict is not None:
        raw_parts = re.findall(r"[A-Za-z0-9']+|[\u4e00-\u9fff]+", text)
        tokens: list[str] = []
        for part in raw_parts:
            if "\u0e00" <= part[0] <= "\u9fa5":
                idx = 0
                while idx < len(part):
                    matched = None
                    for word in jieba_usr_dict:
                        if part.startswith(word, idx):
                            matched = word
                            break
                    if matched:
                        tokens.append(matched)
                        idx += len(matched)
                    else:
                        tokens.append(part[idx])
                        idx += 1
            else:
                tokens.append(part)
        return tokens
    return re.findall(r"[A-Za-z0-9']+|\S", text)


def _ref_split_mini(tokens: list, split_size: int) -> list[list]:
    return [tokens[i : i + split_size] for i in range(0, len(tokens), split_size)]


def _ref_load_text(data_in, data_type="text"):
    # 模拟 funasr 1.2.7 load_audio_text_image_video 文本分支：列表逐条递归，单条原样返回
    return [_ref_load_text(x, data_type=data_type) for x in data_in] if isinstance(data_in, (list, tuple)) else data_in


def _ref_to_device(data, device):
    import torch

    return {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in data.items()
    }


_CT_HELPER_KWARGS = {
    "load_fn": _ref_load_text,
    "split_words_fn": _ref_split_words,
    "split_mini_fn": _ref_split_mini,
    "to_device_fn": _ref_to_device,
}


def _upstream_ct_inference_reference(
    model,
    data_in,
    key=None,
    tokenizer=None,
    split_size=20,
    device="cpu",
):
    """funasr 1.2.7 CTTransformer.inference 独立参考实现（逐元素索引 + 倒序 insert）。"""
    import torch

    assert len(data_in) == 1
    text = _ref_load_text(data_in)[0]
    tokens = _ref_split_words(text, jieba_usr_dict=model.jieba_usr_dict)
    tokens_int = tokenizer.encode(tokens)
    mini_sentences = _ref_split_mini(tokens, split_size)
    mini_sentences_id = _ref_split_mini(tokens_int, split_size)
    if not mini_sentences:
        return [{"key": key[0] if key else "", "text": "", "punc_array": torch.tensor([], dtype=torch.long)}], {}

    cache_sent: list[str] = []
    cache_sent_id = np.array([], dtype="int32")
    new_mini_sentence = ""
    new_mini_sentence_out = ""
    cache_pop_trigger_limit = 200
    punc_array = None

    for mini_sentence_i in range(len(mini_sentences)):
        mini_sentence = cache_sent + list(mini_sentences[mini_sentence_i])
        mini_sentence_id = np.concatenate((cache_sent_id, mini_sentences_id[mini_sentence_i]), axis=0)
        data = {
            "text": torch.unsqueeze(torch.from_numpy(mini_sentence_id), 0),
            "text_lengths": torch.from_numpy(np.array([len(mini_sentence_id)], dtype="int32")),
        }
        data = _ref_to_device(data, device)
        y, _ = model.punc_forward(**data)
        _, indices = y.view(-1, y.shape[-1]).topk(1, dim=1)
        punctuations = torch.squeeze(indices, dim=1)

        if mini_sentence_i < len(mini_sentences) - 1:
            sentence_end = -1
            last_comma_index = -1
            for i in range(len(punctuations) - 2, 1, -1):
                if (
                    model.punc_list[punctuations[i]] == "。"
                    or model.punc_list[punctuations[i]] == "？"
                ):
                    sentence_end = i
                    break
                if last_comma_index < 0 and model.punc_list[punctuations[i]] == "，":
                    last_comma_index = i
            if (
                sentence_end < 0
                and len(mini_sentence) > cache_pop_trigger_limit
                and last_comma_index >= 0
            ):
                sentence_end = last_comma_index
                punctuations[sentence_end] = model.sentence_end_id
            cache_sent = mini_sentence[sentence_end + 1 :]
            cache_sent_id = mini_sentence_id[sentence_end + 1 :]
            mini_sentence = mini_sentence[0 : sentence_end + 1]
            punctuations = punctuations[0 : sentence_end + 1]

        words_with_punc = []
        for i in range(len(mini_sentence)):
            if (
                i == 0
                or model.punc_list[punctuations[i - 1]] == "。"
                or model.punc_list[punctuations[i - 1]] == "？"
            ) and len(mini_sentence[i][0].encode()) == 1:
                mini_sentence[i] = mini_sentence[i].capitalize()
            if i == 0 and len(mini_sentence[i][0].encode()) == 1:
                mini_sentence[i] = " " + mini_sentence[i]
            if i > 0 and len(mini_sentence[i][0].encode()) == 1 and len(mini_sentence[i - 1][0].encode()) == 1:
                mini_sentence[i] = " " + mini_sentence[i]
            words_with_punc.append(mini_sentence[i])
            if model.punc_list[punctuations[i]] != "_":
                punc_res = model.punc_list[punctuations[i]]
                if len(mini_sentence[i][0].encode()) == 1:
                    if punc_res == "，":
                        punc_res = ","
                    elif punc_res == "。":
                        punc_res = "."
                    elif punc_res == "？":
                        punc_res = "?"
                words_with_punc.append(punc_res)
        new_mini_sentence += "".join(words_with_punc)
        new_mini_sentence_out = new_mini_sentence
        if mini_sentence_i == len(mini_sentences) - 1:
            if new_mini_sentence[-1] == "，" or new_mini_sentence[-1] == "、":
                new_mini_sentence_out = new_mini_sentence[:-1] + "。"
            elif new_mini_sentence[-1] == ",":
                new_mini_sentence_out = new_mini_sentence[:-1] + "."
            elif (
                new_mini_sentence[-1] != "。"
                and new_mini_sentence[-1] != "？"
                and len(new_mini_sentence[-1].encode()) != 1
            ):
                new_mini_sentence_out = new_mini_sentence + "。"
                if len(punctuations):
                    punctuations[-1] = 2
            elif (
                new_mini_sentence[-1] != "."
                and new_mini_sentence[-1] != "?"
                and len(new_mini_sentence[-1].encode()) == 1
            ):
                new_mini_sentence_out = new_mini_sentence + "."
                if len(punctuations):
                    punctuations[-1] = 2

        if punc_array is None:
            punc_array = punctuations
        else:
            punc_array = torch.cat([punc_array, punctuations], dim=0)

    if model.jieba_usr_dict is not None:
        punc_array = punc_array.reshape(-1)
        len_tokens = len(tokens)
        new_punc_array = copy.copy(punc_array).tolist()
        for i, token in enumerate(tokens[::-1]):
            if "\u0e00" <= token[0] <= "\u9fa5" and len(token) > 1:
                num_append = len(token) - 1
                ind_append = len_tokens - i - 1
                for _ in range(num_append):
                    new_punc_array.insert(ind_append, 1)
        punc_array = torch.tensor(new_punc_array)

    return [{"key": key[0], "text": new_mini_sentence_out, "punc_array": punc_array}], {}


class _FakeCTModel:
    def __init__(self, rule_fn, jieba_usr_dict=None):
        self.punc_list = list(PUNC_LIST)
        self.sentence_end_id = 2
        self.jieba_usr_dict = jieba_usr_dict
        self._rule_fn = rule_fn
        self.inference_mode_states: list[bool] = []

    def punc_forward(self, text, text_lengths):
        import torch

        self.inference_mode_states.append(torch.is_inference_mode_enabled())
        ids = text[0].tolist()
        logits = torch.full((len(ids), len(self.punc_list)), -10.0)
        for idx, tok_id in enumerate(ids):
            pred = self._rule_fn(idx, tok_id, len(ids))
            logits[idx, pred] = 10.0
        return logits, None


def _run_both(text: str, rule_fn, *, split_size: int = 20, jieba_usr_dict=None):
    from src.core.patches.funasr_perf_patch import fast_ct_transformer_inference

    tok = _SimpleTokenizer()
    ref_model = _FakeCTModel(rule_fn, jieba_usr_dict=jieba_usr_dict)
    fast_model = _FakeCTModel(rule_fn, jieba_usr_dict=jieba_usr_dict)
    ref_res, _ = _upstream_ct_inference_reference(
        ref_model,
        [text],
        key=["utt-1"],
        tokenizer=tok,
        split_size=split_size,
        device="cpu",
    )
    fast_res, _ = fast_ct_transformer_inference(
        fast_model,
        [text],
        key=["utt-1"],
        tokenizer=tok,
        default_split_size=20,
        split_size=split_size,
        device="cpu",
        **_CT_HELPER_KWARGS,
    )
    return ref_res, fast_res, fast_model


@pytest.fixture
def isolated_funasr_env(monkeypatch):
    for key in list(os.environ.keys()):
        if key.startswith("FUNASR_"):
            monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(config_module, "load_dotenv", lambda *a, **kw: None)
    monkeypatch.setenv("FUNASR_NOTIFICATION_ENABLED", "false")
    monkeypatch.setenv("FUNASR_AUTH_ENABLED", "false")


@pytest.fixture(autouse=True)
def _cleanup_funasr_patches():
    yield
    patch_mod = sys.modules.get("src.core.patches.funasr_perf_patch")
    if patch_mod is not None:
        patch_mod.reset_funasr_perf_patches()


class TestFunASRPerfPatchConfig:
    def test_defaults_and_bounds(self):
        cfg = FunASRConfig()
        assert cfg.batch_size_threshold_s == 60
        assert cfg.punc_split_size == 20
        assert cfg.spk_batch_size == 256
        assert cfg.perf_patch_enabled is True

        with pytest.raises(ValidationError):
            FunASRConfig(batch_size_threshold_s=0)
        with pytest.raises(ValidationError):
            FunASRConfig(punc_split_size=0)
        with pytest.raises(ValidationError):
            FunASRConfig(spk_batch_size=-1)

        cfg_zero_spk = FunASRConfig(spk_batch_size=0)
        assert cfg_zero_spk.spk_batch_size == 0

    def test_env_overrides(self, isolated_funasr_env, tmp_path, monkeypatch):
        cfg_file = tmp_path / "config.json"
        cfg_file.write_text(json.dumps({
            "server": {"temp_dir": str(tmp_path / "temp"), "upload_dir": str(tmp_path / "uploads")},
            "funasr": {"model_dir": str(tmp_path / "models")},
            "database": {"path": str(tmp_path / "data" / "cache.db")},
            "logging": {"log_dir": str(tmp_path / "logs")},
        }), encoding="utf-8")
        monkeypatch.setenv("FUNASR_BATCH_SIZE_THRESHOLD_S", "120")
        monkeypatch.setenv("FUNASR_PUNC_SPLIT_SIZE", "100")
        monkeypatch.setenv("FUNASR_SPK_BATCH_SIZE", "64")
        monkeypatch.setenv("FUNASR_PERF_PATCH_ENABLED", "false")

        loaded = Config.load_from_file(cfg_file)
        assert loaded.funasr.batch_size_threshold_s == 120
        assert loaded.funasr.punc_split_size == 100
        assert loaded.funasr.spk_batch_size == 64
        assert loaded.funasr.perf_patch_enabled is False


class TestFastCTTransformerInference:
    @pytest.mark.parametrize("split_size", [20, 100])
    def test_pure_chinese_multi_batch_bit_exact(self, split_size):
        import torch

        text = "".join(f"今天天气真不错我们去散步吧第{i}句" for i in range(18))

        def rule_fn(idx, _tok_id, _total):
            if idx % 17 == 8:
                return 2  # 。
            if idx % 17 == 14:
                return 4  # ？
            if idx % 7 == 3:
                return 3  # ，
            return 1

        ref_res, fast_res, fast_model = _run_both(text, rule_fn, split_size=split_size)
        assert fast_res[0]["text"] == ref_res[0]["text"]
        assert torch.equal(fast_res[0]["punc_array"], ref_res[0]["punc_array"])
        assert all(fast_model.inference_mode_states)

    def test_cache_pop_trigger_limit_comma_cut(self):
        import torch

        # 250 个纯中文字符无句号/问号，必须在超 200 时按最后逗号截断
        text = "啊" * 250

        def rule_fn(idx, _tok_id, _total):
            if idx in (60, 140, 205):
                return 3  # ，
            return 1

        ref_res, fast_res, _ = _run_both(text, rule_fn, split_size=110)
        assert fast_res[0]["text"] == ref_res[0]["text"]
        assert torch.equal(fast_res[0]["punc_array"], ref_res[0]["punc_array"])
        assert "。" in fast_res[0]["text"]

    def test_mixed_zh_en_capitalization_spacing_and_punc_mapping(self):
        import torch

        text = "hello world 今天好吗 how are you 很好"
        # tokens: ['hello', 'world', '今', '天', '好', '吗', 'how', 'are', 'you', '很', '好']
        punc_plan = [1, 3, 1, 1, 1, 4, 1, 1, 2, 1, 1]

        def rule_fn(idx, _tok_id, _total):
            return punc_plan[idx] if idx < len(punc_plan) else 1

        ref_res, fast_res, _ = _run_both(text, rule_fn, split_size=20)
        assert fast_res[0]["text"] == ref_res[0]["text"]
        assert torch.equal(fast_res[0]["punc_array"], ref_res[0]["punc_array"])
        assert ",今天好吗？How are you." in fast_res[0]["text"]

    @pytest.mark.parametrize(
        ("text", "last_punc", "expected_suffix", "expected_last_id"),
        [
            ("你好吗", 3, "。", 3),       # ， -> 。
            ("你好吗", 5, "。", 5),       # 、 -> 。
            ("hello", 3, ".", 3),         # , -> .
            ("你好吗", 1, "。", 2),       # 无标点中文 -> 补 。 且 punc_ids[-1]=2
            ("hello", 1, ".", 2),         # 无标点英文 -> 补 . 且 punc_ids[-1]=2
        ],
    )
    def test_end_of_sentence_all_four_branches(self, text, last_punc, expected_suffix, expected_last_id):
        import torch

        def rule_fn(idx, _tok_id, total):
            return last_punc if idx == total - 1 else 1

        ref_res, fast_res, _ = _run_both(text, rule_fn, split_size=20)
        assert fast_res[0]["text"] == ref_res[0]["text"]
        assert torch.equal(fast_res[0]["punc_array"], ref_res[0]["punc_array"])
        assert fast_res[0]["text"].endswith(expected_suffix)
        assert int(fast_res[0]["punc_array"][-1]) == expected_last_id

    def test_jieba_usr_dict_linear_expansion_matches_upstream(self):
        import torch
        from src.core.patches.funasr_perf_patch import expand_jieba_word_punc_ids

        text = "机器学习hello深度学习world测试"
        usr_dict = ["机器学习", "深度学习"]

        def rule_fn(idx, _tok_id, _total):
            return [3, 1, 2, 1, 1, 1][idx % 6]

        ref_res, fast_res, _ = _run_both(text, rule_fn, split_size=4, jieba_usr_dict=usr_dict)
        assert fast_res[0]["text"] == ref_res[0]["text"]
        assert torch.equal(fast_res[0]["punc_array"], ref_res[0]["punc_array"])
        # 验证独立纯函数：多字中文词按长度补 1，英文不补，多余 punc_id 保留
        assert expand_jieba_word_punc_ids(["机器学习", "hello", "深", "测试"], [3, 1, 2, 4, 5]) == [
            1, 1, 1, 3, 1, 2, 1, 4, 5
        ]

    def test_empty_text_returns_empty_punc_array(self):
        import torch
        from src.core.patches.funasr_perf_patch import fast_ct_transformer_inference

        model = _FakeCTModel(lambda *_a: 1)
        res, meta = fast_ct_transformer_inference(
            model, ["   "], key=["empty-k"], tokenizer=_SimpleTokenizer(), **_CT_HELPER_KWARGS
        )
        assert meta == {}
        assert res[0]["key"] == "empty-k"
        assert res[0]["text"] == ""
        assert res[0]["punc_array"].dtype == torch.long
        assert res[0]["punc_array"].numel() == 0

    def test_single_batch_sync_and_no_elementwise_indexing(self, monkeypatch):
        """验证每批仅一次 .tolist() 批量同步，且不对 punctuations 做逐元素 __getitem__。"""
        import torch
        from src.core.patches.funasr_perf_patch import fast_ct_transformer_inference

        sync_calls = {"tolist": 0, "getitem": 0}

        class _Spy1DTensor:
            def __init__(self, inner: torch.Tensor):
                self._inner = inner

            def detach(self):
                return self

            def cpu(self):
                return self

            def tolist(self):
                sync_calls["tolist"] += 1
                return self._inner.detach().cpu().tolist()

            def __getitem__(self, item):
                sync_calls["getitem"] += 1
                return self._inner[item]

            def __len__(self):
                return self._inner.numel()

        # 让 torch.squeeze 返回 _Spy1DTensor 以精确观测同步与索引次数
        orig_squeeze = torch.squeeze

        def spy_squeeze(t, dim=None):
            res = orig_squeeze(t, dim=dim) if dim is not None else orig_squeeze(t)
            if isinstance(t, torch.Tensor) and t.dim() == 2 and t.shape[1] == 1:
                return _Spy1DTensor(res)
            return res

        monkeypatch.setattr(torch, "squeeze", spy_squeeze)
        model = _FakeCTModel(lambda idx, *_a: 2 if idx == 5 else 1)
        text = "一二三四五六七八九十" * 3  # 30 字, split_size=10 -> 3 批
        seen_load: list = []  # 观测 _load_text_input 传给 load_fn 的实参
        _spy_load = lambda item, data_type="text": (seen_load.append(item), _ref_load_text(item, data_type=data_type))[1]
        res, _ = fast_ct_transformer_inference(
            model, [text], key=["k"], tokenizer=_SimpleTokenizer(), split_size=10, device="cpu", **{**_CT_HELPER_KWARGS, "load_fn": _spy_load},
        )
        assert sync_calls["tolist"] == 3
        assert sync_calls["getitem"] == 0
        assert all(model.inference_mode_states)
        assert res[0]["text"].endswith("。")
        assert seen_load == [text]  # 锁定 load_fn 收到单条 str (data_in[0]) 而非 list


class TestBatchedSpeakerEmbeddings:
    def test_batched_extraction_matches_serial_and_strips_batch_size(self):
        import torch
        from src.core.patches.funasr_perf_patch import extract_batched_speaker_embeddings

        rng = np.random.default_rng(42)
        vad_chunks = [
            [rng.standard_normal(160).astype(np.float32) for _ in range(3)],
            [],
            [rng.standard_normal(160).astype(np.float32) for _ in range(4)],
            [rng.standard_normal(160).astype(np.float32) for _ in range(2)],
        ]

        seen_calls: list[dict] = []

        class _FakeAutoModel:
            spk_model = object()

            def inference(self, data_in, input_len=None, model=None, kwargs=None, **cfg):
                assert torch.is_inference_mode_enabled()
                assert model is self.spk_model
                assert "batch_size" not in cfg
                assert kwargs["batch_size"] == len(data_in)
                seen_calls.append({"len": len(data_in), "kwargs_bs": kwargs["batch_size"], "cfg": dict(cfg)})
                embs = torch.stack([torch.from_numpy(c[:8].copy()) for c in data_in], dim=0)
                return [{"spk_embedding": embs}]

        auto_model = _FakeAutoModel()
        base_kwargs = {"batch_size": 600000, "device": "cpu"}
        cfg = {"batch_size": 600000, "fs": 16000}

        batched = extract_batched_speaker_embeddings(
            auto_model, vad_chunks, spk_batch_size=4, base_kwargs=base_kwargs, cfg=cfg
        )
        # 共 9 个非空 chunk，按 batch=4 应拆为 4 + 4 + 1
        assert [c["len"] for c in seen_calls] == [4, 4, 1]
        assert base_kwargs["batch_size"] == 600000  # 未污染调用方

        assert batched[1] is None
        for idx, chunks in enumerate(vad_chunks):
            if not chunks:
                continue
            expected = torch.stack([torch.from_numpy(c[:8].copy()) for c in chunks], dim=0)
            assert torch.equal(batched[idx], expected)

    def test_empty_and_1d_embedding_boundaries(self):
        import torch
        from src.core.patches.funasr_perf_patch import extract_batched_speaker_embeddings

        class _Fake1DModel:
            spk_model = object()

            def inference(self, data_in, **_kw):
                return [{"spk_embedding": torch.ones(16)} for _ in data_in]

        assert extract_batched_speaker_embeddings(_Fake1DModel(), [[], None], 8, {}, {}) == [None, None]
        res = extract_batched_speaker_embeddings(
            _Fake1DModel(),
            [[np.zeros(16, dtype=np.float32)], [np.zeros(16, dtype=np.float32), np.zeros(16, dtype=np.float32)]],
            spk_batch_size=2,
            base_kwargs={},
            cfg={},
        )
        assert res[0].shape == (1, 16)
        assert res[1].shape == (2, 16)


class TestPatchLifecycleAndFailureVisibility:
    def _install_fake_funasr_modules(self, monkeypatch, *, with_ct=True, with_am=True):
        pkg = types.ModuleType("funasr")
        models_pkg = types.ModuleType("funasr.models")
        ct_pkg = types.ModuleType("funasr.models.ct_transformer")
        ct_mod = types.ModuleType("funasr.models.ct_transformer.model")
        auto_pkg = types.ModuleType("funasr.auto")
        am_mod = types.ModuleType("funasr.auto.auto_model")

        calls = {"ct_orig": 0, "am_orig": 0}

        class _OrigCT:
            punc_list = list(PUNC_LIST)
            sentence_end_id = 2
            jieba_usr_dict = None

            def inference(self, *a, **kw):
                calls["ct_orig"] += 1
                return [{"text": "orig"}], {}

        class _OrigAM:
            def inference_with_vad(self, *a, **kw):
                calls["am_orig"] += 1
                return [{"text": "orig_vad"}]

        if with_ct:
            ct_mod.CTTransformer = _OrigCT
        if with_am:
            am_mod.AutoModel = _OrigAM

        monkeypatch.setitem(sys.modules, "funasr", pkg)
        monkeypatch.setitem(sys.modules, "funasr.models", models_pkg)
        monkeypatch.setitem(sys.modules, "funasr.models.ct_transformer", ct_pkg)
        monkeypatch.setitem(sys.modules, "funasr.models.ct_transformer.model", ct_mod)
        monkeypatch.setitem(sys.modules, "funasr.auto", auto_pkg)
        monkeypatch.setitem(sys.modules, "funasr.auto.auto_model", am_mod)
        return ct_mod, am_mod, _OrigCT, _OrigAM, calls

    def test_disabled_skips_patching(self, monkeypatch):
        from src.core.patches.funasr_perf_patch import apply_funasr_perf_patches

        _, _, ct_cls, am_cls, _ = self._install_fake_funasr_modules(monkeypatch)
        orig_ct = ct_cls.inference
        orig_am = am_cls.inference_with_vad

        status = apply_funasr_perf_patches(punc_split_size=100, spk_batch_size=128, enabled=False)
        assert status == {"punc": False, "spk": False}
        assert ct_cls.inference is orig_ct
        assert am_cls.inference_with_vad is orig_am

    def test_idempotent_reapply_updates_config_and_reset_restores(self, monkeypatch):
        from src.core.patches.funasr_perf_patch import (
            apply_funasr_perf_patches,
            reset_funasr_perf_patches,
        )

        _, _, ct_cls, am_cls, calls = self._install_fake_funasr_modules(monkeypatch)
        orig_ct = ct_cls.inference
        orig_am = am_cls.inference_with_vad

        s1 = apply_funasr_perf_patches(punc_split_size=50, spk_batch_size=128, enabled=True)
        assert s1 == {"punc": True, "spk": True}
        patched_ct_1 = ct_cls.inference
        patched_am_1 = am_cls.inference_with_vad
        assert patched_ct_1 is not orig_ct
        assert patched_am_1 is not orig_am

        # 重复调用不应套娃，且运行时参数更新生效
        s2 = apply_funasr_perf_patches(punc_split_size=100, spk_batch_size=0, enabled=True)
        assert s2 == {"punc": True, "spk": True}
        assert ct_cls.inference is patched_ct_1
        assert am_cls.inference_with_vad is patched_am_1

        # spk_batch_size=0 时直接委托原始 inference_with_vad
        am = am_cls()
        am.spk_model = object()
        assert am.inference_with_vad("a.wav") == [{"text": "orig_vad"}]
        assert calls["am_orig"] == 1

        # spk_model=None 时同样委托原始 inference_with_vad
        apply_funasr_perf_patches(punc_split_size=100, spk_batch_size=64, enabled=True)
        am.spk_model = None
        assert am.inference_with_vad("b.wav") == [{"text": "orig_vad"}]
        assert calls["am_orig"] == 2

        reset_funasr_perf_patches()
        assert ct_cls.inference is orig_ct
        assert am_cls.inference_with_vad is orig_am

    def test_missing_upstream_logs_failure_visibility_and_degrades(self, monkeypatch):
        from src.core.patches.funasr_perf_patch import apply_funasr_perf_patches

        # 故意不提供 CTTransformer 与 AutoModel 类，触发挂载失败可见性告警
        self._install_fake_funasr_modules(monkeypatch, with_ct=False, with_am=False)
        warnings: list[str] = []
        sink_id = logger.add(lambda msg: warnings.append(str(msg)), level="WARNING")
        try:
            status = apply_funasr_perf_patches(punc_split_size=100, spk_batch_size=128, enabled=True)
        finally:
            logger.remove(sink_id)

        assert status == {"punc": False, "spk": False}
        assert any("FUNASR-PERF-PATCH-FAILED" in w and "component=punc" in w for w in warnings)
        assert any("FUNASR-PERF-PATCH-FAILED" in w and "component=spk" in w for w in warnings)

    def test_patched_inference_with_vad_batches_spk_and_matches_serial(self, monkeypatch):
        """验证 AutoModel.inference_with_vad 补丁在多 VAD 段下跨段批量提 spk_embedding 且结果与串行一致。"""
        import torch
        from src.core.patches.funasr_perf_patch import apply_funasr_perf_patches

        _, am_mod, _, _, _ = self._install_fake_funasr_modules(monkeypatch)

        def _deep_update(dst, src):
            for k, v in src.items():
                if isinstance(v, dict) and isinstance(dst.get(k), dict):
                    _deep_update(dst[k], v)
                else:
                    dst[k] = v

        def _sv_chunk(vad_segments):
            s_sec, e_sec, arr = vad_segments[0]
            mid = len(arr) // 2
            mid_sec = (s_sec + e_sec) / 2.0
            return [[s_sec, mid_sec, arr[:mid]], [mid_sec, e_sec, arr[mid:]]]

        def _slice_padding(speech, _speech_len, batch_sorted):
            out = [speech[int(seg[0] * 16) : int(seg[1] * 16)] for seg, _ in batch_sorted]
            return out, [len(x) for x in out]

        def _postprocess(segments, _x, labels, _spk_emb):
            return [[seg[0], seg[1], int(lbl)] for seg, lbl in zip(segments, labels)]

        def _ts_sentence(_punc_arr, ts, raw_text, return_raw_text=False):
            return [{"text": raw_text, "start": ts[0][0], "end": ts[-1][1]}]

        def _distribute_spk(sentence_list, sv_output):
            for s in sentence_list:
                s["spk"] = sv_output[0][2]

        am_mod.deep_update = _deep_update
        am_mod.merge_vad = lambda v, _m: v
        am_mod.prepare_data_iterator = lambda inp, **_kw: (["utt1"], [inp])
        am_mod.load_audio_text_image_video = lambda inp, **_kw: np.arange(32000, dtype=np.float32)
        am_mod.slice_padding_audio_samples = _slice_padding
        am_mod.sv_chunk = _sv_chunk
        am_mod.postprocess = _postprocess
        am_mod.distribute_spk = _distribute_spk
        am_mod.timestamp_sentence = _ts_sentence
        am_mod.timestamp_sentence_en = _ts_sentence

        spk_batch_sizes_seen: list[int] = []

        class _FakeAutoModel:
            def __init__(self):
                self.vad_model = object()
                self.model = object()
                self.punc_model = object()
                self.spk_model = object()
                self.spk_mode = "punc_segment"
                self.kwargs = {"disable_pbar": True, "batch_size_s": 300, "device": "mps"}
                self.vad_kwargs = {}
                self.punc_kwargs = {}

            def cb_model(self, spk_emb, oracle_num=None):
                return np.zeros(spk_emb.shape[0], dtype=np.int64)

            def inference(self, data_in, input_len=None, model=None, kwargs=None, **cfg):
                if model is self.vad_model:
                    return [{"key": "utt1", "value": [[0, 600], [1000, 1200]]}]
                if model is self.model:
                    return [{"text": f"seg{idx}", "timestamp": [[0, 100]]} for idx in range(len(data_in))]
                if model is self.punc_model:
                    return [{"text": data_in + "。", "punc_array": torch.tensor([1, 2])}]
                if model is self.spk_model:
                    spk_batch_sizes_seen.append(len(data_in))
                    embs = torch.stack([torch.tensor([float(len(c)), float(c[0])]) for c in data_in], dim=0)
                    return [{"spk_embedding": embs}]
                raise AssertionError("unexpected model")

            def inference_with_vad(self, input, input_len=None, **cfg):
                raise AssertionError("should not run unpatched")

        am_mod.AutoModel = _FakeAutoModel

        status = apply_funasr_perf_patches(punc_split_size=20, spk_batch_size=8, enabled=True)
        assert status == {"punc": True, "spk": True}

        am = _FakeAutoModel()
        out = am.inference_with_vad("dummy.wav", batch_size_threshold_s=120)
        # 2 个 VAD 段各有 2 个 sv_chunk -> 共 4 个 chunk，按 spk_batch_size=8 一次批处理
        assert spk_batch_sizes_seen == [4]
        assert out[0]["key"] == "utt1"
        assert out[0]["text"] == "seg1 seg0。"
        assert out[0]["timestamp"] == [[0, 100], [1000, 1100]]
        assert out[0]["sentence_info"][0]["spk"] == 0
        assert "spk_embedding" not in out[0]



def test_empty_asr_batch_fails_loudly_without_returning_empty_success(monkeypatch):
    """VAD 有段但某 ASR 批为空时必须阻止整文件空成功。"""
    import src.core.patches.funasr_perf_patch as patch

    am_mod = types.ModuleType("funasr.auto.auto_model")
    am_mod.deep_update = lambda dst, src: dst.update(src)
    am_mod.merge_vad = lambda value, _length: value
    am_mod.prepare_data_iterator = lambda _input, **_kw: ([], ["audio"])
    am_mod.load_audio_text_image_video = lambda _input, **_kw: np.zeros(16000, dtype=np.float32)
    am_mod.slice_padding_audio_samples = lambda speech, _length, batch: (
        [speech[int(seg[0][0] * 16): int(seg[0][1] * 16)] for seg in batch],
        None,
    )
    am_mod.sv_chunk = lambda segments: [[segments[0][0], segments[0][1], segments[0][2]]]
    auto_pkg = types.ModuleType("funasr.auto")
    funasr_pkg = types.ModuleType("funasr")
    auto_pkg.auto_model = am_mod
    funasr_pkg.auto = auto_pkg
    monkeypatch.setitem(sys.modules, "funasr", funasr_pkg)
    monkeypatch.setitem(sys.modules, "funasr.auto", auto_pkg)
    monkeypatch.setitem(sys.modules, "funasr.auto.auto_model", am_mod)

    class FakeModel:
        def __init__(self, *, empty_call=None, result_count=None, vad_segments=None):
            self.vad_model = object()
            self.model = object()
            self.spk_model = object()
            self.punc_model = None
            self.kwargs = {"batch_size_s": 1, "device": "mps", "disable_pbar": True}
            self.vad_kwargs = {}
            self.punc_kwargs = {}
            self.calls = 0
            self.empty_call = empty_call
            self.result_count = result_count
            self.vad_segments = vad_segments

        def inference(self, data_in, model=None, **_kwargs):
            if model is self.vad_model:
                return [{"key": "utt", "value": self.vad_segments or [[0, 100], [200, 300], [400, 500]]}]
            if model is self.model:
                self.calls += 1
                if self.empty_call == self.calls:
                    return []
                count = self.result_count if self.result_count is not None else len(data_in)
                return [{"text": "ok", "timestamp": []} for _ in range(count)]
            raise AssertionError("speaker inference must not run after an invalid ASR batch")

    am_mod.postprocess = lambda *args: []
    am_mod.distribute_spk = lambda *args: None
    am_mod.timestamp_sentence = lambda *args, **kwargs: []
    am_mod.timestamp_sentence_en = am_mod.timestamp_sentence
    _stub_runtime_auto_model(monkeypatch, am_mod)
    with pytest.raises(RuntimeError, match="FUNASR-EMPTY-ASR-BATCH"):
        patch._batched_inference_with_vad(
            FakeModel(empty_call=2), "audio", batch_size_threshold_s=0
        )


def test_partial_asr_batch_fails_loudly_without_returning_empty_success(monkeypatch):
    """单个 ASR 批少返回一段时，不能继续走整段空成功路径。"""
    import src.core.patches.funasr_perf_patch as patch

    am_mod = types.ModuleType("funasr.auto.auto_model")
    am_mod.deep_update = lambda dst, src: dst.update(src)
    am_mod.merge_vad = lambda value, _length: value
    am_mod.prepare_data_iterator = lambda _input, **_kw: ([], ["audio"])
    am_mod.load_audio_text_image_video = lambda _input, **_kw: np.zeros(16000, dtype=np.float32)
    am_mod.slice_padding_audio_samples = lambda speech, _length, batch: (
        [speech[int(seg[0][0] * 16): int(seg[0][1] * 16)] for seg in batch],
        None,
    )
    am_mod.sv_chunk = lambda segments: [[segments[0][0], segments[0][1], segments[0][2]]]
    auto_pkg = types.ModuleType("funasr.auto")
    funasr_pkg = types.ModuleType("funasr")
    auto_pkg.auto_model = am_mod
    funasr_pkg.auto = auto_pkg
    monkeypatch.setitem(sys.modules, "funasr", funasr_pkg)
    monkeypatch.setitem(sys.modules, "funasr.auto", auto_pkg)
    monkeypatch.setitem(sys.modules, "funasr.auto.auto_model", am_mod)

    class PartialModel:
        vad_model = object()
        model = object()
        spk_model = object()
        punc_model = None
        kwargs = {"batch_size_s": 1, "device": "mps", "disable_pbar": True}
        vad_kwargs = {}
        punc_kwargs = {}

        def inference(self, data_in, model=None, **_kwargs):
            if model is self.vad_model:
                return [{"key": "utt", "value": [[0, 100], [200, 300], [400, 500]]}]
            if model is self.model:
                return [{"text": "ok", "timestamp": []}, {"text": "ok", "timestamp": []}]
            raise AssertionError("speaker inference must not run after a partial ASR batch")

    am_mod.postprocess = lambda *args: []
    am_mod.distribute_spk = lambda *args: None
    am_mod.timestamp_sentence = lambda *args, **kwargs: []
    am_mod.timestamp_sentence_en = am_mod.timestamp_sentence
    _stub_runtime_auto_model(monkeypatch, am_mod)
    with pytest.raises(RuntimeError, match="FUNASR-(EMPTY-ASR-BATCH|ASR-BATCH-MISMATCH)"):
        patch._batched_inference_with_vad(
            PartialModel(), "audio", batch_size_threshold_s=1000
        )


def test_zero_vad_segments_remain_a_legal_empty_result(monkeypatch):
    """VAD 本身返回 0 段时，合法空结果不应被空批守卫误判。"""
    import src.core.patches.funasr_perf_patch as patch

    am_mod = types.ModuleType("funasr.auto.auto_model")
    am_mod.deep_update = lambda dst, src: dst.update(src)
    am_mod.merge_vad = lambda value, _length: value
    am_mod.prepare_data_iterator = lambda _input, **_kw: ([], ["audio"])
    am_mod.load_audio_text_image_video = lambda _input, **_kw: np.zeros(16000, dtype=np.float32)
    auto_pkg = types.ModuleType("funasr.auto")
    funasr_pkg = types.ModuleType("funasr")
    auto_pkg.auto_model = am_mod
    funasr_pkg.auto = auto_pkg
    monkeypatch.setitem(sys.modules, "funasr", funasr_pkg)
    monkeypatch.setitem(sys.modules, "funasr.auto", auto_pkg)
    monkeypatch.setitem(sys.modules, "funasr.auto.auto_model", am_mod)

    class NoSpeechModel:
        vad_model = object()
        model = object()
        spk_model = object()
        punc_model = None
        kwargs = {"batch_size_s": 1, "device": "mps", "disable_pbar": True}
        vad_kwargs = {}
        punc_kwargs = {}

        def inference(self, _data, model=None, **_kwargs):
            if model is self.vad_model:
                return [{"key": "utt", "value": []}]
            raise AssertionError("ASR must not run when VAD returns no segments")

    am_mod.slice_padding_audio_samples = lambda speech, _length, batch: ([], None)
    am_mod.sv_chunk = lambda segments: []
    am_mod.postprocess = lambda *args: []
    am_mod.distribute_spk = lambda *args: None
    am_mod.timestamp_sentence = lambda *args, **kwargs: []
    am_mod.timestamp_sentence_en = am_mod.timestamp_sentence
    _stub_runtime_auto_model(monkeypatch, am_mod)
    assert patch._batched_inference_with_vad(NoSpeechModel(), "audio") == [
        {"key": "utt", "text": "", "timestamp": []}
    ]


class TestWorkerAndLockPassthrough:
    def test_worker_process_task_threshold_passthrough(self, tmp_path, monkeypatch):
        from src.core import worker_process as wp

        def _run_one(name: str, extra_task: dict):
            audio = tmp_path / f"{name}.wav"
            audio.write_bytes(b"wav")
            task_file = tmp_path / f"worker_0_{name}.task"
            payload = {
                "task_id": name,
                "audio_path": str(audio),
                "source_audio_path": str(audio),
                "batch_size_s": 300,
                "hotword": "",
                "use_pickle": True,
                **extra_task,
            }
            task_file.write_text(json.dumps(payload), encoding="utf-8")
            model = MagicMock()
            model.generate.return_value = []
            monkeypatch.setattr(wp, "release_accelerator_memory", lambda **_kw: None)
            wp.process_task(0, model, str(task_file), str(tmp_path))
            return model.generate.call_args.kwargs

        monkeypatch.setattr(wp.global_config.funasr, "batch_size_threshold_s", 60)
        assert "batch_size_threshold_s" not in _run_one("default60", {})
        assert _run_one("explicit60", {"batch_size_threshold_s": 60})["batch_size_threshold_s"] == 60

        monkeypatch.setattr(wp.global_config.funasr, "batch_size_threshold_s", 120)
        assert _run_one("cfg120", {})["batch_size_threshold_s"] == 120

    def test_worker_initialize_model_applies_perf_patches(self, tmp_path, monkeypatch):
        from src.core import worker_process as wp

        order: list[str] = []
        monkeypatch.setattr(wp.global_config.funasr, "model_dir", str(tmp_path / "models"))
        monkeypatch.setattr(wp.global_config.funasr, "punc_split_size", 100)
        monkeypatch.setattr(wp.global_config.funasr, "spk_batch_size", 128)
        monkeypatch.setattr(wp.global_config.funasr, "perf_patch_enabled", True)

        def fake_apply(**kw):
            order.append(("patch", kw))
            return {"punc": True, "spk": True}

        monkeypatch.setattr(wp, "apply_funasr_perf_patches", fake_apply)
        monkeypatch.setattr(wp, "AutoModel", lambda **kw: order.append(("automodel", kw)) or "M")
        assert wp.initialize_model("cpu") == "M"
        assert order[0] == ("patch", {"punc_split_size": 100, "spk_batch_size": 128, "enabled": True})
        assert order[1][0] == "automodel"

    @pytest.mark.asyncio
    async def test_funasr_transcriber_lock_mode_patches_and_threshold(self, tmp_path, monkeypatch):
        import src.core.funasr_transcriber as ft_mod
        from src.core.funasr_transcriber import FunASRTranscriber

        base_cfg = FunASRTranscriber.__new__(FunASRTranscriber)._config_to_dict(config_module.config)
        for field in ("batch_size_threshold_s", "punc_split_size", "spk_batch_size", "perf_patch_enabled"):
            assert field in base_cfg["funasr"]

        cfg = copy.deepcopy(base_cfg)
        cfg["transcription"]["concurrency_mode"] = "lock"
        cfg["funasr"]["model_dir"] = str(tmp_path / "models")
        cfg["funasr"]["punc_split_size"] = 100
        cfg["funasr"]["spk_batch_size"] = 64
        cfg["funasr"]["perf_patch_enabled"] = True
        cfg["funasr"]["batch_size_threshold_s"] = 120

        tx = FunASRTranscriber(config=cfg)
        seen_calls: list[dict] = []
        fake_model = MagicMock()

        def fake_generate(**kw):
            seen_calls.append(dict(kw))
            return [{"sentence_info": [{"start": 0, "end": 1000, "text": "好", "spk": 0}]}]

        fake_model.generate.side_effect = fake_generate
        patch_calls: list[dict] = []
        monkeypatch.setattr(ft_mod.DeviceManager, "select_device", lambda _c: "cpu")
        monkeypatch.setattr(ft_mod.DeviceManager, "apply_patches", lambda _d: None)
        monkeypatch.setattr(ft_mod.DeviceManager, "log_device_selection", lambda _d, _c: None)
        monkeypatch.setattr(
            ft_mod, "apply_funasr_perf_patches", lambda **kw: patch_calls.append(kw) or {"punc": True, "spk": True}
        )
        monkeypatch.setattr(ft_mod, "AutoModel", lambda **_kw: fake_model)
        monkeypatch.setattr(ft_mod, "get_audio_duration", lambda _p: 5.0)
        monkeypatch.setattr(ft_mod, "release_accelerator_memory", lambda **_kw: None)
        async def fake_hash(_p):
            return "h"
        monkeypatch.setattr("src.utils.file_utils.calculate_file_hash", fake_hash)

        await tx.initialize()
        assert patch_calls == [{"punc_split_size": 100, "spk_batch_size": 64, "enabled": True}]

        await tx.transcribe("/fake/a.wav", "t-120")
        assert seen_calls[-1]["batch_size_threshold_s"] == 120

        tx.config["funasr"]["batch_size_threshold_s"] = 60
        await tx.transcribe("/fake/a.wav", "t-60")
        assert "batch_size_threshold_s" not in seen_calls[-1]
