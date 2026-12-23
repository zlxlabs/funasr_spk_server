# MOSS-Transcribe-Diarize 0.9B 调研与实测评估报告

> **日期**：2026-12-24  
> **决策结论**：**暂不接入生产**。实测说话人区分与重叠插话质量惊艳，但纯 Transformers 长音频显存与耗时无法满足生产需求，且当前下游业务场景对精度并无如此高的要求，现有 FunASR / Qwen3（50×~144× RT）已足够覆盖。

---

## 一、模型概况

- **来源与协议**：复旦 OpenMOSS 团队开源（GitHub `OpenMOSS/MOSS-Transcribe-Diarize` / HuggingFace `OpenMOSS-Team/MOSS-Transcribe-Diarize`），**Apache-2.0** 协议（可商用）。
- **架构（0.9B 端到端 SATS）**：Whisper-Medium 风格声学编码器 → `4×` 帧合并（~12.5 audio tokens/s）→ MLP 投影器 → Qwen3-0.6B 风格解码器（128k 上下文窗口）。
- **核心能力**：单次前向同时输出转写、说话人标签和段级时间戳（`[start][Sxx]text[end]`），支持 50+ 语种、自定义 prompt/热词、声学事件感知；官方宣称单次原生支持最长约 90 分钟音频。
- **推理生态**：Transformers（Python 3.12 + Transformers 5.x）、vLLM（需 pinned nightly）、SGLang-Omni（CUDA 13 推荐）、Apple Silicon 社区 MLX（`mlx-audio`）、FunASR 1.4.12+ 生态适配。

---

## 二、RTX 3060 12GB 实测数据

### 测试环境
- 机器：`dev-3060`（RTX 3060 12GB，卡上另有 `eg2-poc` 占用 3.53 GB，可用显存 ~8.1 GB）
- 运行时：独立临时环境 `/tmp/moss_spike/MOSS-Transcribe-Diarize/.venv`（PyTorch 2.14.1+cu130，Transformers 5.27.1，BF16 + SDPA，未启用 vLLM / flash-attn）
- 评测样本：复用仓内 `tests/fixtures/audio/podcast_2speakers_60s.wav` 及 `mac-studio` 既有 `eval_set/` 真实播客音频

### 实测对照表

| 样本 | 时长 | 真实人数 | 实测耗时 | 实时倍率 | 峰值显存 (分配 / 预留) | 识别人数与时长占比 | 覆盖率 / 时间戳乱序 |
|---|---:|---:|---:|---:|---:|---|---|
| `podcast_2speakers_60s.wav` | 1.0 min | 2 | 8.81 s | **6.81× RT** | 1.89 / 1.93 GB | **2 人**（S02 62.2% / S01 37.8%） | 97.9% / 0 |
| `audio_4spk_10min.m4a`（前 10min） | 10.0 min | 4 | 92.14 s | **6.51× RT** | 3.02 / 3.43 GB | **4 主力**（33.7% / 33.6% / 16.8% / 15.1%，合计 99.2%）+ 开场试音 2 碎片（0.8%） | 100.0% / 0 |
| `audio_1spk_real.m4a` | 16.2 min | 1 | 296.22 s | **3.28× RT** | 4.34 / 5.50 GB | **1 人**（S01 100.0%，零过检） | 99.6% / 0 |
| `audio_4spk.m4a`（完整版） | 43.8 min | 4 | ~17 min 后 OOM | — | > 8.01 GB（打满剩余显存） | 解码中途 `DynamicCache` `torch.cat` 触发 OOM | — |

### 与现有双引擎基线对比（60 分钟中文播客）
参考 [ASR引擎架构.md](ASR引擎架构.md)：
- **Mac Studio M1 Max**：`qwen3`（MLX + `ort_cpu`）41.6s（**86.5× RT**）；`funasr` 42.3s（**85.1× RT**）。
- **RTX 3060 12GB**：`funasr` 24.9s（**144.5× RT**）；`qwen3`（`vllm` + `ort_cuda`）46.7~73.9s（**48.7×~77.2× RT**）。

---

## 三、核心发现（亮点 vs 硬约束）

### 亮点
1. **原生捕捉重叠插话**：在双人播客和四人圆桌中，均能在主说话人发言区间内独立精准标出附和短插话（如 `[47.82-55.46] S02` 期间抓出 `[53.42-53.84] S01: 是吗？`；`[21.66-31.54] S04` 期间抓出 `[27.88-28.42] S03: 吃瓜。`），且不打断主发言段。
2. **零调参说话人准确度高**：16.2 分钟单人独白零过检；4 人圆桌 4 位主力时长占比与既有全片基线高度吻合，仅开场试音多出 0.8% 微短碎片（可用现有 `filter_spurious_speakers` 思路过滤）。
3. **输出格式稳定**：已完成的 3 份样本共 513 段全部解析成功，时间戳严格单调（0 乱序），断句与标点自然。

### 硬约束
1. **纯 Transformers 不可用于长音频**：`DynamicCache` 随序列增长频繁拷贝内存，10 分钟后速度从 6.5× 骤降至 3.3×，43.8 分钟单路显存突破 8 GB 直接 OOM。若未来启用，**必须走 vLLM / SGLang-Omni 或 Mac Studio MLX**。
2. **吞吐与并发劣势**：单流自回归无法像现有 Qwen3 那样按 30s 切片并发批解码，在 12GB 卡上长音频吞吐和并发仍明显弱于现有管线。
3. **无原生词级时间戳**：若业务需要 `word_align`，仍需依赖现有 MMS-300M CTC-FA。

---

## 四、未来若重启评估的建议起点

当前因下游场景无此高精度诉求，**暂不接入**。若未来业务出现「强多人重叠对话 / 高精度会议纪要」需求，可直接从以下两步续接，无需重跑纯 Transformers 路径：
1. 在 `dev-3060` 独占显存或 `mac-studio`（64GB 统一内存）上直接测 **vLLM（pinned nightly）或 MLX** 跑 43.8min / 60min 的真实吞吐与显存峰值。
2. 若达标，按 `AGENTS.md`「加新引擎的步骤」作为第三引擎（`moss`，质量优先档）接入 `resolve_transcriber()`，并加严格的输出解析与 fail-fast 校验。

---

## 五、本次实测临时产物（按需清理）

- `dev-3060:/tmp/moss_spike/`：独立 venv、评测脚本 `run_bench.py`、4 份临时音频（99 MB）及 3 份 JSON 实测产出（`results/`）。
- `dev-3060:~/.cache/huggingface/hub/models--OpenMOSS-Team--MOSS-Transcribe-Diarize`：模型权重缓存（~1.8 GB）。
