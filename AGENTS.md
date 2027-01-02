Always respond in 中文

risk-tier: personal
verify-remote: gate.yml
verify-remote-main: unit-main.yml

# 代码设计上的要求
- 各部分功能尽量低耦合，高内聚。
- 各个函数代码做好注释。
- 有完备的日志系统，方便后期调试确认问题。
- 避免写冗余代码，提高项目的可复用性。
- 尽力遵循工程上的最佳实践。适当使用文件夹来增加整个项目的可读性，但不要添加过多无关文件。
- 及时完善 .gitignore 文件。

# 测试约定（PR1 之后启用）

## pytest 套件
- `tests/unit/` 是单元测试，`tests/integration/` 是端到端集成测试；`tests/manual/` 为历史脚本，不默认收集。

## TDD 流程
- 新功能 / 改 bug 都先写测试再改代码
- 红 → 绿 → commit 是最小单位，**不要积累多个改动一次性提交**
- 每个 commit message 写清楚改了什么 + 解决什么问题

改动 FunASR 路径后必跑 parity：`bash scripts/run_checks.sh --parity`。

# ASR 引擎架构

两个引擎并行接入生产，dispatch 走轻量函数路由（**不是 ABC 抽象**）：
- **Dispatch**: `src/core/transcriber_dispatch.py` 的 `resolve_transcriber()` 按 engine 名分支
- **引擎选择与准入**: `upload_request.engine` 省略时使用 `config.transcription.default_engine`（env `FUNASR_DEFAULT_ENGINE`）；显式提供时必须与实例引擎一致，否则在 `upload_request` 阶段以 `type=error`、`data.error=upload_error` 拒绝，不接受后续分片。WebSocket 上传仅接受 `upload_mode="chunked"` 与正整数 `total_chunks`（单文件用 `total_chunks=1`），旧 `upload_data` 已退役并返回 `unknown_message_type`；传前缓存命中允许零分片传输。该字段不是请求级路由；检查位于 `src/api/websocket_handler.py` 的上传准入及 `src/core/task_manager.py:create_task`。
- **缓存隔离**: 缓存 key 按 `(file_hash, engine)` 精确查询（跨引擎回退已于 #79 移除；`+nospk` 精确未命中时仅回退到同配方即同 `run` 与 `wa` 的 diarized 行做出口投影且不回写）；`engine` 维按固定顺序 `run → wa → nospk` 折运行配方 / word_align / diarize 状态（`qwen3+run:<recipe>+wa:<lang>+nospk` 形态，见 `src/core/database.py`），折维参数统一走 `database.cache_params_for(task)`（word_align 维读 `options.word_align` 非 config，且 `output_format=srt` 强制降 +wa；写入用 `cache_save_engine_for` 对齐失败时降 +wa 防毒化，见 pipeline 5.5 词级时间戳节）。

现状全貌、Runtime、池 dispatch、后处理 pipeline、diarize 开关：`docs/开发/ASR引擎架构.md`。定案 `docs/开发/2026-06-10-diarize开关API-设计定案.md`；ORT-CUDA `docs/开发/gpu加速/2026-05-22-ORT-CUDA-diarize-backend.md`；池 `docs/开发/gpu加速/2026-05-23-CUDA并发突破.md`；word_align `docs/开发/gpu加速/2026-06-16-Qwen3-word-align显存PoC与落地计划.md`、`docs/开发/gpu加速/2026-06-16-word-align显存安全-评审定案与落地计划.md`。

### ⚠️ Qwen3 worker audio 转换的边界

`tests/unit/test_qwen3_worker_skip_ffmpeg_for_sherpa.py::TestSherpaSupportedFormatsSkipFfmpeg.test_sherpa_supported_extension_skips_convert_to_wav` 锁定 `audio_io` / `librosa` 可直读格式（WAV/FLAC/OGG/MP3/Opus，常量名保留 `SHERPA_SUPPORTED_EXTENSIONS`）跳过 ffmpeg；勿为统一而全量转码，原因见该测试 docstring 与 `docs/开发/archive/spk-over-detect-归因调研结果.md`。

## 关键架构决策

**为什么不用 ABC / factory / contract test 抽象**（决策档案: `docs/开发/archive/重构计划-ASR引擎抽象.md`）:

PR1 设计阶段曾计划 ABC 抽象 + factory + contract test 体系（PR2 触发），实际工程化（PR2-4）后判定**过度设计**。当前"全局唯一引擎实例 + 薄 dispatch 路由 + per-engine config 隔离"模式已支撑 2 个引擎 + 后处理 pipeline + runtime-aware 池 dispatch（in-proc / multi-process 两套）等复杂需求，工程复杂度更低，第三个引擎接入再触发抽象不迟。

## 加新引擎的步骤
1. 在 `src/core/` 加 `<engine>_transcriber.py`，提供 `get_<engine>_transcriber()` 单例工厂（或 pool wrapper，参考 `qwen3_pool_transcriber.py`）
2. 在 `src/core/transcriber_dispatch.py` 的 `resolve_transcriber()` 加 `if name == "<engine>": ...` 分支
3. 加 unit test 到 `tests/unit/test_transcriber_dispatch.py`
4. 跑 parity 确认 FunASR + Qwen3 既有路径无回归

## 加新 diarize backend 的步骤
1. 在 `src/core/qwen3/diarize_*.py` 加新文件，暴露 `run_diarization_<backend>(audio_path, ..., num_speakers, cluster_threshold, ...) -> list[dict]`，输出 schema 与 `src/core/qwen3/diarize.py:run_diarization` 一致（`[{"start", "end", "speaker"}, ...]`；现役实现为 `diarize_ort.py` 的 `ort_cpu` / `ort_cuda`）
2. 在 `src/core/qwen3/diarize.py:run_diarization()` 加 backend 分支（`run_diarization_dispatched()` 为兼容转发入口）
3. 在 `src/core/runtime.py` 的 `_DIARIZE_BACKENDS` 白名单登记新 backend 名，并在对应 `RuntimeEnvironment.recommend_diarize_backend()` 实现里返回（如果新 backend 是某 runtime 默认）
4. 单测 mock ORT session 验证 backend 行为（参考 `tests/unit/test_diarize_ort_backend.py`），integration 加 parity 测试（`tests/integration/test_diarize_ort_parity.py`）

# Config 体系（2026-05-22 治理后）

`src/core/config.py` 是单一 source of truth, Pydantic schema + 4 层优先级 + runtime-aware sentinel.

## 优先级链

```
defaults < config.json < FUNASR_PROFILE < FUNASR_* env
```

每层只填上层留空的字段; 显式覆盖永远胜出. 启动日志会列出"FUNASR_PROFILE=X applied. 覆盖字段(N): ..."防止"我明明 config.json 写了 X 怎么变 Y"的惊讶感.

PROFILE / auto sentinel / vendor / fail-fast / 切引擎手册：`docs/开发/Config体系.md`。部署切引擎也见 `docs/部署.md`。

## 加 config 字段的步骤

1. `Qwen3Config` (或对应 BaseModel) 加字段 + 默认值 + docstring
2. `_apply_env_overrides` 加一行 `_override_if_set(...)` 注入 env
3. 如有"运行时感知"需求 → 默认值用 `"auto"` sentinel + 在 `_resolve_auto_sentinels` model_validator 加分支
4. 如有平台/环境 profile 差异 → 加到 `PROFILES[<profile_name>]`
5. unit test 覆盖默认值 / env override / profile / "auto" 解析 (mock detect_runtime)

# 任务队列与高负载

- 队列满时回滚 `self.tasks`，避免遗留 PENDING 任务；锁定测试：`tests/unit/test_task_manager_queue_resilience.py::TestQueueFullRollback.test_queue_full_rolls_back_self_tasks`。
详见 `docs/开发/任务队列与可观测性.md`、`docs/开发/2026-06-16-高负载队列机制-止血修复计划.md`、`docs/开发/2026-06-16-异步轮询契约-设计定案与落地计划.md`、`docs/开发/2026-06-17-P4小硬化-A1缓存sizecap-A2孤儿文件-落地计划.md`。

# 可观测性

ws 握手必须穿透 HTTP 端点处理；根路径升级由 `tests/unit/test_http_endpoints_live.py::test_live_health_metrics_and_ws_upgrade` 锁定（事故背景：`docs/开发/2026-06-17-根路径ws握手被HTML状态页劫持-事故retro.md`）。
详见 `docs/开发/任务队列与可观测性.md`、`docs/开发/2026-06-16-可观测性仪表盘与测试加固-设计定案与落地计划.md`、`docs/开发/2026-06-17-根路径ws握手被HTML状态页劫持-事故retro.md`。

# DB 缓存

**⚠️ SQLite cutoff 字符串比较**：cutoff 用 `strftime("%Y-%m-%d %H:%M:%S")` 与 `CURRENT_TIMESTAMP` 对齐；该场景勿用 `isoformat()`（`T` 与空格的字典序会误判）。锁定测试：`tests/unit/test_database_cache_sizecap.py::TestTimestampRegression.test_boundary_row_newer_than_cutoff_is_kept`。
详见 `docs/开发/任务队列与可观测性.md`、`docs/开发/2026-06-17-P4小硬化-A1缓存sizecap-A2孤儿文件-落地计划.md`。

# 部署约定

生产目标是 Mac Studio（`mac_prod`：`qwen3` + `mlx` + `ort_cpu`，`pool_size=1`；FunASR 保留为回滚与 CPU 路径）；Linux + NVIDIA CUDA 是受支持路径（Qwen3，`cuda_prod`/`cuda_dev`），见 `docs/部署.md`。**不要调用全局 `docker-deploy` skill**。
prod/dev 隔离与启停见 `docs/部署.md`。
