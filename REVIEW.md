# 审查指南

## 风险等级
权威锚点：`AGENTS.md` 的 `risk-tier: personal`。通用档位 P1 阻断红线以 Gate 平台权威定义为准。

## 领域不变式与外部契约
- 上传请求仅接受 `upload_mode="chunked"` 与正整数 `total_chunks`（单文件用 `total_chunks=1`），旧 `upload_data` 已退役并返回 `unknown_message_type`；省略 `engine` 使用实例默认引擎，显式指定不一致时在 `upload_request` 阶段以 `upload_error` 拒绝，不能继续接收分片（传前缓存命中允许零分片传输）。
- 缓存按文件哈希和引擎标签精确查询（`+run:<recipe>` / `+wa:<lang>` / `+nospk` 固定顺序 `run → wa → nospk`；无跨引擎回退，`+nospk` 仅允许同配方（同 `run` 与 `wa`）diarized 行出口投影且不回写）。word_align 与 diarize 折维须读任务选项，SRT 和对齐失败时降维规则须与写入一致。
- 配置优先级为 defaults < config.json < profile < 环境变量；显式覆盖优先。FunASR 路径改动须跑 parity。
- 队列满时回滚任务记录；根路径 WebSocket 握手须穿透 HTTP 端点。
- 更换说话人分离模型前运行 `scripts/_remote_intro_turn_regression.py`；快速轮流介绍被合并的问题尚未修复，不能把已知失败视作通过。

## 真实静默失败
- SQLite 时间戳 cutoff 若用 ISO 格式的 `T`，与数据库空格格式字符串比较会误判；检查边界行保留测试及格式。
- Qwen3 对 `audio_io` / `librosa` 可直读格式（WAV/FLAC/OGG/MP3/Opus，常量名保留 `SHERPA_SUPPORTED_EXTENSIONS`）全量预转码会改变聚类/分离结果；检查跳过 ffmpeg 的格式覆盖（`tests/unit/test_qwen3_worker_skip_ffmpeg_for_sherpa.py`）。
- 缓存对齐失败仍按成功的 word_align 维写入会污染后续命中；检查写入降维及精确引擎隔离。

## 高风险 PR：Diff 外业务假设变更单范例
- 假设：从请求可指定任意引擎改为必须匹配实例引擎；影响上传客户端。
- 上线前置/不可逆副作用：客户端先迁移到匹配引擎；不匹配请求被拒，客户端须重新提交。
- 确定性断言：上传准入测试断言 `upload_mode="chunked"` 请求（含 `total_chunks=1` 与多分片）在引擎不匹配时于 `upload_request` 阶段返回 `upload_error` 且不接收后续分片，旧 `upload_data` 返回 `unknown_message_type`；旧行为失败、新行为通过。
