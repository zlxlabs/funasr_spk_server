# FunASR SPK Server — 多引擎语音转录 + 说话人识别服务

多引擎（FunASR / Qwen3）音视频转录服务器，支持说话人识别（diarization）、词级时间戳，提供 JSON 和 SRT 两种输出格式。**引擎与各项转录选项均通过 WebSocket `upload_request` 字段按部署 / 请求指定**。

> 项目代号 `funasr_spk_server` 源于初代单引擎（FunASR）实现，现已演进为多引擎架构——**代号保留，不代表仅支持 FunASR**。

🍎 **Mac Studio 是当前生产目标**；另提供 Linux NVIDIA CUDA、Windows NVIDIA CUDA 与 Windows/Linux CPU 安装入口。

## 功能特性

- ✅ 多种音视频格式（wav / mp3 / mp4 / m4a / flac / webm 等）
- ✅ 自动说话人识别与分离 + 精确到毫秒的时间戳
- ✅ 双输出格式：JSON（合并说话人）& SRT（原始分割）
- ✅ **双 ASR 引擎，按硬件选**（FunASR / Qwen3，见[引擎选型](#引擎选型按硬件)）
- ✅ 词级时间戳（qwen3，per-request 开关）
- ✅ 结构化 `terms` 术语提示：FunASR 作为 hotword，Qwen3 作为服务端控制的 context；空列表零影响
- ✅ `/capabilities` 能力探针与 `scripts/doctor.py --json` 只读部署诊断
- ✅ WebSocket 实时通信 + 任务队列 + 高负载准入控制
- ✅ 异步轮询契约（批量 `task_status_batch`，根治高负载 300s 超时）
- ✅ 按 `(file_hash, engine)` 精确查找、默认支持跨引擎回退的智能缓存，相同文件可秒回
- ✅ 可观测性：同端口 `/health`（存活探针）+ `/metrics`（Prometheus 指标）
- ✅ 企微机器人通知 + JWT 认证

## 文档导航

README 只讲「是什么 + 怎么快速跑起来」，详细内容在 `docs/`（一处权威，避免重复）：

| 想做什么 | 看这里 |
|---|---|
| 📂 文档总索引 | [docs/README.md](docs/README.md) |
| 🖥️ 单文件本机 CPU 转录（无服务） | [docs/CLI.md](docs/CLI.md) |
| 🔌 Protocol reference：消费方协议正本（WebSocket 协议 / 上传 / 输出格式 / 异步轮询 / 故障排除；`capabilities` / `terms` / `capability_id`） | [docs/使用/客户端交互指南.md](docs/使用/客户端交互指南.md) |
| 🚀 部署（Mac 生产 PM2 / Linux CUDA / doctor 验收） | [docs/部署.md](docs/部署.md) |
| 🧩 服务端实现细节（状态机 / 并发控制 / 消息规格） | [docs/开发/Server-Client 交互协议.md][server-protocol] |
| ⚙️ 架构 / 配置体系 / 引擎与池 / 加新引擎 | [CLAUDE.md](CLAUDE.md) |
| 🔧 配置项全集 | `.env.example`（env 权威）+ `config.json` |

两份协议文档均使用中文文件名；检索请用 `capabilities` / `terms` / `capability_id` 等关键词，不要按 `protocol.md` 等英文文件名查找。

[server-protocol]: docs/开发/Server-Client%20交互协议.md

## 架构概览

```
WebSocket Handler ──▶ Task Manager ──▶ ASR Engine (dispatch)
  (协议/上传)          (队列/并发)        FunASR / Qwen3
       │                   │                   │
   Auth & 校验         Database(缓存)      File Manager
```

- **引擎准入**：实例引擎由 `transcription.default_engine` 锁定；`upload_request.engine` 省略时使用该默认值，显式指定其他引擎会在传输分片前以 `upload_error` 拒绝。请求字段不是引擎路由；完整规则见[客户端交互指南](docs/使用/客户端交互指南.md)「引擎选择与缓存行为」。
- **引擎实现**：FunASR（`funasr_transcriber.py`，Paraformer-zh + cam++，支持热池与批化加速补丁）/ Qwen3（`qwen3_pool_transcriber.py`，支持 `gguf` / `mlx` / `vllm` 三种 ASR 后端；各平台共用 ONNX Runtime 说话人区分）。有旧 `sherpa` 配置的实例请参阅[部署迁移说明](docs/部署.md#qwen3-说话人分离迁移)。
- 架构、配置体系、池 dispatch、后处理 pipeline 等权威细节见 [CLAUDE.md](CLAUDE.md)。

## 快速开始

### 环境要求

- Mac 生产：macOS 13+（Apple Silicon）；CUDA 路径要求兼容的 NVIDIA 驱动、CUDA 与 cuDNN
- Python 3.12 + FFmpeg（确保 `ffmpeg` 和 `ffprobe` 在 `PATH`）
- 8GB+ 内存（推荐 16GB）；首次运行自动下载模型（~2GB）

### 安装与运行

克隆后在仓库根目录创建新虚拟环境：macOS/Linux 用 `python3.12 -m venv venv`，Windows PowerShell 用 `py -3.12 -m venv venv`。然后按平台执行一条安装命令：

| 平台 | 安装命令 |
|---|---|
| macOS Apple Silicon（Qwen3 MLX） | `venv/bin/python -m pip install -r requirements-mac.txt`（本地开发也可运行 `bash setup_mac.sh`） |
| Linux NVIDIA CUDA（Qwen3 vLLM 侧车 + ORT CUDA） | `venv/bin/python -m pip install -r requirements-cuda.txt` |
| Windows NVIDIA CUDA（Qwen3 GGUF + ORT CUDA） | `.\venv\Scripts\python.exe -m pip install -r requirements-cuda.txt` |
| Windows/Linux CPU（FunASR） | `venv/bin/python -m pip install -r requirements-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu torchaudio==2.8.0+cpu`（Windows 将解释器替换为 `.\venv\Scripts\python.exe`） |

`pip install -r requirements.txt` 保留为 CPU + 开发工具的兼容入口。CUDA 环境不要使用该入口；需要词级时间戳时按[部署指南](docs/部署.md#qwen3-词级时间戳-word_align-mms-300m-ctc-fa)单独安装对齐器。

从 `.env.example` 复制 `.env`，按[部署指南](docs/部署.md#按平台安装)指定引擎和准备模型，再用同一虚拟环境的 Python 运行 `run_server.py`。不要在启动时等待首次模型下载。

### 接入客户端

上传统一使用分片协议：`connect → upload_request (upload_mode="chunked", total_chunks >= 1) → upload_chunk`。小文件可以只发一片；缓存命中直接返回 `task_complete`，队满则退避后重发 `finalize_upload`，不用重传。字段、示例与 `task_status_batch` 批量轮询见 **[客户端交互指南](docs/使用/客户端交互指南.md)**；使用 `terms` 前请按指南完成 capabilities/connected 预检。

`upload_request.data.terms` 是可选的结构化术语列表。服务端会规范化并校验；空列表不改变识别行为。有效术语不会读取普通缓存，以免把带术语结果误当成普通结果；响应 metadata 会回显 `terms_count` 与引擎相关的 `context_applied`。FunASR hotword、Qwen3 context、缓存与错误契约见[客户端指南](docs/使用/客户端交互指南.md)和[服务端协议][server-protocol]。

使用 `terms` 的客户端必须遵循[客户端交互指南](docs/使用/客户端交互指南.md)「能力协商」节中的唯一 fail-closed 条件，完成 capabilities/connected 预检；此处不重复定义预检规则。

## 引擎选型（按硬件）

部署时由 profile / `FUNASR_DEFAULT_ENGINE` 锁定一个引擎，运行时全局唯一：

| 引擎 | 后端 / 推荐硬件 | 准确度 | 60min 实测速度（带说话人） | 并发模型 | 默认所在 profile |
|------|------------------|--------|----------------------------|----------|------------------|
| **`qwen3`**<br>(Qwen3-ASR-1.7B + pyannote/TitaNet) | **Apple Silicon (`mlx` + `ort_cpu`)** / **NVIDIA CUDA (`vllm` + `ort_cuda`)** / 兼容 `gguf` | **最高** | M1 Max **`86.5× RT`**（41.6s）；RTX 3060 12G **`48.7× RT`**（73.9s，核心并行 `77.2×`） | `qwen3_pool_size`（默认 1；单任务内部已批解码打满 GPU） | `mac_prod` / `cuda_prod` / `cuda_dev`（Mac 开发需显式选择 `mlx`） |
| **`funasr`**<br>(Paraformer-zh + cam++) | **Mac Studio / CPU**（也支持 Apple Silicon MPS） | 高 | M1 Max **`85.1× RT`**（42.3s） | `max_concurrent_tasks` 多进程热池（`worker_max_tasks` 有界复用） | `mac_dev` + 裸 config 兜底 |

### 实测性能基准（2026-12，60 分钟真实中文播客）

| 硬件平台 | 引擎与后端配置 | 模式 | 优化前 | 优化后 | 实时倍率 / RTF |
|---|---|---|---|---|---|
| **Mac Studio (M1 Max 64G)** | `qwen3`（`mlx` Q8 + B=16） | 纯转写（`diarize=false`） | ~450s (~8×) | **`18.7s`** | **192× RT** (`0.0052`) |
| **Mac Studio (M1 Max 64G)** | `qwen3`（`mlx` + `ort_cpu` step=2s） | **全流程带说话人**（已上生产） | ~450s (~8×) | **`41.6s`** | **86.5× RT** (`0.0116`) |
| **Mac Studio (M1 Max 64G)** | `funasr`（`b=1200/t=120` + 批化补丁） | **全流程带说话人** | 122.0s (29.5×) | **`42.3s`** | **85.1× RT** (`0.0118`) |
| **RTX 3060 12GB (CUDA)** | `qwen3`（`vllm` BF16，32 并发） | 纯转写（`diarize=false`） | ~165s (~22×) | **`30.8s`** | **117.1× RT** (`0.0085`) |
| **RTX 3060 12GB (CUDA)** | `qwen3`（`vllm` BF16 + `ort_cuda` step=2s） | **全流程带说话人** | ~170s (~21×) | **`73.9s`**（核心并行 **`46.7s`**） | **48.7× / 77.2× RT** |

> 注：RTX 3060 12GB 实测是在同卡已常驻 3.61 GiB 其他服务条件下完成（0 OOM，显存稳态 11.2 GiB / 12 GiB）；`73.9s` 中含 ~12s 旧 i7 CPU 静音切点对齐耗时。81.4 分钟真实直播（`260118-曹大直播.mp3`）纯 vLLM ASR `42.2s`（115.7× RT）、全流程带说话人 `107.6s`（45.4× RT，较优化前 `227.4s` 提速 2.11×）。

> FunASR 生产部署使用 Mac Studio / CPU 路径；CUDA 部署请使用 Qwen3 profile，不要将 `FUNASR_DEVICE` 配置为 `cuda`。


## 可观测性

服务在 WebSocket 同端口暴露两个只读 HTTP 端点（零额外端口）：

```bash
curl http://<host>:<port>/health     # 存活探针: 200 healthy / 503 degraded (JSON)
curl http://<host>:<port>/capabilities # 当前 engine/runtime/features/capability_id
curl http://<host>:<port>/metrics    # Prometheus 文本: 队列深度/在途/错误率/缓存命中/EMA/VRAM
# 浏览器打开 http://<host>:<port>/  →  极简状态页 (自带, 每 3s 自刷, 零外部依赖)
```

- `/`（状态页）浏览器直接打开即可；绑 `0.0.0.0` 设了 token 时用 `http://host:端口/?token=xxx`。
- `/health` 裸放（只是死活）；客户端可在打转录前预检。
- `/metrics` 默认仅在显式绑 LAN/loopback 时裸放；`server.host=0.0.0.0` 时必须设 `FUNASR_METRICS_TOKEN`（否则拒绝，防全网段暴露），访问带 `?token=` 或 `Authorization`。
- `scripts/doctor.py --json` 可从任意当前工作目录运行，严格只读检查配置、provider、模型工件和目录可用性：退出码 `0`=正常、`1`=警告、`2`=错误。它不创建目录、不写配置、不启动服务；详见[部署指南](docs/部署.md)。
- 总开关 `FUNASR_METRICS_ENABLED`（默认 on）。设计与指标清单见 [docs/开发/2026-06-16-可观测性仪表盘与测试加固-设计定案与落地计划.md](docs/开发/2026-06-16-可观测性仪表盘与测试加固-设计定案与落地计划.md)。

## 测试

```bash
# 单元测试（Linux）；首次运行可自动创建测试 venv
bash scripts/gate-quality

# 已安装 CPU 与开发依赖的 venv 也可直接运行
venv/bin/python -m pytest tests/unit/

# 端到端真实模型测试（FunASR parity + Qwen3/FunASR ws e2e，需加载模型）
FUNASR_RUN_INTEGRATION=1 venv/bin/python -m pytest tests/integration/
```

测试约定（三层目录 / TDD / parity）见 [CLAUDE.md](CLAUDE.md) 测试约定章节。

## License

本项目以 **MIT** 协议开源，见 [LICENSE](LICENSE)。

集成的第三方源码(`src/core/vendor/qwen_asr_gguf/`,来自 [CapsWriter-Offline](https://github.com/HaujetZhao/CapsWriter-Offline),MIT)、依赖库与**模型权重**的许可见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

> ⚠️ 模型权重许可证与本仓库代码相互独立:其中 word_align 用的 **MMS-300M 为 CC-BY-NC-4.0(禁商用)**。本项目定位个人/非商业自用;商用前请逐一复核各模型卡条款。
