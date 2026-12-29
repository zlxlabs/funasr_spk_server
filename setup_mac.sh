#!/bin/bash
# macOS 一键环境配置脚本
#
# 完整部署文档（含 prod PM2 / dev 前台、为什么不能 Docker 等）见：
#   docs/部署.md
#
# 本脚本仅做开发环境一次性 setup，生产部署不会调用此脚本。

set -e

echo "=== FunASR 转录服务器 macOS 环境配置 ==="

if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
    echo "此脚本仅适用于原生 Apple Silicon shell；其他平台请参阅 docs/部署.md。" >&2
    exit 1
fi

# 1. 检查 Homebrew
if ! command -v brew &> /dev/null; then
    echo "❌ 请先安装 Homebrew：https://brew.sh/"
    exit 1
fi

# 2. Install system dependencies.
echo "→ 安装系统依赖..."
brew update
brew install python@3.12 ffmpeg

# 3. Verify Python.
python3.12 --version

# 4. Create the development environment.
echo "→ 创建 Python 虚拟环境..."
python3.12 -m venv venv

# 5. Install the Apple Silicon runtime dependencies.
echo "→ 安装依赖（约 3-5 分钟）..."
venv/bin/python -m pip install --upgrade pip
venv/bin/python -m pip install -r requirements-mac.txt

# 6. 准备运行时目录
echo "→ 创建必要目录..."
mkdir -p models uploads temp logs data

# 7. .env 提示
if [ ! -f ".env" ]; then
    echo "→ 复制 .env.example 为 .env（默认关闭通知与认证）"
    cp .env.example .env
    echo "  如需开启通知或认证，请先在 .env 中配置对应的 FUNASR_WEBHOOK_URL 或 FUNASR_AUTH_SECRET_KEY"
fi

echo ""
echo "=== ✅ 配置完成 ==="
echo ""
echo "下一步："
echo "  先按 docs/部署.md 的 Qwen3 MLX 部署节预取权重与说话人模型。"
echo "  开发模式（前台直跑）: FUNASR_PROFILE=mac_dev FUNASR_DEFAULT_ENGINE=qwen3 FUNASR_QWEN3_ASR_BACKEND=mlx venv/bin/python run_server.py"
echo "  如需 FunASR 回滚: venv/bin/python -m pip install -r requirements-cpu.txt"
echo "详细部署文档见 docs/部署.md"
