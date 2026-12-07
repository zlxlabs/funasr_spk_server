#!/usr/bin/env bash
# 启动 Qwen3-ASR vLLM 侧车服务 (供 funasr_spk_server asr_backend=vllm 调用)
# 默认复用 ~/vllm/.venv; 可通过环境变量覆盖模型路径、注册名、端口和显存占比:
#   VLLM_VENV=~/vllm/.venv VLLM_MODEL=/path/to/Qwen3-ASR-1.7B VLLM_SERVED_MODEL_NAME=Qwen/Qwen3-ASR-1.7B \
#     VLLM_PORT=8000 VLLM_GPU_MEM_UTIL=0.48 bash scripts/start_vllm_asr.sh
set -euo pipefail

VLLM_VENV="${VLLM_VENV:-$HOME/vllm/.venv}"
VLLM_MODEL="${VLLM_MODEL:-Qwen/Qwen3-ASR-1.7B}"
VLLM_SERVED_MODEL_NAME="${VLLM_SERVED_MODEL_NAME:-$VLLM_MODEL}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_GPU_MEM_UTIL="${VLLM_GPU_MEM_UTIL:-0.48}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-2048}"
VLLM_MAX_NUM_SEQS="${VLLM_MAX_NUM_SEQS:-32}"

exec "$VLLM_VENV/bin/vllm" serve "$VLLM_MODEL" \
  --served-model-name "$VLLM_SERVED_MODEL_NAME" \
  --host "$VLLM_HOST" \
  --port "$VLLM_PORT" \
  --gpu-memory-utilization "$VLLM_GPU_MEM_UTIL" \
  --max-model-len "$VLLM_MAX_MODEL_LEN" \
  --max-num-seqs "$VLLM_MAX_NUM_SEQS"
