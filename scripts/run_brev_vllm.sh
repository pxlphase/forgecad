#!/usr/bin/env bash
# ForgeCAD Studio v3.0 - NVIDIA Brev vLLM Server Runner
# Run this directly on your NVIDIA Brev GPU VM (RTX PRO 6000 96GB or A100)
#
# Usage:
#   chmod +x scripts/run_brev_vllm.sh
#   ./scripts/run_brev_vllm.sh [model_name] [port]
#
set -euo pipefail

MODEL="${1:-Qwen/Qwen2.5-Coder-7B-Instruct}"
PORT="${2:-8000}"
API_KEY="${OPENAI_API_KEY:-forgecad-secret}"

echo "============================================================"
echo "ForgeCAD Studio v3.0 - NVIDIA Brev vLLM Model Server"
echo "Model:       $MODEL"
echo "Port:        $PORT"
echo "API Key:     $API_KEY"
echo "============================================================"

# Check GPU presence
if command -v nvidia-smi &>/dev/null; then
    echo "[+] NVIDIA GPU Detected:"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
    echo "[!] Warning: nvidia-smi not found in PATH."
fi

# Launch vLLM OpenAI-compatible server
echo "[*] Launching vLLM OpenAI-compatible endpoint..."
exec vllm serve "$MODEL" \
    --port "$PORT" \
    --api-key "$API_KEY" \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.90 \
    --trust-remote-code
