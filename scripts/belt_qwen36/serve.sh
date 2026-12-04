#!/usr/bin/env bash
# Serve Qwen3.6-35B-A3B with BELT early stopping behind an OpenAI-compatible API.
#
#   pip install -r scripts/belt_qwen36/requirements.txt
#   pip install --no-deps lm-polygraph==0.7.0
#   bash scripts/belt_qwen36/serve.sh          # http://localhost:8001/v1
#
# Two 48 GB GPUs: vLLM generates on the first, BELT reads along on the second.
# The probe comes from Hugging Face, the policy from examples/. BELT's reader code
# is cloned and patched for Qwen3.6 once, into $BELT_DIR.
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
BELT_DIR=${BELT_DIR:-$HOME/.cache/thinkbooster/BELT-qwen36}
PYTHON=${PYTHON:-python}

if [ ! -d "$BELT_DIR" ]; then
    git clone -q https://github.com/EdisonNi-hku/BELT.git "$BELT_DIR.new"
    git -C "$BELT_DIR.new" checkout -q 700948b5f93ad1f40ab46589c5d4399c21275e1a
    "$PYTHON" "$REPO/scripts/belt_qwen36/apply_belt_patch.py" "$BELT_DIR.new"
    mv "$BELT_DIR.new" "$BELT_DIR"
fi

# compat: lets lm-polygraph import under Transformers 5, which Qwen3.6 needs.
export PYTHONPATH="$REPO/scripts/belt_qwen36/compat:$BELT_DIR/scripts/source_variants/olmo_belt:$BELT_DIR:$REPO${PYTHONPATH:+:$PYTHONPATH}"
export RL_PROMPT_CONTRACT=qwen3.6-35b-a3b-fp8-native-thinking-v1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
# Without this, fragmentation fills the GPU that BELT reads on.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export BELT_MODEL=Qwen/Qwen3.6-35B-A3B-FP8
export BELT_POLICY_PATH=${BELT_POLICY_PATH:-$REPO/examples/belt-policy-qwen36.json}
export PORT=${PORT:-8001}
cd "$REPO"
exec "$PYTHON" service_app/main.py
