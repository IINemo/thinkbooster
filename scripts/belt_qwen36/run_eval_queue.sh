#!/usr/bin/env bash
# Run Qwen3.6 BELT evaluation jobs one after another on a two-GPU host.
#
#   setsid nohup bash scripts/belt_qwen36/run_eval_queue.sh <gpu-pair> <queue-file> > log 2>&1 &
#
# <gpu-pair> is "0,1": vLLM generates on the first GPU, the truncated backbone
# and the reader score on the second. Each queue line is
# "<dataset> <policy-tag> <seed> [extra hydra overrides...]": <dataset> names
# config/experiments/belt/qwen36/<dataset>_qwen36.yaml and <policy-tag> names
# $BELT_QWEN36_EVAL/policies/<policy-tag>.json. A finished run (metrics.json
# present) is skipped, so a queue can be restarted after a failure.
#
# The environment ($BELT_QWEN36_EVAL/env_eval.sh) is the belt-qwen36 venv
# (vLLM 0.31, Transformers 5) plus ThinkBooster's runner dependencies in an
# overlay directory and a sitecustomize shim that lets lm-polygraph import
# under Transformers 5 (see reports/belt_tutorial/DEVELOPMENT_PROCESS.md).
set -uo pipefail

GPUS=$1
QUEUE=$2
ROOT=${BELT_QWEN36_EVAL:-/mnt/data/users/vlad.smirnov/belt_qwen36/eval}
REPO=$(cd "$(dirname "$0")/../.." && pwd)

# shellcheck disable=SC1091
source "$ROOT/env_eval.sh"
export CUDA_VISIBLE_DEVICES=$GPUS
export TOKENIZERS_PARALLELISM=false
cd "$REPO"

while read -r dataset tag seed extra; do
    [[ -z "${dataset:-}" || "$dataset" == \#* ]] && continue
    out="$ROOT/runs/$dataset/$tag/seed$seed"
    # results.json is rewritten after every chunk; metrics.json only at the end.
    if [ -f "$out/metrics.json" ]; then
        echo "=== $(date +%F_%T) skip $dataset $tag seed$seed (done)"
        continue
    fi
    mkdir -p "$out"
    echo "=== $(date +%F_%T) start $dataset $tag seed$seed on GPUs $GPUS"
    # shellcheck disable=SC2086
    "$PY" scripts/run_tts_eval.py \
        --config-path "$REPO/config" \
        --config-name "experiments/belt/qwen36/${dataset}_qwen36" \
        strategy.policy_path="$ROOT/policies/$tag.json" \
        system.seed="$seed" \
        hydra.run.dir="$out" \
        $extra >> "$out/stdout.log" 2>&1
    status=$?
    echo "=== $(date +%F_%T) end $dataset $tag seed$seed status=$status"
done < "$QUEUE"
echo "=== $(date +%F_%T) queue $QUEUE finished"
