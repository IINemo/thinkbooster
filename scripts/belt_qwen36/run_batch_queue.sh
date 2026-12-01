#!/usr/bin/env bash
# Never-stop Qwen3.6 BELT runs in batch, one benchmark after another, on GPUs 0 and 1.
#
#   setsid nohup bash scripts/belt_qwen36/run_batch_queue.sh <queue-file> > log 2>&1 &
#
# Each queue line is "<dataset> <seed>". Generation (vLLM on GPU 0) writes
# rows.jsonl and forced.jsonl; scoring (reader on GPU 0, backbone on GPU 1)
# then writes results.json and metrics.json. Finished stages are skipped.
set -uo pipefail
QUEUE=$1
ROOT=${BELT_QWEN36_EVAL:-/mnt/data/users/vlad.smirnov/belt_qwen36/eval}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
# shellcheck disable=SC1091
source "$ROOT/env_eval.sh"
export CUDA_VISIBLE_DEVICES=0,1 TOKENIZERS_PARALLELISM=false
cd "$REPO"
POLICY=$ROOT/policies/belt_b_qvrs_l04.json
while read -r dataset seed extra; do
    [[ -z "${dataset:-}" || "$dataset" == \#* ]] && continue
    out="$ROOT/runs/$dataset/natural/seed$seed"
    mkdir -p "$out"
    cfg="config/experiments/belt/qwen36/${dataset}_qwen36.yaml"
    for stage in gen score; do
        done_file=$([ $stage = gen ] && echo rows.jsonl || echo metrics.json)
        if [ -f "$out/$done_file" ]; then
            echo "=== $(date +%F_%T) skip $dataset seed$seed $stage"
            continue
        fi
        echo "=== $(date +%F_%T) $stage $dataset seed$seed"
        # shellcheck disable=SC2086
        "$PY" scripts/belt_qwen36/never_stop_batch.py --stage $stage --config "$cfg" \
            --policy "$POLICY" --seed "$seed" --out "$out" $extra >> "$out/log_$stage.txt" 2>&1
        echo "=== $(date +%F_%T) $stage $dataset seed$seed status=$?"
        # Leftover vLLM engine processes would hold GPU 0.
        pkill -9 -f "[V]LLM::EngineCore" 2>/dev/null
        sleep 5
    done
done < "$QUEUE"
echo "=== $(date +%F_%T) queue finished"
