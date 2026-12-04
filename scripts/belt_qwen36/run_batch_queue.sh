#!/usr/bin/env bash
# Never-stop Qwen3.6 BELT runs in batch, one after another.
#
#   GPU=0 setsid nohup bash scripts/belt_qwen36/run_batch_queue.sh <queue-file> > log 2>&1 &
#
# Each queue line is "<dataset> <seed>". gen (vLLM) writes the runs and forced
# answers; force only redoes the forced answers of a finished gen; free writes full
# answers at the same points; score (reader
# and truncated backbone) writes results.json and metrics.json and needs two GPUs:
# SCORE_GPUS=0,1. Finished stages are skipped, so a queue can be restarted.
# STAGES="gen force" leaves scoring for later.
set -uo pipefail
QUEUE=$1
ROOT=${BELT_QWEN36_EVAL:-/mnt/data/users/vlad.smirnov/belt_qwen36/eval}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
# shellcheck disable=SC1091
source "$ROOT/env_eval.sh"
export TOKENIZERS_PARALLELISM=false
cd "$REPO"
POLICY=$ROOT/policies/belt_b_qvrs_l04.json
declare -A DONE=([gen]=rows.jsonl [force]=forced_tail.jsonl [free]=free_tail.jsonl [score]=metrics.json)
while read -r dataset seed extra; do
    [[ -z "${dataset:-}" || "$dataset" == \#* ]] && continue
    out="$ROOT/runs/$dataset/natural/seed$seed"
    mkdir -p "$out"
    for stage in ${STAGES:-gen force score}; do
        if [ -f "$out/${DONE[$stage]}" ]; then
            echo "=== $(date +%F_%T) skip $stage $dataset seed$seed"
            continue
        fi
        echo "=== $(date +%F_%T) start $stage $dataset seed$seed"
        gpus=${GPU:-0}
        [ "$stage" = score ] && gpus=${SCORE_GPUS:-0,1}
        # shellcheck disable=SC2086
        CUDA_VISIBLE_DEVICES=$gpus "$PY" scripts/belt_qwen36/never_stop_batch.py --stage $stage \
            --config "config/experiments/belt/qwen36/${dataset}_qwen36.yaml" \
            --policy "$POLICY" --seed "$seed" --out "$out" \
            $extra >> "$out/log_$stage.txt" 2>&1 < /dev/null
        status=$?
        echo "=== $(date +%F_%T) end $stage $dataset seed$seed status=$status"
        [ $status -ne 0 ] && break # later stages need this one
    done
done < "$QUEUE"
echo "=== $(date +%F_%T) queue finished"
