#!/usr/bin/env bash
# Never-stop Qwen3.6 BELT runs on two generation lanes, then scoring, replay and the live run.
#
#   setsid nohup bash scripts/belt_qwen36/run_batch_lanes.sh > log 2>&1 &
#
# Generation needs one GPU (vLLM), scoring needs both (reader on GPU 0,
# backbone on GPU 1), so the two GPUs generate in parallel first:
#   lane 0: MATH-500 (waits for a generation already running), AIME seeds 3-4
#   lane 1: Minerva Math, AIME seeds 1-2
# then every run is scored, every policy replayed, and the live MATH-500 run starts.
set -uo pipefail
ROOT=${BELT_QWEN36_EVAL:-/mnt/data/users/vlad.smirnov/belt_qwen36/eval}
REPO=$(cd "$(dirname "$0")/../.." && pwd)
# shellcheck disable=SC1091
source "$ROOT/env_eval.sh"
export TOKENIZERS_PARALLELISM=false
cd "$REPO"
POLICY=$ROOT/policies/belt_b_qvrs_l04.json

run_stage() {  # <stage> <gpus> <dataset> <seed>
    local out="$ROOT/runs/$3/natural/seed$4"
    local done_file
    done_file=$([ "$1" = gen ] && echo rows.jsonl || echo metrics.json)
    mkdir -p "$out"
    [ -f "$out/$done_file" ] && { echo "=== $(date +%F_%T) skip $1 $3 seed$4"; return; }
    echo "=== $(date +%F_%T) $1 $3 seed$4 on GPUs $2"
    CUDA_VISIBLE_DEVICES=$2 "$PY" scripts/belt_qwen36/never_stop_batch.py --stage "$1" \
        --config "config/experiments/belt/qwen36/$3_qwen36.yaml" --policy "$POLICY" \
        --seed "$4" --out "$out" >> "$out/log_$1.txt" 2>&1
    echo "=== $(date +%F_%T) $1 $3 seed$4 status=$?"
}

lane0() {
    while pgrep -f "[n]ever_stop_batch.py --stage gen --config config/experiments/belt/qwen36/math500" >/dev/null; do
        sleep 30
    done
    run_stage gen 0 math500 1
    run_stage gen 0 aime2025 3
    run_stage gen 0 aime2025 4
}
lane1() {
    run_stage gen 1 minerva 1
    run_stage gen 1 aime2025 1
    run_stage gen 1 aime2025 2
}
lane0 & lane1 &
wait
pkill -9 -f "[V]LLM::EngineCore" 2>/dev/null
sleep 5
for spec in "math500 1" "minerva 1" "aime2025 1" "aime2025 2" "aime2025 3" "aime2025 4"; do
    # shellcheck disable=SC2086
    run_stage score 0,1 $spec
done
mkdir -p "$ROOT/replay"
for d in math500 minerva; do
    "$PY" scripts/belt_qwen36/replay_policies.py --runs "$ROOT/runs/$d/natural/seed1" \
        --policies "$ROOT/policies" --out "$ROOT/replay/$d.json" > "$ROOT/replay/$d.txt" 2>&1
done
"$PY" scripts/belt_qwen36/replay_policies.py --runs "$ROOT"/runs/aime2025/natural/seed{1,2,3,4} \
    --policies "$ROOT/policies" --out "$ROOT/replay/aime2025.json" > "$ROOT/replay/aime2025.txt" 2>&1
echo "=== $(date +%F_%T) replays written; starting the live MATH-500 run"
printf "%s\n" "math500 belt_b_qvrs_l04 1" > "$ROOT/queue_live.txt"
bash scripts/belt_qwen36/run_eval_queue.sh 0,1 "$ROOT/queue_live.txt"
