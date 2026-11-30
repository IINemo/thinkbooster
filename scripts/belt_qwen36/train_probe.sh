#!/bin/bash
# Train the Qwen3.6 BELT probe (BELT's OLMo reader recipe) on two GPUs.
#   ./train_probe.sh <reader_gpu> <backbone_gpu> <bank: recipe|capforced> <layer> <seed>
# Env:
#   BELT_TF32=1         run fp32 matmuls as TF32 (the reader dominates the step
#                       time; off reproduces BELT's numerics)
#   BELT_BENCH_STEPS=N  stop after N training chains at a checkpoint, into
#                       train/bench_*: measures seconds per chain before a
#                       multi-day run
# The run writes a mid-epoch checkpoint every 30 min and always passes
# --resume, so re-running the same command after a crash or a reboot continues
# where it stopped (BELT's s1_last.pt carries optimiser, selection state and
# RNG streams). --epoch-order canonical is required for mid-epoch resume.
# --hs-chunk-size 0 reads each chain in one backbone pass, as the smoke test
# did; chunking would go through the hybrid-attention cache path.
set -euo pipefail
source /mnt/data/users/vlad.smirnov/belt_qwen36/env.sh
READER_GPU=$1 BACKBONE_GPU=$2 BANK=$3 LAYER=$4 SEED=$5
BELT_DIR=${BELT_DIR:-$B/BELT_v3}
P=$B/prep
SNAP=/mnt/data/users/vlad.smirnov/hf_cache/hub/models--Qwen--Qwen3.6-35B-A3B-FP8/snapshots/c653bba46dfa06e9658dcc0b0dc87fe4685f14a2
TAG=${BANK}_L${LAYER}_s${SEED}$([ "${BELT_TF32:-0}" = 1 ] && echo _tf32 || true)
[ "$READER_GPU" != "$BACKBONE_GPU" ] || { echo "reader and backbone need different GPUs"; exit 2; }
EXTRA=()
if [ -n "${BELT_BENCH_STEPS:-}" ]; then
  TAG=bench_${TAG}_n${BELT_BENCH_STEPS}
  # --stop-after-step is only checked when a mid-epoch checkpoint is written,
  # so checkpoint every step (it is time-gated); these come last and win.
  EXTRA=(--stop-after-step "$BELT_BENCH_STEPS" --checkpoint-every-s 1)
fi
OUT=$P/train/$TAG
mkdir -p $OUT $P/logs
for f in $P/banks/fit_$BANK.jsonl $P/banks/select_$BANK.jsonl; do
  [ -s $f ] || { echo "missing $f (run run_prep.sh banks)"; exit 1; }
done
export RL_PROMPT_CONTRACT=qwen3.6-35b-a3b-fp8-native-thinking-v1
export CUDA_VISIBLE_DEVICES=$READER_GPU,$BACKBONE_GPU QWEN36_BACKBONE_DEVICE=cuda:1
cd $BELT_DIR/scripts/source_variants/olmo_belt
LAUNCH='import json, runpy, sys, torch
tf32 = sys.argv.pop(1) == "1"
torch.backends.cuda.matmul.allow_tf32 = tf32
torch.backends.cudnn.allow_tf32 = tf32
print(json.dumps({"launcher": {"tf32": tf32, "argv": sys.argv[1:]}}), flush=True)
runpy.run_module("rl_controller.scripts.single_cot_train", run_name="__main__", alter_sys=True)'
PYTHONPATH="$PWD:$BELT_DIR" setsid $PY -c "$LAUNCH" "${BELT_TF32:-0}" \
  --fit-chains $P/banks/fit_$BANK.jsonl --select-chains $P/banks/select_$BANK.jsonl \
  --questions $B/pool/manifest.jsonl \
  --model Qwen/Qwen3.6-35B-A3B-FP8 --model-path $SNAP \
  --revision c653bba46dfa06e9658dcc0b0dc87fe4685f14a2 \
  --uhead-arch scalar_mix --uhead-layers $LAYER --uhead-dim 768 --uhead-depth 2 --uhead-heads 8 \
  --targets q,v,r,stability --target-weights q=0.25,v=0.25,r=0.25,stability=0.25 \
  --lr-head 5e-5 --lr-readout 1e-3 --epochs 3 --patience 3 \
  --chains-per-step 1 --max-chains-per-question 4 --val-count 320 \
  --hs-chunk-size 0 --checkpoint-every-s 1800 --epoch-order canonical --resume \
  --seed $SEED --out-dir $OUT "${EXTRA[@]}" >> $P/logs/train_$TAG.log 2>&1 &
echo "started $TAG pid $! -> $P/logs/train_$TAG.log"
