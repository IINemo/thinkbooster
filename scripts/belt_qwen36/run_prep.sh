#!/bin/bash
# Turn the generated Qwen3.6 chains into training banks, on the training host.
#   ./run_prep.sh <stage> [<gpu>]
# Stages, in order:
#   merge      CPU  fit64 + select16 shards -> prep/banks/{fit,select}_raw.jsonl,
#                   plus the capped fit chains cut in two halves for the lanes
#   answers-a  GPU  BELT's natural fallback for fit (closed chains without an
#                   answer), then cap_rescue.py on the first half of the capped
#                   fit chains (an answer forced at the budget)
#   answers-b  GPU  natural fallback and cap rescue for select, then the second
#                   half of the capped fit chains
#                   The two lanes carry about the same prefill (~95M tokens
#                   each, ~2 h on an RTX 5880); run them on different GPUs.
#   banks      CPU  build_banks.py -> {fit,select}_{recipe,capforced}.jsonl, and
#                   label_report.py on each bank -> prep/reports/
#   sweep      GPU  layer_sweep.py on the validation chains, recipe labels plus
#                   cap-forced labels on the same features; about 30 min
# BELT's tools skip an output directory that is already complete, so a lane
# can be re-run after a crash. Shards from other hosts must be copied first
# into $B/full_<host>/ with the layout of $B/full/ (<cut>/shard<N>/, logs/<cut>/).
set -euo pipefail
source /mnt/data/users/vlad.smirnov/belt_qwen36/env.sh
STAGE=$1
export CUDA_VISIBLE_DEVICES=${2:-0}
BELT_DIR=${BELT_DIR:-$B/BELT_v3}
S=$B/patch
P=$B/prep
SNAP=/mnt/data/users/vlad.smirnov/hf_cache/hub/models--Qwen--Qwen3.6-35B-A3B-FP8/snapshots/c653bba46dfa06e9658dcc0b0dc87fe4685f14a2
MODEL_ARGS="--model Qwen/Qwen3.6-35B-A3B-FP8 --model-path $SNAP --revision c653bba46dfa06e9658dcc0b0dc87fe4685f14a2"
export RL_PROMPT_CONTRACT=qwen3.6-35b-a3b-fp8-native-thinking-v1
export U4R_NATIVE_ROOT=$BELT_DIR/vendor/uncertainty4reasoning-native-thinking
mkdir -p $P/banks $P/reports $P/logs
shopt -s nullglob
ROOTS=($B/full $B/full_*)
shopt -u nullglob

# <tool: fallback|rescue> <chains> <bank name> <out dir>
# vLLM's engine process keeps the interpreter alive after the output is
# written (the fit fallback sat 2 h on idle GPUs, as generation shards did),
# so the tool runs in its own process group and is killed 60 s after its
# .sha256 marker, which BELT writes last.
answer() {
  local tool=$1 chains=$2 name=$3 out=$4 marker cmd
  local args=(--chains "$chains" --manifest $B/pool/manifest.jsonl --bank-name "$name"
              $MODEL_ARGS --prompt-contract qwen36 --seed 0 --max-forced-tokens 32
              --max-model-len 20480 --gpu-mem-util 0.92 --out-dir "$out")
  local log=$P/logs/$(basename $(dirname $out))_$(basename $out).log
  cd $BELT_DIR
  if [ "$tool" = fallback ]; then
    marker=$out/natural_fallback.jsonl.sha256
    cmd=(-m rl_controller.scripts.belt_natural_fallback)
  else
    marker=$out/cap_rescue.jsonl.sha256
    cmd=($S/cap_rescue.py)
  fi
  [ -s "$marker" ] && { echo "skip $out (complete)"; return 0; }
  PYTHONPATH=$BELT_DIR setsid $PY "${cmd[@]}" "${args[@]}" >> "$log" 2>&1 &
  local pid=$!
  while kill -0 $pid 2>/dev/null; do
    if [ -s "$marker" ]; then
      for _ in $(seq 6); do kill -0 $pid 2>/dev/null || break; sleep 10; done
      if kill -0 $pid 2>/dev/null; then
        echo "$out written, process still alive after 1 min: killing it"
        kill -- -$pid; sleep 15; kill -9 -- -$pid 2>/dev/null || true
      fi
      break
    fi
    sleep 20
  done
  wait $pid || true
  [ -s "$marker" ] || { echo "$out did not complete, see $log"; return 1; }
  echo "done $out"
}

case $STAGE in
merge)
  for sc in fit:fit64 select:select16; do
    split=${sc%%:*}; cut=${sc##*:}
    [ -s $P/banks/${split}_raw.jsonl ] && { echo "skip merge $split"; continue; }
    $PY $S/merge_shards.py --split $split --cut $cut --roots "${ROOTS[@]}" \
      --manifest $B/pool/manifest.jsonl --out $P/banks/${split}_raw.jsonl
  done
  # Capped fit chains without an answer, alternately into two halves; every
  # request carries its own seed key, so the cut does not change any answer.
  $PY - <<EOF
import json
src = "$P/banks/fit_raw.jsonl"
outs = [open(f"$P/banks/fit_capped_{h}.jsonl", "w") for h in "ab"]
k = 0
for line in open(src):
    c = json.loads(line)
    if c["outcome"] == "length" and c["answer"] is None:
        outs[k % 2].write(line)
        k += 1
print({"capped_without_answer": k})
EOF
  ;;
answers-a)
  answer fallback $P/banks/fit_raw.jsonl qwen36-fit $P/fallback/fit
  answer rescue $P/banks/fit_capped_a.jsonl qwen36-fit-capped-a $P/cap_rescue/fit_a ;;
answers-b)
  answer fallback $P/banks/select_raw.jsonl qwen36-select $P/fallback/select
  answer rescue $P/banks/select_raw.jsonl qwen36-select $P/cap_rescue/select
  answer rescue $P/banks/fit_capped_b.jsonl qwen36-fit-capped-b $P/cap_rescue/fit_b ;;
banks)
  cat $P/cap_rescue/fit_a/cap_rescue.jsonl $P/cap_rescue/fit_b/cap_rescue.jsonl \
    > $P/cap_rescue/fit_cap_rescue.jsonl
  for split in fit select; do
    rescue=$P/cap_rescue/fit_cap_rescue.jsonl
    [ $split = select ] && rescue=$P/cap_rescue/select/cap_rescue.jsonl
    PYTHONPATH=$BELT_DIR $PY $S/build_banks.py --chains $P/banks/${split}_raw.jsonl \
      --fallback $P/fallback/$split/natural_fallback.jsonl \
      --cap-rescue $rescue --out-dir $P/banks --name $split
    for v in raw recipe capforced; do
      PYTHONPATH=$BELT_DIR/scripts/source_variants/olmo_belt:$BELT_DIR $PY $S/label_report.py \
        --chains $P/banks/${split}_$v.jsonl --manifest $B/pool/manifest.jsonl \
        > $P/reports/labels_${split}_$v.json
    done
  done ;;
sweep)
  cd $BELT_DIR/scripts/source_variants/olmo_belt
  PYTHONPATH="$PWD:$BELT_DIR" $PY $S/layer_sweep.py --bank $P/banks/fit_recipe.jsonl \
    --label-bank $P/banks/fit_capforced.jsonl --questions $B/pool/manifest.jsonl \
    --model-path $SNAP --layers 8 12 16 20 24 --out-dir $P/sweep 2>&1 | tee -a $P/logs/sweep.log ;;
*) echo "unknown stage $STAGE"; exit 2 ;;
esac
