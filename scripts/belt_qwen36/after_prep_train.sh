#!/bin/bash
# Start probe training the moment the answer passes finish, with no one watching.
#   setsid nohup ./after_prep_train.sh <bank> <layer> <seed> > log 2>&1 &
# Waits for both run_prep.sh answer lanes to exit, checks that every answer file
# is complete (BELT writes a .sha256 marker last), builds the banks and label
# reports, then launches train_probe.sh on GPU 0 (reader) and GPU 1 (backbone).
set -euo pipefail
BANK=${1:-capforced} LAYER=${2:-24} SEED=${3:-0}
B=/mnt/data/users/vlad.smirnov/belt_qwen36
P=$B/prep
echo "$(date -Is) waiting for the answer lanes"
while pgrep -u "$(id -un)" -f "run_prep.sh answers-" > /dev/null; do sleep 30; done
for f in fallback/fit/natural_fallback.jsonl fallback/select/natural_fallback.jsonl \
         cap_rescue/fit_a/cap_rescue.jsonl cap_rescue/fit_b/cap_rescue.jsonl \
         cap_rescue/select/cap_rescue.jsonl; do
  [ -s "$P/$f.sha256" ] || { echo "$(date -Is) $P/$f is not complete: not training"; exit 1; }
done
echo "$(date -Is) answers complete, building banks"
"$B/patch/run_prep.sh" banks
echo "$(date -Is) starting training: bank $BANK, layer $LAYER, seed $SEED"
"$B/patch/train_probe.sh" 0 1 "$BANK" "$LAYER" "$SEED"
