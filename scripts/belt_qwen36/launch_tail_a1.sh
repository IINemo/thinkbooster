#!/bin/bash
# Artem-1 GPU1, 2026-11-29: last fit shards (58-63, plus 46 from Artem-8), then
# its third of the select split. Same vLLM sampler path as Artem-8.
cd /mnt/data/users/vlad.smirnov/belt_qwen36/full
w1=$(pgrep -u "$USER" -f "^/bin/bash ./run_fit_shard.sh 1 ")
echo "waiting on [$w1] $(date -Is)" > logs/queue_tail_wait.txt
WAIT_PID=$w1 VLLM_USE_FLASHINFER_SAMPLER=0 setsid nohup bash -c "SHARD_COUNT=64 ./run_fit_queue.sh 1 58 59 60 61 62 63 46 && BELT_SPLIT=select SHARD_COUNT=16 ./run_fit_queue.sh 1 2 5 8 11 14" > logs/queue_tail_g1.log 2>&1 < /dev/null &
