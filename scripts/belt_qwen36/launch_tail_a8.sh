#!/bin/bash
# Artem-8, 2026-11-29: last fit shards, then the select split (16-way cut of
# 1,031 questions x 4 chains). Shard 46 moves to Artem-1 so the three GPUs end
# together. Each GPU's queue waits for the shard already running on it.
cd /mnt/data/users/vlad.smirnov/belt_qwen36/full
w0=$(pgrep -u "$USER" -f "^/bin/bash ./run_fit_shard.sh 0 ")
w1=$(pgrep -u "$USER" -f "^/bin/bash ./run_fit_shard.sh 1 ")
echo "waiting on [$w0] [$w1] $(date -Is)" > logs/queue_tail_wait.txt
WAIT_PID=$w0 setsid nohup bash -c "SHARD_COUNT=64 ./run_fit_queue.sh 0 34 36 38 40 42 44 && BELT_SPLIT=select SHARD_COUNT=16 ./run_fit_queue.sh 0 1 4 7 10 13" > logs/queue_tail_g0.log 2>&1 < /dev/null &
WAIT_PID=$w1 setsid nohup bash -c "SHARD_COUNT=64 ./run_fit_queue.sh 1 35 37 39 41 43 45 && BELT_SPLIT=select SHARD_COUNT=16 ./run_fit_queue.sh 1 0 3 6 9 12 15" > logs/queue_tail_g1.log 2>&1 < /dev/null &
