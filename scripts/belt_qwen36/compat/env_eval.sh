source /mnt/data/users/vlad.smirnov/belt_qwen36/env.sh
export CUDA_VISIBLE_DEVICES=0,1
export RL_PROMPT_CONTRACT=qwen3.6-35b-a3b-fp8-native-thinking-v1
export BELT_QWEN36_CHECKPOINT=/mnt/data/users/vlad.smirnov/belt_qwen36/prep/train/capforced_L24_s0/s1_best.pt
export BELT_QWEN36_SNAPSHOT=/mnt/data/users/vlad.smirnov/hf_cache/hub/models--Qwen--Qwen3.6-35B-A3B-FP8/snapshots/c653bba46dfa06e9658dcc0b0dc87fe4685f14a2
export PYTHONPATH=/mnt/data/users/vlad.smirnov/belt_qwen36/eval/compat:/mnt/data/users/vlad.smirnov/belt_qwen36/BELT_v3/scripts/source_variants/olmo_belt:/mnt/data/users/vlad.smirnov/belt_qwen36/BELT_v3:/mnt/data/users/vlad.smirnov/belt_qwen36/thinkbooster:/mnt/data/users/vlad.smirnov/belt_qwen36/eval/pydeps:/mnt/data/users/vlad.smirnov/llm-tts-service/lm-polygraph/src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
