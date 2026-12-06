# ReDAct on MiniGrid DoorKey

This smoke experiment exercised real inference and environment transitions for all four policies. Each policy reached the 20-action limit on both evaluation layouts. The run measures routing and resource use. Two episodes with zero successes provide no evidence of a task-success improvement.

| Policy | Successes | Delegated steps / decisions | Small calls | Large calls | Small tokens in / out | Large tokens in / out | Time for two episodes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Small only | 0/2 | 0/40 | 80 | 0 | 38,240 / 1,040 | 0 / 0 | 42.8 s |
| Large only | 0/2 | 0/40 | 0 | 80 | 0 / 0 | 45,301 / 1,033 | 340.6 s |
| Random | 0/2 | 7/40 (17.5%) | 80 | 14 | 38,240 / 1,040 | 6,406 / 182 | 81.2 s |
| ReDAct | 0/2 | 4/40 (10%) | 80 | 8 | 38,240 / 1,040 | 3,824 / 104 | 57.0 s |

The base model proposed `forward` throughout the small-only episodes. With ReDAct, the selected actions in each episode included 19 moves forward and one interaction. The large-only baseline also tried turns and interactions. In the large-only row every action came directly from the large model. The delegated-step count measures a switch after a small-model proposal.

The PPL threshold was **0.1554338038**. Two small-only calibration episodes yielded exactly three scores above the threshold per episode on average. On the separate evaluation seeds the average was two. Random deferral used probability 0.15 with RNG seed 42. Counts include reasoning and action generation for both models, including rejected generations. Times exclude model loading and calibration and are single-run wall times on a shared development machine. Local inference had no configured token price.

## Reproduce

The config pins Qwen2.5-0.5B-Instruct and Qwen2.5-3B-Instruct. The run used an Apple M4 with 16 GB unified memory, the PyTorch MPS backend, Python 3.12.0, PyTorch 2.9.1, Transformers 4.57.6, Gymnasium 1.2.2 and MiniGrid 3.1.0. From a source checkout with the MiniGrid extra installed, run

```sh
python examples/redact_minigrid.py \
  'calibration_seeds=[993,994]' 'evaluation_seeds=[42,43]' \
  max_steps=20 target=3 small.device=mps large.device=mps \
  strategy.reasoning_tokens=24 strategy.action_tokens=16 \
  output=redact-comparison.json
```

The resulting JSON contains the configuration, calibration scores and per-step routing decisions. The default benchmark configuration supports a 50-action horizon. See the [strategy guide](../../strategies/redact.md) for calibration replay and other backends.

## Qwen2.5-7B and 14B on ClearAI

A separate GPU smoke run used Qwen2.5-7B and 14B on the same maps with a 24-token reasoning budget. All four policies won 0/2. Replaying ReDAct's actions in MiniGrid showed that all 20 decisions on seed 42 were `pickup` and left the state unchanged. On seed 43, 19 of 20 decisions left the state unchanged. The router delegated twice across the 40 decisions. These traces motivated the comparison of reasoning budgets and prompt templates. [GPU trajectories and calibration](https://app.clearai.innopolis.university/projects/e79f280a5faa40beb77fb67d5df856b9/experiments/04c7240906c942c88fa21505adfe518b/output/log)

## HTTP and native tool checks

A separate live HTTP test used the local Ollama OpenAI-compatible endpoint with `qwen3:4b-instruct-2507-q8_0` and `gemma3:4b`. Both forced routing branches returned the legal action. In a separate capability probe, Qwen returned a matching logprob for the text action `forward`. The endpoint returned HTTP 400 for a tool request with logprobs enabled, including with streaming explicitly disabled. With logprobs disabled it returned the structured function call and zero scoreable tokens. The local Hugging Face Qwen2.5-0.5B test obtained exact entropy for the generated tool call from full logits.
