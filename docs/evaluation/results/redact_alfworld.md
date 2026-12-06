# ReDAct on ALFWorld TextWorld

Each policy played the same two official `valid_unseen` games. One goal was to put a mug on a desk and the other was to examine an alarm clock under a desk lamp. Each model pair calibrated on two separate `valid_seen` games. We used a target of one deferral per calibration episode, a limit of 20 actions, greedy decoding and up to 24 reasoning tokens and 16 action tokens per generation. The default configuration lists the exact game IDs. Replaying the official ALFWorld 0.4.2 walkthroughs reached both goals in four actions each. The model prompts used observations and admissible commands only.

## Qwen2.5-7B and 14B on a ClearAI A100 80 GB

The PPL threshold was 0.002618. Calibration yielded one deferral per episode on average. The random policy used probability 0.200.

| Policy | Wins | Deferred / decisions | Small / large calls | Small tokens in / out | Large tokens in / out | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| small_only | 1/2 | 0/12 | 24 / 0 | 9,850 / 373 | 0 / 0 | 10.9 |
| large_only | 0/2 | 0/12 | 0 / 24 | 0 / 0 | 10,184 / 378 | 16.7 |
| random | 0/2 | 2/9 | 18 / 4 | 7,032 / 280 | 1,588 / 67 | 10.7 |
| redact | 0/2 | 6/12 | 24 / 12 | 10,184 / 371 | 5,044 / 188 | 17.8 |

| Policy | Mug on desk | Alarm clock under lamp |
|---|---|---|
| small_only | success (6 decisions) | invalid_action (6 decisions) |
| large_only | invalid_action (5 decisions) | invalid_action (7 decisions) |
| random | invalid_action (5 decisions) | invalid_action (4 decisions) |
| redact | invalid_action (5 decisions) | invalid_action (7 decisions) |

## Qwen2.5-0.5B and 3B on an Apple M4

The PPL threshold was 0.377680. Calibration yielded one deferral per episode on average. The random policy used probability 0.400.

| Policy | Wins | Deferred / decisions | Small / large calls | Small tokens in / out | Large tokens in / out | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| small_only | 0/2 | 0/7 | 14 / 0 | 5,249 / 123 | 0 / 0 | 7.1 |
| large_only | 0/2 | 0/7 | 0 / 14 | 0 / 0 | 5,372 / 211 | 30.1 |
| random | 0/2 | 4/9 | 18 / 8 | 7,080 / 140 | 3,294 / 121 | 25.7 |
| redact | 0/2 | 5/9 | 18 / 10 | 7,305 / 145 | 4,234 / 150 | 28.9 |

| Policy | Mug on desk | Alarm clock under lamp |
|---|---|---|
| small_only | invalid_action (3 decisions) | invalid_action (4 decisions) |
| large_only | invalid_action (5 decisions) | invalid_action (2 decisions) |
| random | invalid_action (6 decisions) | invalid_action (3 decisions) |
| redact | invalid_action (4 decisions) | invalid_action (5 decisions) |

A decision includes the final proposal when an episode ends with an invalid command. Only valid selected commands advance the environment. The large-only policy uses the expert directly on every decision. Token counts include rejected proposals. Timings cover evaluation only. Two games per policy give a functional comparison with limited evidence about the wider benchmark.

## Reproduce the GPU run

Install the ALFWorld extra and data as described in the [strategy guide](../../strategies/redact.md#calibrate-and-evaluate-on-alfworld). From the repository root, run

```sh
python examples/redact_alfworld.py \
  small.model=Qwen/Qwen2.5-7B-Instruct small.revision=a09a35458c702b33eeacc393d103063234e8bc28 small.device=cuda:0 \
  large.model=Qwen/Qwen2.5-14B-Instruct large.revision=cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8 large.device=cuda:0 \
  max_steps=20 target=1 strategy.reasoning_tokens=24 strategy.action_tokens=16 \
  output=alfworld-comparison.json
```

For the M4 run, keep the default model IDs and revisions and select `small.device=mps large.device=mps`. The GPU run used one process for calibration and a second process for comparison with the saved calibration. The ClearAI task retains both JSON outputs. [ClearAI experiment](https://app.clearai.innopolis.university/projects/e79f280a5faa40beb77fb67d5df856b9/experiments/5873a5618b2d44c08747d5a8afe12a25/output/log)
