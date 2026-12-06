# Paired ReDAct quality study on Qwen2.5-7B and 14B

The primary free-decoding PPL comparison produced 9/45 wins with ReDAct and 10/45 with 7B alone. One game changed from a loss to a win and two changed from wins to losses. The paired change was -2.2 percentage points (95% CI -16.8 to +13.0). The interval includes zero, so the direction of the quality effect is unresolved.

With a 15% calibration target, the PPL policy delegated 60/408 evaluation decisions (14.7%) and used 58.1% of the forward FLOPs spent by 14B alone. The 95% lower bound for the success difference against 14B was -22.7 percentage points. Routing rate and compute met the study targets. The interval was too wide to establish a quality loss smaller than five percentage points.

Enforcing legal commands increased 14B-only wins from 11/45 to 22/45. It retained all 11 original wins and gained 11 more (paired change +24.4 points, 95% CI +2.4 to +41.6). In constrained decoding PPL won 14/45 and random routing won 17/45. Free PPL ended 32/45 games with an invalid command. All constrained PPL episodes reached a win or the action limit.

The 45 matched held-out ALFWorld games cover all six task families. The 36 calibration games came from a separate split. We excluded the task/scene identifiers inspected in the earlier smoke test and selected one trial per remaining identifier. The unit of comparison is an episode. Every policy had a 20-decision horizon and greedy decoding. ALFWorld used 24 reasoning and 32 action tokens. MiniGrid used 16 action tokens. Random routing used one fixed RNG seed (42) and a per-decision probability of 0.15, derived from all calibration steps including terminal invalid proposals. The guide gives the sampling procedure, operating criteria and reproduction commands. [Study guide](../../strategies/redact.md#paired-quality-and-compute-evaluation)

## ALFWorld

| Decoding | Policy | Wins / 45 | Invalid endings | Deferred / decisions | 7B / 14B calls | 7B tokens in / out | 14B tokens in / out | PFLOPs | Generation seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| free | 7B only | 10/45 | 28 | 0/453 (0.0%) | 906 / 0 | 579,107 / 13,926 | 0 / 0 | 7.913 | 1911.5 |
| free | 14B only | 11/45 | 29 | 0/444 (0.0%) | 0 / 888 | 0 / 0 | 559,414 / 13,436 | 15.531 | 3052.5 |
| free | Random | 10/45 | 31 | 59/422 (14.0%) | 844 / 118 | 511,145 / 13,023 | 70,165 / 1,789 | 8.931 | 2178.7 |
| free | PPL | 9/45 | 32 | 60/408 (14.7%) | 816 / 120 | 495,033 / 12,613 | 81,201 / 1,800 | 9.017 | 2138.5 |
| free | SP | 9/45 | 32 | 59/408 (14.5%) | 816 / 118 | 495,033 / 12,613 | 80,659 / 1,774 | 9.002 | 2130.3 |
| free | MTE | 9/45 | 31 | 65/421 (15.4%) | 842 / 130 | 518,941 / 13,005 | 90,652 / 1,953 | 9.606 | 2225.1 |
| constrained | 7B only | 11/45 | 0 | 0/756 (0.0%) | 1512 / 0 | 1,119,913 / 23,369 | 0 / 0 | 15.301 | 605.3 |
| constrained | 14B only | 22/45 | 0 | 0/667 (0.0%) | 0 / 1334 | 0 / 0 | 958,049 / 20,076 | 26.611 | 1175.6 |
| constrained | Random | 17/45 | 0 | 101/705 (14.3%) | 1410 / 202 | 1,025,520 / 21,748 | 146,688 / 3,049 | 18.086 | 704.0 |
| constrained | PPL | 14/45 | 0 | 103/743 (13.9%) | 1486 / 206 | 1,097,992 / 23,038 | 168,073 / 2,984 | 19.668 | 729.9 |
| constrained | SP | 14/45 | 0 | 98/738 (13.3%) | 1476 / 196 | 1,088,752 / 22,766 | 164,131 / 2,875 | 19.433 | 718.4 |
| constrained | MTE | 13/45 | 0 | 100/740 (13.5%) | 1480 / 200 | 1,105,018 / 22,993 | 171,840 / 2,981 | 19.879 | 732.6 |

Calibration yielded a PPL threshold of 0.0582744 with free decoding and 0.146707 with constrained decoding. Large-only uses 14B directly on every decision. The deferral column counts switches after a 7B proposal. A PFLOP is one quadrillion floating-point operations recorded by PyTorch’s forward operator counter. Time sums the measured durations of calls charged to each policy, including reused identical turns. These figures exclude calibration and model loading. The free-decoding job profiled every forward, while the constrained job reused measured FLOPs for identical forward shapes. Profiling incurs substantial overhead. Compare FLOPs across settings and treat these durations as instrumented measurements.

| Decoding | Routing metric | Compared with | Gains / losses | Paired success difference in pp [95% CI] | Exact paired p |
|---|---|---|---:|---:|---:|
| free | PPL | 7B only | 1 / 2 | -2.2 [-16.8, +13.0] | 1.000 |
| free | PPL | Random | 0 / 1 | -2.2 [-13.4, +9.3] | 1.000 |
| free | PPL | 14B only | 2 / 4 | -4.4 [-22.7, +14.9] | 0.688 |
| free | SP | 7B only | 1 / 2 | -2.2 [-16.8, +13.0] | 1.000 |
| free | SP | Random | 0 / 1 | -2.2 [-13.4, +9.3] | 1.000 |
| free | SP | 14B only | 2 / 4 | -4.4 [-22.7, +14.9] | 0.688 |
| free | MTE | 7B only | 1 / 2 | -2.2 [-16.8, +13.0] | 1.000 |
| free | MTE | Random | 0 / 1 | -2.2 [-13.4, +9.3] | 1.000 |
| free | MTE | 14B only | 2 / 4 | -4.4 [-22.7, +14.9] | 0.688 |
| constrained | PPL | 7B only | 4 / 1 | +6.7 [-11.4, +23.1] | 0.375 |
| constrained | PPL | Random | 1 / 4 | -6.7 [-23.1, +11.4] | 0.375 |
| constrained | PPL | 14B only | 2 / 10 | -17.8 [-38.8, +6.8] | 0.039 |
| constrained | SP | 7B only | 4 / 1 | +6.7 [-11.4, +23.1] | 0.375 |
| constrained | SP | Random | 1 / 4 | -6.7 [-23.1, +11.4] | 0.375 |
| constrained | SP | 14B only | 2 / 10 | -17.8 [-38.8, +6.8] | 0.039 |
| constrained | MTE | 7B only | 2 / 0 | +4.4 [-8.9, +16.9] | 0.500 |
| constrained | MTE | Random | 0 / 4 | -8.9 [-23.1, +7.3] | 0.125 |
| constrained | MTE | 14B only | 0 / 9 | -20.0 [-36.7, +0.8] | 0.004 |

### Effect of enforcing admissible commands

| Policy | Gains / losses, constrained vs free | Difference in pp [95% CI] | Exact paired p |
|---|---:|---:|---:|
| 7B only | 1 / 0 | +2.2 [-9.3, +13.4] | 1.000 |
| 14B only | 11 / 0 | +24.4 [+2.4, +41.6] | 0.001 |
| Random | 7 / 0 | +15.6 [-3.6, +31.5] | 0.016 |
| PPL | 5 / 0 | +11.1 [-6.2, +26.0] | 0.062 |

### Task families

Wins use the same held-out games for both decoding settings.

| Task family | Games | Free 7B | Free 14B | Free PPL | Constrained 7B | Constrained 14B | Constrained PPL |
|---|---:|---:|---:|---:|---:|---:|---:|
| look_at_obj_in_light | 5 | 1 | 0 | 0 | 2 | 4 | 1 |
| pick_and_place_simple | 7 | 5 | 6 | 5 | 5 | 7 | 5 |
| pick_clean_then_place_in_recep | 11 | 2 | 3 | 2 | 2 | 4 | 4 |
| pick_cool_then_place_in_recep | 7 | 0 | 0 | 0 | 0 | 2 | 1 |
| pick_heat_then_place_in_recep | 8 | 2 | 2 | 2 | 2 | 5 | 3 |
| pick_two_obj_and_place | 7 | 0 | 0 | 0 | 0 | 0 | 0 |

## MiniGrid prompt and reasoning budget

Evaluation seeds were 42 and 43. Calibration used 993 and 994. The 2×2 design uses the same routing target and episode horizon in all four cells. Figures 7 and 8 of the paper supply the reasoning and action templates in the paper condition. With the paper prompts and 24 reasoning tokens, 7B, PPL and random each reached the goal on seed 43 in 16 actions. At 128 tokens under the paper prompts all four policies won 0/2. PPL issued the invalid commands `up` on seed 42 and `backward` on seed 43. With the short prompts, the 14B-only policy reached one goal at 128 tokens. Two maps give a diagnostic comparison.

| Prompt | Reasoning tokens | 7B wins | 14B wins | Random wins | PPL wins | PPL deferrals / decisions | PPL PFLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| short | 24 | 0/2 | 0/2 | 0/2 | 0/2 | 2/40 | 0.565 |
| short | 128 | 0/2 | 1/2 | 0/2 | 0/2 | 3/24 | 0.482 |
| paper | 24 | 1/2 | 0/2 | 1/2 | 1/2 | 2/36 | 0.846 |
| paper | 128 | 0/2 | 0/2 | 0/2 | 0/2 | 4/11 | 0.358 |

For each ReDAct trajectory we replayed the recorded actions in the real environment and compared pose, inventory and grid before and after each step. The last column gives the longest streak of identical commands that left the state unchanged.

| Prompt | Reasoning tokens | Seed | Ending | Commands with unchanged state / decisions | Longest unchanged streak |
|---|---:|---:|---|---:|---|
| short | 24 | 42 | step_limit | 20/20 | pickup × 20 |
| short | 24 | 43 | step_limit | 19/20 | forward × 13 |
| short | 128 | 42 | invalid_action | 1/4 | forward × 1 |
| short | 128 | 43 | step_limit | 14/20 | toggle × 6 |
| paper | 24 | 42 | step_limit | 17/20 | pickup × 8 |
| paper | 24 | 43 | success | 4/16 | forward × 2 |
| paper | 128 | 42 | invalid_action | 1/6 | forward × 1 |
| paper | 128 | 43 | invalid_action | 1/5 | forward × 1 |

The JSON artifacts contain per-episode model selection, uncertainty, both models’ tokens and FLOPs, elapsed times, full calibration score lists and thresholds. Model revisions and runtime settings are recorded in the reports. [Free-decoding run](https://app.clearai.innopolis.university/projects/e79f280a5faa40beb77fb67d5df856b9/experiments/37a37e95cbf146478a1e605d09d50888/output/log) · [Constrained decoding](https://app.clearai.innopolis.university/projects/e79f280a5faa40beb77fb67d5df856b9/experiments/0ee944ed2fea452490564f085a552fb4/output/log) · [MiniGrid](https://app.clearai.innopolis.university/projects/e79f280a5faa40beb77fb67d5df856b9/experiments/19519bfce8dc4c559d0b5671d62da5d9/output/log)
