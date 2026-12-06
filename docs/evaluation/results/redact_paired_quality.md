# Paired ReDAct quality study on Qwen2.5-7B and 14B

The first complete ALFWorld comparison covers Qwen2.5-7B acting alone in the same 45 held-out games. Restricting the action decoder to admissible commands produced one additional win in aggregate and used 1.93 times the forward FLOPs. Both settings used greedy decoding, 24 reasoning tokens, 32 action tokens and at most 20 decisions per game.

| 7B action decoding | Wins | Decisions | Model calls | Input tokens | Output tokens | PFLOPs |
|---|---:|---:|---:|---:|---:|---:|
| Free | 10/45 | 453 | 906 | 579,107 | 13,926 | 7.913 |
| Admissible commands | 11/45 | 756 | 1,512 | 1,119,913 | 23,369 | 15.301 |

The logs record these two completed baselines. The quality-gain comparison requires ReDAct and small-only outcomes paired by game ID. Its prespecified primary endpoint is the free-decoding PPL success-rate difference. [Study protocol](../../strategies/redact.md#paired-quality-and-compute-evaluation) · [Free decoding](https://app.clearai.innopolis.university/projects/e79f280a5faa40beb77fb67d5df856b9/experiments/37a37e95cbf146478a1e605d09d50888/output/log) · [Constrained decoding](https://app.clearai.innopolis.university/projects/e79f280a5faa40beb77fb67d5df856b9/experiments/0ee944ed2fea452490564f085a552fb4/output/log) · [MiniGrid prompt and budget experiment](https://app.clearai.innopolis.university/projects/e79f280a5faa40beb77fb67d5df856b9/experiments/19519bfce8dc4c559d0b5671d62da5d9/output/log)

## Routing results

Each ALFWorld row covers the same 45 held-out games. The interval is the conservative 95% paired interval against 7B alone. FLOPs cover both models and discarded calls.

| Decoding | Policy | Wins | Invalid endings | Deferred / decisions | PFLOPs | Gains / losses vs 7B | Difference in pp [95% CI] |
|---|---|---:|---:|---:|---:|---:|---|
| constrained | 7B only | 11/45 | 0 | 0/756 (0.0%) | 15.301 | — | — |
| constrained | 14B only | 22/45 | 0 | 0/667 (0.0%) | 26.611 | — | — |
| constrained | Random | 17/45 | 0 | 101/705 (14.3%) | 18.086 | — | — |
| constrained | PPL | 14/45 | 0 | 103/743 (13.9%) | 19.668 | 4 / 1 | +6.7 [-11.4, +23.1] |
| constrained | SP | 14/45 | 0 | 98/738 (13.3%) | 19.433 | 4 / 1 | +6.7 [-11.4, +23.1] |
| constrained | MTE | 13/45 | 0 | 100/740 (13.5%) | 19.879 | 2 / 0 | +4.4 [-8.9, +16.9] |

## MiniGrid

Each configuration uses evaluation seeds 42 and 43. Values count wins out of two maps.

| Prompt | Reasoning tokens | 7B only | 14B only | Random | ReDAct PPL |
|---|---:|---:|---:|---:|---:|
| short | 24 | 0/2 | 0/2 | 0/2 | 0/2 |
