# Paired ReDAct quality study on Qwen2.5-7B and 14B

The first complete ALFWorld comparison covers Qwen2.5-7B acting alone in the same 45 held-out games. Restricting the action decoder to admissible commands produced one additional win in aggregate and used 1.93 times the forward FLOPs. Both settings used greedy decoding, 24 reasoning tokens, 32 action tokens and at most 20 decisions per game.

| 7B action decoding | Wins | Decisions | Model calls | Input tokens | Output tokens | PFLOPs |
|---|---:|---:|---:|---:|---:|---:|
| Free | 10/45 | 453 | 906 | 579,107 | 13,926 | 7.913 |
| Admissible commands | 11/45 | 756 | 1,512 | 1,119,913 | 23,369 | 15.301 |

The logs record these two completed baselines. The quality-gain comparison requires ReDAct and small-only outcomes paired by game ID. Its prespecified primary endpoint is the free-decoding PPL success-rate difference. [Study protocol](../../strategies/redact.md#paired-quality-and-compute-evaluation) · [Free decoding](https://app.clearai.innopolis.university/projects/e79f280a5faa40beb77fb67d5df856b9/experiments/37a37e95cbf146478a1e605d09d50888/output/log) · [Constrained decoding](https://app.clearai.innopolis.university/projects/e79f280a5faa40beb77fb67d5df856b9/experiments/0ee944ed2fea452490564f085a552fb4/output/log) · [MiniGrid prompt and budget experiment](https://app.clearai.innopolis.university/projects/e79f280a5faa40beb77fb67d5df856b9/experiments/209d529405934711ba1fef7253a0da6d/output/log)
