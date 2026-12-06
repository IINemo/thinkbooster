# ReDAct

ReDAct selects one action for an interactive agent. The caller owns the environment and its history. For each observation the small generator first reasons, then makes a separate action proposal. The strategy scores only the action. If its uncertainty exceeds the threshold, the large generator starts from the original observation and history, reasons independently and selects the action. The next observation starts with the small model again. See [ReDAct, sections 3 and 4](https://arxiv.org/html/2604.07036v1#S3).

## Python

```python
from openai import OpenAI
from thinkbooster.redact.generation import APIActionGenerator
from thinkbooster.strategies import StrategyReDAct

small = APIActionGenerator(OpenAI(), "small-model")
large = APIActionGenerator(OpenAI(), "large-model")
agent = StrategyReDAct(small, large, metric="perplexity", threshold=0.3)
state = [{"role": "user", "content": "The key is directly ahead. Pick it up."}]
result = agent.decide(state, commands=["left", "right", "forward", "pickup"])
if result["completed"]:
    action = result["trajectory"]
    print(action, result["metadata"]["usage_by_model"])
```

Replace the model IDs with those deployed at your endpoints. The threshold above illustrates a manual configuration. Each generator can use a separate client. The strategy also accepts configured ThinkBooster Hugging Face and API step generators. It requests complete turns so stopping criteria for math reasoning steps cannot truncate an action. For multiple independent chats, use `generate_trajectories_batch(chats, sample_indices)`. The caller applies the selected action once and supplies the resulting observation on the next step.

## Action evidence

| Small generator | Text SP and PPL | Exact MTE | Structured tool action |
|---|---|---|---|
| OpenAI-compatible API | Requires aligned content token logprobs and a usage record | Unavailable from standard top-k responses | A small-model tool proposal raises an explicit error because standard content logprobs do not cover its name and arguments. A large-model tool response on a delegated turn preserves the provider's call ID and arguments. |
| Local Hugging Face causal LM | Raw logits at generated action positions | Full vocabulary entropy | Supports the single Qwen tagged function-call format with automatic tool choice. The local adapter assigns a call ID. |

The estimators come from LM-Polygraph. `perplexity` is mean negative token log-likelihood on the paper's scale, `sequence_prob` is the sum, and `entropy` is mean token entropy. The local generator excludes the final EOS from the score and includes it in usage. The API generator checks that the returned bytes cover the action. An absent, truncated or invalid probability record raises an error. Tool execution belongs to the caller.

## OpenAI-compatible service

Send one decision per request to `/v1/redact/chat/completions`. The service uses `model` and `redact_large_model` on the same upstream endpoint by default. Set `redact_large_base_url` and optionally `redact_large_api_key` for a separate expert deployment. Each custom endpoint receives only its own supplied credential. Supply the usual ThinkBooster provider settings. API scoring defaults to `perplexity` and also supports `sequence_prob`. Both normal and tool-enabled streaming responses publish the selected turn. Usage includes both phases and discarded generations.

```json
{
  "model": "small-model",
  "redact_large_model": "large-model",
  "redact_threshold": 0.3,
  "provider": "openai",
  "temperature": 0,
  "messages": [{"role": "user", "content": "Choose left or right. The goal is to your left."}]
}
```

## Calibrate and evaluate on MiniGrid

Run these commands from a source checkout. The example loads the model revisions in `config/redact_minigrid.yaml` and the actual full-view DoorKey 8×8 environment. Its default horizon is 50 actions. An invalid selected command ends the episode as a failure. The history records every action and pose, and records the map whenever it changes.

```sh
pip install -e '.[dev,minigrid]'
python scripts/run_tts_eval.py --config-path ../config --config-name redact_minigrid strategy=redact task=calibrate target=1 output=calibration.json
python scripts/run_tts_eval.py --config-path ../config --config-name redact_minigrid strategy=redact calibration_file=calibration.json output=results.json
```

The shorter entry points `examples/redact_minigrid.py` and `examples/redact_alfworld.py` use the same environment presets and accept the same parameter overrides. Omit `calibration_file` for a single combined run. Override `small.device` and `large.device` with `cuda` or `mps` as appropriate. API backends accept `small.backend=api small.model=MODEL +small.base_url=URL +small.api_key_env=VARIABLE` and corresponding large-model overrides. Configure credentials through the named environment variable. The default API temperature and local greedy decoding make model settings comparable.

Calibration runs only the small model. For each observed score, count the strictly greater scores across all calibration episodes and divide by the number of episodes. Choose the threshold closest to the requested number of deferrals per episode, preferring fewer deferrals in a tie. A random policy draws once per decision, including an invalid proposal, and uses the target divided by the mean calibration episode length. Each final invalid proposal counts in the length even though it has no uncertainty score. Version 2 calibration files preserve these decisions as JSON nulls. Refit older files before comparing random budgets. Set `target_rate=0.15` to derive the target count from the observed calibration length. The resulting evaluation rate can change when the expert changes the trajectory. Replay checks the small-model configuration, metric, generation limits and disjoint evaluation seeds. Use `strategy.threshold=VALUE` for a manual operating point in the comparison.

The JSON report contains the threshold, calibration scores, seeds, selected actions, episode outcomes, latency and per-model calls and tokens. Each delegated decision incurs two small-model and two large-model generations. Prices can be supplied in USD per million input and output tokens, e.g. `'prices.small=[0.1,0.5]'`. The comparison reports unpriced runs with a null cost.

## Calibrate and evaluate on ALFWorld

The text runner opens a named `game.tw-pddl` in TextWorld using ALFWorld's object names. On each turn both proposals see the current observation, interaction history and the admissible commands for that state. The environment executes the selected command once and reports success through its win flag. Invalid commands and the action limit end an episode.

```sh
pip install -e '.[dev,alfworld]'
alfworld-download
python scripts/run_tts_eval.py --config-path ../config --config-name redact_alfworld strategy=redact task=calibrate target=1 output=alfworld-calibration.json
python scripts/run_tts_eval.py --config-path ../config --config-name redact_alfworld strategy=redact calibration_file=alfworld-calibration.json output=alfworld-results.json
```

The default calibration uses two games from `valid_seen`. All four policies replay the same two `valid_unseen` games with a 50-action budget. The JSON report records each game's split/task/trial ID. Override `calibration_games` and `evaluation_games` to select other disjoint games. Set `data_dir=/path/to/json_2.1.1` if the split directories are outside the default ALFWorld data location. The runner shares model, metric, threshold, token accounting and output options with MiniGrid. Each environment requires its own calibration. The measured runs report success, routing decisions, latency and per-model token counts for two Qwen2.5 model pairs. [ALFWorld results](../evaluation/results/redact_alfworld.md)

## Paired quality and compute evaluation

The paired study report records measured outcomes and compute on the selected Qwen2.5 models. [Held-out results](../evaluation/results/redact_paired_quality.md)

Use `constrain_actions=true` in the ALFWorld example to restrict greedy HF decoding to the current admissible commands. Both models receive the same restriction. EOS is permitted after a complete command, including when the command is a prefix of another valid one. The token budget must fit every command and EOS. PPL, SP and MTE use the original full-vocabulary logits at the selected token positions. This makes the selection rule explicit and keeps its mask from artificially inflating confidence.

The MiniGrid example can take `paper_html=/path/to/paper.html`. It extracts figures 7 and 8 from arXiv:2604.07036v1, fills in the task, history, commands and the proposing model's own reasoning, and includes a digest of both templates in its calibration signature.

The fixed 7B/14B study compares the two ALFWorld decoding settings on 36 calibration games and 45 held-out games covering all six task families. It draws one trial per task/scene identifier and excludes the previously inspected identifiers. For MiniGrid it crosses the short and paper prompts with reasoning budgets of 24 and 128 tokens on the original two seeds. Install both environment extras, download the ALFWorld data and run from the repository root:

```sh
curl -fL https://arxiv.org/html/2604.07036v1 -o /tmp/redact-paper.html
python examples/redact_quality_study.py free --data-dir ~/.cache/alfworld/json_2.1.1 --output-dir study
python examples/redact_quality_study.py constrained --data-dir ~/.cache/alfworld/json_2.1.1 --output-dir study
python examples/redact_quality_study.py minigrid --paper-html /tmp/redact-paper.html --output-dir study
```

The following calculation reads the primary result and compares the expert on the same games across the two decoders.

```python
import json
from pathlib import Path

from thinkbooster.redact.comparison import paired_success

free = json.loads(Path("study/free-perplexity.json").read_text())
legal = json.loads(Path("study/constrained-perplexity.json").read_text())
print(free["paired_success"]["small_only"])
print(paired_success(
    legal["results"]["large_only"]["episodes"],
    free["results"]["large_only"]["episodes"],
    "game",
))
```

The primary comparison is PPL against small-only on matched free-decoding ALFWorld games. A positive lower 95% confidence bound for the success-rate difference supports a quality improvement. The report counts gains (only ReDAct wins) and losses (only the reference wins), computes a conservative paired interval from simultaneous exact bounds and reports the two-sided exact McNemar test. SP, MTE and the constrained variants are additional comparisons. For the paper's efficiency claim we examine PPL against large-only, the observed delegation rate and FLOPs together. Our operating criteria are a success-rate lower bound above −5 percentage points, a delegation rate from 12% to 18% and lower compute. The tolerance and margin are choices for this study. Estimates on two MiniGrid seeds are descriptive.

We verified that the 20-action horizon permits a win on each evaluation game. Replaying the shipped ALFWorld walkthroughs through TextWorld reached its win flag in all 45 games. The median route used six actions and the range was three to nine. In MiniGrid, breadth-first search over position, orientation, key possession and open-door state yielded routes that won in the real environment in 20 actions on seed 42 and 10 on seed 43. The two calibration routes took 16 and 14 actions. The models receive only their regular observations and instructions.

Set `small.measure_flops=true large.measure_flops=true` in a standard HF comparison to count supported PyTorch forward operators during reasoning and action generation. Counts include rejected generations. Coverage depends on the PyTorch backend and excludes unsupported operators. Fused attention counts the two dense attention matmuls per query head, including shared KV heads. The study runner measures the first model forward for each exact input and attention-mask shape and reuses that count when a dense, unpadded Qwen forward repeats it. A numerical test compares these counts with full operator profiling. The study reuses deterministic identical turns across policies. Every call is charged its full token count, operator FLOPs and measured generation time, even on cache hits. Its episode `seconds` is this sum of generation times, while `wall_seconds` is elapsed time including the environment and any cache hits. Scored turns in this study collect both logprobs and entropy. For a GPU that fits either model individually, the study accepts `--swap-models`. This keeps the inactive model in host memory using its original precision. Transfers appear in wall time. Standalone example timings use elapsed episode time.

## Tests

```sh
python tests/strategy_registry.py --validate
python -m pytest tests/redact tests/service_app/test_redact.py
```

The CPU tests exercise a complete DoorKey episode, isolated model histories, the threshold boundary, score alignment, token accounting, calibration and publication of the selected tool action. To run the live HTTP test, set `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `REDACT_SMALL_MODEL` and `REDACT_LARGE_MODEL`, then run `python -m pytest tests/redact -m integration`.

For a local Qwen checkpoint with its tool template, set `REDACT_HF_TOOL_MODEL` and run `python -m pytest tests/redact/test_redact_backends.py -m integration` to verify exact entropy over a generated function call.

A [measured four-policy comparison](../evaluation/results/redact_minigrid.md) includes per-model token counts, timings and the command used for the two evaluation episodes.
