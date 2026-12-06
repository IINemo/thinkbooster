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
python examples/redact_minigrid.py task=calibrate target=1 output=calibration.json
python examples/redact_minigrid.py calibration_file=calibration.json output=results.json
```

Omit `calibration_file` for a single combined run. Override `small.device` and `large.device` with `cuda` or `mps` as appropriate. API backends accept `small.backend=api small.model=MODEL +small.base_url=URL +small.api_key_env=VARIABLE` and corresponding large-model overrides. Configure credentials through the named environment variable. The default API temperature and local greedy decoding make model settings comparable.

Calibration runs only the small model. For each observed score, count the strictly greater scores across all calibration episodes and divide by the number of episodes. Choose the threshold closest to the requested number of deferrals per episode, preferring fewer deferrals in a tie. A random policy uses the target divided by the mean calibration episode length. Replay checks the small-model configuration, metric, generation limits and disjoint evaluation seeds. Use `strategy.threshold=VALUE` for a manual operating point in the comparison.

The JSON report contains the threshold, calibration scores, seeds, selected actions, episode outcomes, latency and per-model calls and tokens. Each delegated decision incurs two small-model and two large-model generations. Prices can be supplied in USD per million input and output tokens, e.g. `'prices.small=[0.1,0.5]'`. The comparison reports unpriced runs with a null cost.

## Calibrate and evaluate on ALFWorld

The text runner opens a named `game.tw-pddl` in TextWorld using ALFWorld's object names. On each turn both proposals see the current observation, interaction history and the admissible commands for that state. The environment executes the selected command once and reports success through its win flag. Invalid commands and the action limit end an episode.

```sh
pip install -e '.[dev,alfworld]'
alfworld-download
python examples/redact_alfworld.py task=calibrate target=1 output=alfworld-calibration.json
python examples/redact_alfworld.py calibration_file=alfworld-calibration.json output=alfworld-results.json
```

The default calibration uses two games from `valid_seen`. All four policies replay the same two `valid_unseen` games with a 50-action budget. The JSON report records each game's split/task/trial ID. Override `calibration_games` and `evaluation_games` to select other disjoint games. Set `data_dir=/path/to/json_2.1.1` if the split directories are outside the default ALFWorld data location. The runner shares model, metric, threshold, token accounting and output options with MiniGrid. Each environment requires its own calibration. The measured runs report success, routing decisions, latency and per-model token counts for two Qwen2.5 model pairs. [ALFWorld results](../evaluation/results/redact_alfworld.md)

## Tests

```sh
python tests/strategy_registry.py --validate
python -m pytest tests/redact tests/service_app/test_redact.py
```

The CPU tests exercise a complete DoorKey episode, isolated model histories, the threshold boundary, score alignment, token accounting, calibration and publication of the selected tool action. To run the live HTTP test, set `OPENAI_BASE_URL`, `OPENAI_API_KEY`, `REDACT_SMALL_MODEL` and `REDACT_LARGE_MODEL`, then run `python -m pytest tests/redact -m integration`.

For a local Qwen checkpoint with its tool template, set `REDACT_HF_TOOL_MODEL` and run `python -m pytest tests/redact/test_redact_backends.py -m integration` to verify exact entropy over a generated function call.

A [measured four-policy comparison](../evaluation/results/redact_minigrid.md) includes per-model token counts, timings and the command used for the two evaluation episodes.
