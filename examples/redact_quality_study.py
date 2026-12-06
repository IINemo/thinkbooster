"""Run the paired ReDAct ablations on the official ALFWorld games or MiniGrid."""

import argparse
import hashlib
import json
import random
import time
from copy import deepcopy
from functools import wraps
from pathlib import Path

from hydra import compose, initialize_config_dir

from thinkbooster.redact.evaluation import generator, run_comparison
from thinkbooster.redact.generation import forward_flop_counter


def select_games(data_dir, split, excluded, limit, seed):
    """Choose one solvable trial per task/scene ID. Exclude previously inspected IDs."""
    groups = {}
    excluded = {game.split("/")[1] for game in excluded}
    for path in sorted((data_dir / split).glob("*/*/game.tw-pddl")):
        group = path.parent.parent.name
        if group not in excluded and json.loads(path.read_text()).get("solvable"):
            groups.setdefault(group, []).append(str(path.parent.relative_to(data_dir)))
    rng = random.Random(seed)
    groups = list(groups.values())
    rng.shuffle(groups)
    if not groups:
        raise ValueError(f"No ALFWorld games in {data_dir / split}")
    return [rng.choice(group) for group in groups[:limit]]


class DenseForwardMeter:
    """Measure every new forward shape once for a homogeneous dense Qwen2 model.

    The study uses single, unpadded prompts, a dynamic KV cache and no sliding
    attention. For a given model the matmul counts are invariant to token IDs.
    """

    def __init__(self, model):
        self.total = 0
        self.shapes = {}
        if model.config.model_type != "qwen2" or getattr(
            model.config, "use_sliding_window", False
        ):
            raise ValueError("Shape reuse requires dense Qwen2 with full attention")
        forward = model.forward

        @wraps(forward)
        def measured(*args, **kwargs):
            ids = kwargs.get("input_ids")
            mask = kwargs.get("attention_mask")
            keep = kwargs.get("logits_to_keep", 0)
            key = None
            if (
                not args
                and ids is not None
                and ids.shape[0] == 1
                and mask is not None
                and mask.ndim == 2
                and isinstance(keep, int)
            ):
                key = (
                    tuple(ids.shape),
                    tuple(mask.shape),
                    keep,
                    ids.device,
                    type(kwargs.get("past_key_values")),
                )
            if key in self.shapes:
                output = forward(*args, **kwargs)
                count = self.shapes[key]
            else:
                with forward_flop_counter() as counter:
                    output = forward(*args, **kwargs)
                count = counter.get_total_flops()
                if key is not None:
                    self.shapes[key] = count
            self.total += count
            return output

        model.forward = measured


class TimedGreedyModel:
    """Reuse identical HF generations across policies; charge each use in full."""

    def __init__(self, cfg, activate=None):
        self.activate = activate
        self.device = cfg.device
        load_cfg = deepcopy(cfg)
        if activate:
            load_cfg.device = "cpu"
        load_cfg.measure_flops = False
        self.generate = generator(load_cfg)
        self.meter = DenseForwardMeter(self.generate.model)
        self.cache = {}
        self.seconds = 0.0

    def __call__(self, messages, limit, metric=None, tools=None, **kwargs):
        # The three estimators use the same greedy tokens. Entropy turns also
        # record their original token logprobs for the SP and PPL estimators.
        key = hashlib.sha256(
            json.dumps(
                [messages, limit, bool(metric), tools, kwargs], sort_keys=True
            ).encode()
        ).digest()
        if key not in self.cache:
            if self.activate:
                self.activate(self)
            previous_flops = self.meter.total
            start = time.monotonic()
            turn = self.generate(
                messages, limit, "entropy" if metric else None, tools, **kwargs
            )
            turn.flops = self.meter.total - previous_flops
            self.cache[key] = turn, time.monotonic() - start
        turn, seconds = self.cache[key]
        self.seconds += seconds
        return turn


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("setting", choices=["free", "constrained", "minigrid"])
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--paper-html", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--small-device", default="cuda:0")
    parser.add_argument("--large-device", default="cuda:0")
    parser.add_argument(
        "--swap-models",
        action="store_true",
        help="Keep only the active model on GPU and retain both original weight dtypes",
    )
    args = parser.parse_args()
    mini = args.setting == "minigrid"
    with initialize_config_dir(
        version_base=None,
        config_dir=str(Path(__file__).resolve().parents[1] / "config"),
    ):
        cfg = compose(config_name="redact_minigrid" if mini else "redact_alfworld")
    cfg.small.model = "Qwen/Qwen2.5-7B-Instruct"
    cfg.small.revision = "a09a35458c702b33eeacc393d103063234e8bc28"
    cfg.small.device = args.small_device
    cfg.large.model = "Qwen/Qwen2.5-14B-Instruct"
    cfg.large.revision = "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"
    cfg.large.device = args.large_device
    cfg.small.measure_flops = cfg.large.measure_flops = True
    cfg.max_steps = 20
    cfg.strategy.action_tokens = 16 if mini else 32
    cfg.target_rate = 0.15
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if mini:
        from redact_minigrid import paper_prompts

        from thinkbooster.redact.minigrid import ENV_ID, run_episode

        if not args.paper_html:
            parser.error("MiniGrid requires --paper-html for figures 7 and 8")
        templates = paper_prompts(args.paper_html)
        env, key = ENV_ID, "seeds"
        cfg.calibration_seeds = [993, 994]
        cfg.evaluation_seeds = [42, 43]
        settings = [
            (
                f"{prompt}-{budget}",
                budget,
                templates if prompt == "paper" else None,
                "perplexity",
            )
            for prompt in ("short", "paper")
            for budget in (24, 128)
        ]
    else:
        from functools import partial

        from thinkbooster.redact.alfworld import run_episode as run_alfworld

        if not args.data_dir:
            parser.error("ALFWorld requires --data-dir pointing at json_2.1.1")
        env, key = "ALFWorld-TextWorld", "games"
        cfg.data_dir = str(args.data_dir)
        run_episode = partial(run_alfworld, data_dir=args.data_dir)
        cfg.constrain_actions = args.setting == "constrained"
        cfg.calibration_games = select_games(
            args.data_dir, "valid_seen", cfg.calibration_games, 36, 997
        )
        cfg.evaluation_games = select_games(
            args.data_dir, "valid_unseen", cfg.evaluation_games, None, 47
        )
        settings = [
            (metric, 24, None, metric)
            for metric in ("perplexity", "sequence_prob", "entropy")
        ]
    models = {}

    def activate(model):
        if str(model.generate.model.device) == model.device:
            return
        for other in models.values():
            if other is not model and other.generate.model.device.type != "cpu":
                other.generate.model.to("cpu")
        model.generate.model.to(model.device)

    def model_factory(model_cfg):
        if model_cfg.model not in models:
            models[model_cfg.model] = TimedGreedyModel(
                model_cfg, activate if args.swap_models else None
            )
        return models[model_cfg.model]

    completed = 0

    def timed_episode(*params):
        nonlocal completed
        before = sum(m.seconds for m in models.values())
        ep = run_episode(*params)
        ep["wall_seconds"] = ep["seconds"]
        ep["seconds"] = sum(m.seconds for m in models.values()) - before
        completed += 1
        if completed % 10 == 0:
            print(
                f"{args.setting} {name}: {completed} episodes, policy={params[0].mode}",
                flush=True,
            )
        return ep

    for name, budget, prompts, metric in settings:
        if mini:
            cfg.paper_html = str(args.paper_html) if prompts else None
        cfg.strategy.metric = metric
        cfg.strategy.reasoning_tokens = budget
        cfg.output = str(args.output_dir / f"{args.setting}-{name}.json")
        print("Starting", name, budget, flush=True)
        run_comparison(
            cfg,
            env,
            timed_episode,
            key,
            prompt_templates=prompts,
            model_factory=model_factory,
        )


if __name__ == "__main__":
    main()
