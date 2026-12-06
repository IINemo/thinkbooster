"""Run with python examples/redact_minigrid.py from the repository root."""

import json
import os
from pathlib import Path

import hydra
from omegaconf import OmegaConf

from thinkbooster.redact.calibration import calibrate
from thinkbooster.redact.generation import APIActionGenerator, HFActionGenerator
from thinkbooster.redact.minigrid import ENV_ID, run_episode
from thinkbooster.strategies.strategy_redact import StrategyReDAct


def generator(cfg):
    if cfg.backend == "hf":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.revision)
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model, revision=cfg.revision, torch_dtype="auto"
        )
        return HFActionGenerator(model.to(cfg.device).eval(), tokenizer)
    if cfg.backend == "api":
        from openai import OpenAI

        client = OpenAI(
            base_url=cfg.get("base_url"),
            api_key=os.environ[cfg.get("api_key_env", "OPENAI_API_KEY")],
        )
        return APIActionGenerator(client, cfg.model)
    raise ValueError(f"Unknown backend {cfg.backend}")


def summarize(episodes, prices):
    steps = [step for episode in episodes for step in episode["steps"]]
    usage = {
        role: {
            key: sum(step["usage_by_model"][role][key] for step in steps)
            for key in ("calls", "input_tokens", "output_tokens")
        }
        for role in ("small", "large")
    }
    cost = 0.0
    for role, counts in usage.items():
        if counts["calls"]:
            if prices[role] is None:
                cost = None
                break
            p_in, p_out = prices[role]
            cost += (
                counts["input_tokens"] * p_in + counts["output_tokens"] * p_out
            ) / 1e6
    deferred = sum(step["deferred"] for step in steps)
    return {
        "successes": sum(ep["success"] for ep in episodes),
        "episodes": len(episodes),
        "steps": len(steps),
        "deferred_steps": deferred,
        "deferral_rate": deferred / len(steps),
        "usage": usage,
        "cost_usd": cost,
        "seconds": sum(ep["seconds"] for ep in episodes),
    }


@hydra.main(version_base=None, config_path="../config", config_name="redact_minigrid")
def main(cfg):
    if cfg.task not in {"calibrate", "compare"}:
        raise ValueError("Choose task=calibrate or task=compare")
    settings = OmegaConf.to_container(cfg.strategy, resolve=True)
    manual = settings.pop("threshold")
    signature = {
        "environment": ENV_ID,
        "protocol_version": 1,
        "small": OmegaConf.to_container(cfg.small),
        "max_steps": cfg.max_steps,
        **settings,
    }
    if cfg.task == "compare" and (
        not cfg.evaluation_seeds
        or len(set(cfg.evaluation_seeds)) != len(cfg.evaluation_seeds)
    ):
        raise ValueError("Provide distinct evaluation seeds")
    if cfg.calibration_file:
        cal = json.loads(Path(cfg.calibration_file).read_text())["calibration"]
        if cal["signature"] != signature or cal["target"] != cfg.target:
            raise ValueError("Incompatible calibration settings")
        seeds = cal["seeds"]
    else:
        seeds = list(cfg.calibration_seeds)
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or set(seeds) & set(cfg.evaluation_seeds)
    ):
        raise ValueError("Provide distinct, disjoint calibration and evaluation seeds")
    small = generator(cfg.small)
    if not cfg.calibration_file:
        policy = StrategyReDAct(small, None, mode="calibrate", **settings)
        calibration_runs = [run_episode(policy, seed, cfg.max_steps) for seed in seeds]
        scores = [
            [s["uncertainty"] for s in ep["steps"] if s["uncertainty"] is not None]
            for ep in calibration_runs
        ]
        cal = {
            **calibrate(scores, cfg.target),
            "seeds": seeds,
            "signature": signature,
            "scores": scores,
        }
    report = {
        "config": OmegaConf.to_container(cfg, resolve=True),
        "calibration": cal,
        "results": {},
    }
    if cfg.task == "calibrate":
        Path(cfg.output).write_text(json.dumps(report, indent=2) + "\n")
        return
    large = generator(cfg.large)
    for mode in ("small_only", "large_only", "random", "redact"):
        policy = StrategyReDAct(
            small,
            large,
            mode=mode,
            **settings,
            seed=cfg.random_seed,
            threshold=cal["threshold"] if manual is None else manual,
            random_probability=cal["random_probability"],
        )
        episodes = [
            run_episode(policy, seed, cfg.max_steps) for seed in cfg.evaluation_seeds
        ]
        summary = summarize(episodes, cfg.prices)
        report["results"][mode] = {"episodes": episodes, "summary": summary}
        print(mode, json.dumps(summary), flush=True)
    Path(cfg.output).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
