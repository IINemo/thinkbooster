"""Shared calibration and four-policy evaluation for ReDAct environments."""

import hashlib
import json
import os
from functools import partial
from pathlib import Path

from omegaconf import OmegaConf

from thinkbooster.redact.calibration import calibrate
from thinkbooster.redact.comparison import paired_success
from thinkbooster.redact.generation import APIActionGenerator, HFActionGenerator
from thinkbooster.strategies.strategy_redact import StrategyReDAct


def generator(cfg):
    if cfg.backend == "hf":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg.model, revision=cfg.revision)
        model = AutoModelForCausalLM.from_pretrained(
            cfg.model, revision=cfg.revision, torch_dtype="auto"
        )
        return HFActionGenerator(
            model.to(cfg.device).eval(),
            tokenizer,
            measure_flops=cfg.get("measure_flops", False),
        )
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
    for role, counts in usage.items():
        active = [
            s["usage_by_model"][role]
            for s in steps
            if s["usage_by_model"][role]["calls"]
        ]
        if active and all("flops" in row for row in active):
            counts["flops"] = sum(row["flops"] for row in active)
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


def run_environment(cfg):
    """Run the selected agent benchmark with its native observations and actions."""
    environment = cfg.get("environment")
    if environment == "minigrid":
        from thinkbooster.redact.minigrid import ENV_ID, paper_prompts, run_episode

        return run_comparison(
            cfg,
            ENV_ID,
            run_episode,
            "seeds",
            prompt_templates=paper_prompts(cfg.paper_html) if cfg.paper_html else None,
        )
    if environment == "alfworld":
        from thinkbooster.redact.alfworld import run_episode, validate_game_id

        for game in [*cfg.calibration_games, *cfg.evaluation_games]:
            validate_game_id(game)
        return run_comparison(
            cfg,
            "ALFWorld-TextWorld",
            partial(run_episode, data_dir=cfg.data_dir),
            "games",
        )
    raise ValueError(
        "ReDAct requires an environment preset: redact_minigrid or redact_alfworld"
    )


def run_comparison(
    cfg,
    environment,
    run_episode,
    episode_key,
    *,
    prompt_templates=None,
    model_factory=None,
):
    calibration_ids = list(cfg[f"calibration_{episode_key}"])
    evaluation_ids = list(cfg[f"evaluation_{episode_key}"])
    if cfg.task not in {"calibrate", "compare"}:
        raise ValueError("Choose task=calibrate or task=compare")
    settings = OmegaConf.to_container(cfg.strategy, resolve=True)
    settings.pop(
        "type", None
    )  # Hydra selection is not a policy or calibration parameter.
    manual = settings.pop("threshold")
    constrained = cfg.get("constrain_actions", False)
    if constrained and any(cfg[role].backend != "hf" for role in ("small", "large")):
        raise ValueError("Constrained text actions require local HF generators")
    rate = cfg.get("target_rate")
    if rate is not None and not 0 <= rate <= 1:
        raise ValueError("target_rate must be between 0 and 1")
    signature = {
        "environment": environment,
        "protocol_version": 2,
        "constrain_actions": constrained,
        "prompt_digest": hashlib.sha256(
            json.dumps(prompt_templates, sort_keys=True).encode()
        ).hexdigest(),
        "small": OmegaConf.to_container(cfg.small),
        "max_steps": cfg.max_steps,
        **settings,
    }
    if cfg.task == "compare" and (
        not evaluation_ids or len(set(evaluation_ids)) != len(evaluation_ids)
    ):
        raise ValueError("Provide distinct evaluation episodes")
    if cfg.calibration_file:
        cal = json.loads(Path(cfg.calibration_file).read_text())["calibration"]
        if (
            cal["signature"] != signature
            or cal.get("target_rate") != rate
            or (rate is None and cal["target"] != cfg.target)
        ):
            raise ValueError("Incompatible calibration settings")
        calibration_ids = cal[episode_key]
    if (
        not calibration_ids
        or len(set(calibration_ids)) != len(calibration_ids)
        or set(calibration_ids) & set(evaluation_ids)
    ):
        raise ValueError(
            "Provide distinct, disjoint calibration and evaluation episodes"
        )
    settings.update(constrain_actions=constrained, prompt_templates=prompt_templates)
    make_model = model_factory or generator
    small = make_model(cfg.small)
    if not cfg.calibration_file:
        policy = StrategyReDAct(small, None, mode="calibrate", **settings)
        calibration_runs = [
            run_episode(policy, episode_id, cfg.max_steps)
            for episode_id in calibration_ids
        ]
        scores = [[s["uncertainty"] for s in ep["steps"]] for ep in calibration_runs]
        cal = {
            **calibrate(
                scores,
                (
                    cfg.target
                    if rate is None
                    else rate * sum(map(len, scores)) / len(scores)
                ),
            ),
            "target_rate": rate,
            episode_key: calibration_ids,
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
    large = make_model(cfg.large)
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
            run_episode(policy, episode_id, cfg.max_steps)
            for episode_id in evaluation_ids
        ]
        summary = summarize(episodes, cfg.prices)
        report["results"][mode] = {"episodes": episodes, "summary": summary}
        print(mode, json.dumps(summary), flush=True)
    id_key = "game" if episode_key == "games" else "seed"
    runs = report["results"]
    report["paired_success"] = {
        mode: paired_success(runs["redact"]["episodes"], runs[mode]["episodes"], id_key)
        for mode in ("small_only", "random", "large_only")
    }
    Path(cfg.output).write_text(json.dumps(report, indent=2) + "\n")
