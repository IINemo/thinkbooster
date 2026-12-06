import json
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from thinkbooster.redact.generation import Turn

pytest.importorskip("minigrid")


def test_common_runner_solves_real_doorkey_episode(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from run_tts_eval import main as run_evaluation

    # Fixed seed 42: key at (1,1), door at (2,3), goal at (6,6).
    route = [
        "left",
        "left",
        *(["forward"] * 3),
        "pickup",
        "left",
        "left",
        "forward",
        "left",
        "toggle",
        *(["forward"] * 5),
        "right",
        *(["forward"] * 3),
    ]

    def model(messages, limit, metric=None, tools=None):
        if messages[-1]["content"].startswith("Output exactly one"):
            # The last assistant turn is the model's reasoning for the current action.
            taken = sum(m["role"] == "assistant" for m in messages[:-2])
            content = route[taken]
        else:
            content = "Consider position and facing."
        return Turn({"role": "assistant", "content": content}, 10, 1, "stop", [-0.1])

    monkeypatch.setattr("thinkbooster.redact.evaluation.generator", lambda cfg: model)
    output = tmp_path / "episodes.json"
    with initialize_config_dir(version_base=None, config_dir=str(root / "config")):
        cfg = compose(
            config_name="redact_minigrid",
            overrides=[
                "strategy=redact",
                "calibration_seeds=[993]",
                "evaluation_seeds=[42]",
                "max_steps=20",
                f"output={output}",
            ],
        )
    run_evaluation.__wrapped__(cfg)
    result = json.loads(output.read_text())["results"]["redact"]["episodes"][0]
    assert result["success"]
    assert result["ending"] == "success"
    assert len(result["steps"]) == 20
    assert all(s["usage_by_model"]["small"]["calls"] == 2 for s in result["steps"])


def test_hydra_calibration_replay_and_manual_threshold(tmp_path, monkeypatch):
    import importlib.util

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location(
        "redact_example", root / "examples/redact_minigrid.py"
    )
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)

    def always_left(messages, limit, metric=None, tools=None):
        return Turn({"role": "assistant", "content": "left"}, 5, 1, "stop", [-0.4])

    monkeypatch.setattr(
        "thinkbooster.redact.evaluation.generator", lambda cfg: always_left
    )
    output = tmp_path / "calibration.json"
    with initialize_config_dir(version_base=None, config_dir=str(root / "config")):
        cfg = compose(
            config_name="redact_minigrid",
            overrides=[
                "strategy=redact",
                "task=calibrate",
                "max_steps=2",
                "target=0",
                "calibration_seeds=[2]",
                "evaluation_seeds=[8]",
                f"output={output}",
            ],
        )
    example.main.__wrapped__(cfg)
    assert json.loads(output.read_text())["calibration"]["threshold"] == 0.4
    cfg.task = "compare"
    cfg.calibration_file = str(output)
    cfg.output = str(tmp_path / "eval.json")
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from run_tts_eval import main as run_evaluation

    run_evaluation.__wrapped__(cfg)
    assert (
        json.loads(Path(cfg.output).read_text())["results"]["redact"]["summary"][
            "deferred_steps"
        ]
        == 0
    )
    cfg.strategy.threshold = -1.0
    example.main.__wrapped__(cfg)
    stats = json.loads(Path(cfg.output).read_text())["results"]["redact"]["summary"]
    assert stats["deferred_steps"] == 2 and stats["usage"]["large"]["calls"] == 4
    cfg.evaluation_seeds = [2]
    with pytest.raises(ValueError, match="disjoint"):
        example.main.__wrapped__(cfg)
    cfg.evaluation_seeds = [8]
    cfg.strategy.metric = "entropy"
    with pytest.raises(ValueError, match="Incompatible"):
        example.main.__wrapped__(cfg)
