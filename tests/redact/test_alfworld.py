import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from thinkbooster.redact import alfworld
from thinkbooster.redact.generation import Turn
from thinkbooster.strategies import StrategyReDAct

GAME = "valid_seen/pick_and_place_simple-Book-None-SideTable-329/trial_T20190908_050633_745514"


def test_real_alfworld_episode():
    root = Path(os.environ.get("ALFWORLD_DATA", "~/.cache/alfworld")).expanduser()
    data = root / "json_2.1.1"
    if (
        "ALFWORLD_DATA" not in os.environ
        and not (data / GAME / "game.tw-pddl").is_file()
    ):
        pytest.skip("Install the ALFWorld games to exercise the TextWorld engine")
    pytest.importorskip("alfworld")
    route = iter(
        [
            "go to bed 1",
            "take book 2 from bed 1",
            "go to sidetable 1",
            "move book 2 to sidetable 1",
        ]
    )

    def small(messages, limit, metric=None, tools=None):
        content = (
            next(route) if metric else "Find the book and move it to the sidetable."
        )
        return Turn({"role": "assistant", "content": content}, 10, 1, "stop", [-0.1])

    result = alfworld.run_episode(
        StrategyReDAct(small, None, 1), GAME, 4, data_dir=data
    )
    assert result["success"] and result["ending"] == "success"
    assert result["game"] == GAME and len(result["steps"]) == 4
    assert all(
        step["usage_by_model"]["small"]["calls"] == 2 for step in result["steps"]
    )


@pytest.mark.parametrize(
    "action,ending",
    [("open fridge 1", "step_limit"), ("take apple 1", "invalid_action")],
)
def test_uses_current_commands_and_closes_episode(
    monkeypatch, tmp_path, action, ending
):
    states = [
        SimpleNamespace(feedback="Find food.", admissible_commands=["go to fridge 1"]),
        SimpleNamespace(
            feedback="The fridge is closed.", admissible_commands=["open fridge 1"]
        ),
        SimpleNamespace(feedback="You open the fridge.", admissible_commands=["look"]),
    ]
    actions = []
    histories = []
    closed = []

    def step(command):
        actions.append(command)
        return states[len(actions)], 0, False

    env = SimpleNamespace(
        reset=lambda: states[0], step=step, close=lambda: closed.append(True)
    )
    monkeypatch.setattr(alfworld, "open_game", lambda path: env)

    def decide(history, commands):
        histories.append(list(history))
        assert list(commands) == states[len(actions)].admissible_commands
        selected = action if actions else "go to fridge 1"
        return {
            "trajectory": selected,
            "completed": selected in commands,
            "metadata": {},
        }

    result = alfworld.run_episode(
        SimpleNamespace(decide=decide), GAME, 2, data_dir=tmp_path
    )
    assert actions == (
        ["go to fridge 1", action] if ending == "step_limit" else ["go to fridge 1"]
    )
    assert histories[1][-2:] == [
        {"role": "assistant", "content": "go to fridge 1"},
        {"role": "user", "content": "The fridge is closed."},
    ]
    assert result["ending"] == ending and not result["success"]
    assert closed == [True]


@pytest.mark.parametrize(
    "invalid",
    ["/absolute/trial", "split/../trial", "split//task/trial", "split/task/./trial"],
)
def test_game_ids_are_canonical(invalid):
    with pytest.raises(ValueError, match="game ID"):
        alfworld.validate_game_id(invalid)


def test_alfworld_hydra_comparison_and_replay(tmp_path, monkeypatch):
    import json
    import runpy

    from hydra import compose, initialize_config_dir

    root = Path(__file__).resolve().parents[2]
    main = runpy.run_path(str(root / "examples/redact_alfworld.py"))["main"]

    with initialize_config_dir(
        version_base=None,
        config_dir=str(root / "config"),
    ):
        cfg = compose(config_name="redact_alfworld", overrides=["strategy=redact"])
    monkeypatch.setenv("ALFWORLD_DATA", str(tmp_path))
    assert cfg.data_dir == str(tmp_path / "json_2.1.1")

    state = SimpleNamespace(feedback="Look around.", admissible_commands=["look"])
    end = SimpleNamespace(won=True)

    def open_game(path):
        return SimpleNamespace(
            reset=lambda: state, step=lambda cmd: (end, 1, True), close=lambda: None
        )

    def model(messages, limit, metric=None, tools=None):
        return Turn({"role": "assistant", "content": "look"}, 4, 1, "stop", [-0.1])

    monkeypatch.setattr(alfworld, "open_game", open_game)
    monkeypatch.setattr("thinkbooster.redact.evaluation.generator", lambda cfg: model)
    cfg.output = str(tmp_path / "calibration.json")
    cfg.task = "calibrate"
    main.__wrapped__(cfg)
    cfg.task = "compare"
    cfg.calibration_file = cfg.output
    cfg.output = str(tmp_path / "comparison.json")
    monkeypatch.syspath_prepend(str(root / "scripts"))
    from run_tts_eval import main as run_evaluation

    run_evaluation.__wrapped__(cfg)
    report = json.loads(Path(cfg.output).read_text())
    assert report["calibration"]["games"] == list(cfg.calibration_games)
    assert set(report["results"]) == {"redact", "random", "small_only", "large_only"}
    for run in report["results"].values():
        assert [ep["game"] for ep in run["episodes"]] == list(cfg.evaluation_games)
        assert run["summary"]["successes"] == 2
    cfg.evaluation_games = cfg.calibration_games
    with pytest.raises(ValueError, match="disjoint"):
        main.__wrapped__(cfg)
