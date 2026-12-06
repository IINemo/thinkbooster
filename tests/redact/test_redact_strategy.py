import math
import threading

import pytest

from thinkbooster.redact.calibration import calibrate
from thinkbooster.redact.generation import ActionEvidenceError, Turn
from thinkbooster.strategies import StrategyReDAct
from thinkbooster.strategies.strategy_base import StrategyCancelled


def turn(content, logprobs=None, entropies=None):
    return Turn(
        {"role": "assistant", "content": content}, 7, 3, "stop", logprobs, entropies
    )


class Script:
    def __init__(self, *turns):
        self.turns = iter(turns)
        self.requests = []

    def __call__(self, messages, limit, metric=None, tools=None):
        self.requests.append((messages, metric, tools))
        return next(self.turns)


@pytest.mark.parametrize(
    "metric,expected",
    [("perplexity", 0.5), ("sequence_prob", 1), ("entropy", math.log(2))],
)
def test_action_scores(metric, expected):
    assert turn("move", [-0.2, -0.8], [math.log(2)] * 2).uncertainty(
        metric
    ) == pytest.approx(expected)


@pytest.mark.parametrize("scores", [None, [], [float("nan")], [-float("inf")], [1.0]])
def test_invalid_evidence(scores):
    policy = StrategyReDAct(
        Script(turn("think"), turn("forward", scores)), Script(), 0.4
    )
    with pytest.raises(ActionEvidenceError):
        policy.decide([])


def test_batch_switch_and_independent_context():
    chats = [[{"role": "user", "content": s}] for s in ["first", "second"]]
    small = Script(
        turn("small thought 1"),
        turn("left", [-1]),
        turn("small thought 2"),
        turn("forward", [-0.5]),
    )
    large = Script(turn("large thought"), turn("right"))
    results = StrategyReDAct(small, large, 0.5).generate_trajectories_batch(
        chats, [9, 3]
    )
    assert [(r["sample_idx"], r["trajectory"]) for r in results] == [
        (9, "right"),
        (3, "forward"),
    ]
    assert small.requests[0] == large.requests[0]
    assert [m["content"] for m in large.requests[1][0]][:-1] == [
        "first",
        "large thought",
    ]
    assert "left" not in str(results)
    assert [r[1] for r in small.requests] == [None, "perplexity", None, "perplexity"]
    assert [r["token_stats"] for r in results] == [
        {"input_tokens": 28, "output_tokens": 12},
        {"input_tokens": 14, "output_tokens": 6},
    ]
    assert results[0]["metadata"]["usage_by_model"]["large"]["calls"] == 2
    assert results[1]["metadata"]["deferred"] is False


def test_cancel_between_phases():
    event = threading.Event()

    def cancel(*args, **kwargs):
        event.set()
        return turn("a thought")

    policy = StrategyReDAct(cancel, Script(), 0.5)
    policy.set_cancel_event(event)
    with pytest.raises(StrategyCancelled):
        policy.decide([])


def test_calibration_uses_episodes_and_observed_candidates():
    episodes = [[1, 2, 2], [3]]
    result = calibrate(episodes, 0.5)
    assert result == {
        "threshold": 2,
        "target": 0.5,
        "mean_deferrals": 0.5,
        "random_probability": 0.25,
    }
    assert calibrate(episodes, 0)["threshold"] == 3
    assert calibrate(episodes, 1)["threshold"] == 2  # tied budgets favour fewer calls
    assert calibrate(episodes, 2)["threshold"] == 1


@pytest.mark.parametrize(
    "episodes,target", [([], 1), ([[]], 0), ([[float("nan")]], 0), ([[1]], 2)]
)
def test_invalid_calibration(episodes, target):
    with pytest.raises(ValueError):
        calibrate(episodes, target)


def test_returns_only_scored_selected_native_call():
    def native(name, logprob=None):
        return Turn(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_" + name,
                        "type": "function",
                        "function": {"name": name, "arguments": "{}"},
                    }
                ],
            },
            7,
            3,
            "tool_calls",
            logprobs=[logprob] if logprob is not None else None,
        )

    small = Script(
        turn("base thought"),
        native("rejected", -2),
        turn("again"),
        native("accepted", -0.1),
    )
    large = Script(turn("independent thought"), native("override"))
    policy = StrategyReDAct(small, large, 0.3)
    first = policy.generate_trajectory([{"role": "user", "content": "step 1"}])
    assert "rejected" not in str(first)
    assert first["assistant_message"]["tool_calls"][0]["id"] == "call_override"
    next_context = [
        first["assistant_message"],
        {"role": "tool", "tool_call_id": "call_override", "content": "done"},
    ]
    second = policy.generate_trajectory(next_context)
    assert second["assistant_message"]["tool_calls"][0]["id"] == "call_accepted"
    assert small.requests[2][0][:-1] == next_context


@pytest.mark.parametrize("probability,calls", [(0, 0), (1, 2)])
def test_random_budget_counts_discarded_small_turns(probability, calls):
    small, large = Script(turn("reason"), turn("left")), Script(
        turn("reason"), turn("right")
    )
    result = StrategyReDAct(
        small, large, mode="random", random_probability=probability
    ).decide([])
    usage = result["metadata"]["usage_by_model"]
    assert (usage["small"]["calls"], usage["large"]["calls"]) == (2, calls)
    assert result["metadata"]["uncertainty"] is None


def test_invalid_command_ends_episode_without_scoring_prose_or_deferring():
    policy = StrategyReDAct(
        Script(turn("think"), turn("I might go left", [-4.0])), Script(), 0.1
    )
    result = policy.decide([], commands=["left", "right"])
    assert result["completion_reason"] == "invalid_action"
    assert result["metadata"]["uncertainty"] is None
    assert not result["metadata"]["deferred"]
    assert result["metadata"]["usage_by_model"]["small"]["calls"] == 2
