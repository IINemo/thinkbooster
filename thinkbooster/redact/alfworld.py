"""ALFWorld episodes with a fixed game and state-dependent text commands."""

import time
from pathlib import Path


def validate_game_id(game):
    parts = Path(game).parts
    if (
        len(parts) != 3
        or game != "/".join(parts)
        or any(part in {"/", ".", ".."} for part in parts)
    ):
        raise ValueError(
            f"Expected an ALFWorld game ID of the form split/task/trial: {game!r}"
        )


def open_game(game_file):
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

    if not game_file.is_file():
        raise FileNotFoundError(
            f"Missing ALFWorld game {game_file}. Run alfworld-download or set data_dir."
        )
    return textworld.start(
        str(game_file),
        request_infos=textworld.EnvInfos(won=True, admissible_commands=True),
        wrappers=[AlfredDemangler()],
    )


def run_episode(strategy, game, max_steps, *, data_dir):
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    validate_game_id(game)
    env = open_game(Path(data_dir).expanduser() / game / "game.tw-pddl")
    started = time.monotonic()
    try:
        state = env.reset()
        history = [
            {
                "role": "system",
                "content": "Complete the household task described in the observation.",
            }
        ]
        trace = []
        ending = "step_limit"
        for _ in range(max_steps):
            history.append({"role": "user", "content": state.feedback})
            commands = tuple(state.admissible_commands)
            decision = strategy.decide(history, commands)
            action = decision["trajectory"]
            trace.append({"action": action, **decision["metadata"]})
            if not decision["completed"] or action not in commands:
                ending = "invalid_action"
                break
            state, _, done = env.step(action)
            if done:
                ending = "success" if state.won else "environment_end"
                break
            history.append({"role": "assistant", "content": action})
        return {
            "game": game,
            "success": ending == "success",
            "ending": ending,
            "steps": trace,
            "seconds": time.monotonic() - started,
        }
    finally:
        env.close()
