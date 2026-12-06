"""Full-view MiniGrid DoorKey episodes for ReDAct."""

import time
from pathlib import Path

from minigrid.core.constants import DIR_TO_VEC

ENV_ID = "MiniGrid-DoorKey-8x8-v0"
COMMANDS = ("left", "right", "forward", "pickup", "toggle", "drop")


def paper_prompts(path):
    from bs4 import BeautifulSoup

    page = BeautifulSoup(Path(path).read_text(), "html.parser")
    templates = {}
    for name, figure in (("reasoning", "A5.F7"), ("action", "A5.F8")):
        element = page.find("figure", id=figure)
        if element is None:
            raise ValueError(f"Missing ReDAct prompt figure {figure}")
        text = "\n".join(
            line.get_text(" ", strip=True) for line in element.select("span.ltx_p")
        )
        placeholders = ["{DESCRIPTION}", "{HISTORY}", "{AVAILABLE_COMMANDS}"]
        if name == "action":
            placeholders.append("{THOUGHTS}")
        if not all(p in text for p in placeholders):
            raise ValueError(f"Unrecognized format for figure {figure}")
        templates[name] = text
    return templates


def describe(env):
    """Return the pose and full map separately so unchanged maps can be shared."""
    grid = env.unwrapped
    items = []
    for y in range(grid.height):
        row = []
        for x in range(grid.width):
            obj = grid.grid.get(x, y)
            symbol = (
                "."
                if obj is None
                else {
                    "wall": "#",
                    "key": "K",
                    "goal": "G",
                    "door": "D",
                }.get(obj.type, obj.type)
            )
            if obj and obj.type == "door":
                symbol = "/" if obj.is_open else ("L" if obj.is_locked else "D")
            row.append(symbol)
        items.append(" ".join(row))
    x, y = grid.agent_pos
    dx, dy = DIR_TO_VEC[grid.agent_dir]
    return (
        f"Position ({x},{y}), facing ({dx},{dy}), carrying "
        f"{grid.carrying.type if grid.carrying else 'nothing'}.",
        "Grid rows are y, columns x, starting at 0. "
        "# wall, . floor, K key, L locked door, D closed door, / open door, G goal.\n"
        + "\n".join(items),
    )


def run_episode(strategy, seed, max_steps):
    import gymnasium as gym

    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    env = gym.make(ENV_ID)
    started = time.monotonic()
    trace = []
    try:
        env.reset(seed=seed)
        history = [
            {
                "role": "system",
                "content": (
                    "Use the key to unlock the door and reach the goal. First get the key, then open "
                    "the door, then move onto the goal. Pickup and toggle affect the cell in front. "
                    "Left and right rotate you. Available actions: "
                    + ", ".join(COMMANDS)
                ),
            }
        ]
        success = False
        ending = "step_limit"
        previous_map = None
        for _ in range(max_steps):
            pose, grid = describe(env)
            # A map remains in the chat until changed. Keep every pose and action.
            observation = pose if grid == previous_map else pose + "\n" + grid
            previous_map = grid
            history.append({"role": "user", "content": observation})
            result = strategy.decide(history, COMMANDS)
            action = result["trajectory"]
            trace.append({"action": action, **result["metadata"]})
            if not result["completed"]:
                ending = "invalid_action"
                break
            _, reward, terminated, truncated, _ = env.step(
                env.unwrapped.actions[action]
            )
            history.append({"role": "assistant", "content": action})
            if terminated or truncated:
                success = reward > 0
                ending = "success" if success else "environment_end"
                break
        return {
            "seed": seed,
            "success": success,
            "ending": ending,
            "steps": trace,
            "seconds": time.monotonic() - started,
        }
    finally:
        env.close()
