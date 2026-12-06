"""Calibrate and evaluate ReDAct on MiniGrid DoorKey."""

from pathlib import Path

import hydra

from thinkbooster.redact.evaluation import run_comparison
from thinkbooster.redact.minigrid import ENV_ID, run_episode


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


@hydra.main(version_base=None, config_path="../config", config_name="redact_minigrid")
def main(cfg):
    run_comparison(
        cfg,
        ENV_ID,
        run_episode,
        "seeds",
        prompt_templates=paper_prompts(cfg.paper_html) if cfg.paper_html else None,
    )


if __name__ == "__main__":
    main()
