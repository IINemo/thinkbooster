"""Calibrate and evaluate ReDAct on MiniGrid DoorKey."""

import hydra

from thinkbooster.redact.evaluation import run_comparison
from thinkbooster.redact.minigrid import ENV_ID, run_episode


@hydra.main(version_base=None, config_path="../config", config_name="redact_minigrid")
def main(cfg):
    run_comparison(cfg, ENV_ID, run_episode, "seeds")


if __name__ == "__main__":
    main()
