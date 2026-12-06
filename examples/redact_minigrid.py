"""Calibrate and evaluate ReDAct on MiniGrid DoorKey."""

import hydra

from thinkbooster.redact.evaluation import run_environment


@hydra.main(version_base=None, config_path="../config", config_name="redact_minigrid")
def main(cfg):
    run_environment(cfg)


if __name__ == "__main__":
    main()
