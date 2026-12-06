"""Calibrate and evaluate ReDAct on official ALFWorld TextWorld games."""

import hydra

from thinkbooster.redact.evaluation import run_environment


@hydra.main(version_base=None, config_path="../config", config_name="redact_alfworld")
def main(cfg):
    run_environment(cfg)


if __name__ == "__main__":
    main()
