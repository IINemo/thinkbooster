"""Calibrate and evaluate ReDAct on official ALFWorld TextWorld games."""

from functools import partial

import hydra

from thinkbooster.redact.alfworld import run_episode, validate_game_id
from thinkbooster.redact.evaluation import run_comparison


@hydra.main(version_base=None, config_path="../config", config_name="redact_alfworld")
def main(cfg):
    for game in [*cfg.calibration_games, *cfg.evaluation_games]:
        validate_game_id(game)
    run_comparison(
        cfg, "ALFWorld-TextWorld", partial(run_episode, data_dir=cfg.data_dir), "games"
    )


if __name__ == "__main__":
    main()
