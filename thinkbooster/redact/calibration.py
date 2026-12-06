"""Choose a threshold from small-only episodes (ReDAct section 4.2)."""

import math
from bisect import bisect_right


def calibrate(episodes, target):
    values = sorted(u for episode in episodes for u in episode if u is not None)
    if not values:
        raise ValueError("Calibration requires at least one valid scored action")
    if any(not math.isfinite(u) for u in values):
        raise ValueError("Non-finite calibration score")
    mean_steps = sum(map(len, episodes)) / len(episodes)
    if not 0 <= target <= mean_steps:
        raise ValueError("Target must be between zero and mean episode length")

    def deferrals(threshold):
        return (len(values) - bisect_right(values, threshold)) / len(episodes)

    # Ties prefer fewer large-model calls. Equality stays on the small model.
    threshold = min(set(values), key=lambda u: (abs(deferrals(u) - target), -u))
    return {
        "threshold": threshold,
        "target": target,
        "mean_deferrals": deferrals(threshold),
        "random_probability": target / mean_steps,
    }
