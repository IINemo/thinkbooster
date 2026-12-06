"""Paired binary success on independently selected episodes."""

from scipy.stats import binomtest


def paired_success(candidate, reference, id_key):
    def outcomes(episodes):
        result = {ep[id_key]: ep["success"] for ep in episodes}
        if len(result) != len(episodes) or not result:
            raise ValueError("Expected nonempty, distinct episode IDs")
        return result

    a, b = outcomes(candidate), outcomes(reference)
    if a.keys() != b.keys():
        raise ValueError("Paired comparison requires the same episode IDs")
    gains = sum(a[i] and not b[i] for i in a)
    losses = sum(b[i] and not a[i] for i in a)
    n = len(a)
    # Simultaneous Clopper-Pearson bounds for the two discordant probabilities.
    # Subtraction gives a conservative 95% interval even when all outcomes tie.
    gain_ci = binomtest(gains, n).proportion_ci(0.975)
    loss_ci = binomtest(losses, n).proportion_ci(0.975)
    return {
        "n": n,
        "gains": gains,
        "losses": losses,
        "delta": (gains - losses) / n,
        "ci95": [gain_ci.low - loss_ci.high, gain_ci.high - loss_ci.low],
        "mcnemar_p": binomtest(gains, gains + losses).pvalue if gains + losses else 1.0,
    }
