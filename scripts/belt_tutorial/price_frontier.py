"""Held-out accuracy against tokens for BELT with one price or all 17, and a token cap.

BELT fits one stop policy per token price. The tutorial page drew BELT-H and
BELT-B from a single price (row 7) with only the threshold moved. Here every
rule is tuned on a random half of the problems to reach a target saving and
scored on the other half:

* ``1 price``: row 7, threshold tuned for the saving (the page's curves);
* ``price by labels``: the published price with the best accuracy on the tuning half;
* ``price without labels``: the price whose own boundary (0) is nearest the
  threshold that gives the saving; uses token counts only.

Inputs: the page's ``trajectories.json``, forced answers (``forced_answers.py``),
states (``dump_hidden.py``) and BELT's published seed-0 policies.

    python scripts/belt_tutorial/price_frontier.py --dataset math500 \
        --forced math500_forced.jsonl --hidden math500_hidden.npz \
        --policy-h belt_h_r_seed0.json
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "reports" / "belt_tutorial"
TARGETS = (0.1, 0.2, 0.3, 0.4, 0.5)


def logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--forced", type=Path, help="default: the page's own answers")
    ap.add_argument("--hidden", required=True, type=Path)
    ap.add_argument("--policy-h", required=True, type=Path)
    ap.add_argument("--splits", type=int, default=20)
    args = ap.parse_args()

    runs = json.loads((DATA / "trajectories.json").read_text())
    runs = [r for r in runs if r["ds"] == args.dataset]
    forced = {}
    if args.forced:
        for line in args.forced.read_text().splitlines():
            row = json.loads(line)
            forced[row["index"], row["decision"]] = row
    n, m = len(runs), max(len(r["p"]) for r in runs)
    mask = np.zeros((n, m), bool)
    right, prefix, cost = np.zeros((3, n, m))
    beliefs = np.zeros((n, m, 5))
    for i, r in enumerate(runs):
        for k, p in enumerate(r["p"]):
            f = forced[r["i"], k] if forced else {"correct": p[6], "forced_tokens": p[8]}
            mask[i, k], right[i, k] = True, f["correct"]
            prefix[i, k], cost[i, k] = p[0], p[0] + f["forced_tokens"]
            beliefs[i, k] = [*map(logit, p[1:5]), p[0] / 12000]
    ok = np.array([r["ok"] for r in runs], float)
    total = np.array([r["T"] for r in runs], float)

    pb = json.loads((DATA / "policies_b.json").read_text())
    z = (beliefs - np.array(pb["mean"])) / np.array(pb["std"])
    belt_b = [z @ np.array(row["w"]) + row["b"] for row in pb["rows"]]
    ph = json.loads(args.policy_h.read_text())
    dump = np.load(args.hidden)
    x = dump["hidden"].astype(np.float16).astype(float)
    x = (x - np.array(ph["mean"])) / np.array(ph["std"])
    row_of = {r["i"]: i for i, r in enumerate(runs)}
    where = np.array([(row_of[int(i)], k) for i, k in dump["index"]])
    belt_h = []
    for row in ph["rows"]:
        s = np.zeros((n, m))
        s[where[:, 0], where[:, 1]] = x @ np.array(row["w"]) + row["b"]
        belt_h.append(s)

    def run(score, threshold, idx):
        hit = mask[idx] & (score[idx] >= threshold)
        stop, k, a = hit.any(1), hit.argmax(1), np.arange(len(idx))
        return (
            np.where(stop, right[idx][a, k], ok[idx]),
            np.where(stop, cost[idx][a, k], total[idx]),
        )

    def tune(score, idx, saving):
        v = np.unique(np.quantile(score[idx][mask[idx]], np.linspace(0, 1, 400)))
        lo, hi = 0, len(v) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if 1 - run(score, v[mid], idx)[1].mean() / total[idx].mean() >= saving:
                lo = mid
            else:
                hi = mid - 1
        return v[lo], run(score, v[lo], idx)[0].mean()

    rules = {
        "fixed token cap": ("one", [prefix]),
        "BELT-H, 1 price": ("one", [belt_h[7]]),
        "BELT-H, price by labels": ("labels", belt_h),
        "BELT-H, price without labels": ("free", belt_h),
        "BELT-B, 1 price": ("one", [belt_b[7]]),
        "BELT-B, price by labels": ("labels", belt_b),
        "BELT-B, price without labels": ("free", belt_b),
    }
    acc, tok = np.zeros((2, len(rules), len(TARGETS), n))
    for split in range(args.splits):
        perm = np.random.default_rng(split).permutation(n)
        for a, b in ((perm[: n // 2], perm[n // 2 :]), (perm[n // 2 :], perm[: n // 2])):
            for j, (how, scores) in enumerate(rules.values()):
                for g, target in enumerate(TARGETS):
                    tuned = [(*tune(s, a, target), s) for s in scores]
                    if how == "free":
                        pick = min(tuned, key=lambda t: abs(t[0]) / t[2][a][mask[a]].std())
                    else:
                        pick = max(tuned, key=lambda t: t[1])
                    y, c = run(pick[2], pick[0], b)
                    acc[j, g, b] += y / args.splits
                    tok[j, g, b] += c / args.splits

    boot = np.random.default_rng(0).integers(0, n, (4000, n))
    print(f"{args.dataset}: n={n}, thinking to the end {100 * ok.mean():.1f}%")
    print("accuracy change in points (realised saving %) | minus the cap [95% over problems]")
    for j, name in enumerate(rules):
        cells = []
        for g in range(len(TARGETS)):
            d = 100 * (acc[j, g] - acc[0, g])
            lo, hi = np.quantile(d[boot].mean(1), [0.025, 0.975])
            saved = 100 * (1 - tok[j, g].mean() / total.mean())
            cells.append(
                f"{100 * (acc[j, g] - ok).mean():6.1f} ({saved:2.0f})"
                + (f" | {d.mean():+5.1f} [{lo:+5.1f},{hi:+5.1f}]" if j else " " * 24)
            )
        print(f"{name:30s}", "  ".join(cells))


if __name__ == "__main__":
    main()
