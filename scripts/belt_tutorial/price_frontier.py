"""Held-out accuracy against tokens for BELT with one price or all 17, and a token cap.

BELT fits one stop policy per token price. The tutorial page drew BELT-H and
BELT-B from a single price (row 7) with only the threshold moved. Here every
rule is tuned on a random half of the problems to reach a target saving and
scored on the other half:

* ``1 price``: row 7, threshold tuned for the saving (the page's curves);
* ``price by labels``: the published price with the best accuracy on the tuning half;
* ``price without labels``: the price whose own boundary (0) is nearest the
  threshold that gives the saving; uses token counts only.

BELT decides only up to block 128. With ``--tail`` (``forced_answers.py --tail``)
the token cap can cut later too, as a real cap would; the cap restricted to
BELT's decision points is kept for comparison. ``BELT + cap`` stops where a
price's own boundary (0) says so, or at N tokens.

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
from numeric_grade import minerva_correct

DATA = Path(__file__).resolve().parents[2] / "reports" / "belt_tutorial"
TARGETS = (0.1, 0.2, 0.3, 0.4, 0.5)
NEVER, ALWAYS = -1e9, 1e9


def logit(p):
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--forced", type=Path, help="default: the page's own answers")
    ap.add_argument("--tail", type=Path, help="forced answers after block 128")
    ap.add_argument("--hidden", required=True, type=Path)
    ap.add_argument("--policy-h", required=True, type=Path)
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument(
        "--page",
        type=Path,
        help="write the page's frontiers.json entry for this dataset (dense savings)",
    )
    args = ap.parse_args()
    targets = np.arange(0.025, 0.5001, 0.025) if args.page else np.array(TARGETS)

    runs = json.loads((DATA / "trajectories.json").read_text())
    runs = [r for r in runs if r["ds"] == args.dataset]
    forced = {}
    if args.forced:
        for line in args.forced.read_text().splitlines():
            row = json.loads(line)
            forced[row["index"], row["decision"]] = row
    tail = {}
    if args.tail:
        for line in args.tail.read_text().splitlines():
            row = json.loads(line)
            tail.setdefault(row["index"], []).append(row)
    if args.dataset == "minerva":
        gold = {r["i"]: r["gold"] for r in runs}
        for row in [*forced.values(), *(t for rows in tail.values() for t in rows)]:
            row["correct"] = minerva_correct(
                row["forced_answer"], gold[row["index"]], row["correct"]
            )
    n = len(runs)
    m = max(len(r["p"]) + len(tail.get(r["i"], [])) for r in runs)
    early = np.zeros((n, m), bool)  # BELT's own decision points
    mask = np.zeros((n, m), bool)
    right, prefix, cost = np.zeros((3, n, m))
    beliefs = np.zeros((n, m, 5))
    for i, r in enumerate(runs):
        for k, p in enumerate(r["p"]):
            f = forced[r["i"], k] if forced else {"correct": p[6], "forced_tokens": p[8]}
            mask[i, k], early[i, k], right[i, k] = True, True, f["correct"]
            prefix[i, k], cost[i, k] = p[0], p[0] + f["forced_tokens"]
            beliefs[i, k] = [*map(logit, p[1:5]), p[0] / 12000]
        for k, t in enumerate(tail.get(r["i"], []), len(r["p"])):
            mask[i, k], right[i, k], prefix[i, k] = True, t["correct"], t["prefix_tokens"]
            cost[i, k] = t["prefix_tokens"] + t["forced_tokens"]
    ok = np.array([r["ok"] for r in runs], float)
    total = np.array([r["T"] for r in runs], float)

    pb = json.loads((DATA / "policies_b.json").read_text())
    z = (beliefs - np.array(pb["mean"])) / np.array(pb["std"])
    belt_b = [
        np.where(early, z @ np.array(row["w"]) + row["b"], NEVER) for row in pb["rows"]
    ]
    ph = json.loads(args.policy_h.read_text())
    dump = np.load(args.hidden)
    x = dump["hidden"].astype(np.float16).astype(float)
    x = (x - np.array(ph["mean"])) / np.array(ph["std"])
    row_of = {r["i"]: i for i, r in enumerate(runs)}
    where = np.array([(row_of[int(i)], k) for i, k in dump["index"]])
    belt_h = []
    for row in ph["rows"]:
        s = np.full((n, m), NEVER)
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
        v = score[idx][mask[idx]]
        v = np.unique(np.quantile(v[v > NEVER], np.linspace(0, 1, 400)))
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
        "cap, only up to block 128": ("one", [np.where(early, prefix, NEVER)]),
        "BELT-H, 1 price": ("one", [belt_h[7]]),
        "BELT-H, price by labels": ("labels", belt_h),
        "BELT-H, price without labels": ("free", belt_h),
        "BELT-H + cap": ("labels", [np.where(q >= 0, ALWAYS, prefix) for q in belt_h]),
        "BELT-B, 1 price": ("one", [belt_b[7]]),
        "BELT-B, price by labels": ("labels", belt_b),
        "BELT-B, price without labels": ("free", belt_b),
        "BELT-B + cap": ("labels", [np.where(q >= 0, ALWAYS, prefix) for q in belt_b]),
    }
    now = np.where(early, beliefs[:, :, 0], NEVER)
    rules["Now belief only"] = ("one", [now])
    if args.page:
        names = {
            "BELT-H": "BELT-H, price by labels",
            "BELT-B": "BELT-B, price by labels",
            "Now only": "Now belief only",
            "Fixed cap": "fixed token cap",
            "BELT-H 1 price": "BELT-H, 1 price",
        }
        rules = {k: rules[v] for k, v in names.items()}
    acc, tok = np.zeros((2, len(rules), len(targets), n))
    for split in range(args.splits):
        perm = np.random.default_rng(split).permutation(n)
        for a, b in ((perm[: n // 2], perm[n // 2 :]), (perm[n // 2 :], perm[: n // 2])):
            for j, (how, scores) in enumerate(rules.values()):
                for g, target in enumerate(targets):
                    tuned = [(*tune(s, a, target), s) for s in scores]
                    if how == "free":
                        pick = min(tuned, key=lambda t: abs(t[0]) / t[2][a][early[a]].std())
                    else:
                        pick = max(tuned, key=lambda t: t[1])
                    y, c = run(pick[2], pick[0], b)
                    acc[j, g, b] += y / args.splits
                    tok[j, g, b] += c / args.splits

    if args.page:
        entry = {}
        for j, name in enumerate(rules):
            pts = [[0.0, ok.mean(), total.mean()]]
            for g in range(len(targets)):
                saved = 1 - tok[j, g].mean() / total.mean()
                pts.append([saved, acc[j, g].mean(), tok[j, g].mean()])
            pts.sort()
            entry[name] = [[round(x, 4), round(y, 4), round(t, 1)] for x, y, t in pts]
        args.page.write_text(json.dumps(entry, separators=(",", ":")))
        return

    boot = np.random.default_rng(0).integers(0, n, (4000, n))
    print(f"{args.dataset}: n={n}, thinking to the end {100 * ok.mean():.1f}%")
    print("accuracy change in points (realised saving %) | minus the cap [95% over problems]")
    for j, name in enumerate(rules):
        cells = []
        for g in range(len(targets)):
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
