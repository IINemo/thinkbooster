"""BELT-B against a token cap on never-stop Qwen3.6 runs, tuned and scored on different problems.

Every rule is tuned on a random half of the problems to reach a target saving and
scored on the other half (20 splits), as ``scripts/belt_tutorial/price_frontier.py``
does for Qwen3-1.7B. BELT picks its price and threshold on the tuning half. The
token cap can cut at every 4th block end, also after BELT's last decision. Seeds of
one benchmark are pooled, and all runs of a problem stay in the same half.

    python heldout_frontier.py --runs <eval>/runs/aime2025/natural/seed{1,2,3,4} \\
        --policies <eval>/policies --out aime2025_heldout.json
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "belt_tutorial"))
from numeric_grade import minerva_correct  # noqa: E402

TARGETS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
BELIEFS = ("q", "v", "r", "stability")
NEVER = -1e9


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, type=Path)
    ap.add_argument("--policies", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument(
        "--free",
        action="store_true",
        help="grade stops by full answers (never_stop_batch.py --stage free)",
    )
    ap.add_argument("--dense", action="store_true", help="every 2.5%% saved, for the page's chart")
    args = ap.parse_args()
    targets = np.arange(0.025, 0.8001, 0.025) if args.dense else np.array(TARGETS)

    chains = []  # problem, final correct, total tokens, [(prefix, cost, correct, beliefs|None)]
    for run in args.runs:
        minerva = "minerva" in str(run)
        points = {}
        stem = "free" if args.free else "forced"
        for name in (f"{stem}.jsonl", f"{stem}_tail.jsonl"):
            for f in jsonl(run / name):
                points.setdefault(f["index"], {})[f["decision"]] = f
        for s in json.loads((run / "results.json").read_text()):
            gold, ok = s["gold_answer"], bool(s["is_correct"])
            if minerva:
                ok = minerva_correct(s["extracted_answer"], gold, ok)
            decisions, rows = s["metadata"]["decisions"], []
            for k, f in sorted(points.get(s["index"], {}).items()):
                right = f["correct"]
                if minerva:
                    right = minerva_correct(f["forced_answer"], gold, right)
                beliefs = decisions[k]["beliefs"] if k < len(decisions) else None
                prefix = f["prefix_tokens"]
                # Answers are not counted for finished runs, so not for full ones either.
                cost = prefix if args.free else prefix + f["forced_tokens"]
                rows.append((prefix, cost, right, beliefs))
            chains.append((s["index"], ok, s["thinking_tokens"], rows))

    n, m = len(chains), max(len(c[3]) for c in chains)
    mask, early = np.zeros((2, n, m), bool)
    right, prefix, cost = np.zeros((3, n, m))
    z = np.zeros((n, m, 5))
    for i, (_, _, _, rows) in enumerate(chains):
        for k, (p, c, y, b) in enumerate(rows):
            mask[i, k], prefix[i, k], cost[i, k], right[i, k] = True, p, c, y
            if b is not None:
                early[i, k] = True
                q = [min(max(b[t], 1e-4), 1 - 1e-4) for t in BELIEFS]
                z[i, k] = [*(math.log(x / (1 - x)) for x in q), p / 12000]
    ok = np.array([c[1] for c in chains], float)
    total = np.array([c[2] for c in chains], float)
    problem = np.array([c[0] for c in chains])
    problems = np.unique(problem)

    def scores(pattern):
        out = []
        for path in sorted(args.policies.glob(pattern)):
            p = json.loads(path.read_text())
            x = (z[:, :, : len(p["weights"])] - np.array(p["means"])) / np.array(p["stds"])
            out.append(np.where(early, x @ np.array(p["weights"]) + p["intercept"], NEVER))
        assert len(out) == 17, (pattern, len(out))
        return out

    rules = {
        "fixed token cap": [np.where(mask, prefix, NEVER)],
        "BELT-B": scores("belt_b_qvrs_l*.json"),
        "BELT-B with length": scores("belt_b_qvrs_d_l*.json"),
        "Now belief only": [np.where(early, z[:, :, 0], NEVER)],
    }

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

    acc, tok = np.zeros((2, len(rules), len(targets), n))
    for split in range(args.splits):
        perm = np.random.default_rng(split).permutation(problems)
        half = np.isin(problem, perm[: len(perm) // 2])
        one, two = np.flatnonzero(half), np.flatnonzero(~half)
        for a, b in ((one, two), (two, one)):
            for j, family in enumerate(rules.values()):
                for g, target in enumerate(targets):
                    t, _, s = max(((*tune(s, a, target), s) for s in family), key=lambda x: x[1])
                    y, c = run(s, t, b)
                    acc[j, g, b] += y / args.splits
                    tok[j, g, b] += c / args.splits

    # Bootstrap over problems: average the seeds of a problem first.
    groups = [np.flatnonzero(problem == p) for p in problems]
    draw = np.random.default_rng(0).integers(0, len(groups), (4000, len(groups)))
    report = {"runs": [str(r) for r in args.runs], "chains": n, "problems": len(groups),
              "accuracy": ok.mean(), "tokens": total.mean(), "rules": {}}
    print(f"{n} runs of {len(groups)} problems: {100 * ok.mean():.1f}% at {total.mean():.0f} tokens")
    print("accuracy change in points (realised saving %) | minus the cap [95% over problems]")
    for j, name in enumerate(rules):
        cells, rows = [], []
        for g in range(len(targets)):
            change = 100 * (acc[j, g] - ok).mean()
            saved = 100 * (1 - tok[j, g].mean() / total.mean())
            d = 100 * (acc[j, g] - acc[0, g])
            per = np.array([d[ix].mean() for ix in groups])
            lo, hi = np.quantile(per[draw].mean(1), [0.025, 0.975])
            rows.append({"target": round(float(targets[g]), 3), "saved": saved, "change": change,
                         "minus_cap": per.mean(), "ci95": [lo, hi]})
            cells.append(f"{change:6.1f} ({saved:2.0f})"
                         + (f" | {per.mean():+5.1f} [{lo:+5.1f},{hi:+5.1f}]" if j else " " * 24))
        report["rules"][name] = rows
        print(f"{name:20s}", "  ".join(cells))
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
