"""BELT-B against a token cap on never-stop Qwen3.6 runs, tuned and scored on different problems.

Every rule is tuned on a random half of the problems to reach a target saving and
scored on the other half (20 splits), as ``scripts/belt_tutorial/price_frontier.py``
does for Qwen3-1.7B. BELT picks its price and threshold on the tuning half. The
token cap can cut at every 4th block end, also after BELT's last decision. Seeds of
one benchmark are pooled, and all runs of a problem stay in the same half.

``--refit`` adds policies whose weights are fitted on the tuning half as well (the
same expected-utility objective as ``fit_policies.py``), either from scratch or
starting from, and pulled towards, the exported ones.

``--confidence`` adds ThinkBooster's entropy and perplexity of a trial answer, and
the same trial answer several times in a row (``answer_confidence.py``). These rules
pay for the trial answers they generate.

``--hidden`` (``dump_hidden.py``, one file per run) with ``--policies-h``
(``fit_policies_h.py``) adds BELT-H, and BELT-B fitted on the same chains as it.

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


def refit(x, early, right, cost, ok, total, lam, w0, b0, pull):
    """Weights that maximise expected accuracy minus lam * tokens on these runs."""
    import torch

    x, right, cost, ok, total, w0 = (torch.tensor(v, dtype=torch.float64) for v in (x, right, cost, ok, total, w0))
    early = torch.tensor(early)
    w, b = w0.clone().requires_grad_(), torch.tensor(float(b0), dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        z = torch.where(early, x @ w + b, torch.tensor(-1e4, dtype=torch.float64))
        stay = torch.nn.functional.logsigmoid(-z).cumsum(1)
        reach = torch.cat([torch.zeros_like(stay[:, :1]), stay[:, :-1]], 1).exp()
        stop = (reach * torch.sigmoid(z) * (right - lam * cost)).sum(1)
        loss = -(stop + stay[:, -1].exp() * (ok - lam * total)).mean() + pull * ((w - w0) ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), b.item()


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
    ap.add_argument("--hidden", nargs="+", type=Path, help="one dump_hidden.py file per run")
    ap.add_argument("--policies-h", type=Path)
    ap.add_argument("--confidence", action="store_true", help="add the trial-answer baselines")
    ap.add_argument("--refit", action="store_true", help="also refit the policies on the tuning half")
    args = ap.parse_args()
    targets = np.arange(0.025, 0.8001, 0.025) if args.dense else np.array(TARGETS)

    states = []  # per chain, [decisions, 768]
    trials = []  # per chain, one trial answer per stop
    chains = []  # problem, final correct, total tokens, [(prefix, cost, correct, beliefs|None)]
    for r, run in enumerate(args.runs):
        dump = {}
        if args.hidden:
            d = np.load(args.hidden[r])
            dump = {k: d["hidden"][d["key"] == k] for k in np.unique(d["key"])}
        minerva = "minerva" in str(run)
        trial = {}
        if args.confidence:
            for f in jsonl(run / "confidence.jsonl"):
                trial.setdefault(f["index"], {})[f["decision"]] = f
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
            states.append(dump.get(str(s["index"])))
            trials.append([trial[s["index"]][k] for k in sorted(points.get(s["index"], {}))] if trial else [])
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

    def scores(pattern, folder=args.policies):
        out = []
        for path in sorted(folder.glob(pattern)):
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

    paid, paid_all = np.zeros((n, m)), np.zeros(n)  # trial-answer tokens so far, and in all
    if args.confidence:
        names = {"answer entropy": "entropy", "answer perplexity": "perplexity"}
        score = {name: np.full((n, m), NEVER) for name in (*names, "same answer again")}
        for i, rows in enumerate(trials):
            run_length, before = 0, None
            for k, f in enumerate(rows):
                for name, key in names.items():
                    # No answer in the box yet: less sure than any answer.
                    score[name][i, k] = -f[key] - 1e3 * (f["answer"] is None)
                run_length = run_length + 1 if f["answer"] is not None and f["answer"] == before else 1
                before = f["answer"]
                # Ties broken by length, so every saving can be reached.
                score["same answer again"][i, k] = run_length + f["prefix_tokens"] / 1e6
            tokens = np.cumsum([f["tokens"] for f in rows])
            if len(rows):
                paid[i, : len(rows)], paid_all[i] = tokens, tokens[-1]
        rules.update({name: [v] for name, v in score.items()})

    if args.hidden:
        rules["BELT-B, chains of H"] = scores("belt_b_qvrs_l*.json", args.policies_h / "b")
        rules["BELT-H"] = []
        for path in sorted(args.policies_h.glob("belt_h_l*.json")):
            p, s = json.loads(path.read_text()), np.full((n, m), NEVER)
            for i, h in enumerate(states):
                if h is not None:
                    x = (h.astype(float) - np.array(p["means"])) / np.array(p["stds"])
                    s[i, : len(h)] = x @ np.array(p["weights"]) + p["intercept"]
            assert (s[early] > NEVER).all()
            rules["BELT-H"].append(s)

    exported = [json.loads(p.read_text()) for p in sorted(args.policies.glob("belt_b_qvrs_d_l*.json"))]
    lambdas = json.loads((args.policies / "report.json").read_text())["lambdas"] if args.refit else []

    def refitted(idx, scratch):
        out = []
        for lam, p in zip(lambdas, exported):
            x = (z - np.array(p["means"])) / np.array(p["stds"])
            start = (np.zeros(5), -3.0, 1e-4) if scratch else (np.array(p["weights"]), p["intercept"], 1e-3)
            w, b = refit(x[idx], early[idx], right[idx], cost[idx], ok[idx], total[idx], lam, *start)
            out.append(np.where(early, x @ w + b, NEVER))
        return out

    if args.refit:
        rules["BELT-B refit, scratch"] = lambda idx: refitted(idx, True)
        rules["BELT-B refit, pulled"] = lambda idx: refitted(idx, False)

    def run(score, threshold, idx, pays=False):
        hit = mask[idx] & (score[idx] >= threshold)
        stop, k, a = hit.any(1), hit.argmax(1), np.arange(len(idx))
        return (
            np.where(stop, right[idx][a, k], ok[idx]),
            np.where(stop, cost[idx][a, k], total[idx])
            + pays * np.where(stop, paid[idx][a, k], paid_all[idx]),
        )

    def tune(score, idx, saving, pays):
        v = score[idx][mask[idx]]
        v = np.unique(np.quantile(v[v > NEVER], np.linspace(0, 1, 400)))
        lo, hi = 0, len(v) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if 1 - run(score, v[mid], idx, pays)[1].mean() / total[idx].mean() >= saving:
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
            for j, (name, family) in enumerate(rules.items()):
                pays = "answer" in name
                family = family(a) if callable(family) else family
                for g, target in enumerate(targets):
                    t, _, s = max(((*tune(s, a, target, pays), s) for s in family), key=lambda x: x[1])
                    y, c = run(s, t, b, pays)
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
            if args.confidence:
                e = 100 * (acc[j, g] - acc[list(rules).index("answer entropy"), g])
                per_e = np.array([e[ix].mean() for ix in groups])
                rows[-1]["minus_entropy"] = [per_e.mean(), *np.quantile(per_e[draw].mean(1), [0.025, 0.975])]
            cells.append(f"{change:6.1f} ({saved:2.0f})"
                         + (f" | {per.mean():+5.1f} [{lo:+5.1f},{hi:+5.1f}]" if j else " " * 24))
        report["rules"][name] = rows
        print(f"{name:20s}", "  ".join(cells))
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
