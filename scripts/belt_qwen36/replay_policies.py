"""Replay every fitted Qwen3.6 BELT-B policy on never-stop ThinkBooster runs.

A never-stop run logs the four beliefs and the prefix length at every decision
point, and ``scripts/belt_tutorial/forced_answers.py`` adds a graded forced
answer at each of them. B policies read only those beliefs (and, for QVRS_D,
the prefix length), so any fitted policy can be replayed exactly on the same
trajectories: stop at the first decision whose logit reaches the policy's
threshold, answer with the forced answer there, and charge the prefix plus the
forced-answer tokens (``analyze.replay``'s accounting). Without a stop the run
completes and is charged its reasoning tokens.

Compared on the same trajectories:

* every exported policy (``belt_b_*.json`` from ``fit_policies.py``);
* fixed block stops (forced answer at block 16, 32, 64, 96, 128 at the latest);
* fixed token caps (forced answer at the first decision past N tokens);
* two oracles: the earliest decision whose forced answer is graded the same as
  the final answer (no accuracy change), and the earliest correct one.

    python replay_policies.py --runs <eval>/runs/math500/natural/seed1 \\
        --policies <eval>/policies --out math500_replay.json

Several --runs (for example AIME seeds) are pooled into one replay.
"""

import argparse
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "belt_tutorial"))
sys.path.insert(0, str(REPO))

from analyze import decisions, is_correct, load_forced, load_run  # noqa: E402
from analyze import thinking_tokens as _step_thinking_tokens  # noqa: E402

from thinkbooster.belt.policy import BeltSignal, BeltStoppingPolicy  # noqa: E402

BLOCKS = (16, 32, 64, 96, 128)
TOKEN_CAPS = (2000, 4000, 6000, 8000, 10000, 12000, 14000)


def thinking_tokens(sample):
    """Batch never-stop runs record thinking tokens; live runs carry steps."""
    if "thinking_tokens" in sample:
        return int(sample["thinking_tokens"])
    return _step_thinking_tokens(sample)


def load(runs):
    """Samples with their forced answers, pooled over runs; keys are (run, index)."""
    samples, forced = [], {}
    for run in runs:
        run = Path(run)
        rows = load_forced(run / "forced.jsonl")
        for s in load_run(run):
            if decisions(s) and s["index"] not in rows:
                raise SystemExit(f"{run}: sample {s['index']} has no forced answers")
            key = (str(run), s["index"])
            samples.append((key, s))
            forced[key] = rows.get(s["index"], {})
    return samples, forced


def replay(samples, forced, choose):
    """choose(sample, rows) -> index of the decision to stop at, or None."""
    correct = cost = stops = 0.0
    for key, s in samples:
        rows = forced[key]
        k = choose(s, rows)
        if k is None:
            correct += is_correct(s)
            cost += thinking_tokens(s)
        else:
            d, row = decisions(s)[k], rows[k]
            stops += 1
            correct += row["correct"]
            cost += d["prefix_tokens"] + row["forced_tokens"]
    n = len(samples)
    return {"accuracy": correct / n, "mean_tokens": cost / n, "stop_rate": stops / n}


def first(s, rows, test):
    for k, d in enumerate(decisions(s)):
        if k in rows and test(k, d):
            return k
    return None


def policy_chooser(policy):
    def choose(s, rows):
        def test(k, d):
            signal = BeltSignal(
                d["beliefs"], (0.0,), d["prefix_tokens"], policy.checkpoint_sha256
            )
            return policy.decision_logit(signal) >= policy.threshold

        return first(s, rows, test)

    return choose


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--policies", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    samples, forced = load(args.runs)
    natural = replay(samples, forced, lambda s, rows: None)
    rows = {"natural": natural}

    for block in BLOCKS:
        rows[f"block{block}"] = replay(
            samples,
            forced,
            lambda s, r, b=block: first(s, r, lambda k, d: d["block"] >= b),
        )
    for cap in TOKEN_CAPS:
        rows[f"tokens{cap}"] = replay(
            samples,
            forced,
            lambda s, r, c=cap: first(s, r, lambda k, d: d["prefix_tokens"] >= c),
        )
    rows["oracle_same_grade"] = replay(
        samples,
        forced,
        lambda s, r: first(s, r, lambda k, d: bool(r[k]["correct"]) == is_correct(s)),
    )
    rows["oracle_first_correct"] = replay(
        samples, forced, lambda s, r: first(s, r, lambda k, d: bool(r[k]["correct"]))
    )
    for path in sorted(Path(args.policies).glob("belt_b_*.json")):
        policy = BeltStoppingPolicy.from_file(path)
        rows[path.stem] = replay(samples, forced, policy_chooser(policy))

    for row in rows.values():
        row["accuracy_change_pp"] = (row["accuracy"] - natural["accuracy"]) * 100
        row["token_saving"] = 1 - row["mean_tokens"] / natural["mean_tokens"]
    n_decisions = sum(len(decisions(s)) for _, s in samples)
    report = {
        "runs": [str(r) for r in args.runs],
        "n": len(samples),
        "decision_points": n_decisions,
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(f"n={len(samples)} decisions={n_decisions}")
    for name, row in rows.items():
        if not math.isfinite(row["accuracy"]):
            continue
        print(
            f"  {name:24s} acc {row['accuracy']:.4f} ({row['accuracy_change_pp']:+.2f} pp)"
            f"  tokens {row['mean_tokens']:8.0f}  saved {row['token_saving']:+.3f}"
            f"  stops {row['stop_rate']:.3f}"
        )


if __name__ == "__main__":
    main()
