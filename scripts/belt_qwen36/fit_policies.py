"""Fit BELT-B stopping policies for the Qwen3.6 probe and export them for ThinkBooster.

Runs BELT's own OLMo policy fitter (``rl_controller.iclr.learned_linear_policy``
in ``scripts/source_variants/olmo_policy``) on the trainer's scored validation
chains (``val_scored.jsonl``): 320 questions split by BELT's salt into a
policy-fit half and a development half, sigmoid-linear policies on standardized
belief logits, the survival-product expected utility, 17 prices, float64
L-BFGS, kappa chosen on development utility. Nothing is changed in the fitter.

Each fitted model becomes a ``thinkbooster-belt-policy/v1`` file. Threshold 0 is
the fitted policy's own boundary (stop probability 0.5), as in the tutorial's
live runs. Two feature sets are exported:

* ``QVRS``: the four belief logits (BELT's OLMo B policy);
* ``QVRS_D``: the same plus prefix length / 12,000 (BELT's Qwen B-R policy;
  ThinkBooster's ``length_scale`` default is the same 12,000).

Every policy is replayed deterministically (stop at the first decision whose
logit >= 0, answer with the forced answer there) on the development half and on
the select split, against fixed stops at blocks 16..128.

    PYTHONPATH=$BELT/scripts/source_variants/olmo_policy:$BELT \\
      python fit_policies.py --val val_scored.jsonl --select select_scored.jsonl \\
        --checkpoint s1_best.pt --out policies/
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from rl_controller.iclr import learned_linear_policy as llp

EXPORTED = ("QVRS", "QVRS_D")
CAPS = (16, 32, 64, 96, 128)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def usable(chains):
    return [c for c in chains if c.get("probes") and c.get("scores")]


def replay(chains, decide):
    """Accuracy and thinking tokens when each chain stops at decide(chain)."""
    correct, thinking, fired = 0.0, 0.0, 0
    for c in chains:
        stop = decide(c)
        if stop is None:
            correct += float(bool(c["correct"]))
            thinking += float(c["thinking_tokens"])
        else:
            p = c["probes"][stop]
            correct += float(p["forced"] is not None and p["forced"] == c["gold"])
            thinking += float(p["prefix_len"])
            fired += 1
    n = len(chains)
    return {"n": n, "accuracy": correct / n, "thinking_tokens": thinking / n,
            "fired_fraction": fired / n}


def policy_decider(columns, mean, std, w, b, threshold=0.0):
    idx = [llp.RAW_FEATURES.index(col) for col in columns]

    def decide(chain):
        x = (llp.probe_features(chain) - mean) / std
        z = b + x[:, idx] @ np.asarray(w, dtype=np.float64)
        hits = np.nonzero(z >= threshold)[0]
        return int(hits[0]) if len(hits) else None

    return decide


def cap_decider(block):
    def decide(chain):
        for i, p in enumerate(chain["probes"]):
            if p["block"] >= block:
                return i
        return None

    return decide


def with_saving(row, natural):
    row = dict(row)
    row["accuracy_change_pp"] = (row["accuracy"] - natural["accuracy"]) * 100
    row["thinking_saving"] = 1 - row["thinking_tokens"] / natural["thinking_tokens"]
    return row


def frontier(chains, models, mean, std):
    natural = replay(chains, lambda c: None)
    rows = {"natural": natural}
    for block in CAPS:
        rows[f"cap{block}"] = with_saving(replay(chains, cap_decider(block)), natural)
    for name in EXPORTED:
        for m in models[name]:
            decide = policy_decider(llp.FEATURE_SETS[name], mean, std, m["w"], m["b"])
            rows[f"{name}_l{m['lambda_index']:02d}"] = with_saving(
                replay(chains, decide), natural)
    return rows


def export_policy(name, model, mean, std, checkpoint_sha):
    idx = [llp.RAW_FEATURES.index(col) for col in llp.FEATURE_SETS[name]]
    return {
        "schema": "thinkbooster-belt-policy/v1",
        "checkpoint_sha256": checkpoint_sha,
        "feature_space": "B",
        "weights": [float(x) for x in model["w"]],
        "intercept": float(model["b"]),
        "means": [float(mean[i]) for i in idx],
        "stds": [float(std[i]) for i in idx],
        "threshold": 0.0,
        "length_scale": float(llp.BUDGET),
        "logit_clip": float(llp.CLIP),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", required=True)
    ap.add_argument("--select", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    val = usable(read_jsonl(args.val))
    select = usable(read_jsonl(args.select))
    fit_keys, dev_keys = llp.split_questions([c["qkey"] for c in val])
    fit_set, dev_set = set(fit_keys), set(dev_keys)
    fit_chains = [c for c in val if c["qkey"] in fit_set]
    dev_chains = [c for c in val if c["qkey"] in dev_set]
    print(json.dumps({"fit_questions": len(fit_keys), "dev_questions": len(dev_keys),
                      "fit_chains": len(fit_chains), "dev_chains": len(dev_chains),
                      "select_chains": len(select)}), flush=True)

    weights = llp.fit_models(fit_chains, dev_chains)
    (out / "weights.json").write_text(json.dumps(weights, indent=1))
    mean, std = llp._standardization(weights)

    checkpoint_sha = sha256(args.checkpoint)
    for name in EXPORTED:
        for m in weights["models"][name]:
            policy = export_policy(name, m, mean, std, checkpoint_sha)
            path = out / f"belt_b_{name.lower()}_l{m['lambda_index']:02d}.json"
            path.write_text(json.dumps(policy, indent=1))

    report = {
        "checkpoint": args.checkpoint,
        "checkpoint_sha256": checkpoint_sha,
        "grids": weights["grids"],
        "lambdas": list(llp.LAMBDAS),
        "models": {name: [{k: m[k] for k in ("lambda_index", "lam", "kappa", "w", "b",
                                             "plateau", "all_kappas_plateau")}
                          for m in weights["models"][name]] for name in EXPORTED},
        "dev": frontier(dev_chains, weights["models"], mean, std),
        "select": frontier(select, weights["models"], mean, std),
    }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    for split in ("dev", "select"):
        rows = report[split]
        nat = rows["natural"]
        print(f"\n{split}: natural {nat['accuracy']:.4f} at {nat['thinking_tokens']:.0f} "
              f"thinking tokens, n={nat['n']}")
        for key, row in rows.items():
            if key == "natural":
                continue
            print(f"  {key:12s} acc {row['accuracy']:.4f} ({row['accuracy_change_pp']:+.2f} pp) "
                  f"saved {row['thinking_saving']:.3f} fired {row['fired_fraction']:.3f}")
    if not math.isfinite(sum(r["accuracy"] for r in report["select"].values())):
        raise SystemExit("non-finite replay")


if __name__ == "__main__":
    main()
