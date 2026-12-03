"""Recompute the BELT probe's 768-d state at every decision of a never-stop run.

Runs log the four beliefs and one BELT-H logit, not the state BELT-H reads, so
other BELT-H policies (other prices, refits) cannot be replayed on them. This
re-scores each logged prefix with the run's own runtime and prompt, and reports
how closely the logged beliefs and policy logits are reproduced.

    python scripts/belt_tutorial/dump_hidden.py --run <root>/runs/math500/natural/seed1 \
        --policy <root>/policies/natural.json --out math500_hidden.npz
"""

import argparse
import json
from pathlib import Path

import numpy as np
from forced_answers import prompt_text
from omegaconf import OmegaConf

from thinkbooster.belt.policy import TARGETS, BeltStoppingPolicy
from thinkbooster.belt.runtime import BeltRuntime


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    config = OmegaConf.load(args.run / ".hydra" / "config.yaml")
    samples = json.loads((args.run / "results.json").read_text())
    if args.limit:
        samples = samples[: args.limit]
    policy = BeltStoppingPolicy.from_file(args.policy)
    runtime = BeltRuntime.from_pretrained(device="cuda:0")

    index, hidden, belief_diff, logit_diff = [], [], [], []
    for n, sample in enumerate(samples):
        chat = [{"role": "user", "content": prompt_text(config, sample["question"])}]
        steps = [
            s if isinstance(s, str) else (s.get("raw_text") or s.get("text") or "")
            for s in sample["steps"]
        ]
        decisions = (sample.get("metadata") or {}).get("decisions") or []
        for k, d in enumerate(decisions):
            signal = runtime.score_prefix(chat, steps[: d["step"]])
            index.append((sample["index"], k))
            hidden.append(np.asarray(signal.hidden, dtype=np.float32))
            belief_diff.append(
                max(abs(signal.beliefs[t] - d["beliefs"][t]) for t in TARGETS)
            )
            logit_diff.append(abs(policy.decision_logit(signal) - d["policy_logit"]))
        if n % 50 == 0:
            print(f"{n}/{len(samples)} problems, {len(index)} decisions", flush=True)
    np.savez(args.out, index=np.array(index), hidden=np.stack(hidden))
    print(
        f"{len(index)} decisions -> {args.out}; "
        f"belief diff median {np.median(belief_diff):.2e} max {max(belief_diff):.3f}; "
        f"policy logit diff median {np.median(logit_diff):.2e} max {max(logit_diff):.3f}"
    )


if __name__ == "__main__":
    main()
