"""Recompute the 768-d state that BELT-H reads, for saved Qwen3.6 runs and training chains.

Runs and scored chains keep only the four beliefs. This reads every chain once
more (one GPU, no generation), saves the state at each decision and reports how
closely the saved beliefs are reproduced.

    python dump_hidden.py --run <eval>/runs/minerva/natural/seed1 --out minerva_s1.npz
    python dump_hidden.py --chains chains.jsonl.gz --scored val_scored.jsonl select_scored.jsonl \\
        --questions <pool>/manifest.jsonl --shard 0/4 --out chains_0.npz

``--out`` holds ``hidden`` and, per row, ``key`` (problem index, or qkey:rep) and
``decision``.
"""

import argparse
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from never_stop_batch import features_then_free_backbone, log

from thinkbooster.belt.policy import TARGETS
from thinkbooster.belt.runtime import BeltRuntime


def load_run(run):
    logged = {s["index"]: s["metadata"]["decisions"] for s in json.loads((run / "results.json").read_text())}
    for line in (run / "rows.jsonl").read_text().splitlines():
        r = json.loads(line)
        yield {"key": str(r["index"]), "prompt_ids": r["prompt_ids"], "completion_ids": r["completion_ids"],
               "block_ends": r["block_ends"], "decisions": r["decisions"],
               "beliefs": [d["beliefs"] for d in logged[r["index"]]]}


def load_chains(args, tokenizer):
    from rl_controller.scripts.single_cot_train import build_prompt_table

    scored = {}
    for path in args.scored:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            scored[r["qkey"], r["rep"]] = r
    questions = [json.loads(line) for line in args.questions.read_text().splitlines()]
    rows = []
    with gzip.open(args.chains, "rt") as f:
        for line in f:
            c = json.loads(line)
            s = scored[c["qkey"], c["rep"]]
            assert c["block_ends"] == s["block_ends"], (c["qkey"], c["rep"])
            rows.append({"key": f"{c['qkey']}:{c['rep']}", "qkey": c["qkey"], "completion_ids": c["completion_ids"],
                         "block_ends": c["block_ends"], "beliefs": s["scores"],
                         "decisions": [{"end": p["prefix_len"]} for p in s["probes"]]})
    rows.sort(key=lambda r: r["key"])
    i, n = map(int, args.shard.split("/"))
    rows = rows[i::n]
    wanted = {r["qkey"] for r in rows}
    table = build_prompt_table([q for q in questions if q["qkey"] in wanted], tokenizer)
    for r in rows:
        r["prompt_ids"] = table[r["qkey"]]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path)
    ap.add_argument("--chains", type=Path)
    ap.add_argument("--scored", type=Path, nargs="+")
    ap.add_argument("--questions", type=Path)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    t0 = time.time()
    runtime = BeltRuntime.from_local_checkpoint(
        os.environ["BELT_QWEN36_CHECKPOINT"],
        model_path=os.environ["BELT_QWEN36_SNAPSHOT"],
        device="cuda:0",
        backbone_device="cuda:0",
    )
    rows = list(load_run(args.run)) if args.run else load_chains(args, runtime.tokenizer)
    rows = [r for r in rows if r["decisions"]]
    rows = rows[: args.limit] if args.limit else rows
    state_fn = runtime.state_fn
    features_then_free_backbone(state_fn, rows, t0)

    keys, decision, hidden, diff = [], [], [], []
    for n, r in enumerate(rows):
        last = r["decisions"][-1]["end"]
        ends = [e for e in r["block_ends"] if e <= last]
        with torch.inference_mode():
            item = (r["prompt_ids"], r["completion_ids"][:last], ends)
            reprs = state_fn.forward_many([item])[0]["reprs"].float()
            probs = torch.sigmoid(runtime.readout(reprs)).cpu().numpy()
        state_fn._head_store.clear()
        at = [ends.index(d["end"]) for d in r["decisions"]]
        saved = np.array([[b[t] for t in TARGETS] for b in r["beliefs"]])
        diff.append(np.abs(probs[at] - saved).max(1))
        hidden.append(reprs[at].cpu().numpy())
        keys += [r["key"]] * len(at)
        decision += range(len(at))
        # Keep the features until here: several chains can share one prompt.
        if n % 50 == 0:
            log(stage="reading", done=n, of=len(rows), seconds=round(time.time() - t0))
    diff = np.concatenate(diff)
    np.savez(args.out, key=np.array(keys), decision=np.array(decision), hidden=np.concatenate(hidden))
    log(stage="done", decisions=len(keys), belief_diff_median=float(np.median(diff)),
        belief_diff_p99=float(np.quantile(diff, 0.99)), belief_diff_max=float(diff.max()),
        over_0_01=int((diff > 0.01).sum()), out=str(args.out))


if __name__ == "__main__":
    main()
