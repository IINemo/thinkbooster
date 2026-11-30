"""Build the training banks from a merged raw chains file.

    python build_banks.py --chains banks/fit_raw.jsonl \
        --fallback fallback/fit/natural_fallback.jsonl \
        [--cap-rescue cap_rescue/fit/cap_rescue.jsonl] --out-dir banks --name fit

Run with BELT's root package on PYTHONPATH. Writes:

* ``<name>_recipe.jsonl``: BELT's recipe. ``belt_fallback_bank.derive_row``
  gives every closed chain without a parseable answer its elicited answer;
  length-capped chains keep no answer, so End = wrong and Same is masked.
* ``<name>_capforced.jsonl`` (with ``--cap-rescue``): the recipe bank, plus
  each capped chain without an answer takes the answer forced at the budget,
  as ThinkBooster's StrategyBELT does at its limit. Such rows carry
  ``cap_forced_tokens`` and ``cap_forced: true``; ``answer_raw`` and
  ``correct_raw`` keep the generator's values.

Both files keep every chain in its original order, and each gets a
``.summary.json`` with input and output hashes and the label counts.
"""

import argparse
import hashlib
import json
from pathlib import Path

from rl_controller.iclr.chains import is_correct
from rl_controller.scripts.belt_fallback_bank import derive_row, load_fallback


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def capforced_row(row, rescue):
    needs = row["outcome"] == "length" and row["answer"] is None
    if not needs:
        if rescue is not None:
            raise ValueError(f"cap-rescue row for a chain that does not need one "
                             f"{(row['qkey'], row['rep'])}")
        return dict(row, cap_forced=False, cap_forced_tokens=0)
    if rescue is None:
        raise ValueError(f"capped chain {(row['qkey'], row['rep'])} has no cap-rescue row")
    if rescue["gold"] != row["gold"]:
        raise ValueError(f"cap-rescue gold mismatch for {(row['qkey'], row['rep'])}")
    return dict(row, answer=rescue["forced"], correct=bool(is_correct(rescue["forced"], row["gold"])),
                cap_forced=True, cap_forced_tokens=int(rescue["forced_tokens"]))


def counts(rows):
    n = len(rows)
    capped = [r for r in rows if r["outcome"] == "length"]
    return {"chains": n, "capped": len(capped),
            "with_answer": sum(r["answer"] is not None for r in rows),
            "end_correct": sum(bool(r["correct"]) for r in rows),
            "end_correct_share": round(sum(bool(r["correct"]) for r in rows) / n, 4),
            "capped_correct": sum(bool(r["correct"]) for r in capped)}


def write(rows, path, inputs):
    tmp = path.with_suffix(path.suffix + ".partial")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    tmp.rename(path)
    summary = {"out": {"path": str(path), "sha256": sha256(path)}, "inputs": inputs, **counts(rows)}
    Path(str(path) + ".summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--chains", required=True)
    p.add_argument("--fallback", required=True)
    p.add_argument("--cap-rescue", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--name", required=True)
    a = p.parse_args(argv)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    fbs = load_fallback(a.fallback)
    rows, used = [], set()
    for line in open(a.chains):
        if not line.strip():
            continue
        row = json.loads(line)
        key = (row["qkey"], int(row["rep"]))
        fb = fbs.get(key)
        if fb is not None:
            used.add(key)
        rows.append(derive_row(row, fb))
    if set(fbs) - used:
        raise SystemExit(f"{len(set(fbs) - used)} fallback rows match no chain")
    inputs = {"chains": {"path": a.chains, "sha256": sha256(a.chains)},
              "fallback": {"path": a.fallback, "sha256": sha256(a.fallback)}}
    report = {"recipe": write(rows, out / f"{a.name}_recipe.jsonl", inputs)}

    if a.cap_rescue:
        rescues = load_fallback(a.cap_rescue)
        forced = [capforced_row(r, rescues.get((r["qkey"], int(r["rep"])))) for r in rows]
        used = {(r["qkey"], int(r["rep"])) for r in forced if r["cap_forced"]}
        if set(rescues) - used:
            raise SystemExit(f"{len(set(rescues) - used)} cap-rescue rows match no capped chain")
        inputs = dict(inputs, cap_rescue={"path": a.cap_rescue, "sha256": sha256(a.cap_rescue)})
        report["capforced"] = write(forced, out / f"{a.name}_capforced.jsonl", inputs)
    print(json.dumps({k: {kk: v[kk] for kk in ("chains", "end_correct_share", "capped_correct")}
                      for k, v in report.items()}))


if __name__ == "__main__":
    main()
