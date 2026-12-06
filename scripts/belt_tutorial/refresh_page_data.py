"""Put regenerated forced answers into the tutorial page's trajectories.json.

Replaces the forced answers at BELT's decision points and adds ``c``: the points
after block 128 where only a token cap can stop, as [prefix tokens, correct,
answer tokens]. Prints the numbers the page text quotes.

    python scripts/belt_tutorial/refresh_page_data.py --answers <dir with <ds>_forced.jsonl, <ds>_tail.jsonl>
"""

import argparse
import json
from pathlib import Path

import numpy as np
from numeric_grade import minerva_correct

DATA = Path(__file__).resolve().parents[2] / "reports" / "belt_tutorial"


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def auroc(y, s):
    y, s = np.array(y), np.array(s)
    _, inv, count = np.unique(s, return_inverse=True, return_counts=True)
    rank = (np.cumsum(count) - (count - 1) / 2)[inv]
    pos = y.sum()
    return (rank[y == 1].sum() - pos * (pos + 1) / 2) / (pos * (len(y) - pos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True, type=Path)
    args = ap.parse_args()
    runs = json.loads((DATA / "trajectories.json").read_text())
    for ds in ("math500", "minerva"):
        forced = {(r["index"], r["decision"]): r for r in rows(args.answers / f"{ds}_forced.jsonl")}
        tail = {}
        for r in rows(args.answers / f"{ds}_tail.jsonl"):
            tail.setdefault(r["index"], []).append(r)
        sub = [r for r in runs if r["ds"] == ds]
        for r in sub:
            if ds == "minerva":
                r["ok"] = int(minerva_correct(r["ans"], r["gold"], r["ok"]))
                for f in [forced[r["i"], k] for k in range(len(r["p"]))] + tail.get(r["i"], []):
                    f["correct"] = minerva_correct(f["forced_answer"], r["gold"], f["correct"])
            for k, p in enumerate(r["p"]):
                f = forced[r["i"], k]
                p[6:9] = int(f["correct"]), f["forced_answer"][:28], int(f["forced_tokens"])
            r.pop("c", None)
            if r["i"] in tail:
                r["c"] = [
                    [t["prefix_tokens"], int(t["correct"]), int(t["forced_tokens"])]
                    for t in tail[r["i"]]
                ]
        points = [p for r in sub for p in r["p"]]
        acc = cost = stops = 0
        for r in sub:
            p = next((p for p in r["p"] if p[5] >= 0), None)
            acc += p[6] if p else r["ok"]
            cost += p[0] + p[8] if p else r["T"]
            stops += p is not None
        n, natural = len(sub), sum(r["T"] for r in sub)
        print(
            f"{ds}: Now AUROC {auroc([p[6] for p in points], [p[1] for p in points]):.3f}; "
            f"BELT-H at threshold 0: {100 * acc / n:.1f}% at {cost / n:.0f} tokens "
            f"(saves {100 * (1 - cost / natural):.1f}%), stops {100 * stops / n:.0f}%"
        )
    lines = ",\n".join(json.dumps(r, separators=(",", ":")) for r in runs)
    (DATA / "trajectories.json").write_text(f"[\n{lines}\n]\n")


if __name__ == "__main__":
    main()
