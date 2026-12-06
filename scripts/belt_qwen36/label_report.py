"""Label report for a Qwen3.6 BELT bank, using BELT's own label code.

    PYTHONPATH=$BELT/scripts/source_variants/olmo_belt:$BELT \
      python label_report.py --chains banks/fit_recipe.jsonl --manifest pool/manifest.jsonl

The four targets come from ``rl_controller.iclr.targets.labels`` (the
``olmo_belt`` snapshot the trainer imports), so the rates are the trainer's:
Now (``q``) and Same (``stability``) at probes, End (``v``) and Later (``r``)
at every block end. Only chains the trainer can use (``is_trainable``) count
towards the label rates. Also reported: how chains end (closed with an
answer, closed without one, length-capped), whether the last forced answer
was right in each group, End by source, and questions by number of correct
chains.
"""

import argparse
import collections
import json

from rl_controller.iclr import targets as tg
from rl_controller.iclr.chains import is_correct, is_trainable

TARGETS = {"Now": "q", "End": "v", "Later": "r", "Same": "stability"}


def share(a, b):
    return round(a / b, 4) if b else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--chains", nargs="+", required=True)
    p.add_argument("--manifest", required=True)
    a = p.parse_args()
    manifest = {}
    for line in open(a.manifest):
        r = json.loads(line)
        manifest[r["qkey"]] = r

    pos = collections.Counter()
    tot = collections.Counter()
    masked = collections.Counter()
    groups = collections.Counter()
    last_right = collections.Counter()
    last_n = collections.Counter()
    by_q = collections.defaultdict(list)
    by_src = collections.defaultdict(lambda: [0, 0])
    n = trainable = 0
    for path in a.chains:
        for line in open(path):
            if not line.strip():
                continue
            c = json.loads(line)
            n += 1
            g = ("capped" if c["outcome"] == "length" else "closed") + (
                "_answered" if c["answer"] is not None else "_no_answer")
            groups[g] += 1
            forced = [x for x in c.get("probes") or [] if x.get("forced") is not None]
            if forced:
                last_n[g] += 1
                last_right[g] += bool(is_correct(forced[-1]["forced"], c["gold"]))
            by_q[c["qkey"]].append(bool(c["correct"]))
            src = by_src[manifest[c["qkey"]]["source"]]
            src[0] += 1
            src[1] += bool(c["correct"])
            if not is_trainable(c):
                continue
            trainable += 1
            for name, key in TARGETS.items():
                for y in tg.labels(key, c):
                    if y is None:
                        masked[name] += 1
                    else:
                        tot[name] += 1
                        pos[name] += y
    hist = collections.Counter(sum(v) for v in by_q.values())
    report = {
        "chains": n, "trainable_chains": trainable,
        "end_correct_per_chain": share(sum(sum(v) for v in by_q.values()), n),
        "chain_groups": dict(groups),
        "last_parseable_forced_answer_right": {g: share(last_right[g], last_n[g]) for g in groups},
        "labels": {name: {"positive_rate": share(pos[name], tot[name]), "labels": tot[name],
                          "masked": masked[name]} for name in TARGETS},
        "end_correct_by_source": {s: share(v[1], v[0]) for s, v in sorted(by_src.items())},
        "questions_by_correct_chains": {k: hist[k] for k in sorted(hist)},
    }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
