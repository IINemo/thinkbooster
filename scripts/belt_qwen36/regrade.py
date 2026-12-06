"""Grade saved stopping-point answers again, in place (free*.jsonl or forced*.jsonl).

Grading needs the same environment as the runs: without it symbolic comparison
silently fails and equal formulas count as wrong.

    python regrade.py --config config/experiments/belt/qwen36/minerva_qwen36.yaml --run runs/minerva/natural/seed1 --stem free
"""

import argparse
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "belt_tutorial"))
from forced_answers import grade_all  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run", required=True, nargs="+", type=Path)
    ap.add_argument("--stem", nargs="+", default=["free"], help="free, forced, and/or final")
    args = ap.parse_args()
    d = OmegaConf.load(args.config).dataset
    for run in args.run:
        gold = {}
        for line in (run / "rows.jsonl").read_text().splitlines():
            r = json.loads(line)
            gold[r["index"]] = r["gold"]
        if "final" in args.stem:
            samples = json.loads((run / "results.json").read_text())
            pairs = [(x["extracted_answer"], x["gold_answer"]) for x in samples]
            graded = grade_all(pairs, d.answer_format, d.data_name, seconds=15)
            changed = sum(graded[q][0] != bool(x["is_correct"]) for q, x in zip(pairs, samples))
            for q, x in zip(pairs, samples):
                x["is_correct"], x["grading_timeout"] = graded[q]
            (run / "results.json").write_text(json.dumps(samples))
            print(run, f"final answers: {len(samples)}, {changed} verdicts changed", flush=True)
        stems = [x for x in args.stem if x != "final"]
        for name in [f"{x}{t}.jsonl" for x in stems for t in ("", "_tail")]:
            rows = [json.loads(line) for line in (run / name).read_text().splitlines()]
            pair = lambda f: (f["forced_answer"], gold[f["index"]])  # noqa: E731
            graded = grade_all([pair(f) for f in rows if f["closed"]], d.answer_format, d.data_name, seconds=15)
            changed = 0
            for f in rows:
                new, timeout = graded[pair(f)] if f["closed"] else (False, False)
                changed += bool(new) != bool(f["correct"])
                f["correct"], f["grading_timeout"] = new, timeout
            (run / name).write_text("".join(json.dumps(f) + "\n" for f in rows))
            print(run, name, f"{len(rows)} answers, {changed} verdicts changed", flush=True)


if __name__ == "__main__":
    main()
