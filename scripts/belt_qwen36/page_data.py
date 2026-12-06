"""Collect ``heldout_frontier.py --dense`` outputs into the tutorial page's qwen36.json.

    python page_data.py math500=math500_dense.json minerva=minerva_dense.json
"""

import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "reports" / "belt_tutorial" / "qwen36.json"
NAMES = {"fixed token cap": "Fixed cap", "BELT-B": "BELT-B", "BELT-H": "BELT-H", "Now belief only": "Now only"}


def main():
    data = {}
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        r = json.loads(Path(path).read_text())
        data[name] = {
            "problems": r["problems"],
            "runs": r["chains"],
            "acc": round(r["accuracy"], 4),
            "tokens": round(r["tokens"]),
            # [share saved, accuracy change, change minus the cap's, its 95% interval, target]
            "lines": {
                short: [
                    [round(x, 4) for x in (p["saved"] / 100, p["change"], p["minus_cap"], *p["ci95"])]
                    + [p["target"]]
                    for p in r["rules"][full]
                ]
                for full, short in NAMES.items()
            },
        }
    OUT.write_text(json.dumps(data, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
