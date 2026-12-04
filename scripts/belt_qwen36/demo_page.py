"""Build the interactive BELT demo (reports/belt_tutorial/demo/index.html).

One never-stop Qwen3.6 run of AIME 2025: for every question, each point where the
thinking could stop, the answer the model gives there, BELT's stop score and the text
around it. The page only replays these recorded answers. The chart below it comes from
``heldout_frontier.py --free --confidence --dense --hidden ... --policies-h ...``.

    python demo_page.py --run <eval>/runs/aime2025/natural/seed1 --tokenizer tokenizer.json \\
        --katex katex.min.js --frontier "AIME 2025=aime.json" "MATH-500=math.json"
"""

import argparse
import json
import math
import re
from pathlib import Path

from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[2]
PAGE = REPO / "reports" / "belt_tutorial" / "demo"
LINES = {"BELT-B": "belt", "BELT-H": "belth", "answer entropy": "entropy", "answer perplexity": "perplexity",
         "same answer again": "repeat", "fixed token cap": "cap"}


def belt_score(policy, beliefs):
    z = policy["intercept"]
    for name, w, m, s in zip(("q", "v", "r", "stability"), policy["weights"], policy["means"], policy["stds"]):
        p = min(max(beliefs[name], 1e-4), 1 - 1e-4)
        z += w * (math.log(p / (1 - p)) - m) / s
    return z


def short(answer):
    """The answer if it is one (AIME answers are integers), else None."""
    answer = (answer or "").strip()
    return answer if re.fullmatch(r"-?\d[\d,]*", answer) else None


def clip(text, n, end):
    """About n characters, cut at a paragraph or word."""
    text = re.sub(r"\n\s*\n", "\n", text)
    if len(text) <= n:
        return text.strip()
    if end:  # keep the end
        part = text[-n:]
        cut = part.find("\n") if 0 <= part.find("\n") < n // 2 else part.find(" ")
        return part[cut:].strip()
    part = text[:n]
    cut = part.rfind("\n") if part.rfind("\n") > n // 2 else part.rfind(" ")
    return part[:cut].strip()


def jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--katex", type=Path, required=True)
    ap.add_argument("--policy", type=Path, default=REPO / "examples" / "belt-policy-qwen36.json")
    ap.add_argument("--frontier", nargs="+", default=[])
    args = ap.parse_args()

    tok = Tokenizer.from_file(args.tokenizer)
    policy = json.loads(args.policy.read_text())
    rows = {r["index"]: r for r in jsonl(args.run / "rows.jsonl")}
    trial = {(f["index"], f["decision"]): f for f in jsonl(args.run / "confidence.jsonl")}
    free = {}
    for name in ("free.jsonl", "free_tail.jsonl"):
        for f in jsonl(args.run / name):
            free.setdefault(f["index"], []).append(f)

    questions = []
    for s in json.loads((args.run / "results.json").read_text()):
        i, ids, decisions = s["index"], rows[s["index"]]["completion_ids"], s["metadata"]["decisions"]
        stops = []
        for f in sorted(free.get(i, []), key=lambda f: f["decision"]):
            k, end = f["decision"], f["prefix_tokens"]
            t = trial[i, k]
            stops.append({
                "t": end,
                "a": short(f["forced_answer"]),
                "ok": int(f["correct"]),
                "belt": round(belt_score(policy, decisions[k]["beliefs"]), 2) if k < len(decisions) else None,
                "ask": t["tokens"],  # what the trial answer behind "ent" cost
                "ent": round(-t["entropy"], 4) if t["answer"] else None,
                "pre": clip(tok.decode(ids[max(0, end - 400) : end]), 420, end=True),
                "post": clip(tok.decode(ids[end : end + 300]), 260, end=False),
            })
        questions.append({
            "n": f"{'I' if i < 15 else 'II'}-{i % 15 + 1}",
            "q": s["question"],
            "gold": s["gold_answer"],
            "T": s["thinking_tokens"],
            "a": short(s["extracted_answer"]),
            "ok": int(s["is_correct"]),
            "closed": int(s["thinking_closed"]),
            "stops": stops,
        })

    frontier = []
    for item in args.frontier:
        name, path = item.split("=", 1)
        r = json.loads(Path(path).read_text())
        frontier.append({
            "name": name, "acc": round(100 * r["accuracy"], 1), "problems": r["problems"], "runs": r["chains"],
            "lines": {short_name: [[round(p["saved"], 1), round(p["change"], 2)] for p in r["rules"][rule]]
                      for rule, short_name in LINES.items()},
        })

    data = json.dumps({"questions": questions, "frontier": frontier}, separators=(",", ":"), ensure_ascii=False)
    page = (PAGE / "template.html").read_text()
    page = page.replace("/*KATEX*/", args.katex.read_text()).replace('"DATA"', data.replace("</", "<\\/"))
    (PAGE / "index.html").write_text(page)
    print(f"{len(questions)} questions, {len(page) // 1024} KB")


if __name__ == "__main__":
    main()
