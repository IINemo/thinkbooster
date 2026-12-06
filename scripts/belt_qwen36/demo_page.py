"""Build the interactive BELT demo (reports/belt_tutorial/demo/index.html).

One never-stop Qwen3.6 run of AIME 2025: for every question, each point where the
thinking could stop, the answer the model gives there, BELT's stop score and the text
around it. The page only replays these recorded answers. The chart below it comes from
``heldout_frontier.py --free --confidence --dense --hidden ... --policies-h ...``.

    python demo_page.py --tokenizer tokenizer.json --katex katex.min.js \\
        --set "AIME 2025=<eval>/runs/aime2025/natural/seed1=aime.json" --table "MATH-500=math.json"

``--extra`` adds another model from a prepared file; ``--out`` then writes the page elsewhere.
``--reuse PAGE`` rebuilds from the data and KaTeX already inside a built page, without the runs:

    python demo_page.py --reuse reports/belt_tutorial/demo/index.html
"""

import argparse
import base64
import json
import math
import re
from pathlib import Path

from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[2]
PAGE = REPO / "reports" / "belt_tutorial" / "demo"
LINES = {"BELT-B": "belt", "BELT-H": "belth", "answer entropy": "entropy", "answer perplexity": "perplexity",
         "same answer again": "repeat", "fixed token cap": "cap"}


# Drawing code inside a question.
FIGURE = re.compile(r"\s*(?:\\begin\{(tikzpicture|asy|center)\}.*?\\end\{\1\}|\[asy\].*?\[/asy\])\s*", re.S)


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


def clip(text, n, end, lines=9):
    """About n characters on at most 9 lines, cut at a paragraph or word."""
    text = re.sub(r"\n\s*\n", "\n", text).strip()
    text = "\n".join(text.split("\n")[-lines:] if end else text.split("\n")[:lines])
    if len(text) <= n:
        return text.strip()
    if end:  # keep the end
        part = text[-n:]
        cut = part.find("\n") if 0 <= part.find("\n") < n // 2 else part.find(" ")
        return part[cut:].strip()
    part = text[:n]
    cut = part.rfind("\n") if part.rfind("\n") > n // 2 else part.rfind(" ")
    return part[:cut].strip()


def written(text):
    """The written answer, without its tags."""
    show = lambda m: m[1] if "\n" in m[1] else f"**Answer: {m[1]}**"
    return re.sub(r"<answer>\s*(.*?)\s*</answer>", show, text or "", flags=re.S).strip()


def jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def questions(run, tok, policy, label):
    rows = {r["index"]: r for r in jsonl(run / "rows.jsonl")}
    trial = {(f["index"], f["decision"]): f for f in jsonl(run / "confidence.jsonl")}
    free = {}
    for name in ("free.jsonl", "free_tail.jsonl"):
        for f in jsonl(run / name):
            free.setdefault(f["index"], []).append(f)

    questions = []
    for s in json.loads((run / "results.json").read_text()):
        i, ids, decisions = s["index"], rows[s["index"]]["completion_ids"], s["metadata"]["decisions"]
        stops = []
        for f in sorted(free.get(i, []), key=lambda f: f["decision"]):
            k, end = f["decision"], f["prefix_tokens"]
            t = trial[i, k]
            stops.append({
                "t": end,
                "c": len(tok.decode(ids[:end])),  # where it is in "log"
                "a": short(f["forced_answer"]),
                "ok": int(f["correct"]),
                "belt": round(belt_score(policy, decisions[k]["beliefs"]), 2) if k < len(decisions) else None,
                "ask": t["tokens"],  # what the trial answer behind "ent" cost
                "ent": round(-t["entropy"], 4) if t["answer"] else None,
                "pre": clip(tok.decode(ids[max(0, end - 400) : end]), 420, end=True),
                "post": clip(tok.decode(ids[end : end + 300]), 420, end=False),
            })
        questions.append({
            "n": f"{label}, problem {i + 1}",
            "q": FIGURE.sub(" (figure not shown) ", s["question"]).strip(),
            "gold": s["gold_answer"],
            "T": s["thinking_tokens"],
            "a": short(s["extracted_answer"]),
            "ok": int(s["is_correct"]),
            "closed": int(s["thinking_closed"]),
            "stops": stops,
            "log": tok.decode(ids[: s["thinking_tokens"]]),
            "answer": written(rows[i]["answer_text"]),
        })

    return questions


def frontier(name, path):
    r = json.loads(Path(path).read_text())
    return {"name": name, "acc": round(100 * r["accuracy"], 1),
            "size": f"{r['problems']} problems, {r['chains'] // r['problems']} runs each",
            "lines": {line: [[round(p["saved"], 1), round(p["change"], 2)] for p in r["rules"][rule]]
                      for rule, line in LINES.items()}}


def finding(f):
    """A heading the chart supports: BELT-B above every other method at 30, 40 and 50% saved."""
    def at(line, saved):
        return min(f["lines"][line], key=lambda p: abs(p[0] - saved))[1]

    best = all(at("belt", v) > at(line, v) for v in (30, 40, 50) for line in ("entropy", "repeat", "cap"))
    return f"On {f['name']}, BELT keeps its accuracy the longest" if best else f"BELT and other ways to stop on {f['name']}"


def reuse(page):
    """The data and the KaTeX script of a page this script built."""
    text = page.read_text()
    start = text.index('const D = {"models"') + len("const D = ")
    data = json.JSONDecoder().raw_decode(text[start:])[0]
    k0 = text.index("<script>", text.index("</main>")) + len("<script>")
    return data, text[k0 : text.index("</script>", k0)]


def write(out, data, katex):
    data = json.dumps(data, separators=(",", ":"), ensure_ascii=False)
    page = (PAGE / "template.html").read_text()
    page = page.replace("/*KATEX*/", katex).replace('"DATA"', data.replace("</", "<\\/"))
    # Logos from demo/logos/ go into the page itself, so it stays one file.
    for logo in sorted((PAGE / "logos").glob("*.png")):
        page = page.replace(f"LOGO:{logo.stem}", "data:image/png;base64," + base64.b64encode(logo.read_bytes()).decode())
    out.write_text(page)
    return page


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reuse", type=Path, help="a built page whose data to reuse")
    ap.add_argument("--set", nargs="+", help="name=run folder=frontier file")
    ap.add_argument("--table", nargs="+", default=[], help="name=frontier file, shown in the table only")
    ap.add_argument("--tokenizer")
    ap.add_argument("--katex", type=Path)
    ap.add_argument("--policy", type=Path, default=REPO / "examples" / "belt-policy-qwen36.json")
    ap.add_argument("--extra", nargs="+", type=Path, default=[])
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    if args.reuse:
        data, katex = reuse(args.reuse)
        page = write(args.out or args.reuse, data, katex)
        print(f"{args.out or args.reuse}: {[m['name'] for m in data['models']]}, {len(page) // 1024} KB")
        return
    if not (args.set and args.tokenizer and args.katex):
        ap.error("--set, --tokenizer and --katex are needed without --reuse")

    tok, policy = Tokenizer.from_file(args.tokenizer), json.loads(args.policy.read_text())
    sets, results = [], []
    for item in args.set:
        name, run, path = item.split("=")
        f = frontier(name, path)
        results.append(f)
        sets.append({"name": name, "finding": finding(f), "chart": f,
                     "what": f"an {name} question", "about": f"Qwen3.6-35B on {name}, {f['size']}.", "questions": questions(Path(run), tok, policy, name)})
    results += [frontier(*item.split("=")) for item in args.table]
    models = [{
        "name": "Qwen3.6-35B", "ent": "Answer entropy", "sets": sets, "all": results,
        "note": "Qwen3.6-35B could think for at most 16,384 tokens.",
        "others": "Qwen3.6-35B: on MATH-500, BELT-B is about level with answer entropy, and at 60% saved it loses "
        "0.8 points where a fixed limit loses 4.1. On Minerva all methods are about level. On AIME 2025, the gap "
        "between BELT-B and answer entropy is clearly larger than the noise only around 40% saved.",
    }]
    models += [json.loads(p.read_text()) for p in args.extra]
    out = args.out or PAGE / "index.html"
    page = write(out, {"models": models}, args.katex.read_text())
    print(f"{out}: {[(m['name'], len(m['sets'])) for m in models]}, {len(page) // 1024} KB")


if __name__ == "__main__":
    main()
