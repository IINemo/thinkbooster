"""Merge the shards of one Qwen3.6 BELT split into a single chains file.

    python merge_shards.py --split fit --cut fit64 --roots <root> [<root> ...] \
        --manifest pool/manifest.jsonl --out banks/fit_raw.jsonl

Each root is a ``full/`` directory holding ``<cut>/shard<N>/`` and
``logs/<cut>/shard<N>.log`` (Artem-8 and Artem-1 each hold part of the cut).
The merge refuses to write unless every shard 0..count-1 is present exactly
once with its ``summary.json``, no chain is duplicated, and every question of
the split has its full set of chains with the manifest's gold.

Next to the output it writes ``<out>.provenance.json``: per shard the root,
the chain count, the sha256 of its chains file and the generation mode read
from its log (``one_request`` when the log carries the edit-9 line, else
``block_loop``: BELT's own loop, used by fit64 shards 0 and 1). The two modes
draw the same sampling distribution with different request seeds.
"""

import argparse
import collections
import hashlib
import json
import re
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def generation_mode(log):
    if log is None or not log.exists():
        return "unknown"
    return "one_request" if '{"one_request"' in log.read_text(errors="replace") else "block_loop"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True, choices=("fit", "select", "report"))
    p.add_argument("--cut", required=True, help="cut directory name, e.g. fit64 or select16")
    p.add_argument("--roots", nargs="+", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    count = int(re.fullmatch(r"[a-z]+(\d+)", a.cut).group(1))
    shards = {}
    for root in map(Path, a.roots):
        for d in sorted((root / a.cut).glob("shard*")):
            n = int(d.name[5:])
            if n in shards:
                raise SystemExit(f"shard {n} is in both {shards[n]['root']} and {root}")
            if not (d / "summary.json").is_file() or not (d / "chains.jsonl").is_file():
                raise SystemExit(f"{d} is incomplete (no summary.json or chains.jsonl)")
            shards[n] = {"root": str(root), "dir": d, "log": root / "logs" / a.cut / f"shard{n}.log"}
    missing = sorted(set(range(count)) - set(shards))
    extra = sorted(set(shards) - set(range(count)))
    if missing or extra:
        raise SystemExit(f"{a.cut}: missing shards {missing}, unexpected shards {extra}")

    manifest = {}
    for line in open(a.manifest):
        r = json.loads(line)
        if r["split"] == a.split:
            manifest[r["qkey"]] = r

    seen, per_question = set(), collections.Counter()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".partial")
    provenance = []
    with open(tmp, "w") as dst:
        for n in range(count):
            s = shards[n]
            path = s["dir"] / "chains.jsonl"
            meta = json.load(open(s["dir"] / "summary.json"))["meta"]
            if (meta["work_shard_index"], meta["work_shard_count"], meta["split"]) != (n, count, a.split):
                raise SystemExit(f"{path}: summary says shard {meta['work_shard_index']}/"
                                 f"{meta['work_shard_count']} of {meta['split']}")
            k = 0
            for line in open(path):
                if not line.strip():
                    continue
                c = json.loads(line)
                key = (c["qkey"], int(c["rep"]))
                if key in seen:
                    raise SystemExit(f"duplicate chain {key} (shard {n})")
                seen.add(key)
                m = manifest.get(c["qkey"])
                if m is None:
                    raise SystemExit(f"chain {key} (shard {n}) is not a {a.split} question")
                if m["gold"] != c["gold"]:
                    raise SystemExit(f"chain {key}: gold {c['gold']!r} != manifest {m['gold']!r}")
                per_question[c["qkey"]] += 1
                dst.write(line if line.endswith("\n") else line + "\n")
                k += 1
            provenance.append({"shard": n, "root": s["root"], "chains": k,
                               "chains_sha256": sha256(path),
                               "generation_mode": generation_mode(s["log"]),
                               "prompt_contract": meta["prompt_contract"]["prompt_contract_id"]})
    short = {q: per_question.get(q, 0) for q, m in manifest.items()
             if per_question.get(q, 0) != int(m.get("target_chains", 4))}
    if short:
        tmp.unlink()
        raise SystemExit(f"{len(short)} questions without their full chain count, e.g. "
                         f"{list(short.items())[:3]}")
    tmp.rename(out)
    modes = collections.Counter(s["generation_mode"] for s in provenance)
    summary = {"split": a.split, "cut": a.cut, "chains": len(seen), "questions": len(per_question),
               "out": {"path": str(out), "sha256": sha256(out)},
               "manifest_sha256": sha256(a.manifest),
               "generation_modes": dict(modes), "shards": provenance}
    Path(str(out) + ".provenance.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: summary[k] for k in ("split", "chains", "questions", "generation_modes")}))


if __name__ == "__main__":
    main()
