"""ThinkBooster's perplexity and entropy of a trial answer, at every possible stop.

The baselines for BELT on never-stop Qwen3.6 runs: close the thinking at a decision
point, let the model write ``\\boxed{...}`` greedily and score those tokens with the
two logprob scorers ThinkBooster ships (perplexity, mean token entropy over the top
20 tokens). A confident trial answer is a reason to stop. Same points as
``never_stop_batch.py --stage force``, the ones after BELT's last decision included.

    python answer_confidence.py --model Qwen/Qwen3.6-35B-A3B-FP8 \\
        --runs <eval>/runs/aime2025/natural/seed{1,2,3,4} <eval>/runs/math500/natural/seed1

Writes ``confidence.jsonl`` into every run folder, keyed like ``free.jsonl``.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

# As in scripts/belt_tutorial/forced_answers.py, whose imports vLLM's environment lacks.
FORCE_SUFFIX = "</think>\n\n\\boxed"


def cut_answer(tok, ids):
    """(answer, tokens) up to the brace that closes the box; (None, all) if it never closes."""
    for n in range(1, len(ids) + 1):
        text = tok.decode(ids[:n]).lstrip()
        depth = 0
        for i, c in enumerate(text):
            depth += (c == "{") - (c == "}")
            if depth == 0:
                break
        else:
            continue
        return (text[1:i], n) if text[0] == "{" else (None, len(ids))
    return None, len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, type=Path)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(
        model=args.model,
        gpu_memory_utilization=0.92,
        max_model_len=20480,
        enable_prefix_caching=True,
        max_num_seqs=48,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    tok = llm.get_tokenizer()
    suffix = tok.encode(FORCE_SUFFIX, add_special_tokens=False)
    for run in args.runs:
        out = run / "confidence.jsonl"
        if out.exists():
            continue
        t0, jobs = time.time(), []
        for line in (run / "rows.jsonl").read_text().splitlines():
            r = json.loads(line)
            early = [d["end"] for d in r["decisions"]]
            tail = [e for b, e in enumerate(r["block_ends"], 1) if b > 128 and b % 4 == 0]
            jobs += [(r, k, e) for k, e in enumerate(early + tail)]
        outs = llm.generate(
            [TokensPrompt(prompt_token_ids=r["prompt_ids"] + r["completion_ids"][:e] + suffix) for r, _, e in jobs],
            SamplingParams(temperature=0, max_tokens=49, logprobs=20),
        )
        rows = []
        for (r, k, e), o in zip(jobs, outs):
            gen = o.outputs[0]
            answer, n = cut_answer(tok, gen.token_ids)
            own, entropy = [], []
            for t, top in zip(gen.token_ids[:n], gen.logprobs[:n]):
                own.append(top[t].logprob)
                lp = np.array([v.logprob for v in top.values()])
                lp = lp[np.isfinite(lp)]
                p = np.exp(lp)
                entropy.append(float(-(p * lp).sum()))
            rows.append({"index": r["index"], "decision": k, "prefix_tokens": e, "answer": answer, "tokens": n,
                         "perplexity": -float(np.mean(own)), "entropy": float(np.mean(entropy))})
        out.write_text("".join(json.dumps(x) + "\n" for x in rows))
        print(json.dumps({"run": str(run), "points": len(rows), "seconds": round(time.time() - t0)}), flush=True)


if __name__ == "__main__":
    main()
