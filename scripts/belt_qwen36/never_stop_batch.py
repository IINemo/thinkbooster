"""Never-stop BELT runs for Qwen3.6 in batch: generate, force answers, score once.

ThinkBooster's live BELT loop sends one vLLM request per reasoning block and
re-reads the whole prefix at every decision, with generation and scoring
taking turns on the two GPUs. A never-stop run does not stop, so the same
data comes out of a batch pipeline about ten times faster:

1. Thinking: one request per chain (the experiment config's prompt, sampler and
   thinking budget), stopped at </think>; the answer is then generated after
   "</think>", forced with "\\n</think>\\n\\n" when the budget ran out, as
   StrategyBELT does.
2. Blocks are found in the thinking text with BELT's separator rule and mapped
   to tokens exactly as ``BeltRuntime.score_prefix`` maps them (the text is
   re-tokenized, a block ends after the last token starting inside it).
   Decisions at every 4th block from 4 to 128.
3. Forced answers at every decision: prefix + "</think>\\n\\n\\boxed", 49
   tokens, brace-balanced, graded with ThinkBooster's exact-match evaluator
   (``scripts/belt_tutorial/forced_answers.py``).
4. Beliefs at every block end from ONE pass over the chain with BELT's
   ``HeadStateFn.forward_many`` (the reader is causal, so each end sees only
   its prefix), as the trainer scored the chains the policies were fitted on.

Writes ``results.json`` (samples with ``metadata.decisions``), ``forced.jsonl``
and ``metrics.json`` in ``--out``, the layout ``replay_policies.py`` reads.

    python never_stop_batch.py --config config/experiments/belt/qwen36/math500_qwen36.yaml \\
        --policy policies/belt_b_qvrs_l04.json --seed 1 --out runs/math500/natural/seed1
"""

import argparse
import bisect
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "belt_tutorial"))

from forced_answers import FORCE_SUFFIX, forced_content, grade_all  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from thinkbooster.belt.blocks import block_end_offsets  # noqa: E402
from thinkbooster.belt.policy import TARGETS, BeltSignal, BeltStoppingPolicy  # noqa: E402
from thinkbooster.belt.runtime import BeltRuntime  # noqa: E402
from thinkbooster.utils.answer_extraction import extract_answer  # noqa: E402

THINK_CLOSE = "</think>"


def log(**kw):
    print(json.dumps({"t": time.strftime("%H:%M:%S"), **kw}), flush=True)


def load_questions(cfg, limit):
    from datasets import load_dataset

    d = cfg.dataset
    ds = load_dataset(d.dataset_path, d.dataset_config, split=d.dataset_split)
    rows = [
        {"index": i, "question": r[d.question_field], "gold": str(r[d.answer_field])}
        for i, r in enumerate(ds)
    ]
    return rows[:limit] if limit else rows


def block_token_ends(tokenizer, text):
    """Token ends of every block end in text, as BeltRuntime.score_prefix finds them.

    Only ends closed by a separator count; the trailing unfinished block (the
    text after the last separator) is not a decision point.
    """
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = list(enc["input_ids"])
    starts = [s for s, _ in enc["offset_mapping"]]
    ends = []
    for cut in block_end_offsets(text):
        end = bisect.bisect_left(starts, cut)
        if end > (ends[-1] if ends else 0):
            ends.append(end)
    return ids, ends


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument(
        "--stage",
        choices=("gen", "force", "free", "score"),
        required=True,
        help="gen: thinking, answers, forced answers, grading (vLLM, one GPU); "
        "force: only the forced answers again, from a finished gen stage; "
        "free: full answers at the same points, as a live stop writes them; "
        "score: beliefs (reader on GPU 0, backbone on --backbone-device)",
    )
    ap.add_argument("--thinking-budget", type=int, default=16384)
    ap.add_argument("--answer-tokens", type=int, default=2048)
    ap.add_argument("--max-num-seqs", type=int, default=48)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    ap.add_argument("--backbone-device", default="cuda:1", help="score stage")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.stage == "score":
        score(args, out)
        return
    cfg = OmegaConf.load(args.config)
    stride, first, last = (
        int(cfg.strategy.query_stride),
        int(cfg.strategy.min_steps),
        int(cfg.strategy.max_blocks),
    )
    if args.stage in ("force", "free"):
        rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    else:
        rows = load_questions(cfg, args.limit)
    log(stage="questions", n=len(rows), dataset=cfg.dataset.data_name)

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(
        model=cfg.model.model_path,
        revision=cfg.model.revision,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.thinking_budget + 2048 + args.answer_tokens,
        enable_prefix_caching=True,
        max_num_seqs=args.max_num_seqs,
        seed=args.seed,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    tok = llm.get_tokenizer()
    close_id = tok.convert_tokens_to_ids(THINK_CLOSE)
    sampler = dict(temperature=0.6, top_p=0.95, top_k=20)

    if args.stage in ("force", "free"):
        free = args.answer_tokens if args.stage == "free" else 0
        force(llm, tok, rows, cfg, sampler, args.seed, out, stride, last, free)
        stop_engine()

    for r in rows:
        chat = [
            {"role": "user", "content": cfg.dataset.prompt_template.format(question=r["question"])}
        ]
        ids = tok.apply_chat_template(
            chat, tokenize=True, add_generation_prompt=True, enable_thinking=True
        )
        r["prompt_ids"] = list(ids["input_ids"] if hasattr(ids, "keys") else ids)

    # 1. Thinking, one request per chain.
    t0 = time.time()
    outs = llm.generate(
        [TokensPrompt(prompt_token_ids=r["prompt_ids"]) for r in rows],
        [
            SamplingParams(
                **sampler,
                max_tokens=args.thinking_budget,
                stop_token_ids=[close_id],
                seed=args.seed * 1_000_003 + r["index"],
            )
            for r in rows
        ],
    )
    for r, o in zip(rows, outs):
        gen = o.outputs[0]
        ids = [t for t in gen.token_ids if t != close_id]
        r["thinking_text"] = tok.decode(ids)
        r["closed"] = gen.finish_reason == "stop"
    n_think = sum(len(tok.encode(r["thinking_text"], add_special_tokens=False)) for r in rows)
    log(stage="thinking", seconds=round(time.time() - t0), tokens=n_think,
        capped=sum(not r["closed"] for r in rows))

    # 2. Blocks and decisions, on the re-tokenized thinking text.
    for r in rows:
        ids, ends = block_token_ends(tok, r["thinking_text"])
        r["completion_ids"], r["block_ends"] = ids, ends
        r["decisions"] = [
            {"block": k, "end": e}
            for k, e in enumerate(ends, start=1)
            if first <= k <= last and k % stride == 0
        ]

    # 3. Final answers, then forced answers at every decision.
    t0 = time.time()
    answer_prompts = []
    for r in rows:
        text = r["thinking_text"]
        tail = THINK_CLOSE + "\n\n" if r["closed"] else "\n" + THINK_CLOSE + "\n\n"
        if not r["closed"] and text.endswith("\n\n"):
            tail = THINK_CLOSE + "\n\n"
        r["answer_prefix_ids"] = (
            r["prompt_ids"] + r["completion_ids"] + tok.encode(tail, add_special_tokens=False)
        )
        answer_prompts.append(TokensPrompt(prompt_token_ids=r["answer_prefix_ids"]))
    answers = llm.generate(
        answer_prompts,
        [
            SamplingParams(**sampler, max_tokens=args.answer_tokens,
                           seed=args.seed * 1_000_003 + r["index"] + 7)
            for r in rows
        ],
    )
    for r, o in zip(rows, answers):
        r["answer_text"] = o.outputs[0].text
        r["answer_tokens"] = len(o.outputs[0].token_ids)
        r["extracted_answer"] = extract_answer(r["answer_text"])

    log(stage="answers", seconds=round(time.time() - t0))
    force(llm, tok, rows, cfg, sampler, args.seed, out, stride, last)

    # Grade the final answers with ThinkBooster's exact match.
    graded = grade_all(
        [(r["extracted_answer"], r["gold"]) for r in rows],
        cfg.dataset.answer_format,
        cfg.dataset.data_name,
    )
    for r in rows:
        r["is_correct"], r["grading_timeout"] = graded[(r["extracted_answer"], r["gold"])]
    log(stage="graded", accuracy=sum(r["is_correct"] for r in rows) / len(rows))
    keep = ("index", "question", "gold", "prompt_ids", "completion_ids", "block_ends",
            "decisions", "thinking_text", "closed", "answer_text", "answer_tokens",
            "extracted_answer", "is_correct", "grading_timeout")
    (out / "rows.jsonl").write_text(
        "".join(json.dumps({k: r[k] for k in keep}) + "\n" for r in rows)
    )
    log(stage="generated", rows=len(rows))
    stop_engine()


def stop_engine():
    """Leave now, without an engine process that would keep holding the GPU.

    vLLM can keep a finished interpreter alive, and os._exit alone leaves its
    engine running: the next job then finds no free memory.
    """
    import psutil

    for child in psutil.Process().children(recursive=True):
        child.kill()
    sys.stdout.flush()
    os._exit(0)


def force(llm, tok, rows, cfg, sampler, seed, out, stride, last, free=0):
    """Forced answers at every decision and, for a token cap, after the last one.

    BELT makes no decision past block ``last``, but a cap can cut there. Those
    points go to forced_tail.jsonl, written last: it marks the stage as done.
    With ``free`` the model writes a full answer of up to that many tokens after
    </think>, as a live stop does, and the files are free.jsonl and free_tail.jsonl.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    t0 = time.time()
    suffix = THINK_CLOSE + "\n\n" if free else FORCE_SUFFIX
    suffix_ids = tok.encode(suffix, add_special_tokens=False)
    jobs = []
    for r in rows:
        early = [d["end"] for d in r["decisions"]]
        tail = [
            e for b, e in enumerate(r["block_ends"], start=1) if b > last and b % stride == 0
        ]
        jobs += [(r, k, e, k >= len(early)) for k, e in enumerate(early + tail)]
    outs = llm.generate(
        [
            TokensPrompt(prompt_token_ids=r["prompt_ids"] + r["completion_ids"][:end] + suffix_ids)
            for r, _, end, _ in jobs
        ],
        [
            SamplingParams(**sampler, max_tokens=free or 49, seed=seed * 1_000_003 + r["index"] * 1000 + k)
            for r, k, _, _ in jobs
        ],
    )
    gold = {r["index"]: r["gold"] for r in rows}
    early_rows, tail_rows = [], []
    for (r, k, end, is_tail), o in zip(jobs, outs):
        text = o.outputs[0].text
        content = (extract_answer(text) or None) if free else forced_content(text)
        closed = content is not None
        row = {
            "index": r["index"],
            "decision": k,
            "prefix_tokens": end,
            "forced_answer": (content or text).strip(),
            "closed": closed,
            "forced_tokens": (
                len(tok.encode(content + "}", add_special_tokens=False))
                if closed and not free
                else len(o.outputs[0].token_ids)
            ),
        }
        (tail_rows if is_tail else early_rows).append(row)
    both = early_rows + tail_rows
    graded = grade_all(
        [(f["forced_answer"], gold[f["index"]]) for f in both if f["closed"]],
        cfg.dataset.answer_format,
        cfg.dataset.data_name,
    )
    for f in both:
        pair = (f["forced_answer"], gold[f["index"]])
        f["correct"], f["grading_timeout"] = graded[pair] if f["closed"] else (False, False)
    stem = "free" if free else "forced"
    for name, part in ((f"{stem}.jsonl", early_rows), (f"{stem}_tail.jsonl", tail_rows)):
        (out / name).write_text("".join(json.dumps(f) + "\n" for f in part))
    log(stage=stem, seconds=round(time.time() - t0), decisions=len(early_rows),
        tail=len(tail_rows), closed=sum(f["closed"] for f in both))


def features_then_free_backbone(state_fn, rows, t0):
    """Read every chain's backbone features first, then drop the backbone.

    The backbone and the reader do not fit on one GPU together for long chains.
    The features stay on the CPU and the reader takes them from BELT's own store,
    as it does when both are loaded.
    """
    import gc

    import torch

    for r in rows:
        if r["decisions"]:
            last_end = r["decisions"][-1]["end"]
            with torch.inference_mode():
                state_fn.prefetch([(r["prompt_ids"], r["completion_ids"][:last_end])])
            for entry in state_fn._store[state_fn._prompt_key(r["prompt_ids"])]:
                entry[1] = entry[1].cpu()
    # Other objects still refer to the backbone, so empty its tensors in place.
    for tensor in (*state_fn.provider.model.parameters(), *state_fn.provider.model.buffers()):
        tensor.data = torch.empty(0, dtype=tensor.dtype)
    gc.collect()
    torch.cuda.empty_cache()
    log(stage="features", seconds=round(time.time() - t0),
        gpu_gb_after_free=round(torch.cuda.memory_allocated(0) / 1e9, 1))


def score(args, out):
    """4. Beliefs at every block end, one pass per chain."""
    import torch

    rows = [json.loads(line) for line in (out / "rows.jsonl").read_text().splitlines()]
    t0 = time.time()
    runtime = BeltRuntime.from_local_checkpoint(
        os.environ["BELT_QWEN36_CHECKPOINT"],
        model_path=os.environ["BELT_QWEN36_SNAPSHOT"],
        device="cuda:0",
        backbone_device=args.backbone_device,
    )
    policy = BeltStoppingPolicy.from_file(args.policy)
    policy.validate_checkpoint(runtime.checkpoint_sha256)
    state_fn, readout = runtime.state_fn, runtime.readout
    if args.backbone_device == "cuda:0":
        features_then_free_backbone(state_fn, rows, t0)
    for i, r in enumerate(rows):
        if not r["decisions"]:
            continue
        last_end = r["decisions"][-1]["end"]
        ends = [e for e in r["block_ends"] if e <= last_end]
        with torch.inference_mode():
            o = state_fn.forward_many([(r["prompt_ids"], r["completion_ids"][:last_end], ends)])[0]
            probs = torch.sigmoid(readout(o["reprs"].float())).tolist()
        state_fn._store.pop(state_fn._prompt_key(r["prompt_ids"]), None)
        state_fn._head_store.clear()
        position = {e: j for j, e in enumerate(ends)}
        for d in r["decisions"]:
            beliefs = dict(zip(TARGETS, probs[position[d["end"]]]))
            signal = BeltSignal(beliefs, (0.0,), d["end"], runtime.checkpoint_sha256)
            d.update(prefix_tokens=d["end"], beliefs=beliefs,
                     policy_logit=policy.decision_logit(signal), threshold=policy.threshold)
        if i % 50 == 0:
            log(stage="scoring", done=i, of=len(rows), seconds=round(time.time() - t0))
    log(stage="scored", seconds=round(time.time() - t0))

    samples = []
    for r in rows:
        samples.append(
            {
                "index": r["index"],
                "question": r["question"],
                "gold_answer": r["gold"],
                "extracted_answer": r["extracted_answer"],
                "answer_step": r["answer_text"],
                "is_correct": bool(r["is_correct"]),
                "grading_timeout": r["grading_timeout"],
                "thinking_closed": r["closed"],
                "answer_step_tokens": r["answer_tokens"],
                "thinking_tokens": len(r["completion_ids"]),
                "token_stats": {"output_tokens": len(r["completion_ids"]) + r["answer_tokens"]},
                "trajectory": r["thinking_text"],
                "block_ends": r["block_ends"],
                "metadata": {"strategy": "belt_never_stop_batch", "decisions": r["decisions"],
                             "checkpoint_sha256": runtime.checkpoint_sha256},
            }
        )
    (out / "results.json").write_text(json.dumps(samples))
    n = len(samples)
    metrics = {
        "n": n,
        "accuracy": sum(s["is_correct"] for s in samples) / n,
        "mean_thinking_tokens": sum(s["thinking_tokens"] for s in samples) / n,
        "capped": sum(not s["thinking_closed"] for s in samples),
        "decisions": sum(len(s["metadata"]["decisions"]) for s in samples),
        "config": args.config,
        "seed": args.seed,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1))
    log(stage="done", **metrics)


if __name__ == "__main__":
    main()
