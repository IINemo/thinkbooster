"""Check ThinkBooster's BELT runtime against the trainer's scores for the Qwen3.6 probe.

For chains from the select bank, every decision point is scored twice through
``BeltRuntime.from_local_checkpoint`` and compared with the trainer's own
``select_scored.jsonl``:

* token path: ``score_token_ids`` on the generated token IDs, the prefix up to
  the probe and every block end before it (exactly what the trainer read);
* text path: ``score_prefix`` on the decoded prefix text with ThinkBooster's
  chat prompt, as a live run scores it (re-tokenized, block ends found in text).

It also checks that ThinkBooster's chat prompt renders the same token IDs as
the probe's training contract, and how often a fitted policy's stop decision
agrees between the trainer's scores and each path.

    PYTHONPATH=$BELT/scripts/source_variants/olmo_belt:$BELT:$REPO \\
      python runtime_parity.py --bank parity_select40.jsonl \\
        --scored select_scored.jsonl --manifest pool/manifest.jsonl \\
        --checkpoint s1_best.pt --snapshot $SNAP --policy belt_b_qvrs_l04.json \\
        --out parity.json
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen36_contract as contract  # noqa: E402

from thinkbooster.belt.policy import TARGETS, BeltSignal, BeltStoppingPolicy  # noqa: E402
from thinkbooster.belt.runtime import BeltRuntime  # noqa: E402

PROMPT = (
    "Answer the following question. Enclose your answer in <answer></answer>."
    "\n<Question>: {question}"
)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--scored", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--backbone-device", default="cuda:1")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    questions = {r["qkey"]: r["question"] for r in read_jsonl(args.manifest)}
    scored = {(r["qkey"], r["rep"]): r for r in read_jsonl(args.scored)}
    bank = read_jsonl(args.bank)
    policy = BeltStoppingPolicy.from_file(args.policy)

    t0 = time.time()
    runtime = BeltRuntime.from_local_checkpoint(
        args.checkpoint,
        model_path=args.snapshot,
        device=args.device,
        backbone_device=args.backbone_device,
    )
    load_s = time.time() - t0
    policy.validate_checkpoint(runtime.checkpoint_sha256)
    tok = runtime.tokenizer
    contract.assert_tokenizer(tok)

    prompt_mismatch, rows = 0, []
    token_s, text_s = [], []
    for chain in bank:
        ref = scored[(chain["qkey"], chain["rep"])]
        question = questions[chain["qkey"]]
        contract_ids = contract.render_prompt_ids(tok, contract.build_messages(question))
        chat = [{"role": "user", "content": PROMPT.format(question=question)}]
        tb_ids = tok.apply_chat_template(
            chat, tokenize=True, add_generation_prompt=True, enable_thinking=True
        )
        tb_ids = list(tb_ids["input_ids"] if hasattr(tb_ids, "keys") else tb_ids)
        prompt_mismatch += int(tb_ids != contract_ids)
        comp = chain["completion_ids"]
        ends_all = list(chain["block_ends"])
        for probe, ref_scores in zip(chain["probes"], ref["scores"]):
            plen = probe["prefix_len"]
            ends = [e for e in ends_all if e <= plen]
            if not ends or ends[-1] != plen:
                raise SystemExit(f"probe {plen} is not a recorded block end")
            t = time.time()
            tok_sig = runtime.score_token_ids(contract_ids, comp[:plen], ends)
            token_s.append(time.time() - t)
            text = tok.decode(comp[:plen])
            t = time.time()
            txt_sig = runtime.score_prefix(chat, [text])
            text_s.append(time.time() - t)
            ref_sig = BeltSignal(
                {k: float(ref_scores[k]) for k in TARGETS},
                (0.0,),
                plen,
                runtime.checkpoint_sha256,
            )
            rows.append(
                {
                    "qkey": chain["qkey"],
                    "rep": chain["rep"],
                    "block": probe["block"],
                    "prefix_len": plen,
                    "ref": {k: float(ref_scores[k]) for k in TARGETS},
                    "token": dict(tok_sig.beliefs),
                    "text": dict(txt_sig.beliefs),
                    "text_prefix_tokens": txt_sig.prefix_tokens,
                    "stop_ref": policy.should_stop(ref_sig),
                    "stop_token": policy.should_stop(tok_sig),
                    "stop_text": policy.should_stop(txt_sig),
                }
            )

    def summary(path):
        diffs = [abs(r[path][k] - r["ref"][k]) for r in rows for k in TARGETS]
        return {
            "median_abs_diff": statistics.median(diffs),
            "p99_abs_diff": sorted(diffs)[int(0.99 * (len(diffs) - 1))],
            "max_abs_diff": max(diffs),
            "stop_agreement": sum(r[f"stop_{path}"] == r["stop_ref"] for r in rows)
            / len(rows),
        }

    report = {
        "chains": len(bank),
        "decision_points": len(rows),
        "prompt_ids_differ_from_contract": prompt_mismatch,
        "text_path_token_count_differs": sum(
            r["text_prefix_tokens"] != r["prefix_len"] for r in rows
        ),
        "token_path": summary("token"),
        "text_path": summary("text"),
        "seconds": {
            "load": load_s,
            "token_median": statistics.median(token_s),
            "text_median": statistics.median(text_s),
            "token_max": max(token_s),
        },
        "metadata": runtime.metadata,
        "rows": rows,
    }
    Path(args.out).write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=1, default=str))


if __name__ == "__main__":
    main()
