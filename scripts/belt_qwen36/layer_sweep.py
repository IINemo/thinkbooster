"""Linear-probe layer sweep for the Qwen3.6 BELT reader (one GPU, about 30 min).

    cd $BELT/scripts/source_variants/olmo_belt
    RL_PROMPT_CONTRACT=qwen3.6-35b-a3b-fp8-native-thinking-v1 PYTHONPATH="$PWD:$BELT" \
      python layer_sweep.py --bank banks/fit_recipe.jsonl --questions pool/manifest.jsonl \
        --model-path $SNAP --layers 8 12 16 20 24 --out-dir sweep/

Picks the reader's feature layer before the multi-day training run. It takes
the trainer's own validation questions (``lc.partition`` of the trainable fit
questions, ``--val-count`` 320, BELT's default salt), so nothing here touches
the questions the probe trains on, and reads features with the trainer's own
``MultilayerHiddenStateProvider`` (raw block outputs, no final norm, no
chunking) from the backbone loaded as the patched trainer loads it: text-only,
truncated to the deepest requested layer, FP8 dequantized to bf16.

For each layer it takes the state at every probe's block end, RMS-normalizes
it as the reader does, and fits one L2-regularized logistic regression per
target with 5 folds grouped by question. It reports out-of-fold AUROC for Now,
End, Later and Same (labels from BELT's ``targets.labels``). A one-token
linear probe is a proxy for the attention reader, so read it for the ranking
of layers, not for the reader's final AUROC.

Writes ``sweep.json`` and ``features.npz`` (probe-position features, fp16), so
the probes can be refitted on CPU.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

TARGETS = {"Now": "q", "End": "v", "Later": "r", "Same": "stability"}
MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"
REVISION = "c653bba46dfa06e9658dcc0b0dc87fe4685f14a2"


def auroc(y, s):
    y = np.asarray(y, bool)
    pos, neg = y.sum(), (~y).sum()
    if pos == 0 or neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks for ties
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    ranks = (sums / counts)[inv]
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / (pos * neg))


def fit_logreg(x, y, l2, device):
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    y = torch.as_tensor(y, dtype=torch.float32, device=device)
    w = torch.zeros(x.shape[1], device=device, requires_grad=True)
    b = torch.zeros((), device=device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(x @ w + b, y) + l2 * (w @ w)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach(), b.detach()


def oof_auroc(x, y, groups, l2, device, folds=5):
    keep = np.array([v is not None for v in y])
    x, y, groups = x[keep], np.array([v for v in y if v is not None], float), groups[keep]
    uniq = np.unique(groups)
    rng = np.random.default_rng(0)
    fold_of = dict(zip(uniq, rng.permutation(len(uniq)) % folds))
    fold = np.array([fold_of[g] for g in groups])
    scores = np.zeros(len(y))
    for k in range(folds):
        tr, te = fold != k, fold == k
        mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
        w, b = fit_logreg((x[tr] - mu) / sd, y[tr], l2, device)
        xt = torch.as_tensor((x[te] - mu) / sd, dtype=torch.float32, device=device)
        scores[te] = (xt @ w + b).cpu().numpy()
    return auroc(y, scores), int(len(y)), float(y.mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bank", required=True)
    p.add_argument("--label-bank", default=None,
                   help="a second bank over the same chains (e.g. fit_capforced.jsonl); its "
                        "labels are scored on the same features as '<target>@alt'")
    p.add_argument("--questions", required=True)
    p.add_argument("--model-path", required=True)
    p.add_argument("--layers", type=int, nargs="+", default=[8, 12, 16, 20, 24])
    p.add_argument("--val-count", type=int, default=320)
    p.add_argument("--max-chains", type=int, default=0, help="smoke: first N validation chains")
    p.add_argument("--l2", type=float, nargs="+", default=[1e-4, 1e-3, 1e-2])
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    layers = tuple(sorted(set(a.layers)))

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, FineGrainedFP8Config
    from rl_controller.iclr import learning_curve as lc
    from rl_controller.iclr import targets as tg
    from rl_controller.iclr.chains import is_trainable
    from rl_controller.multilayer_features import MultilayerHiddenStateProvider
    from rl_controller.scripts.single_cot_train import build_prompt_table
    from rl_controller.single_cot import probe_positions_in_ends

    chains = [json.loads(l) for l in open(a.bank) if l.strip()]
    fit = [c for c in chains if is_trainable(c)]
    val_keys, _ = lc.partition({c["qkey"] for c in fit}, n_val=a.val_count, salt=lc.VAL_SALT)
    val_keys = set(val_keys)
    val = [c for c in fit if c["qkey"] in val_keys]
    val.sort(key=lambda c: (c["qkey"], c["rep"]))
    if a.max_chains:
        val = val[: a.max_chains]
    alt = {}
    if a.label_bank:
        want = {(c["qkey"], c["rep"]) for c in val}
        for line in open(a.label_bank):
            c = json.loads(line)
            if (c["qkey"], c["rep"]) in want:
                c.pop("completion_ids", None)
                alt[(c["qkey"], c["rep"])] = c
        if set(alt) != want:
            raise SystemExit(f"--label-bank lacks {len(want - set(alt))} validation chains")
    names = list(TARGETS) + ([f"{n}@alt" for n in TARGETS] if alt else [])

    tok = AutoTokenizer.from_pretrained(a.model_path)
    qrows = [json.loads(l) for l in open(a.questions) if l.strip()]
    qrows = [r for r in qrows if r["qkey"] in val_keys]
    prompts = build_prompt_table(qrows, tok)

    cfg = AutoConfig.from_pretrained(a.model_path)
    text = getattr(cfg, "text_config", cfg)
    layer_types = list(getattr(text, "layer_types", None) or [])
    text.num_hidden_layers = max(layers)
    if layer_types:
        text.layer_types = layer_types[: max(layers)]
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        a.model_path, config=cfg, dtype=torch.bfloat16, device_map={"": "cuda:0"},
        quantization_config=FineGrainedFP8Config(dequantize=True))
    provider = MultilayerHiddenStateProvider(
        model, layers=layers, model_identity={"model": MODEL, "revision": REVISION,
                                              "truncated_layers": max(layers)}, chunk_size=0)
    load_s = time.time() - t0

    feats, groups, labels = [], [], {n: [] for n in names}
    tokens, t0 = 0, time.time()
    for i, c in enumerate(val):
        ends = [int(e) for e in c["block_ends"]]
        ids = list(prompts[c["qkey"]]) + list(c["completion_ids"][: ends[-1]])
        row = provider._row(ids)  # (len(ids) - 1, hidden * n_layers)
        tokens += len(ids)
        plen = len(prompts[c["qkey"]])
        pos = probe_positions_in_ends(ends, c["query_points"])
        # The trainer reads block end e at raw_tap.end_feature_index(plen, e - 1),
        # i.e. row plen + e - 2.
        at = [plen + ends[j] - 2 for j in pos]
        feats.append(row[at].to(torch.float16).numpy())
        groups += [c["qkey"]] * len(at)
        for suffix, src in (("", c), ("@alt", alt.get((c["qkey"], c["rep"])))):
            if src is None:
                continue
            lab = {n: tg.labels(k, src) for n, k in TARGETS.items()}
            for n in ("Now", "Same"):
                labels[n + suffix] += lab[n]
            for n in ("End", "Later"):
                labels[n + suffix] += [lab[n][j] for j in pos]
        if (i + 1) % 64 == 0:
            el = time.time() - t0
            print(json.dumps({"chains": i + 1, "of": len(val), "tokens_per_s": round(tokens / el)}),
                  flush=True)
    feat_s = time.time() - t0
    x_all = np.concatenate(feats)
    groups = np.array(groups)
    np.savez_compressed(out / "features.npz", x=x_all, groups=groups, layers=np.array(layers),
                        **{f"y_{n}": np.array([np.nan if v is None else v for v in labels[n]])
                           for n in names})

    hidden = x_all.shape[1] // len(layers)
    device = "cuda:0"
    del model
    torch.cuda.empty_cache()
    results = {}
    for li, layer in enumerate(layers):
        x = x_all[:, li * hidden: (li + 1) * hidden].astype(np.float32)
        x = x / np.sqrt((x ** 2).mean(1, keepdims=True) + 1e-6)
        res = {"attention": layer_types[layer - 1] if layer_types else None}
        for n in names:
            best = None
            for l2 in a.l2:
                auc, m, base = oof_auroc(x, labels[n], groups, l2, device)
                if auc is not None and (best is None or auc > best["auroc"]):
                    best = {"auroc": round(auc, 4), "l2": l2, "n": m, "positive_rate": round(base, 4)}
            res[n] = best
        results[layer] = res
        print(json.dumps({"layer": layer, **res}), flush=True)
    report = {"bank": a.bank, "label_bank": a.label_bank, "val_questions": len(val_keys), "val_chains": len(val),
              "probes": int(len(groups)), "layers": list(layers), "results": results,
              "seconds": {"load": round(load_s), "features": round(feat_s)},
              "backbone_tokens_per_s": round(tokens / feat_s),
              "note": "one-token linear probe, 5 folds grouped by question; ranks layers only"}
    (out / "sweep.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
