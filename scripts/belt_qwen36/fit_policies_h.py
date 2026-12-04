"""Fit BELT-H stopping policies for the Qwen3.6 probe, and BELT-B on the same chains.

BELT's own H fitter (``rl_controller.iclr.learned_linear_h``) on the states from
``dump_hidden.py``. The chains are validation and select chains the probe was not
trained on; only those whose tokens were still on an allowed host are used, so
BELT-B is refitted on exactly the same ones (``--out``/b) for a fair comparison.
Questions are split into a policy-fit and a development half by BELT's salt.

    PYTHONPATH=$BELT/scripts/source_variants/olmo_policy:$BELT python fit_policies_h.py \\
        --states chains_*.npz --scored val_scored.jsonl select_scored.jsonl --checkpoint s1_best.pt --out policies_h
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from fit_policies import export_policy, read_jsonl, sha256
from rl_controller.iclr import learned_linear_h as llh
from rl_controller.iclr import learned_linear_policy as llp

DATA = {}


def fit_one(index):
    import torch

    torch.set_num_threads(2)
    llp.LAMBDAS = (DATA["lambdas"][index],)
    model = llh.fit_models_h(DATA["fit"], DATA["dev"], llh.features_from(DATA["reprs"]))["models"]["H"][0]
    print(json.dumps({"price": index, "kappa": model["kappa"], "dev_utility": model["dev_utility"],
                      "plateau": model["plateau"]}), flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", nargs="+", required=True, type=Path)
    ap.add_argument("--scored", nargs="+", required=True, type=Path)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    reprs = llh.Reprs()
    for path in args.states:
        d = np.load(path)
        for key in np.unique(d["key"]):
            rows = np.flatnonzero(d["key"] == key)
            assert (d["decision"][rows] == np.arange(len(rows))).all()
            qkey, rep = str(key).rsplit(":", 1)
            reprs[qkey, int(rep)] = d["hidden"][rows].astype(np.float64)
    reprs.dim = 768
    chains = [c for p in args.scored for c in read_jsonl(p)
              if c.get("probes") and (c["qkey"], int(c["rep"])) in reprs]
    fit_keys, _ = llp.split_questions([c["qkey"] for c in chains])
    fit_set = set(fit_keys)
    fit = [c for c in chains if c["qkey"] in fit_set]
    dev = [c for c in chains if c["qkey"] not in fit_set]
    print(json.dumps({"chains": len(chains), "fit_chains": len(fit), "dev_chains": len(dev),
                      "fit_questions": len(fit_set)}), flush=True)

    checkpoint_sha = sha256(args.checkpoint)
    (args.out / "b").mkdir(parents=True, exist_ok=True)
    DATA.update(fit=fit, dev=dev, reprs=reprs, lambdas=llp.LAMBDAS)
    mean, std = llp.standardizer(fit, features=llh.features_from(reprs))
    with ProcessPoolExecutor(args.workers) as pool:  # forked, so before any torch work here
        models = list(pool.map(fit_one, range(len(llp.LAMBDAS))))
    for i, m in enumerate(models):
        policy = {"schema": "thinkbooster-belt-policy/v1", "checkpoint_sha256": checkpoint_sha,
                  "feature_space": "H", "weights": [float(x) for x in m["w"]], "intercept": float(m["b"]),
                  "means": mean.tolist(), "stds": std.tolist(), "threshold": 0.0}
        (args.out / f"belt_h_l{i:02d}.json").write_text(json.dumps(policy))

    weights = llp.fit_models(fit, dev)
    mean, std = llp._standardization(weights)
    for name in ("QVRS", "QVRS_D"):
        for m in weights["models"][name]:
            policy = export_policy(name, m, mean, std, checkpoint_sha)
            (args.out / "b" / f"belt_b_{name.lower()}_l{m['lambda_index']:02d}.json").write_text(json.dumps(policy))

    print("FIT END")


if __name__ == "__main__":
    main()
