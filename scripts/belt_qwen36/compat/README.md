# Evaluation environment for the Qwen3.6 BELT runs

Qwen3.6-35B-A3B needs vLLM 0.31 and Transformers 5; ThinkBooster pins vLLM
0.12. The runs use the `belt-qwen36` venv that generated the training chains,
unchanged, plus:

- `pydeps/`: ThinkBooster's runner dependencies that venv lacks, installed with
  `pip install --target pydeps --no-deps` one at a time until
  `scripts/run_tts_eval.py --help` imports (hydra-core, omegaconf, scipy,
  scikit-learn, nltk, spaCy and its stack, evaluate, matplotlib, ...).
- `sitecustomize.py` (this folder): lets lm-polygraph import under
  Transformers 5. It replaces only names lm-polygraph's ensemble and visual
  adapters import (removed beam-search classes become placeholders that raise,
  `AutoModelForVision2Seq` aliases `AutoModelForImageTextToText`); ThinkBooster
  calls none of them.
- `env_eval.sh` (this folder, as used on Artem-2): paths, the checkpoint and
  model snapshot, and `PYTHONPATH` with the BELT_v3 `olmo_belt` tree first.
