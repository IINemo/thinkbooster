# BELT tutorial: development process

Goal: real examples of BELT (belief-based termination) running in ThinkBooster
for a NeurIPS tutorial, presented as an interactive page that explains the
mechanism (four beliefs over time) and reports our own numbers as they are.

Published page: https://claude.ai/artifact/UUnte9eJydKNnJAxV2rvXT (private;
share from the page's Share menu; republished 6 December from the current
account). Earlier URLs (Lti648…, 32XX4…, G8V55…) belong to
other Claude accounts. Source: `index.html`, `models.json`, `trajectories.json`,
`frontiers.json`, `policies_b.json` and the two `k2h/*.svg` figures, exported
by `scripts/belt_tutorial/export_artifact.py` and `k2h/rebuild_page.py`.

## Pipeline

All code is in `scripts/belt_tutorial/`, configs in
`config/experiments/belt/tutorial/`. Runs live on MBZUAI-Artem-1 under
`/mnt/data/users/vlad.smirnov/belt_tutorial/` (GPU 1 only; GPU 0 there is stuck).

1. `make_policy.py`: BELT's published seed-0 policy fits
   (`examples/qwen3-1.7b-sample/policies` on BELT main) to ThinkBooster's
   policy format. Reproduces BELT's reference logits to 1e-11.
2. `run_queue.sh`: resumable per-GPU queue of `run_tts_eval.py` jobs. A run is
   done when `metrics.json` exists (`results.json` is a per-chunk checkpoint).
3. Never-stop runs (`natural` policy, threshold 1e9) log the four beliefs and
   the H policy logit at every decision point (every 4th block, blocks 4–128).
4. `forced_answers.py`: closes thinking at each decision point and asks for a
   boxed answer (48 tokens, brace-balanced extraction), graded like the runner
   (`pre_extracted=True`) in worker processes with a time limit.
5. `analyze.py`: label-free threshold calibration, offline replay of any
   threshold, run summaries.
6. Checks: `sample_parity.py` (reader vs the paper's archived scores),
   `backend_agreement.py` and `backend_speed.py` (HF vs vLLM feature backend),
   `tests/belt/validate_vllm_gpu.py` (fp32 noise-floor validation).
7. `export_artifact.py` -> page data.

## Decisions

- Mechanism first: the user chose "mechanism + our numbers" over reproducing
  the paper's 8-chain protocol (2026-11-27).
- Online BELT runs use threshold 0 (the fitted policy's own boundary). The
  label-free Minerva thresholds targeting 30/45/60% projected saving proved
  too aggressive (MATH-500 smoke: 94% -> 69% at the 45% one).
- HF scoring backend for all headline numbers; vLLM backend measured separately.

## Findings (2026-11-27)

- Integration is faithful: on the paper's 16 archived trajectories (492
  decision points) ThinkBooster's reader matches the archived beliefs
  (median diff 0.0015) and stop decisions (99.8%).
- Now belief AUROC for forced-answer correctness: 0.85 MATH-500, 0.75 Minerva.
- MATH-500 (500, one chain each, natural 88.8% at 3,148 reasoning tokens):
  BELT-H saves 1.3 / 13.3 / 17.8% at 0 / 1 / 2 points of accuracy loss and
  is best at a 20% saving; from about 30% saving a fixed token cap matches or
  beats it. The paper's ~41% OOD saving used 8 chains/question, integer-answer
  subsets and interpolated frontiers.
- Minerva Math (272, natural 44.1%): small gains; Now alone is uninformative.
- Live MATH-500 run, BELT-H at threshold 0 (new samples, real stops, free
  answers): 86.4% (432/500) at 2,621 reasoning tokens (-17%), BELT stopped
  307 of 500 (61%). The offline replay predicted 86.6% at 2,576 (-18%), 62%.
  All output tokens: 3,014 vs 3,614 without stopping. Per problem: 419
  correct in both runs, 25 only without stopping, 13 only with BELT.
- vLLM backend: within bf16 noise of HF on fixed prefixes (closer to fp32 than
  HF on the long case); 99.2–99.5% identical decisions on 4,201 Minerva
  points; accuracy within one problem; 1.7x faster scoring per decision
  (2.2x at 4k–8k tokens), measured with cold prefills.

## Page review (2026-11-27)

An independent UX pass (desktop and phone, light and dark) and a content pass
for the supervisor version. Changes:

- Header: paper citation, a results-at-a-glance row and a one-paragraph bottom
  line that states where a plain token cap does as well.
- New "BELT inside ThinkBooster" section: the per-problem loop
  (VLLMStepGenerator, StepScorerBELT, BeltStoppingPolicy, StrategyBELT) and
  the Hydra config that wires it.
- New "Two backends" section: an HF vs vLLM table (mechanism, memory,
  requirements, fp32 error, decision agreement, Minerva replay at threshold 0,
  per-decision speed by prefix length). The Minerva replay with vLLM stop
  scores: 41.2% at 3,024 tokens vs HF 41.5% at 3,028 (one problem apart).
- The timeline now says its stop score is BELT-H (reads the probe's 768-d
  state), not a function of the four plotted beliefs; BELT-B and BELT-H are
  defined before the chart. Block, decision point, y_i, a_i and T are defined.
- The threshold slider shows its whole-dataset effect under the chart, and a
  synced copy sits on the accuracy chart.
- Accuracy table: grouped two-row header, consistent method names, a
  one-problem noise scale, saving guides at 20/30/40% on the chart, direct
  labels for all four curves. Result text names the columns where Now-only or
  the fixed cap win.
- Token price explained as accuracy points per 1,000 tokens (BELT's utility
  is accuracy minus lambda x tokens).
- Checks section moved before the results. Light-mode belief colours darkened
  to reach 3:1 on the surface; hint text uses the muted colour.
- Problem text and answers render with KaTeX; long questions keep their start
  and end and are cut only outside $...$. The exporter no longer truncates
  questions at 600 characters (it cut off the asked Minerva subproblem).
- Problem maths renders as MathML (KaTeX, output "mathml"): the artifact host
  blocks third-party stylesheets, so KaTeX's CSS and fonts cannot load.
- The page data JSON files were not in git (a repo-wide `*.json` ignore);
  they are now force-added.
- Each accuracy curve is now described on the page (what score is swept),
  with a measured explanation of why a token cap keeps up on MATH-500: the
  longest quarter of runs holds 65% of reasoning tokens and is right 70% of
  the time (96% below the median length). For a 30% saving the cap stops the
  longest 23% of runs and loses 26 problems; BELT-H stops 71% and loses 31.
- The cap explanation now shows, per run-length group, where each method
  stops at a 30% saving, and that BELT-H's peak stop score is typically -2.4
  on the longest runs vs +7.0 on short ones. A first look at "BELT-H score
  reaches the threshold or the run passes a cap": 86.4 / 84.6 / 82.8% at
  20 / 30 / 40% saving, above both parts; its two settings were chosen on the
  same runs, so it still needs a held-out check.
- Held-out check of the combined rule (`validate_hybrid.py`, 500 random half
  splits, settings picked on one half and scored on the other;
  `hybrid_validation.json`). Keeping BELT-H at its fitted threshold 0 and
  tuning only a cap is as good as tuning both. MATH-500 held-out: 85.7 /
  83.3 / 81.8% at 20 / 30 / 40% saving vs cap 84.5 / 82.5 / 79.5 and BELT-H
  86.0 / 82.2 / 74.3. Minerva: ties the cap. The page shows these held-out
  numbers instead of the in-sample ones.
- Automated checks: all 772 trajectories at five thresholds, both frontiers
  and all 17 prices show no overlapping labels and no runtime errors.

## Deployment (2026-11-27)

- `thinkbooster/belt/engine.py` (`BeltEngine`): Qwen3-1.7B in vLLM with the
  BELT probe and a policy, loaded once; a stop closes `</think>` so the saved
  reasoning is never generated. Both feature backends; per-call threshold.
- `service_app`: `tts_strategy="belt"` (`BELT_POLICY_PATH`, optional
  `tts_belt_threshold`); the reply is the final answer, `tts_metadata.belt`
  reports thinking tokens and the stop decision.
- `examples/belt_deploy_vllm.py`: same problems with and without early
  stopping on one engine. Smoke test, 8 MATH-500 problems: HF backend 8/8
  both ways at 1,314 vs 2,105 thinking tokens; vLLM backend 7/8 vs 8/8 at
  -24%. API call: 966 vs 2,407 thinking tokens, same answer.
- End-to-end backend timing, 64 MATH-500 problems: HF batch 64 8.4 min, HF
  batch 9 12.6 min, vLLM batch 9 15.2 min (belief queries 7 ms each, but
  eager-mode generation and the batch cap make the run slower).
- Larger-model plan: `reports/belt_qwen36/PLAN.md` (Qwen3.6-35B-A3B).

## Qwen3.6-35B-A3B probe (2026-11-27)

- BELT changes live as a patch, `scripts/belt_qwen36/apply_belt_patch.py`
  (contract, text-only vLLM, fallback, Minerva screening, truncated bf16
  trainer backbone, reader memory fixes), applied to BELT 700948b on Artem-3.
- Pool built (7,100 questions, salt `qwen36-belt-2026-11-27-v1`), smoke test
  passed end to end; details and the memory fixes are in PLAN.md.
- Full fit-split generation: 16 resumable shards (`run_fit_queue.sh`), 4 per
  GPU on Artem-3 (CUDA 13 venv, since 19:27) and Artem-8 (since 20:31), about
  3.7 h per shard, done around 11:30 on 2026-11-28. Artem-1 (user quota full),
  Artem-2 and Artem-7 (taken by another user's jobs) dropped out.
- Artem-8's driver supports CUDA 12.9 only, so it runs a cu129 build of the
  same venv (`build_venv_cu129.sh`: torch 2.13.0+cu129, vLLM 0.31.0+cu129,
  everything else pinned to Artem-3's versions, no torchcodec) and samples
  with vLLM's own top-k/top-p kernels (`VLLM_USE_FLASHINFER_SAMPLER=0`; its
  system nvcc is too old for FlashInfer). Same sampling distribution; record
  the host per shard when merging.
- Data audit (`audit_chains.py`) on the smoke chains found that Qwen3.6
  writes about 8% of its paragraph breaks as indented blank lines
  (`"\n    \n"`). BELT's block separator counts them, but its vLLM stop string
  `"\n\n"` never stopped on them, so those block ends and their probes were
  lost (one 16k chain: 3 of 56 block ends recorded, no probes). BELT_v2 adds
  the indented forms as stop strings. Replaying the 32 smoke chains through
  the generator with a recorded-token engine (`replay_block_stops.py`)
  reproduces v1's block ends exactly and gives v2 block ends that match the
  text in 32 of 32 chains; probes go from 241 to 262.
- Shards 0, 1, 6, 7 started on v1; `repair_block_stops.py` recomputes their
  block ends by replay and generates only the missing forced answers with
  BELT's own request builder, seed keys and grader (`fit/shard<N>_v2`). All
  other shards run on BELT_v2.
- Throughput bug: `single_cot_probe` starts all of a shard's chains at once
  (about 1,074). In flight they hold about 5M tokens of context against a
  301k-token KV cache, so prefix caching misses and every round re-reads
  each chain from scratch (about 600k prefill tokens per chain). Shards 0, 1,
  6, 7 ran this way and took over 5.5 h without finishing, against the
  3.7 h planned from the 837 tokens/s measured with chains that fit in
  cache. Patch edit 8 caps the chains in flight (`BELT_MAX_ACTIVE_CHAINS=32`,
  about 216k tokens in steady state) and starts the next as each finishes;
  it logs progress every 32 chains. Every request carries its own seed key,
  so the cap changes the schedule, not the chains: a CPU replay of the 32
  smoke chains with caps 1, 5, 7 and 40 gives identical chains and request
  seeds to the uncapped loop. The four running shards were left to finish;
  queued shards use the cap.
- Not a bug: forced answers parse less often deeper in a chain (92% to about
  70%); the failures stop at `}` after 5 to 8 tokens, i.e. symbolic guesses
  such as `\frac{1`, which BELT's strict integer Now label counts as wrong.
  Length-capped chains are not repetition loops (repeated 20-grams in the
  last 3k tokens: median 1.5%, none above 50%).
- Restart, 2026-11-28 12:50. The four uncapped 16-way shards (0, 1, 6, 7)
  had run 16 to 17 h at 100% GPU without writing anything: `single_cot_probe`
  holds a whole shard in memory and writes `chains.jsonl` and `summary.json`
  only after generation, probes and fallback. A cost model from the smoke
  chains (about 240k re-prefill tokens per chain) gave 8.5 to 10.5 h, so they
  were thrashing, with no way to see how far along (no progress log; ptrace
  is restricted, so no py-spy). They were stopped, losing about 66 GPU-hours.
- The fit split is now cut into 64 shards (`SHARD_COUNT=64`, about 270
  chains each, capped at 32 in flight; output `full/fit64/shard<N>`, logs
  `full/logs/fit64/`), so a crash loses at most one shard. Chain seeds key on
  (qkey, rep), not the shard, so the chains are the same as in any other cut.
  The v1 repair scripts are obsolete: every shard runs on BELT_v2.
- Artem-3 was lost on the restart: another user started two jobs (11 GB each)
  on both of its GPUs minutes after they were freed, and vLLM's start-up
  check (0.92 of 47.4 GiB) failed. All 64 shards run on Artem-8's two GPUs.
- Measured on Artem-8 with the 32-chain cap: about 56 s per chain per GPU
  (about 175 tokens/s), 4.3 h per 280-chain shard, about 5.5 days for the fit
  split. `nvidia-smi dmon` showed 100% SM against about 45% memory bandwidth
  at the 285 W cap (1.3 GHz): the GPUs were re-reading context, not decoding.
  Cause: with the always-continue policy, BELT's `draw_steps` still sends a
  new request at every block end and every 128 tokens (`--block-cap`), each
  with the whole context, only to record where blocks end.
- Patch edit 9 (`BELT_ONE_REQUEST_CHAINS=1`, tree `BELT_v3` = v2 + edit 9,
  commit dff7185): each chain is one vLLM request, stopped once thinking has
  closed and the next block has ended; its tokens are then replayed through
  `draw_steps`, so block ends, query points and results are what BELT's loop
  records for those tokens. Prompts are token ids, so the sampling
  distribution is unchanged; only the per-request seeds differ. A chain
  whose replay needs tokens past the recorded end falls back to BELT's loop.
  `check_one_request.py` on the 48 smoke chains: tokens, block ends, query
  points, outcome and answer identical for all 48, no fallback; the replay
  costs about 0.15 s of CPU per chain. vLLM runs at most 32 sequences
  (`--max-num-seqs`).
- 64-way shards 0 and 1 finish on BELT's loop (BELT_v2); shards 2 to 63 run
  on BELT_v3, queued behind them on Artem-8. Record the generation mode per
  shard when merging (the `one_request` line in each shard log).
- Shards 0 and 1 wrote complete outputs at 17:23 and 17:34, then hung on exit:
  vLLM's engine process kept the interpreter alive on idle GPUs for 40+
  minutes, which also held the v3 queues waiting behind them. Their outputs
  are complete (`summary.json` is written last), so the processes were killed.
  `run_fit_shard.sh` now runs the probe in its own process group and kills
  that group 5 minutes after `summary.json` appears, reporting `EXIT=0`.
- Measured on GPU (shard 3, 247 chains, RTX 5880 Ada): one request per chain
  decodes 915 tokens/s per GPU against about 175 for BELT's loop (5.2×);
  49 min of generation for 2,685,399 tokens (10.9k per chain), no chain fell
  back to the block loop, replay took 27 s of CPU. A shard now takes about
  57 min in all, so the fit split lands around 2026-11-30 00:00–03:00.
- Every one-request shard (2 to 5) hung on vLLM shutdown and was killed by
  the watchdog, so its grace period was paid on every shard. Cut from 5 min
  to 1 min (commit aecf932), from shards 8 and 9 on. Shards 2–5 ran at
  900–916 tokens/s, none fell back to the block loop, 55–65 min per shard.
- Third GPU (2026-11-28 22:30): a survey found Artem-1 GPU1 free (Artem-2, 3,
  4 and 7 carry ivan.rodkin's jobs with ~38 GB free per GPU, too little for
  the 36 GB model plus cache; Artem-5's driver is down; Artem-6 and 9 are off
  under the VM cap). The model was downloaded there and BELT_v3 copied from
  Artem-8 (same tree hash). Remaining shards re-split:
  `launch_fit64_a8.sh` (Artem-8 GPU0 even 12–46, GPU1 odd 13–45, each behind
  the shard already running) and `launch_fit64_a1.sh` (Artem-1 GPU1, 47–63,
  with `VLLM_USE_FLASHINFER_SAMPLER=0` as on Artem-8). Artem-1's shards write
  to its own `full/fit64/`; copy them to Artem-8 before merging. Artem-1
  GPU0 shows 100% utilisation at 100 W with only Xorg on it, compute mode
  Default, and refuses new CUDA contexts ("busy or unavailable"): a wedged
  GPU that needs a reset by an admin, so it stays out of the queue.
- Killed on Artem-1: a `forced_answers.py --regrade` job from 2026-11-27 14:46
  that had run 31 h at 100% of one core. It ran on 3e63ba3, before grading got
  its time limit (b2addba, 15:05), and hung on one answer; the regrade was
  redone after the fix (both `forced.jsonl` carry `grading_timeout`, minerva
  written 15:06). Had it finished, it would have overwritten those files with
  the old grader's output.
- 2026-11-29 09:50: 42 of 64 fit shards done (11,258 chains), all one-request
  shards at 897–919 tokens/s with no fallback, Artem-1 matching Artem-8.
  `run_fit_shard.sh` and `run_fit_queue.sh` now take the split from
  `BELT_SPLIT` (default fit; outputs in `<split><count>/`), and each GPU goes
  straight from its last fit shard to its share of the select split (16-way
  cut, 1,031 questions × 4 = 4,124 chains): `launch_tail_a8.sh`,
  `launch_tail_a1.sh`. Fit shard 46 moved to Artem-1 so the three GPUs end
  together; fit due about 17:00, select about 22:30.

- 2026-11-29 22:12: generation complete. Fit 64/64 shards, 17,180 chains
  (46 shards on Artem-8, 18 on Artem-1); select 16/16, 4,124 chains. 62 fit
  shards ran one request per chain (897–919 tokens/s, no fallback to the block
  loop); fit shards 0 and 1 ran BELT's block loop.

### Data audit of the full banks (2026-11-30)

`audit_chains.py` and a label pass over all 21,304 chains.

- Structure is clean: every question has its 4 chains, no duplicates, gold
  matches the manifest, probes sit on recorded 4th-block ends. 4 chains have a
  block count off by more than one (dropped by nothing; negligible). 922 fit
  chains are too short for a probe (under 4 blocks) and are not trainable.
- Generation mode and host do not move the data: End correct 30.7–31.0%, cap
  rate 44.9–45.4%, mean 10.7k–11.0k thinking tokens across Artem-8 one-request,
  Artem-8 block loop and Artem-1.
- Capped chains are mostly real reasoning: 309 of 7,775 (4%) have a tail that
  is more than half repeated 20-grams.
- Forced answers parse 91–93% of the time up to block 112 and 76% in the last
  16 blocks; Now accuracy rises from 53% (blocks 0–15) to 85% (48–79).
- 80 fit questions (1.9%) have every parsed answer agree on a value that is
  not gold, so their gold may be wrong. Kept, as BELT keeps them.
- **The End label is dominated by the budget, not by correctness.** How fit
  chains end: closed with an answer 34% (90% of those right), closed without a
  parseable answer 21%, length-capped at 16,384 tokens 45%. BELT's fallback
  answers the second group (their last parseable forced answer is right 90% of
  the time), but never answers capped chains, so End = wrong for all 7,439
  capped chains without an answer, although their last parseable forced answer
  is right 79% of the time. ThinkBooster's `StrategyBELT` forces an answer at
  its limit, so recipe labels would teach End = "will this chain run out of
  budget" and a policy fitted on them would stop too early for ThinkBooster.
  Estimated on select with each chain's last forced answer standing in for the
  real answers: End positive rate at block ends 23% raw, ~43% recipe, ~83%
  with an answer forced at the cap; Same masked 76%, 54%, 6%.

### Training prep (2026-11-30)

Scripts in `scripts/belt_qwen36/`; `run_prep.sh` runs them on Artem-8 in
stages (`merge`, `answers-a`/`answers-b` on two GPUs, `banks`, `sweep`).

- `merge_shards.py`: one chains file per split, refusing a missing shard, a
  duplicate chain, a short question or a gold mismatch; records each shard's
  host, sha256 and generation mode.
- `cap_rescue.py`: BELT's natural fallback with its selection widened to
  capped chains without an answer (request builder, 32-token limit, stop at
  `}`, grader and seed key unchanged; `natural_boxed_prompt` appends
  `</think>\n\n\boxed{` to a chain that never closed thinking).
- `build_banks.py`: `<split>_recipe.jsonl` (BELT's `derive_row`, identical to
  `belt_fallback_bank`) and `<split>_capforced.jsonl` (plus the answer forced
  at the cap, flagged `cap_forced`). The probe can be trained on either.
- `label_report.py`: label rates from BELT's own `targets.labels`.
- `layer_sweep.py`: one-token linear probes on layers 8–24 over the trainer's
  320 validation questions, features from the trainer's own provider at the
  trainer's index (`end_feature_index`, row `prompt_len + e - 2`), scored on
  both label sets.
- `train_probe.sh`: BELT's OLMo reader recipe (scalar_mix, one layer, 768-d,
  2 layers, 8 heads, q/v/r/stability at 0.25, 3 epochs, 1 chain per step),
  `--hs-chunk-size 0`, a checkpoint every 30 min with `--epoch-order
  canonical` and `--resume`, optional TF32 (`BELT_TF32=1`) and a benchmark
  mode (`BELT_BENCH_STEPS`).
- Codex is still unavailable on this login; an independent review agent read
  the scripts against BELT 700948b and found three crashes, all fixed before
  the first run: BELT's request builder skips non-`natural` rows (cap rescue
  now relabels its selected rows), the sweep read one token too late and past
  the end on the last block, and `--stop-after-step` only fires at a timed
  checkpoint (the benchmark now checkpoints every step).
- Artem-1's shards were copied to Artem-8 `full_a1/` (sha256 checked).

### Probe training result (2026-12-01)

`capforced_L24_s0` (layer 24, capforced labels, seed 0) ran 3 epochs on
Artem-8, 2026-11-30 17:40 to 2026-12-01 10:54, 5.1–5.6 h per epoch. The
trainer kept epoch 2 (validation joint log loss 0.374 / **0.331** / 0.380);
epoch 3 overfit. About 60 chains per epoch over 16.4k tokens hit an OOM on
the reader GPU and succeeded on the automatic retry; none was dropped.

- Validation (320 questions): Now AP 0.962 (base 0.727), End AP 0.969; BCE
  below base rate by 39% (Now), 21% (End), 10% (Later), 52% (Same).
- Select (3,914 trainable chains): Now AP 0.969 (base 0.722), 0.903 in the
  first 20% of a chain (base 0.419).
- Trainer's diagnostic rules on select: margin 0.00 (stop when Now >= End)
  keeps 76.8% at 24.7% thinking saved and is the only one passing the gate;
  fixed block stops lose 0.7 pp at 10% and 2.0 pp at 29%. The operating point
  of that rule moves a lot between epochs, so policies are fitted next.
- Checkpoint and outputs: `bayesclue/checkpoints`
  `belt-qwen3_6-35b-a3b/capforced_L24_s0/` (`s1_best.pt` sha256 068b67f2…).

### Policies (2026-12-01)

`fit_policies.py` runs BELT's OLMo B-policy fitter
(`olmo_policy/rl_controller/iclr/learned_linear_policy.py`, unchanged) on the
trainer's `val_scored.jsonl`: BELT's salt splits the 320 validation questions
into 160 policy-fit and 160 development questions; 17 prices, 3 kappas chosen
on development utility, float64 L-BFGS. Exported to ThinkBooster's policy
format at threshold 0 for `QVRS` (four belief logits) and `QVRS_D` (plus
prefix length / 12,000). Deterministic replay, forced answer at the stop:

- Development half: QVRS at the lowest five prices saves 48–51% of thinking
  at 0.0 pp (block-32 stop: 30% at −0.7 pp).
- Select split (not used for fitting): QVRS λ0–λ4 save 42–44% within
  0.05 pp of thinking to the end; λ8 saves 52% at −0.5 pp. Fixed block stops: 30% at −2.1 pp, 10%
  at −0.8 pp. The fitted policies are far better than the margin rule (25%).
- Live-run policy chosen on the development half only, before any benchmark
  ran: `belt_b_qvrs_l04` (no length feature, so shorter out-of-distribution
  chains do not shift it).

### ThinkBooster port (2026-12-01)

- `BeltRuntime.from_local_checkpoint` builds the backbone, reader and readout
  with the patched BELT tree's `multilayer_runtime` from `s1_best.pt`, as the
  trainer did (truncated 24-layer FP8-as-bf16 backbone, `--hs-chunk-size 0`).
  The scorer and runner take `checkpoint_path`, `model_path`, `backbone_device`.
- `StrategyBELT` takes `block_stop_strings`; the Qwen3.6 configs use BELT_v3's
  list ("\n\n" plus indented blank lines). With "\n\n" alone an indented
  blank line merges two blocks into one step and skips the decision there.
- Answer extraction falls back to `<answer>` tags: the configs use the
  probe's training prompt, which asks for them.
- Configs `config/experiments/belt/qwen36/{math500,minerva,aime2025}_qwen36`:
  training prompt, T 0.6 / top-p 0.95 / top-k 20, about 16.5k thinking tokens,
  decisions every 4th block from 4 to 128, vLLM on GPU 0, backbone and reader
  on GPU 1.
- Environment (Artem-2, `scripts/belt_qwen36/compat/`): Qwen3.6 needs vLLM
  0.31 and Transformers 5 while ThinkBooster pins vLLM 0.12, so the runs use
  the `belt-qwen36` venv unchanged plus an overlay of runner dependencies and
  a `sitecustomize` shim for lm-polygraph's imports. Transformers 5 replaces
  its module object in `sys.modules` on first use, so a renamed-class alias
  set at startup is lost; the shim adds it at import time instead.
- Artem-2 (both GPUs free, model and venv present) is used instead of Artem-8,
  which is uncertain_privacy's slot; Artem-1 is at its disk quota.

## Frontier chart redrawn (2026-11-27)

A colleague could not read the accuracy-against-tokens chart: absolute tokens
on x put "no early stopping" at the far right, and the −20/30/40% guides had
no stated reference. It now plots the share of reasoning tokens saved (0% at
the left) against accuracy change in points (0 at the top), so higher is
better at every saving; x runs to 40% (the table's last column) unless the
threshold point is further out. A hover or tap readout lists all four rules
at one saving and bolds the best; a "How to read it" paragraph sits above.

The fixed token cap got a step-by-step explainer under the line cards: one
absolute N for every problem (not a share of each run), stop at the first
decision point with at least N reasoning tokens and grade the forced answer
there, untouched runs keep their own answer, then average. An N slider
replays this exactly over all runs (`capReplay` matches the exported "Fixed
cap" curve at every point, to rounding), draws 40 runs from shortest to
longest cut at N, and marks that N with ■ on the chart above. Default N =
3,500: on MATH-500, 131 of 500 runs are cut, 34% of tokens saved, 82.2%
against 88.8%.

The main chart now labels N along the token-cap line (○ at N = 3,000 to
6,000, ■ at the explainer's N) and the hover readout gives the cap's N at
each saving, since a reader asked which N each point is.

The cap explainer now shows its arithmetic, after a reader asked where the
3,148 came from: a table of runs, summed reasoning tokens and right answers
for untouched runs, cut runs, all runs and per problem, thinking to the end
against with the cap, plus the two divisions behind "% saved" and the
right-answer count (natural − lost + gained). The picture marks both
per-problem averages as dotted lines next to the cap.

## Prose rewrite (2026-11-27)

Rewrote the page's text as connected explanation instead of a run of facts:
the header says what problem BELT solves before naming its parts, each
section opens with why it is there and how it follows from the last, the
"why the cap wins" box is one argument, and the generated story captions,
price notes, readouts and cap arithmetic were reworded the same way. No
number changed (checked by comparing every literal number before and
after).

A "Main conclusions" box replaces the one-paragraph bottom line under the
header: seven numbered findings (reproduces the paper; live 17% fewer tokens
for 2.4 points; best rule at moderate savings; token cap as good beyond
~30%; BELT + cap best on held-out halves; small gains on Minerva; deploys
today, HF backend still faster), each linked to the section that shows it.

Contents block under the citations: the ten sections plus the cap explainer,
the "why the cap wins" box and the live check, with smooth scrolling (off
under reduced motion) and a floating "↑ Contents" link that appears once
the list is scrolled away.

## K2-Horizon section (2026-11-28)

The page gained a section on K2-Horizon-MoVA-36B-A4B, summarising Jingwei
Ni's BELT study on branch `exp/k2-horizon-belt` of the private repository
`smirnovlad/llm-reasoning-rl-with-uhead` (README and
`docs/superpowers/reports/2026-10-30-k2h-infra-smokes.md`, results of
2026-11-03). Every number is copied from his README; nothing was rerun.

- Contents: setup (probe at layer 24 of 48, run banks, baselines cap, TC,
  ROM, DEER, CoDE-Stop), the deployed K2 test maths table (about 200
  calibration questions, 20 splits: BELT-B 49.5% saved at −0.82 points,
  +5.2 points over TC, +17.2 over the cap), saving at 1 point on honest and
  oracle hulls for all four sets, where BELT does not win (easy maths ties
  DEER, code ties the cap), ALFWorld, and a comparison with the Qwen3-1.7B
  results above. Conclusion 8 and the lede say which results are his.
- His two Matplotlib Pareto figures are served from `k2h/` on a fixed light
  plate (`--plate`) in both themes. Their DOCTYPE line was removed, because
  the artifact host refuses XML files with DTD declarations.
- Published as a new artifact, https://claude.ai/artifact/32XX4NkuUHTt9B3R4Dn4DH,
  because the earlier URL belongs to another Claude account and cannot be
  updated from this one.
- Still to do: our own per-run K2 analysis (belief timelines, the cap
  replay, BELT + cap on held-out halves). It needs his stop banks
  (`bank.<split>.aug.jsonl` under `/iopsstor/scratch/cscs/jni/k2h/stop_eval/`
  on Clariden, project aa013), which our CSCS account cannot read yet.

## Why BELT fell below the token cap (2026-12-03, Qwen3-1.7B)

The page's BELT-H and BELT-B curves fall below the fixed token cap from about
30% saving. Same logged runs, two causes on our side:

1. **One price row (main cause).** BELT fits a stop policy per token price; the
   page used row 7 of 17 and only moved its threshold. With the price chosen as
   well (tuned on half the problems, scored on the other half), MATH-500 BELT-H
   minus cap at 20/30/40/50% saving goes from +0.3/+0.6/-3.6/-12.7 to
   +1.1/+2.2/+2.9/+1.6 points, BELT-B to +0.5/+2.9/+3.1/+2.7. Choosing the
   price without labels does about as well. At a 40% saving both price choices
   stop as many runs; the single price stops the shorter ones too early.
2. **Broken forced answers for LaTeX.** The prompt ended in `\\boxed{`, but the
   tokenizer merges `{` with a following backslash, so 13/18 came out as `13`.
   It now ends in `\\boxed`. Worth 1 to 2 points at 30-50% saving for BELT-H.

A third issue favoured BELT: the cap could only cut at BELT's decision points, so
the 87 of 500 MATH-500 runs past block 128 were never cut. With forced answers
there (`forced_answers.py --tail`) the cap loses 2.3 instead of 3.4 points at 20%
saving; the numbers above include this. At 10-20% saving BELT's lead is within noise.

Minerva Math (272 problems): BELT-B ties the cap, BELT-H is 2-3 points lower at
30-40% saving. Apart from that no rule differs from the cap beyond noise, before
or after. Jingwei's K2 protocol also refits the policy on labelled questions
from the test distribution; on MATH-500 a refit adds nothing over picking a price.

- `price_frontier.py` reproduces the tables; `dump_hidden.py` recomputes the
  768-d states (logged scores reproduced exactly). Inputs on Artem-1:
  `~/tb-belt-forced/*_forced.jsonl`, `~/tb-belt-debug/*_hidden.npz`.
- Page updated and published: https://claude.ai/artifact/G8V55ThAwwZW7sDYCTweJ5
  (private; the two earlier URLs belong to accounts this session cannot edit).
  `refresh_page_data.py` writes the new forced answers into `trajectories.json`,
  `price_frontier.py --page` writes the curves. The "Missed it" story was an
  artefact of the old prompt and was replaced (MATH-500 #276).
- `index.html`, `trajectories.json` and `frontiers.json` are updated locally but
  not committed: the repository is public and the page holds the K2 section
  built from Jingwei's private branch.
- The Qwen3.6 benchmark runs of 2026-12-01 used the old forced-answer prompt,
  and their four AIME runs failed at engine start: rerun before reporting.

### Why BELT only ties the token cap on Minerva Math

- Long Minerva runs mostly end wrong: 64% of the reasoning tokens go to such runs
  (MATH-500: 28%), so a token cap rarely costs a correct answer.
- The Now belief barely tells when the answer becomes right within a run (AUROC
  0.57, MATH-500 0.88). Likely cause, untested: the probe was trained on
  competition maths with integer answers.
- The exact-match grader (Qwen2.5-Math's) rejects rounded numbers (48.3 for 48)
  and accepts 1e-6 for 1e-8. `numeric_grade.py` compares Minerva numbers within
  1%; thinking to the end goes from 44.1% to 51.1%. `refresh_page_data.py` and
  `price_frontier.py` use it for Minerva only; the shared evaluator is unchanged.
- With it BELT-B still ties the cap and BELT-H is below it at almost every
  saving, by up to 1.8 points, not significant with 272 problems (this replaces the "2-3 points lower" above).

### Qwen3.6-35B-A3B benchmark rerun (2026-12-03)

- The four AIME runs of 2026-12-01 failed because the previous job's vLLM engine
  still held the GPU. `never_stop_batch.py` now kills its engine on exit.
- `--stage force` redoes the forced answers of a finished run (the old ones used
  the broken `\\boxed{` prompt), and adds answers after block 128 for the token
  cap (`forced_tail.jsonl`). Thinking and beliefs are reused.
- `run_batch_queue.sh` runs everything on one GPU and reports real exit codes;
  it replaces `run_batch_lanes.sh`.

- Results (BELT-B against a token cap, held-out halves): MATH-500, 97.0% at 6,433
  thinking tokens, tied up to 50% saved and +2.2 points at 60%; Minerva, 68.4% at
  7,341 tokens, no better than the cap (up to 1 point lower). `heldout_frontier.py`
  computes them, `page_data.py` writes the page's `qwen36.json`.
- `numeric_grade.py` ignores units ("4.49 cm"): without it the final answers were
  graded harder than the forced ones and early stopping seemed to raise accuracy.

- AIME 2025 (30 problems, 4 runs each, 74.2% at 15,738 thinking tokens; about 26 of
  30 runs hit the 16,384 limit): BELT-B is well ahead of the cap, +6.5 to +13.4
  points at 10-60% saved. Short forced answers made the cap look worse still, so
  stops are graded by full answers (`--stage free`, `heldout_frontier.py --free`).
- Artem-1 deletes `/dev/shm` files when the last ssh session closes; our disk quota
  there is full. Single-GPU scoring (`--backbone-device cuda:0`) matches the
  two-GPU scores (largest belief difference 1.3e-6).

- 3 December: grading formulas was not repeatable (after one comparison timed out,
  that worker marked later formulas wrong). `grade_all` now uses one process per
  answer, and `regrade.py` regraded every saved answer: 342 of 3,536 full Minerva
  answers changed for Qwen3.6, none on MATH-500 or AIME. Minerva with full thinking
  is 68.8% (Qwen3.6) and 52.2% (Qwen3-1.7B).
- Final Qwen3.6 numbers use full answers. BELT-B minus the cap: AIME +8 to +13 points
  at 20-60% saved; MATH-500 +0.5 to +1.0 up to 50%, +3 to +7 beyond; Minerva -1.9 to
  +2.0. `heldout_frontier.py --refit` refits the policy weights on half of the
  benchmark: no gain on Minerva, so the gap is not a threshold problem.

- 4 December: BELT-H for Qwen3.6 (`dump_hidden.py`, `fit_policies_h.py`,
  `heldout_frontier.py --hidden --policies-h`) does about as well as BELT-B on all
  three benchmarks. `page_data.py` now also writes its curve.

- 4 December: the page is organised by model. One table and one chart cover every
  model and benchmark (`models.json` replaces `qwen36.json`), followed by the details
  of each model, how BELT works, and deployment.

- 4 December, short demo (`demo/index.html`, built by `scripts/belt_qwen36/demo_page.py`
  from `demo/template.html`; the published version with K2 is `k2h/demo_with_k2.html`,
  https://claude.ai/artifact/C9kt5GMGWLedKGeP8aVmGB, republished 6 December from the
  current account; the 4 December URL 2pn2Z68… belongs to another account). It replaces the long page as the thing to show: 30 AIME
  questions as strips of recorded Qwen3.6 thinking, one slider that moves every stop, and
  clickable examples. The slider sets how much thinking to save, not the raw threshold:
  the policy's score swings so widely that a slider on it jumps from never to at once.
  Rows are numbered Q1 to Q30 (not by AIME problem) with a legend above them.
  The chart shows AIME only, with BELT-B and BELT-H; MATH-500 and Minerva, where BELT and answer entropy are
  about level, are in a table under Details.
- BELT's setting in the demo and in serving is the middle of the 17 fitted policies at its
  own threshold (`examples/belt-policy-qwen36.json`), not tuned on the benchmarks. Replayed
  on all runs: AIME 36% saved, 0.0 points; MATH-500 61%, -1.0; Minerva 57%, -3.4.
- New baselines (`answer_confidence.py`, `heldout_frontier.py --confidence`): ThinkBooster's
  entropy and perplexity of a trial answer, and the same trial answer repeated. They pay for
  their trial answers. Answer entropy is a strong baseline: on AIME, BELT-B is ahead of it by
  3.8 points at 40% saved (95% interval 0.4 to 7.6) and level within noise elsewhere; on
  MATH-500 they tie up to 70% saved; on Minerva they tie.
- `BeltEngine` and the service now also serve Qwen3.6-35B-A3B (`BELT_MODEL`);
  `scripts/belt_qwen36/serve.sh` sets up BELT's reader and starts it. Tested from a fresh
  environment (`requirements.txt`). Three questions, all right with and without BELT: 3,234
  thinking tokens instead of 16,587.

- The demo page can hold several models and question sets (`demo_page.py --set`, `--extra`).
  The chart heading claims a win only where BELT-B is above every other method.
- The demo shows the reasoning around a stop in full instead of in a scrolling box, long
  formulas wrap, and drawing code in a question becomes "(figure not shown)".
- The demo opens with one question on one large, clickable bar; the rows of all questions
  are folded below it. A green or red verdict follows the chosen stop.
- More hard benchmarks for Qwen3.6, chosen before any result: AIME 2026, HMMT February 2026
  and HMMT February 2025 (MathArena), 93 problems, 4 runs each, same protocol as AIME 2025.
  All three are reported, whatever they show.
- Under BELT's bar, the demo shows where a fixed limit and answer entropy stop on the same
  question when every method skips as much thinking overall. On the recorded run at 39% saved:
  BELT 23 of 30 right, fixed limit 18, answer entropy 23, full thinking 22. A button opens the
  full recorded reasoning and the final written answer. The answer text after an early stop was
  not saved, only its short answer.
- 6 December, simpler demo after colleagues' feedback (too much on screen, looked generated).
  The example now keeps only the question, the thinking strip with the answer so far at each
  point, BELT's threshold slider and accuracy (BELT, full thinking, thinking saved). Removed:
  the other methods' stops and scores under the bar, their descriptions, the Play button, the
  folded list of all 30 rows and the verdict badge. The other methods stay in the chart only.
  Plain system font, normal weights, hairlines instead of panels.
- `demo_page.py --reuse PAGE` rebuilds a page from the data already inside it (the runs are on
  the cluster). The K2 version: `--reuse reports/belt_tutorial/k2h/demo_with_k2.html`.
- 6 December, public hosting. thinkbooster.ai (registered at Namecheap by the supervisor) now uses
  the nameservers of the lab's Cloudflare account (abdullah/indie.ns.cloudflare.com); it was in an
  unknown Cloudflare account before. Namecheap's email-forwarding MX and SPF records were kept.
  - https://demo.thinkbooster.ai: the Qwen-only demo (no K2). Deploy: `npx wrangler deploy` in
    `reports/belt_tutorial/demo/` (`wrangler.jsonc`; `.assetsignore` keeps the template private).
  - thinkbooster.ai and www: 302 to the GitHub repository, as before (`deploy/thinkbooster-root/`),
    until the supervisor decides what the main address shows.
- Supervisor's notes, 6 December: the demo's "Run it" code is highlighted as on GitHub
  (spans in `demo/template.html`); redeployed to demo.thinkbooster.ai and the artifact. The
  README title and intro now speak of accurate and efficient reasoning rather than test-time
  scaling only: branch `docs/readme-efficient-reasoning` off main, kept out of this branch.
- MBZUAI and ETH Zürich logos above the demo's title (`demo/logos/`, same height with the logo
  centred; `demo_page.py` inlines them, CSS turns them white in dark mode). On phones the
  previous/next links now wrap instead of running off the screen.
- The demo's header links to github.com/IINemo/thinkbooster, with a QR code for the room
  (`qrencode -t SVG --svg-path`, inline in `demo/template.html`; checked to decode to that URL).
  On phones only the link shows.

## Open items

- The vLLM backend needs CUDA graphs and a larger batch before it can speed
  up whole runs.
- GPQA-Diamond, AIME 2025 and HumanEval+ runs follow in the queue.
- Codex review is unavailable on the user's login (every model refused), so
  the branch has no Codex review yet; required before any PR.
