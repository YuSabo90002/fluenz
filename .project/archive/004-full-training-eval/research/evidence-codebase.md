# Evidence — codebase

Repo root: /home/yuta/Documents/fluenz
Scanned: 2026-12-14 (revision bbb6ed88a15065b1f130b0769e855a9d2c690e75, M004 full-training-eval inspect)
Checks run (all in the verify sidecar at bbb6ed8, never in the primary worktree; git-ignored primary `lattice_scorer/data/mozc` and `data/evalset/m002/eval.jsonl` were only read by path):
- `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu --frozen && uv run pytest -q -rs'` → 333 passed, 13 skipped, 2 warnings, 16.5 s. Skips: 3 need `data/mozc` (absent in sidecar), 3 need a GPU, 2 network, 4 need env-supplied CLI artifacts (`LATTICE_COVERAGE_JSON`, `LATTICE_EVAL_JSON`, `LATTICE_COMPARE_JSON`, `LATTICE_TRAIN_LOG`), 1 ROCm-build check (test_env.py:31). Warning: fork() in a multi-threaded process (test_eval_cli.py::test_cli_workers_do_not_change_results).
- ONNX export probe (scratch script, not in repo): `uv run --with onnx --with onnxscript python -B export_probe.py {auto causal | math causal | auto bidirectional}` → a tensor-input wrapper around `LatticeScorer` (7,069,442 params, random weights, M003 config) exports with `torch.onnx.export(..., dynamo=True)` and `Dim` T/N/S in 3.3–5.6 s for all three variants; onnxruntime 1.32.0 CPU (`intra_op_num_threads=1`) matches PyTorch to max |diff| ≤ 6e-7 at T=43/53/73/93, N=150/400/900/1500; p50 2.3–17 ms (host loaded, noisy).
- Eval-set lattice probe (scratch script, CPU env, primary data read by path): node/edge counts of all 5,000 eval lattices, left-context stats, and `crf.reference.marginals` timing over the first 400 records with neural-free scores at β=α=0.0009 → see findings "first_segment blows up" and "Real lattice sizes".
- `du -sh lattice_scorer/data/*`, `df -h` (read-only, primary) → `data/trainset/m003` 1.1 G (100 shards, 100,000 samples), `data/runs/m003-causal/checkpoint.pt` 85 MB, `/home` 1.5 T free of 1.9 T; `~/.cache/huggingface` 12 K (streaming leaves no cache).

## Map

- **Stack**: Python via uv-managed CPython 3.12 (`lattice_scorer/.python-version`; `requires-python >=3.11`). Deps: `onnxruntime` (lock 1.32.0), `datasets` (5.2.0), `numpy`, `pyyaml`; extras `cpu = torch==2.15.0` (pytorch-cpu index) and `rocm = torch==2.15.0+rocm7.14` with `rocm-sdk-device-gfx1201` only, declared conflicting (`lattice_scorer/pyproject.toml:14-74`). **No `onnx` or `onnxscript`** in pyproject or `uv.lock` (grep), so dynamo export needs a new dependency (group). Nix `flake.nix` buildFHSEnv devShell incl. `libdrm`, `UV_PYTHON_PREFERENCE=only-managed`.
- **Entry points**: `train.py` → `lattice_scorer.training.loop.main`; `eval.py` → `lattice_scorer.evaluation.main` (`--mode neural-free|compare`); `python -m lattice_scorer.{dict.fetch, coverage, evalset, trainset, evaluation.fit_scale, training.steptime, crf.timing, crf.packtime}`. No `export.py`, no `testvectors/`.
- **Architecture**: Data: `data.stream.stream_subset` (HF streaming per file, pinned revision) → `normalize` → `coverage.classify.prepare_row` (filters, `lattice.build`, `lattice.gold`) → `trainset.augment.augment_row` → `crf.packed.pack_sample` → `trainset.shards.ShardWriter` (deterministic `.npz`, 1,000 samples each, text rows as JSON incl. original input/output). Training: `training.loop.BatchItems` (main process reads one shard at a time, seeded `(seed, epoch)` order) → DataLoader spawn workers run `model.features.build_batch` → `LatticeScorer` (bf16 autocast on GPU) → `crf.batched.crf_loss` fp32 → AdamW; single atomic `checkpoint.pt`. Eval: `evalset` regenerates the 5,000 manifest rows by streaming → `evaluation` (neural-free, Python float64 `crf.reference.nbest`) and `evaluation.compare` (batched model inference in parent, `spawn` workers for packing and N-best scoring) → `metrics.CellTotals` per (subset × full/partial) + all.
- **Conventions** (binding): one yaml per CLI in `lattice_scorer/configs/`, strict key validation raising `ConfigError` naming the key; relative paths resolve against `lattice_scorer/`; CLIs exit 2 on config/missing input, 1 on run errors; outputs `<name>.json` + `<name>.md` in `--out-dir` under git-ignored `data/`; reports hold aggregates only, no dataset text; milestone reports `reports/M00N-*.md` (Japanese) pinned by `tests/test_m00N_report.py`, which import table headers/metadata key tuples from code; frozen dataclasses, Protocols for injectables; module docstrings cite spec §/INTENT/SYNTHESIS ids; tests are plain pytest, offline by default, brute-force-checked hand lattices, Mozc/GPU/network/env-artifact tests skip. Commits: `T00N: <imperative>` for task lands; `plan:/build:/ship:/integrate:` for pipeline.
- **Maturity**: Everything for M003 runs end to end (trainset build/check, train with resume, compare eval, ROCm on RX 9070). §9 metrics present: top-1/top-N, CER, 区切り P/R/F1, coverage. Absent: first-bunsetsu calibration/ECE, threshold detach table, latency, any ONNX code, sweet-ime JSONL, full-scale data path. `crf.reference.marginals` (node, boundary, first_segment) exists and is brute-force tested but is used by no CLI (grep).
- **Recent activity**: 65 commits total; the last cycle is M003 T001–T008 (ROCm extra/device helpers, packed CRF collate, trainset shards, model package, train CLI, compare eval, step timing, 100k runs + report), then `ship: M003` (3c21f6e) and `integrate: M003` (bbb6ed8 = HEAD). Primary working tree: only `.project/ROADMAP.md` and `.project/STATE.md` modified.

## Finding: The trainset builder cannot express "full dataset"; it selects a fixed count per subset, single-process

- **Claim**: `trainset.yaml` requires an integer `rows_per_subset` and `subset_samples` stops when `selected == rows_per_subset`; subsets are processed sequentially in one process with no parallelism, no resume of a partial build, and `ShardWriter.__init__` deletes all existing `shard-*.npz` and `meta.json` in `out_dir` before writing. M003 measured 216 samples/s (100k in 463.1 s).
- **Source**: `trainset/build.py:63-130` (break at line 126), `:157-174`; `trainset/shards.py:136-145`; `reports/M003-training.md` 学習データ.
- **Confidence**: high
- **Why it matters here**: Full scale needs (a) a "no cap"/stream-to-end mode, (b) parallelism (worker pool over row chunks, or per-subset/per-range processes) and (c) restartable builds — a crash at day 3 currently restarts from zero and wipes earlier shards. Determinism (E1: shard bytes fixed by config+seed) must survive parallelization; `augment_row` already draws from `derived_rng(seed, kind, subset, row_index)`, so per-row work is order-independent, but the buffered-shuffle selection order is not.

## Finding: Full-scale size estimate — days of single-process build and ~1 TB of shards

- **Claim**: Inference from measured ratios: train partition ≈ 31/32 of rows (`EVAL_MODULUS=32`), covered/prepared = 0.558 (wiki) and 0.676 (llm-jp) in M003; dataset size is ~190M pairs per the card or ~128.7M per the partial datasets-server estimate (M001 evidence-domain). That gives roughly 75M–110M covered training samples. At 216 samples/s single process that is ~4–6 days of build; at ~11 KB/sample (1.1 G / 100k) ~0.8–1.2 TB of shards vs 1.5 T free on `/home`. One training epoch at the measured ~102 ms/step × batch 32 (~313 samples/s) is ~2.8–4.1 days on the RX 9070.
- **Source**: `evalset/partition.py:17`; `reports/m003/trainset-meta.json` per_subset; `.project/archive/001-dict-lattice-coverage/research/evidence-domain.md:88`; `du -sh data/trainset/m003`; `df -h`; `reports/M003-training.md` 学習.
- **Confidence**: medium (row count of the dataset is unconfirmed; coverage ratio from 2 × ~80k rows)
- **Why it matters here**: The roadmap risk "全体規模の学習時間が現実的でない" is real at this hardware; define should set a data cap / sample budget (M003 decision point 1 recommends a 200k/400k scaling probe first) rather than assume "all rows". The per-subset row counts are not known anywhere in the repo; obtaining them means streaming all 36.5 GB (no count-only command exists; `stats["streamed"]` is the only counter and only reaches the stop point).

## Finding: Per-subset counts are not available without streaming; llm-jp dominates

- **Claim**: No code or artifact records the total row count of either subset. `streamed` in `meta.json` counts rows read until the cap (102,871 / 86,694 in M003), not the file size. By bytes llm-jp is 32.4 GB of 36.5 GB (~89%).
- **Source**: `trainset/build.py:73-79`; `reports/m003/trainset-meta.json`; M001 evidence-similar.md:12.
- **Confidence**: high
- **Why it matters here**: "件数はストリームで数えた値" (ROADMAP M004 scope) requires a new counting pass or a full-stream build mode that records totals; a full build is ~89% Common Crawl, which shifts the 50/50 subset balance used in M003 — define should rule whether subsets stay balanced.

## Finding: Training data order is shard-local — ~31 consecutive batches come from one 1,000-row shard of adjacent stream rows

- **Claim**: `epoch_order` permutes shard order and samples within a shard, and `BatchItems` caches one shard at a time, so each epoch walks shards one after another. Shards are written in selection order, subset by subset, from a buffered shuffle with `buffer_size: 10000` over file order. Consecutive batches therefore share one subset and nearby source rows (e.g. neighbouring Wikipedia articles).
- **Source**: `training/loop.py:67-113`; `trainset/build.py:82`, `:157-165`; `configs/trainset.yaml` selection.
- **Confidence**: high (code); effect on training is inference
- **Why it matters here**: At 100k this was ~3 epochs; at full scale with <1 epoch, gradient batches are strongly correlated and subset-homogeneous. Options: interleave subsets when writing, mix several shards per buffer in the loader, or a larger write-side shuffle. Also `epoch_order` materializes two int64 arrays of the full epoch length in the main process (~1.8 GB at 110M samples).

## Finding: Training run length is frozen into resume identity; no epoch key, no validation, one checkpoint

- **Claim**: `train.steps` and `batch_size` are the only run-length keys; `TrainConfig.identity()` (everything except `runtime`) is compared on resume, so changing `steps` to extend a run fails as "checkpoint mismatch: config.train.steps". The cosine schedule depends on `cfg.steps`. There is no init-from-checkpoint, no periodic dev loss/eval, and only one `checkpoint.pt` (overwritten every `checkpoint_every`), no best/keep-N. Non-finite loss stops the run (exit 1) and resume restarts from the last checkpoint with identical data order, so a deterministic NaN recurs.
- **Source**: `training/config.py:44`, `:70-79`, `:129-133`; `training/loop.py:313-403`; `training/checkpoint.py:46-57`, `:111-140`.
- **Confidence**: high
- **Why it matters here**: Multi-day ROCm runs need the step budget fixed up front (or a schedule change), and the M004 report's "伸び" analysis needs either intermediate eval snapshots or kept checkpoints. Checkpoint/resume itself is proven (M003 SC3).

## Finding: The trainset's vocabulary and cost stats come from the built shards

- **Claim**: `meta.json` stores `charset` (all characters of readings, contexts and surfaces) and `cost_stats`; the model vocabulary is `Vocab.build(meta["charset"])` at train start and is saved in the checkpoint. The M003 report omitted the charset key only when copying meta.
- **Source**: `trainset/build.py:133-157`, `:191-193`; `training/loop.py:202-207`.
- **Confidence**: high
- **Why it matters here**: A full-data trainset gives a larger vocabulary, so full-data models are not weight-compatible with M003 checkpoints (embedding size); any parallel build must merge charset and exact integer cost sums deterministically.

## Finding: The current model exports to ONNX with dynamo and dynamic T/N; the attention helper is not a blocker

- **Claim**: A tensor-input wrapper (tokens/token_mask `[1,T]`, span_start/span_end `[N]`, surface ids/mask `[N,S]`, lid/rid/cost/is_unk `[N]`) around `LatticeScorer.encoder`, `candidate_encoder` and `node_mlp` exported with `torch.onnx.export(dynamo=True, dynamic_shapes=Dim T/N/S)` for causal (`auto`, `math`) and bidirectional; ORT CPU single-thread matched PyTorch within 6e-7 for four (T, N) sizes. `device.attention` folds the causal mask into a boolean mask and uses `sdpa_kernel(...)` for `math`; both traced. The `if t > self.num_positions: raise` guard became a T ≤ 97 constraint.
- **Source**: probe commands in Checks run; `model/encoder.py:72-83`; `device.py:76-108`; `model/scorer.py:137-147`.
- **Confidence**: high for exportability on the CPU torch build with random weights; not tested on trained weights or the rocm build (`auto` resolves to `math` only when `torch.version.hip`).
- **Why it matters here**: The M004 timing ONNX is feasible now; the M005 "dynamic N baked in" risk did not occur in this probe. `LatticeScorer.forward` itself takes a `ModelBatch` dataclass with `PackedBatch`, so a wrapper module is required either way. `onnx`/`onnxscript` must be added (not in lock).

## Finding: Spec §10.2 scorer interface differs from the model's actual input split

- **Claim**: Spec `scorer.onnx` takes `tokens [L]`, `read_offset`, `node_start`, `node_end`, `cand_vec [N,D]` plus separate `node_lid/rid/cost/unk`, with `cand_encoder.onnx` taking only surface ids and length. In code, `CandidateEncoder` itself embeds lid/rid and appends standardized cost and is_unk (its output is context-free, so the whole vector is precomputable), and the model gathers by token indices `span_start = reading_start + s`, `span_end = reading_start + e - 1`, not by reading positions.
- **Source**: `lattice_scorer_spec.md` §10.2; `model/candidate.py:183-205`; `model/features.py:111-116`.
- **Confidence**: high
- **Why it matters here**: For M004 latency, define/plan must decide what is timed — the full per-keystroke graph (reading encoder + node MLP with precomputed `cand_vec`) vs including the candidate encoder — and which input layout the timing graph uses, so M005 does not redo it. Latency of lattice build and DP (Python) is outside the ONNX timing by spec §10.1.

## Finding: Real lattice sizes for latency at L = 10/20/40

- **Claim**: Over the 5,000 eval lattices, median nodes/edges: L∈[10,20) 444.5 / 13,412 (max 1,017 nodes); L∈[20,30) 890 / 29,076; L∈[40,50) 1,592.5 / 56,771.5 (max 2,338 nodes); L∈[60,70) max 2,722 nodes. Eval readings are 2–60 chars (`reading_length` filter), so L=40 is well represented (322 rows in [40,50)), but the set has only ~5 rows ≥60.
- **Source**: eval-set lattice probe (Checks run); `evalsets/m002/meta.json` reading_length.
- **Confidence**: high
- **Why it matters here**: Latency inputs should use real lattices of length exactly 10/20/40 (or nearest), not synthetic N; the probe's synthetic N underestimates node counts at L=10/40. With 1,600 nodes at L=40 the ONNX node MLP is O(N) — single-thread p50 in the probe was in the low tens of ms at most.

## Finding: `crf.reference.marginals` first_segment table blows up on some lattices (341 s, 3.4M entries for one row)

- **Claim**: Over the first 400 eval records with neural-free scores (β=α=0.0009), `marginals` took 354.4 s in total: median 10.6 ms, but one record took 340,968 ms and produced 3,442,598 `first_segment` entries (median 68). The algorithm keeps a per-node dict keyed by the full concatenated surface of every boundary-free prefix, so a long stretch with no segmenter boundary enumerates surface combinations exponentially.
- **Source**: `crf/reference.py:285-341` (prefix table at 311-331); eval-set lattice probe.
- **Confidence**: high
- **Why it matters here**: §9 calibration/ECE and the θ detach table both need first-bunsetsu marginals for 5,000 rows × 3 modes. The reference function as written is unusable for that (one pathological row ≈ 6 min; total time unbounded). Plan needs a bounded formulation — e.g. marginal of the top-1 first-bunsetsu candidate only (score that one (end, surface) by constrained forward), or top-K first segments via k-best, or a cap with recorded truncation — and must keep the brute-force-tested reference as oracle. Node and boundary marginals in the same function are linear and cheap.

## Finding: Marginal-based metrics depend on the score scale; neural-free eval ranks at β=α=1.0

- **Claim**: Neural-free ranking uses `neural_free_scores(lattice, connection, 1.0, 1.0)` because rankings are scale-invariant; the module docstring states "Marginals do depend on the scale; they are not an M002 metric". The fitted scale is β=α=0.0009 in `configs/eval.yaml` (dev log-likelihood argmax). Model modes give fp32 node/edge arrays via `scores_from_arrays`.
- **Source**: `evaluation/__init__.py:26-35`, `:224-231`; `configs/eval.yaml` scale; `evaluation/compare.py:222-235`.
- **Confidence**: high
- **Why it matters here**: Calibration of the neural-free baseline must use the fitted 0.0009, not the ranking scale, and the report should say so; ECE for neural-free is then a property of the 1-D fit.

## Finding: No "gold first bunsetsu" exists yet; the 区切り gold side is fixed by neural-free scores

- **Claim**: Gold boundaries come from `best_gold_path(..., gold_scores=<neural-free>)` + `path_boundaries` with the Mozc segmenter, for every mode (M003 E6). Nothing computes the gold first bunsetsu or compares a predicted first segment `(end, surface)` with it.
- **Source**: `evaluation/__init__.py:280-303`; `evaluation/compare.py:266-281`; `crf/reference.py:96-112`.
- **Confidence**: high
- **Why it matters here**: Calibration "correct" needs a definition: predicted first segment == (first boundary, surface) of the neural-free-best gold path, or == any gold path's first segment (multiple gold paths exist). M003 decision point 4 (boundary precision drop for neural modes because the gold side is chosen by neural-free scores) applies directly: a neural model can be right on surface yet "wrong" on first segment under the first definition.

## Finding: Compare-mode constants are pinned by the M003 report test

- **Claim**: `tests/test_m003_report.py:23-24` imports `TABLE_HEADER`, `COMPARE_METADATA_KEYS`, `COMPARE_MODES`, `COMPARE_TABLE_HEADER` and checks the committed M003 report against them (same pattern for M002 with `METADATA_KEYS`/`TABLE_HEADER` and `crf.timing` constants).
- **Source**: `tests/test_m003_report.py:21-37`; `tests/test_m002_report.py:20-24`, `:151-152`.
- **Confidence**: high
- **Why it matters here**: Adding §9 columns/metadata by editing the existing constants breaks the shipped M002/M003 report tests (M003 LESSON-style trap). New metrics need new constants/a new mode or output file, leaving the old ones frozen.

## Finding: Compare runtime is dominated by Python N-best scoring, not inference

- **Claim**: Full compare on the RX 9070 took 306.7 s (`runtime_seconds`); the CPU smoke compare (untrained models) took ~720 s on 16 CPUs vs 94 s for M002 neural-free, attributed to N-best over flat untrained scores. Inference runs in the parent; packing and `score_record` (reference `nbest` top_n 10 + `best_gold_path`) run in spawn workers.
- **Source**: `reports/m003/compare.json` runtime_seconds; `.project/archive/003-small-scale-training/review/wave-2.cycle1.md:101`; `evaluation/compare.py:238-372`.
- **Confidence**: medium (no per-stage profile exists)
- **Why it matters here**: Adding marginals per mode (and a forced-empty-context variant that doubles model inference and scoring for 2 neural modes) multiplies the worker-side Python work; the project Verify runs a smoke compare, so Verify time grows too.

## Finding: 64% of eval rows already have no left context

- **Claim**: Of the 5,000 regenerated eval records, `left_context` is `None` for 3,220 and non-empty for 1,780 (0 empty strings); non-empty median length 10, p90 35, 205 longer than 32 (truncated to `ctx_max_len` 32). `model_item` maps `None` to `""`.
- **Source**: eval-set lattice probe; `evaluation/compare.py:194-205`.
- **Confidence**: high
- **Why it matters here**: A "left context forced empty" breakdown changes model inputs for only 1,780 rows; neural-free is context-free so its numbers are identical. The meaningful report is a split by has-context vs no-context plus forced-empty on the has-context rows. Code touched: `evaluation/compare.py` (`model_item`/`infer` gain a context override; `score_modes`/rows gain an axis or a mode), `evaluation/__init__.py` `ROW_KEYS`/`build_rows` (currently subset × {full, partial} only), new header/metadata constants (see pinned-constants finding). Training already has `empty_context: 0.1` augmentation, so models have seen empty contexts.

## Finding: Adding h_last to causal span features touches model, features, config, checkpoints, and the export interface

- **Claim**: Node features are `concat(h_s, h_e, h_e - h_s, cand)` with `h_e` = hidden at reading position e-1; in causal mode neither sees reading characters after e-1. An `h_last` feature (hidden at token `reading_start + reading_length - 1`) requires: `model/features.py` (a per-sample last-token index; `reading_start` and `packed.reading_length` already exist), `model/scorer.py:120-143` (`node_mlp` input `3d + cand` → `4d + cand`, gather `hidden[node_sample, last[node_sample]]`), `model/config.py` (new key). `ModelConfig.from_dict` rejects missing keys (`model/config.py:107-117`), so a new required key makes M003 `checkpoint.pt` unloadable by `load_checkpoint_model` and `eval-compare.yaml` unless the key defaults; `TrainConfig.identity` includes the model dict, so it also changes resume identity. The timing/M005 ONNX inputs gain a reading-end index (spec §10.2 has `read_offset` but no reading end).
- **Source**: `model/scorer.py:84-147`; `model/features.py:79-116`; `model/config.py:31-139`; `training/checkpoint.py:141-166`.
- **Confidence**: high (code paths); effect on accuracy unknown
- **Why it matters here**: With h_last every node score depends on the whole reading, so per-keystroke incremental reuse of node scores (charter: "設計上は阻害しない") is lost even for causal — encoder KV caching still works. In M003 causal and bidirectional were within 0.02 pt, so the gain is unproven; it would need its own training run (≈17 min at 100k on GPU).

## Finding: sweet-ime JSONL inputs are all present in the regenerated eval text

- **Claim**: Each regenerated record has `input` (dataset katakana, cut at the original-offset of `cut_reading`), `output` (cut), `left_context` (raw, `None` possible, not truncated), `full_input`, `full_output`, plus `subset`, `row_index`, `content_hash`, `kind`, `cut_reading`, `cut_output`; the normalized reading is recomputable via the normalizer. The text lives only in git-ignored `data/evalset/m002/eval.jsonl` and is regenerated by streaming (`evalset regenerate`).
- **Source**: `evalset/build.py:382-425`; eval-set probe key list.
- **Confidence**: high
- **Why it matters here**: Export needs no new data path, but the JSONL carries dataset text, so it must go under git-ignored `data/` (reports hold aggregates only — convention). Partial rows cut at a gold-path node boundary, so "partial" means word-boundary prefixes; the set contains only rows our lattice covers (coverage 62%), so a zenz bench on it is biased toward lattice-covered sentences — the JSONL/report should state that.

## Apparent intent

- The project is converging on a per-keystroke causal lattice scorer shipped as ONNX to sweet-ime; M004 turns M003's 100k proof into a data-scaling result plus the full §9 table — based on ROADMAP M004/M005 and M003 decision points 1, 2, 5.
- The causal direction is favoured for incremental computation (M003 decision point 2), which is in tension with the h_last idea (inference).
- Model size growth to the spec's 10–20M is expected alongside more data (M003 decision point 5; current 7.07M params).

## Open questions for define

- What data budget is "full" for M004: all covered rows (~75–110M samples est., ~4–6 days single-process build, ~1 TB shards, ~3–4 days per epoch), a cap (e.g. a few million), or a scaling sweep (200k/400k/…) first?
- Keep subsets balanced 50/50 or take natural proportions (llm-jp ≈ 89% of bytes)?
- Is a parallel/restartable trainset build in scope, and must shard bytes stay identical to the single-process output (E1 determinism)?
- Should the model be enlarged (d_model/layers) in M004, and is h_last for causal in scope, given it breaks M003 checkpoint compatibility and per-keystroke node-score reuse?
- First-bunsetsu "correct" definition for calibration/θ: match the neural-free-best gold path's first segment, or any gold path's?
- How to bound first-bunsetsu marginals (top-1 segment only, top-K, or capped) given the reference enumeration blows up?
- Latency scope: reading encoder + node MLP with precomputed cand_vec (spec §10.1/10.2) or including the candidate encoder; real eval lattices at L=10/20/40 vs synthetic?
- Left-context breakdown: report has-context vs no-context split, forced-empty on has-context rows, or both?
- Should eval/compare runtime be reduced (Verify length) before adding metrics?

## Blocked areas

- ROCm build: no GPU commands were run (sidecar used the cpu extra only); ONNX export on the rocm torch build and trained weights are unverified.
- Full-dataset row counts: not measured (would require streaming 36.5 GB).
- Per-stage profile of compare runtime: not measured.
