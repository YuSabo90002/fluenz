# Plan — fluenz M004 full-training-eval

<!-- Written by the planner role. Executed wave-by-wave by /gsd-path-build. -->

Project verify: `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv lock --check && uv run python -m lattice_scorer.dict.fetch && LATTICE_NETWORK_TESTS=1 uv run pytest && uv run python -m lattice_scorer.evalset regenerate --config=configs/evalset.yaml && uv run python -m lattice_scorer.evalset check --config=configs/evalset.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke.yaml && uv run python -m lattice_scorer.trainset check --config=configs/trainset-smoke.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml --stop-after-shards 1 && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml --workers 1 --out-dir data/trainset/smoke-parallel-serial && diff -r -x build-log.jsonl data/trainset/smoke-parallel data/trainset/smoke-parallel-serial && uv run python -m lattice_scorer.trainset check --config=configs/trainset-smoke-parallel.yaml && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal --stop-after-steps 2 && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal && uv run python train.py --config=configs/train-smoke-bidirectional.yaml --out-dir data/runs/smoke-bidirectional && uv run python train.py --config=configs/train-smoke-causal-hlast.yaml --out-dir data/runs/smoke-causal-hlast && uv run python eval.py --mode compare --config=configs/eval-compare-smoke.yaml --out-dir data/eval-compare-smoke && uv run python eval.py --mode full --config=configs/eval-full-smoke.yaml --out-dir data/eval-full-smoke && uv run python -m lattice_scorer.sweetime --config=configs/evalset.yaml --out=data/sweetime/m002-eval.jsonl && cd tests && LATTICE_COMPARE_JSON=$PWD/../data/eval-compare-smoke/compare.json LATTICE_FULL_JSON=$PWD/../data/eval-full-smoke/full.json LATTICE_SWEETIME_JSONL=$PWD/../data/sweetime/m002-eval.jsonl LATTICE_TRAIN_LOG=$PWD/../data/runs/smoke-causal/log.jsonl uv run pytest -rs test_eval_compare.py test_train.py test_eval_full.py test_sweetime.py'`
<!-- Runs from the repo root in a fresh sidecar worktree with nothing
     installed, CPU only and bounded (INTENT SC5, Constraints): the devShell
     provisions uv and the FHS loader; `uv sync --extra cpu` provisions
     CPython 3.12, CPU torch, and the default dependency groups (dev and the
     new onnx group, T006); the rocm extra is never synced here. The lock is
     checked unchanged, the pinned Mozc files are fetched, and the whole suite
     runs with network tests (including the M001-M003 report tests, T008's
     committed-artifact test, and the M004 report test). Then the CPU smoke
     chain: the M002 eval set is regenerated and checked; the M003 smoke
     training set is built and checked; the parallel smoke training set is
     built, stopped after one shard, resumed by the same command, rebuilt with
     one worker into a second directory, and compared byte for byte (E1, E2),
     then checked (`overlap: 0`); the M003 smoke causal model is trained with
     a stop at step 2 and resumed; the smoke bidirectional and the smoke
     causal+h_last models are trained; compare mode (frozen M003 output) and
     the new full-metrics mode score the fixed eval set; the sweet-ime JSONL is
     exported; the env-gated tests then check the compare output, the resumed
     training log, the full-metrics output (neural-free rows equal to M002),
     and the JSONL. The 2M/400k builds, the subset stream count, the GPU step
     timing, the four main trainings, and the full-metrics run on the trained
     models are not rerun here: T008 commits their outputs (aggregates, logs,
     configs, timings; no dataset text, shards, or checkpoints) and T008's
     artifact test and T009's report test check them. -->

## Config

- max_review_cycles: 3
- wave_budget: none
- review_panel: off
- finding_skeptics: off

## Wave 1 — risk burn-down

Goal: Burn down the three assumptions that could invalidate the plan before
the evaluator, the loader, and the long runs depend on them. (1) The
first-bunsetsu confidence (the probability that the Viterbi first segment,
end and surface, is correct) is computed without enumerating prefix
surfaces, equals `crf.reference.marginals` within 1e-6 on small lattices,
and stays under a fixed per-row time bound on every one of the 5,000 eval
rows (E3), with the gold first segment rule fixed (E4) (T001). (2) The
training-set build runs with N spawn workers, resumes after an interruption
by rerunning the same command, never uses a partially written shard, and
gives byte-identical shards and meta for any worker count (E1, E2); it can
stream a subset to its end, count each subset's rows by streaming, and its
measured throughput decides the 2M build's wall clock (T002). (3) The model
grows into spec §7.1's 10-20M parameters (DOCS-AUDIT #14) with an optional,
default-off `h_last` feature for which M003 checkpoints still load, and the
step-time tool splits a step into its CPU side (shard read, feature
building) and its device side (forward, CRF, backward, optimizer) (T003).
The RX 9070 step time of the enlarged model is measured first thing in T008,
because INTENT Constraints confine ROCm work to the main-training task (this
overrides SYNTHESIS "For the planner", which named it a wave-1 blocker; see
Dependency notes). If the bounded confidence cannot match the reference, the
calibration/θ outputs go back to the user before wave 2 dispatch; if the
parallel build is not deterministic across worker counts, the build stays
single-process and T008's 2M build time is re-estimated from T002's
throughput record. T001, T002, and T003 share no file and run in parallel.
The parallel build is concurrency work, so this wave is full.
Review depth: full

## Wave 2 — walking skeleton

Goal: The whole M004 chain runs on CPU at smoke scale. The training loader
mixes several shards per epoch window so batches are not one subset's
neighbouring rows, keeps its epoch order memory bounded, keeps evaluation
snapshots, and logs the parameter count; a tiny causal+h_last model trains
on the parallel smoke set with stop and resume (T004). A timing ONNX of the
reading encoder plus node MLP (candidate vectors precomputed) is exported
with dynamo, matches PyTorch within 1e-4, and is timed with onnxruntime on
one CPU thread on real eval lattices nearest reading length 10/20/40, with
`onnx`/`onnxscript` added as a default dependency group (T006). The
sweet-ime JSONL is exported from the regenerated eval text, byte-identical
on rebuild (T007). `eval.py --mode full` puts it together: neural-free and
every configured model with top-1/top-N, CER, 区切り, coverage, ECE and the
10-bin reliability table, the θ detach table, the left-context breakdown,
the boundary-drop breakdown, and latency, in `full.json`/`full.md`, with the
neural-free row equal to M002 (T005). Layers: T004, T006, T007 in parallel,
then T005. Evaluation and the loader use spawn worker processes
(concurrency), so this wave is full.
Review depth: full

## Wave 3 — main runs and report

Goal: In the rocm environment, measure the enlarged model's step time on
the RX 9070 with the CPU/GPU split, fix the common step budget up front,
stream-count both subsets to their end, build the 2M and 400k training sets
with the parallel builder and check them (`overlap: 0`), train 2M causal,
2M bidirectional, 400k causal, and 400k causal+h_last to their configured
steps (resuming from checkpoints after any crash), run the full-metrics
evaluation on all four models, and commit only aggregates, logs, configs,
and timings (T008). Then write the M004 report with the full-metric
comparison, the scaling curve (M003 100k, 400k, 2M), the h_last result, the
left-context and boundary-drop breakdowns, the step-time split and the
full-scale time estimate, and the decision points including θ candidates
and the `latin_read_as_kana` filter (T009). T009 depends on T008. Long ROCm
runs and checkpoint resume make this wave full.
Review depth: full

## Surface contract

### train.py 本学習 — T004

Criteria: SC3
Entry: from the repo root, `nix develop -c sh -c 'cd lattice_scorer && uv run python train.py --config configs/train-smoke-causal-hlast.yaml --out-dir data/runs/smoke-causal-hlast'` after `uv sync --extra cpu`, `uv run python -m lattice_scorer.dict.fetch`, and `uv run python -m lattice_scorer.trainset build --config configs/trainset-smoke-parallel.yaml`; the main runs (T008, rocm env) use `--config configs/train-m004-2m-causal.yaml --out-dir data/runs/m004-2m-causal`, `configs/train-m004-2m-bidirectional.yaml` → `data/runs/m004-2m-bidirectional`, `configs/train-m004-400k-causal.yaml` → `data/runs/m004-400k-causal`, `configs/train-m004-400k-causal-hlast.yaml` → `data/runs/m004-400k-causal-hlast`.
States: empty — no checkpoint in the out dir: training starts at step 0 and the log's `start` record has `resumed_from_step: null`; loading — stderr progress (trainset opened with its sample count and parameter count, step/loss every `runtime.log_every` steps, checkpoint and snapshot writes); error — a missing trainset directory, a bad or unknown config key (including the new `train.mix_shards`, `runtime.snapshot_every`, `model.h_last`), or a checkpoint whose config/Mozc SHA/dataset revision/subsets differ exits 2 with `error: ...` naming the path, key, or mismatched item, and a run failure (for example a non-finite loss) exits 1; success — exit 0 with `config.yaml`, `log.jsonl` ending in a `done` record at `train.steps`, `checkpoint.pt`, and `snapshot-<step>.pt` files every `runtime.snapshot_every` steps; already complete — exit 0 with an `already_complete` record and no new `step` records.
Walkthrough:
1. In a fresh checkout of the reviewed commit, run from the repo root `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && uv run python -m lattice_scorer.trainset build --config configs/trainset-smoke-parallel.yaml && uv run python -m lattice_scorer.trainset check --config configs/trainset-smoke-parallel.yaml'`; confirm `overlap: 0` and exit 0, and that `data/trainset/smoke-parallel/meta.json` lists per-subset `streamed`, `selected`, and `dropped` reasons.
2. Run the Entry command with `--stop-after-steps 2`; confirm exit 0, a `stopped` record at step 2 in `data/runs/smoke-causal-hlast/log.jsonl`, and `checkpoint.pt`.
3. Run the Entry command again unchanged; confirm a new `start` record with `resumed_from_step: 2`, `step` records continuing from step 3, a `done` record at `train.steps`, and at least one `snapshot-<step>.pt` in the out dir. Confirm the first `start` record carries `seed`, the whole `config` (with `model.h_last: true` and `train.mix_shards`), `mozc_commit`, `dataset_revision`, `subsets` with per-subset counts, `total_samples`, `num_parameters`, and `device`.
4. Run the Entry command a third time; confirm exit 0 with an `already_complete` record.
5. Copy the config, change `model.d_model`, rerun with the same out dir; confirm exit 2 naming `config.model.d_model`. Add an unknown key `train.bogus`; confirm exit 2 naming it.
6. Open the committed main-run artifacts (T008): `lattice_scorer/reports/m004/runs/{2m-causal,2m-bidirectional,400k-causal,400k-causal-hlast}/log.jsonl` each start with a `start` record carrying seed, config, `mozc_commit` 40437a0731f6b358a5478b74f346e8c121c37342, `dataset_revision` 7d9c9ea36347b638a627c1d264da48ebc7eb38aa, `subsets` (1,000,000 per subset for 2m, 200,000 for 400k), `num_parameters` between 10,000,000 and 20,000,000, and a `cuda` device, and end with `done` at the `train.steps` of the matching `lattice_scorer/configs/train-m004-*.yaml`; each `config.yaml` beside the log equals that config file byte for byte; `lattice_scorer/reports/m004/trainset-2m-check.txt` and `trainset-400k-check.txt` end with `overlap: 0`; `lattice_scorer/reports/m004/subset-counts.json` gives the streamed row count of both subsets; `lattice_scorer/reports/m004/trainset-2m-build-log.jsonl` shows the worker count and any resume.

### eval.py 全指標レポート — T005

Criteria: SC1
Entry: from the repo root, `nix develop -c sh -c 'cd lattice_scorer && uv run python eval.py --mode full --config configs/eval-full-smoke.yaml --out-dir data/eval-full-smoke'` after the train.py walkthrough above plus the M003 smoke trainings (`uv run python -m lattice_scorer.trainset build --config configs/trainset-smoke.yaml`, `uv run python train.py --config configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal`, `uv run python train.py --config configs/train-smoke-bidirectional.yaml --out-dir data/runs/smoke-bidirectional`) and `uv run python -m lattice_scorer.evalset regenerate --config configs/evalset.yaml`; the main run (T008) uses `--config configs/eval-full.yaml --out-dir data/eval-full`.
States: empty — a cell (mode × subset × input, a context group, a reliability bin, or a θ) with 0 rows prints count 0 and `n/a`, exit 0; loading — stderr progress per stage (Mozc load, model inference per mode including the forced-empty-context pass, scoring workers, ONNX export and latency per model and length); error — a missing checkpoint, missing regenerated eval text, missing Mozc files, or a bad config key exits 2 with `error: ...` naming it; an ONNX parity failure (> 1e-4) or a run failure exits 1; an unknown `--mode` exits 2; success — exit 0 with `full.json` and `full.md` holding the main table (mode × subset × input with top1, topN, cer, boundary P/R/F1, coverage, ece), the reliability tables, the θ table, the left-context table, the boundary-drop table, the latency table, and the metadata list; `eval.md` and `compare.md` are not written by this mode.
Walkthrough:
1. Run the Entry command; confirm exit 0 and that `data/eval-full-smoke/full.md` exists beside `full.json` and that no `compare.md`/`eval.md` was written there.
2. In `full.md`, confirm the neural-free rows' top1, topN, cer, boundary_precision, boundary_recall, boundary_f1, and coverage equal, cell for cell, the `## ベースライン評価` table of `lattice_scorer/reports/M002-baseline.md`, and that rows exist for neural-free, causal, bidirectional, and causal-hlast over both subsets × full/partial plus `all`.
3. Confirm the reliability table has 10 bins `[0.0, 0.1)` … `[0.9, 1.0]` per mode and cell with `n/a` in empty bins, an ECE per cell, and that the metadata states the neural-free confidence scale 0.0009 (ranking scale 1.0); confirm the θ table lists 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99 with detached share and error share per mode.
4. Confirm the left-context table has, per mode, `has_context`, `no_context`, and `has_context_forced_empty` rows whose counts are 1,780, 3,220, and 1,780 with the neural-free forced-empty values equal to its `has_context` values; confirm the boundary-drop table splits rows with one gold path vs several and counts shifted-boundary rows; confirm the latency table gives p50/p95 ms at target lengths 10, 20, 40 per model with the actual reading length, node count, and parity diff ≤ 1e-4, and metadata `intra_op_num_threads: 1`.
5. Rerun `uv run python eval.py --mode compare --config configs/eval-compare-smoke.yaml --out-dir data/eval-compare-smoke` and `uv run python eval.py --mode neural-free --out-dir data/eval`; confirm both outputs keep their M003/M002 layout (frozen modes).
6. Move `data/runs/smoke-causal-hlast/checkpoint.pt` away, rerun the Entry command, confirm exit 2 naming it, and move it back.
7. Open the committed main-run output `lattice_scorer/reports/m004/full.md` (T008, produced by the Entry command with `configs/eval-full.yaml`): the same checks as steps 2-4 hold for neural-free, causal, bidirectional, causal-400k, and causal-hlast-400k.

### sweet-ime 用評価セット JSONL — T007

Criteria: SC2
Entry: from the repo root, `nix develop -c sh -c 'cd lattice_scorer && uv run python -m lattice_scorer.sweetime --config configs/evalset.yaml --out data/sweetime/m002-eval.jsonl'` after `uv sync --extra cpu` and `uv run python -m lattice_scorer.evalset regenerate --config configs/evalset.yaml`.
States: empty — not applicable (the fixed eval set always has 5,000 rows; a text file with 0 rows fails the manifest check); loading — stderr lines for reading the text, checking it against the manifest, and writing; error — a missing or manifest-mismatched regenerated text, a missing normalization table, or a bad config exits 2 with `error: ...` naming it; an `--out` path outside the git-ignored `data/` tree exits 2; success — exit 0 with the JSONL (one UTF-8 object per line, keys `left_context`, `input`, `output`, `reading` in that order) and a sibling `m002-eval.meta.json` (row count, manifest sha256, key order, JSONL sha256, and a description stating that the set holds only lattice-covered sentences, coverage 62%, so a zenz bench on it is biased).
Walkthrough:
1. Run the Entry command; confirm exit 0, 5,000 lines, and that line i's subset/row order matches line i of `lattice_scorer/evalsets/m002/manifest.tsv`.
2. Inspect a row without left context and confirm `"left_context": ""`; inspect a partial row and confirm `input` is the dataset katakana cut at the partial position and `reading` its normalized reading; confirm every line's keys are exactly `left_context`, `input`, `output`, `reading` in that order.
3. Copy the file, rerun the Entry command, and confirm `cmp` reports the two files identical.
4. Run `git ls-files lattice_scorer | grep '\.jsonl$'` at the reviewed commit and confirm only `log.jsonl`-named run logs under `lattice_scorer/reports/` appear (no eval-set text).
5. Move `data/evalset/m002/eval.jsonl` away, rerun, confirm exit 2 naming it, and move it back.

## Intent coverage

| Criterion | Task | Acceptance |
|-----------|------|------------|
| SC1 | T001 | AC1 |
| SC1 | T005 | AC1 |
| SC1 | T006 | AC1 |
| SC1 | T008 | AC3 |
| SC2 | T007 | AC1 |
| SC3 | T002 | AC1 |
| SC3 | T004 | AC1 |
| SC3 | T008 | AC1 |
| SC4 | T009 | AC1 |
| SC5 | T009 | AC2 |

## Held-out checks

| Edge | Task | Test |
|------|------|------|
| E1 | T002 | lattice_scorer/tests/test_trainset_parallel.py::test_e1_parallel_equals_single_process |
| E2 | T002 | lattice_scorer/tests/test_trainset_parallel.py::test_e2_resume_equals_uninterrupted |
| E3 | T001 | lattice_scorer/tests/test_firstseg.py::test_e3_confidence_matches_reference_without_enumeration |
| E4 | T001 | lattice_scorer/tests/test_firstseg.py::test_e4_gold_and_predicted_first_segment |
| E5 | T005 | lattice_scorer/tests/test_eval_full.py::test_e5_single_segment_and_empty_cells |
| E6 | T005 | lattice_scorer/tests/test_eval_full.py::test_e6_bins_ece_and_theta |
| E7 | T005 | lattice_scorer/tests/test_eval_full.py::test_e7_neural_free_confidence_scale |
| E8 | T006 | lattice_scorer/tests/test_latency.py::test_e8_timing_onnx_parity_and_cases |
| E9 | T005 | lattice_scorer/tests/test_eval_full.py::test_e9_forced_empty_context_rows |
| E10 | T007 | lattice_scorer/tests/test_sweetime.py::test_e10_jsonl_fields_and_key_order |

E11 is a `criterion SC2` edge: T007 AC1 and its Verify (`cmp` of two
exports) cover it. Judgment prohibitions: N2 is in the Approach of T001,
T005, and T006 (prediction and confidence see only lattice, model scores,
left context, and reading); N5 is in T009's Approach (and the JSONL
description in T007 states the coverage bias). N1 and N4 are covered by
the absence checks in T007's and T008's Verify and by T002's check
(`overlap: 0`); N3 by T005 AC1 and T008 AC3 (neural-free row equal to M002).

## Docs audit queue

- DOCS-AUDIT row 7 (§9 metrics: calibration/ECE, threshold detach, latency;
  fix-code) is absorbed by T005 (with T001 and T006); the orchestrator sets
  that User rulings row's Planned field to `T005` when this plan is approved.
- Row 14 (§7.1 10-20M parameters; fix-code) is absorbed by T003 (model size
  in the M004 run configs; T008 logs the trained parameter count); set
  Planned to `T003`.
- Rows 1 and 8 (export.py, testvectors, formal ONNX) stay `planned: no` for
  M005; the timing ONNX of T006 is not the formal artifact.

## Dependency notes

- Wave 1: T001, T002, T003 share no file and exchange no symbol; they run in
  parallel.
- T004 → T003: T004 edits the four `configs/train-m004-*.yaml` T003 creates
  (files overlap) and adds `model.h_last: true` training through
  `ModelConfig.h_last` / `ModelBatch.reading_last`; it must also pass T003's
  Verify to land.
- T004 → T002: `configs/train-smoke-causal-hlast.yaml` trains on
  `data/trainset/smoke-parallel`, built by T002's
  `configs/trainset-smoke-parallel.yaml`; T004's Verify runs that build.
- T006 → T003: the timing graph calls `LatticeScorer.score_nodes` and reads
  `ModelConfig.h_last` (Interface contract), so the h_last variant exports
  with its reading-end index input.
- T007 has no dependency: it reads the regenerated M002 eval text and the
  normalizer, both shipped in M002.
- T005 → T001: `first_segment`, `first_segment_probability`,
  `gold_first_segment` from `lattice_scorer.crf.firstseg`.
- T005 → T006: `pick_cases`, `measure_latency`, `LatencyCase`,
  `LatencyError` from `lattice_scorer.evaluation.latency`.
- T005 → T004: `configs/eval-full-smoke.yaml` names
  `data/runs/smoke-causal-hlast/checkpoint.pt`, produced by T004's
  `configs/train-smoke-causal-hlast.yaml`; T005's Verify runs it.
  T005 → T003 transitively (loading h_last checkpoints).
- T008 → T002: the `count`/`build`/`check` subcommands and
  `configs/trainset-m004-2m.yaml` / `trainset-m004-400k.yaml`.
  T008 → T003: the steptime breakdown keys (`STEPTIME_BREAKDOWN_KEYS`) and
  the run configs. T008 → T004: edits `train.steps` in the four run configs
  (files overlap with T003 and T004, so it must pass both Verifys) and the
  `num_parameters` log field. T008 → T005: `eval.py --mode full` with
  `configs/eval-full.yaml` writes the committed `full.json`/`full.md`.
- T009 → T008: the report copies the committed `lattice_scorer/reports/m004/`
  artifacts. T009 → T001, T002, T003: it cites their committed timings
  (`lattice_scorer/reports/m004/firstseg-timing.json`,
  `lattice_scorer/reports/m004/trainset-throughput.json`,
  `lattice_scorer/reports/m004/steptime-cpu.json`). T009 → T005: its test imports the full-mode table header and
  metadata constants from `lattice_scorer.evaluation.full`.
- Conflict surfaced (not averaged): SYNTHESIS "For the planner" lists the
  RX 9070 step time of the enlarged model as a wave-1 blocker, while INTENT
  Constraints say ROCm work belongs only to the main-training task. INTENT
  ranks higher, so wave 1 measures the enlarged model on CPU with the new
  CPU/device split (T003), and the RX 9070 measurement is T008's first step,
  before it fixes `train.steps`; T008 stops with `NEEDS-ORCHESTRATOR` when the
  measured time does not fit the budget rule in its Approach.
- Must not break: T005 is the only task that edits
  `evaluation/__init__.py` (adds the `full` mode dispatch); its Verify runs
  `test_eval_cli.py`, `test_eval_compare.py`, `test_m002_report.py`, and
  `test_m003_report.py`. T003 edits the model package; its Verify runs
  `test_model.py`, `test_train.py`, `test_eval_compare.py`, and
  `test_steptime.py` (the committed M003 step-time artifacts). T002 edits the
  trainset package; its Verify runs `test_trainset.py` and `test_evalset.py`.
  T006 edits the lock; its Verify runs `uv lock --check`, `test_lock.py`, and
  `test_env.py`.
