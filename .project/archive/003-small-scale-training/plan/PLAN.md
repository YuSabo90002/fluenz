# Plan — fluenz M003 small-scale-training

<!-- Written by the planner role. Executed wave-by-wave by /gsd-path-build. -->

Project verify: `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && LATTICE_NETWORK_TESTS=1 uv run pytest && uv run python -m lattice_scorer.evalset regenerate --config=configs/evalset.yaml && uv run python -m lattice_scorer.evalset check --config=configs/evalset.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke.yaml && uv run python -m lattice_scorer.trainset check --config=configs/trainset-smoke.yaml && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal --stop-after-steps 2 && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal && uv run python train.py --config=configs/train-smoke-bidirectional.yaml --out-dir data/runs/smoke-bidirectional && uv run python eval.py --mode compare --config=configs/eval-compare-smoke.yaml --out-dir data/eval-compare-smoke && LATTICE_COMPARE_JSON=$PWD/data/eval-compare-smoke/compare.json LATTICE_TRAIN_LOG=$PWD/data/runs/smoke-causal/log.jsonl uv run pytest -rs tests/test_eval_compare.py tests/test_train.py'`
<!-- Runs from the repo root in a fresh sidecar worktree with nothing
     installed, CPU only and bounded: the devShell provisions uv and the FHS
     loader, uv provisions CPython 3.12 and CPU torch (cpu extra; the rocm
     extra is never synced here), the fetch script downloads the pinned Mozc
     files, the full suite runs with network tests (including the M001/M002
     report tests and the M003 report test, which checks the committed
     full-run artifacts under lattice_scorer/reports/m003/ against the report
     and the M002 baseline), the M002 eval set is regenerated and checked, a
     small training set is built from the training partition and checked
     (`overlap: 0`), a tiny causal model is trained, stopped at step 2, and
     resumed by the same command, a tiny bidirectional model is trained, and
     eval.py compare mode scores the fixed eval set with the neural-free row
     equal to M002; the env-gated tests then check the compare output and the
     resumed training log. The full 100k data build, the full trainings, and
     the GPU measurement are not rerun here: T007/T008 commit their outputs
     (no dataset text, shards, or checkpoints) and the report test checks
     them. -->

## Config

- max_review_cycles: 3
- wave_budget: none
- review_panel: off
- finding_skeptics: off

## Wave 1 — risk burn-down

Goal: Prove the two plan-invalidating assumptions before any model code
depends on them. (1) The rocm extra locks in the shape that locked in M001
T001 (ROCm SDK packages as direct rocm-extra deps on the rocm7.14 index,
device pack gfx1201 only; all device packs as the recorded fallback) with a
real `uv lock`, the cpu path and its tests stay unchanged, ROCm torch
imports inside the devShell with `libdrm` added to the FHS env, and a probe
records whether the RX 9070 is usable with the iGPU hidden, MATH vs fused
SDPA, bf16 autocast, and one toy training step; the shared attention helper
and device resolver exist (T001). (2) The batched CRF runs on any device
with brute-force parity, a per-sample packed array format plus a vectorized
collate reproduces `pack_lattices`/`pack_gold` exactly with the per-edge
connection-cost tensor that learnable α needs, and a timing command on real
Mozc lattices measures packing vs vectorized collate vs the CRF
forward/backward and the stored bytes per sample (T002). If the rocm extra
cannot lock even with the fallback, or ROCm torch cannot run on the RX 9070,
M003 continues on CPU (INTENT User rulings item 8) and T007/T008 record the
reason. If the vectorized collate is not clearly faster than
`pack_lattices` + `pack_gold`, or the projected shard size for 100,000
samples is impractical on the host disk, the shard format (settled:
stored packing arrays and per-edge costs) goes back to the user before
wave 2 dispatch.
Review depth: full

## Wave 2 — walking skeleton

Goal: The whole M003 chain runs on CPU at tiny scale. The training-data
pipeline selects covered training-partition rows (`is_train_row` on the
original row), applies left-context truncation and the 20%/10%/30%
augmentations at inner gold-path node boundaries, writes deterministic
shards, and its check reports `overlap: 0` (T003); the model package
(vocabulary, featurization, causal/bidirectional reading encoder, independent
candidate encoder, span node MLP, learnable-α edge score) runs on packed
batches (T004); train.py trains from shards with the fp32/bf16 split,
atomic checkpoints, exact resume, and the SC1 log fields (T005); eval.py
compare mode scores neural-free, causal, and bidirectional on the frozen M002
eval set in one table with the neural-free row equal to M002 and the full
offline suite plus the smoke chain passing on CPU (T006). Layers: T003 and
T004 in parallel, then T005, then T006. This wave writes checkpoints with a
temp file + rename (concurrency), so it stays full.
Review depth: full

## Wave 3 — measurement, full runs, gate, and report

Goal: Measure a real training step (data loader with packing, encoder, CRF,
backward, optimizer) on CPU and on the RX 9070 when usable, and record the
ROCm probe and GPU checks (T007). Then build the ~100,000-sentence training
set, train causal and bidirectional models to their configured steps on the
device T007 shows usable, run the comparison, revise model/features inside
M003 until both neural models exceed the neural-free top-1 (64.16%), commit
the run artifacts (no dataset text, shards, or checkpoints) and the M003
report, and fix DOCS-AUDIT #13 in the spec (T008). T008 depends on T007.
Review depth: full

## Surface contract

### train.py CLI と学習ログ — T005

Criteria: SC1, SC3
Entry: from the repo root, `nix develop -c sh -c 'cd lattice_scorer && uv run python train.py --config configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal'` after `uv sync --extra cpu`, `uv run python -m lattice_scorer.dict.fetch`, and `uv run python -m lattice_scorer.trainset build --config configs/trainset-smoke.yaml`; the full runs use `--config configs/train-causal.yaml --out-dir data/runs/m003-causal` and `--config configs/train-bidirectional.yaml --out-dir data/runs/m003-bidirectional`.
States: empty — no checkpoint in the out dir: training starts at step 0 and the log's start record has `resumed_from_step: null`; loading — progress lines on stderr (trainset opened with its sample count, step/loss every `runtime.log_every` steps, checkpoint writes); error — a missing trainset directory, a bad config key, or a checkpoint whose config/Mozc SHA/dataset revision/subsets differ exits 2 with `error: ...` naming the path, key, or mismatched item, and a run failure exits 1; success — exit 0 with `config.yaml` (copy of the config), `log.jsonl` ending in a `done` record at the configured step count, and `checkpoint.pt`; already complete — exit 0 with an `already_complete` record and no new `step` records.
Walkthrough:
1. In a fresh checkout of the reviewed commit, run from the repo root `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && uv run python -m lattice_scorer.trainset build --config configs/trainset-smoke.yaml && uv run python -m lattice_scorer.trainset check --config configs/trainset-smoke.yaml'`; confirm the check prints `overlap: 0` and exits 0.
2. Run the Entry command with `--stop-after-steps 2`; confirm exit 0, a `stopped` record at step 2 in `data/runs/smoke-causal/log.jsonl`, and `checkpoint.pt` in that directory.
3. Run the Entry command again unchanged; confirm the new `start` record has `resumed_from_step: 2`, then `step` records continue from step 3, and a `done` record at `train.steps` of the smoke config.
4. Run the Entry command a third time; confirm exit 0, an `already_complete` record, and no new `step` records.
5. Copy the smoke config, change `model.d_model`, and run it with the same out dir; confirm exit 2 and an `error:` line naming `config.model.d_model`. Point a copy at a missing trainset directory; confirm exit 2 naming the path.
6. Open the committed full-run logs `lattice_scorer/reports/m003/causal/log.jsonl` and `lattice_scorer/reports/m003/bidirectional/log.jsonl` (T008): the first `start` record carries `seed`, the whole `config`, `mozc_commit` 40437a0731f6b358a5478b74f346e8c121c37342, `dataset_revision` 7d9c9ea36347b638a627c1d264da48ebc7eb38aa, `subsets` with 50,000 per subset, `total_samples`, and `device`; the last record is `done` at `train.steps` of `lattice_scorer/configs/train-causal.yaml` / `lattice_scorer/configs/train-bidirectional.yaml`; the copied `config.yaml` beside each log equals that config file; `lattice_scorer/reports/m003/trainset-check.txt` reads `overlap: 0`.

### eval.py によるベースライン対ニューラル比較レポート — T006

Criteria: SC2
Entry: from the repo root, `nix develop -c sh -c 'cd lattice_scorer && uv run python eval.py --mode compare --config configs/eval-compare.yaml --out-dir data/eval-compare'` with the full-run checkpoints in data/runs/m003-causal and data/runs/m003-bidirectional; at smoke scale `--config configs/eval-compare-smoke.yaml --out-dir data/eval-compare-smoke` after the train.py walkthrough above.
States: empty — a mode × subset × input cell with 0 samples prints count 0 and `n/a` metrics as in M002, exit 0; loading — per-mode progress lines on stderr (Mozc load, model inference batches, N-best scoring); error — a missing checkpoint, a missing regenerated eval-set text file, missing Mozc files, or a bad config key exits 2 with `error: ...` naming it, and an unknown `--mode` exits 2; success — exit 0 with `compare.md` and `compare.json`: the 15-row table (neural-free, causal, bidirectional × the five M002 rows), the metadata list, and `gate: pass` or `gate: fail`.
Walkthrough:
1. After the train.py walkthrough, run `nix develop -c sh -c 'cd lattice_scorer && uv run python -m lattice_scorer.evalset regenerate --config configs/evalset.yaml && uv run python eval.py --mode compare --config configs/eval-compare-smoke.yaml --out-dir data/eval-compare-smoke'`; confirm exit 0.
2. Open `lattice_scorer/data/eval-compare-smoke/compare.md`; confirm the header `| mode | subset | input | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 | coverage |`, 15 rows in mode order neural-free, causal, bidirectional, and that the five neural-free rows equal, cell for cell, the rows of the `## ベースライン評価` table in `lattice_scorer/reports/M002-baseline.md`; confirm the metadata `evalset_manifest_sha256` 6105b4513bb35f8ed5ebd460685437fd4e79bf57f126136686824b7124a1af48, `top_n: 10`, and the `gate` line.
3. Run `uv run python eval.py --mode neural-free --out-dir data/eval` and confirm `eval.md` still equals the M002 table and metadata layout (frozen mode).
4. Move `checkpoint.pt` out of data/runs/smoke-bidirectional, rerun step 1's eval command, confirm exit 2 naming the missing checkpoint, and move it back.
5. Open the committed full-run comparison `lattice_scorer/reports/m003/compare.md` (T008, produced by this command with `configs/eval-compare.yaml`): the neural-free rows equal M002, the causal and bidirectional `all` top1 are both above 64.16%, and `gate: pass`; confirm the table in `lattice_scorer/reports/M003-training.md` matches it. When the reviewer has the full-run checkpoints, rerun the Entry command and compare the output with the committed file.

## Intent coverage

| Criterion | Task | Acceptance |
|-----------|------|------------|
| SC1 | T003 | AC1 |
| SC1 | T005 | AC1 |
| SC1 | T008 | AC1 |
| SC2 | T006 | AC1 |
| SC2 | T008 | AC2 |
| SC3 | T005 | AC2 |
| SC4 | T006 | AC2 |
| SC5 | T008 | AC3 |

## Held-out checks

| Edge | Task | Test |
|------|------|------|
| E1 | T003 | lattice_scorer/tests/test_trainset.py::test_e1_rebuild_is_byte_identical |
| E2 | T003 | lattice_scorer/tests/test_trainset.py::test_e2_augmentation_cuts_at_inner_gold_boundaries |
| E3 | T003 | lattice_scorer/tests/test_trainset.py::test_e3_empty_and_truncated_left_context |
| E4 | T005 | lattice_scorer/tests/test_train.py::test_e4_vocab_from_training_chars_saved_with_checkpoint |
| E5 | T005 | lattice_scorer/tests/test_train.py::test_e5_bf16_autocast_loss_matches_fp32 |
| E6 | T006 | lattice_scorer/tests/test_eval_compare.py::test_e6_gold_boundaries_use_neural_free_scores |
| E8 | T006 | lattice_scorer/tests/test_eval_compare.py::test_e8_neural_input_truncates_left_context_without_augmentation |
| E9 | T005 | lattice_scorer/tests/test_train.py::test_e9_resume_matches_uninterrupted |
| E10 | T005 | lattice_scorer/tests/test_train.py::test_e10_checkpoint_write_is_atomic |
| E11 | T005 | lattice_scorer/tests/test_train.py::test_e11_fresh_complete_and_mismatch |

E7 is a `criterion SC2` edge: T006 AC1 (neural-free row equal to M002 in
compare mode) and T008 AC2 (committed comparison) cover it. E5's GPU half
runs only where a GPU is usable: T007 runs that test in the rocm env and
commits the result. Judgment prohibitions: N2 is in T006's Approach; N4 in
T003's, T005's, and T008's Approach (T008 Verify also checks the tracked
files); N7 in T008's Approach.

## Docs audit queue

- DOCS-AUDIT row 12 (§6.3/§6.4 augmentation, fix-code) is absorbed by T003;
  the orchestrator sets that row's Planned field to `T003` when this plan is
  approved.
- Row 4 (§6 pipeline incl. §6.5 shard storage) is completed by T003; set
  Planned to `T003`.
- Row 5 (model and training loop) is completed by T004 and T005; set Planned
  to `T005`.
- Row 13 (spec "Mozc 相当" wording, fix-doc) is absorbed by T008; set Planned
  to `T008`.
- Row 1 (spec §4 layout) gains `model/` (T004) and `train.py` (T005) but keeps
  `export.py` and `testvectors/` for M005, so it stays `planned: no`. Rows 2,
  3, 7, 8, 9 are not M003 scope and stay queued.

## Dependency notes

- T002 and T001 are independent (no shared file, no consumed symbol), so
  wave 1 runs them in parallel.
- T003 → T002: shards store `PackedLattice.to_arrays()` from `pack_sample`
  (Interface contract), and the trainset reader rebuilds them with
  `PackedLattice.from_arrays`.
- T004 → T001: the reading encoder calls `lattice_scorer.device.attention`
  with the configured `attention_backend`.
- T004 → T002: `ModelBatch.packed` is a `PackedBatch` from `collate`, and the
  edge score multiplies `PackedBatch.edge_conn_cost`; tests build inputs with
  `pack_sample`.
- T003 and T004 share no file and exchange no symbol (T004 takes the charset
  string and cost statistics as plain values), so they form wave 2's first
  layer in parallel.
- T005 → T003: reads shards through `open_trainset`, builds test trainsets
  with `write_trainset`, and reads the `meta.json` keys (`charset`,
  `cost_stats`, `num_pos_ids`, `subsets`, `mozc_commit`, `dataset_revision`,
  `ctx_max_len`); its Verify runs the trainset build CLI on
  `lattice_scorer/configs/trainset-smoke.yaml`.
- T005 → T004: builds `Vocab`, `ModelConfig`, `LatticeScorer`, `ModelItem`,
  `build_batch`, `ModelBatch.to`.
- T005 → T001: `resolve_device`, `configure_rocm_env`.
- T005 → T002: `crf_loss` on `ModelBatch.packed`.
- T006 → T005: loads models with `load_checkpoint_model`; its tests create
  checkpoints through `lattice_scorer.training.main`, and its Verify runs the
  smoke train configs. T006 → T004: `ModelItem`, `build_batch`. T006 → T003:
  `write_trainset` in tests and the trainset CLI in Verify. T006 → T002:
  `pack_sample(lattice, connection)` without gold (N2). T006 → T001:
  `resolve_device`.
- T007 → T005: `load_train_config`, `Trainer.batches`, `Trainer.train_step`.
  T007 → T003: the smoke trainset CLI provides real lattices for the timing.
  T007 → T001: the probe CLI runs in the rocm env.
- T008 → T007: the report copies `lattice_scorer/reports/m003/steptime-cpu.json`
  and (when present) `steptime-gpu.json`, `probe.json`, and `gpu-checks.txt`,
  and T007's measurement decides the training device. T008 → T006: the
  comparison is `eval.py --mode compare` with `configs/eval-compare.yaml`.
  T008 → T005 and T004: T008 runs train.py and may revise the model files and
  full train configs (files overlap), so it must also pass T004's and T005's
  Verify to land. T008 → T003: the full trainset build and check CLI.
- Must not break: T006 is the only task that edits the M002 evaluator
  (`evaluation/__init__.py`); its Verify runs the full offline suite
  including `test_eval_cli.py` and `test_m002_report.py`. T002 edits
  `crf/batched.py`; its Verify reruns the M002 batched/reference tests, the
  M002 report test, and the M002 timing command. T001 edits `test_env.py`
  and the lock; its Verify runs the env tests in both the rocm and cpu envs.
