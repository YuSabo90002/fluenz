---
id: T008
title: On the RX 9070, measure step time, count subsets, build the 2M and 400k training sets, train the four main runs, run the full-metrics evaluation, and commit the aggregates
wave: 3
deps: [T002, T003, T004, T005]
status: pending
agent: null
base: null
worktree: null
task_branch: null
files:
  - lattice_scorer/configs/train-m004-2m-causal.yaml
  - lattice_scorer/configs/train-m004-2m-bidirectional.yaml
  - lattice_scorer/configs/train-m004-400k-causal.yaml
  - lattice_scorer/configs/train-m004-400k-causal-hlast.yaml
  - lattice_scorer/reports/m004/subset-counts.json
  - lattice_scorer/reports/m004/steptime-gpu-causal.json
  - lattice_scorer/reports/m004/steptime-gpu-bidirectional.json
  - lattice_scorer/reports/m004/trainset-2m-meta.json
  - lattice_scorer/reports/m004/trainset-2m-check.txt
  - lattice_scorer/reports/m004/trainset-2m-build-log.jsonl
  - lattice_scorer/reports/m004/trainset-400k-meta.json
  - lattice_scorer/reports/m004/trainset-400k-check.txt
  - lattice_scorer/reports/m004/trainset-400k-build-log.jsonl
  - lattice_scorer/reports/m004/runs/2m-causal/log.jsonl
  - lattice_scorer/reports/m004/runs/2m-causal/config.yaml
  - lattice_scorer/reports/m004/runs/2m-bidirectional/log.jsonl
  - lattice_scorer/reports/m004/runs/2m-bidirectional/config.yaml
  - lattice_scorer/reports/m004/runs/400k-causal/log.jsonl
  - lattice_scorer/reports/m004/runs/400k-causal/config.yaml
  - lattice_scorer/reports/m004/runs/400k-causal-hlast/log.jsonl
  - lattice_scorer/reports/m004/runs/400k-causal-hlast/config.yaml
  - lattice_scorer/reports/m004/full.json
  - lattice_scorer/reports/m004/full.md
  - lattice_scorer/tests/test_m004_artifacts.py
---

# T008 — On the RX 9070, measure step time, count subsets, build the 2M and 400k training sets, train the four main runs, run the full-metrics evaluation, and commit the aggregates

## Context

This is the milestone's long-running work (INTENT SC1, SC3; SYNTHESIS
Settled "Runs", "Compute", "Data budget"): 2M causal, 2M bidirectional,
400k causal, and 400k causal+h_last on the RX 9070 through the rocm extra
(`ROCR_VISIBLE_DEVICES=0`, bf16 autocast for encoders/MLPs, fp32 CRF), the
only task that syncs the rocm extra (INTENT Constraints). The roughly
estimated total GPU time is 11-15 h; the enlarged model's real step time on
the GPU is measured here first because ROCm work is confined to this task,
and it fixes the common `train.steps` before any run starts (resume
identity includes `train.steps`; evidence-codebase.md "Training run length
is frozen into resume identity"). Results must be checkable from committed
artifacts — aggregates, logs, configs, timings — never dataset text,
shards, or checkpoints (INTENT N1, N4; LESSONS 002: absence checks scoped
to `git ls-files lattice_scorer`). Disk: about 22 GB for 2M shards.

## Approach

- Environments: `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra rocm'`
  for GPU steps; `uv sync --extra cpu` restores the CPU env (as M003 T008
  did). Run from `lattice_scorer/` with `uv run python -m lattice_scorer.dict.fetch`
  and `uv run python -m lattice_scorer.evalset regenerate --config configs/evalset.yaml`
  first. Keep all generated data under git-ignored `data/`.
- Order (record each command, start/end time, and any resume in the Log):
  1. `uv run python -m lattice_scorer.trainset count --config configs/trainset-m004-2m.yaml --out data/subset-counts.json`
     (streams both subsets to the end; may run alongside later CPU work) →
     copy to `lattice_scorer/reports/m004/subset-counts.json`.
  2. `uv run python -m lattice_scorer.trainset build --config configs/trainset-m004-2m.yaml`
     and `... --config configs/trainset-m004-400k.yaml` (parallel workers;
     rerun the same command after any interruption), then `check` on both →
     `trainset-2m-check.txt` / `trainset-400k-check.txt` (stdout) and the
     `build-log.jsonl` of each as `trainset-2m-build-log.jsonl` /
     `trainset-400k-build-log.jsonl`; copy each `meta.json` as
     `trainset-2m-meta.json` / `trainset-400k-meta.json` with the `charset`
     key removed (dataset characters) and everything else kept.
  3. GPU step time (rocm env): `uv run python -m lattice_scorer.training.steptime --config configs/train-m004-2m-causal.yaml --device cuda --steps 200 --warmup 20 --out-dir data/steptime-gpu-causal`
     and the same for `lattice_scorer/configs/train-m004-2m-bidirectional.yaml` →
     `steptime-gpu-causal.json`, `steptime-gpu-bidirectional.json`
     (with T003's CPU/device split).
  4. Step budget: one common `train.steps` (and the existing batch size)
     for all four configs, chosen up front: aim for about one epoch of the
     2M set; if the projected GPU time of all four runs (measured median
     total step ms × steps × 1.1, h_last run ≈ causal) exceeds 16 h, lower the
     steps uniformly to fit 16 h; if fewer than 30,000 steps fit, stop and
     append `NEEDS-ORCHESTRATOR: GPU budget — readings: <options>` to the Log
     before training. Adjust `warmup_steps` and `snapshot_every`
     consistently; the four configs still differ only in direction,
     trainset, and h_last. Record the projection in the Log.
  5. Train (rocm env): `uv run python train.py --config configs/train-m004-<run>.yaml --out-dir data/runs/m004-<run>`
     for 400k-causal, 400k-causal-hlast, 2m-causal, 2m-bidirectional. A crash
     or interruption is resumed by rerunning the same command (possibly with
     `--device cpu` only as a last resort, noted in the Log). A non-finite
     loss that recurs on resume may be fixed only by a fresh run with a
     changed `optim` setting applied to all four configs before the
     affected run restarts (record why); never change the model shape,
     the eval set, or the metrics.
  6. `uv run python eval.py --mode full --config configs/eval-full.yaml --out-dir data/eval-full`
     (rocm env for inference; if the timing ONNX export fails under the rocm
     torch build, rerun the whole command in the cpu env with `device: cpu`
     via a copied config under `data/` and say so in the Log; the committed
     output must name its device) → `full.json`, `full.md`.
- Commit copies byte for byte (no hand edits): each run's `log.jsonl` and
  `config.yaml` → `reports/m004/runs/<run>/`; the eval outputs, steptime
  JSONs, count, meta copies (minus `charset`), check outputs, and build logs
  as listed in files. Never commit shards, checkpoints, snapshots, ONNX
  files, the regenerated eval text, or the sweet-ime JSONL.
- N4 is criterion-checked by `overlap: 0` (both check files). The Verify's
  absence check rejects any tracked file under `lattice_scorer/data/`, any
  tracked `.npz`/`.pt`/`.onnx`, and any tracked `.jsonl` except `*log.jsonl`
  under `lattice_scorer/reports/`.
- Test `lattice_scorer/tests/test_m004_artifacts.py` (offline, committed
  files only): each run log's first record is `start` with seed = config
  seed, `config` equal to the parsed copy, `mozc_commit` = `MOZC_COMMIT`,
  `dataset_revision` = `DATASET_REVISION`, `subsets` = 1,000,000 (2m) or
  200,000 (400k) per subset, `device` starting with `cuda`, and
  `num_parameters` in [10,000,000, 20,000,000]; the last record is
  `{"event": "done", "step": <train.steps>}`; every `config.yaml` copy equals
  `configs/train-m004-<run>.yaml` byte for byte; the four configs share
  `train.steps` and differ only in `model.direction`, `trainset`, and
  `model.h_last`; meta copies have no `charset`, the expected selected
  counts, and per-subset `streamed`/`dropped`; check files end with
  `overlap: 0`; build logs have a `done` record with `workers` > 1;
  `subset-counts.json` has positive `rows` for both subsets, each at least
  the 2M meta's `streamed`; steptime JSONs have every `STEPTIME_KEYS` and
  `STEPTIME_BREAKDOWN_KEYS` key with a `cuda` device; `full.json` metadata
  keys follow `FULL_METADATA_KEYS`, `evalset_manifest_sha256` matches
  `lattice_scorer/evalsets/m002/manifest.tsv`, modes are `neural-free`, `causal`,
  `bidirectional`, `causal-400k`, `causal-hlast-400k`, the neural-free rows
  equal the M002 report's `## ベースライン評価` cells, every model has
  latency rows at 10/20/40 with parity ≤ 1e-4, and `full.md` renders the
  same tables (header constants from `lattice_scorer.evaluation.full`).

## Interface contract

- Trainset commands, run from `lattice_scorer/`: `uv run python -m lattice_scorer.trainset build --config CONFIG [--out-dir DIR] [--mozc-dir data/mozc] [--workers N] [--stop-after-shards K]` (rerunning the same command resumes; a complete build is a no-op with exit 0); `uv run python -m lattice_scorer.trainset check --config CONFIG [--shards DIR]` (unchanged: prints `overlap: 0`, exit 0); `uv run python -m lattice_scorer.trainset count --config CONFIG --out FILE`. Bad config or missing input exits 2 with `error: ...`.
- Trainset directory: `meta.json` + `shard-NNNNN.npz` exactly as M003 (`open_trainset`, `Trainset.read_shard`, `Trainset.shard_sizes`, `Trainset.meta` unchanged) plus `build-log.jsonl` (JSON lines, each with an `event` key in `start`/`resume`/`progress`/`stopped`/`done`, the `done` record carrying `workers`, `samples`, `seconds`, `samples_per_second`). `meta.json` and the shards do not depend on the worker count or on interruptions.
- Config files and output dirs: `lattice_scorer/configs/trainset-m004-2m.yaml` → `data/trainset/m004-2m` (1,000,000 per subset); `lattice_scorer/configs/trainset-m004-400k.yaml` → `data/trainset/m004-400k` (200,000 per subset); `lattice_scorer/configs/trainset-smoke-parallel.yaml` → `data/trainset/smoke-parallel`.
- Count output JSON: `{"dataset_revision": str, "subsets": {<subset file name>: {"rows": int, "train_partition": int}}, "seconds": float}`.
- `lattice_scorer.training.steptime.STEPTIME_BREAKDOWN_KEYS: tuple[str, ...]` = `("read_ms_median", "featurize_ms_median", "to_device_ms_median", "device_ms_median", "num_parameters")`; `steptime.json` holds every `STEPTIME_KEYS` key and every `STEPTIME_BREAKDOWN_KEYS` key; the CLI is unchanged (`--config --device --steps --warmup --trainset --out-dir`).
- Run config files: `lattice_scorer/configs/train-m004-2m-causal.yaml`, `train-m004-2m-bidirectional.yaml` (trainset `data/trainset/m004-2m`), `train-m004-400k-causal.yaml`, `train-m004-400k-causal-hlast.yaml` (trainset `data/trainset/m004-400k`; `model.h_last: true` only in the last).
- Training config keys: `train.mix_shards` (int ≥ 1, default 1, in `TrainConfig.identity()`), `runtime.snapshot_every` (int ≥ 0, default 0, not in identity); `TrainConfig.to_dict()` includes both.
- Run directory files: `config.yaml`, `log.jsonl`, `checkpoint.pt`, and `snapshot-<step>.pt` (loadable by `lattice_scorer.training.load_checkpoint_model(path, device)`). The first `start` record of `log.jsonl` has the M003 keys in order (`event`, `seed`, `config`, `mozc_commit`, `dataset_revision`, `subsets`, `total_samples`, `device`, `torch_version`, `threads`, `resumed_from_step`) followed by `num_parameters` (int); the last record of a finished run is `{"event": "done", "step": <train.steps>}`.
- Main-run commands (T008): `uv run python train.py --config configs/train-m004-<run>.yaml --out-dir data/runs/m004-<run>` for `<run>` in `2m-causal`, `2m-bidirectional`, `400k-causal`, `400k-causal-hlast`.
- `uv run python eval.py --mode full [--config configs/eval-full.yaml] --out-dir DIR [--mozc-dir data/mozc]` writes `full.json` and `full.md` in DIR; exit 2 for config/missing input, 1 for run errors (including `LatencyError`).
- Constants in `lattice_scorer.evaluation.full`: `FULL_MODE = "full"`; `FULL_TABLE_HEADER`, `CALIBRATION_TABLE_HEADER`, `THETA_TABLE_HEADER`, `CONTEXT_TABLE_HEADER`, `BOUNDARY_TABLE_HEADER`, `LATENCY_TABLE_HEADER` (each the exact Markdown header line of its table in `full.md`, first cell `mode`); `FULL_METADATA_KEYS: tuple[str, ...]` (metadata order, including at least `mode`, `mozc_commit`, `dataset_revision`, `beta`, `alpha`, `confidence_scale`, `top_n`, `evalset_manifest_sha256`, `models`, `device`, `onnxruntime_version`, `latency_threads`, `runtime_seconds`); `RELIABILITY_BINS = 10`; `THETAS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)`; `CONTEXT_GROUPS = ("has_context", "no_context", "has_context_forced_empty")`.
- `full.json` top-level keys: `metadata` (keys in `FULL_METADATA_KEYS` order; `models` maps label → `{checkpoint, step, alpha, ctx_max_len, direction, h_last, num_parameters}`), `rows` (list of `{mode, subset, input, count, values}` with `values` keys `top1`, `topN`, `cer`, `boundary_precision`, `boundary_recall`, `boundary_f1`, `coverage`, `ece`, each a float or null), `calibration` (list of `{mode, subset, input, bins: [{lo, hi, count, accuracy, confidence}], ece}`), `theta` (list of `{mode, subset, input, theta, detached, detached_rate, error_rate}`), `context` (list of `{mode, group, count, values}`), `boundary` (list of `{mode, group, count, values}`, groups `single_gold`, `multi_gold`, plus `{mode, group: "shifted_boundary", count}`), `latency` (list of `{mode, target_length, reading_length, num_nodes, p50_ms, p95_ms, parity_max_abs_diff, warmup, repeats, intra_op_num_threads}`). Modes appear as `neural-free` first, then the config's model labels in order. `full.md` renders the same data with the header constants, percentages via `metrics.format_percent`, and `n/a` for null.
- Committed artifact paths and shapes consumed by T009: `lattice_scorer/reports/m004/full.json` / `full.md` (the T005 `full.json`/`full.md` format, produced by `eval.py --mode full --config configs/eval-full.yaml`); `reports/m004/runs/<run>/log.jsonl` and `config.yaml` for `<run>` in `2m-causal`, `2m-bidirectional`, `400k-causal`, `400k-causal-hlast` (T004 log format); `lattice_scorer/reports/m004/steptime-gpu-causal.json` and `steptime-gpu-bidirectional.json` (keys `STEPTIME_KEYS` + `STEPTIME_BREAKDOWN_KEYS`); `lattice_scorer/reports/m004/subset-counts.json` (T002 count format); `reports/m004/trainset-{2m,400k}-meta.json` (trainset meta minus `charset`), `trainset-{2m,400k}-check.txt` (last line `overlap: 0`), `trainset-{2m,400k}-build-log.jsonl` (T002 build-log format).

## Intent coverage

- SC1
- SC3

## Acceptance criteria

1. SC3: the 2M and 400k training sets were built by the parallel builder (build logs show workers > 1 and any resume) with per-subset streamed, selected, and drop-reason counts in the committed meta copies, both checks report `overlap: 0`, the stream count of both subsets is committed, and the four runs finished at their configured `train.steps` with logs recording seed, config, Mozc commit, dataset revision, subsets and counts, device, and `num_parameters` within 10-20M.
2. The four run configs share one `train.steps` chosen from the committed GPU step-time measurement by the budget rule in Approach, recorded in the Log with the projection.
3. SC1: `lattice_scorer/reports/m004/full.json`/`full.md` are the output of `eval.py --mode full --config configs/eval-full.yaml` on the trained checkpoints: neural-free, causal, bidirectional, causal-400k, causal-hlast-400k with every SC1 table, neural-free rows equal to the M002 report, and latency at 10/20/40 per model.
4. No tracked file under `lattice_scorer/data/`, no tracked `.npz`, `.pt`, or `.onnx`, and no tracked `.jsonl` other than `*log.jsonl` under `lattice_scorer/reports/` (scope: HEAD `git ls-files lattice_scorer`).

## Verify

```bash
test -s lattice_scorer/tests/test_m004_artifacts.py && test -s lattice_scorer/reports/m004/full.json && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && cd tests && uv run pytest -rs test_m004_artifacts.py test_model.py test_train.py test_steptime.py' && test -z "$(git ls-files lattice_scorer | grep -E '(^lattice_scorer/data/|\.npz$|\.pt$|\.onnx$)')" && test -z "$(git ls-files lattice_scorer | grep '\.jsonl$' | grep -v '^lattice_scorer/reports/.*log\.jsonl$')"
```

Heavy: no

## Log

- 2026-12-14 — created by planner
