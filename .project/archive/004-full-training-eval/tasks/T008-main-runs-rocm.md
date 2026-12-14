---
id: T008
title: On the RX 9070, measure step time, count subsets, build the 2M and 400k training sets, train the four main runs, run the full-metrics evaluation, and commit the aggregates
wave: 3
deps: [T002, T003, T004, T005]
status: done
agent: build_T008
base: 6e2b2b7c988de43a66837de33af3749f6624d9d7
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
- 2026-12-14 — build_T008: env `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra rocm'` (torch 2.15.0+rocm7.14, AMD Radeon RX 9070, `ROCR_VISIBLE_DEVICES=0`); all commands below via `uv run --extra rocm` from lattice_scorer/ (so `uv run` keeps the rocm torch). `dict.fetch` (all verified) and `evalset regenerate --config configs/evalset.yaml` (5000 rows) at 11:03 JST.
- 2026-12-14 — count: `trainset count --config configs/trainset-m004-2m.yaml --out data/subset-counts.json` started 11:03:44 JST (background, streams both subsets to the end).
- 2026-12-14 — build 400k: `trainset build --config configs/trainset-m004-400k.yaml` 11:03:45–11:15:30 JST, exit 0, no interruption/resume; build-log done: workers 12, 400000 samples, 704.4 s (567.8 samples/s). `check` → `overlap: 0`.
- 2026-12-14 — GPU step time 11:15:40–11:17:29 JST: `training.steptime --config configs/train-m004-2m-{causal,bidirectional}.yaml --device cuda --steps 200 --warmup 20 --trainset data/trainset/m004-400k --out-dir data/steptime-gpu-{causal,bidirectional}`. Deviation: `--trainset data/trainset/m004-400k` (same rules, seed, and subsets as m004-2m; the 2M build was not yet done) so the measurement ran on an idle CPU before the 2M build; recorded in the JSON `trainset` field. Results (median ms): causal total 114.489 (load 24.144, step 91.05; breakdown read 0.033, featurize 6.115, to_device 10.624, device 52.792); bidirectional total 103.063 (load 5.386, step 90.292; read 0.034, featurize 6.288, to_device 10.708, device 53.174); num_parameters 14,639,106.
- 2026-12-14 — step budget: one epoch of 2M at batch 32 = 62,500 steps. Projection (h_last run ≈ causal): (3 × 114.489 + 103.063) ms × 62,500 × 1.1 = 31.04e6 ms = 8.62 h ≤ 16 h, so no reduction; 30,000-step floor not triggered (16 h fits ≈ 115,970 steps). Set `train.steps: 62500`, `optim.warmup_steps: 1000` (was 500 placeholder), `runtime.snapshot_every: 12500` (5 snapshots) identically in all four configs.
- 2026-12-14 — build 2M: `trainset build --config configs/trainset-m004-2m.yaml` 11:17:51–12:17:10 JST (concurrent with 400k-causal training), exit 0, no interruption/resume; build-log done: workers 12, 2000000 samples, 3558.9 s (562.0 samples/s); streamed wikipedia 1,858,786 / llm-jp 1,534,877. `check` → `overlap: 0`.
- 2026-12-14 — training driver (`data/t008-train-all.sh`, sequential): `uv run --extra rocm python train.py --config configs/train-m004-<run>.yaml --out-dir data/runs/m004-<run>` for 400k-causal (start 11:17:50 JST), 400k-causal-hlast, 2m-causal, 2m-bidirectional.
- 2026-12-14 — count done 13:34:46 JST, exit 0, 9060.4 s: train_wikipedia.jsonl 17,493,369 rows (16,946,336 train-partition); train_llm-jp-corpus-v3.jsonl 171,487,973 rows (166,272,412 train-partition).
- 2026-12-14 — 400k-causal: 11:17:50–13:14:17 JST (1 h 56 m 27 s, overlapping the 2M build until 12:17), exit 0, no resume; `done` at step 62500, 5 snapshots.
- 2026-12-14 — 400k-causal-hlast: started 13:14:17 JST; crashed 15:04:19 JST (exit 134) at about step 61,350 with a ROCm GPU memory access fault ("Memory access fault by GPU node-1 ... Page not present", hipBLASLt GEMM kernel). Checkpoint kept; to be resumed by rerunning the same command after the driver's remaining runs (GPU busy with 2m-causal, started 15:04:19 JST).
- 2026-12-14 — 2m-causal: 15:04:19–16:54:55 JST (1 h 50 m 36 s), exit 0, no resume; `done` at step 62500. 2m-bidirectional started 16:54:55 JST.
- 2026-12-14 — 2m-bidirectional: 16:54:55–18:46:20 JST (1 h 51 m 25 s), exit 0, no resume. 400k-causal-hlast resumed with the same command 18:47:5x–18:50:26 JST from checkpoint step 61000 (second `start` record `resumed_from_step: 61000`, device cuda:0), exit 0, `done` at step 62500; total wall clock 1 h 50 m 02 s + ~3 m resume.
- 2026-12-14 — full eval: `uv run --extra rocm python eval.py --mode full --config configs/eval-full.yaml --out-dir data/eval-full` 18:5x–19:02:06 JST, exit 0, runtime_seconds 693.03, device cuda:0 (timing ONNX export worked under the rocm build; onnxruntime 1.32.0, 1 thread). Overall top-1: neural-free 64.16%, causal (2M) 69.14%, bidirectional (2M) 69.46%, causal-400k 69.18%, causal-hlast-400k 69.12%. Latency p50 at length 40: causal 9.438 ms, bidirectional 9.469 ms, hlast 11.051 ms; parity ≤ 1.526e-05.
- 2026-12-14 — committed copies (byte for byte; meta minus `charset`): reports/m004/{subset-counts.json, steptime-gpu-causal.json, steptime-gpu-bidirectional.json, trainset-{2m,400k}-meta.json, trainset-{2m,400k}-check.txt, trainset-{2m,400k}-build-log.jsonl, full.json, full.md, runs/<run>/{log.jsonl,config.yaml}}; test lattice_scorer/tests/test_m004_artifacts.py. Run num_parameters: 2M runs 15,233,154; 400k-causal 14,639,106; 400k-causal-hlast 14,786,562. Env restored with `uv sync --extra cpu` for Verify.
- 2026-12-14 — build_T008: Verify (dispatch_driver verify) pass: 73 passed, 2 skipped (GPU-only and LATTICE_TRAIN_LOG cases), absence checks clean. Ready.
- 2026-12-14 — orchestrator Verify (sidecar gsd-path-verify/task-t008-verify): pass, exit 0; output tail:
  ```
   + onnx-ir==1.2.0
   + onnxruntime==1.32.0
   + onnxscript==0.7.2
   + packaging==26.4
   + pandas==3.1.2
   + pluggy==1.7.0
   + protobuf==7.37.0
   + pyarrow==26.0.1
   + pygments==2.21.0
   + pytest==9.2.0
   + python-dateutil==4.0.0
   + pyyaml==6.0.4
   + setuptools==84.2.1
   + sympy==1.14.0
   + torch==2.15.0+cpu
   + tqdm==4.70.1
   + truststore==0.10.5
   + typing-extensions==4.16.0
   + tzdata==2026.6
   + xxhash==4.1.0
  ```
- 2026-12-14 — orchestrator regression Verify of T003 (sidecar gsd-path-verify/task-t008-verify): pass, exit 0; output tail:
  ```
  ============================= test session starts ==============================
  platform linux -- Python 3.12.13, pytest-9.2.0, pluggy-1.7.0
  rootdir: /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t008-verify/lattice_scorer
  configfile: pyproject.toml
  plugins: anyio-4.16.0
  collected 70 items
  
  test_model.py ................................                           [ 45%]
  test_steptime.py .....                                                   [ 52%]
  test_train.py ..........s...s.......                                     [ 84%]
  test_eval_compare.py ..........s                                         [100%]
  
  =========================== short test summary info ============================
  SKIPPED [1] test_train.py:404: GPU not available (torch.cuda.is_available() is False)
  SKIPPED [1] test_train.py:534: LATTICE_TRAIN_LOG not set (names the log.jsonl of the stop-then-resume smoke run)
  SKIPPED [1] test_eval_compare.py:414: set LATTICE_COMPARE_JSON to a CLI-produced compare.json
  ======================== 67 passed, 3 skipped in 5.89s =========================
  warning: Git tree '/home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t008-verify' is dirty
  Resolved 54 packages in 1ms
  Checked 43 packages in 0.26ms
  ```
- 2026-12-14 — orchestrator regression Verify of T004 (sidecar gsd-path-verify/task-t008-verify): pass, exit 0; output tail:
  ```
  =========================== short test summary info ============================
  SKIPPED [1] test_train.py:404: GPU not available (torch.cuda.is_available() is False)
  ======================== 21 passed, 1 skipped in 4.35s =========================
  warning: Git tree '/home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t008-verify' is dirty
  Resolved 54 packages in 1ms
  Checked 43 packages in 0.23ms
  loading Mozc id.def from mozc/ (each of 2 workers loads the dictionary) ...
  train_wikipedia.jsonl: streaming and selecting up to 100 covered training rows ...
  train_wikipedia.jsonl: selected 100 of 193 prepared (1230 streamed, 1193 train-partition); partial 25, head_to_context 12, empty_context 10, no_inner_boundary 2, cut_rejected 0
  train_llm-jp-corpus-v3.jsonl: streaming and selecting up to 100 covered training rows ...
  train_llm-jp-corpus-v3.jsonl: selected 100 of 150 prepared (1189 streamed, 1150 train-partition); partial 23, head_to_context 22, empty_context 5, no_inner_boundary 0, cut_rejected 0
  wrote 200 samples in 7 shards to /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t008-verify/lattice_scorer/data/trainset/smoke-parallel in 22.2 s (9.0 samples/s)
  starting step 0 of 8 on cpu (200 samples, batch 8, threads 8)
  step 2/8 loss 15.6129 alpha 0.000915 (0.7 s)
  stopped at step 2; rerun the same command to resume
  resuming at step 2 of 8 on cpu (200 samples, batch 8, threads 8)
  step 4/8 loss 8.8139 alpha 0.000934 (0.7 s)
  step 6/8 loss 13.9865 alpha 0.000948 (0.8 s)
  step 8/8 loss 17.9046 alpha 0.000952 (0.9 s)
  done at step 8
  ```
