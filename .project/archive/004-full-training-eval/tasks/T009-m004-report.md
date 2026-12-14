---
id: T009
title: Write the M004 report with the full-metric comparison, scaling curve, h_last result, breakdowns, step-time split, full-scale estimate, and decision points
wave: 3
deps: [T001, T002, T003, T005, T008]
status: done
agent: build_T009
base: d02e235a85e936dd445782cf2dc5ae23ef77383f
worktree: null
task_branch: null
files:
  - lattice_scorer/reports/M004-full-training.md
  - lattice_scorer/tests/test_m004_report.py
---

# T009 — Write the M004 report with the full-metric comparison, scaling curve, h_last result, breakdowns, step-time split, full-scale estimate, and decision points

## Context

INTENT SC4: the M004 report carries a summary and the full-metric
comparison; the growth with data size (M003 100k vs M004 400k and 2M); the
h_last result, the left-context breakdown, and the boundary-drop breakdown;
the CPU-side (data loading, feature building) vs GPU-side time of one
training step and an estimate of the time to train at full scale (input to
the rented-GPU decision, which M004 does not take: User rulings
2026-12-14); the next decision points including θ candidates and the
handling of the `latin_read_as_kana` filter (it runs before the lattice is
built, so it also drops rows like 「エービーシー → ABC」 that the dictionary
could cover); and the committed sources of every timing. SC5: the whole
suite and the CPU smoke chain pass. Every number is copied from committed
artifacts (T001 `lattice_scorer/reports/m004/firstseg-timing.json`, T002
`lattice_scorer/reports/m004/trainset-throughput.json`, T003 `lattice_scorer/reports/m004/steptime-cpu.json`,
T008's `lattice_scorer/reports/m004/` files, and M003's `lattice_scorer/reports/m003/compare.json`).

## Approach

- Report `lattice_scorer/reports/M004-full-training.md`, Japanese like
  `lattice_scorer/reports/M003-training.md`, sections in this order: `結果の要約`,
  `学習データ`, `学習`, `全指標評価`, `データ量に対する伸び`, `h_last の試行`,
  `左文脈の内訳`, `区切りの低下の内訳`, `計時と全件規模の見積もり`,
  `sweet-ime 用 JSONL`, `次の判断点`. Each section names the exact
  reproducing command.
- `全指標評価`: copy the main, calibration (at least the `all` cells),
  θ, and latency tables and the metadata lines verbatim from
  `lattice_scorer/reports/m004/full.md`; state that the neural-free confidence uses the
  fitted scale β = α = 0.0009 while its ranking uses 1.0 (E7), and that
  latency is the timing ONNX of reading encoder + node MLP on one
  onnxruntime CPU thread, not the M005 formal export.
- `データ量に対する伸び`: a table of `all` top-1/top-N/CER/boundary F1 for
  M003 100k (from `lattice_scorer/reports/m003/compare.json`, 7.1M model), 400k causal, and
  2M causal/bidirectional (from `lattice_scorer/reports/m004/full.json`), noting that model
  size changed between M003 and M004 so the 100k point is not a clean
  data-only comparison (INTENT Risks).
- `計時と全件規模の見積もり`: the CPU/device split from
  `lattice_scorer/reports/m004/steptime-gpu-causal.json` and
  `steptime-gpu-bidirectional.json` (and `steptime-cpu.json`), the build
  throughput from `trainset-2m-build-log.jsonl` and
  `trainset-throughput.json`, the subset row counts from `subset-counts.json`,
  and a full-scale estimate (build hours, disk, hours per epoch on the RX
  9070) derived from them with the arithmetic shown; cite each file by its
  `lattice_scorer/reports/m004/` path.
- `次の判断点`: a numbered list including θ candidates read from the θ
  table (with their detached share and error share), causal vs
  bidirectional for M005, whether to keep h_last, whether to rent a GPU for
  full scale, and the `latin_read_as_kana` filter decision.
- N5 (judgment prohibition) — Must not: 直接比較していないのに「Mozc と同等」「zenz より上」と書く.
  Detail: Mozc 本体と zenz とは直接比較していないことを書く。評価セットはラティスで被覆できる文だけ（被覆率 62%）なので、zenz とのベンチに偏りがあることを JSONL の説明と報告に書く。
  Call the baseline 「Mozc のコストモデルによる最小コスト経路ベースライン」, write
  that neither the Mozc engine nor zenz was compared directly, and in the
  JSONL section state the coverage bias.
- No dataset text in the report (no `left_context`, `"input"`,
  `"output"`, or `charset` strings; the 「エービーシー → ABC」 example from
  INTENT is the only illustrative pair).
- Test `lattice_scorer/tests/test_m004_report.py` (offline, committed files
  only, in the style of `lattice_scorer/tests/test_m003_report.py`): section order and
  non-empty sections; the report's main/θ/latency tables equal the
  `lattice_scorer/reports/m004/full.md` tables (headers imported from
  `lattice_scorer.evaluation.full`) and the metadata lines are copied; the
  neural-free rows equal the M002 report; the scaling table's M003 values
  equal `lattice_scorer/reports/m003/compare.json` and the M004 values equal
  `lattice_scorer/reports/m004/full.json`; the step-time medians and breakdown values of
  both GPU steptime files appear in the timing section; each cited
  `lattice_scorer/reports/m004/` file exists; the decision points are numbered and mention
  `latin_read_as_kana` and θ; 「Mozc のコストモデルによる最小コスト経路ベースライン」
  and 「直接比較していない」 appear, 「Mozc と同等」 and 「zenz より上」 do not;
  the text says 0.0009 for the neural-free confidence scale; no dataset text
  markers.
- Do not edit the M001-M003 reports or their tests, or any code.

## Interface contract

- Constants in `lattice_scorer.evaluation.full`: `FULL_MODE = "full"`; `FULL_TABLE_HEADER`, `CALIBRATION_TABLE_HEADER`, `THETA_TABLE_HEADER`, `CONTEXT_TABLE_HEADER`, `BOUNDARY_TABLE_HEADER`, `LATENCY_TABLE_HEADER` (each the exact Markdown header line of its table in `full.md`, first cell `mode`); `FULL_METADATA_KEYS: tuple[str, ...]` (metadata order, including at least `mode`, `mozc_commit`, `dataset_revision`, `beta`, `alpha`, `confidence_scale`, `top_n`, `evalset_manifest_sha256`, `models`, `device`, `onnxruntime_version`, `latency_threads`, `runtime_seconds`); `RELIABILITY_BINS = 10`; `THETAS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)`; `CONTEXT_GROUPS = ("has_context", "no_context", "has_context_forced_empty")`.
- `full.json` top-level keys: `metadata` (keys in `FULL_METADATA_KEYS` order; `models` maps label → `{checkpoint, step, alpha, ctx_max_len, direction, h_last, num_parameters}`), `rows` (list of `{mode, subset, input, count, values}` with `values` keys `top1`, `topN`, `cer`, `boundary_precision`, `boundary_recall`, `boundary_f1`, `coverage`, `ece`, each a float or null), `calibration` (list of `{mode, subset, input, bins: [{lo, hi, count, accuracy, confidence}], ece}`), `theta` (list of `{mode, subset, input, theta, detached, detached_rate, error_rate}`), `context` (list of `{mode, group, count, values}`), `boundary` (list of `{mode, group, count, values}`, groups `single_gold`, `multi_gold`, plus `{mode, group: "shifted_boundary", count}`), `latency` (list of `{mode, target_length, reading_length, num_nodes, p50_ms, p95_ms, parity_max_abs_diff, warmup, repeats, intra_op_num_threads}`). Modes appear as `neural-free` first, then the config's model labels in order. `full.md` renders the same data with the header constants, percentages via `metrics.format_percent`, and `n/a` for null.
- Committed artifact paths and shapes consumed by T009: `lattice_scorer/reports/m004/full.json` / `full.md` (the T005 `full.json`/`full.md` format, produced by `eval.py --mode full --config configs/eval-full.yaml`); `reports/m004/runs/<run>/log.jsonl` and `config.yaml` for `<run>` in `2m-causal`, `2m-bidirectional`, `400k-causal`, `400k-causal-hlast` (T004 log format); `lattice_scorer/reports/m004/steptime-gpu-causal.json` and `steptime-gpu-bidirectional.json` (keys `STEPTIME_KEYS` + `STEPTIME_BREAKDOWN_KEYS`); `lattice_scorer/reports/m004/subset-counts.json` (T002 count format); `reports/m004/trainset-{2m,400k}-meta.json` (trainset meta minus `charset`), `trainset-{2m,400k}-check.txt` (last line `overlap: 0`), `trainset-{2m,400k}-build-log.jsonl` (T002 build-log format).

## Intent coverage

- SC4
- SC5

## Acceptance criteria

1. SC4: `lattice_scorer/reports/M004-full-training.md` exists with the sections in order and carries the summary and full-metric comparison copied from `reports/m004/full.md`, the scaling table (M003 100k, 400k, 2M), the h_last result, the left-context and boundary-drop breakdowns, the step-time CPU/GPU split with a full-scale time estimate, numbered decision points including θ candidates and the `latin_read_as_kana` filter, and the committed source path of every timing; it says Mozc and zenz were not compared directly and states the eval set's coverage bias; `tests/test_m004_report.py` checks all of this against the committed artifacts.
2. SC5: in a fresh `uv sync --extra cpu` environment, `uv run pytest` passes including the M001-M003 report tests, T008's artifact test, and the M004 report test, and the CPU-only smoke chain (parallel training-set build with resume, smoke training including causal+h_last, `eval.py --mode full`, and the JSONL export) completes — the Verify below runs PLAN.md's project Verify.

## Verify

```bash
test -s lattice_scorer/reports/M004-full-training.md && test -s lattice_scorer/tests/test_m004_report.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv lock --check && uv run python -m lattice_scorer.dict.fetch && LATTICE_NETWORK_TESTS=1 uv run pytest && uv run python -m lattice_scorer.evalset regenerate --config=configs/evalset.yaml && uv run python -m lattice_scorer.evalset check --config=configs/evalset.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke.yaml && uv run python -m lattice_scorer.trainset check --config=configs/trainset-smoke.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml --stop-after-shards 1 && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml --workers 1 --out-dir data/trainset/smoke-parallel-serial && diff -r -x build-log.jsonl data/trainset/smoke-parallel data/trainset/smoke-parallel-serial && uv run python -m lattice_scorer.trainset check --config=configs/trainset-smoke-parallel.yaml && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal --stop-after-steps 2 && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal && uv run python train.py --config=configs/train-smoke-bidirectional.yaml --out-dir data/runs/smoke-bidirectional && uv run python train.py --config=configs/train-smoke-causal-hlast.yaml --out-dir data/runs/smoke-causal-hlast && uv run python eval.py --mode compare --config=configs/eval-compare-smoke.yaml --out-dir data/eval-compare-smoke && uv run python eval.py --mode full --config=configs/eval-full-smoke.yaml --out-dir data/eval-full-smoke && uv run python -m lattice_scorer.sweetime --config=configs/evalset.yaml --out=data/sweetime/m002-eval.jsonl && cd tests && LATTICE_COMPARE_JSON=$PWD/../data/eval-compare-smoke/compare.json LATTICE_FULL_JSON=$PWD/../data/eval-full-smoke/full.json LATTICE_SWEETIME_JSONL=$PWD/../data/sweetime/m002-eval.jsonl LATTICE_TRAIN_LOG=$PWD/../data/runs/smoke-causal/log.jsonl uv run pytest -rs test_eval_compare.py test_train.py test_eval_full.py test_sweetime.py test_m004_report.py'
```

Heavy: yes

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T009: wrote `lattice_scorer/reports/M004-full-training.md` (11 sections in the Approach order; main/θ/latency/left-context/boundary tables and all metadata lines copied verbatim from `reports/m004/full.md`, calibration `all` cells for every mode; scaling table M003 100k vs M004 400k/2M; h_last table; GPU/CPU step-time split with full-scale estimate ≈121.9M covered samples, ≈60 h build, ≈1.4 TB, ≈121 h/epoch causal on RX 9070; 8 numbered decision points incl. θ candidates and `latin_read_as_kana`). States plainly that 400k→2M did not raise top-1 (69.18%→69.14%) and h_last did not help (69.18%→69.12%, +17% latency). Boundary-drop split explained: code fact — `gold_path_count` counts node paths and nodes carry lid/rid, so same-span same-surface POS variants count as separate gold paths; one-off uncommitted check over the 5,000 eval rows: 144 single, 764 multi only through POS-variant nodes, 4,092 with ≥2 distinct span segmentations (inference: Mozc has compound and component entries). Disk figure uses local `du -sb data/trainset/m004-2m` (23,038,154,470 B, not a committed artifact; stated in the report). Added `lattice_scorer/tests/test_m004_report.py` (12 tests, offline, committed files only).
- 2026-12-14 — build_T009: Verify (`dispatch_driver.py verify --task-id T009`): pass, exit 0 — full suite 443 passed / 10 skipped; CPU smoke chain completed; env-gated run 79 passed / 1 skipped incl. test_m004_report.py.
- 2026-12-14 — orchestrator Verify (sidecar gsd-path-verify/task-t009-verify): fail, exit 1; output tail:
  ```
  W1214 20:12:37.423000 539885 .venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_registration.py:107] torchvision is not installed. Skipping torchvision::roi_pool
  W1214 20:12:37.423000 539885 .venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_registration.py:107] torchvision is not installed. Skipping torchvision::deform_conv2d
  /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t009-verify/lattice_scorer/.venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_onnx_program.py:486: UserWarning: # The axis name: T will not be used, since it shares the same shape constraints with another axis: T.
    rename_mapping = _dynamic_shapes.create_rename_mapping(
  /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t009-verify/lattice_scorer/.venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_onnx_program.py:486: UserWarning: # The axis name: N will not be used, since it shares the same shape constraints with another axis: N.
    rename_mapping = _dynamic_shapes.create_rename_mapping(
  scoring 5000 records x 4 modes with 16 worker(s) ...
  scored: 500/5000 records
  scored: 1000/5000 records
  scored: 1500/5000 records
  scored: 2000/5000 records
  scored: 2500/5000 records
  scored: 3000/5000 records
  scored: 3500/5000 records
  scored: 4000/5000 records
  scored: 4500/5000 records
  scored: 5000/5000 records
  wrote full.json and full.md to data/eval-full-smoke in 1150.54 s
  read 5000 eval-set rows matching evalsets/m002/manifest.tsv
  wrote 5000 rows to data/sweetime/m002-eval.jsonl and data/sweetime/m002-eval.meta.json
  ```
- 2026-12-14 — orchestrator Verify (sidecar gsd-path-verify/task-t009-verify): pass, exit 0; output tail:
  ```
  W1214 20:47:51.554000 558375 .venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_registration.py:107] torchvision is not installed. Skipping torchvision::roi_pool
  W1214 20:47:51.554000 558375 .venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_registration.py:107] torchvision is not installed. Skipping torchvision::deform_conv2d
  /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t009-verify/lattice_scorer/.venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_onnx_program.py:486: UserWarning: # The axis name: T will not be used, since it shares the same shape constraints with another axis: T.
    rename_mapping = _dynamic_shapes.create_rename_mapping(
  /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t009-verify/lattice_scorer/.venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_onnx_program.py:486: UserWarning: # The axis name: N will not be used, since it shares the same shape constraints with another axis: N.
    rename_mapping = _dynamic_shapes.create_rename_mapping(
  scoring 5000 records x 4 modes with 16 worker(s) ...
  scored: 500/5000 records
  scored: 1000/5000 records
  scored: 1500/5000 records
  scored: 2000/5000 records
  scored: 2500/5000 records
  scored: 3000/5000 records
  scored: 3500/5000 records
  scored: 4000/5000 records
  scored: 4500/5000 records
  scored: 5000/5000 records
  wrote full.json and full.md to data/eval-full-smoke in 1264.78 s
  read 5000 eval-set rows matching evalsets/m002/manifest.tsv
  wrote 5000 rows to data/sweetime/m002-eval.jsonl and data/sweetime/m002-eval.meta.json
  ```
