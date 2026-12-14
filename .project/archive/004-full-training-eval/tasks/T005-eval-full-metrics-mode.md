---
id: T005
title: Add eval.py full-metrics mode with calibration, θ detach, left-context and boundary-drop breakdowns, and latency in separate outputs
wave: 2
deps: [T001, T004, T006]
status: done
agent: build_T005
base: 2b429b6ecbfef55d8cced245de1989e9fb158a41
worktree: null
task_branch: null
files:
  - lattice_scorer/eval.py
  - lattice_scorer/src/lattice_scorer/evaluation/__init__.py
  - lattice_scorer/src/lattice_scorer/evaluation/full.py
  - lattice_scorer/configs/eval-full.yaml
  - lattice_scorer/configs/eval-full-smoke.yaml
  - lattice_scorer/tests/test_eval_full.py
---

# T005 — Add eval.py full-metrics mode with calibration, θ detach, left-context and boundary-drop breakdowns, and latency in separate outputs

## Context

Spec §9 (DOCS-AUDIT #7, M004 part) asks eval.py for sentence accuracy
top-1/top-N, CER, boundary F1, first-bunsetsu calibration (reliability
diagram and ECE), detach performance per threshold θ, coverage, and
latency, for neural-free, causal, and bidirectional, per subset and per
partial/full input (INTENT SC1). The M002 `eval.md` constants and the M003
`compare.md` constants are pinned by shipped report tests, so the new
metrics go into a new mode with new constants and output files (SYNTHESIS
Settled "Full-metrics output"). Calibration uses T001's confidence (the
probability that the Viterbi first segment is correct; gold first segment
from the neural-free-best gold path, E4); neural-free confidence uses the
fitted scale β = α = 0.0009 while its ranking stays at 1.0 (E7); bins and θ
are fixed (E6); 64% of eval rows have no left context, so the left-context
breakdown splits has/no context and adds a forced-empty pass on the
has-context rows only (E9); the boundary-drop breakdown separates rows with
several gold paths and rows whose predicted boundaries are shifted (M003
decision point 4; INTENT SC4 needs it in the report). Latency comes from
T006. Compare-mode runtime is dominated by Python N-best scoring in spawn
workers (evidence-codebase.md), so reuse that worker design.

## Approach

- New module `lattice_scorer/src/lattice_scorer/evaluation/full.py`
  (`main_full(config, out_dir, mozc_dir) -> int`), dispatched from
  `lattice_scorer.evaluation.main` for `--mode full` (add `"full"` to
  `MODES`; default config `lattice_scorer/configs/eval-full.yaml`); update the usage text in
  `lattice_scorer/eval.py`. Do not change `METADATA_KEYS`, `TABLE_HEADER`,
  `ROW_KEYS`, the neural-free or compare code paths, or `lattice_scorer/src/lattice_scorer/evaluation/compare.py`
  (import its helpers: `pack_record`, `scores_from_arrays`, `infer`-style
  batching, `load_models`, `START_METHOD`), and keep `eval.md`/`compare.md`
  byte-for-byte as before.
- Config (strict, `ConfigError` naming the key, relative paths against
  `lattice_scorer/`): `eval_config` (the frozen `lattice_scorer/configs/eval.yaml`),
  `models` (ordered mapping label → checkpoint; labels `[a-z0-9-]+`, not
  `neural-free`), `device`, `batch_size`, `workers`, and `latency`
  (`warmup`, `repeats`). `lattice_scorer/configs/eval-full.yaml`: `causal` →
  checkpoint.pt in `data/runs/m004-2m-causal`, `bidirectional` →
  checkpoint.pt in `data/runs/m004-2m-bidirectional`, `causal-400k` →
  checkpoint.pt in `data/runs/m004-400k-causal`, `causal-hlast-400k` →
  checkpoint.pt in `data/runs/m004-400k-causal-hlast`, device auto, latency
  warmup 50 / repeats 500. `lattice_scorer/configs/eval-full-smoke.yaml`: `causal` →
  checkpoint.pt in `data/runs/smoke-causal`, `bidirectional` →
  checkpoint.pt in `data/runs/smoke-bidirectional`, `causal-hlast` →
  checkpoint.pt in `data/runs/smoke-causal-hlast`, device cpu, latency warmup
  3 / repeats 20.
- Per record and mode: prediction (`evaluation.predict`, Viterbi + distinct
  top-N) and the M002/M003 metrics exactly as `score_neural_free` /
  `score_prediction` with `gold_scores` = neural-free (M003 E6); the first
  segment of the Viterbi path (`crf.firstseg.first_segment`), its confidence
  (`first_segment_probability` under the mode's scores; neural-free at
  `neural_free_scores(lattice, connection, beta, alpha)` from
  `lattice_scorer/configs/eval.yaml`), and correctness against `gold_first_segment`
  (end and surface both equal).
- N2 (judgment prohibition) — Must not: 予測（Viterbi・N-best・先頭文節の確信度）の計算に、正解経路や正解表記の情報を使う.
  Detail: 予測はラティス・モデルのスコア・左文脈・読みだけから計算する。正解は採点だけに使う。
  Model inputs come from lattices packed without gold (`pack_record`);
  confidence is computed before any gold object is built; `GoldDag`,
  `output`, and the gold first segment enter only the scoring step.
- Calibration (E6): 10 bins `[0.0, 0.1)`, …, `[0.8, 0.9)`, `[0.9, 1.0]`
  (1.0 in the last bin); per bin count, accuracy, mean confidence; ECE =
  Σ_b (n_b / N)·|acc_b − conf_b| over the cell's rows. θ ∈ (0.5, 0.6, 0.7,
  0.8, 0.9, 0.95, 0.99): a row is detached when confidence ≥ θ; report the
  detached count, the detached share of the cell, and the share of detached
  rows whose first segment is wrong. Empty bins, cells, or θ rows print
  `n/a` (E5) and never divide by zero.
- Cells: the main and calibration tables use `(subset, input)` over
  `SUBSETS` × {full, partial} plus `all`, as `ROW_KEYS`; θ is reported for
  every cell. Left context (E9): per mode, `has_context`, `no_context`, and
  `has_context_forced_empty` (the has-context rows re-scored with
  `left_context = ""`; neural-free is context-free and its values are
  reused, so they equal `has_context`). Boundary drop: per mode, rows with
  one gold path vs several gold paths (boundary P/R/F1, count), and the
  count of rows whose top-1 surface is exact but whose predicted boundaries
  differ from the gold side.
- Latency: build the eval items (left context cut to the model's
  `ctx_max_len`, gold-free packed lattice), `latency.pick_cases`, then
  `latency.measure_latency` per model; neural-free has no latency row. A
  `LatencyError` exits 1.
- Outputs `full.json` and `full.md` in `--out-dir` (Interface contract);
  aggregates and settings only, no dataset text. Inference runs in the
  parent; packing and scoring run in `spawn` workers; never fork after torch
  threads or GPU state. Results do not depend on `workers` or `batch_size`.
- Tests `lattice_scorer/tests/test_eval_full.py`, offline and CPU-only with
  the fixture Mozc/eval-set setup of `lattice_scorer/tests/test_eval_compare.py` and tiny
  checkpoints from `lattice_scorer.training.main` (one with `h_last: true`):
  the E5/E6/E7/E9 tests below; neural-free rows of `full.json` equal those
  of `eval.json` from `--mode neural-free` on the same fixture; workers 1 vs
  2 give identical tables; config/missing-input errors exit 2; and an
  env-gated test (`LATTICE_FULL_JSON` names a CLI-produced `full.json`,
  skipped when unset) asserting the neural-free top1/topN/cer/boundary/
  coverage cells equal the M002 report's `## ベースライン評価` rows, the
  metadata `evalset_manifest_sha256` equals the sha256 of
  `lattice_scorer/evalsets/m002/manifest.tsv`, `confidence_scale` is 0.0009, the context
  counts are 1,780 / 3,220 / 1,780, and latency rows exist for every model
  at 10, 20, 40.

## Interface contract

- `uv run python eval.py --mode full [--config configs/eval-full.yaml] --out-dir DIR [--mozc-dir data/mozc]` writes `full.json` and `full.md` in DIR; exit 2 for config/missing input, 1 for run errors (including `LatencyError`).
- Constants in `lattice_scorer.evaluation.full`: `FULL_MODE = "full"`; `FULL_TABLE_HEADER`, `CALIBRATION_TABLE_HEADER`, `THETA_TABLE_HEADER`, `CONTEXT_TABLE_HEADER`, `BOUNDARY_TABLE_HEADER`, `LATENCY_TABLE_HEADER` (each the exact Markdown header line of its table in `full.md`, first cell `mode`); `FULL_METADATA_KEYS: tuple[str, ...]` (metadata order, including at least `mode`, `mozc_commit`, `dataset_revision`, `beta`, `alpha`, `confidence_scale`, `top_n`, `evalset_manifest_sha256`, `models`, `device`, `onnxruntime_version`, `latency_threads`, `runtime_seconds`); `RELIABILITY_BINS = 10`; `THETAS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)`; `CONTEXT_GROUPS = ("has_context", "no_context", "has_context_forced_empty")`.
- `full.json` top-level keys: `metadata` (keys in `FULL_METADATA_KEYS` order; `models` maps label → `{checkpoint, step, alpha, ctx_max_len, direction, h_last, num_parameters}`), `rows` (list of `{mode, subset, input, count, values}` with `values` keys `top1`, `topN`, `cer`, `boundary_precision`, `boundary_recall`, `boundary_f1`, `coverage`, `ece`, each a float or null), `calibration` (list of `{mode, subset, input, bins: [{lo, hi, count, accuracy, confidence}], ece}`), `theta` (list of `{mode, subset, input, theta, detached, detached_rate, error_rate}`), `context` (list of `{mode, group, count, values}`), `boundary` (list of `{mode, group, count, values}`, groups `single_gold`, `multi_gold`, plus `{mode, group: "shifted_boundary", count}`), `latency` (list of `{mode, target_length, reading_length, num_nodes, p50_ms, p95_ms, parity_max_abs_diff, warmup, repeats, intra_op_num_threads}`). Modes appear as `neural-free` first, then the config's model labels in order. `full.md` renders the same data with the header constants, percentages via `metrics.format_percent`, and `n/a` for null.
- `lattice_scorer.crf.firstseg.first_segment(lattice: Lattice, path: Sequence[int], is_boundary: Callable[[int, int], bool]) -> tuple[int, str]`: `path` is a BOS..EOS node index path as returned by `crf.reference.viterbi`/`nbest`; returns `(end, surface)` where `end` is the smallest position in `crf.reference.path_boundaries(lattice, path, is_boundary)`, or `len(lattice.reading)` when there is none, and `surface` is the concatenation of `lattice.nodes[i].surface` for the path's nodes with `end <= first-segment end` (BOS/EOS contribute "").
- `lattice_scorer.crf.firstseg.first_segment_probability(lattice: Lattice, scores: LatticeScores, is_boundary: Callable[[int, int], bool], end: int, surface: str) -> float`: the probability under `p(path) = exp(score(path) - log_z)` that the path's first segment equals `(end, surface)`; equals `crf.reference.marginals(lattice, scores, is_boundary).first_segment.get((end, surface), 0.0)` within 1e-6; 0.0 when `log_z` is `-inf`; no enumeration of prefix surfaces.
- `lattice_scorer.crf.firstseg.gold_first_segment(lattice: Lattice, gold: GoldDag, gold_scores: LatticeScores, is_boundary: Callable[[int, int], bool]) -> tuple[int, str]`: `first_segment` of the node path of `crf.reference.best_gold_path(lattice, gold, gold_scores)`.
- `lattice_scorer.evaluation.latency.LATENCY_LENGTHS: tuple[int, ...] = (10, 20, 40)`.
- `lattice_scorer.evaluation.latency.LatencyCase`: frozen dataclass `(target_length: int, manifest_index: int, item: ModelItem)`; `item.packed.has_gold` is False.
- `lattice_scorer.evaluation.latency.pick_cases(items: Sequence[ModelItem], lengths: Sequence[int] = LATENCY_LENGTHS) -> list[LatencyCase]` — `items` in manifest order; one case per length, the item with the nearest `len(item.reading)`, ties to the lowest index.
- `lattice_scorer.evaluation.latency.measure_latency(loaded: LoadedModel, cases: Sequence[LatencyCase], warmup: int, repeats: int, work_dir: Path) -> list[dict[str, Any]]` — one dict per case, keys in this order: `target_length`, `reading_length`, `num_nodes`, `p50_ms`, `p95_ms`, `parity_max_abs_diff`, `warmup`, `repeats`, `intra_op_num_threads` (1); raises `LatencyError` when parity exceeds 1e-4. `loaded` is `lattice_scorer.training.LoadedModel` (from `load_checkpoint_model`).
- `lattice_scorer.evaluation.latency.LatencyError(RuntimeError)`.
- `lattice_scorer/configs/train-smoke-causal-hlast.yaml` writes nothing outside its `--out-dir`; the smoke run used by the project Verify and T005 is `--out-dir data/runs/smoke-causal-hlast` → checkpoint.pt in `data/runs/smoke-causal-hlast`.

## Intent coverage

- SC1

## Acceptance criteria

1. SC1: `eval.py --mode full --config configs/eval-full-smoke.yaml` on the fixed eval set writes `full.json`/`full.md` (separate from `eval.md`/`compare.md`) with, for neural-free and each model, per subset × full/partial plus `all`: top-1, top-N, CER, boundary P/R/F1, coverage, the 10-bin reliability table and ECE, and the θ detach table; the left-context breakdown; the boundary-drop breakdown; and p50/p95 latency at reading length 10/20/40 per model. The neural-free top1/topN/cer/boundary/coverage cells equal the M002 report (env-gated test), and `test_eval_cli.py`, `test_eval_compare.py`, `test_m002_report.py`, `test_m003_report.py` pass unchanged.
2. E5 (held-out, `test_e5_single_segment_and_empty_cells`): 予測経路が文節 1 つ（読み全体）の行では、その文節が先頭文節になる。件数 0 の信頼度図の区間と θ のセルは n/a と出し、異常終了しない.
3. E6 (held-out, `test_e6_bins_ece_and_theta`): 信頼度図は [0, 0.1), …, [0.9, 1.0] の 10 区間（1.0 は最後の区間に入れる）。ECE は Σ_b (n_b / N)·|正解率_b − 平均確信度_b|。θ は 0.5、0.6、0.7、0.8、0.9、0.95、0.99 で、確信度 ≥ θ の行を切り離した行として数える. The test uses hand-set confidences including 0.1, 0.9, 0.95, and 1.0 exactly.
4. E7 (held-out, `test_e7_neural_free_confidence_scale`): ニューラルなしの確信度は当てはめた尺度 β = α = 0.0009 で計算する（順位の計算は M002 と同じ 1.0）。報告にその旨を書く. The test checks neural-free confidences equal `first_segment_probability` under `neural_free_scores(..., 0.0009, 0.0009)` (not 1.0), rankings are unchanged, and `confidence_scale` 0.0009 appears in the metadata and `full.md`.
5. E9 (held-out, `test_e9_forced_empty_context_rows`): 左文脈を空にする内訳は、左文脈のある行だけを対象にする。ニューラルなしの数値は左文脈に依存しないので変わらない. The test checks the forced-empty group's count equals the has-context count, model scores change only through the context, and neural-free forced-empty values equal its has-context values.
6. Missing checkpoint, missing regenerated text, missing Mozc files, or a bad config key exits 2 naming it; results are identical for `workers` 1 and 2.

## Verify

```bash
test -s lattice_scorer/tests/test_eval_full.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && cd tests && uv run pytest -rs test_eval_full.py test_eval_cli.py test_eval_compare.py test_m002_report.py test_m003_report.py test_firstseg.py test_latency.py && cd .. && uv run python -m lattice_scorer.evalset regenerate --config=configs/evalset.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal && uv run python train.py --config=configs/train-smoke-bidirectional.yaml --out-dir data/runs/smoke-bidirectional && uv run python train.py --config=configs/train-smoke-causal-hlast.yaml --out-dir data/runs/smoke-causal-hlast && uv run python eval.py --mode full --config=configs/eval-full-smoke.yaml --out-dir data/eval-full-smoke && cd tests && LATTICE_FULL_JSON=$PWD/../data/eval-full-smoke/full.json uv run pytest -rs test_eval_full.py'
```

Heavy: yes

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T005: added `evaluation/full.py` (`--mode full`, `main_full`, config `eval-full.yaml`/`eval-full-smoke.yaml`; full.json/full.md with main+ECE, 10-bin calibration, θ detach, left-context incl. forced-empty pass on has-context rows, single/multi-gold boundary + shifted_boundary, onnxruntime latency per model). Reuses compare's spawn worker setup, `pack_record`, `infer`, `scores_from_arrays`; predictions/confidences computed before any gold object (N2); neural-free ranking at 1.0, confidence at β=α=0.0009 (E7). `MODES` gains `full`; M002/M003 constants and code paths unchanged. Tests `tests/test_eval_full.py` (E5/E6/E7/E9, workers 1 vs 2 identical at equal batch_size, exit-2 errors, env-gated real check). Verify (dispatch_driver verify): pass, exit 0; smoke full eval 1149.79 s; env-gated `test_real_full_json` ran and passed (22 passed).
- 2026-12-14 — orchestrator Verify (sidecar gsd-path-verify/task-t005-verify): pass, exit 0; output tail:
  ```
  W1214 10:04:51.010000 256658 .venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_registration.py:107] torchvision is not installed. Skipping torchvision::nms
  W1214 10:04:51.010000 256658 .venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_registration.py:107] torchvision is not installed. Skipping torchvision::roi_align
  W1214 10:04:51.010000 256658 .venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_registration.py:107] torchvision is not installed. Skipping torchvision::roi_pool
  W1214 10:04:51.010000 256658 .venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_registration.py:107] torchvision is not installed. Skipping torchvision::deform_conv2d
  /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t005-verify/lattice_scorer/.venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_onnx_program.py:486: UserWarning: # The axis name: T will not be used, since it shares the same shape constraints with another axis: T.
    rename_mapping = _dynamic_shapes.create_rename_mapping(
  /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t005-verify/lattice_scorer/.venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_onnx_program.py:486: UserWarning: # The axis name: N will not be used, since it shares the same shape constraints with another axis: N.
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
  wrote full.json and full.md to data/eval-full-smoke in 1152.09 s
  ```
