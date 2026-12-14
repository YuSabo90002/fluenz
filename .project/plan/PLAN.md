# Plan — fluenz M005 onnx-export

<!-- Written by the planner role. Executed wave-by-wave by /gsd-path-build. -->

Project verify: `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv lock --check && uv run python -m lattice_scorer.dict.fetch && LATTICE_NETWORK_TESTS=1 uv run pytest && uv run python -m lattice_scorer.evalset regenerate --config=configs/evalset.yaml && uv run python -m lattice_scorer.evalset check --config=configs/evalset.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke.yaml && uv run python -m lattice_scorer.trainset check --config=configs/trainset-smoke.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml --stop-after-shards 1 && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml --workers 1 --out-dir data/trainset/smoke-parallel-serial && diff -r -x build-log.jsonl data/trainset/smoke-parallel data/trainset/smoke-parallel-serial && uv run python -m lattice_scorer.trainset check --config=configs/trainset-smoke-parallel.yaml && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal --stop-after-steps 2 && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal && uv run python train.py --config=configs/train-smoke-bidirectional.yaml --out-dir data/runs/smoke-bidirectional && uv run python train.py --config=configs/train-smoke-causal-hlast.yaml --out-dir data/runs/smoke-causal-hlast && uv run python eval.py --mode compare --config=configs/eval-compare-smoke.yaml --out-dir data/eval-compare-smoke && uv run python eval.py --mode full --config=configs/eval-full-smoke.yaml --out-dir data/eval-full-smoke && uv run python -m lattice_scorer.sweetime --config=configs/evalset.yaml --out=data/sweetime/m002-eval.jsonl && uv run python export.py --checkpoint=data/runs/smoke-causal/checkpoint.pt --trainset-meta=data/trainset/smoke/meta.json --out-dir=data/export/smoke-causal && uv run python -m lattice_scorer.testvectors generate --checkpoint=data/runs/smoke-causal/checkpoint.pt --out-dir=data/testvectors-smoke && uv run python -m lattice_scorer.testvectors check --dir=data/testvectors-smoke && uv run python -m lattice_scorer.testvectors check --dir=testvectors && uv run python -m lattice_scorer.export.check --checkpoint=data/runs/smoke-causal/checkpoint.pt --onnx-dir=data/export/smoke-causal --testvectors=data/testvectors-smoke --out-dir=data/export-check/smoke-causal && cd tests && LATTICE_COMPARE_JSON=$PWD/../data/eval-compare-smoke/compare.json LATTICE_FULL_JSON=$PWD/../data/eval-full-smoke/full.json LATTICE_SWEETIME_JSONL=$PWD/../data/sweetime/m002-eval.jsonl LATTICE_TRAIN_LOG=$PWD/../data/runs/smoke-causal/log.jsonl LATTICE_EXPORT_DIR=$PWD/../data/export/smoke-causal LATTICE_EXPORT_CHECK_JSON=$PWD/../data/export-check/smoke-causal/check.json uv run pytest -rs test_eval_compare.py test_train.py test_eval_full.py test_sweetime.py test_export.py test_export_check.py'`
<!-- Runs from the repo root in a fresh sidecar worktree with nothing
     installed, CPU only (INTENT Constraints: `uv sync --extra cpu`; the
     devShell provides uv and the FHS loader). It is the M004 project Verify
     unchanged (frozen anchors: M001 coverage, eval.py neural-free/compare/
     full modes and the M004 timing ONNX, M001-M004 report and artifact
     tests, the fixed eval set) plus a small M005 tail: the smoke causal
     checkpoint (h_last off) that the chain already trains is exported with
     export.py into the git-ignored data/ tree; ~20 testvectors are generated
     from it with the hand-written sentences and the fetched Mozc data and
     re-checked offline; the committed `lattice_scorer/testvectors/` are
     re-checked; the parity/latency check runs on the smoke export; the
     env-gated tests then read the CLI outputs (named dynamic axes from the
     saved files, attachment keys, check.json pass). The whole suite
     (first pytest) includes test_m005_artifacts.py (committed real-model
     parity table, latency, and testvectors; E8, E9, N1) and
     test_m005_report.py. The real-checkpoint export, parity, testvector
     generation and latency are not rerun here: T004 commits their outputs
     (check.json/check.md and the gzip-compressed testvectors NN.json.gz,
     INTENT C1; never ONNX, checkpoints,
     Mozc files, or dataset text). The M005 tail adds a few minutes to the
     ~45 min M004 chain (tiny model, CPU). -->

## Config

- max_review_cycles: 3
- wave_budget: none
- review_panel: off
- finding_skeptics: off

## Wave 1 — risk burn-down

Goal: Prove on the committed code path that the trained causal model splits
into the spec §10.2 graphs without retraining (T001): `cand_encoder.onnx`
carries only the surface part of `CandidateEncoder` (cand_vec = `mlp` of the
pooled surface embedding, D = cand_hidden), `scorer.onnx` takes the raw Mozc
`node_cost` and standardizes it in-graph with the checkpoint's cost
statistics, concatenates the lid/rid embeddings, cost and unk itself, and
scores BOS/EOS rows exactly 0; both are exported with
`torch.onnx.export(dynamo=True)` and the saved files carry the named
dynamic axes `L`, `N` (scorer) and `N`, `S` (cand_encoder), read back from
`dim_param`, not assumed (E1). The same task writes the attachment JSON
(α, vocabulary, Mozc commit, pruning, dataset, normalization, identity
rules, cost mean/std, input limits, BOS/EOS rule, edge-score formula,
checkpoint identity) and cross-checks it against the loaded checkpoint (N5),
and the CLI rejects a missing checkpoint, an h_last checkpoint, and an
unwritable or out-of-`data/` destination with exit 2 and no partial files
(E11). Raw-cost parity against `LatticeScorer.forward(build_batch(...))` at
1e-4 (E5) and an N = 1 onnxruntime run are tested on tiny random models; the
coder also exports the real `m004-2m-causal` checkpoint by absolute path
once and records its `dim_param` listing and a spot parity in the task Log
(the inspect probe already showed ≤ 9.5e-6, so the wave confirms rather than
discovers). If the named axes cannot be kept or raw-cost parity fails, the
graph split or the cost input contract goes back to the user before wave 2.
Review depth: full

## Wave 2 — walking skeleton

Goal: The end-to-end M005 chain runs on a tiny checkpoint. The check command
(T002) compares onnxruntime CPU against PyTorch CPU fp32 for both graphs and
for the chained graphs over a committed case grid that differs from the
export example and includes N = 1, N = 2 (BOS/EOS only), L = 97 and
N ≥ 1000, every scorer case fed raw costs (E2, E10, N3), optionally adds one
row per testvector, measures single-thread p50/p95 latency of both graphs on
Mozc lattices of hand-written readings of length 10/20/40, and writes
`check.json` plus a Markdown table. The testvectors tool (T003) turns the
~20 hand-written sentences of `configs/testvectors.yaml` into one JSON file
each (input lattice, ONNX inputs, node scores from the checkpoint, edge
scores, Viterbi, path N-best top 5, marginals with the segmenter decisions
embedded per edge) and re-checks any directory of them offline from the
JSON alone at 1e-9, byte-identical on regeneration (E6, E7). T002 and T003
share no file and both depend only on T001; they run in parallel.
Review depth: full

## Wave 3 — real-model artifacts and report

Goal: First switch the testvector serialization to INTENT correction C1:
compact (unindented) JSON gzip-compressed with a fixed mtime and no file
name, one `NN.json.gz` per sentence, written and checked by
`lattice_scorer/src/lattice_scorer/testvectors.py` and read by
`load_testvectors` in `lattice_scorer/src/lattice_scorer/export/check.py`,
with the landed T002/T003 tests updated and E6 now pinning byte-identical
`.json.gz` regeneration (T004; content and checks unchanged). Then, in the
primary checkout's data (absolute paths), export
`m004-2m-causal`, generate and commit the 20 testvectors, run the check with
the testvectors added, and commit `reports/m005/check.json`/`check.md`
with an artifact test that checks the parity table, latency rows, named
axes, and every committed testvector offline (T004; E8, E9, N1). Then write
the M005 report, which doubles as the program's final report: summary,
parity table, attachment description, sweet-ime integration steps (input
assembly, DP reproduction), latency, and next decision points, with a test
against the committed artifacts (T005). T005 depends on T004. Committed
real-model evidence and the N3/N4 judgment prohibitions make this wave full.
Review depth: full

## Surface contract

### export.py CLI — T001

Criteria: SC1
Entry: from the repo root, `nix develop -c sh -c 'cd lattice_scorer && uv run python export.py --checkpoint data/runs/smoke-causal/checkpoint.pt --trainset-meta data/trainset/smoke/meta.json --out-dir data/export/smoke-causal'` after `uv sync --extra cpu`, `uv run python -m lattice_scorer.dict.fetch`, `uv run python -m lattice_scorer.trainset build --config configs/trainset-smoke.yaml`, and `uv run python train.py --config configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal` (all part of the project Verify chain); the real model, in the primary checkout, is `--checkpoint /home/yuta/Documents/fluenz/lattice_scorer/data/runs/m004-2m-causal/checkpoint.pt --trainset-meta reports/m004/trainset-2m-meta.json --out-dir data/export/m004-2m-causal`.
States: empty — not applicable (a checkpoint is required; an absent one is the error state); loading — stderr progress lines (checkpoint loaded with step and parameter count, each graph exported, the `dim_param` check, the attachment cross-check); error — exit 2 with one `error: ...` line naming the path or reason for a missing or unreadable checkpoint, an h_last checkpoint, a missing or mismatched trainset meta, or an out dir outside `data/`, not a directory, or not writable, and no new or partial file left in the out dir; exit 1 when the exporter, the `dim_param` check, or the attachment cross-check fails; success — exit 0 with exactly `cand_encoder.onnx`, `scorer.onnx`, and `attachment.json` in the out dir.
Walkthrough:
1. Run the Entry command; confirm exit 0 and that `ls data/export/smoke-causal` lists exactly `attachment.json`, `cand_encoder.onnx`, `scorer.onnx`.
2. Run `uv run python -c "from pathlib import Path; from lattice_scorer.export import dim_params; d=Path('data/export/smoke-causal'); print(dim_params(d/'cand_encoder.onnx')); print(dim_params(d/'scorer.onnx'))"`; confirm `surface_ids ('N', 'S')`, `surface_len ('N',)`, `cand_vec ('N', 32)` for the smoke model, and `tokens ('L',)`, `read_offset ()`, `node_start`/`node_end`/`node_lid`/`node_rid`/`node_cost`/`node_unk` `('N',)`, `cand_vec ('N', 32)`, `node_score ('N',)` — no `s0`-style or fixed node/token axis.
3. Rerun with `--checkpoint data/runs/smoke-causal-hlast/checkpoint.pt --trainset-meta data/trainset/smoke-parallel/meta.json --out-dir data/export/smoke-hlast`; confirm exit 2 naming h_last and that the out dir holds no file.
4. Rerun the Entry command with `--checkpoint data/runs/nope/checkpoint.pt`; confirm exit 2 naming the path. Rerun with `--out-dir reports/x` and with a read-only directory under `data/` (`chmod a-w`); confirm exit 2 and no file written.
5. Run `git ls-files lattice_scorer | grep -E '\.(onnx|pt)$'` at the reviewed commit; confirm no output (N2).
6. Open the committed real-model evidence `lattice_scorer/reports/m005/check.json` (T004): `metadata.dim_params` shows `L`/`N` for scorer and `N`/`S` for cand_encoder with `cand_vec ['N', 384]`.

### 出力される ONNX と付属ファイル — T001

Criteria: SC2
Entry: the three files in `lattice_scorer/data/export/smoke-causal/` written by the export.py Entry command above (real model: `data/export/m004-2m-causal/` in the primary checkout).
States: empty — before export the out dir has none of the three files; loading — not applicable (files appear only when the export completes and are moved into place at the end); error — after any failed export none of the three files is new or partial; success — `cand_encoder.onnx` and `scorer.onnx` load in onnxruntime with the §10.2 input/output names and `attachment.json` holds every `ATTACHMENT_KEYS` key in order.
Walkthrough:
1. Open `data/export/smoke-causal/attachment.json`; confirm the top-level keys are `format`, `checkpoint`, `model`, `alpha`, `vocab`, `mozc_commit`, `pruning`, `dataset`, `normalization`, `identity_nodes`, `unknown_nodes`, `cost_normalization`, `input_limits`, `bos_eos`, `edge_score`, `graphs` in that order.
2. Confirm `checkpoint.sha256` equals `sha256sum data/runs/smoke-causal/checkpoint.pt`, `checkpoint.step` equals the run's final step, `alpha` equals the checkpoint's `model.alpha`, `vocab.chars` equals the checkpoint vocabulary, `cost_normalization.mean`/`std` equal the checkpoint `cost_stats` with `in_graph: true`, `pruning` equals the `lattice` block of `data/trainset/smoke/meta.json`, `mozc_commit` is `40437a0731f6b358a5478b74f346e8c121c37342`, `input_limits` states 32 / 64 / 97 and the last-32-characters context rule, `bos_eos` states the node order and score 0, and `edge_score.formula` is `-alpha * conn_cost[prev.rid][next.lid]` computed by the caller.
3. Open both ONNX files in onnxruntime (`InferenceSession(..., providers=['CPUExecutionProvider'])`) and confirm `get_inputs()`/`get_outputs()` names and element types match `attachment.json` `graphs`.
4. Run `uv run python -m lattice_scorer.export.check --checkpoint data/runs/smoke-causal/checkpoint.pt --onnx-dir data/export/smoke-causal --out-dir data/export-check/smoke-causal`; confirm exit 0 and `"pass": true` — the raw-cost scorer rows match PyTorch.
5. In the committed `lattice_scorer/reports/m005/check.json`, confirm the real model's `alpha` 0.00123883…, `vocab_size` 8,516, `cost_mean` 7526.2387…, `cost_std` 7628.6738…, and an `attachment_sha256`.

### testvectors JSON — T004

Criteria: SC4
Entry: `lattice_scorer/testvectors/*.json.gz` at the reviewed commit, checked with `nix develop -c sh -c 'cd lattice_scorer && uv run python -m lattice_scorer.testvectors check --dir=testvectors'` (no Mozc data or checkpoint needed).
States: empty — `check` on a missing or empty directory exits 2 with `error: ...`; loading — one stderr line per file checked; error — a tampered file (for example one changed node score or a removed key) exits 1 naming the file and the failing field; success — exit 0 reporting 20 files ok.
Walkthrough:
1. Run the Entry command in a fresh checkout without `lattice_scorer/data/`; confirm exit 0 and 20 files; `git ls-files lattice_scorer/testvectors` lists exactly `01.json.gz` … `20.json.gz` and `du -cb` of them totals a few MB, not tens.
2. Run `gzip -lv` on one file (no original name, a fixed date) and `gzip -dc` it; confirm a single line of compact JSON (no indentation) with keys `format`, `id`, `model`, `left_context`, `reading`, `output`, `onnx_inputs`, `nodes`, `node_scores`, `edges`, `viterbi`, `nbest`, `marginals` in that order, UTF-8 characters (not `\u` escapes) with char ids in `onnx_inputs.tokens`/`surface_ids`, and `model.checkpoint_sha256` equal to `reports/m005/check.json` `metadata.checkpoint_sha256`.
3. Confirm `nbest` has at most 5 paths sorted by score with `nbest[0].path == viterbi.path`, every edge has `is_boundary`, and `marginals.first_segment` rows are sorted by `(end, surface)`.
4. Copy the directory to `data/tv-tamper/`, decompress one file, change one `node_scores` value by 1e-3, recompress it under the same name, run `check --dir=data/tv-tamper`; confirm exit 1 naming that file.
5. Find the vectors with an empty left context, a left context longer than 32 characters (its `tokens` start with the last 32 context characters), an identity node, and a single-segment Viterbi path.
6. Run `uv run pytest -rs tests/test_m005_artifacts.py` without `data/mozc`; confirm no skips.

## Intent coverage

| Criterion | Task | Acceptance |
|-----------|------|------------|
| SC1 | T001 | AC1 |
| SC2 | T001 | AC2 |
| SC3 | T002 | AC1 |
| SC3 | T004 | AC1 |
| SC4 | T003 | AC1 |
| SC4 | T004 | AC2 |
| SC5 | T005 | AC1 |

## Held-out checks

| Edge | Task | Test |
|------|------|------|
| E1 | T001 | lattice_scorer/tests/test_export.py::test_e1_named_dynamic_axes |
| E2 | T002 | lattice_scorer/tests/test_export_check.py::test_e2_boundary_cases_run_and_match |
| E3 | T001 | lattice_scorer/tests/test_export.py::test_e3_input_limits |
| E4 | T001 | lattice_scorer/tests/test_export.py::test_e4_bos_eos_rows_score_zero |
| E5 | T001 | lattice_scorer/tests/test_export.py::test_e5_raw_cost_matches_build_batch |
| E6 | T004 | lattice_scorer/tests/test_testvectors.py::test_e6_regeneration_is_byte_identical |
| E7 | T003 | lattice_scorer/tests/test_testvectors.py::test_e7_path_nbest_top5 |
| E8 | T004 | lattice_scorer/tests/test_m005_artifacts.py::test_e8_committed_vectors_check_without_mozc |
| E9 | T004 | lattice_scorer/tests/test_m005_artifacts.py::test_e9_dp_recomputed_within_1e9 |
| E10 | T002 | lattice_scorer/tests/test_export_check.py::test_e10_cpu_fp32_reference |
| E11 | T001 | lattice_scorer/tests/test_export.py::test_e11_bad_inputs_exit_2_without_files |

E12 is dismissed (human-read summary; T005 copies numbers from committed
artifacts and its test compares them). Prohibitions: N1 (criterion SC4) is
checked by T004's `test_m005_artifacts.py` through T003's
`evalset_collisions` against `lattice_scorer/evalsets/m002/manifest.tsv`;
N2 (criterion SC1) by the absence checks in T001's and T004's Verify; N5
(criterion SC2) by T001 AC2 (export-end cross-check, tested); N3 (judgment)
is in the Approach of T002 and T004; N4 (judgment) is in T005's Approach and
its report test.

## Docs audit queue

- DOCS-AUDIT User rulings rows 1 and 8 (`export.py`, `testvectors/`,
  `cand_encoder.onnx`, `scorer.onnx`, spec §10.3 testvectors; fix-code) are
  absorbed by T001 (export.py and both graphs) and T004 (committed
  `testvectors/`, as `NN.json.gz` per INTENT C1); the orchestrator sets each row's Planned field to `T001,
  T004` when this plan is approved.
- Row 19 (spec §12 M5: ONNX, attachment files, testvectors, onnxruntime vs
  PyTorch within 1e-4; fix-code) is absorbed by T004 (with T001-T003); set
  Planned to `T004`.
- Row 18 is accept-drift and is not planned.

## Dependency notes

- Wave 1: T001 alone (plan-invalidating risk: graph split, named dynamic
  axes, in-graph raw-cost standardization).
- T002 → T001: imports `CAND_ENCODER_FILE`, `SCORER_FILE`,
  `ATTACHMENT_FILE`, the I/O name tuples, `EXPORT_EXAMPLE`, `build_graphs`,
  `dim_params` from `lattice_scorer.export` / `lattice_scorer.export.graphs`,
  and `spec_inputs` from `lattice_scorer.export.inputs`; its tests export
  tiny models through `export_graphs`.
- T003 → T001: every testvector's `onnx_inputs` is `spec_inputs(...)`
  serialized (Interface contract); the tool imports `lattice_scorer.export.inputs`.
- T002 and T003 share no file. T002 reads testvector JSON only through the
  shape in the Interface contract (its tests write their own fixture), so it
  does not depend on T003.
- T004 → T001, T002, T003: it changes the T003 files
  (`lattice_scorer/src/lattice_scorer/testvectors.py`,
  `lattice_scorer/configs/testvectors.yaml`,
  `lattice_scorer/tests/test_testvectors.py`) and the T002 files
  (`lattice_scorer/src/lattice_scorer/export/check.py`,
  `lattice_scorer/tests/test_export_check.py`) for the gzip format of INTENT
  C1 (file overlap; its Verify runs both tasks' tests and every test their
  Verify runs), it runs `export.py`, `testvectors generate/check`,
  and `export.check --testvectors` on the real checkpoint, and its artifact
  test imports `check_vector`, `dump_vector`, `evalset_collisions`,
  `TESTVECTOR_KEYS` (T003) and `render_markdown`, `PARITY_KEYS`,
  `CHECK_LATENCY_KEYS`, `CHECK_METADATA_KEYS` (T002).
- T005 → T004: the report copies `lattice_scorer/reports/m005/check.md`
  tables and cites the committed testvectors. T005 → T001, T002, T003: its
  test imports `ATTACHMENT_KEYS`, `PARITY_TABLE_HEADER`/
  `LATENCY_TABLE_HEADER`, and `TESTVECTOR_KEYS`.
- Real checkpoint and Mozc data exist only in the primary checkout's
  git-ignored `/home/yuta/Documents/fluenz/lattice_scorer/data/`; only
  T004 (and T001's one recorded smoke export) read them, by absolute path.
  Every task Verify and the project Verify use tiny random-weight models,
  the smoke checkpoint the chain trains, and committed JSON.
- Must not break: no task edits `evaluation/latency.py`, `eval.py`,
  `evaluation/`, `model/`, `crf/`, `training/`, or any M001-M004 report,
  report test, or artifact test. T001's Verify runs `test_latency.py`,
  `test_model.py`, and `test_eval_full.py` (timing ONNX and model unchanged);
  T003's runs `test_crf_reference.py` and `test_segmenter.py`; T005's runs
  `test_m004_report.py`.
