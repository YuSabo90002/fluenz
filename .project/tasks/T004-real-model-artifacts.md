---
id: T004
title: Export m004-2m-causal, generate the 20 testvectors, run the parity and latency check on the real model, and commit the testvectors and check table with an offline artifact test
wave: 3
deps: [T001, T002, T003]
status: pending
agent: null
base: null
worktree: null
task_branch: null
files:
  - lattice_scorer/testvectors/01.json
  - lattice_scorer/testvectors/02.json
  - lattice_scorer/testvectors/03.json
  - lattice_scorer/testvectors/04.json
  - lattice_scorer/testvectors/05.json
  - lattice_scorer/testvectors/06.json
  - lattice_scorer/testvectors/07.json
  - lattice_scorer/testvectors/08.json
  - lattice_scorer/testvectors/09.json
  - lattice_scorer/testvectors/10.json
  - lattice_scorer/testvectors/11.json
  - lattice_scorer/testvectors/12.json
  - lattice_scorer/testvectors/13.json
  - lattice_scorer/testvectors/14.json
  - lattice_scorer/testvectors/15.json
  - lattice_scorer/testvectors/16.json
  - lattice_scorer/testvectors/17.json
  - lattice_scorer/testvectors/18.json
  - lattice_scorer/testvectors/19.json
  - lattice_scorer/testvectors/20.json
  - lattice_scorer/reports/m005/check.json
  - lattice_scorer/reports/m005/check.md
  - lattice_scorer/tests/test_m005_artifacts.py
---

# T004 — Export m004-2m-causal, generate the 20 testvectors, run the parity and latency check on the real model, and commit the testvectors and check table with an offline artifact test

## Context

The milestone's real-model work (INTENT SC3, SC4; SYNTHESIS Settled
"Real-model steps"), in the style of M004 T008: the trained checkpoint
(`m004-2m-causal`: 15,233,154 parameters, vocabulary 8,516, α 0.0012388,
cost mean 7526.24, std 7628.67, fp32) and the Mozc data exist only in the
primary checkout's git-ignored
`/home/yuta/Documents/fluenz/lattice_scorer/data/`, so every command takes
absolute paths there, and results are proven by committed artifacts: the
20 testvectors (`lattice_scorer/testvectors/*.json`) and the check outputs
(`lattice_scorer/reports/m005/check.json`/`check.md`). The ONNX files and
`attachment.json` stay in `data/` (user ruling "ONNX はコミットしない
(推奨)"); `check.json` metadata carries their sha256s, the named axes, and
the checkpoint identity. CPU only (`uv sync --extra cpu`; E10). Never commit
ONNX, checkpoints, Mozc files, dataset text, or eval JSONL (LESSONS 002:
absence checks scoped to `git ls-files lattice_scorer`).

## Approach

- Environment: `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && ...'`
  from the repo root of your checkout. Paths: `CK=/home/yuta/Documents/fluenz/lattice_scorer/data/runs/m004-2m-causal/checkpoint.pt`,
  `MOZC=/home/yuta/Documents/fluenz/lattice_scorer/data/mozc` (read only;
  if your checkout lacks `data/mozc`, pass `--mozc-dir $MOZC`). Outputs
  other than the committed files go under your checkout's git-ignored
  `lattice_scorer/data/`. Record each command, start/end time, and result
  in the Log.
- Order:
  1. `uv run python export.py --checkpoint $CK --trainset-meta reports/m004/trainset-2m-meta.json --out-dir data/export/m004-2m-causal`
     (exit 0; Log the stdout summary and `dim_params` of both files).
  2. `uv run python -m lattice_scorer.testvectors generate --checkpoint $CK --mozc-dir $MOZC --out-dir testvectors`,
     then again with `--out-dir data/testvectors-regen` and
     `diff -r testvectors data/testvectors-regen` (E6; Log the empty diff),
     then `uv run python -m lattice_scorer.testvectors check --dir testvectors` (exit 0).
  3. `uv run python -m lattice_scorer.export.check --checkpoint $CK --onnx-dir data/export/m004-2m-causal --mozc-dir $MOZC --testvectors testvectors --out-dir data/export-check/m004-2m-causal`
     (exit 0; no `--skip-latency`), then copy `check.json` and `check.md`
     byte for byte to `lattice_scorer/reports/m005/`.
  If a parity row exceeds 1e-4 or a testvector check fails on the real
  model, do not loosen tolerances or drop cases: stop and append
  `NEEDS-ORCHESTRATOR: <failure> — readings: <options>` to the Log.
- N3 (judgment prohibition) — Must not: 一致検証を、正規化済みのコストを入れた経路や、エクスポート時と同じ入力の形だけで済ませて、通ったように見せる.
  Detail: SC3 の表に、生のコストを入れた組と、エクスポート時と違う形の組があることを確かめる。
  The committed table comes from the default `lattice_scorer/configs/export-check.yaml`
  grid unchanged plus the 20 real Mozc-lattice testvector rows; the
  artifact test asserts raw costs and non-example shapes.
- Test `lattice_scorer/tests/test_m005_artifacts.py` (offline, committed
  files only, no `data/`, no checkpoint, no skips):
  - `check.json`: `pass` true; every parity row ≤ 1e-4; scorer or chain
    rows with N = 1, N = 2, L = 97, and N ≥ 1000; every scorer/chain/
    testvector row `raw_cost: true`; no row's shape equals
    `metadata.export_example`; at least 3 cand_encoder (N, S) rows;
    exactly one `testvector` row per committed testvector file;
    `metadata.reference == "pytorch-cpu-fp32"`, `tolerance == 1e-4`,
    `vocab_size == 8516`, `alpha`, `cost_mean`, `cost_std` equal the
    real-model values (to the digits in Context); `dim_params` show
    scorer `tokens ["L"]`, `node_score ["N"]`, `cand_vec ["N", 384]`,
    `read_offset []`, and cand_encoder `surface_ids ["N", "S"]`,
    `cand_vec ["N", 384]`; latency rows exist for both graphs at 10, 20,
    40 with `intra_op_num_threads == 1` and p50 ≤ p95; metadata keys
    follow `CHECK_METADATA_KEYS`, row keys `PARITY_KEYS` /
    `CHECK_LATENCY_KEYS`; `check.md` equals `render_markdown(check.json)`.
  - `test_e8_committed_vectors_check_without_mozc`: with
    `lattice_scorer.segmenter.load_segmenter` and
    `lattice_scorer.dict.loader.load_mozc` monkeypatched to raise, and no
    skip marker, `check_dir(testvectors, manifest)` returns no problem for
    all 20 files; every edge carries a boolean `is_boundary`.
  - `test_e9_dp_recomputed_within_1e9`: for each file, Viterbi path, N-best
    paths, and their scores, `log_z`, node and boundary marginals, and the
    first-segment table recomputed with `lattice_scorer.crf.reference`
    from the JSON match within `DP_TOLERANCE` (1e-9).
  - Also: exactly the 20 files `01.json` … `20.json`; key order `TESTVECTOR_KEYS` and
    `dump_vector(json.loads(bytes)) == bytes` for each (E6 on the committed
    set); every `model.checkpoint_sha256` equals
    `check.json` `metadata.checkpoint_sha256` and `alpha` equals
    `metadata.alpha`; N1: `evalset_collisions` empty for every file against
    `lattice_scorer/evalsets/m002/manifest.tsv`; spread: ≥ 6 vectors with
    an empty `left_context`, ≥ 6 with one, ≥ 1 whose `left_context` is
    longer than 32 characters and `onnx_inputs.read_offset == 33` (32
    context tokens + SEP, the truncation of E3), ≥ 1 with an identity node (`is_unk == 1` and a
    non-kana surface), ≥ 1 whose Viterbi path has no inner bunsetsu
    boundary (all `is_boundary` false on its path edges except at BOS/EOS),
    every `reading` ≤ 24 characters; `nbest[0].path == viterbi.path`.
- Commit only the files listed. Absence: no tracked file under
  `lattice_scorer/data/`, no tracked `.onnx`, `.pt`, `.npz`.

## Interface contract

- `export.py` CLI, run from `lattice_scorer/`: `uv run python export.py --checkpoint CK --trainset-meta META --out-dir DIR` (same as `uv run python -m lattice_scorer.export ...`). Writes exactly the three files `cand_encoder.onnx`, `scorer.onnx`, and `attachment.json` into DIR; DIR must resolve inside `lattice_scorer/data/` (`lattice_scorer.export.DATA_DIR`). Exit 0 on success; exit 2 with one `error: ...` line on stderr for a missing or unreadable checkpoint, an `h_last` checkpoint, a missing trainset meta or one whose `mozc_commit`/`dataset_revision`/`cost_stats`/`num_pos_ids`/`ctx_max_len` disagree with the checkpoint, or an out dir outside `data/`, not a directory, or not writable; exit 1 when export, the `dim_param` check, or the attachment cross-check fails. A non-zero exit leaves no new or partially written file in DIR.
- `lattice_scorer.testvectors` CLI, run from `lattice_scorer/`: `uv run python -m lattice_scorer.testvectors generate --checkpoint CK --out-dir DIR [--sentences configs/testvectors.yaml] [--mozc-dir data/mozc] [--evalset-config configs/evalset.yaml]` (exit 0; exit 2 with `error: ...` for a missing checkpoint, Mozc file, or sentence file, an `h_last` checkpoint, or a sentence over the input limits) and `uv run python -m lattice_scorer.testvectors check --dir DIR [--manifest evalsets/m002/manifest.tsv]` (exit 0 when every file passes, 1 naming each failing file and reason, 2 for a missing or empty DIR). Module API: `TESTVECTOR_FORMAT = 1`; `TESTVECTOR_KEYS = ("format", "id", "model", "left_context", "reading", "output", "onnx_inputs", "nodes", "node_scores", "edges", "viterbi", "nbest", "marginals")`; `NBEST_K = 5`; `DP_TOLERANCE = 1e-9`; `dump_vector(data: Mapping) -> bytes` (canonical serialization: `json.dumps(..., ensure_ascii=False, indent=2) + "\n"` in UTF-8, keys in `TESTVECTOR_KEYS` order); `check_vector(data: Mapping) -> list[str]` (empty = pass; DP recomputed with `lattice_scorer.crf.reference` from the JSON alone); `evalset_collisions(data: Mapping, manifest: Path) -> list[str]`; `check_dir(path: Path, manifest: Path) -> dict[str, list[str]]` (file name → problems, every `*.json` in sorted order). One file per sentence, `NN.json` (`NN` = the two-digit `id`, 01-20). Per-file shapes: `format` 1; `id` int; `model` `{checkpoint_sha256, step, alpha}` (sha256 of the checkpoint file bytes); `left_context`, `reading` (normalized), `output` (the hand-written expected conversion) strings; `onnx_inputs` = `SpecInputs` fields as JSON lists (`read_offset` an int); `nodes` list of `{start, end, surface, lid, rid, cost, is_unk}` in `Lattice.nodes` order; `node_scores` list of floats (the generating checkpoint's PyTorch CPU fp32 output, BOS/EOS 0.0); `edges` list of `{from, to, conn_cost, edge_score, is_boundary}` for every lattice edge (`to` in `starting_at(nodes[from].end)`), sorted by `(from, to)`, `edge_score = -alpha * conn_cost` in float64; `viterbi` `{path, score}`; `nbest` list of up to 5 `{path, score, surface}` from `reference.nbest`; `marginals` `{log_z, node, boundary, first_segment: [{end, surface, p}] sorted by (end, surface)}`.
- `lattice_scorer.export.check` CLI, run from `lattice_scorer/`: `uv run python -m lattice_scorer.export.check --checkpoint CK --onnx-dir DIR --out-dir OUT [--config configs/export-check.yaml] [--mozc-dir data/mozc] [--testvectors TVDIR] [--skip-latency]` writes the two files `check.json` and `check.md` into OUT (OUT inside `lattice_scorer/data/`); exit 0 when every parity row passes, 1 when any row exceeds `PARITY_TOLERANCE` (both files still written, `pass: false`), 2 with `error: ...` for missing inputs, an `h_last` checkpoint, an `attachment.json` whose `checkpoint.sha256` differs from CK, a testvector whose `model.checkpoint_sha256` differs from CK, or OUT outside `data/`. Module constants: `CHECK_JSON = "check.json"`, `CHECK_MD = "check.md"`, `PARITY_KEYS = ("graph", "case", "L", "N", "S", "raw_cost", "reference", "max_abs_diff", "pass")`, `CHECK_LATENCY_KEYS = ("graph", "target_length", "reading_length", "num_nodes", "L", "p50_ms", "p95_ms", "warmup", "repeats", "intra_op_num_threads")`, `CHECK_METADATA_KEYS` (order; includes `checkpoint_sha256`, `step`, `alpha`, `vocab_size`, `cost_mean`, `cost_std`, `cand_encoder_sha256`, `scorer_sha256`, `attachment_sha256`, `dim_params`, `export_example`, `tolerance`, `reference`, `torch_version`, `onnxruntime_version`, `intra_op_num_threads`), `PARITY_TABLE_HEADER` and `LATENCY_TABLE_HEADER` (exact Markdown header lines in `check.md`), `render_markdown(report: Mapping) -> str`. `check.json` = `{"metadata": {...}, "parity": [row], "latency": [row], "pass": bool}`; `graph` in parity rows is `cand_encoder`, `scorer`, `chain` (cand_encoder.onnx → scorer.onnx), or `testvector` (chain on one testvector's `onnx_inputs` vs its `node_scores`); `reference` is `build_batch` (`LatticeScorer.forward(build_batch(...))` on CPU fp32), `graph-eager` (the PyTorch graph module), or `testvector`; `metadata.reference` is `"pytorch-cpu-fp32"`, `metadata.tolerance` 1e-4, `metadata.dim_params` `{cand_encoder: {...}, scorer: {...}}` from `dim_params`; latency rows have `graph` `cand_encoder` or `scorer` and `target_length` 10, 20, 40.
- Committed M005 artifacts (T004): `lattice_scorer/reports/m005/check.json` and `lattice_scorer/reports/m005/check.md` (byte copies of the `export.check` outputs for `m004-2m-causal`, run with `--testvectors testvectors` and latency); `lattice_scorer/testvectors/01.json` … `lattice_scorer/testvectors/20.json` (20 files from `testvectors generate` on `m004-2m-causal`); test `lattice_scorer/tests/test_m005_artifacts.py`.

## Intent coverage

- SC3
- SC4

## Acceptance criteria

1. SC3: `lattice_scorer/reports/m005/check.json` and `check.md` are the output of the check command on `m004-2m-causal` (CPU): every parity row of both graphs, their chain, and the 20 testvectors is within 1e-4, the scorer cases include N = 1, N = 2, L = 97, and N ≥ 1000 with raw costs and none equals the export example, and `test_m005_artifacts.py` verifies this from the committed files.
2. SC4: `lattice_scorer/testvectors/` holds 20 committed JSON files generated from `m004-2m-causal` PyTorch output with input lattice, node scores, edge scores, Viterbi path, N-best, and marginals, and `uv run pytest` checks each against the Python reference applied to the JSON without Mozc data or the checkpoint. Held-out edges, each tested in `lattice_scorer/tests/test_m005_artifacts.py`: E8 — the marginals' boundary decisions (Mozc segmenter results) are embedded in each JSON, and the test runs without `data/mozc` and does not skip; E9 — testvector numbers (node scores, edge scores, Viterbi score, marginals) come from the CPU float64 reference and the test compares the recomputed DP within 1e-9. N1: no testvector's (reading, output) or N-best content hash appears in the eval-set manifest; the sentences are hand-written.
3. `check.json` metadata records the real ONNX `dim_params` (`L`/`N`, `N`/`S`, D = 384), the sha256s of both ONNX files and `attachment.json`, and the checkpoint sha256, α, vocabulary size, and cost statistics, and every testvector's `model.checkpoint_sha256` equals it.
4. Regeneration of the testvectors from the same checkpoint was byte-identical (recorded `diff -r` in the Log).
5. N2: no tracked file under `lattice_scorer/data/`, no tracked `.onnx`, `.pt`, or `.npz` (scope: HEAD `git ls-files lattice_scorer`).

## Verify

```bash
test -s lattice_scorer/tests/test_m005_artifacts.py && test -s lattice_scorer/reports/m005/check.json && test "$(git ls-files lattice_scorer/testvectors | grep -c '\.json$')" -eq 20 && nix develop -c sh -c 'uv sync --project lattice_scorer --extra cpu && uv run --project lattice_scorer pytest -rs lattice_scorer/tests/test_m005_artifacts.py lattice_scorer/tests/test_testvectors.py lattice_scorer/tests/test_export_check.py' && test -z "$(git ls-files lattice_scorer | grep -E '(^lattice_scorer/data/|\.onnx$|\.pt$|\.npz$)')"
```

Heavy: no

## Log

- 2026-12-14 — created by planner
