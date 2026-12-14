---
id: T004
title: Switch testvectors to gzip-compressed compact JSON (.json.gz), then export m004-2m-causal, generate the 20 testvectors, run the parity and latency check on the real model, and commit the testvectors and check table with an offline artifact test
wave: 3
deps: [T001, T002, T003]
status: done
agent: build_T004
base: 59f52ba35202aba2589158d7bb5b7d6f8b3fa40a
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/testvectors.py
  - lattice_scorer/configs/testvectors.yaml
  - lattice_scorer/tests/test_testvectors.py
  - lattice_scorer/src/lattice_scorer/export/check.py
  - lattice_scorer/tests/test_export_check.py
  - lattice_scorer/testvectors/01.json.gz
  - lattice_scorer/testvectors/02.json.gz
  - lattice_scorer/testvectors/03.json.gz
  - lattice_scorer/testvectors/04.json.gz
  - lattice_scorer/testvectors/05.json.gz
  - lattice_scorer/testvectors/06.json.gz
  - lattice_scorer/testvectors/07.json.gz
  - lattice_scorer/testvectors/08.json.gz
  - lattice_scorer/testvectors/09.json.gz
  - lattice_scorer/testvectors/10.json.gz
  - lattice_scorer/testvectors/11.json.gz
  - lattice_scorer/testvectors/12.json.gz
  - lattice_scorer/testvectors/13.json.gz
  - lattice_scorer/testvectors/14.json.gz
  - lattice_scorer/testvectors/15.json.gz
  - lattice_scorer/testvectors/16.json.gz
  - lattice_scorer/testvectors/17.json.gz
  - lattice_scorer/testvectors/18.json.gz
  - lattice_scorer/testvectors/19.json.gz
  - lattice_scorer/testvectors/20.json.gz
  - lattice_scorer/reports/m005/check.json
  - lattice_scorer/reports/m005/check.md
  - lattice_scorer/tests/test_m005_artifacts.py
---

# T004 — Switch testvectors to gzip-compressed compact JSON (.json.gz), then export m004-2m-causal, generate the 20 testvectors, run the parity and latency check on the real model, and commit the testvectors and check table with an offline artifact test

## Context

The milestone's real-model work (INTENT SC3, SC4; SYNTHESIS Settled
"Real-model steps"), in the style of M004 T008: the trained checkpoint
(`m004-2m-causal`: 15,233,154 parameters, vocabulary 8,516, α 0.0012388,
cost mean 7526.24, std 7628.67, fp32) and the Mozc data exist only in the
primary checkout's git-ignored
`/home/yuta/Documents/fluenz/lattice_scorer/data/`, so every command takes
absolute paths there, and results are proven by committed artifacts: the
20 testvectors (`lattice_scorer/testvectors/*.json.gz`) and the check outputs
(`lattice_scorer/reports/m005/check.json`/`check.md`). The ONNX files and
`attachment.json` stay in `data/` (user ruling "ONNX はコミットしない
(推奨)"); `check.json` metadata carries their sha256s, the named axes, and
the checkpoint identity. CPU only (`uv sync --extra cpu`; E10). Never commit
ONNX, checkpoints, Mozc files, dataset text, or eval JSONL (LESSONS 002:
absence checks scoped to `git ls-files lattice_scorer`).

INTENT correction C1 (user ruling 「gzip 圧縮する (推奨)」 on testvector size:
indented JSON from the real model was 42.7 MB for 20 files, edges dominate;
compact JSON about 27 MB; compact plus gzip about 2 MB): SC4 now requires
`lattice_scorer/testvectors/*.json.gz`, each compact (unindented) JSON
gzip-compressed, and E6 requires a fixed gzip mtime and file name so that
regeneration gives byte-identical `.json.gz` files. The landed T003 tool
writes indented `NN.json` through `dump_vector` and `check_dir` globs
`*.json`; the landed T002 `load_testvectors` in
`lattice_scorer/src/lattice_scorer/export/check.py` reads `*.json`. This
task changes only their serialization (the content, `TESTVECTOR_KEYS`, key
order, number format, and every check stay as they are) before the
real-model run. Spec §10.3 names `testvectors/*.json`; per C1 only the
extension differs. SYNTHESIS Settled "Artifact location" says
`testvectors/*.json`; INTENT C1 outranks it (AGENTS.md authority order).

## Approach

- Serialization first (INTENT C1, E6), in
  `lattice_scorer/src/lattice_scorer/testvectors.py`: `dump_vector` becomes
  the compact payload, `compress_vector` and `read_vector` are added,
  `file_name` gives `NN.json.gz`, `generate` writes
  `compress_vector(dump_vector(data))` atomically, and `check_dir` plus the
  CLI's empty-directory check use `*.json.gz` (exact shapes in Interface
  contract). Use the standard-library `gzip` module with `mtime=0` and no
  file name; the compressed bytes depend on the zlib build, so `check_dir`
  proves canonical form on the decompressed payload and the gzip header
  fields (mtime, FNAME flag), while byte identity of the whole `.json.gz`
  is proven by regenerating in the same environment (E6 test and step 2
  below). Update the module docstring and the comment in
  `lattice_scorer/configs/testvectors.yaml` that name `NN.json`.
  `load_testvectors` in `lattice_scorer/src/lattice_scorer/export/check.py`
  reads `*.json.gz` (gunzip, then UTF-8 JSON) with the same errors; its
  help text and messages say `*.json.gz`.
- Update the landed tests to the new format without weakening them:
  `lattice_scorer/tests/test_testvectors.py` (file names `NN.json.gz`;
  `test_e6_regeneration_is_byte_identical` asserts byte-identical
  `.json.gz` on regeneration, gzip header mtime 0 and no file name, no
  indentation in the payload (no newline before the trailing one, no
  `": "`), UTF-8 characters with char ids, fixed key order and number
  format; `test_check_dir_names_files_and_canonical_bytes` keeps a
  non-canonical-payload case and adds a non-zero-mtime or named-header
  case) and `lattice_scorer/tests/test_export_check.py` (its testvector
  fixture writes `01.json.gz`). Keep every other T002/T003 assertion.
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
     `diff -r testvectors data/testvectors-regen` (E6; Log the empty diff
     and `du -cb testvectors/*.json.gz` total),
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
  - Also: exactly the 20 files `01.json.gz` … `20.json.gz` and no other
    file in `lattice_scorer/testvectors/`; for each, the gzip header has
    mtime 0 and no file name, key order is `TESTVECTOR_KEYS`, and
    `dump_vector(json.loads(payload)) == payload` for the decompressed
    payload (E6 on the committed set); every `model.checkpoint_sha256` equals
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
- `lattice_scorer.testvectors` CLI, run from `lattice_scorer/`: `uv run python -m lattice_scorer.testvectors generate --checkpoint CK --out-dir DIR [--sentences configs/testvectors.yaml] [--mozc-dir data/mozc] [--evalset-config configs/evalset.yaml]` (exit 0; exit 2 with `error: ...` for a missing checkpoint, Mozc file, or sentence file, an `h_last` checkpoint, or a sentence over the input limits) and `uv run python -m lattice_scorer.testvectors check --dir DIR [--manifest evalsets/m002/manifest.tsv]` (exit 0 when every file passes, 1 naming each failing file and reason, 2 for a missing DIR or one with no `*.json.gz` file). Module API: `TESTVECTOR_FORMAT = 1`; `TESTVECTOR_KEYS = ("format", "id", "model", "left_context", "reading", "output", "onnx_inputs", "nodes", "node_scores", "edges", "viterbi", "nbest", "marginals")`; `NBEST_K = 5`; `DP_TOLERANCE = 1e-9`; `TESTVECTOR_SUFFIX = ".json.gz"`; `dump_vector(data: Mapping) -> bytes` (canonical uncompressed payload, no indentation (INTENT C1): `json.dumps(..., ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"` in UTF-8, keys in `TESTVECTOR_KEYS` order, floats by `repr`, ints as ints); `compress_vector(payload: bytes) -> bytes` (deterministic gzip of the payload: header mtime 0, no file name, fixed compression level, so the same payload always gives the same `.json.gz` bytes; E6); `read_vector(path: Path) -> dict` (gunzip, then UTF-8 JSON); `check_vector(data: Mapping) -> list[str]` (empty = pass; DP recomputed with `lattice_scorer.crf.reference` from the JSON alone); `evalset_collisions(data: Mapping, manifest: Path) -> list[str]`; `check_dir(path: Path, manifest: Path) -> dict[str, list[str]]` (file name → problems, every `*.json.gz` in sorted order; a file that does not gunzip, whose payload is not `dump_vector(data)`, or whose gzip header carries a non-zero mtime or a file name is a problem). One file per sentence, `NN.json.gz` (`NN` = the two-digit `id`, 01-20), holding `compress_vector(dump_vector(data))`. Per-file shapes: `format` 1; `id` int; `model` `{checkpoint_sha256, step, alpha}` (sha256 of the checkpoint file bytes); `left_context`, `reading` (normalized), `output` (the hand-written expected conversion) strings; `onnx_inputs` = `SpecInputs` fields as JSON lists (`read_offset` an int); `nodes` list of `{start, end, surface, lid, rid, cost, is_unk}` in `Lattice.nodes` order; `node_scores` list of floats (the generating checkpoint's PyTorch CPU fp32 output, BOS/EOS 0.0); `edges` list of `{from, to, conn_cost, edge_score, is_boundary}` for every lattice edge (`to` in `starting_at(nodes[from].end)`), sorted by `(from, to)`, `edge_score = -alpha * conn_cost` in float64; `viterbi` `{path, score}`; `nbest` list of up to 5 `{path, score, surface}` from `reference.nbest`; `marginals` `{log_z, node, boundary, first_segment: [{end, surface, p}] sorted by (end, surface)}`.
- `lattice_scorer.export.check` CLI, run from `lattice_scorer/`: `uv run python -m lattice_scorer.export.check --checkpoint CK --onnx-dir DIR --out-dir OUT [--config configs/export-check.yaml] [--mozc-dir data/mozc] [--testvectors TVDIR] [--skip-latency]` (TVDIR: every `*.json.gz` testvector in sorted order, read by gunzip then UTF-8 JSON; exit 2 also for a TVDIR with no `*.json.gz` file) writes the two files `check.json` and `check.md` into OUT (OUT inside `lattice_scorer/data/`); exit 0 when every parity row passes, 1 when any row exceeds `PARITY_TOLERANCE` (both files still written, `pass: false`), 2 with `error: ...` for missing inputs, an `h_last` checkpoint, an `attachment.json` whose `checkpoint.sha256` differs from CK, a testvector whose `model.checkpoint_sha256` differs from CK, or OUT outside `data/`. Module constants: `CHECK_JSON = "check.json"`, `CHECK_MD = "check.md"`, `PARITY_KEYS = ("graph", "case", "L", "N", "S", "raw_cost", "reference", "max_abs_diff", "pass")`, `CHECK_LATENCY_KEYS = ("graph", "target_length", "reading_length", "num_nodes", "L", "p50_ms", "p95_ms", "warmup", "repeats", "intra_op_num_threads")`, `CHECK_METADATA_KEYS` (order; includes `checkpoint_sha256`, `step`, `alpha`, `vocab_size`, `cost_mean`, `cost_std`, `cand_encoder_sha256`, `scorer_sha256`, `attachment_sha256`, `dim_params`, `export_example`, `tolerance`, `reference`, `torch_version`, `onnxruntime_version`, `intra_op_num_threads`), `PARITY_TABLE_HEADER` and `LATENCY_TABLE_HEADER` (exact Markdown header lines in `check.md`), `render_markdown(report: Mapping) -> str`. `check.json` = `{"metadata": {...}, "parity": [row], "latency": [row], "pass": bool}`; `graph` in parity rows is `cand_encoder`, `scorer`, `chain` (cand_encoder.onnx → scorer.onnx), or `testvector` (chain on one testvector's `onnx_inputs` vs its `node_scores`); `reference` is `build_batch` (`LatticeScorer.forward(build_batch(...))` on CPU fp32), `graph-eager` (the PyTorch graph module), or `testvector`; `metadata.reference` is `"pytorch-cpu-fp32"`, `metadata.tolerance` 1e-4, `metadata.dim_params` `{cand_encoder: {...}, scorer: {...}}` from `dim_params`; latency rows have `graph` `cand_encoder` or `scorer` and `target_length` 10, 20, 40.
- Committed M005 artifacts (T004): `lattice_scorer/reports/m005/check.json` and `lattice_scorer/reports/m005/check.md` (byte copies of the `export.check` outputs for `m004-2m-causal`, run with `--testvectors testvectors` and latency); `lattice_scorer/testvectors/01.json.gz` … `lattice_scorer/testvectors/20.json.gz` (20 gzip-compressed compact JSON files from `testvectors generate` on `m004-2m-causal`); test `lattice_scorer/tests/test_m005_artifacts.py`.

## Intent coverage

- SC3
- SC4

## Acceptance criteria

1. SC3: `lattice_scorer/reports/m005/check.json` and `check.md` are the output of the check command on `m004-2m-causal` (CPU): every parity row of both graphs, their chain, and the 20 testvectors is within 1e-4, the scorer cases include N = 1, N = 2, L = 97, and N ≥ 1000 with raw costs and none equals the export example, and `test_m005_artifacts.py` verifies this from the committed files.
2. SC4: `lattice_scorer/testvectors/` holds 20 committed `NN.json.gz` files, each compact (unindented) JSON gzip-compressed (INTENT C1), generated from `m004-2m-causal` PyTorch output with input lattice, node scores, edge scores, Viterbi path, N-best, and marginals, and `uv run pytest` checks each against the Python reference applied to the JSON without Mozc data or the checkpoint. Held-out edges, each tested in `lattice_scorer/tests/test_m005_artifacts.py`: E8 — the marginals' boundary decisions (Mozc segmenter results) are embedded in each JSON, and the test runs without `data/mozc` and does not skip; E9 — testvector numbers (node scores, edge scores, Viterbi score, marginals) come from the CPU float64 reference and the test compares the recomputed DP within 1e-9. N1: no testvector's (reading, output) or N-best content hash appears in the eval-set manifest; the sentences are hand-written. E6 — tested in `lattice_scorer/tests/test_testvectors.py::test_e6_regeneration_is_byte_identical`: characters are UTF-8 JSON strings with char ids alongside, key order and number format (floats as JSON numbers, integers as integers) are fixed, the JSON is written without indentation and gzip-compressed with a fixed mtime and file name, so regeneration gives byte-identical `.json.gz` files.
3. `check.json` metadata records the real ONNX `dim_params` (`L`/`N`, `N`/`S`, D = 384), the sha256s of both ONNX files and `attachment.json`, and the checkpoint sha256, α, vocabulary size, and cost statistics, and every testvector's `model.checkpoint_sha256` equals it.
4. Regeneration of the testvectors from the same checkpoint was byte-identical `.json.gz` (recorded `diff -r` in the Log), and `testvectors check --dir testvectors` and `export.check --testvectors testvectors` read the `.json.gz` files; `test_testvectors.py`, `test_export_check.py`, `test_export.py`, `test_latency.py`, `test_crf_reference.py`, and `test_segmenter.py` still pass.
5. N2: no tracked file under `lattice_scorer/data/`, no tracked `.onnx`, `.pt`, or `.npz` (scope: HEAD `git ls-files lattice_scorer`).

## Verify

```bash
test -s lattice_scorer/tests/test_m005_artifacts.py && test -s lattice_scorer/reports/m005/check.json && test "$(git ls-files lattice_scorer/testvectors | grep -c '\.json\.gz$')" -eq 20 && test -z "$(git ls-files lattice_scorer/testvectors | grep -v '\.json\.gz$')" && nix develop -c sh -c 'uv sync --project lattice_scorer --extra cpu && uv run --project lattice_scorer pytest -rs lattice_scorer/tests/test_m005_artifacts.py lattice_scorer/tests/test_testvectors.py lattice_scorer/tests/test_export_check.py lattice_scorer/tests/test_export.py lattice_scorer/tests/test_latency.py lattice_scorer/tests/test_crf_reference.py lattice_scorer/tests/test_segmenter.py && cd lattice_scorer && uv run python -m lattice_scorer.testvectors check --dir=testvectors' && test -z "$(git ls-files lattice_scorer | grep -E '(^lattice_scorer/data/|\.onnx$|\.pt$|\.npz$)')"
```

Heavy: no

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build-repair (INTENT C1): gzip serialization of the testvectors added; files now `NN.json.gz` plus the T002/T003 code and tests that write and read them
- 2026-12-14 — build_T004 (coder, serial round on gsd-path/M005, base 59f52ba): implementation and real-model run.
  - Serialization (INTENT C1, E6): `testvectors.py` — `dump_vector` now compact (`separators=(",", ":")`, no indent); added `TESTVECTOR_SUFFIX = ".json.gz"`, `GZIP_LEVEL = 9`, `compress_vector` (`gzip.compress(..., compresslevel=9, mtime=0)`, no file name), `read_vector`, `read_payload`, `gzip_header_problems`; `file_name` → `NN.json.gz`; `generate` writes `compress_vector(dump_vector(data))` atomically; `check_dir` and the CLI empty-dir check glob `*.json.gz`; `check_dir` flags a file that does not gunzip, a non-canonical payload, a non-zero gzip mtime, or a stored file name. Docstring and `configs/testvectors.yaml` comment updated. `export/check.py` `load_testvectors` gunzips then reads UTF-8 JSON from `*.json.gz` (row case = file name without `.json.gz`, e.g. `01`), help/messages say `*.json.gz`.
  - Wave-2 reviewer note: `render_markdown` now adds a "References" legend under the parity table (`REFERENCE_NOTES` for `build_batch`, `graph-eager` (N = 1, no BOS/EOS so no Lattice), `testvector`); each row already names its reference; `test_m005_artifacts.py` asserts N = 1 rows use `graph-eager` and other synthetic rows `build_batch`.
  - Tests: `test_testvectors.py` (E6 asserts byte-identical `.json.gz` regeneration, gzip mtime 0 / no FNAME, `compress_vector(payload) == file`, no newline before the trailing one, no `": "`, `read_vector`; `check_dir` test keeps the non-canonical-payload case (indented JSON) and adds non-zero mtime, named header, and non-gzip cases); `test_export_check.py` (fixture writes gzip `01.json.gz`; new test: plain `*.json` dir and non-gzip file exit 2; legend asserted in check.md). New `tests/test_m005_artifacts.py` (13 tests, offline, no skips).
  - Step 1 23:54:59–23:55:03: `uv run python export.py --checkpoint $CK --trainset-meta reports/m004/trainset-2m-meta.json --out-dir data/export/m004-2m-causal` → exit 0 ("checkpoint …: step 62500, causal"; wrote cand_encoder.onnx 14,279,826 B sha256 a96b4420…5e46, scorer.onnx 60,251,831 B sha256 94067f3e…a374, attachment.json 116,131 B sha256 50ecd49e…ce8ac). dim_params: cand_encoder surface_ids [N,S], surface_len [N], cand_vec [N,384]; scorer tokens [L], read_offset [], node_start/node_end/node_lid/node_rid/node_cost/node_unk [N], cand_vec [N,384], node_score [N].
  - Step 2 23:55:11–23:55:40: `testvectors generate --checkpoint $CK --mozc-dir $MOZC --out-dir testvectors` exit 0 (14.4 s, max RSS 917 MiB; 20 sentences, 36–953 nodes, 139–42,593 edges), again with `--out-dir data/testvectors-regen` exit 0; `diff -r testvectors data/testvectors-regen` → empty, exit 0 (byte-identical). `du -cb testvectors/*.json.gz` total 2,052,181 B. `testvectors check --dir testvectors` → "20/20 testvectors pass", exit 0.
  - Step 3 23:55:47–23:56:06: `uv run python -m lattice_scorer.export.check --checkpoint $CK --onnx-dir data/export/m004-2m-causal --mozc-dir $MOZC --testvectors testvectors --out-dir data/export-check/m004-2m-causal` (with latency) → exit 0, max RSS 911 MiB; 36 parity rows all pass, max abs diff 1.717e-05 (scorer/chain n1200-dense); testvector rows max 1.526e-05. Latency p50/p95 ms (1 thread): cand_encoder 10: 1.137/1.158, 20: 1.890/1.921, 40: 4.329/4.400; scorer 10: 3.030/3.287, 20: 5.143/5.419, 40: 10.882/11.114. checkpoint_sha256 f40b5586…7aa3, alpha 0.0012388319, vocab 8516, cost mean 7526.2387 / std 7628.6738, torch 2.15.0+cpu, onnxruntime 1.32.0. `check.json`/`check.md` copied byte for byte (`cmp` equal) to `reports/m005/`.
  - Extra: env-gated real-output tests with `LATTICE_EXPORT_CHECK_JSON=reports/m005/check.json LATTICE_EXPORT_DIR=data/export/m004-2m-causal` → 12 passed.
  - Verify: `python3 -B ~/.claude/skills/path/scripts/dispatch_driver.py verify --repo /home/yuta/Documents/fluenz --task-id T004` → status pass, exit 0 (85 passed, 3 skipped — the pre-existing env-gated tests in test_export_check/test_export/test_segmenter; 20/20 testvectors pass). Not evidence; landing reruns.
  - Uncommitted, git-ignored outputs only under `lattice_scorer/data/` (export, export-check, testvectors-regen); no ONNX/checkpoint/Mozc/dataset file among changed paths.
- 2026-12-14 — orchestrator Verify (sidecar gsd-path-verify/task-t004-verify): pass, exit 0; output tail:
  ```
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
  20/20 testvectors pass
  ```
- 2026-12-14 — orchestrator regression Verify of T002 (sidecar gsd-path-verify/task-t004-verify): pass, exit 0; output tail:
  ```
  tests/test_export.py: 6 warnings
  tests/test_latency.py: 4 warnings
    /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t004-verify/lattice_scorer/.venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_onnx_program.py:486: UserWarning: # The axis name: N will not be used, since it shares the same shape constraints with another axis: N.
      rename_mapping = _dynamic_shapes.create_rename_mapping(
  
  tests/test_latency.py::test_e8_timing_onnx_parity_and_cases[causal]
  tests/test_latency.py::test_e8_timing_onnx_parity_and_cases[bidirectional]
  tests/test_latency.py::test_e8_timing_onnx_parity_and_cases[causal+h_last]
  tests/test_latency.py::test_injected_parity_failure_raises
    /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t004-verify/lattice_scorer/.venv/lib/python3.12/site-packages/torch/onnx/_internal/exporter/_onnx_program.py:486: UserWarning: # The axis name: T will not be used, since it shares the same shape constraints with another axis: T.
      rename_mapping = _dynamic_shapes.create_rename_mapping(
  
  -- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
  =========================== short test summary info ============================
  SKIPPED [1] lattice_scorer/tests/test_export_check.py:471: LATTICE_EXPORT_CHECK_JSON is not set (set by the project Verify to a CLI-produced check.json)
  SKIPPED [1] lattice_scorer/tests/test_export.py:538: set LATTICE_EXPORT_DIR to a CLI-produced export directory
  ================== 39 passed, 2 skipped, 16 warnings in 9.99s ==================
  warning: Git tree '/home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t004-verify' is dirty
  Resolved 54 packages in 1ms
  Checked 43 packages in 0.26ms
  ```
- 2026-12-14 — orchestrator regression Verify of T003 (sidecar gsd-path-verify/task-t004-verify): pass, exit 0; output tail:
  ```
  ============================= test session starts ==============================
  platform linux -- Python 3.12.13, pytest-9.2.0, pluggy-1.7.0
  rootdir: /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t004-verify/lattice_scorer
  configfile: pyproject.toml
  plugins: anyio-4.16.0
  collected 34 items
  
  lattice_scorer/tests/test_testvectors.py ...........                     [ 32%]
  lattice_scorer/tests/test_crf_reference.py .........                     [ 58%]
  lattice_scorer/tests/test_segmenter.py .............s                    [100%]
  
  =========================== short test summary info ============================
  SKIPPED [1] lattice_scorer/tests/test_segmenter.py:124: Mozc dictionary not downloaded: /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t004-verify/lattice_scorer/data/mozc/id.def is absent
  ======================== 33 passed, 1 skipped in 0.97s =========================
  warning: Git tree '/home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t004-verify' is dirty
  Resolved 54 packages in 1ms
  Checked 43 packages in 0.24ms
  ```
