---
id: T003
title: Build the testvectors tool that turns ~20 hand-written sentences into deterministic JSON vectors with lattice, ONNX inputs, node and edge scores, Viterbi, path N-best, and embedded-boundary marginals, and re-checks them offline
wave: 2
deps: [T001]
status: done
agent: build_T003
base: 8f6ab814d4358edf9e342d2790fbf6d8faf5fdb6
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/testvectors.py
  - lattice_scorer/configs/testvectors.yaml
  - lattice_scorer/tests/test_testvectors.py
---

# T003 — Build the testvectors tool that turns ~20 hand-written sentences into deterministic JSON vectors with lattice, ONNX inputs, node and edge scores, Viterbi, path N-best, and embedded-boundary marginals, and re-checks them offline

## Context

Spec §10.1/§10.3: sweet-ime (Rust) rebuilds the lattice and the DP itself;
~20 testvectors carry the input lattice, node scores, Viterbi path, N-best,
and marginals so the Rust side can be checked against the Python reference.
INTENT SC4 adds edge scores and requires `uv run pytest` to recompute each
vector's DP from the JSON with the Python reference without Mozc data or a
checkpoint; node scores come from the checkpoint's PyTorch output (T004
generates the committed set from `m004-2m-causal`). Settled rulings (E6-E9,
N1): UTF-8 JSON strings with char ids alongside, fixed key order and number
format, byte-identical regeneration; path N-best (`reference.nbest`, top 5,
ties by `path_order_key`), not the eval's distinct-surface N-best; the
segmenter boundary decisions needed by `reference.marginals` are embedded in
each JSON (the segmenter needs Mozc's `segmenter.def` and `id.def` from the
git-ignored data tree, absent in isolated checkouts); all numbers from CPU float64 reference DP, compared at
1e-9; sentences hand-written, never dataset text. Long boundary-free readings
blow up the first-bunsetsu table (`lattice_scorer/src/lattice_scorer/crf/firstseg.py` docstring), so keep
readings moderate.

## Approach

- Module `lattice_scorer/src/lattice_scorer/testvectors.py` with `main`
  (`python -m lattice_scorer.testvectors generate|check`). `generate` loads
  the checkpoint with `load_checkpoint_model(path, cpu)` (reject h_last,
  exit 2), the normalizer and lattice settings from `lattice_scorer/configs/evalset.yaml`
  (`load_evalset_config`, `load_normalizer`), Mozc with `load_mozc`
  (dictionary, connection matrix, POS) and `load_segmenter` from
  `--mozc-dir`, as `evaluation.load_resources` does; per sentence:
  normalize `input` to the reading, `build_lattice`, `pack_sample` without
  gold, node scores from `LatticeScorer.forward(build_batch([item], vocab,
  cost_stats, ctx_max_len))` on CPU fp32 under `no_grad` (single thread via
  `torch.set_num_threads(1)` for determinism), converted to Python floats;
  edge scores `-float(alpha) * conn_cost` in float64; Viterbi, `nbest(...,
  NBEST_K)`, and `marginals` from `lattice_scorer.crf.reference` with
  `LatticeScores` built from those numbers and `is_boundary` from the
  segmenter; `onnx_inputs` from T001's `spec_inputs`. A sentence exceeding
  the input limits (`InputError`) is exit 2 naming its id.
- Embedded boundaries (E8): store `is_boundary` per lattice edge; `check`
  rebuilds `Lattice`/`LatticeScores` and an `is_boundary(rid, lid)`
  lookup from the JSON alone (pairs `(nodes[from].rid, nodes[to].lid)`)
  and never imports or loads the segmenter, the Mozc files, or torch
  weights. `marginals` only calls `is_boundary` on edges between adjacent
  nodes, so the per-edge table is complete; assert that in `check`.
- `check_vector` verifies: keys and order equal `TESTVECTOR_KEYS`; the
  `nodes` form a valid `Lattice` (BOS first, EOS last) matching
  `onnx_inputs` (`node_start`/`node_end`/lid/rid/cost/unk equal the node
  fields, `surface_len` equals each surface's length, array shapes agree;
  char ids themselves are not re-derived because the check has no
  vocabulary); `edges` are
  exactly the lattice's edges; `edge_score == -alpha * conn_cost` within
  1e-9; recomputed Viterbi path equal and score within 1e-9; recomputed
  N-best paths equal in order and scores within 1e-9; recomputed marginals
  (`log_z`, node, boundary, first_segment set and values) within 1e-9;
  `dump_vector(data)` equals the file bytes (canonical form).
- N1 helper `evalset_collisions(data, manifest)`: compute
  `lattice_scorer.evalset.partition.content_hash(reading, s)` for `s` in
  the hand-written `output` and every N-best `surface`, and report any hash
  present in `lattice_scorer/evalsets/m002/manifest.tsv` `content_hash`. `check_dir` runs
  `check_vector` and `evalset_collisions` per `*.json` file in sorted
  order; `check` CLI exits 1 on any problem, printing `file: reason`.
- `lattice_scorer/configs/testvectors.yaml`: exactly 20 hand-written entries `{id,
  left_context, input, output}` (`id` 1-20) (input as typed kana; output the expected
  conversion written by hand), composed by you, not copied from any dataset
  or the eval set. Spread: readings from 2 to about 24 characters (keep
  every reading ≤ 24), at least 6 with an empty left context and at least
  6 with one, at least 1 whose left context is longer than 32 characters
  (truncation visible in `tokens`), at least 1 with a digit or Latin letter
  in the reading (identity node), at least 3 one-word inputs likely to be a
  single bunsetsu, and the rest everyday sentences. File names
  `NN.json` with `NN` = two-digit `id`.
- Determinism (E6): `dump_vector` is the only writer (`json.dumps(...,
  ensure_ascii=False, indent=2) + "\n"`, UTF-8, keys in contract order,
  ints as ints, floats via Python `repr`); edges sorted by `(from, to)`,
  `first_segment` by `(end, surface)`; no timestamps or absolute paths in
  the files. Write each file atomically. `--out-dir` may be the committed
  `testvectors/` or any directory under `data/`.
- Tests `lattice_scorer/tests/test_testvectors.py` (offline, CPU; a tiny
  random model saved as a checkpoint in `tmp_path`, synthetic lattices from
  a small fake dictionary or hand-built `Lattice` objects, a small
  `ConnectionMatrix`, and a hand-made `is_boundary` table; expose the
  per-sentence builder so tests need no Mozc files):
  - `test_e6_regeneration_is_byte_identical`: generating the same vectors
    twice gives identical bytes; characters are UTF-8 in the file (no `\u`
    escapes) with char ids in `onnx_inputs`; key order equals
    `TESTVECTOR_KEYS`; ints serialize as ints.
  - `test_e7_path_nbest_top5`: `nbest` equals `reference.nbest(..., 5)`
    paths in order (a lattice with tied path scores orders by
    `path_order_key`), `nbest[0].path == viterbi.path`, and it differs from
    the distinct-surface N-best on a lattice where two paths share a
    surface.
  - Also: `check_vector` passes on generated vectors and fails, naming the
    field, after tampering with a node score (beyond 1e-9), an edge's
    `is_boundary`, a marginal, or the key order; `check` runs with the
    segmenter loader monkeypatched to raise (proves no Mozc use);
    `evalset_collisions` reports a vector whose (reading, output) hash is
    planted in a temporary manifest; `lattice_scorer/configs/testvectors.yaml` has 20
    entries meeting the spread rules above (lengths, contexts, a > 32
    context, a digit/Latin character, ids unique).

## Interface contract

- `lattice_scorer.export.inputs`: `MAX_CONTEXT_CHARS = 32`, `MAX_READING_CHARS = 64`, `MAX_TOKENS = 97`; `class InputError(ValueError)`; `@dataclass(frozen=True) class SpecInputs` with NumPy fields `tokens` int64 `[L]`, `read_offset` int64 0-d, `node_start`, `node_end`, `node_lid`, `node_rid` int64 `[N]`, `node_cost` float32 `[N]` (raw Mozc cost), `node_unk` float32 `[N]`, `surface_ids` int64 `[N, S]` (S = max(1, longest surface), PAD 0), `surface_len` int64 `[N]`, and methods `cand_feed() -> dict[str, np.ndarray]` (keys `CAND_INPUTS`) and `scorer_feed(cand_vec: np.ndarray) -> dict[str, np.ndarray]` (keys `SCORER_INPUTS`); `spec_inputs(left_context: str, lattice: Lattice, vocab: Vocab, ctx_max_len: int = 32, max_reading_len: int = 64) -> SpecInputs`: tokens = `vocab.encode(left_context[-ctx_max_len:]) + [Vocab.SEP] + vocab.encode(lattice.reading)` (same as `model.features.context_tokens`), `read_offset = len(tokens) - len(lattice.reading)`, every node of `lattice.nodes` in order (BOS/EOS included), surfaces through `vocab.encode`; a reading longer than `max_reading_len` raises `InputError`.
- `lattice_scorer.testvectors` CLI, run from `lattice_scorer/`: `uv run python -m lattice_scorer.testvectors generate --checkpoint CK --out-dir DIR [--sentences configs/testvectors.yaml] [--mozc-dir data/mozc] [--evalset-config configs/evalset.yaml]` (exit 0; exit 2 with `error: ...` for a missing checkpoint, Mozc file, or sentence file, an `h_last` checkpoint, or a sentence over the input limits) and `uv run python -m lattice_scorer.testvectors check --dir DIR [--manifest evalsets/m002/manifest.tsv]` (exit 0 when every file passes, 1 naming each failing file and reason, 2 for a missing or empty DIR). Module API: `TESTVECTOR_FORMAT = 1`; `TESTVECTOR_KEYS = ("format", "id", "model", "left_context", "reading", "output", "onnx_inputs", "nodes", "node_scores", "edges", "viterbi", "nbest", "marginals")`; `NBEST_K = 5`; `DP_TOLERANCE = 1e-9`; `dump_vector(data: Mapping) -> bytes` (canonical serialization: `json.dumps(..., ensure_ascii=False, indent=2) + "\n"` in UTF-8, keys in `TESTVECTOR_KEYS` order); `check_vector(data: Mapping) -> list[str]` (empty = pass; DP recomputed with `lattice_scorer.crf.reference` from the JSON alone); `evalset_collisions(data: Mapping, manifest: Path) -> list[str]`; `check_dir(path: Path, manifest: Path) -> dict[str, list[str]]` (file name → problems, every `*.json` in sorted order). One file per sentence, `NN.json` (`NN` = the two-digit `id`, 01-20). Per-file shapes: `format` 1; `id` int; `model` `{checkpoint_sha256, step, alpha}` (sha256 of the checkpoint file bytes); `left_context`, `reading` (normalized), `output` (the hand-written expected conversion) strings; `onnx_inputs` = `SpecInputs` fields as JSON lists (`read_offset` an int); `nodes` list of `{start, end, surface, lid, rid, cost, is_unk}` in `Lattice.nodes` order; `node_scores` list of floats (the generating checkpoint's PyTorch CPU fp32 output, BOS/EOS 0.0); `edges` list of `{from, to, conn_cost, edge_score, is_boundary}` for every lattice edge (`to` in `starting_at(nodes[from].end)`), sorted by `(from, to)`, `edge_score = -alpha * conn_cost` in float64; `viterbi` `{path, score}`; `nbest` list of up to 5 `{path, score, surface}` from `reference.nbest`; `marginals` `{log_z, node, boundary, first_segment: [{end, surface, p}] sorted by (end, surface)}`.

## Intent coverage

- SC4

## Acceptance criteria

1. SC4 (tool): `testvectors generate` writes one JSON per hand-written sentence of `configs/testvectors.yaml` holding the input lattice, ONNX inputs, node scores from the checkpoint's PyTorch output, edge scores, Viterbi path, N-best, and marginals; `testvectors check` and `check_vector` recompute each vector's DP from the JSON with the Python reference, with no Mozc data or checkpoint. Held-out edges, each tested in `lattice_scorer/tests/test_testvectors.py`: E6 — characters are written as UTF-8 JSON strings with char ids alongside, the key order and number format (floats as JSON numbers, integers as integers) are fixed, and regeneration is byte-identical; E7 — N-best is the path N-best (`reference.nbest`, top 5, ties by `path_order_key`), not the distinct-surface N-best used in evaluation.
2. `configs/testvectors.yaml` holds exactly 20 hand-written entries with the spread in Approach (no dataset text); `evalset_collisions` reports any (reading, output or N-best surface) content hash present in `evalsets/m002/manifest.tsv`.
3. Boundary decisions used by the marginals are embedded per edge and `check` never loads Mozc files or the segmenter; tampering with a node score, an edge, a boundary flag, a marginal, or the key order makes `check_vector` fail naming the field.
4. `test_crf_reference.py` and `test_segmenter.py` still pass.

## Verify

```bash
test -s lattice_scorer/tests/test_testvectors.py && test -s lattice_scorer/configs/testvectors.yaml && nix develop -c sh -c 'uv sync --project lattice_scorer --extra cpu && uv run --project lattice_scorer pytest -rs lattice_scorer/tests/test_testvectors.py lattice_scorer/tests/test_crf_reference.py lattice_scorer/tests/test_segmenter.py'
```

Heavy: no

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T003: implemented `lattice_scorer/src/lattice_scorer/testvectors.py` (generate/check CLI; `TESTVECTOR_FORMAT`, `TESTVECTOR_KEYS`, `NBEST_K`, `DP_TOLERANCE`, `dump_vector`, `check_vector`, `evalset_collisions`, `check_dir`, per-sentence builders `build_vector`/`sentence_vector`; checkpoint via `export.load_model` (h_last → exit 2); Mozc/segmenter/torch imported only in the generate path; check rebuilds Lattice/LatticeScores/is_boundary lookup from JSON and flags missing or inconsistent embedded decisions), `lattice_scorer/configs/testvectors.yaml` (20 sentences written by hand for this task, readings 2-23 chars, 10 empty / 10 non-empty contexts, id 12 context > 32 chars, id 13 digit, id 14 Latin "PC", ids 1-4 one-word), `lattice_scorer/tests/test_testvectors.py` (11 tests, offline: tiny random checkpoint, tiny Mozc-format dir, hand-built tie lattice). Smoke (not evidence): random tiny checkpoint + primary's real `data/mozc` read-only → 20 files in ~14 s, regeneration `diff -r` empty, `check` exit 0, no evalset collisions. Observation for T004: with the contract's `indent=2` format and full edge lists, the 20 real-Mozc vectors total ~41 MB (largest ~5 MB, up to ~43k edges). Verify (`dispatch_driver.py verify --task-id T003`): pass, exit 0 (33 passed, 1 pre-existing Mozc-absent skip in test_segmenter.py).
- 2026-12-14 — orchestrator Verify (sidecar gsd-path-verify/task-t003-verify): pass, exit 0; output tail:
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
