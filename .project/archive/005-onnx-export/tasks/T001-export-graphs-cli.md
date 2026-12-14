---
id: T001
title: Export the trained causal model as spec §10.2 cand_encoder.onnx and scorer.onnx with named dynamic axes, in-graph raw-cost standardization, and a cross-checked attachment JSON through export.py
wave: 1
deps: []
status: done
agent: build_T001
base: 293a390f91107c90f160bef88dbbc71045fb0efa
worktree: null
task_branch: null
files:
  - lattice_scorer/export.py
  - lattice_scorer/src/lattice_scorer/export/__init__.py
  - lattice_scorer/src/lattice_scorer/export/__main__.py
  - lattice_scorer/src/lattice_scorer/export/graphs.py
  - lattice_scorer/src/lattice_scorer/export/inputs.py
  - lattice_scorer/src/lattice_scorer/export/attachment.py
  - lattice_scorer/tests/test_export.py
---

# T001 — Export the trained causal model as spec §10.2 cand_encoder.onnx and scorer.onnx with named dynamic axes, in-graph raw-cost standardization, and a cross-checked attachment JSON through export.py

## Context

Spec §10.2 splits inference into `cand_encoder.onnx` (surface char ids +
length → context-free candidate vector) and `scorer.onnx` (`tokens`,
`read_offset`, `node_start`, `node_end`, `cand_vec`, `node_lid`, `node_rid`,
`node_cost`, `node_unk` → `node_score`) with dynamic L and N, plus α and the
attachment files (§10.3). The code's `CandidateEncoder.forward` already
concatenates lid/rid embeddings, standardized cost and unk onto the surface
MLP output, so the split cuts inside it: `cand_vec` is only
`mlp(masked mean-pooled surface embedding)` (D = `cand_hidden`, 384 for
`m004-2m-causal`), and the lid/rid embeddings, cost and unk move into
`scorer.onnx` (SYNTHESIS Settled "Graph split"; evidence-codebase.md). The
user ruled that `scorer.onnx` takes the raw Mozc cost and standardizes it
in-graph with the checkpoint `cost_stats` (mean 7526.2387, std 7628.6738
for `m004-2m-causal`), that BOS/EOS rows are passed and scored 0 in-graph,
that ONNX and the attachment go only to git-ignored `lattice_scorer/data/`,
and that h_last checkpoints are rejected (INTENT User rulings, E4, E5, E11,
N2). No retraining, no model change; built from existing modules and
parameters. This wave also burns the roadmap risk that N is baked into a
constant: the axis names are read back from the saved files (E1).

## Approach

- New package `lattice_scorer/src/lattice_scorer/export/` and a thin root
  wrapper `lattice_scorer/export.py` in the style of `train.py`/`eval.py`
  (docstring with usage, `sys.exit(main())`). Module docstrings cite spec
  §10.2-§10.3, SYNTHESIS Settled items, and INTENT ids, as the codebase does.
- Graphs (`graphs.py`): wrap the loaded `LatticeScorer`'s own submodules
  and parameters (`char_embedding`, `candidate_encoder.mlp`,
  `candidate_encoder.lid_embedding`/`rid_embedding`, `encoder`,
  `node_mlp`) on CPU in fp32 eval mode (copy, as
  `evaluation/latency.py:timing_graph` does). The scorer takes a single
  sample with no batch axis and no mask: add the batch axis inside the
  graph and pass an all-true key mask to `ReadingEncoder`. Reuse
  `LatticeScorer.score_nodes` where it fits rather than duplicating the
  concatenation order; the order must equal `CandidateEncoder.forward`'s
  (`mlp`, lid, rid, cost, unk) followed after the three hidden parts, as in
  `LatticeScorer.forward`. Mean/std become fp32 constants in the graph.
  BOS/EOS: gather with index 0 where `node_start == node_end` (EOS at
  `read_offset + n` would be out of range), then `where(end > start, raw, 0)`.
- Export (`__init__.py`): `torch.onnx.export(dynamo=True)` with
  `torch.export.Dim` named `L` (max = `model.encoder.num_positions`), `N`,
  `S`, `external_data=False`, on an example of `EXPORT_EXAMPLE` shape; run
  the export with the CPU torch build (`uv sync --extra cpu`). Pitfalls
  (evidence-codebase.md): the exporter may warn "axis name … will not be
  used" and rename axes, and `Dim(min=2)` is required for tracing, yet an
  N = 1 input must still run in onnxruntime — so after saving, read every
  input/output shape with `onnx.load` (`dim_param`/`dim_value`) and fail
  with exit 1 unless they equal the contract; test N = 1 in onnxruntime.
  If the exporter will not keep the names, a post-save rename of the
  symbolic dims in the ONNX graph is acceptable only if onnxruntime still
  runs every tested shape; record which path was needed in the Log.
- Attachment (`attachment.py`): join the checkpoint (`load_checkpoint` /
  `build_model` from `lattice_scorer.training.checkpoint`; config, vocab,
  `cost_stats`, `num_pos_ids`, `step`, `mozc_commit`, `dataset_revision`,
  `subsets`), the `--trainset-meta` JSON (the committed
  `lattice_scorer/reports/m004/trainset-2m-meta.json` for the real model —
  it has no `charset`; the smoke trainset's `meta.json` in the git-ignored data tree has one),
  `lattice_scorer/configs/normalization.yaml` (`version`, sha256 compared with the meta's
  `normalization_table_sha256`), and fixed rule text for identity and
  unknown nodes taken from the `lattice_scorer/src/lattice_scorer/lattice/build.py` docstring. Before writing,
  the meta's `mozc_commit`, `dataset_revision`, `cost_stats`,
  `num_pos_ids`, and `ctx_max_len` must equal the checkpoint's (exit 2
  naming the key). N5 (criterion SC2): at the end of export, re-read the
  written `attachment.json` and compare `alpha`, `vocab.chars`,
  `cost_normalization.mean`/`std`, `checkpoint.sha256`/`step` against the
  loaded checkpoint; any difference is exit 1 and removes the outputs.
- Inputs (`inputs.py`): `spec_inputs` mirrors `model.features.context_tokens`
  and `build_batch` exactly (context = last `ctx_max_len` characters, SEP
  id 2, reading; nodes in `Lattice.nodes` order; surfaces via
  `vocab.encode`, unknown characters → UNK 1). E3: readings longer than 64
  raise `InputError`; L > 97 is outside the graph's range and is stated in
  `attachment.json` `input_limits.over_limit`, not silently accepted.
- Output and errors (E11, N2): `--out-dir` must resolve inside
  `lattice_scorer/data/` (`DATA_DIR`, monkeypatchable like
  `sweetime.DATA_DIR`); write all three files into a temporary directory
  beside the target first and move them into place only after the
  `dim_param` and N5 checks pass; remove the temporary directory on any
  failure. Exceptions map to exit codes the way `sweetime.py` and
  `evaluation` do (`error: ...` on stderr). Rerunning with the same out dir
  replaces the three files.
- Real-model smoke (risk burn-down, not part of Verify): after the tests
  pass, run `nix develop -c sh -c 'cd lattice_scorer && uv run python export.py --checkpoint /home/yuta/Documents/fluenz/lattice_scorer/data/runs/m004-2m-causal/checkpoint.pt --trainset-meta reports/m004/trainset-2m-meta.json --out-dir data/export/m004-2m-causal'`
  in your checkout and append to the Log the `dim_params` of both files and
  one spot onnxruntime-vs-`build_batch` max |diff| on a synthetic lattice
  with raw costs. Commit nothing from `data/`.
- Tests (`lattice_scorer/tests/test_export.py`, offline, CPU, tiny random
  models built from `DEFAULT_MODEL_CONFIG` like `lattice_scorer/tests/test_latency.py`,
  saved with `save_checkpoint` into `tmp_path`, synthetic `Lattice`
  objects packed with `pack_sample` and a small `ConnectionMatrix`, tiny
  trainset meta JSON written in the test; `DATA_DIR` monkeypatched to a
  `tmp_path` directory):
  - `test_e1_named_dynamic_axes`: `dim_params` of the saved files equal the
    contract exactly (`L`, `N`, `S` strings; `cand_vec` second axis the int
    `cand_hidden`; `read_offset` `()`), and onnxruntime runs the saved
    scorer at shapes other than the export example, including N = 1.
  - `test_e3_input_limits`: a 40-character left context keeps its last 32
    characters; a 64-character reading with a 32-character context gives
    L = 97; a 65-character reading raises `InputError`; `attachment.json`
    `input_limits` states 32, 64, 97 and the truncation rule.
  - `test_e4_bos_eos_rows_score_zero`: BOS/EOS rows (first and last, start
    == end, EOS at the reading end) come out exactly 0.0 from onnxruntime,
    including an empty-reading lattice (N = 2).
  - `test_e5_raw_cost_matches_build_batch`: `cand_encoder.onnx` →
    `scorer.onnx` fed `spec_inputs` (raw costs) matches
    `LatticeScorer.forward(build_batch([item], vocab, cost_stats, ctx_max_len))`
    node scores within 1e-4 for a lattice with a non-empty context, unk
    and multi-character nodes; and the same lattice with pre-standardized
    costs fed to the scorer does not match (proves standardization is
    in-graph).
  - `test_e11_bad_inputs_exit_2_without_files`: `main([...])` returns 2
    with `error:` naming the problem for a missing checkpoint path, an
    h_last checkpoint, an out dir outside `DATA_DIR`, an out dir that is a
    file, and a read-only out dir; afterwards the target holds no new file.
  - Also: the attachment keys/values and the N5 cross-check (tamper with
    the written attachment through a monkeypatched writer → exit 1, outputs
    removed); a meta whose `cost_stats` differ → exit 2; the CLI wrapper
    `export.py --help` runs.
  - Env-gated (skip unless `LATTICE_EXPORT_DIR` is set, like
    `LATTICE_FULL_JSON` in `test_eval_full.py`): the CLI output directory
    from the project Verify has exactly the three files, `dim_params` match
    the contract, and `attachment.json` keys follow `ATTACHMENT_KEYS`.

## Interface contract

- `export.py` CLI, run from `lattice_scorer/`: `uv run python export.py --checkpoint CK --trainset-meta META --out-dir DIR` (same as `uv run python -m lattice_scorer.export ...`). Writes exactly the three files `cand_encoder.onnx`, `scorer.onnx`, and `attachment.json` into DIR; DIR must resolve inside `lattice_scorer/data/` (`lattice_scorer.export.DATA_DIR`). Exit 0 on success; exit 2 with one `error: ...` line on stderr for a missing or unreadable checkpoint, an `h_last` checkpoint, a missing trainset meta or one whose `mozc_commit`/`dataset_revision`/`cost_stats`/`num_pos_ids`/`ctx_max_len` disagree with the checkpoint, or an out dir outside `data/`, not a directory, or not writable; exit 1 when export, the `dim_param` check, or the attachment cross-check fails. A non-zero exit leaves no new or partially written file in DIR.
- `lattice_scorer.export` constants: `CAND_ENCODER_FILE = "cand_encoder.onnx"`, `SCORER_FILE = "scorer.onnx"`, `ATTACHMENT_FILE = "attachment.json"`, `CAND_INPUTS = ("surface_ids", "surface_len")`, `CAND_OUTPUT = "cand_vec"`, `SCORER_INPUTS = ("tokens", "read_offset", "node_start", "node_end", "cand_vec", "node_lid", "node_rid", "node_cost", "node_unk")`, `SCORER_OUTPUT = "node_score"`, `EXPORT_EXAMPLE = {"cand_encoder": {"N": 40, "S": 4}, "scorer": {"L": 24, "N": 40}}`. ONNX I/O (fp32 graphs): `surface_ids` int64 `[N, S]` (PAD 0 past the length), `surface_len` int64 `[N]` → `cand_vec` float32 `[N, D]` (D = `cand_hidden`, 384 for `m004-2m-causal`); `tokens` int64 `[L]`, `read_offset` int64 `[]` (0-d; token index of reading position 0), `node_start`/`node_end` int64 `[N]` (reading positions, `Lattice.nodes` order with BOS first and EOS last), `cand_vec` float32 `[N, D]`, `node_lid`/`node_rid` int64 `[N]`, `node_cost` float32 `[N]` (raw Mozc cost), `node_unk` float32 `[N]` (0.0/1.0) → `node_score` float32 `[N]`. Named dynamic axes in the saved files: `N`, `S` (cand_encoder), `L`, `N` (scorer).
- `lattice_scorer.export.graphs`: `CandEncoderGraph(model: LatticeScorer)` and `ScorerGraph(model: LatticeScorer, cost_stats: CostStats)` are `nn.Module`s whose `forward` takes the `CAND_INPUTS` / `SCORER_INPUTS` tensors in order and returns `cand_vec` / `node_score`; `build_graphs(loaded: LoadedModel) -> tuple[CandEncoderGraph, ScorerGraph]` returns CPU fp32 eval-mode copies (raises `lattice_scorer.export.ExportError` for `h_last`). `cand_vec` equals the first `cand_hidden` columns of `LatticeScorer.candidate_vectors` (the `mlp` of the masked mean-pooled surface embedding; length 0 pools to zeros). `node_score[i]` is `node_mlp(concat(h_s, h_e, h_e - h_s, cand_vec[i], lid_emb[node_lid[i]], rid_emb[node_rid[i]], (node_cost[i] - mean) / std, node_unk[i]))` with `h_s` the hidden state at token `read_offset + node_start[i]` and `h_e` at `read_offset + node_end[i] - 1`, for `node_start[i] < node_end[i]`; exactly 0.0 where `node_start[i] == node_end[i]` (BOS/EOS, gather index clamped so it is never out of range); `mean`/`std` are the checkpoint `cost_stats` baked as constants. `lattice_scorer.export.export_graphs(loaded: LoadedModel, out_dir: Path) -> dict[str, Path]` writes both files; `lattice_scorer.export.dim_params(path: Path) -> dict[str, tuple[str | int, ...]]` reads every graph input and output of a saved ONNX file (`dim_param` string or `dim_value` int per axis; `()` for 0-d).
- `lattice_scorer.export.inputs`: `MAX_CONTEXT_CHARS = 32`, `MAX_READING_CHARS = 64`, `MAX_TOKENS = 97`; `class InputError(ValueError)`; `@dataclass(frozen=True) class SpecInputs` with NumPy fields `tokens` int64 `[L]`, `read_offset` int64 0-d, `node_start`, `node_end`, `node_lid`, `node_rid` int64 `[N]`, `node_cost` float32 `[N]` (raw Mozc cost), `node_unk` float32 `[N]`, `surface_ids` int64 `[N, S]` (S = max(1, longest surface), PAD 0), `surface_len` int64 `[N]`, and methods `cand_feed() -> dict[str, np.ndarray]` (keys `CAND_INPUTS`) and `scorer_feed(cand_vec: np.ndarray) -> dict[str, np.ndarray]` (keys `SCORER_INPUTS`); `spec_inputs(left_context: str, lattice: Lattice, vocab: Vocab, ctx_max_len: int = 32, max_reading_len: int = 64) -> SpecInputs`: tokens = `vocab.encode(left_context[-ctx_max_len:]) + [Vocab.SEP] + vocab.encode(lattice.reading)` (same as `model.features.context_tokens`), `read_offset = len(tokens) - len(lattice.reading)`, every node of `lattice.nodes` in order (BOS/EOS included), surfaces through `vocab.encode`; a reading longer than `max_reading_len` raises `InputError`.
- `lattice_scorer.export.attachment.ATTACHMENT_KEYS = ("format", "checkpoint", "model", "alpha", "vocab", "mozc_commit", "pruning", "dataset", "normalization", "identity_nodes", "unknown_nodes", "cost_normalization", "input_limits", "bos_eos", "edge_score", "graphs")` — the top-level key order of `attachment.json` (UTF-8, `ensure_ascii=False`). Values: `format` 1; `checkpoint` `{file, sha256, step}` (sha256 of the checkpoint file bytes); `model` `{direction, h_last, d_model, layers, heads, ffn, ctx_max_len, max_reading_len, cand_hidden, pos_dim, num_pos_ids, vocab_size, num_parameters}`; `alpha` float; `vocab` `{pad: 0, unk: 1, sep: 2, first_char_id: 3, chars: [...]}` (id = 3 + index); `mozc_commit` str; `pruning` = the trainset meta `lattice` block (`max_word_len`, `topk_per_span`, `unk_max_len`, `unk_pos_id`, `unk_char_cost`, `identity_cost`, `unk_span_cost`); `dataset` `{dataset_id, dataset_revision, subsets: {name: selected}}`; `normalization` `{table, version, sha256}`; `identity_nodes` and `unknown_nodes` `{rule: str}` plus their settings; `cost_normalization` `{mean, std, in_graph: true, formula: "(node_cost - mean) / std"}`; `input_limits` `{ctx_max_len, max_reading_len, max_tokens, context_rule, token_assembly, over_limit}`; `bos_eos` `{node_order, rule, score: 0.0}`; `edge_score` `{formula: "-alpha * conn_cost[prev.rid][next.lid]", computed_by: "caller", connection_file}`; `graphs` `{cand_encoder: {file, inputs, outputs}, scorer: {file, inputs, outputs}}` with each I/O `{name, dtype, shape}` and shape axes as the named strings or ints.

## Intent coverage

- SC1
- SC2

## Acceptance criteria

1. SC1: `export.py --checkpoint CK --trainset-meta META --out-dir DIR` writes `cand_encoder.onnx` and `scorer.onnx` under the git-ignored `data/` tree with the §10.2 input/output names, element types, and shapes of the Interface contract; `node_cost` is the raw Mozc cost standardized in-graph; bad inputs (missing checkpoint, h_last checkpoint, unwritable or out-of-`data/` destination) exit 2. Held-out edges, each tested in `lattice_scorer/tests/test_export.py`: E1 — the dynamic axes are read from the saved ONNX `dim_param`: `L`, `N` (and `N`, `S` for `cand_encoder.onnx`) are named symbols, not `s0`-style auto names or fixed values; E4 — BOS/EOS (start = end) rows are passed in `node_start`/`node_end` in `Lattice.nodes` order (BOS first, EOS last) and scored 0 in-graph; E5 — `node_cost` takes the raw Mozc cost, normalized in-graph as (cost − mean) / std, and the ONNX output with raw costs matches the PyTorch output through `build_batch` within 1e-4; E11 — a missing checkpoint, an h_last checkpoint (out of this export's scope), or an unwritable destination ends with an error and exit code 2 without leaving broken files.
2. SC2: the same out dir gets `attachment.json` with every `ATTACHMENT_KEYS` key in order and the values of the Interface contract (α, vocabulary, Mozc commit, pruning settings, dataset revision and subsets, normalization table version, identity-node rule, cost mean/std marked as baked in-graph, input limits and token assembly, BOS/EOS handling, edge-score formula computed by the caller, model config and checkpoint step/sha256). N5: the export ends by comparing the written α, vocabulary, cost statistics, and checkpoint identity against the loaded checkpoint and fails (exit 1, outputs removed) on any difference. Held-out E3 (tested in `test_export.py`): L > 97 is outside the ONNX range and the attachment states the limit; the Python input assembly cuts the left context to its last 32 characters and errors on a reading over 64 characters (the same rule as through M004).
3. N2: nothing under `lattice_scorer/data/` and no `.onnx` or `.pt` file is tracked (`git ls-files lattice_scorer`).
4. `test_latency.py`, `test_model.py`, and `test_eval_full.py` still pass unchanged (frozen timing ONNX, model, and eval modes).

## Verify

```bash
test -s lattice_scorer/tests/test_export.py && test -s lattice_scorer/export.py && nix develop -c sh -c 'uv sync --project lattice_scorer --extra cpu && uv run --project lattice_scorer pytest -rs lattice_scorer/tests/test_export.py lattice_scorer/tests/test_latency.py lattice_scorer/tests/test_model.py lattice_scorer/tests/test_eval_full.py' && test -z "$(git ls-files lattice_scorer | grep -E '(^lattice_scorer/data/|\.onnx$|\.pt$)')"
```

Heavy: no

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T001 (coder): implemented `lattice_scorer/export.py` wrapper and package `lattice_scorer/src/lattice_scorer/export/` (`__init__.py` CLI/`export_graphs`/`dim_params`/`DATA_DIR`, `__main__.py`, `graphs.py` `CandEncoderGraph`/`ScorerGraph`/`build_graphs`/`ExportError`, `inputs.py` `spec_inputs`/`SpecInputs`/`InputError`, `attachment.py` `ATTACHMENT_KEYS`/meta check/N5 `cross_check`) and `lattice_scorer/tests/test_export.py` (E1, E3, E4, E5, E11, meta mismatch exit 2, attachment keys/values, N5 tamper exit 1, CLI `--help`, env-gated `LATTICE_EXPORT_DIR`). Axis path: plain `torch.export.Dim` names were kept by the exporter (warning "axis name: N will not be used" printed but saved `dim_param`s are `L`/`N`/`S`); no post-save rename needed. Real export (`uv run python export.py --checkpoint /home/yuta/Documents/fluenz/lattice_scorer/data/runs/m004-2m-causal/checkpoint.pt --trainset-meta reports/m004/trainset-2m-meta.json --out-dir data/export/m004-2m-causal`): exit 0, 3.4 s, peak RSS 0.9 GB; files cand_encoder.onnx 14.3 MB, scorer.onnx 60.3 MB, attachment.json 116 KB (git-ignored, not added). dim_params: cand_encoder.onnx `surface_ids (N, S)`, `surface_len (N,)`, `cand_vec (N, 384)`; scorer.onnx `tokens (L,)`, `read_offset ()`, `node_start/node_end/node_lid/node_rid/node_cost/node_unk (N,)`, `cand_vec (N, 384)`, `node_score (N,)`. Attachment: step 62500, checkpoint sha256 f40b558610998b2e0d2bc8af9efb117bbbc638a91d81a528d3d5028e74d37aa3, alpha 0.0012388319009914994, cost mean 7526.238698985087 / std 7628.673827492459, 15,233,154 params, 8,513 vocab chars. Spot parity (synthetic lattice, raw costs incl. 32767 unk, 14-char context, L = 27, N = 37): onnxruntime cand_encoder→scorer vs `LatticeScorer.forward(build_batch(...))` max |diff| 7.63e-6; BOS/EOS 0.0. `LATTICE_EXPORT_DIR=<that dir>` env-gated test passes. Verify (`dispatch_driver.py verify --task-id T001`): status pass, exit 0 — 72 passed, 2 skipped (LATTICE_EXPORT_DIR, LATTICE_FULL_JSON unset); `git ls-files` shows no data/.onnx/.pt.
- 2026-12-14 — orchestrator Verify (sidecar gsd-path-verify/task-t001-verify): pass, exit 0; output tail:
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
