---
id: T002
title: Add the export check command that tabulates onnxruntime vs PyTorch CPU fp32 parity of both graphs over boundary (L, N) cases with raw costs and measures single-thread latency
wave: 2
deps: [T001]
status: done
agent: build_T002
base: 8f6ab814d4358edf9e342d2790fbf6d8faf5fdb6
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/export/check.py
  - lattice_scorer/configs/export-check.yaml
  - lattice_scorer/tests/test_export_check.py
---

# T002 — Add the export check command that tabulates onnxruntime vs PyTorch CPU fp32 parity of both graphs over boundary (L, N) cases with raw costs and measures single-thread latency

## Context

INTENT SC3: a check command prints, as a table, the maximum absolute
difference between onnxruntime (CPU) and PyTorch (CPU, fp32) for
`m004-2m-causal` at several (L, N) different from the export example —
at least N = 1, N = 2, L = 97, and N ≥ 1000 — and both graphs stay within
1e-4 for every case; the results must be checkable from committed artifacts
(T004 commits the real run). The reference is CPU fp32 PyTorch; training's
bf16 autocast is never used for inference and the ONNX is fp32 (E10;
SYNTHESIS Settled "Parity reference"). The scorer takes raw Mozc costs
(T001), so the meaningful reference is the trained model's own path,
`LatticeScorer.forward(build_batch(...))`, which standardizes costs in
featurization. SC5 also needs single-thread onnxruntime p50/p95 latency of
both graphs at reading lengths 10/20/40, reusing the M004 timing helpers
without changing the M004 timing ONNX (SYNTHESIS Settled "Latency").

## Approach

- Module `lattice_scorer/src/lattice_scorer/export/check.py` with `main`
  runnable as `python -m lattice_scorer.export.check`; load the checkpoint
  with `lattice_scorer.training.load_checkpoint_model(path, torch.device("cpu"))`,
  build the PyTorch graph modules with T001's `build_graphs`, open both
  ONNX files with `lattice_scorer.evaluation.latency.ort_session`
  (1 intra-op thread, 1 inter-op thread, sequential). Import, do not edit,
  `lattice_scorer/src/lattice_scorer/evaluation/latency.py` (`ort_session`, `nearest_rank`,
  `PARITY_TOLERANCE`, `INTRA_OP_NUM_THREADS`); its `time_runs` hard-codes
  the `node_scores` output name, so write the timed loop here.
- Case grid in `lattice_scorer/configs/export-check.yaml` (seeded,
  deterministic synthetic lattices: reading and context characters drawn
  from the checkpoint vocabulary, node spans up to 16 characters, surfaces
  of vocabulary characters, lid/rid in `[0, num_pos_ids)`, raw integer
  costs in Mozc's range, some `is_unk` nodes). Required scorer/chain cases:
  N = 1 (one span node, no BOS/EOS; reference `graph-eager` because a
  `Lattice` needs BOS and EOS), N = 2 (empty reading, BOS and EOS only,
  `build_batch` reference), L = 97 (32 context characters + SEP + 64
  reading characters), N ≥ 1000, a no-context case, and a small case; none
  may equal `EXPORT_EXAMPLE` (L, N). cand_encoder cases at several (N, S)
  including N = 1, S = 1 and S = 16, none equal to the export example.
  Reject a config that lacks one of the required boundary cases (exit 2).
- Rows: `cand_encoder` compares `cand_encoder.onnx` with the first
  `cand_hidden` columns of `LatticeScorer.candidate_vectors`; `scorer`
  feeds `scorer.onnx` the PyTorch `cand_vec` with raw costs; `chain` feeds
  `cand_encoder.onnx` output into `scorer.onnx`; both scorer kinds compare
  with `LatticeScorer.forward(build_batch([item], vocab, cost_stats, ctx_max_len))`
  node scores (BOS/EOS included). `--testvectors TVDIR` adds one `testvector`
  row per JSON file: `onnx_inputs` through both ONNX graphs vs the file's
  `node_scores`, after checking `model.checkpoint_sha256` equals CK's sha256
  (exit 2 otherwise). The reader uses only the testvector fields named in
  the Interface contract and does not import `lattice_scorer.testvectors`.
- N3 (judgment prohibition) — Must not: 一致検証を、正規化済みのコストを入れた経路や、エクスポート時と同じ入力の形だけで済ませて、通ったように見せる.
  Detail: SC3 の表に、生のコストを入れた組と、エクスポート時と違う形の組があることを確かめる。
  Every scorer, chain, and testvector row feeds raw costs (`raw_cost: true`);
  `metadata.export_example` is recorded and the tests assert no case equals
  it; no row may feed pre-standardized costs to the ONNX scorer.
- E10: run everything under `torch.no_grad()` in fp32 on CPU, never under
  `torch.autocast`; record `metadata.reference = "pytorch-cpu-fp32"`,
  `torch_version`, and `onnxruntime_version`; refuse (exit 2) a CUDA
  device request — there is no `--device` option.
- Latency: three hand-written hiragana readings of exactly 10, 20, and 40
  characters in `lattice_scorer/configs/export-check.yaml` (not from the dataset), each
  normalized and built into a lattice with the pinned Mozc dictionary and
  the `lattice_scorer/configs/evalset.yaml` lattice settings (as
  `evaluation.load_resources`/`record_lattice` do; `--mozc-dir`, default
  `data/mozc`, missing files → exit 2 naming them), empty left context;
  time each graph separately on its own inputs (`warmup`, `repeats` from
  the config; `time.perf_counter` around `session.run` only; nearest-rank
  p50/p95). `--skip-latency` omits the rows (and Mozc) for offline tests;
  T004's committed run must not use it.
- Output: `check.json` (keys and rows in the contract order, JSON floats as
  Python floats, `ensure_ascii=False`) and `check.md` rendered by
  `render_markdown` with `PARITY_TABLE_HEADER`/`LATENCY_TABLE_HEADER`, a
  metadata list, and the pass line; both written atomically into OUT
  (inside `DATA_DIR`, monkeypatchable). Any row above 1e-4 → files written
  with `pass: false`, exit 1.
- Tests `lattice_scorer/tests/test_export_check.py` (offline, CPU, tiny
  random models saved as checkpoints and exported with T001's
  `export_graphs` into `tmp_path`, `--skip-latency` for the CLI path; the
  latency function is tested directly on synthetic lattices):
  - `test_e2_boundary_cases_run_and_match`: the default config's case grid
    contains N = 1, N = 2, L = 97, and N ≥ 1000 scorer/chain rows and
    multiple cand_encoder (N, S) rows; onnxruntime runs every one and every
    `max_abs_diff` ≤ 1e-4; no case equals `EXPORT_EXAMPLE`; every scorer,
    chain, and testvector row has `raw_cost: true`.
  - `test_e10_cpu_fp32_reference`: the reference outputs are fp32 CPU
    tensors computed with autocast disabled (assert `torch.is_autocast_enabled()`
    is false inside the reference call via a spy), ONNX initializers are
    float32, `metadata.reference == "pytorch-cpu-fp32"`.
  - Also: a deliberately perturbed ONNX (or monkeypatched session output)
    gives `pass: false` and exit 1 with both files written; a testvector
    fixture JSON whose `checkpoint_sha256` differs → exit 2; `check.md`
    equals `render_markdown(check.json)`; latency rows have the contract
    keys, `intra_op_num_threads == 1`, p50 ≤ p95; OUT outside `DATA_DIR` →
    exit 2.
  - Env-gated (skip unless `LATTICE_EXPORT_CHECK_JSON` names a CLI-produced
    `check.json`, set by the project Verify): `pass` is true, every
    required boundary case is present, latency rows cover both graphs at
    10/20/40, and testvector rows exist.

## Interface contract

- `lattice_scorer.export` constants: `CAND_ENCODER_FILE = "cand_encoder.onnx"`, `SCORER_FILE = "scorer.onnx"`, `ATTACHMENT_FILE = "attachment.json"`, `CAND_INPUTS = ("surface_ids", "surface_len")`, `CAND_OUTPUT = "cand_vec"`, `SCORER_INPUTS = ("tokens", "read_offset", "node_start", "node_end", "cand_vec", "node_lid", "node_rid", "node_cost", "node_unk")`, `SCORER_OUTPUT = "node_score"`, `EXPORT_EXAMPLE = {"cand_encoder": {"N": 40, "S": 4}, "scorer": {"L": 24, "N": 40}}`. ONNX I/O (fp32 graphs): `surface_ids` int64 `[N, S]` (PAD 0 past the length), `surface_len` int64 `[N]` → `cand_vec` float32 `[N, D]` (D = `cand_hidden`, 384 for `m004-2m-causal`); `tokens` int64 `[L]`, `read_offset` int64 `[]` (0-d; token index of reading position 0), `node_start`/`node_end` int64 `[N]` (reading positions, `Lattice.nodes` order with BOS first and EOS last), `cand_vec` float32 `[N, D]`, `node_lid`/`node_rid` int64 `[N]`, `node_cost` float32 `[N]` (raw Mozc cost), `node_unk` float32 `[N]` (0.0/1.0) → `node_score` float32 `[N]`. Named dynamic axes in the saved files: `N`, `S` (cand_encoder), `L`, `N` (scorer).
- `lattice_scorer.export.graphs`: `CandEncoderGraph(model: LatticeScorer)` and `ScorerGraph(model: LatticeScorer, cost_stats: CostStats)` are `nn.Module`s whose `forward` takes the `CAND_INPUTS` / `SCORER_INPUTS` tensors in order and returns `cand_vec` / `node_score`; `build_graphs(loaded: LoadedModel) -> tuple[CandEncoderGraph, ScorerGraph]` returns CPU fp32 eval-mode copies (raises `lattice_scorer.export.ExportError` for `h_last`). `cand_vec` equals the first `cand_hidden` columns of `LatticeScorer.candidate_vectors` (the `mlp` of the masked mean-pooled surface embedding; length 0 pools to zeros). `node_score[i]` is `node_mlp(concat(h_s, h_e, h_e - h_s, cand_vec[i], lid_emb[node_lid[i]], rid_emb[node_rid[i]], (node_cost[i] - mean) / std, node_unk[i]))` with `h_s` the hidden state at token `read_offset + node_start[i]` and `h_e` at `read_offset + node_end[i] - 1`, for `node_start[i] < node_end[i]`; exactly 0.0 where `node_start[i] == node_end[i]` (BOS/EOS, gather index clamped so it is never out of range); `mean`/`std` are the checkpoint `cost_stats` baked as constants. `lattice_scorer.export.export_graphs(loaded: LoadedModel, out_dir: Path) -> dict[str, Path]` writes both files; `lattice_scorer.export.dim_params(path: Path) -> dict[str, tuple[str | int, ...]]` reads every graph input and output of a saved ONNX file (`dim_param` string or `dim_value` int per axis; `()` for 0-d).
- `lattice_scorer.export.inputs`: `MAX_CONTEXT_CHARS = 32`, `MAX_READING_CHARS = 64`, `MAX_TOKENS = 97`; `class InputError(ValueError)`; `@dataclass(frozen=True) class SpecInputs` with NumPy fields `tokens` int64 `[L]`, `read_offset` int64 0-d, `node_start`, `node_end`, `node_lid`, `node_rid` int64 `[N]`, `node_cost` float32 `[N]` (raw Mozc cost), `node_unk` float32 `[N]`, `surface_ids` int64 `[N, S]` (S = max(1, longest surface), PAD 0), `surface_len` int64 `[N]`, and methods `cand_feed() -> dict[str, np.ndarray]` (keys `CAND_INPUTS`) and `scorer_feed(cand_vec: np.ndarray) -> dict[str, np.ndarray]` (keys `SCORER_INPUTS`); `spec_inputs(left_context: str, lattice: Lattice, vocab: Vocab, ctx_max_len: int = 32, max_reading_len: int = 64) -> SpecInputs`: tokens = `vocab.encode(left_context[-ctx_max_len:]) + [Vocab.SEP] + vocab.encode(lattice.reading)` (same as `model.features.context_tokens`), `read_offset = len(tokens) - len(lattice.reading)`, every node of `lattice.nodes` in order (BOS/EOS included), surfaces through `vocab.encode`; a reading longer than `max_reading_len` raises `InputError`.
- `lattice_scorer.export.attachment.ATTACHMENT_KEYS = ("format", "checkpoint", "model", "alpha", "vocab", "mozc_commit", "pruning", "dataset", "normalization", "identity_nodes", "unknown_nodes", "cost_normalization", "input_limits", "bos_eos", "edge_score", "graphs")` — the top-level key order of `attachment.json` (UTF-8, `ensure_ascii=False`). Values: `format` 1; `checkpoint` `{file, sha256, step}` (sha256 of the checkpoint file bytes); `model` `{direction, h_last, d_model, layers, heads, ffn, ctx_max_len, max_reading_len, cand_hidden, pos_dim, num_pos_ids, vocab_size, num_parameters}`; `alpha` float; `vocab` `{pad: 0, unk: 1, sep: 2, first_char_id: 3, chars: [...]}` (id = 3 + index); `mozc_commit` str; `pruning` = the trainset meta `lattice` block (`max_word_len`, `topk_per_span`, `unk_max_len`, `unk_pos_id`, `unk_char_cost`, `identity_cost`, `unk_span_cost`); `dataset` `{dataset_id, dataset_revision, subsets: {name: selected}}`; `normalization` `{table, version, sha256}`; `identity_nodes` and `unknown_nodes` `{rule: str}` plus their settings; `cost_normalization` `{mean, std, in_graph: true, formula: "(node_cost - mean) / std"}`; `input_limits` `{ctx_max_len, max_reading_len, max_tokens, context_rule, token_assembly, over_limit}`; `bos_eos` `{node_order, rule, score: 0.0}`; `edge_score` `{formula: "-alpha * conn_cost[prev.rid][next.lid]", computed_by: "caller", connection_file}`; `graphs` `{cand_encoder: {file, inputs, outputs}, scorer: {file, inputs, outputs}}` with each I/O `{name, dtype, shape}` and shape axes as the named strings or ints.
- `lattice_scorer.testvectors` CLI, run from `lattice_scorer/`: `uv run python -m lattice_scorer.testvectors generate --checkpoint CK --out-dir DIR [--sentences configs/testvectors.yaml] [--mozc-dir data/mozc] [--evalset-config configs/evalset.yaml]` (exit 0; exit 2 with `error: ...` for a missing checkpoint, Mozc file, or sentence file, an `h_last` checkpoint, or a sentence over the input limits) and `uv run python -m lattice_scorer.testvectors check --dir DIR [--manifest evalsets/m002/manifest.tsv]` (exit 0 when every file passes, 1 naming each failing file and reason, 2 for a missing or empty DIR). Module API: `TESTVECTOR_FORMAT = 1`; `TESTVECTOR_KEYS = ("format", "id", "model", "left_context", "reading", "output", "onnx_inputs", "nodes", "node_scores", "edges", "viterbi", "nbest", "marginals")`; `NBEST_K = 5`; `DP_TOLERANCE = 1e-9`; `dump_vector(data: Mapping) -> bytes` (canonical serialization: `json.dumps(..., ensure_ascii=False, indent=2) + "\n"` in UTF-8, keys in `TESTVECTOR_KEYS` order); `check_vector(data: Mapping) -> list[str]` (empty = pass; DP recomputed with `lattice_scorer.crf.reference` from the JSON alone); `evalset_collisions(data: Mapping, manifest: Path) -> list[str]`; `check_dir(path: Path, manifest: Path) -> dict[str, list[str]]` (file name → problems, every `*.json` in sorted order). One file per sentence, `NN.json` (`NN` = the two-digit `id`, 01-20). Per-file shapes: `format` 1; `id` int; `model` `{checkpoint_sha256, step, alpha}` (sha256 of the checkpoint file bytes); `left_context`, `reading` (normalized), `output` (the hand-written expected conversion) strings; `onnx_inputs` = `SpecInputs` fields as JSON lists (`read_offset` an int); `nodes` list of `{start, end, surface, lid, rid, cost, is_unk}` in `Lattice.nodes` order; `node_scores` list of floats (the generating checkpoint's PyTorch CPU fp32 output, BOS/EOS 0.0); `edges` list of `{from, to, conn_cost, edge_score, is_boundary}` for every lattice edge (`to` in `starting_at(nodes[from].end)`), sorted by `(from, to)`, `edge_score = -alpha * conn_cost` in float64; `viterbi` `{path, score}`; `nbest` list of up to 5 `{path, score, surface}` from `reference.nbest`; `marginals` `{log_z, node, boundary, first_segment: [{end, surface, p}] sorted by (end, surface)}`.
- `lattice_scorer.export.check` CLI, run from `lattice_scorer/`: `uv run python -m lattice_scorer.export.check --checkpoint CK --onnx-dir DIR --out-dir OUT [--config configs/export-check.yaml] [--mozc-dir data/mozc] [--testvectors TVDIR] [--skip-latency]` writes the two files `check.json` and `check.md` into OUT (OUT inside `lattice_scorer/data/`); exit 0 when every parity row passes, 1 when any row exceeds `PARITY_TOLERANCE` (both files still written, `pass: false`), 2 with `error: ...` for missing inputs, an `h_last` checkpoint, an `attachment.json` whose `checkpoint.sha256` differs from CK, a testvector whose `model.checkpoint_sha256` differs from CK, or OUT outside `data/`. Module constants: `CHECK_JSON = "check.json"`, `CHECK_MD = "check.md"`, `PARITY_KEYS = ("graph", "case", "L", "N", "S", "raw_cost", "reference", "max_abs_diff", "pass")`, `CHECK_LATENCY_KEYS = ("graph", "target_length", "reading_length", "num_nodes", "L", "p50_ms", "p95_ms", "warmup", "repeats", "intra_op_num_threads")`, `CHECK_METADATA_KEYS` (order; includes `checkpoint_sha256`, `step`, `alpha`, `vocab_size`, `cost_mean`, `cost_std`, `cand_encoder_sha256`, `scorer_sha256`, `attachment_sha256`, `dim_params`, `export_example`, `tolerance`, `reference`, `torch_version`, `onnxruntime_version`, `intra_op_num_threads`), `PARITY_TABLE_HEADER` and `LATENCY_TABLE_HEADER` (exact Markdown header lines in `check.md`), `render_markdown(report: Mapping) -> str`. `check.json` = `{"metadata": {...}, "parity": [row], "latency": [row], "pass": bool}`; `graph` in parity rows is `cand_encoder`, `scorer`, `chain` (cand_encoder.onnx → scorer.onnx), or `testvector` (chain on one testvector's `onnx_inputs` vs its `node_scores`); `reference` is `build_batch` (`LatticeScorer.forward(build_batch(...))` on CPU fp32), `graph-eager` (the PyTorch graph module), or `testvector`; `metadata.reference` is `"pytorch-cpu-fp32"`, `metadata.tolerance` 1e-4, `metadata.dim_params` `{cand_encoder: {...}, scorer: {...}}` from `dim_params`; latency rows have `graph` `cand_encoder` or `scorer` and `target_length` 10, 20, 40.

## Intent coverage

- SC3

## Acceptance criteria

1. SC3: `python -m lattice_scorer.export.check` writes `check.json` and a Markdown table `check.md` of onnxruntime CPU vs PyTorch CPU fp32 maximum absolute difference per case for both graphs (and their chain), at several (L, N) different from the export example including N = 1, N = 2, L = 97, and N ≥ 1000, with raw costs fed to the scorer, and exits 0 only when every row is within 1e-4. Held-out edges, each tested in `lattice_scorer/tests/test_export_check.py`: E2 — at N = 1 (BOS/EOS only, or one node), N = 2, L = 97 (left context 32 + SEP + reading 64), and N ≥ 1000, onnxruntime runs and matches PyTorch within 1e-4; E10 — the parity reference is CPU fp32 PyTorch, the training bf16 autocast is not used for inference, and the ONNX is fp32.
2. With `--testvectors`, one row per testvector compares the ONNX chain on its `onnx_inputs` with its `node_scores`; a checkpoint/testvector or checkpoint/attachment sha256 mismatch exits 2.
3. Latency rows give single-thread onnxruntime p50/p95 (ms) for both graphs at reading lengths 10, 20, 40 on Mozc lattices of hand-written readings, without changing `evaluation/latency.py`.
4. `test_export.py` and `test_latency.py` still pass.

## Verify

```bash
test -s lattice_scorer/tests/test_export_check.py && test -s lattice_scorer/configs/export-check.yaml && nix develop -c sh -c 'uv sync --project lattice_scorer --extra cpu && uv run --project lattice_scorer pytest -rs lattice_scorer/tests/test_export_check.py lattice_scorer/tests/test_export.py lattice_scorer/tests/test_latency.py'
```

Heavy: no

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T002: added `lattice_scorer.export.check` (CLI `python -m lattice_scorer.export.check`; cand_encoder/scorer/chain/testvector parity rows vs `LatticeScorer.forward(build_batch(...))` or graph-eager for N = 1, raw costs, CPU fp32 under no_grad with autocast disabled; single-thread latency of both graphs on Mozc lattices of hand-written 10/20/40-character readings; atomic `check.json`/`check.md`; exit 0/1/2 per contract), `configs/export-check.yaml` (seeded case grid with N = 1, N = 2, L = 97, N = 1202, no-context, small; cand_encoder (N, S) = (1,1), (7,3), (32,16), (1002,8); none equal to EXPORT_EXAMPLE; missing required case → exit 2) and `tests/test_export_check.py` (19 offline tests + env-gated real-run check). `evaluation/latency.py` untouched. Manual run on `m004-2m-causal` (primary data, read-only; output removed): exit 0, all 16 parity rows ≤ 1.717e-05; scorer p50 2.99/5.07/10.67 ms at 10/20/40. Coder Verify (dispatch_driver verify): pass, exit 0 (38 passed, 2 env-gated skips).
- 2026-12-14 — orchestrator Verify (sidecar gsd-path-verify/task-t002-verify): pass, exit 0; output tail:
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
