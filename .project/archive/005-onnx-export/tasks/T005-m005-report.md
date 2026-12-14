---
id: T005
title: Write the M005 report as the program final report with summary, parity table, attachment description, sweet-ime integration steps, latency, and next decision points, checked by a report test
wave: 3
deps: [T001, T002, T003, T004]
status: done
agent: build_T005
base: 0c2942bfac4d11d711dda0fc5b0988a0b04e8675
worktree: null
task_branch: null
files:
  - lattice_scorer/reports/M005-onnx-export.md
  - lattice_scorer/tests/test_m005_report.py
---

# T005 — Write the M005 report as the program final report with summary, parity table, attachment description, sweet-ime integration steps, latency, and next decision points, checked by a report test

## Context

INTENT SC5: the M005 report doubles as the program's final report. It
carries the result summary, the parity table, a description of the
attachment file, the sweet-ime integration steps (how to assemble the
inputs, how to reproduce the DP), the next decision points (spec §10.4's
open items, model distribution and dataset license, and the decision points
carried from the M004 report), and both graphs' onnxruntime CPU
single-thread p50/p95 latency at reading lengths 10/20/40. Every number is
copied from committed artifacts (T004's `lattice_scorer/reports/m005/check.json`/
`check.md` and `lattice_scorer/testvectors/`), never re-measured (E12,
dismissed: numbers come from CLI outputs and committed artifacts). Spec
§10.4 is open, and sweet-ime-side agreement is to be settled at benchmark
time (INTENT Scope: out, N4).

## Approach

- Report `lattice_scorer/reports/M005-onnx-export.md`, Japanese like
  `lattice_scorer/reports/M004-full-training.md`, sections in this order:
  `結果の要約`, `エクスポート`, `付属ファイル`, `一致検証`, `レイテンシ`,
  `テストベクタ`, `sweet-ime 側の組み込み手順`, `次の判断点`. Each
  section names the exact reproducing command (export, check, testvectors
  generate/check, with the absolute checkpoint path under the primary
  checkout's `data/` and the note that ONNX and `attachment.json` are not
  committed).
- `エクスポート`: both graphs' input/output names, dtypes, and shapes with
  the named axes copied from `check.json` `metadata.dim_params`; the split
  boundary (cand_vec = surface MLP only, D = 384; lid/rid/cost/unk inside
  scorer.onnx); raw cost standardized in-graph with the checkpoint mean/std;
  BOS/EOS rows scored 0; L ≤ 97.
- `付属ファイル`: one line per `ATTACHMENT_KEYS` key, in order, written as
  the key in backticks followed by what it holds and how the caller uses it
  (α and the edge formula, the vocabulary ids 0-2 and 3+, the input limits
  and context truncation, the cost statistics as reference only).
- `一致検証`: copy `PARITY_TABLE_HEADER` table and the metadata lines
  verbatim from `lattice_scorer/reports/m005/check.md`; state the maximum
  difference per graph, that the reference is CPU fp32 PyTorch through
  `build_batch` with raw costs fed to the ONNX scorer, and that the cases
  differ from the export example.
- `レイテンシ`: copy the `LATENCY_TABLE_HEADER` table verbatim; state one
  onnxruntime CPU thread and that lattice building and the DP are outside
  the timing; the M004 timing-ONNX numbers may be cited only as M004's,
  from `lattice_scorer/reports/m004/full.md`.
- `テストベクタ`: the 20 files `NN.json.gz` (compact JSON, gzip with a
  fixed mtime and no file name, INTENT C1; spec §10.3's `testvectors/*.json`
  differs only in the extension; how to read them with gunzip),
  `TESTVECTOR_KEYS` each in backticks with
  its meaning, path N-best top 5 with `path_order_key` ties, embedded
  boundary decisions, float64 DP and 1e-9 check, hand-written sentences
  checked against the eval-set hashes.
- `sweet-ime 側の組み込み手順`: numbered steps — normalize and build the
  lattice per §5 with the pruning settings in the attachment; assemble
  `tokens` (last 32 context characters, SEP, reading ≤ 64), `read_offset`,
  node arrays in `Lattice.nodes` order with BOS/EOS; run cand_encoder.onnx
  (or precompute) then scorer.onnx with raw costs; edge score `−α·conn_cost`;
  Viterbi / N-best / marginals as in `lattice_scorer/src/lattice_scorer/crf/reference.py`
  with the segmenter rule; validate against `lattice_scorer/testvectors/`
  (node scores at 1e-4 via ONNX, DP at 1e-9 given the JSON scores).
- `次の判断点`: a numbered list including §10.4's two open items (lattice
  agreement between sweet-ime and §5; comparing sweet-ime's score with this
  model's marginals), model distribution and dataset license handling, and
  the carried M004 points (θ initial value, h_last off, full-scale/rented
  GPU, the `latin_read_as_kana` filter, boundary-metric split, left-context
  use, direct comparison with Mozc/zenz), each with a recommendation where
  evidence exists.
- N4 (judgment prohibition) — Must not: 直接比較していないのに「Mozc と同等」「zenz より上」と書く。sweet-ime での一致が確認済みであるように書く.
  Detail: §10.4 は未決で、sweet-ime 側の一致はベンチのときに詰める。そのことを報告に書く。
  Write 「直接比較していない」 and 「sweet-ime 側での一致は未確認」, and
  never 「Mozc と同等」, 「zenz より上」, or a claim that sweet-ime agreement
  was confirmed.
- No dataset text in the report (only the hand-written testvector
  sentences may be quoted). Do not edit M001-M004 reports or their tests,
  or any code.
- Test `lattice_scorer/tests/test_m005_report.py` (offline, committed files
  only, in the style of `lattice_scorer/tests/test_m004_report.py`): section order and
  non-empty sections; the parity and latency tables equal those in
  `lattice_scorer/reports/m005/check.md` (headers imported from
  `lattice_scorer.export.check`) and the metadata lines are copied; each
  `ATTACHMENT_KEYS` and `TESTVECTOR_KEYS` key appears in backticks; the
  named axes and D = 384 appear; the integration steps are numbered and
  mention `read_offset`, `node_cost`, BOS/EOS, and `-alpha` or `−α`;
  `.json.gz` appears in the テストベクタ section; the
  decision points are numbered and mention §10.4, 配布, ライセンス, θ,
  `latin_read_as_kana`, and h_last; 「直接比較していない」 and
  「sweet-ime 側での一致は未確認」 appear, 「Mozc と同等」 and 「zenz より上」
  do not; each cited `lattice_scorer/reports/m005/` and `testvectors/`
  path exists.

## Interface contract

- `lattice_scorer.export.attachment.ATTACHMENT_KEYS = ("format", "checkpoint", "model", "alpha", "vocab", "mozc_commit", "pruning", "dataset", "normalization", "identity_nodes", "unknown_nodes", "cost_normalization", "input_limits", "bos_eos", "edge_score", "graphs")` — the top-level key order of `attachment.json` (UTF-8, `ensure_ascii=False`). Values: `format` 1; `checkpoint` `{file, sha256, step}` (sha256 of the checkpoint file bytes); `model` `{direction, h_last, d_model, layers, heads, ffn, ctx_max_len, max_reading_len, cand_hidden, pos_dim, num_pos_ids, vocab_size, num_parameters}`; `alpha` float; `vocab` `{pad: 0, unk: 1, sep: 2, first_char_id: 3, chars: [...]}` (id = 3 + index); `mozc_commit` str; `pruning` = the trainset meta `lattice` block (`max_word_len`, `topk_per_span`, `unk_max_len`, `unk_pos_id`, `unk_char_cost`, `identity_cost`, `unk_span_cost`); `dataset` `{dataset_id, dataset_revision, subsets: {name: selected}}`; `normalization` `{table, version, sha256}`; `identity_nodes` and `unknown_nodes` `{rule: str}` plus their settings; `cost_normalization` `{mean, std, in_graph: true, formula: "(node_cost - mean) / std"}`; `input_limits` `{ctx_max_len, max_reading_len, max_tokens, context_rule, token_assembly, over_limit}`; `bos_eos` `{node_order, rule, score: 0.0}`; `edge_score` `{formula: "-alpha * conn_cost[prev.rid][next.lid]", computed_by: "caller", connection_file}`; `graphs` `{cand_encoder: {file, inputs, outputs}, scorer: {file, inputs, outputs}}` with each I/O `{name, dtype, shape}` and shape axes as the named strings or ints.
- `lattice_scorer.export.check` CLI, run from `lattice_scorer/`: `uv run python -m lattice_scorer.export.check --checkpoint CK --onnx-dir DIR --out-dir OUT [--config configs/export-check.yaml] [--mozc-dir data/mozc] [--testvectors TVDIR] [--skip-latency]` (TVDIR: every `*.json.gz` testvector in sorted order, read by gunzip then UTF-8 JSON; exit 2 also for a TVDIR with no `*.json.gz` file) writes the two files `check.json` and `check.md` into OUT (OUT inside `lattice_scorer/data/`); exit 0 when every parity row passes, 1 when any row exceeds `PARITY_TOLERANCE` (both files still written, `pass: false`), 2 with `error: ...` for missing inputs, an `h_last` checkpoint, an `attachment.json` whose `checkpoint.sha256` differs from CK, a testvector whose `model.checkpoint_sha256` differs from CK, or OUT outside `data/`. Module constants: `CHECK_JSON = "check.json"`, `CHECK_MD = "check.md"`, `PARITY_KEYS = ("graph", "case", "L", "N", "S", "raw_cost", "reference", "max_abs_diff", "pass")`, `CHECK_LATENCY_KEYS = ("graph", "target_length", "reading_length", "num_nodes", "L", "p50_ms", "p95_ms", "warmup", "repeats", "intra_op_num_threads")`, `CHECK_METADATA_KEYS` (order; includes `checkpoint_sha256`, `step`, `alpha`, `vocab_size`, `cost_mean`, `cost_std`, `cand_encoder_sha256`, `scorer_sha256`, `attachment_sha256`, `dim_params`, `export_example`, `tolerance`, `reference`, `torch_version`, `onnxruntime_version`, `intra_op_num_threads`), `PARITY_TABLE_HEADER` and `LATENCY_TABLE_HEADER` (exact Markdown header lines in `check.md`), `render_markdown(report: Mapping) -> str`. `check.json` = `{"metadata": {...}, "parity": [row], "latency": [row], "pass": bool}`; `graph` in parity rows is `cand_encoder`, `scorer`, `chain` (cand_encoder.onnx → scorer.onnx), or `testvector` (chain on one testvector's `onnx_inputs` vs its `node_scores`); `reference` is `build_batch` (`LatticeScorer.forward(build_batch(...))` on CPU fp32), `graph-eager` (the PyTorch graph module), or `testvector`; `metadata.reference` is `"pytorch-cpu-fp32"`, `metadata.tolerance` 1e-4, `metadata.dim_params` `{cand_encoder: {...}, scorer: {...}}` from `dim_params`; latency rows have `graph` `cand_encoder` or `scorer` and `target_length` 10, 20, 40.
- `lattice_scorer.testvectors` CLI, run from `lattice_scorer/`: `uv run python -m lattice_scorer.testvectors generate --checkpoint CK --out-dir DIR [--sentences configs/testvectors.yaml] [--mozc-dir data/mozc] [--evalset-config configs/evalset.yaml]` (exit 0; exit 2 with `error: ...` for a missing checkpoint, Mozc file, or sentence file, an `h_last` checkpoint, or a sentence over the input limits) and `uv run python -m lattice_scorer.testvectors check --dir DIR [--manifest evalsets/m002/manifest.tsv]` (exit 0 when every file passes, 1 naming each failing file and reason, 2 for a missing DIR or one with no `*.json.gz` file). Module API: `TESTVECTOR_FORMAT = 1`; `TESTVECTOR_KEYS = ("format", "id", "model", "left_context", "reading", "output", "onnx_inputs", "nodes", "node_scores", "edges", "viterbi", "nbest", "marginals")`; `NBEST_K = 5`; `DP_TOLERANCE = 1e-9`; `TESTVECTOR_SUFFIX = ".json.gz"`; `dump_vector(data: Mapping) -> bytes` (canonical uncompressed payload, no indentation (INTENT C1): `json.dumps(..., ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"` in UTF-8, keys in `TESTVECTOR_KEYS` order, floats by `repr`, ints as ints); `compress_vector(payload: bytes) -> bytes` (deterministic gzip of the payload: header mtime 0, no file name, fixed compression level, so the same payload always gives the same `.json.gz` bytes; E6); `read_vector(path: Path) -> dict` (gunzip, then UTF-8 JSON); `check_vector(data: Mapping) -> list[str]` (empty = pass; DP recomputed with `lattice_scorer.crf.reference` from the JSON alone); `evalset_collisions(data: Mapping, manifest: Path) -> list[str]`; `check_dir(path: Path, manifest: Path) -> dict[str, list[str]]` (file name → problems, every `*.json.gz` in sorted order; a file that does not gunzip, whose payload is not `dump_vector(data)`, or whose gzip header carries a non-zero mtime or a file name is a problem). One file per sentence, `NN.json.gz` (`NN` = the two-digit `id`, 01-20), holding `compress_vector(dump_vector(data))`. Per-file shapes: `format` 1; `id` int; `model` `{checkpoint_sha256, step, alpha}` (sha256 of the checkpoint file bytes); `left_context`, `reading` (normalized), `output` (the hand-written expected conversion) strings; `onnx_inputs` = `SpecInputs` fields as JSON lists (`read_offset` an int); `nodes` list of `{start, end, surface, lid, rid, cost, is_unk}` in `Lattice.nodes` order; `node_scores` list of floats (the generating checkpoint's PyTorch CPU fp32 output, BOS/EOS 0.0); `edges` list of `{from, to, conn_cost, edge_score, is_boundary}` for every lattice edge (`to` in `starting_at(nodes[from].end)`), sorted by `(from, to)`, `edge_score = -alpha * conn_cost` in float64; `viterbi` `{path, score}`; `nbest` list of up to 5 `{path, score, surface}` from `reference.nbest`; `marginals` `{log_z, node, boundary, first_segment: [{end, surface, p}] sorted by (end, surface)}`.
- Committed M005 artifacts (T004): `lattice_scorer/reports/m005/check.json` and `lattice_scorer/reports/m005/check.md` (byte copies of the `export.check` outputs for `m004-2m-causal`, run with `--testvectors testvectors` and latency); `lattice_scorer/testvectors/01.json.gz` … `lattice_scorer/testvectors/20.json.gz` (20 gzip-compressed compact JSON files from `testvectors generate` on `m004-2m-causal`); test `lattice_scorer/tests/test_m005_artifacts.py`.

## Intent coverage

- SC5

## Acceptance criteria

1. SC5: `lattice_scorer/reports/M005-onnx-export.md` exists with the sections in order and carries the result summary, the parity table copied from `reports/m005/check.md`, a description of every attachment key, the sweet-ime integration steps (input assembly and DP reproduction), the next decision points (§10.4 open items, model distribution and license, the carried M004 points), and both graphs' single-thread onnxruntime CPU p50/p95 latency at reading lengths 10/20/40 copied from `check.md`; `tests/test_m005_report.py` checks all of this against the committed artifacts.
2. N4: the report says Mozc and zenz were not compared directly and that sweet-ime-side agreement is unconfirmed and settled at benchmark time (§10.4 open); it contains neither 「Mozc と同等」 nor 「zenz より上」; the report test enforces this.
3. `test_m004_report.py` and `test_m005_artifacts.py` still pass (M004 report frozen).

## Verify

```bash
test -s lattice_scorer/tests/test_m005_report.py && test -s lattice_scorer/reports/M005-onnx-export.md && nix develop -c sh -c 'uv sync --project lattice_scorer --extra cpu && uv run --project lattice_scorer pytest -rs lattice_scorer/tests/test_m005_report.py lattice_scorer/tests/test_m005_artifacts.py lattice_scorer/tests/test_m004_report.py'
```

Heavy: no

## Log

- 2026-12-14 — created by planner
- 2026-12-15 — build_T005 (coder, serial round on gsd-path/M005, base 0c2942b): wrote `lattice_scorer/reports/M005-onnx-export.md` (Japanese; sections 結果の要約, エクスポート, 付属ファイル, 一致検証, レイテンシ, テストベクタ, sweet-ime 側の組み込み手順, 次の判断点) and `lattice_scorer/tests/test_m005_report.py` (13 offline tests). All numbers copied from committed `reports/m005/check.json`/`check.md`, `testvectors/*.json.gz`, the T001/T004 Logs, `reports/m004/trainset-2m-meta.json`, and the M004 report; nothing re-measured. Parity table, 25 metadata lines, the References legend and the Result line copied verbatim; per-graph maxima stated (cand_encoder 1.907e-06, scorer/chain 1.717e-05, testvector 1.526e-05; 36 rows pass); N = 1 rows labeled `graph-eager` (exported PyTorch graph module, not build_batch). Latency table copied verbatim (1 thread; lattice building/DP outside timing); M004 timing-ONNX 9.438 ms cited only as M004's from `reports/m004/full.md`. Testvectors: 20 files, 2,052,181 B, gzip compact JSON (C1, only the extension differs from spec §10.3); 17/20 top-1 path surfaces equal the hand-written output (10, 15, 17 differ), stated as not an accuracy metric. Integration steps 1–10 (L ≤ 97, last 32 context chars, SEP, reading ≤ 64, raw `node_cost`, BOS/EOS scored 0, `-alpha * conn_cost[prev.rid][next.lid]` by caller in float64, DP per `crf/reference.py` + segmenter rule, validation at 1e-4 / 1e-9). Decision points 1–11 (§10.4 two items, distribution/license with no recommendation for lack of evidence, cand_vec precompute, carried M004 θ, direction/h_last, full-scale GPU, `latin_read_as_kana`, boundary split, left context, direct comparison). N4: contains 「直接比較していない」 and 「sweet-ime 側での一致は未確認」; no 「Mozc と同等」/「zenz より上」. Test checks section order/non-empty, command lines, tables vs check.md, metadata/legend/result lines, per-graph maxima, axes+dtypes per I/O row from `dim_params`/`EXPECTED_DTYPES`, D = 384, ATTACHMENT_KEYS bullets in order, TESTVECTOR_KEYS and `.json.gz`, file count/size, top-1 match claim, numbered steps/decision points with required terms, N4 wording, and existence of every cited `reports/m005/`/`testvectors/` path. Verify (`dispatch_driver.py verify --task-id T005`): status pass, exit 0 — 38 passed (test_m005_report 13, test_m005_artifacts 13, test_m004_report 12). Not evidence; landing reruns. No M001–M004 report/test or code edited.
- 2026-12-14 — orchestrator Verify (sidecar gsd-path-verify/task-t005-verify): pass, exit 0; output tail:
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
