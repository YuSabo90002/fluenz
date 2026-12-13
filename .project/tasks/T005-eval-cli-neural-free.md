---
id: T005
title: Add eval.py with neural-free scoring, the β=α scale fit, and core metrics per subset and full/partial input
wave: 2
deps: [T001, T003, T004]
status: done
agent: build_T005
base: acad11dfea44556501897508c266065ea610d6fd
worktree: null
task_branch: null
files:
  - lattice_scorer/eval.py
  - lattice_scorer/src/lattice_scorer/evaluation/__init__.py
  - lattice_scorer/src/lattice_scorer/evaluation/__main__.py
  - lattice_scorer/src/lattice_scorer/evaluation/metrics.py
  - lattice_scorer/src/lattice_scorer/evaluation/fit_scale.py
  - lattice_scorer/configs/eval.yaml
  - lattice_scorer/tests/test_eval_metrics.py
  - lattice_scorer/tests/test_eval_cli.py
---

# T005 — Add eval.py with neural-free scoring, the β=α scale fit, and core metrics per subset and full/partial input

## Context

This is the milestone's surface, `eval.py CLI とベースライン評価レポート`
(INTENT Surfaces; spec §9). In neural-free mode it scores every lattice with
`node_score = -β * mozc_cost`, `edge_score = -α * conn_cost` (β = α, one
shared value fitted by a 1-D grid search maximizing gold-path log-likelihood on
a small dev split from the training partition, recorded in config and
report), runs Viterbi and N-best, applies the segmenter, and reports
sentence accuracy top-1/top-N, CER, 区切り F1, and coverage per subset and per
full/partial input over the fixed eval set built by T004 (SC2). Metric
definitions are fixed by INTENT E5–E8 and are frozen for M003's comparison.
eval.py lives at `lattice_scorer/eval.py` (spec §4 layout) as a thin wrapper
over `lattice_scorer.evaluation`. DOCS-AUDIT row 7 (eval.py) is only partly
in scope and stays queued.

## Approach

- `lattice_scorer/eval.py` imports and calls `lattice_scorer.evaluation`'s
  main; `python -m lattice_scorer.evaluation` behaves the same. CLI style of
  `lattice_scorer.coverage.__main__` (strict config validation naming the key,
  exit 2 with `error: ...`, progress on stderr, relative paths resolved
  against `lattice_scorer/`).
- `lattice_scorer/configs/eval.yaml` (the default `--config` of eval.py and fit_scale): path to `lattice_scorer/configs/evalset.yaml` (eval reuses its
  normalization table, lattice settings, manifest, meta, and text paths via
  `load_evalset_config`), `scale.beta`/`scale.alpha`, `top_n: 10`, and the
  dev-split and grid settings of the fit. Mozc is loaded with
  `key_normalizer=normalizer.normalize_key`, as in the coverage CLI.
- Per eval record: normalize `input`, `build_lattice`, `gold_paths(lattice,
  output)` with the eval-set lattice settings; do not reapply the length
  filter (partial cuts can be shorter than 2). A record without a gold path
  is an error (non-zero exit naming subset/row_index) because T004 guarantees
  one.
- N2 (judgment prohibition) — Must not: 予測（Viterbi・N-best・周辺確率）の計算に、正解経路や正解表記の情報を使う。
  Detail: 予測は全ノードのラティスとニューラルなしスコアだけから計算する。正解の情報は採点と区切り F1 の正解側にだけ使う。
  So predictions call `viterbi`/`nbest` on the full lattice with
  `neural_free_scores` only; `gold`, `output`, and `best_gold_path` are
  touched only by scoring and the gold side of 区切り F1. Keep prediction and
  scoring in separate functions so a reviewer can see the split.
- Rankings: since β = α > 0, Viterbi, N-best, and the best gold path are
  invariant to the shared scale; computing them with
  `neural_free_scores(lattice, connection, 1.0, 1.0)` keeps E2 ties exact.
  Record the configured β/α in metadata and state the invariance in the
  module docstring (marginals depend on the scale; they are not an M002
  metric).
- Metrics (`lattice_scorer/src/lattice_scorer/evaluation/metrics.py`): top-N over distinct surface strings in
  N-best order (E5; request more paths until N distinct surfaces or paths run
  out); exact match of surfaces against the original `output`, no
  normalization (E6); CER = Σ code-point Levenshtein distance / Σ gold
  characters (E6); 区切り F1 micro over normalized-reading positions with
  `path_boundaries(..., segmenter.is_boundary)` on the predicted top-1 path
  and on the best gold path (E7); empty cells report count 0 and `n/a` (E8).
  Coverage per subset comes from meta.json (`covered / extracted`).
- Scale fit (`lattice_scorer/src/lattice_scorer/evaluation/fit_scale.py`, `python -m` entry): dev rows from the
  training partition only (`is_train_row` true, `prepare_row` COVERED, both
  subsets, seeded, size from config), never eval-partition rows; maximize Σ
  (`gold_log_partition` − `log_partition`) with `neural_free_scores(β, β)`
  over a configured 1-D grid; write the grid, per-point log-likelihood, dev
  size, seed, and chosen value to `--out-dir`; `--check` exits non-zero when
  the fitted value differs from `scale.beta` in `lattice_scorer/configs/eval.yaml`. Commit the
  fitted value in `lattice_scorer/configs/eval.yaml` with a comment naming the command. Keep
  the dev size and grid small enough that the fit finishes in minutes (see
  T002's `reference_forward_ms`).
- Record `runtime_seconds` for the whole evaluation (SYNTHESIS pitfall:
  Python-loop cost of 5,000-sentence N-best).
- Outputs carry aggregate numbers and settings only; no dataset text in
  `eval.md`/`eval.json` (N3). Write outputs only under `--out-dir` (callers
  use the git-ignored `data/`).
- Tests: `lattice_scorer/tests/test_eval_metrics.py` covers E5–E8 with hand-made lattices,
  strings, and a toy boundary predicate (offline).
  `lattice_scorer/tests/test_eval_cli.py` covers the CLI on a fixture Mozc directory and a
  tiny synthetic eval-set (written to `tmp_path`): success output format,
  missing text file → exit 2, unknown `--mode` → exit 2, a zero-count cell →
  `n/a`; plus a real-output test that runs only when `LATTICE_EVAL_JSON` names
  a CLI-produced `eval.json` and then checks 5 rows in order, per-subset full
  + partial counts equal meta.json `covered`, and the metadata keys and values
  (`mozc_commit`, `dataset_revision`, β = α equal to the config).
- Out of scope: calibration/ECE, threshold detach, latency, sweet-ime JSONL
  (M004); neural modes (M003).

## Interface contract

- Path: `tuple[int, ...]` of `Lattice.nodes` indices from BOS `0` to EOS `len(lattice.nodes) - 1`; consecutive nodes `a`, `b` satisfy `lattice.nodes[b].start == lattice.nodes[a].end`.
- `lattice_scorer.crf.scores.LatticeScores`: frozen dataclass `(node: tuple[float, ...], edge: Callable[[int, int], float])`; `node[i]` scores `lattice.nodes[i]`; `edge(a, b)` scores the transition from node index `a` to node index `b`; a path's score is the sum of its node scores plus the edge scores of its consecutive pairs.
- `lattice_scorer.crf.scores.neural_free_scores(lattice: Lattice, connection: ConnectionMatrix, beta: float, alpha: float) -> LatticeScores` with `node[i] == -beta * lattice.nodes[i].cost` and `edge(a, b) == -alpha * connection.cost(lattice.nodes[a].rid, lattice.nodes[b].lid)`.
- `lattice_scorer.crf.reference.path_order_key(lattice: Lattice, path: tuple[int, ...]) -> tuple[tuple[int, int, str, int, int, int], ...]` returns `(node.start, node.end, node.surface, node.lid, node.rid, i)` for each index `i` on the path, in path order; among paths with equal score the smaller key ranks first (INTENT E2).
- `lattice_scorer.crf.reference.log_partition(lattice: Lattice, scores: LatticeScores) -> float` is the float64 logsumexp of all path scores; `lattice_scorer.crf.reference.gold_log_partition(lattice: Lattice, gold: GoldDag, scores: LatticeScores) -> float` is the float64 logsumexp of the scores of exactly the paths of `gold.paths()`, computed over `gold.state_edges`, and raises `ValueError` when `gold.state_edges is None`.
- `lattice_scorer.crf.reference.path_score(lattice: Lattice, scores: LatticeScores, path: tuple[int, ...]) -> float`; `lattice_scorer.crf.reference.viterbi(lattice: Lattice, scores: LatticeScores) -> tuple[int, ...]`; `lattice_scorer.crf.reference.nbest(lattice: Lattice, scores: LatticeScores, n: int) -> list[tuple[int, ...]]` returns the top `min(n, number of paths)` distinct paths by score descending, ties by `path_order_key`, raises `ValueError` when `n < 1`, and `nbest(lattice, scores, 1) == [viterbi(lattice, scores)]`.
- `lattice_scorer.crf.reference.best_gold_path(lattice: Lattice, gold: GoldDag, scores: LatticeScores) -> tuple[tuple[int, int], ...]` returns the highest-scoring gold path as its `gold.state_edges` states `(node index, output position after that node)` from `(0, 0)` to `(len(lattice.nodes) - 1, len(output))`, ties by `path_order_key` of its node sequence, and raises `ValueError` when `gold.state_edges is None`.
- `lattice_scorer.crf.reference.path_boundaries(lattice: Lattice, path: tuple[int, ...], is_boundary: Callable[[int, int], bool]) -> tuple[int, ...]` returns, ascending, every reading position `p` with `0 < p < len(lattice.reading)` where consecutive path nodes `a`, `b` meet at `p` and `is_boundary(lattice.nodes[a].rid, lattice.nodes[b].lid)` is true.
- `lattice_scorer.lattice.gold.GoldDag.state_edges: frozenset[tuple[tuple[int, int], tuple[int, int]]]` is a written interface: edges between states `(node index, output position after that node)`; `gold_paths` always sets it, and the gold paths are exactly the walks from `(0, 0)` to `(len(lattice.nodes) - 1, len(output))` over it.
- `lattice_scorer.segmenter.load_segmenter(segmenter_def: pathlib.Path, pos: Mapping[int, str]) -> Segmenter`, where `pos` is `MozcDict.pos` (id.def id to POS string); a malformed rule line raises `ValueError` naming file and line.
- `lattice_scorer.segmenter.Segmenter.is_boundary(rid_prev: int, lid_next: int) -> bool` is True when either id is 0 (BOS/EOS); otherwise it is the value of the first rule whose left pattern matches `pos[rid_prev]` and whose right pattern matches `pos[lid_next]`, and True when no rule matches; `Segmenter.rule_count: int` is the number of parsed rules, 101 at Mozc commit `40437a0731f6b358a5478b74f346e8c121c37342`.
- `lattice_scorer.coverage.classify.PreparedRow`: frozen dataclass `(reason: str, original: str, reading: NormalizedReading | None, lattice: Lattice | None, gold: GoldDag | None)`; `reason` is `COVERED` or one value of `REASONS`; `reading` is None only for `normalization_problem`; `lattice` is set exactly when the lattice was built (`reason` is `COVERED` or `oov_or_reading_error`); `gold` is set exactly when `reason == COVERED`. `lattice_scorer.coverage.classify.prepare_row(row: Row, normalizer, entries: Mapping[str, Sequence[DictEntry]], lattice_config: LatticeConfig, filters: Filters = Filters(), annotator: ReadingAnnotator | None = None) -> PreparedRow`; `classify_row` keeps its signature and returns `prepare_row(...).reason`.
- `lattice_scorer.evalset.partition.content_hash(normalized_reading: str, output: str) -> str` is the lowercase hex sha256 of `(normalized_reading + "\x00" + output).encode("utf-8")`; `lattice_scorer.evalset.partition.EVAL_MODULUS: int = 32`; `lattice_scorer.evalset.partition.partition_of(content_hash: str) -> str` returns `"eval"` when `int(content_hash[:8], 16) % EVAL_MODULUS == 0`, else `"train"`; `lattice_scorer.evalset.partition.is_train_row(row: Row, normalizer) -> bool` returns False when `normalizer.normalize(row.input)` raises, else `partition_of(content_hash(normalizer.normalize(row.input).text, row.output)) == "train"`.
- `lattice_scorer.evalset.config.load_evalset_config(path: pathlib.Path) -> EvalsetConfig` reads `lattice_scorer/configs/evalset.yaml`; `EvalsetConfig` is a frozen dataclass with at least `manifest: pathlib.Path` (configured as `lattice_scorer/evalsets/m002/manifest.tsv`), `meta: pathlib.Path` (configured as `lattice_scorer/evalsets/m002/meta.json`), `text: pathlib.Path` (configured as data/evalset/m002/eval.jsonl), `normalization_table: pathlib.Path`, `filters: Filters`, and `lattice: LatticeConfig`; relative paths resolve against `lattice_scorer/`; a bad or missing key raises an error naming the key.
- Manifest `lattice_scorer/evalsets/m002/manifest.tsv`: UTF-8 with `\n` line ends; header line exactly `subset\trow_index\tcontent_hash\tkind\tcut_reading\tcut_output` (tab-separated); one row per eval sample sorted by subset in `SUBSETS` order, then `row_index`; `row_index` is the 0-based position of the row in `stream_subset(subset)`; `kind` is `full` or `partial`; `cut_reading` is the cut position in the normalized reading and `cut_output` the matching output position (for `full` they equal the normalized reading length and `len(output)`). There is no `input`, `output`, or `left_context` column.
- `lattice_scorer/evalsets/m002/meta.json`: a JSON object with at least `dataset_revision` (str), `mozc_commit` (str), and `per_subset`, an object keyed by subset file name whose values hold integers `extracted` (eval-partition rows examined during selection), `covered` (rows among them that pass the M001 filters and have a gold path; equals the selected count), `full`, and `partial`.
- Regenerated eval-set text, configured as lattice_scorer/data/evalset/m002/eval.jsonl (git-ignored): one JSON object per manifest row in manifest order with exactly the keys `subset`, `row_index`, `content_hash`, `kind`, `cut_reading`, `cut_output`, `input`, `output`, `left_context`, `full_input`, `full_output`; `full_input`/`full_output` are the dataset row's `input`/`output`; `input` is `full_input` cut at the original-string offset of `cut_reading` (whole for `full`); `output` is `full_output[:cut_output]`; `left_context` is the row's `left_context`.
- Eval-set commands, run from `lattice_scorer/`: `uv run python -m lattice_scorer.evalset build [--config configs/evalset.yaml] --out-dir DIR [--mozc-dir data/mozc]` writes manifest.tsv and meta.json into DIR; `uv run python -m lattice_scorer.evalset regenerate [--config configs/evalset.yaml] [--out PATH]` writes the text file (default: the config's `text`); `uv run python -m lattice_scorer.evalset check [--config configs/evalset.yaml] [--text PATH]` prints `overlap: 0` and exits 0 when every row passes, else prints the overlap count and the failing rows' subset and row_index and exits non-zero; missing inputs or a bad config exit 2 with `error: ...` on stderr.
- Eval command, run from `lattice_scorer/`: `uv run python eval.py [--config configs/eval.yaml] [--mode neural-free] --out-dir DIR [--mozc-dir data/mozc]` writes eval.json and eval.md into DIR; `neural-free` is the default and the only accepted mode in M002 (any other value exits 2); missing Mozc files, a missing eval-set text file, or a bad config exit 2 with `error: ...` naming the file or key.
- `lattice_scorer.evaluation.TABLE_HEADER` is exactly `| subset | input | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 | coverage |`; `eval.md` holds that header, a separator line, and five rows in the order (`train_wikipedia.jsonl`, `full`), (`train_wikipedia.jsonl`, `partial`), (`train_llm-jp-corpus-v3.jsonl`, `full`), (`train_llm-jp-corpus-v3.jsonl`, `partial`), (`all`, `all`); `count` is an integer and every other cell is a percentage with two decimals followed by `%`, or `n/a` when `count` is 0; `coverage` is the subset's `covered / extracted` from meta.json (`all` row: sums over subsets).
- `lattice_scorer.evaluation.METADATA_KEYS` is exactly (`mode`, `mozc_commit`, `dataset_revision`, `beta`, `alpha`, `top_n`, `evalset_manifest_sha256`, `runtime_seconds`); `eval.md` lists them after the table as `- key: value` lines in that order; `eval.json` holds the same cells and metadata.
- `lattice_scorer/configs/eval.yaml` holds `scale.beta` and `scale.alpha` (equal floats, the value chosen by `uv run python -m lattice_scorer.evaluation.fit_scale`) and `top_n` (10).

## Intent coverage

- SC2

## Acceptance criteria

1. SC2: from `lattice_scorer/`, after fetching Mozc and regenerating the eval-set text, `uv run python eval.py --config configs/eval.yaml --mode neural-free --out-dir data/eval` exits 0 and writes `eval.md`/`eval.json` with top-1, top-N, CER, 区切り precision/recall/F1, and coverage for each subset × {full, partial} plus the `all` row, in the Interface contract format, with metadata naming the mode, Mozc commit, dataset revision, β, α, N, manifest sha256, and runtime.
2. E5 (held-out, `test_e5_top_n_distinct_surfaces`): top-N は表記の文字列で重複を除いた上位 N 件で判定する（記者 と 記＋者 は同じ表記なので 1 件）。N は設定値で既定 10。
3. E6 (held-out, `test_e6_exact_match_and_codepoint_cer`): 文正解は予測表記と正解の `output` の完全一致（元の文字のまま、正規化しない）。CER は Unicode コードポイント単位のレーベンシュタイン距離の総和を正解の文字数の総和で割る。
4. E7 (held-out, `test_e7_boundary_f1_definition`): 区切り F1 の境界は正規化後の読みの位置で数え、先頭と末尾は含めない。正解の境界は、正解経路のうちニューラルなしスコアが最も高い経路（同点は E2 の順）にセグメンタを適用して決める。集計はマイクロ平均。予測・正解とも境界がない文は、適合率・再現率の分母に足さない。
5. E8 (held-out, `test_e8_zero_count_cells_report_na`): 件数 0 の集計セル（例: あるサブセットの途中入力が 0 件）でも異常終了せず、件数 0 と各指標を n/a として出力する。
6. `uv run python -m lattice_scorer.evaluation.fit_scale --config configs/eval.yaml --out-dir data/fit --check` exits 0: the committed `scale.beta == scale.alpha` is the grid argmax of dev gold-path log-likelihood over training-partition rows only.
7. Error states: missing eval-set text or Mozc files and an unknown `--mode` exit 2 with `error: ...` naming the problem; the real-output test (`LATTICE_EVAL_JSON`) passes on the CLI run in Verify.
8. N2 is visible in the code: prediction functions take only the lattice and scores; gold data enters only scoring and the gold side of 区切り F1.

## Verify

```bash
test -s lattice_scorer/tests/test_eval_metrics.py && test -s lattice_scorer/eval.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && cd tests && uv run pytest test_eval_metrics.py test_eval_cli.py && cd .. && uv run python -m lattice_scorer.evalset regenerate && uv run python -m lattice_scorer.evaluation.fit_scale --out-dir data/fit --check && uv run python eval.py --mode neural-free --out-dir data/eval && cd tests && LATTICE_EVAL_JSON=$OLDPWD/data/eval/eval.json uv run pytest -rs test_eval_cli.py'
```

Heavy: yes

## Log

- 2026-12-13 — created by planner
- 2026-12-13 — build_T005: added `lattice_scorer/eval.py` (thin wrapper) and `lattice_scorer.evaluation` (`__init__`: eval.yaml strict config naming keys, `predict` (lattice + scores only, N2) separate from `score_prediction` (only place gold/output/best_gold_path are used), rankings with `neural_free_scores(..., 1.0, 1.0)` (scale invariance stated in the docstring), distinct-surface top-N by doubling the N-best request, manifest/meta/text consistency checks, forked worker pool (`workers: 0` = all CPUs; results order-stable, tested equal to 1 worker), TABLE_HEADER/METADATA_KEYS output exactly per Interface contract, exit 2 for unknown `--mode`/missing Mozc file incl. segmenter.def/missing text/bad key, exit 1 naming subset/row_index for a record without gold path; `__main__`; `metrics.py` E5–E8 definitions; `fit_scale.py` training-partition-only seeded dev split (200 COVERED rows per subset), grid argmax of Σ(gold_log_partition − log_partition), fit.json/fit.md, `--check`), `configs/eval.yaml` (scale.beta = scale.alpha = 0.0009 from the fit, top_n 10, grid 0.0005–0.003), `tests/test_eval_metrics.py` (4 held-out E5–E8 tests), `tests/test_eval_cli.py` (fixture Mozc + synthetic eval set, error states, fit, real-output test). Fit LL (400 dev rows): 0.0008 −3152.25, 0.0009 −3092.57 (argmax), 0.001 −3133.86. Baseline (top1/topN/CER/区切りF1/coverage): wiki full 1272 52.67/76.81/9.29/97.18/56.12%; wiki partial 1228 72.39/88.44/8.51/97.19/56.12%; llm full 1289 58.26/80.14/7.04/98.24/69.27%; llm partial 1211 74.15/92.49/7.22/98.04/69.27%; all 5000 64.16/84.32/8.07/97.67/62.00%; runtime ~92 s (16 workers). Full suite 219 passed, 4 skipped. Verify (dispatch_driver verify, not evidence): pass, exit 0.
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t005-verify): pass, exit 0; output tail:
  ```
  regenerating 5000 rows at revision 7d9c9ea36347b638a627c1d264da48ebc7eb38aa ...
  wrote 5000 rows to /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t005-verify/lattice_scorer/data/evalset/m002/eval.jsonl
  loading Mozc dictionary from mozc/ ...
  train_wikipedia.jsonl: selecting 200 covered training-partition dev rows ...
  train_llm-jp-corpus-v3.jsonl: selecting 200 covered training-partition dev rows ...
  fitting over 12 grid points on 400 dev rows ...
  loading Mozc dictionary from mozc/ ...
  train_wikipedia.jsonl: scoring 2500 records with 16 worker(s) ...
  train_wikipedia.jsonl: 500/2500 records scored
  train_wikipedia.jsonl: 1000/2500 records scored
  train_wikipedia.jsonl: 1500/2500 records scored
  train_wikipedia.jsonl: 2000/2500 records scored
  train_wikipedia.jsonl: 2500/2500 records scored
  train_llm-jp-corpus-v3.jsonl: scoring 2500 records with 16 worker(s) ...
  train_llm-jp-corpus-v3.jsonl: 500/2500 records scored
  train_llm-jp-corpus-v3.jsonl: 1000/2500 records scored
  train_llm-jp-corpus-v3.jsonl: 1500/2500 records scored
  train_llm-jp-corpus-v3.jsonl: 2000/2500 records scored
  train_llm-jp-corpus-v3.jsonl: 2500/2500 records scored
  wrote eval.json and eval.md to data/eval in 91.31 s
  ```
