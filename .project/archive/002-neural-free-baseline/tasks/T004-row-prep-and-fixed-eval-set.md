---
id: T004
title: Refactor classify_row into a reusable row-preparation step and build, commit, regenerate, and check the fixed hash-partitioned eval set
wave: 2
deps: [T001]
status: done
agent: build_T004
base: 4d0070fbee4ec41758ea132463d0afcfda628560
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/coverage/classify.py
  - lattice_scorer/src/lattice_scorer/evalset/__init__.py
  - lattice_scorer/src/lattice_scorer/evalset/__main__.py
  - lattice_scorer/src/lattice_scorer/evalset/config.py
  - lattice_scorer/src/lattice_scorer/evalset/partition.py
  - lattice_scorer/src/lattice_scorer/evalset/build.py
  - lattice_scorer/configs/evalset.yaml
  - lattice_scorer/evalsets/m002/manifest.tsv
  - lattice_scorer/evalsets/m002/meta.json
  - lattice_scorer/tests/test_prepare_row.py
  - lattice_scorer/tests/test_evalset.py
---

# T004 — Refactor classify_row into a reusable row-preparation step and build, commit, regenerate, and check the fixed hash-partitioned eval set

## Context

INTENT SC3 and Scope: in fix the eval set for M002 and every later
comparison: a deterministic content hash of the normalized reading and
`output` splits rows into eval and train (identical content always lands in
the same partition, E11); from each subset take 2,500 rows that pass the M001
filters and have a gold path (about 5,000 total); seeded-select half of each
subset for partial input, cut at a node boundary of the highest
neural-free-scoring gold path (ties by E2 order) with the output cut at the
matching `state_edges` position (E9); commit a manifest without text and
regenerate the text from the pinned dataset revision into the git-ignored
`lattice_scorer/data/` (N3). The dataset has no stable row ids or held-out
split (evidence-codebase.md), so the manifest identifies rows by subset and
0-based stream index. M001's `classify_row`
(`lattice_scorer/src/lattice_scorer/coverage/classify.py`) builds the lattice
and gold DAG but returns only a reason string; it is refactored into a
reusable step without changing coverage CLI output (INTENT Must not break:
M001 numbers 3000/1703/56.77% and 3000/2022/67.40%).

## Approach

- `prepare_row` holds the existing filter order and logic verbatim;
  `classify_row` keeps its signature and delegates. `lattice_scorer.coverage`
  (`lattice_scorer/src/lattice_scorer/coverage/__main__.py`, `lattice_scorer/src/lattice_scorer/coverage/report.py`) and `lattice_scorer/tests/test_coverage.py` stay untouched.
- `lattice_scorer/src/lattice_scorer/evalset/partition.py` implements the Interface contract exactly (the hash,
  modulus, and train/eval rule are frozen for M003 onward; INTENT
  Constraints). `is_train_row` is the training-side split function M003 uses.
- `lattice_scorer/src/lattice_scorer/evalset/build.py` + `lattice_scorer/src/lattice_scorer/evalset/__main__.py` (`build`, `regenerate`, `check`
  subcommands; CLI style of `lattice_scorer.coverage.__main__`: strict
  `_get`-style config validation naming the key, exit 2 with `error: ...`).
  Stream each subset with `stream_subset` and enumerate stream indices; keep
  eval-partition rows; select deterministically with the config seed (not
  just the stream head — the files are ordered, M001 risk; record the method
  and its knobs in meta.json); run `prepare_row` with the M001 filter and
  lattice settings (copy `lattice_scorer/configs/coverage.yaml` values into
  `lattice_scorer/configs/evalset.yaml`, the default `--config`); stop at 2,500 covered rows per subset; record
  `extracted` and `covered` per subset.
- Cut rule (E9): rank gold paths with `best_gold_path(lattice, gold,
  neural_free_scores(lattice, connection, 1.0, 1.0))` — with β = α the argmax
  is invariant to the shared scale, and scale 1.0 keeps integer sums exact,
  so the choice does not depend on the β fitted later in T005. Candidate cuts
  are that path's inner node boundaries (excluding 0 and n); choose one with a
  seeded RNG; `cut_output` is the output position of the state at that
  boundary. A row selected for partial input with no inner boundary stays
  `full`. At build time assert that normalizing the cut original prefix
  (`full_input[:offsets[cut_reading]]`) yields exactly
  `reading.text[:cut_reading]` and that the cut sample has a gold path in its
  own lattice; fail loudly (non-zero exit naming subset/row_index), never
  drop silently.
- Determinism (E10): no timestamps, host names, or absolute paths in
  manifest/meta; stable key order; `json.dumps(..., ensure_ascii=False,
  sort_keys=True)`; regeneration writes one line per manifest row in manifest
  order and verifies each streamed row's content hash equals the manifest's
  (mismatch → non-zero exit).
- `check` reads the regenerated text: for every record it recomputes
  `content_hash` from `full_input`/`full_output` through the config's
  normalizer, requires it to equal the manifest hash, requires
  `partition_of(...) == "eval"`, and requires `is_train_row(Row(...))` to be
  False; it prints `overlap: N` and exits non-zero when N > 0.
- Run the builder once with real data and commit its
  `lattice_scorer/evalsets/m002/manifest.tsv` and `lattice_scorer/evalsets/m002/meta.json` (aggregate counts and settings
  only). Text never enters git: `/lattice_scorer/data/` is already ignored.
- N3 (criterion SC3): the manifest has no `input`, `output`, or
  `left_context` column; dataset text appears only under
  `lattice_scorer/data/evalset/`.
- Tests: `lattice_scorer/tests/test_prepare_row.py` (prepare_row reasons and artifacts on
  fixture dictionaries and synthetic `Row`s, equal to `classify_row` for every
  reason); `lattice_scorer/tests/test_evalset.py` (hash/partition rule, E11 duplicates with
  different row indices land in the same partition, E9 cut rule on hand-made
  lattices, E10 build idempotency on a synthetic in-memory row stream and
  fixture dictionary, manifest header has no text columns, check reports
  non-zero overlap when a train row is injected). Offline; no network.
- Out of scope: training-side partial samples and augmentation (M003),
  sweet-ime JSONL export (M004), mid-word cuts (charter veto), virtual nodes.

## Interface contract

- Path: `tuple[int, ...]` of `Lattice.nodes` indices from BOS `0` to EOS `len(lattice.nodes) - 1`; consecutive nodes `a`, `b` satisfy `lattice.nodes[b].start == lattice.nodes[a].end`.
- `lattice_scorer.crf.scores.LatticeScores`: frozen dataclass `(node: tuple[float, ...], edge: Callable[[int, int], float])`; `node[i]` scores `lattice.nodes[i]`; `edge(a, b)` scores the transition from node index `a` to node index `b`; a path's score is the sum of its node scores plus the edge scores of its consecutive pairs.
- `lattice_scorer.crf.scores.neural_free_scores(lattice: Lattice, connection: ConnectionMatrix, beta: float, alpha: float) -> LatticeScores` with `node[i] == -beta * lattice.nodes[i].cost` and `edge(a, b) == -alpha * connection.cost(lattice.nodes[a].rid, lattice.nodes[b].lid)`.
- `lattice_scorer.crf.reference.path_order_key(lattice: Lattice, path: tuple[int, ...]) -> tuple[tuple[int, int, str, int, int, int], ...]` returns `(node.start, node.end, node.surface, node.lid, node.rid, i)` for each index `i` on the path, in path order; among paths with equal score the smaller key ranks first (INTENT E2).
- `lattice_scorer.crf.reference.best_gold_path(lattice: Lattice, gold: GoldDag, scores: LatticeScores) -> tuple[tuple[int, int], ...]` returns the highest-scoring gold path as its `gold.state_edges` states `(node index, output position after that node)` from `(0, 0)` to `(len(lattice.nodes) - 1, len(output))`, ties by `path_order_key` of its node sequence, and raises `ValueError` when `gold.state_edges is None`.
- `lattice_scorer.lattice.gold.GoldDag.state_edges: frozenset[tuple[tuple[int, int], tuple[int, int]]]` is a written interface: edges between states `(node index, output position after that node)`; `gold_paths` always sets it, and the gold paths are exactly the walks from `(0, 0)` to `(len(lattice.nodes) - 1, len(output))` over it.
- `lattice_scorer.coverage.classify.PreparedRow`: frozen dataclass `(reason: str, original: str, reading: NormalizedReading | None, lattice: Lattice | None, gold: GoldDag | None)`; `reason` is `COVERED` or one value of `REASONS`; `reading` is None only for `normalization_problem`; `lattice` is set exactly when the lattice was built (`reason` is `COVERED` or `oov_or_reading_error`); `gold` is set exactly when `reason == COVERED`. `lattice_scorer.coverage.classify.prepare_row(row: Row, normalizer, entries: Mapping[str, Sequence[DictEntry]], lattice_config: LatticeConfig, filters: Filters = Filters(), annotator: ReadingAnnotator | None = None) -> PreparedRow`; `classify_row` keeps its signature and returns `prepare_row(...).reason`.
- `lattice_scorer.evalset.partition.content_hash(normalized_reading: str, output: str) -> str` is the lowercase hex sha256 of `(normalized_reading + "\x00" + output).encode("utf-8")`; `lattice_scorer.evalset.partition.EVAL_MODULUS: int = 32`; `lattice_scorer.evalset.partition.partition_of(content_hash: str) -> str` returns `"eval"` when `int(content_hash[:8], 16) % EVAL_MODULUS == 0`, else `"train"`; `lattice_scorer.evalset.partition.is_train_row(row: Row, normalizer) -> bool` returns False when `normalizer.normalize(row.input)` raises, else `partition_of(content_hash(normalizer.normalize(row.input).text, row.output)) == "train"`.
- `lattice_scorer.evalset.config.load_evalset_config(path: pathlib.Path) -> EvalsetConfig` reads `lattice_scorer/configs/evalset.yaml`; `EvalsetConfig` is a frozen dataclass with at least `manifest: pathlib.Path` (configured as `lattice_scorer/evalsets/m002/manifest.tsv`), `meta: pathlib.Path` (configured as `lattice_scorer/evalsets/m002/meta.json`), `text: pathlib.Path` (configured as data/evalset/m002/eval.jsonl), `normalization_table: pathlib.Path`, `filters: Filters`, and `lattice: LatticeConfig`; relative paths resolve against `lattice_scorer/`; a bad or missing key raises an error naming the key.
- Manifest `lattice_scorer/evalsets/m002/manifest.tsv`: UTF-8 with `\n` line ends; header line exactly `subset\trow_index\tcontent_hash\tkind\tcut_reading\tcut_output` (tab-separated); one row per eval sample sorted by subset in `SUBSETS` order, then `row_index`; `row_index` is the 0-based position of the row in `stream_subset(subset)`; `kind` is `full` or `partial`; `cut_reading` is the cut position in the normalized reading and `cut_output` the matching output position (for `full` they equal the normalized reading length and `len(output)`). There is no `input`, `output`, or `left_context` column.
- `lattice_scorer/evalsets/m002/meta.json`: a JSON object with at least `dataset_revision` (str), `mozc_commit` (str), and `per_subset`, an object keyed by subset file name whose values hold integers `extracted` (eval-partition rows examined during selection), `covered` (rows among them that pass the M001 filters and have a gold path; equals the selected count), `full`, and `partial`.
- Regenerated eval-set text, configured as lattice_scorer/data/evalset/m002/eval.jsonl (git-ignored): one JSON object per manifest row in manifest order with exactly the keys `subset`, `row_index`, `content_hash`, `kind`, `cut_reading`, `cut_output`, `input`, `output`, `left_context`, `full_input`, `full_output`; `full_input`/`full_output` are the dataset row's `input`/`output`; `input` is `full_input` cut at the original-string offset of `cut_reading` (whole for `full`); `output` is `full_output[:cut_output]`; `left_context` is the row's `left_context`.
- Eval-set commands, run from `lattice_scorer/`: `uv run python -m lattice_scorer.evalset build [--config configs/evalset.yaml] --out-dir DIR [--mozc-dir data/mozc]` writes manifest.tsv and meta.json into DIR; `uv run python -m lattice_scorer.evalset regenerate [--config configs/evalset.yaml] [--out PATH]` writes the text file (default: the config's `text`); `uv run python -m lattice_scorer.evalset check [--config configs/evalset.yaml] [--text PATH]` prints `overlap: 0` and exits 0 when every row passes, else prints the overlap count and the failing rows' subset and row_index and exits non-zero; missing inputs or a bad config exit 2 with `error: ...` on stderr.

## Intent coverage

- SC2
- SC3

## Acceptance criteria

1. SC3: `lattice_scorer/evalsets/m002/manifest.tsv` and `meta.json` are committed; `build` with the committed config reproduces both byte for byte (E10); two `regenerate` runs produce byte-identical `eval.jsonl` (E10); `check` prints `overlap: 0` and exits 0, having verified that every row's recomputed content hash matches, is in the eval partition, and is excluded by `is_train_row` (E11); the manifest has no `input`, `output`, or `left_context` column and HEAD's `git ls-files` lists no eval-set text file (N3).
2. SC2 (eval-set part): the manifest holds 2,500 rows per subset from both subsets, about half of each `partial`, so eval.py can report full and partial input separately per subset; meta.json records `extracted`, `covered`, `full`, `partial` per subset.
3. E9 (held-out, `test_e9_partial_cut_at_best_gold_boundary`): 途中入力サンプルは、E7 と同じ正解経路のノード境界（先頭と末尾を除く）のうち、シード付きで選んだ 1 か所で読みを切り、出力も `state_edges` が示す対応位置で切る。切れる境界がない文は完全入力のまま扱う。
4. `prepare_row` returns the same reason as M001 `classify_row` for every reason (fixture tests), the existing `tests/test_coverage.py` passes unchanged, and the coverage CLI at `configs/coverage.yaml` reproduces the two M001 table rows of `lattice_scorer/reports/M001-coverage.md` exactly.
5. E11 is exercised by a test: two rows with equal normalized reading and `output` but different row indices get the same hash and partition.

## Verify

```bash
test -s lattice_scorer/tests/test_evalset.py && test -s lattice_scorer/evalsets/m002/manifest.tsv && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && cd tests && uv run pytest test_evalset.py test_prepare_row.py test_coverage.py && cd .. && uv run python -m lattice_scorer.coverage --out-dir data/coverage-m002 && cd reports && grep "^| train_" M001-coverage.md > ../data/m001-rows && cd ../data/coverage-m002 && grep "^| train_" coverage.md > ../m002-rows && cd ../.. && cmp data/m001-rows data/m002-rows && uv run python -m lattice_scorer.evalset build --out-dir data/evalset-rebuild && diff -r data/evalset-rebuild evalsets/m002 && mkdir -p data/evalset && uv run python -m lattice_scorer.evalset regenerate --out data/evalset/regen-a && uv run python -m lattice_scorer.evalset regenerate --out data/evalset/regen-b && cmp data/evalset/regen-a data/evalset/regen-b && uv run python -m lattice_scorer.evalset check --text data/evalset/regen-a && cd .. && test -z "$(git ls-files lattice_scorer/data)" && ! git ls-files lattice_scorer | grep -E "\.jsonl$"'
```

Heavy: yes

## Log

- 2026-12-13 — created by planner
- 2026-12-13 — build_T004 (coder): Implemented prepare_row/PreparedRow in coverage/classify.py (classify_row delegates), and added the evalset package (partition, config, build, CLI) plus configs/evalset.yaml, the committed evalsets/m002/manifest.tsv and meta.json from a real build, and the tests test_prepare_row.py and test_evalset.py. Real build: train_wikipedia.jsonl extracted 4455, covered 2500, full 1272, partial 1228; train_llm-jp-corpus-v3.jsonl extracted 3609, covered 2500, full 1289, partial 1211. Coder Verify (dispatch_driver, not evidence) exit 1. Every step passed up to the last one: 62 passed and 1 skipped, the coverage rows matched M001 under cmp (3000/1703 and 3000/2022), the rebuild was identical to evalsets/m002 under diff -r, regen-a and regen-b were identical under cmp, check printed `overlap: 0`, and `git ls-files lattice_scorer/data` was empty. The final clause `! git ls-files | grep -E "\.jsonl$"` fails because HEAD tracks the pipeline-owned `.project/build/verify-ledger.jsonl` (committed in b990a6c) and `.project/archive/001-dict-lattice-coverage/build/verify-ledger.jsonl`. These are outside the task files and cannot be changed by the coder. BLOCKED: plan defect. The Verify clause is meant to find eval-set text, but it also matches the GSD Path ledgers, so it can never pass. Suggested fix: scope it, e.g. `! git ls-files lattice_scorer | grep -E "\.jsonl$"`.
- 2026-12-13 — orchestrator plan-defect repair: Verify clause `! git ls-files | grep -E "\.jsonl$"` also matched the pipeline-owned `.project/build/verify-ledger.jsonl` ledgers and could never pass; scoped to `! git ls-files lattice_scorer | grep -E "\.jsonl$"`, which still covers every committed eval-set path (SC3/N3 search space is the package). Attempt-1 product files preserved and re-applied unchanged for landing.
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t004-verify): pass, exit 0; output tail:
  ```
  loading Mozc dictionary from mozc/ ...
  train_wikipedia.jsonl: streaming and selecting up to 2500 covered eval rows ...
  train_wikipedia.jsonl: 500 covered of 875 extracted
  train_wikipedia.jsonl: 1000 covered of 1750 extracted
  train_wikipedia.jsonl: 1500 covered of 2623 extracted
  train_wikipedia.jsonl: 2000 covered of 3533 extracted
  train_wikipedia.jsonl: 2500 covered of 4455 extracted
  train_wikipedia.jsonl: covered 2500/4455 extracted; 1228 partial, 1272 full
  train_llm-jp-corpus-v3.jsonl: streaming and selecting up to 2500 covered eval rows ...
  train_llm-jp-corpus-v3.jsonl: 500 covered of 742 extracted
  train_llm-jp-corpus-v3.jsonl: 1000 covered of 1442 extracted
  train_llm-jp-corpus-v3.jsonl: 1500 covered of 2179 extracted
  train_llm-jp-corpus-v3.jsonl: 2000 covered of 2893 extracted
  train_llm-jp-corpus-v3.jsonl: 2500 covered of 3609 extracted
  train_llm-jp-corpus-v3.jsonl: covered 2500/3609 extracted; 1211 partial, 1289 full
  wrote 5000 manifest rows to data/evalset-rebuild
  regenerating 5000 rows at revision 7d9c9ea36347b638a627c1d264da48ebc7eb38aa ...
  wrote 5000 rows to data/evalset/regen-a
  regenerating 5000 rows at revision 7d9c9ea36347b638a627c1d264da48ebc7eb38aa ...
  wrote 5000 rows to data/evalset/regen-b
  ```
