---
id: T006
title: Add the coverage report CLI with ordered drop-reason classification and per-subset reports
wave: 2
deps: [T002, T003, T004, T005]
status: done
agent: build_T006
base: b75d335a2891b676fcf5f1947993c725d30c1363
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/coverage/__init__.py
  - lattice_scorer/src/lattice_scorer/coverage/__main__.py
  - lattice_scorer/src/lattice_scorer/coverage/classify.py
  - lattice_scorer/src/lattice_scorer/coverage/report.py
  - lattice_scorer/configs/coverage.yaml
  - lattice_scorer/tests/test_coverage.py
---

# T006 — Add the coverage report CLI with ordered drop-reason classification and per-subset reports

## Context

Spec §12 M1: take a few thousand rows from each zenz-v2.5-dataset subset,
build lattices, search gold paths, and report coverage and drop reasons per
subset. Pipeline per row: dataset reading (via the reading hook) → one
normalizer (also applied to Mozc keys at load) → filter → lattice → gold DAG.
Drop-reason taxonomy (SYNTHESIS "Drop-reason taxonomy", INTENT E7), checked in
this fixed order, first match wins: `length_filter` (normalized reading
length outside 2–60), `reading_has_kanji` (normalized reading contains a CJK
ideograph), `number_read_as_kana` (output has more ASCII/full-width digits
than the input), `latin_read_as_kana` (output has more Latin letters than the
input), `oov_or_reading_error` (no gold path otherwise),
`normalization_problem` (any rule-table failure). Sampling is a seeded
buffered shuffle or stride and must be stated in the report; the Mozc commit,
dataset revision, and pruning settings are recorded (SC3, spec §13).

## Approach

- `lattice_scorer/configs/coverage.yaml` holds every knob: `rows_per_subset` (default 3000),
  `seed`, sampling `method` and `buffer_size`/`stride`, subsets, the
  normalization table path (`lattice_scorer/configs/normalization.yaml`), lattice settings
  (`max_word_len`, `topk_per_span`, `unk_max_len`, unknown/identity costs,
  `unk_pos_id`) and the length bounds 2 and 60. Record `unk_pos_id` as the
  id that `MozcDict.pos_id(UNKNOWN_POS_LABEL)` resolves at the pinned commit;
  the CLI fails non-zero if the configured value disagrees with the loaded
  id.def.
- Load Mozc with `key_normalizer=normalizer.normalize_key` so keys and
  readings go through the same function.
- When normalization raises or breaks the `NormalizedReading` invariants, no
  earlier check can be evaluated on that row; count it as
  `normalization_problem`. Otherwise apply the checks in the fixed order.
- Outputs are deterministic for a given config: no timestamps, host names,
  or absolute paths; stable key order. A subset with zero extracted rows has
  coverage 0 (no division error).
- N3 (judgment prohibition) — Must not: データセットの本文（CC BY-SA
  4.0／ODC-BY の文）を出典・ライセンス表示なしに公開リポジトリへコミットする。
  Detail: コミットされる被覆率レポートは集計値のみ。行の例を出す場合は
  git-ignore された出力先に置くか、出典ファイル名とライセンスを併記する。
  `coverage.json`/`coverage.md` therefore carry aggregate numbers only; any
  per-row examples go to a separate file under the git-ignored
  `lattice_scorer/data/` tree and name the source file and its license.
- The test file uses small fixture dictionaries and synthetic `Row`s (no
  network, no Mozc). Its real-report test runs only when the environment
  variable `LATTICE_COVERAGE_JSON` names a CLI-produced `coverage.json`, and
  then checks both subsets, `extracted >= 2000` each, the sum invariant, and
  the metadata keys.
- No CRF, Viterbi, marginals, segmenter, or `eval.py` (M002); no virtual nodes.

## Interface contract

- Fetch command, run from lattice_scorer: `uv run python -m lattice_scorer.dict.fetch [--dest DIR]`; DIR defaults to data/mozc (relative to lattice_scorer); exit 0 when all 13 files are present and sha256-verified; non-zero with the offending file name on stderr on any download failure or mismatch; the destination holds dictionary00.txt … dictionary09.txt, connection_single_column.txt, id.def, segmenter.def (flat names).
- `lattice_scorer.dict.fetch.MOZC_COMMIT: str = "40437a0731f6b358a5478b74f346e8c121c37342"`.
- `lattice_scorer.dict.loader.DictEntry`: frozen dataclass `(key: str, lid: int, rid: int, cost: int, surface: str)`; `key` is the normalized key when a normalizer was supplied to `load_mozc`.
- `lattice_scorer.dict.loader.load_mozc(mozc_dir: pathlib.Path, key_normalizer: Callable[[str], str] | None = None) -> MozcDict`; `MozcDict` attributes `entries: dict[str, list[DictEntry]]` (keyed by `DictEntry.key`), `connection: ConnectionMatrix` (attribute `size: int`, method `cost(rid_prev: int, lid_next: int) -> int`), `pos: dict[int, str]` (from id.def), `skipped_spelling_correction: int`; method `pos_id(label: str) -> int` returns the unique id whose POS string equals `label` and raises `KeyError` otherwise; constant `lattice_scorer.dict.loader.UNKNOWN_POS_LABEL: str` is the exact id.def POS string for 名詞,一般 at the pinned commit.
- `lattice_scorer.data.stream` constants: `DATASET_ID: str = "Miwa-Keita/zenz-v2.5-dataset"`, `DATASET_REVISION: str = "7d9c9ea36347b638a627c1d264da48ebc7eb38aa"`, `SUBSETS: tuple[str, str] = ("train_wikipedia.jsonl", "train_llm-jp-corpus-v3.jsonl")`.
- `lattice_scorer.data.stream.Row`: frozen dataclass `(source: str, input: str, output: str, left_context: str | None)` where `source` is the subset file name; `lattice_scorer.data.stream.stream_subset(subset: str, revision: str = DATASET_REVISION) -> Iterator[Row]` streams only (no bulk download).
- `lattice_scorer.data.sample.sample_rows(rows: Iterable[Row], n: int, seed: int, method: str, buffer_size: int = 10000, stride: int = 1) -> list[Row]`; `method` is `"buffered_shuffle"` or `"stride"` (otherwise `ValueError`); deterministic for equal arguments and input order; returns fewer than `n` rows when the input is shorter.
- `lattice_scorer.data.reading.ReadingAnnotator`: Protocol with `annotate(row: Row) -> str`; `lattice_scorer.data.reading.DatasetReading` implements it and returns `row.input`.
- `lattice_scorer.normalize.NormalizedReading`: frozen dataclass `(text: str, offsets: tuple[int, ...])` with `len(offsets) == len(text) + 1`, `offsets[0] == 0`, `offsets[-1] == len(original)`, non-decreasing; normalized character `i` comes from `original[offsets[i]:offsets[i + 1]]`.
- `lattice_scorer.normalize.load_normalizer(path: pathlib.Path) -> Normalizer`; `Normalizer.normalize(original: str) -> NormalizedReading`; `Normalizer.normalize_key(key: str) -> str` equals `normalize(key).text`; the default rule table is lattice_scorer/configs/normalization.yaml.
- `lattice_scorer.lattice.node.Node`: frozen dataclass `(start: int, end: int, surface: str, lid: int, rid: int, cost: int, is_unk: int)`; `lattice_scorer.lattice.node.Lattice` attributes `reading: str` (normalized text) and `nodes: list[Node]` with `nodes[0]` = BOS `Node(0, 0, "", 0, 0, 0, 0)` and `nodes[-1]` = EOS `Node(n, n, "", 0, 0, 0, 0)` for `n = len(reading)`; methods `starting_at(pos: int) -> list[int]` and `ending_at(pos: int) -> list[int]` return node indices.
- `lattice_scorer.lattice.build.LatticeConfig`: frozen dataclass `(unk_pos_id: int, max_word_len: int = 16, topk_per_span: int = 32, unk_max_len: int = 8, unk_char_cost: int = 32767, identity_cost: int = 32767, unk_span_cost: int = kMaxCost // 2)` with `kMaxCost` Mozc's constant at the pinned commit; `lattice_scorer.lattice.build.build_lattice(reading: NormalizedReading, original: str, entries: Mapping[str, Sequence[DictEntry]], config: LatticeConfig) -> Lattice`.
- `lattice_scorer.lattice.gold.GoldDag`: frozen dataclass `(node_ids: frozenset[int], edges: frozenset[tuple[int, int]])` over `Lattice.nodes` indices with method `paths() -> Iterator[tuple[int, ...]]` yielding every BOS→EOS gold path; `lattice_scorer.lattice.gold.gold_paths(lattice: Lattice, output: str) -> GoldDag | None` returns `None` when no path's surfaces concatenate to `output`.
- Coverage command, run from lattice_scorer: `uv run python -m lattice_scorer.coverage [--config CONFIG] --out-dir DIR [--mozc-dir MOZC]`; CONFIG defaults to configs/coverage.yaml and MOZC to data/mozc (both relative to lattice_scorer); writes coverage.json and coverage.md into DIR; exit 0 on success, including empty or all-dropped subsets.
- coverage.md table: exactly the header line `| subset | extracted | covered | coverage | length_filter | reading_has_kanji | number_read_as_kana | latin_read_as_kana | oov_or_reading_error | normalization_problem |`, then one row per subset in `SUBSETS` order with integer counts and coverage as a percentage with two decimals followed by `%`.
- coverage.md metadata: a bullet list with one `- key: value` line per key, exactly the keys `sampling_method`, `seed`, `rows_per_subset`, `buffer_size`, `stride`, `mozc_commit`, `dataset_revision`, `max_word_len`, `topk_per_span`, `unk_max_len`, `unk_pos_id`, `unk_char_cost`, `identity_cost`, `unk_span_cost`, `skipped_spelling_correction`.

## Intent coverage

- SC3

## Acceptance criteria

1. SC3: `uv run python -m lattice_scorer.coverage --config configs/coverage.yaml --out-dir DIR` run inside the devShell streams thousands of sampled rows (at least 2000) from each of `train_wikipedia.jsonl` and `train_llm-jp-corpus-v3.jsonl`, and writes per-subset gold-path coverage and the six drop-reason counts, plus sampling method, seed, Mozc commit, dataset revision, and pruning settings; a second run with the same config and seed produces byte-identical `coverage.json` and `coverage.md`.
2. E4 (held-out, `test_e4_empty_and_all_dropped_subsets`): 抽出件数 0、または全件が捨てられたサブセットでも異常終了せず、被覆率 0 と件数内訳（0 を含む）を出力する。
3. E5 (held-out, `test_e5_length_filter_bounds`): 読み長フィルタは正規化後の読みで 2 以上 60 以下（両端を含む）。1 文字と 61 文字は length_filter で捨て、2 文字と 60 文字は残す。
4. E6 (held-out, `test_e6_length_counts_normalized_codepoints`): 読みの長さは正規化後（ひらがな化・幅寄せ後）の Unicode コードポイント数で数える。ー は 1 文字として数え、連続を圧縮しない。
5. E7 (held-out, `test_e7_first_matching_reason_only`): 複数の捨てる理由に当てはまる行は、固定順 length_filter → reading_has_kanji → number_read_as_kana → latin_read_as_kana → oov_or_reading_error → normalization_problem の最初の 1 件だけに数える。
6. E8 (held-out, `test_e8_integer_counts_sum_to_extracted`): 件数は整数で出し、サブセットごとに「被覆件数 + 各理由の捨てた件数の合計 = 抽出件数」が成り立つ。割合は件数から計算して表示する。
7. `coverage.md` follows the table header and metadata keys in the Interface contract exactly, and neither output file contains dataset row text.

## Verify

```bash
test -s lattice_scorer/tests/test_coverage.py && test -s lattice_scorer/configs/coverage.yaml && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && cd tests && uv run pytest test_coverage.py && cd .. && uv run python -m lattice_scorer.dict.fetch && uv run python -m lattice_scorer.coverage --out-dir data/coverage-a && uv run python -m lattice_scorer.coverage --out-dir data/coverage-b && diff -r data/coverage-a data/coverage-b && cd data/coverage-a && test -s coverage.md && LATTICE_COVERAGE_JSON=$PWD/coverage.json && cd ../../tests && LATTICE_COVERAGE_JSON=$LATTICE_COVERAGE_JSON uv run pytest test_coverage.py'
```

Heavy: yes

## Log

- 2026-12-13 — created by planner
- 2026-12-13 — build_T006 coder: added `lattice_scorer.coverage` (classify.py ordered first-match drop reasons; normalization failure/invariant break counted as normalization_problem before other checks; number/latin checks compare output vs annotated reading, ASCII + full-width; kanji = CJK ideograph ranges plus 々〻), report.py (integer counts, coverage from counts, exact md header + 15 metadata keys, JSON adds dataset_id/subsets/normalization_table/length bounds; aggregate only, no row text, no per-row examples file), __main__.py (config validation naming keys, missing Mozc files named, unk_pos_id checked against `pos_id(UNKNOWN_POS_LABEL)`), configs/coverage.yaml (buffered_shuffle seed 20261213 buffer 20000, unk_pos_id 1851), tests/test_coverage.py (E4–E8 held-out tests, fixture Mozc, LATTICE_COVERAGE_JSON real-report test). Coder Verify via dispatch_driver: pass (23 passed incl. real report; diff -r a/b identical). Observed: train_wikipedia.jsonl 3000 extracted, 1703 covered (56.77%), length 651, kanji 16, number 376, latin 91, oov 163, norm 0; train_llm-jp-corpus-v3.jsonl 3000 extracted, 2022 covered (67.40%), length 337, kanji 10, number 293, latin 196, oov 142, norm 0; skipped_spelling_correction 60.
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t006-verify): pass, exit 0; output tail:
  ```
  train_llm-jp-corpus-v3.jsonl: covered 2022/3000
  loading Mozc dictionary from mozc/ ...
  train_wikipedia.jsonl: streaming and sampling up to 3000 rows ...
  train_wikipedia.jsonl: sampled 3000 rows; building lattices ...
  train_wikipedia.jsonl: 500/3000 rows classified
  train_wikipedia.jsonl: 1000/3000 rows classified
  train_wikipedia.jsonl: 1500/3000 rows classified
  train_wikipedia.jsonl: 2000/3000 rows classified
  train_wikipedia.jsonl: 2500/3000 rows classified
  train_wikipedia.jsonl: 3000/3000 rows classified
  train_wikipedia.jsonl: covered 1703/3000
  train_llm-jp-corpus-v3.jsonl: streaming and sampling up to 3000 rows ...
  train_llm-jp-corpus-v3.jsonl: sampled 3000 rows; building lattices ...
  train_llm-jp-corpus-v3.jsonl: 500/3000 rows classified
  train_llm-jp-corpus-v3.jsonl: 1000/3000 rows classified
  train_llm-jp-corpus-v3.jsonl: 1500/3000 rows classified
  train_llm-jp-corpus-v3.jsonl: 2000/3000 rows classified
  train_llm-jp-corpus-v3.jsonl: 2500/3000 rows classified
  train_llm-jp-corpus-v3.jsonl: 3000/3000 rows classified
  train_llm-jp-corpus-v3.jsonl: covered 2022/3000
  ```
