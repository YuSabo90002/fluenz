---
id: T008
title: Write the M001 milestone report with aggregate coverage results and next decision points
wave: 3
deps: [T006]
status: done
agent: build_T008
base: 3ff189610c67d498b5a2be0126c17d03e3f1401c
worktree: null
task_branch: null
files:
  - lattice_scorer/reports/M001-coverage.md
  - lattice_scorer/tests/test_milestone_report.py
---

# T008 — Write the M001 milestone report with aggregate coverage results and next decision points

## Context

Spec §12 asks for a short report at the end of each milestone: a results
summary and the points that need a decision next. M001's result is the
per-subset coverage and drop-reason breakdown produced by the coverage CLI
(T006) at `lattice_scorer/configs/coverage.yaml`. Open items the report should address,
from SYNTHESIS "Still unknown" and INTENT Risks: true subset-wide rates of
ASCII/digit/kanji-leak rows (now measured), whether the medium-confidence
normalization and identity-node rules give acceptable coverage, the share of
`number_read_as_kana`/`latin_read_as_kana` drops under the number-conversion
veto, and any implication for M002's fixed evaluation set.

## Approach

- Produce the numbers by running, inside the devShell from `lattice_scorer/`,
  the fetch script and then
  `uv run python -m lattice_scorer.coverage --config configs/coverage.yaml --out-dir data/coverage`;
  copy the `coverage.md` table and metadata list verbatim into the report.
  Do not change the config to get different numbers.
- Report sections: `## 結果の要約` (a few sentences interpreting the
  numbers), `## 被覆率` (the copied table and metadata list), and
  `## 次の判断点` (numbered decision points with a recommendation each).
- N3: the committed report holds aggregate numbers only — no dataset row
  text. If an example is essential, describe its pattern in words instead of
  quoting the row.
- The test parses the report: both subsets present, `extracted >= 2000`,
  covered plus the six reason counts equals extracted for each subset,
  coverage percentage consistent with covered/extracted to two decimals, the
  metadata `mozc_commit` equals `MOZC_COMMIT` and `dataset_revision` equals
  `DATASET_REVISION`, and both prose sections are non-empty.

## Interface contract

- `lattice_scorer.dict.fetch.MOZC_COMMIT: str = "40437a0731f6b358a5478b74f346e8c121c37342"`.
- `lattice_scorer.data.stream` constants: `DATASET_ID: str = "Miwa-Keita/zenz-v2.5-dataset"`, `DATASET_REVISION: str = "7d9c9ea36347b638a627c1d264da48ebc7eb38aa"`, `SUBSETS: tuple[str, str] = ("train_wikipedia.jsonl", "train_llm-jp-corpus-v3.jsonl")`.
- Coverage command, run from lattice_scorer: `uv run python -m lattice_scorer.coverage [--config CONFIG] --out-dir DIR [--mozc-dir MOZC]`; CONFIG defaults to configs/coverage.yaml and MOZC to data/mozc (both relative to lattice_scorer); writes coverage.json and coverage.md into DIR; exit 0 on success, including empty or all-dropped subsets.
- coverage.md table: exactly the header line `| subset | extracted | covered | coverage | length_filter | reading_has_kanji | number_read_as_kana | latin_read_as_kana | oov_or_reading_error | normalization_problem |`, then one row per subset in `SUBSETS` order with integer counts and coverage as a percentage with two decimals followed by `%`.
- coverage.md metadata: a bullet list with one `- key: value` line per key, exactly the keys `sampling_method`, `seed`, `rows_per_subset`, `buffer_size`, `stride`, `mozc_commit`, `dataset_revision`, `max_word_len`, `topk_per_span`, `unk_max_len`, `unk_pos_id`, `unk_char_cost`, `identity_cost`, `unk_span_cost`, `skipped_spelling_correction`.

## Intent coverage

- SC6

## Acceptance criteria

1. SC6: `lattice_scorer/reports/M001-coverage.md` exists with `## 結果の要約`, `## 被覆率`, and `## 次の判断点` sections; the coverage table and metadata come from a real CLI run at `lattice_scorer/configs/coverage.yaml` and the decision points are numbered with a recommendation each.
2. `tests/test_milestone_report.py` passes and checks the structure, the per-subset sum invariant, the coverage percentages, and the Mozc commit and dataset revision values.
3. The report contains no dataset row text (N3).

## Verify

```bash
test -s lattice_scorer/tests/test_milestone_report.py && test -s lattice_scorer/reports/M001-coverage.md && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && cd tests && uv run pytest test_milestone_report.py'
```

Heavy: no

## Log

- 2026-12-13 — created by planner
- 2026-12-13 — build_T008: ran fetch + coverage CLI at configs/coverage.yaml unchanged (exit 0; wikipedia 1703/3000 = 56.77%, llm-jp 2022/3000 = 67.40%; counts identical to T006 receipt). Wrote `lattice_scorer/reports/M001-coverage.md` (Japanese; ## 結果の要約, ## 被覆率 with coverage.md table and 15-key metadata copied verbatim, ## 次の判断点 with 7 numbered points each carrying 推奨; aggregate numbers and settings only, no row text). Added `lattice_scorer/tests/test_milestone_report.py` (sections, numbered points with 推奨, subset rows in SUBSETS order, extracted >= 2000, sum invariant, percent to 2 decimals, metadata keys, MOZC_COMMIT and DATASET_REVISION). dispatch_driver verify: pass, 5 passed (not evidence).
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t008-verify): pass, exit 0; output tail:
  ```
   + networkx==3.7
   + numpy==2.5.5
   + onnxruntime==1.32.0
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
