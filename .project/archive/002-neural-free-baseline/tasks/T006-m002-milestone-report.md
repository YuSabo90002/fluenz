---
id: T006
title: Write the M002 milestone report with baseline results, timing, eval-set summary, and next decision points
wave: 3
deps: [T002, T004, T005]
status: done
agent: build_T006
base: 65168dba08b789c514e7962e45936e686e3ec82a
worktree: null
task_branch: null
files:
  - lattice_scorer/reports/M002-baseline.md
  - lattice_scorer/tests/test_m002_report.py
---

# T006 — Write the M002 milestone report with baseline results, timing, eval-set summary, and next decision points

## Context

INTENT SC4: the baseline results record the Mozc commit, dataset revision,
and settings (including β and α), and a report summarizes M002 and the next
decision point (is the baseline Mozc-equivalent accuracy?). SC1 also requires
the batched-forward timing to appear in the milestone report. M001's report
(`lattice_scorer/reports/M001-coverage.md`, tested by
`lattice_scorer/tests/test_milestone_report.py`) is the style model: Japanese
prose, aggregate numbers copied verbatim from CLI output, no dataset text,
numbered decision points each with a recommendation. INTENT E12 is dismissed:
the numbers are copied from eval.py output as-is.

## Approach

- Run, from the repo root, `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && uv run python -m lattice_scorer.evalset regenerate --config configs/evalset.yaml && uv run python eval.py --config configs/eval.yaml --mode neural-free --out-dir data/eval && uv run python -m lattice_scorer.crf.timing --out-dir data/timing'`
  and copy `eval.md`'s table and metadata and `timing.md`'s table and
  metadata verbatim (except `runtime_seconds`, which may be rounded in prose
  but is copied verbatim in the metadata list). Record the exact command.
- `lattice_scorer/reports/M002-baseline.md` sections, in order:
  `## 結果の要約`, `## ベースライン評価` (eval table + metadata + β/α and how
  they were fitted: dev size, grid, command), `## 評価セット` (per-subset
  extracted/covered/full/partial from `lattice_scorer/evalsets/m002/meta.json`, the hash
  partition rule, the overlap-check result `overlap: 0`, and that text is
  regenerated, not committed), `## 計時` (timing table + metadata, with a
  sentence on whether the batched forward is fast enough to move on to M003
  training and on eval runtime), `## 次の判断点` (numbered, each with a
  recommendation; the first is whether the baseline counts as Mozc-equivalent).
- N4 (judgment prohibition) — Must not: Mozc 本体と直接比べていないのに「Mozc と同等」と断定する。
  Detail: 報告では、Mozc の変換エンジンとは直接比較していないこと、何と比べて「Mozc 相当」と判断したか（数値と根拠）を書く。
  The report states explicitly that the Mozc conversion engine itself was not
  run or compared, and grounds any "Mozc 相当" judgment in named numbers and
  reasons (e.g. the same dictionary costs, connection matrix, and segmenter
  rules; top-1 invariance to the shared β = α scale). The test checks for the
  sentence `Mozc の変換エンジンとは直接比較していない`.
- Report only aggregates and settings; no dataset text (N3).
- `lattice_scorer/tests/test_m002_report.py` (offline; reads only committed
  files): sections present in order; the eval table header equals
  `lattice_scorer.evaluation.TABLE_HEADER` verbatim with the five rows in
  order; per-subset full + partial counts equal `covered` in
  `lattice_scorer/evalsets/m002/meta.json` and the `all` count is their sum; metadata
  `mozc_commit == MOZC_COMMIT`, `dataset_revision == DATASET_REVISION`,
  `beta`/`alpha` equal `scale.beta`/`scale.alpha` in `lattice_scorer/configs/eval.yaml`, and
  `mode` is `neural-free`; the timing header equals
  `lattice_scorer.crf.timing.TABLE_HEADER` with rows 10, 20, 40, 60; the N4
  sentence is present; decision points are a numbered list.

## Interface contract

- `lattice_scorer/evalsets/m002/meta.json`: a JSON object with at least `dataset_revision` (str), `mozc_commit` (str), and `per_subset`, an object keyed by subset file name whose values hold integers `extracted` (eval-partition rows examined during selection), `covered` (rows among them that pass the M001 filters and have a gold path; equals the selected count), `full`, and `partial`.
- Timing command, run from `lattice_scorer/`: `uv run python -m lattice_scorer.crf.timing [--mozc-dir data/mozc] --out-dir DIR` writes timing.json and timing.md into DIR; `lattice_scorer.crf.timing.TABLE_HEADER` is exactly `| reading_length | nodes | edges | batch_size | batched_forward_ms | reference_forward_ms | reference_viterbi_ms | reference_nbest10_ms | max_rel_log_z_diff |`; `timing.md` holds that header, a separator line, and one row per reading length 10, 20, 40, 60 in that order (times are per-lattice medians in milliseconds), followed by `- key: value` metadata lines with exactly the keys `torch_version`, `threads`, `mozc_commit`, `beta`, `alpha`; `timing.json` holds the same rows and metadata.
- Eval command, run from `lattice_scorer/`: `uv run python eval.py [--config configs/eval.yaml] [--mode neural-free] --out-dir DIR [--mozc-dir data/mozc]` writes eval.json and eval.md into DIR; `neural-free` is the default and the only accepted mode in M002 (any other value exits 2); missing Mozc files, a missing eval-set text file, or a bad config exit 2 with `error: ...` naming the file or key.
- `lattice_scorer.evaluation.TABLE_HEADER` is exactly `| subset | input | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 | coverage |`; `eval.md` holds that header, a separator line, and five rows in the order (`train_wikipedia.jsonl`, `full`), (`train_wikipedia.jsonl`, `partial`), (`train_llm-jp-corpus-v3.jsonl`, `full`), (`train_llm-jp-corpus-v3.jsonl`, `partial`), (`all`, `all`); `count` is an integer and every other cell is a percentage with two decimals followed by `%`, or `n/a` when `count` is 0; `coverage` is the subset's `covered / extracted` from meta.json (`all` row: sums over subsets).
- `lattice_scorer.evaluation.METADATA_KEYS` is exactly (`mode`, `mozc_commit`, `dataset_revision`, `beta`, `alpha`, `top_n`, `evalset_manifest_sha256`, `runtime_seconds`); `eval.md` lists them after the table as `- key: value` lines in that order; `eval.json` holds the same cells and metadata.
- `lattice_scorer/configs/eval.yaml` holds `scale.beta` and `scale.alpha` (equal floats, the value chosen by `uv run python -m lattice_scorer.evaluation.fit_scale`) and `top_n` (10).

## Intent coverage

- SC1
- SC4

## Acceptance criteria

1. SC4: `lattice_scorer/reports/M002-baseline.md` exists with `## 結果の要約`, `## ベースライン評価`, `## 評価セット`, `## 計時`, and `## 次の判断点`; the baseline table and metadata (Mozc commit, dataset revision, mode, β, α, N, manifest sha256) are copied from a real `eval.py` run at the committed configs; the decision points are numbered, each with a recommendation, the first addressing whether the baseline is Mozc-equivalent accuracy.
2. SC1 (report part): the `## 計時` section copies the `timing.md` table (reading lengths 10, 20, 40, 60) and metadata from a real `python -m lattice_scorer.crf.timing` run.
3. N4: the report contains `Mozc の変換エンジンとは直接比較していない` and names the numbers and reasons behind any "Mozc 相当" judgment.
4. `uv run pytest tests/test_m002_report.py` passes, checking structure, table headers, count consistency with meta.json, and β/α/commit/revision values; the report contains no dataset text.

## Verify

```bash
test -s lattice_scorer/tests/test_m002_report.py && test -s lattice_scorer/reports/M002-baseline.md && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && cd tests && uv run pytest test_m002_report.py'
```

Heavy: no

## Log

- 2026-12-13 — created by planner
- 2026-12-14 — build_T006: ran the Approach command from the repo root (fetch, evalset regenerate, eval.py --mode neural-free, crf.timing; exit 0) plus `evalset check` (`overlap: 0`) and `fit_scale --check` (chosen 0.0009, 12-point grid, 400 dev rows). Wrote `lattice_scorer/reports/M002-baseline.md` (Japanese; 結果の要約 / ベースライン評価 / 評価セット / 計時 / 次の判断点) with eval.md and timing.md tables and metadata copied verbatim (all: top1 64.16%, topN 84.32%, CER 8.07%, F1 97.67%; runtime_seconds 94.43; length 60 batched 0.749 ms vs reference 18.725 ms, DP only), the N4 sentence and basis/differences for the "Mozc 相当" judgment, and 8 numbered decision points with 推奨 (wave-1/2 warnings included). Added `lattice_scorer/tests/test_m002_report.py` (9 offline tests). Verify via dispatch_driver: pass (9 passed).
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t006-verify): pass, exit 0; output tail:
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
