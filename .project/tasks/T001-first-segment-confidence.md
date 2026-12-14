---
id: T001
title: Compute the first-bunsetsu confidence without enumerating prefix surfaces, fix the gold and predicted first segment, and prove a per-row time bound over the eval set
wave: 1
deps: []
status: done
agent: build_T001
base: bd7f629083174f66f186ea0ab77920c9443557b6
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/crf/firstseg.py
  - lattice_scorer/src/lattice_scorer/evaluation/firstseg_timing.py
  - lattice_scorer/tests/test_firstseg.py
  - lattice_scorer/reports/m004/firstseg-timing.json
---

# T001 — Compute the first-bunsetsu confidence without enumerating prefix surfaces, fix the gold and predicted first segment, and prove a per-row time bound over the eval set

## Context

Spec §9 calibration/ECE and the θ detach table need, for every eval row and
every mode, the probability that the predicted first bunsetsu is correct.
The reference `crf.reference.marginals` builds a table keyed by every
boundary-free prefix surface; on the eval set one row took 341 s and 3.4M
entries (evidence-codebase.md "first_segment blows up"), so it cannot be
used. SYNTHESIS Settled "First-bunsetsu confidence": the confidence is the
probability that the predicted (Viterbi) first segment — its end position
and its surface — is the first bunsetsu, computed without enumerating
prefix surfaces, equal to the reference within 1e-6 on small lattices, with
bounded time on every eval row. The gold first segment is the first
segmenter bunsetsu of the best gold path under neural-free scores (the M003
E6 rule). This task delivers those functions and a timing command over the
whole fixed eval set at the neural-free fitted scale β = α = 0.0009; the
full-metrics mode (T005) consumes them.

## Approach

- New module `lattice_scorer/src/lattice_scorer/crf/firstseg.py` with the
  Interface contract functions. Keep `lattice_scorer/src/lattice_scorer/crf/reference.py` unchanged; its
  `marginals(...).first_segment` is the brute-force oracle in tests only.
- `first_segment_probability` must not enumerate prefix surfaces: the target
  surface is fixed, so a constrained forward pass over (node, matched prefix
  length of the target surface) states — only nodes whose surface continues
  the target prefix, with no segmenter boundary at any inner meeting point —
  plus the ordinary forward/backward log-partition (`crf.reference` helpers
  `_lattice_order`, `_forward`, `_backward`, `logsumexp` may be imported)
  gives the numerator: paths whose first boundary (smallest
  `path_boundaries` position, or `n` when none) is `end` and whose nodes
  inside `[0, end)` concatenate to `surface`. Work is bounded by
  O(nodes × len(surface) × degree). Use float64 and log space.
- The semantics must equal the reference exactly: a boundary is a meeting
  point `0 < p < n` where `is_boundary(rid_prev, lid_next)` holds (BOS/EOS
  ids count as boundaries per `segmenter.Segmenter.is_boundary`); the first
  segment of a path with no boundary is `(n, full surface)` (E5's
  single-segment case).
- `gold_first_segment` = `first_segment` of the node path of
  `crf.reference.best_gold_path(lattice, gold, gold_scores)` (nodes are the
  first element of each state pair, as in
  `evaluation.score_prediction`), with `gold_scores` the neural-free scores
  the caller passes (the M003 E6 rule).
- N2 (judgment prohibition) — Must not: 予測（Viterbi・N-best・先頭文節の確信度）の計算に、正解経路や正解表記の情報を使う.
  Detail: 予測はラティス・モデルのスコア・左文脈・読みだけから計算する。正解は採点だけに使う。
  `first_segment` and `first_segment_probability` take no gold argument;
  only `gold_first_segment` sees `GoldDag`, and it is used for scoring.
- Timing CLI `lattice_scorer/src/lattice_scorer/evaluation/firstseg_timing.py`
  (`uv run python -m lattice_scorer.evaluation.firstseg_timing --config configs/eval.yaml --out-dir DIR [--mozc-dir data/mozc] [--max-ms 2000] [--workers 0]`):
  reuse the eval CLI's loaders without editing them
  (`lattice_scorer.evaluation.load_eval_config`, `load_inputs`,
  `load_resources`, `record_lattice`, `missing_mozc_files`); per record build
  the lattice, score it with `neural_free_scores(lattice, connection, beta, alpha)`
  at the `lattice_scorer/configs/eval.yaml` scale (0.0009), take `viterbi`, its
  `first_segment`, and time `first_segment_probability` only. Use a `spawn`
  process pool (never fork after torch threads). Write `firstseg-timing.json`
  (and print a summary) with: `rows`, `max_ms`, `p50_ms`, `p95_ms`, `p99_ms`,
  `max_ms_row` (manifest index, subset, reading length, node count — no
  text), `max_ms_bound`, `beta`, `alpha`, `evalset_manifest_sha256`, `workers`,
  `cpu`, `runtime_seconds`. Exit 1 when any row exceeds `--max-ms`; exit 2 on
  config/missing input with `error: ...`.
- Commit the coder's run of that command (default bound) as
  `lattice_scorer/reports/m004/firstseg-timing.json` (aggregates only).
- Tests in `lattice_scorer/tests/test_firstseg.py`, offline, hand lattices
  in the style of `lattice_scorer/tests/test_crf_reference.py` (reuse its fixtures by
  import only if they are importable; otherwise build small lattices
  locally) and a segmenter stub: the E3/E4 tests named below, a single-node
  (no-boundary) path, a lattice with `log_z = -inf` returning 0.0, and a
  synthetic long boundary-free lattice (dozens of positions, several
  candidates per span, where the reference would explode) finishing in
  well under a second.

## Interface contract

- `lattice_scorer.crf.firstseg.first_segment(lattice: Lattice, path: Sequence[int], is_boundary: Callable[[int, int], bool]) -> tuple[int, str]`: `path` is a BOS..EOS node index path as returned by `crf.reference.viterbi`/`nbest`; returns `(end, surface)` where `end` is the smallest position in `crf.reference.path_boundaries(lattice, path, is_boundary)`, or `len(lattice.reading)` when there is none, and `surface` is the concatenation of `lattice.nodes[i].surface` for the path's nodes with `end <= first-segment end` (BOS/EOS contribute "").
- `lattice_scorer.crf.firstseg.first_segment_probability(lattice: Lattice, scores: LatticeScores, is_boundary: Callable[[int, int], bool], end: int, surface: str) -> float`: the probability under `p(path) = exp(score(path) - log_z)` that the path's first segment equals `(end, surface)`; equals `crf.reference.marginals(lattice, scores, is_boundary).first_segment.get((end, surface), 0.0)` within 1e-6; 0.0 when `log_z` is `-inf`; no enumeration of prefix surfaces.
- `lattice_scorer.crf.firstseg.gold_first_segment(lattice: Lattice, gold: GoldDag, gold_scores: LatticeScores, is_boundary: Callable[[int, int], bool]) -> tuple[int, str]`: `first_segment` of the node path of `crf.reference.best_gold_path(lattice, gold, gold_scores)`.

## Intent coverage

- SC1

## Acceptance criteria

1. SC1: `first_segment_probability` gives the first-bunsetsu confidence of the Viterbi first segment for any lattice and scores without enumerating prefix surfaces, and `uv run python -m lattice_scorer.evaluation.firstseg_timing --config configs/eval.yaml --out-dir data/firstseg` computes it for all 5,000 rows of the regenerated fixed eval set at β = α = 0.0009, writes `firstseg-timing.json` with `rows` 5000 and `max_ms` ≤ `max_ms_bound` (2000), and exits 0; the committed `lattice_scorer/reports/m004/firstseg-timing.json` is that output.
2. E3 (held-out, `test_e3_confidence_matches_reference_without_enumeration`): 先頭文節の確信度は「予測した先頭文節（終了位置と表記）がそのとおりである確率」で、全組み合わせの列挙なしに計算する。小さなラティスでは参照実装の列挙と 1e-6 以内で一致し、評価セットのどの行でも計算時間に上限がある. The test checks, over several hand lattices with ties, multiple surfaces per span, and boundary and non-boundary meeting points, that every `(end, surface)` key of `crf.reference.marginals(...).first_segment` (and a few absent keys → 0.0) matches within 1e-6, and that a long boundary-free synthetic lattice finishes within a fixed bound; the per-row bound on the real eval set is AC1's timing command.
3. E4 (held-out, `test_e4_gold_and_predicted_first_segment`): 正解の先頭文節は、ニューラルなしスコアが最も高い正解経路（M003 E6 と同じ規則）にセグメンタを適用した最初の文節。予測側は Viterbi 経路の最初の文節。終了位置と表記の両方が一致したときを正解とする. The test builds a lattice with two gold paths whose first bunsetsu differ and checks that `gold_first_segment` follows the gold path preferred by the supplied neural-free scores (not by other scores), that `first_segment` of the Viterbi path is the prediction, and that a prediction matching the end but not the surface (and vice versa) is not equal to the gold pair.
4. A path with no segmenter boundary has first segment `(len(reading), full surface)`, and its probability matches the reference; a lattice with no BOS→EOS path gives 0.0.
5. `lattice_scorer/src/lattice_scorer/crf/reference.py` is unchanged and `lattice_scorer/tests/test_crf_reference.py` passes unchanged; the timing JSON contains no dataset text.

## Verify

```bash
test -s lattice_scorer/tests/test_firstseg.py && test -s lattice_scorer/reports/m004/firstseg-timing.json && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && cd tests && uv run pytest -rs test_firstseg.py test_crf_reference.py && cd .. && uv run python -m lattice_scorer.evalset regenerate --config=configs/evalset.yaml && uv run python -m lattice_scorer.evaluation.firstseg_timing --config=configs/eval.yaml --out-dir data/firstseg'
```

Heavy: yes

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T001: added `crf/firstseg.py` (`first_segment`, `first_segment_probability` via constrained forward over (node, matched target-prefix length) states with reference `_forward`/`_backward`, `gold_first_segment`), `evaluation/firstseg_timing.py` (spawn pool, reuses eval loaders unchanged), `tests/test_firstseg.py` (E3 vs `reference.marginals` table on hand + 400 seeded lattices incl. absent keys, 60-position boundary-free lattice < 1 s; E4 gold/predicted; E5 single-segment, no-path 0.0, empty reading). `reference.py` unchanged. Local: `pytest test_firstseg.py test_crf_reference.py` 12 passed; timing CLI on the 5,000-row eval set (β=α=0.0009, 16 workers) rows 5000, max_ms 137.231 (≤ 2000), p50 8.097, p95 52.702, p99 82.922, exit 0; committed as `reports/m004/firstseg-timing.json` (aggregates only).
- 2026-12-14 — orchestrator Verify (sidecar gsd-path-verify/task-t001-verify): pass, exit 0; output tail:
  ```
   + torch==2.15.0+cpu
   + tqdm==4.70.1
   + truststore==0.10.5
   + typing-extensions==4.16.0
   + tzdata==2026.6
   + xxhash==4.1.0
  regenerating 5000 rows at revision 7d9c9ea36347b638a627c1d264da48ebc7eb38aa ...
  wrote 5000 rows to /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t001-verify/lattice_scorer/data/evalset/m002/eval.jsonl
  timing first-segment confidence on 5000 records with 16 worker(s) ...
  500/5000 records
  1000/5000 records
  1500/5000 records
  2000/5000 records
  2500/5000 records
  3000/5000 records
  3500/5000 records
  4000/5000 records
  4500/5000 records
  5000/5000 records
  wrote data/firstseg/firstseg-timing.json
  ```
