---
id: T001
title: Add neural-free scores and the Python reference CRF (forward, gold forward, Viterbi, N-best, marginals) checked against brute force
wave: 1
deps: []
status: done
agent: build_T001
base: 3555526b26469f011af5dac29cd1e674f271c567
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/crf/__init__.py
  - lattice_scorer/src/lattice_scorer/crf/scores.py
  - lattice_scorer/src/lattice_scorer/crf/reference.py
  - lattice_scorer/tests/test_crf_reference.py
---

# T001 — Add neural-free scores and the Python reference CRF (forward, gold forward, Viterbi, N-best, marginals) checked against brute force

## Context

Spec §7.4–§8.2: a path's score is the sum of node scores plus edge scores; the
neural-free mode (the Mozc-equivalent baseline) uses
`node_score = -β * mozc_cost` and `edge_score = -α * conn_cost[prev.rid][next.lid]`
with β = α one shared value (INTENT Scope: in; the value is fitted later in
T005). The Python reference implementations `viterbi(lattice, scores)`,
`nbest(lattice, scores, n)`, and `marginals(lattice, scores)` (node marginals,
per-position bunsetsu-break probabilities, first-bunsetsu candidate list keyed
by (end position, surface)) are the exact oracle for the later batched torch
path and the future Rust port. The settled CRF numerator runs over
`GoldDag.state_edges` (states `(node, output position)`), because node-level
`GoldDag.edges` over-admits paths (evidence-codebase.md; M001 report 次の判断点 4),
so `state_edges` becomes a written interface here. The lattice has no edge
list: node `a` connects to every node in `lattice.starting_at(nodes[a].end)`.
This task absorbs DOCS-AUDIT queue row 6 (viterbi/nbest/marginals).

## Approach

- New package `lattice_scorer/src/lattice_scorer/crf/` following the repo
  conventions (`from __future__ import annotations`, frozen dataclasses,
  module docstrings citing spec § and SYNTHESIS decision names).
  `lattice_scorer/src/lattice_scorer/crf/__init__.py` may re-export the public names of `scores` and
  `reference`; T002 adds sibling modules and imports them by full module path,
  so do not import non-existent modules from `__init__.py`.
- Reference code is clear, exact float64 Python (math.fsum / logsumexp with
  -inf handling), never sampling or approximation. Forward/backward run in
  reading-position order over `Lattice.ending_at`/`starting_at`; unreachable
  states stay at -inf and must not produce NaN.
- `gold_log_partition` and `best_gold_path` walk `gold.state_edges` only, never
  the node-level `gold.edges` projection. Pin the over-admission case from
  `lattice_scorer/tests/test_gold_path.py::test_node_at_two_output_positions_paths_exact`
  (`かしき` → `xxxx`): the gold log partition must equal the logsumexp over
  `gold.paths()`, not over node-level walks.
- N-best: any exact method (k-best Viterbi or A* with an exact backward
  heuristic). Output must be deterministic: score descending, ties by
  `path_order_key` (INTENT E2). Exact ties need exact sums; test with
  integer-valued scores. Note in a docstring that with β = α > 0 every ranking
  (Viterbi, N-best, best gold path) is invariant to the shared scale, so
  callers may rank with `beta = alpha = 1.0`, whose float64 sums of integer
  costs are exact.
- `marginals` takes the bunsetsu-boundary predicate as an argument (the real
  segmenter arrives in T003 with the matching `is_boundary(rid_prev, lid_next)`
  signature); tests use small hand-made predicates.
- Tests in `lattice_scorer/tests/test_crf_reference.py`: hand-made lattices
  built directly with `Lattice(reading, nodes)` and seeded random lattices
  (reuse the style of `lattice_scorer/tests/test_lattice_build.py` and `lattice_scorer/tests/test_gold_path.py`),
  each compared with an in-test brute force that enumerates every BOS→EOS path:
  log partition, Viterbi path, N-best list, node marginals, break
  probabilities, first-segment table, gold log partition, best gold path.
  Offline only — no Mozc data, no network.
- `marginals` contract (exact; consumed by M003/M004, no M002 task): `lattice_scorer.crf.reference.marginals(lattice: Lattice, scores: LatticeScores, is_boundary: Callable[[int, int], bool]) -> Marginals`; `lattice_scorer.crf.reference.Marginals` is a frozen dataclass `(log_z: float, node: tuple[float, ...], boundary: tuple[float, ...], first_segment: dict[tuple[int, str], float])` where `node[i]` is the probability that node `i` is on the path, `boundary[p - 1]` is the probability that `p` is in `path_boundaries` for `p` in `1 .. n - 1` (empty when `n <= 1`), and `first_segment[(end, surface)]` is the probability that the first bunsetsu spans `[0, end)` with concatenated node surfaces `surface`, the first bunsetsu ending at the smallest path boundary or at `n` when there is none (empty when `n == 0`); `n = len(lattice.reading)`.
- Out of scope: torch, batching, timing (T002); segmenter.def parsing (T003);
  neural encoders, training, calibration/ECE (vetoed for M002).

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

## Intent coverage

- SC1

## Acceptance criteria

1. SC1 (reference part): `uv run pytest tests/test_crf_reference.py` passes, and on hand-made lattices and seeded random lattices `log_partition`, `viterbi`, `nbest`, `marginals` (node marginals, break probabilities, first-segment table), `gold_log_partition`, and `best_gold_path` equal an in-test brute force over every BOS→EOS path (log values within 1e-9 absolute, probabilities within 1e-9).
2. E1 (held-out, `test_e1_empty_and_single_char_reading`): 空の読みのラティス（BOS→EOS の 1 経路）で、分配関数はその 1 経路のスコア、Viterbi はその経路、N-best は 1 件、周辺確率は BOS・EOS が 1、切れ目確率は空。1 文字の読みでも総当たりと一致する。
3. E2 (held-out, `test_e2_tie_order_is_lexicographic_and_stable`): スコアが同じ経路は、ノードの (start, end, 表記, lid, rid) を順に比べた辞書順で先のものを上位にする。Viterbi と N-best は同じ入力で毎回同じ順序を返す。
4. E4 (held-out, `test_e4_nbest_more_than_paths_and_n1`): N が経路数より大きいときは全経路を返し、重複を含めない。N=1 の N-best は Viterbi と同じ経路になる。
5. `gold_log_partition` on the `かしき` → `xxxx` lattice equals the logsumexp over `gold.paths()` and differs from a forward over the node-level `gold.edges` projection; it raises `ValueError` for a `GoldDag` without `state_edges`.
6. `neural_free_scores` returns `-beta * cost` per node and `-alpha * connection.cost(prev.rid, next.lid)` per edge, checked on a small `ConnectionMatrix`.
7. The existing suite still passes: `uv run pytest` reports no failures.

## Verify

```bash
test -s lattice_scorer/tests/test_crf_reference.py && test -s lattice_scorer/src/lattice_scorer/crf/reference.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && cd tests && uv run pytest test_crf_reference.py && cd .. && uv run pytest'
```

Heavy: no

## Log

- 2026-12-13 — created by planner
- 2026-12-13 — build_T001: added `crf/scores.py` (LatticeScores, neural_free_scores), `crf/reference.py` (path_order_key, path_score, path_boundaries, log_partition, viterbi/nbest via exact k-best Viterbi with (-score, path_order_key) ranking, gold_log_partition/best_gold_path over `gold.state_edges` only with ValueError when None, Marginals/marginals with node, boundary, first_segment), `crf/__init__.py` re-exports, and `tests/test_crf_reference.py` (brute force over all BOS->EOS paths on hand-made and seeded random lattices; E1, E2, E4 held-out tests; かしき→xxxx state_edges vs node-level projection; neural_free_scores on a small ConnectionMatrix). Viterbi raises ValueError when the lattice has no path (nbest returns []). Mutation spot-checks (tie key, boundary predicate arg order, first-segment suffix term) each failed the new tests. dispatch_driver verify: pass (test_crf_reference.py 9 passed; full suite 145 passed, 4 skipped).
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t001-verify): pass, exit 0; output tail:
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
