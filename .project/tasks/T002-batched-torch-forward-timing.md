---
id: T002
title: Add the batched fp32 torch lattice forward with the exact state_edges numerator and a real-size timing command
wave: 1
deps: [T001]
status: done
agent: build_T002
base: 2d2ad08effb248f0a250b07793ef899f8d828d12
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/crf/batched.py
  - lattice_scorer/src/lattice_scorer/crf/timing.py
  - lattice_scorer/tests/test_crf_batched.py
---

# T002 — Add the batched fp32 torch lattice forward with the exact state_edges numerator and a real-size timing command

## Context

SYNTHESIS Settled "CRF loss": log-space lattice forward batched by
(batch, end position), -inf masking, numerator on the gold-restricted lattice,
fp32 forward and logsumexp, torch on CPU (M002 is CPU-only; torch 2.15.0+cpu
via `uv sync --extra cpu`). The numerator runs over `GoldDag.state_edges`
(node × output-position states), not node-level `edges`. The program's
lowest-confidence assumption is that a Python-loop DP would serialize batches
and kill M003 training speed (INTENT Risks; program SYNTHESIS "Still unknown:
Real-scale throughput"), so this task measures the batched forward — and the
T001 reference Viterbi/N-best that `eval.py` will run over 5,000 sentences —
on real-size lattices built from the pinned Mozc dictionary. The timing
result must appear in the milestone report (SC1, copied by T006).

## Approach

- `lattice_scorer/src/lattice_scorer/crf/batched.py`: flatten a list of
  `Lattice`s into tensors (node arrays, per-end-position groups, edge index
  pairs gathered as `ending_at(p) × starting_at(p)`) and run one DP step per
  end position across the whole batch with `torch.logsumexp`; no per-sample
  Python loop inside the DP. Node and edge scores enter as fp32 tensors so
  M003 can feed neural node scores and keep gradients (`crf_loss` =
  log partition − gold log partition must be differentiable w.r.t. node
  scores). Neural-free edge scores are one gather from
  `connection.matrix` (dense int32, `rid_prev × lid_next`). The batched API is
  internal to this task (M003 will consume it); keep it documented in module
  docstrings.
- Gold numerator: build the state graph from `gold.state_edges` and run the
  same batched DP over it; never use `gold.edges`.
- Masking: unreachable positions/states hold -inf; `logsumexp` over all -inf
  must yield -inf, never NaN (guard with `torch.where`/finite checks).
- `lattice_scorer/src/lattice_scorer/crf/timing.py` (`python -m` entry):
  load Mozc with the default normalization table and M001 lattice defaults
  (`lattice_scorer/configs/coverage.yaml` values; unknown-node costs and POS id 1851
  unchanged), build lattices for fixed hiragana readings of length 10, 20,
  40, and 60 written in the module (no dataset text, no network), score them
  with `neural_free_scores(..., beta=1.0, alpha=1.0)`, and time per-lattice
  medians of the batched forward (batch of identical-length lattices),
  reference `log_partition`, reference `viterbi`, and reference `nbest(n=10)`.
  Record node and edge counts, batch size, torch version, thread count, Mozc
  commit, and the maximum relative difference between batched fp32 and
  reference float64 log partitions. Output is the Interface contract format.
- Tests in `lattice_scorer/tests/test_crf_batched.py`: batched log partition
  and gold log partition equal brute force on hand-made and seeded random
  lattices (batch mixing different lengths, including the empty reading and
  the `かしき` → `xxxx` state_edges case), gradients are finite, and a
  real-Mozc test (via the `mozc_dir` fixture of `lattice_scorer/tests/conftest.py`; the
  Verify fetches Mozc first so it cannot skip) builds the length-60 lattice,
  checks batched vs reference agreement, and runs the timing command into a
  temp dir checking its output format.
- Out of scope: neural encoders, training loops, ONNX, latency of
  onnxruntime (vetoed for M002).

## Interface contract

- Path: `tuple[int, ...]` of `Lattice.nodes` indices from BOS `0` to EOS `len(lattice.nodes) - 1`; consecutive nodes `a`, `b` satisfy `lattice.nodes[b].start == lattice.nodes[a].end`.
- `lattice_scorer.crf.scores.LatticeScores`: frozen dataclass `(node: tuple[float, ...], edge: Callable[[int, int], float])`; `node[i]` scores `lattice.nodes[i]`; `edge(a, b)` scores the transition from node index `a` to node index `b`; a path's score is the sum of its node scores plus the edge scores of its consecutive pairs.
- `lattice_scorer.crf.scores.neural_free_scores(lattice: Lattice, connection: ConnectionMatrix, beta: float, alpha: float) -> LatticeScores` with `node[i] == -beta * lattice.nodes[i].cost` and `edge(a, b) == -alpha * connection.cost(lattice.nodes[a].rid, lattice.nodes[b].lid)`.
- `lattice_scorer.crf.reference.log_partition(lattice: Lattice, scores: LatticeScores) -> float` is the float64 logsumexp of all path scores; `lattice_scorer.crf.reference.gold_log_partition(lattice: Lattice, gold: GoldDag, scores: LatticeScores) -> float` is the float64 logsumexp of the scores of exactly the paths of `gold.paths()`, computed over `gold.state_edges`, and raises `ValueError` when `gold.state_edges is None`.
- `lattice_scorer.crf.reference.path_score(lattice: Lattice, scores: LatticeScores, path: tuple[int, ...]) -> float`; `lattice_scorer.crf.reference.viterbi(lattice: Lattice, scores: LatticeScores) -> tuple[int, ...]`; `lattice_scorer.crf.reference.nbest(lattice: Lattice, scores: LatticeScores, n: int) -> list[tuple[int, ...]]` returns the top `min(n, number of paths)` distinct paths by score descending, ties by `path_order_key`, raises `ValueError` when `n < 1`, and `nbest(lattice, scores, 1) == [viterbi(lattice, scores)]`.
- `lattice_scorer.lattice.gold.GoldDag.state_edges: frozenset[tuple[tuple[int, int], tuple[int, int]]]` is a written interface: edges between states `(node index, output position after that node)`; `gold_paths` always sets it, and the gold paths are exactly the walks from `(0, 0)` to `(len(lattice.nodes) - 1, len(output))` over it.
- Timing command, run from `lattice_scorer/`: `uv run python -m lattice_scorer.crf.timing [--mozc-dir data/mozc] --out-dir DIR` writes timing.json and timing.md into DIR; `lattice_scorer.crf.timing.TABLE_HEADER` is exactly `| reading_length | nodes | edges | batch_size | batched_forward_ms | reference_forward_ms | reference_viterbi_ms | reference_nbest10_ms | max_rel_log_z_diff |`; `timing.md` holds that header, a separator line, and one row per reading length 10, 20, 40, 60 in that order (times are per-lattice medians in milliseconds), followed by `- key: value` metadata lines with exactly the keys `torch_version`, `threads`, `mozc_commit`, `beta`, `alpha`; `timing.json` holds the same rows and metadata.

## Intent coverage

- SC1

## Acceptance criteria

1. SC1 (batched part): `uv run pytest tests/test_crf_batched.py` passes; the (batch, end position) batched torch forward and the batched gold forward over `state_edges` equal the T001 reference `log_partition`/`gold_log_partition` and an in-test brute force on hand-made and seeded random lattices, and `uv run python -m lattice_scorer.crf.timing --out-dir data/timing` on real Mozc lattices writes `timing.md` in the Interface contract format with rows for reading lengths 10, 20, 40, 60.
2. E3 (held-out, `test_e3_fp32_matches_float64_and_masks_without_nan`): fp32 のバッチ化 forward と float64 の総当たりの差は、分配関数の対数で相対 1e-5 以内。到達できない位置は -inf でマスクし、NaN を出さない。
3. The DP iterates over end positions, not over samples: a test runs one batch mixing reading lengths 0, 1, and at least 5 and checks every sample's result; `crf_loss` gradients w.r.t. fp32 node scores are finite.
4. On the real-Mozc length-60 lattice the batched fp32 log partition is within relative 1e-5 of the reference float64 value, and `max_rel_log_z_diff` in `timing.md` is at most 1e-5.

## Verify

```bash
test -s lattice_scorer/tests/test_crf_batched.py && test -s lattice_scorer/src/lattice_scorer/crf/timing.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && cd tests && uv run pytest -rs test_crf_batched.py test_crf_reference.py && cd .. && uv run python -m lattice_scorer.crf.timing --out-dir data/timing && cd data/timing && test -s timing.md && cat timing.md'
```

Heavy: yes

## Log

- 2026-12-13 — created by planner
- 2026-12-13 — build_T002: added `crf/batched.py` (pack_lattices → global node/edge numbering with edges `ending_at(p) × starting_at(p)`; pack_gold over `GoldDag.state_edges` only, reusing lattice edge scores; one DP step per end position across the batch with grouped fp32 logsumexp via scatter amax + index_add, `torch.where` -inf masking so no NaN and finite grads; `neural_free_batch_scores` = one gather from `connection.matrix`; `crf_loss = log_partition − gold_log_partition`), `crf/timing.py` (`python -m` entry, fixed hiragana readings 10/20/40/60, coverage.yaml lattice section, batch 8, Interface-contract timing.md/timing.json), and `tests/test_crf_batched.py` (6 tests incl. `test_e3_fp32_matches_float64_and_masks_without_nan`, かしき→xxxx, mixed lengths 0/1/≥5, real-Mozc length 60 + timing command). Verify (dispatch_driver verify, not evidence): pass, 15 passed; timing per-lattice median ms (batched / ref forward / ref viterbi / ref nbest10): L10 0.109/3.325/4.124/15.693, L20 0.201/5.835/7.510/31.651, L40 0.409/12.646/16.119/67.947, L60 (2463 nodes, 96175 edges) 0.630/19.455/24.360/104.561; max_rel_log_z_diff ≤ 3.916e-15; torch 2.15.0+cpu, 8 threads. batched_forward_ms excludes packing/score gathering (documented in timing.py docstring).
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t002-verify): pass, exit 0; output tail:
  ```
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
  timed reading length 10
  timed reading length 20
  timed reading length 40
  timed reading length 60
  ```
