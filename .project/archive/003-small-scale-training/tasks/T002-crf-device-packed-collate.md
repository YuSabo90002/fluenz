---
id: T002
title: Make the batched CRF device-agnostic, add the packed per-sample format with a vectorized collate and per-edge connection costs, and time packing vs the CRF on real lattices
wave: 1
deps: []
status: done
agent: build_T002
base: b5889f64fd83c46ccbe049495f30759aec065e0a
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/crf/__init__.py
  - lattice_scorer/src/lattice_scorer/crf/batched.py
  - lattice_scorer/src/lattice_scorer/crf/packed.py
  - lattice_scorer/src/lattice_scorer/crf/packtime.py
  - lattice_scorer/tests/test_crf_batched.py
  - lattice_scorer/tests/test_crf_packed.py
---

# T002 — Make the batched CRF device-agnostic, add the packed per-sample format with a vectorized collate and per-edge connection costs, and time packing vs the CRF on real lattices

## Context

The existing `crf_loss` (log-space, batched by (batch, end position), `-inf`
masking, numerator over `GoldDag.state_edges`) is the M003 training loss
(SYNTHESIS Settled "CRF loss"), but it is CPU-only by construction: every
work tensor in `_grouped_logsumexp` and `dag_forward` and every packed index
tensor is created on CPU (evidence-codebase.md, batched.py lines 140-153,
198-200, 303-310, 324-331). On CPU, `pack_lattices` + `pack_gold` take about
17× the forward+backward DP (`pack_gold` builds a Python dict over every
lattice edge), so the settled shard format stores the lattice, gold state
edges, packing index arrays, and per-edge connection costs, and the loader
must collate from arrays instead of rebuilding lattices (SYNTHESIS Settled
"Training data"; For the planner "Pitfalls → tasks"). Learnable α needs the
raw per-edge connection cost as a tensor; today `neural_free_batch_scores`
returns only the constant `-alpha * conn`. This task settles the
per-sample array format and its collate that T003 (shards), T004 (model
inputs), and T006 (eval inference) code against, and measures whether it
removes the packing bottleneck (M002 report decision point 3).

## Approach

- `lattice_scorer/src/lattice_scorer/crf/batched.py`: allocate every work
  tensor on the device of the score tensors (`torch.full(..., device=...)`,
  `torch.zeros(..., device=...)`), keep fp32 (`_check_scores` stays strict
  about dtype and shape), and add `.to(device)` for `LatticeBatch` and
  `DagBatch` moving every index tensor. `pack_lattices`, `pack_gold`,
  `neural_free_batch_scores`, `scores_to_tensors`, and the CPU numerics must
  not change: M002's `lattice_scorer.crf.timing` output and the M002 report test depend
  on them. If `LatticeBatch` needs a field change so that a batch can exist
  without `Lattice` objects, keep the existing constructor path working for
  `pack_lattices` and `neural_free_batch_scores`.
- `lattice_scorer/src/lattice_scorer/crf/packed.py`: `PackedLattice`,
  `pack_sample`, `to_arrays`/`from_arrays`, `collate`, and `PackedBatch` as
  in the Interface contract. `pack_sample` is the one-time per-sample cost
  (paid at shard build); `collate` must be vectorized NumPy/torch over the
  stored arrays (offsets added per sample, concatenation, `np.argsort` by
  position) with no Python loop over edges or gold state edges. Store gold
  state edges as local lattice edge indices so collate never needs the
  `edge_index` dict that `pack_gold` builds. Choose compact dtypes
  (int32/int16 where ranges allow) and record bytes per sample.
- Global orders must equal the existing ones: node order sample by sample in
  `Lattice.nodes` order; edge order identical to `pack_lattices` of the same
  lattices; so the existing tests' brute-force parity carries over.
- `lattice_scorer/src/lattice_scorer/crf/packtime.py` (`python -m
  lattice_scorer.crf.packtime --out-dir DIR [--mozc-dir data/mozc]`): on real
  Mozc lattices of fixed hiragana readings of length 10, 20, 40, 60 (no
  dataset text; like `lattice_scorer.crf.timing`, reuse its `load_resources` and
  `build_reading_lattice`), gold = `gold_paths` of the lattice's Viterbi
  surface under neural-free scores, batch 32: median ms for `pack_lattices` +
  `pack_gold`, `pack_sample` per sample, `collate`, `crf_loss` forward,
  backward, and the stored bytes per sample (`to_arrays` nbytes, and
  `numpy.savez_compressed` size); record threads (set explicitly; host
  oversubscription distorted the inspect timing) and device; run on CPU and,
  when `torch.cuda.is_available()`, also on the GPU. Write `packtime.json`
  and `packtime.md` under `--out-dir` only. Do not change
  `lattice_scorer/src/lattice_scorer/crf/timing.py`.
- `lattice_scorer/tests/test_crf_packed.py` (offline, seeded random and
  hand-made lattices with a small `ConnectionMatrix`, as in
  `lattice_scorer/tests/test_crf_batched.py`): `from_arrays(to_arrays(x))`
  round-trips exactly; `collate` reproduces `pack_lattices`/`pack_gold`
  (same `crf_loss` and `batched_log_partition` values and gradients for the
  same scores, mixed lengths, including a single-character reading);
  `edge_conn_cost` equals `connection.cost(rid[src], lid[dst])` per global
  edge; `pack_sample` without gold gives `has_gold` False and `collate`
  returns `gold=None`; GPU cases skip unless `torch.cuda.is_available()`.
- `lattice_scorer/tests/test_crf_batched.py`: add a device test that runs
  the brute-force parity cases through `.to(device)` (CPU always; the GPU
  when available, within relative 1e-5 of float64 reference) and keep every
  M002 test unchanged.

## Interface contract

- `lattice_scorer.crf.packed.PackedLattice`: frozen dataclass of NumPy arrays for one lattice in `Lattice.nodes` order (BOS at index 0, EOS last) with at least `reading_length: int`, `node_start`, `node_end`, `node_lid`, `node_rid`, `node_cost` (int32 `[N]`), `node_is_unk` (int8 `[N]`), `surface_codepoints` (int32, the concatenated Unicode code points of the node surfaces) and `surface_offsets` (int32 `[N+1]`, node `i`'s surface is `surface_codepoints[surface_offsets[i]:surface_offsets[i+1]]`), `edge_conn_cost` (float32 `[E]`, `connection.cost(rid[src], lid[dst])` per local edge in `pack_lattices` edge order), `has_gold: bool`, plus edge and gold index arrays whose names and layout T002 chooses.
- `lattice_scorer.crf.packed.pack_sample(lattice: Lattice, connection: ConnectionMatrix, gold: GoldDag | None = None) -> PackedLattice`; with `gold` it raises `ValueError` when `gold.state_edges is None`; without `gold`, `has_gold` is False and no gold information is stored.
- `PackedLattice.to_arrays() -> dict[str, numpy.ndarray]` and `PackedLattice.from_arrays(arrays: Mapping[str, numpy.ndarray]) -> PackedLattice` round-trip every field with equal values and dtypes; the dict keys are plain identifiers and every value is a NumPy array (scalars as 0-d arrays).
- `lattice_scorer.crf.packed.collate(samples: Sequence[PackedLattice]) -> PackedBatch` (CPU tensors). `PackedBatch` is a frozen dataclass with `lattice: LatticeBatch`, `gold: DagBatch | None` (None when any sample has `has_gold` False), `edge_conn_cost: torch.Tensor` (float32 `[num_edges]`), `node_sample: torch.Tensor` (int64 `[num_nodes]`, the sample index of each global node), `node_offsets: tuple[int, ...]` and `edge_offsets: tuple[int, ...]` (length batch_size + 1, per-sample start in the global node and edge orders), `batch_size: int`, `num_nodes: int`, `num_edges: int`, and `PackedBatch.to(device) -> PackedBatch` moving every tensor including the `LatticeBatch`/`DagBatch` index tensors.
- Global node order is sample by sample, each in `Lattice.nodes` order; global edge order is identical to `pack_lattices` of the same lattices; therefore `crf_loss(packed.lattice, packed.gold, node_scores, edge_scores)` equals `crf_loss(pack_lattices(lats), pack_gold(pack_lattices(lats), golds), node_scores, edge_scores)` for the same fp32 scores.
- `lattice_scorer.crf.batched.batched_log_partition`, `batched_gold_log_partition`, and `crf_loss` keep their signatures and fp32 requirement and run on the device of the score tensors when the batch tensors are on that same device; `LatticeBatch.to(device)` and `DagBatch.to(device)` exist.

## Intent coverage

- None

## Acceptance criteria

1. `crf_loss`, `batched_log_partition`, and `batched_gold_log_partition` run with all tensors on the score tensors' device; the brute-force parity tests pass on CPU through `.to("cpu")` and, when a GPU is available, on the GPU within relative 1e-5 of the float64 reference; every M002 test in `lattice_scorer/tests/test_crf_batched.py` and `lattice_scorer/tests/test_crf_reference.py` passes unchanged, and `python -m lattice_scorer.crf.timing` still runs.
2. `pack_sample` / `to_arrays` / `from_arrays` / `collate` behave as in the Interface contract: exact round-trip; `collate` gives the same `crf_loss` values and gradients as `pack_lattices` + `pack_gold` on seeded random mixed-length batches; `edge_conn_cost` equals the connection cost of each global edge; no gold → `gold is None`.
3. `collate` contains no Python-level loop over edges or gold state edges.
4. `uv run python -m lattice_scorer.crf.packtime --out-dir data/packtime` exits 0 on real Mozc lattices and writes `packtime.md`/`packtime.json` with, per reading length, the median ms of `pack_lattices` + `pack_gold`, `pack_sample`, `collate`, `crf_loss` forward and backward, bytes per sample (raw and compressed), threads, and device; the Log quotes `packtime.md`, states the collate speed-up over `pack_lattices` + `pack_gold`, and projects the shard size for 100,000 samples from the measured bytes per sample.

## Verify

```bash
test -s lattice_scorer/tests/test_crf_packed.py && test -s lattice_scorer/src/lattice_scorer/crf/packtime.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && cd tests && uv run pytest -rs test_crf_packed.py test_crf_batched.py test_crf_reference.py test_m002_report.py && cd .. && uv run python -m lattice_scorer.crf.packtime --out-dir data/packtime && uv run python -m lattice_scorer.crf.timing --out-dir data/timing && cd data/packtime && test -s packtime.md && cat packtime.md'
```

Heavy: yes

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T002 (coder): implemented.
  - `crf/batched.py`: `_grouped_logsumexp`/`dag_forward` allocate on the score tensors' device; added `DagStep.to`, `DagBatch.to`, `LatticeBatch.to`; `LatticeBatch.batch_size` now reads `graph.batch_size` (equal to `len(lattices)` for `pack_lattices`), so `collate` can build a batch with `lattices=()`. `pack_lattices`, `pack_gold`, `neural_free_batch_scores`, `scores_to_tensors`, and CPU numerics unchanged; `timing.py` untouched.
  - `crf/packed.py`: `PackedLattice` (contract fields; gold as `gold_vertex_node`, `gold_sources`, `gold_sinks`, `gold_edge_src`, `gold_edge_dst`, `gold_edge_id`, all int32 local indices numbered exactly as `pack_gold`; gold keys absent when `has_gold` is False), `pack_sample`, `to_arrays`/`from_arrays` (dtype-checked), `PackedBatch` with `.to`, and `collate`. Layout choice: lattice edge index arrays are not stored, because the `pack_lattices` edge order is a function of `node_start`/`node_end`. `collate` rebuilds them and the DP steps with vectorized NumPy (bincount, repeat, and index arithmetic per (sample, position) group). It loops only over samples (concatenation) and DP positions (one `DagStep` each), never over edges or gold state edges. The gold graph is built through `_build_dag`. The stored `edge_conn_cost` length is checked against the rebuilt edge count.
  - Tests: `test_crf_packed.py` checks exact round trips, also through npz. `collate` gives tensors identical to `pack_lattices`/`pack_gold` (edge order, DP steps, gold DAG), and identical `crf_loss`, `batched_log_partition`, `batched_gold_log_partition` values and gradients (torch.equal) on seeded mixed-length batches that include a single-character and an empty reading. Brute-force parity holds. `edge_conn_cost` equals `connection.cost(rid[src], lid[dst])` per global edge. No gold gives `gold is None`. The no-edge-loop check runs on the AST. The `.to(device)` checks run on CPU; the GPU checks skip. `test_crf_batched.py` gains `test_device_brute_force_parity_through_to[cpu|cuda]` (REL 1e-5 against float64 brute force); the M002 tests are unchanged.
  - Verify (dispatch_driver verify, not evidence): pass, exit 0. 33 passed, 2 skipped (GPU: `torch.cuda.is_available()` False). `timing` ran.
  - packtime.md (CPU only, no GPU visible in the cpu extra; threads=8 set explicitly; 16 CPUs; load average 2.91→3.01, so the host was lightly loaded):

    | device | reading_length | nodes | edges | batch_size | pack_ms | pack_sample_ms | collate_ms | collate_speedup | crf_forward_ms | crf_backward_ms | bytes_raw | bytes_npz | max_rel_loss_diff |
    |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
    | cpu | 10 | 444 | 17384 | 32 | 95.506 | 0.391 | 3.997 | 23.9 | 2.236 | 2.174 | 86337 | 16870 | 0.000e+00 |
    | cpu | 20 | 832 | 30389 | 32 | 175.546 | 0.626 | 6.865 | 25.6 | 3.912 | 4.049 | 152137 | 23742 | 0.000e+00 |
    | cpu | 40 | 1649 | 62958 | 32 | 394.955 | 1.250 | 20.451 | 19.3 | 9.360 | 9.691 | 313430 | 46144 | 0.000e+00 |
    | cpu | 60 | 2463 | 96175 | 32 | 660.012 | 2.094 | 33.323 | 19.8 | 12.540 | 17.172 | 483224 | 67205 | 0.000e+00 |

    - torch 2.15.0+cpu, threads 8, devices cpu, mozc_commit 40437a07, beta=alpha=0.0009
  - Collate speed-up over `pack_lattices` + `pack_gold`: 19–26× (batch 32). At length 60 the time falls from 660 ms to 33 ms, against a CRF forward+backward of 30 ms. Packing is no longer about 17× the DP; collate is now about the same cost as the DP (1.0–1.4× forward+backward).
  - Bytes per sample: about 4 bytes per edge (`edge_conn_cost` dominates). Projected size of a 100,000-sample shard set: length 10 is 8.6 GB raw / 1.7 GB compressed npz; length 20 is 15.2 / 2.4 GB; length 40 is 31.3 / 4.6 GB; length 60 is 48.3 / 6.7 GB. The real total depends on the training reading-length distribution, which is about 2–5 GB compressed if typical readings are 20–40 characters. The compressed figures use one `savez_compressed` per sample.
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t002-verify): pass, exit 0; output tail:
  ```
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
  timed reading length 10
  timed reading length 20
  timed reading length 40
  timed reading length 60
  ```
