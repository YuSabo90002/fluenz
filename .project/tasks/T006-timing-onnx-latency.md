---
id: T006
title: Export a timing ONNX of the reading encoder and node MLP and measure onnxruntime single-thread latency on real eval lattices at reading length 10/20/40
wave: 2
deps: [T003]
status: done
agent: build_T006
base: 8fd54de5b64fa6700779d370c6cd71b465b409a1
worktree: null
task_branch: null
files:
  - lattice_scorer/pyproject.toml
  - lattice_scorer/uv.lock
  - lattice_scorer/src/lattice_scorer/evaluation/latency.py
  - lattice_scorer/tests/test_latency.py
---

# T006 — Export a timing ONNX of the reading encoder and node MLP and measure onnxruntime single-thread latency on real eval lattices at reading length 10/20/40

## Context

Spec §9 lists per-keystroke latency; SYNTHESIS Settled "Latency": a timing
ONNX of the reading encoder plus the node MLP, with the candidate vectors
precomputed and passed as an input (their encoder is context-free, spec
§10.1/§10.2), exported with `torch.onnx.export(dynamo=True)` and
`torch.export.Dim` dynamic axes; `onnx`/`onnxscript` added as a dependency
group; parity with PyTorch within 1e-4; onnxruntime on CPU with
`intra_op_num_threads=1`; real eval lattices nearest reading length 10/20/40;
warm-up then a fixed number of repetitions, p50/p95. This is not the formal
M005 `scorer.onnx`/`cand_encoder.onnx` (INTENT Scope: out). The inspect
probe exported the M003 model this way and matched ORT within 6e-7
(evidence-codebase.md "exports to ONNX with dynamo"); real lattices have
about 445/890/1,590 nodes at L 10/20/40 ("Real lattice sizes"). The h_last
variant (T003) needs the reading's last token index as an extra input.

## Approach

- Dependencies: add a dependency group `onnx = ["onnx", "onnxscript"]` in
  `lattice_scorer/pyproject.toml` and make it a default group
  (`[tool.uv] default-groups = ["dev", "onnx"]`) so `uv sync --extra cpu`
  installs it in every sidecar and the rocm env; relock (`uv lock`). A
  planner probe on a scratch copy resolved onnx 1.23.2, onnxscript 0.7.2,
  onnx-ir 1.2.0, ml-dtypes 0.7.0 from PyPI with the rocm extra still
  gfx1201-only; `lattice_scorer/tests/test_lock.py` must still pass. Do not add an `onnx`
  extra or change the cpu/rocm extras.
- Module `lattice_scorer/src/lattice_scorer/evaluation/latency.py`: a wrapper
  `nn.Module` taking tensors (tokens/token_mask `[1, T]`, span_start/span_end
  `[N]`, cand `[N, C]` precomputed with `LatticeScorer.candidate_vectors`,
  and `reading_last` `[1]` only when `config.h_last`) and returning raw node
  scores `[N]` through `model.encoder` and `LatticeScorer.score_nodes`
  (Interface contract with T003) — do not duplicate the feature
  concatenation. Export on CPU in fp32 with `dynamo=True` and dynamic T and N;
  load into onnxruntime with `intra_op_num_threads=1`,
  `inter_op_num_threads=1`, sequential execution.
- Parity: for each case compare ORT output with the PyTorch wrapper output
  on the same inputs (eval mode, CPU, fp32); max |diff| > 1e-4 raises
  `LatencyError` naming the case.
- Cases: `pick_cases` chooses, for each target length, the eval item whose
  reading length is nearest (ties → earliest in manifest order) from items
  packed without gold. Timing covers only the ONNX run (lattice build, DP,
  and the candidate encoder are outside, spec §10.1); warm-up runs first,
  then `repeats` timed runs with `time.perf_counter`; p50/p95 by
  nearest-rank on sorted times.
- N2 (judgment prohibition) — Must not: 予測（Viterbi・N-best・先頭文節の確信度）の計算に、正解経路や正解表記の情報を使う.
  Detail: 予測はラティス・モデルのスコア・左文脈・読みだけから計算する。正解は採点だけに使う。
  Latency inputs are the item's left context, reading, and gold-free packed
  lattice only.
- Never fork after torch threads; this module runs in the evaluating
  process. Write ONNX files only under the caller's `work_dir` (git-ignored
  `data/`).
- Tests `lattice_scorer/tests/test_latency.py` (offline, CPU, random-weight
  tiny models built from `ModelConfig`, synthetic packed lattices with
  `pack_sample` and no gold): the E8 test below for causal, bidirectional,
  and causal+h_last; `pick_cases` nearest-length and tie rules;
  `measure_latency` returns the Interface fields with p50 ≤ p95; an injected
  parity failure raises `LatencyError`; the lock contains `onnx` and
  `onnxscript` from PyPI and they import.

## Interface contract

- `lattice_scorer.evaluation.latency.LATENCY_LENGTHS: tuple[int, ...] = (10, 20, 40)`.
- `lattice_scorer.evaluation.latency.LatencyCase`: frozen dataclass `(target_length: int, manifest_index: int, item: ModelItem)`; `item.packed.has_gold` is False.
- `lattice_scorer.evaluation.latency.pick_cases(items: Sequence[ModelItem], lengths: Sequence[int] = LATENCY_LENGTHS) -> list[LatencyCase]` — `items` in manifest order; one case per length, the item with the nearest `len(item.reading)`, ties to the lowest index.
- `lattice_scorer.evaluation.latency.measure_latency(loaded: LoadedModel, cases: Sequence[LatencyCase], warmup: int, repeats: int, work_dir: Path) -> list[dict[str, Any]]` — one dict per case, keys in this order: `target_length`, `reading_length`, `num_nodes`, `p50_ms`, `p95_ms`, `parity_max_abs_diff`, `warmup`, `repeats`, `intra_op_num_threads` (1); raises `LatencyError` when parity exceeds 1e-4. `loaded` is `lattice_scorer.training.LoadedModel` (from `load_checkpoint_model`).
- `lattice_scorer.evaluation.latency.LatencyError(RuntimeError)`.
- `lattice_scorer.model.ModelConfig.h_last: bool` (default `False`; `"h_last"` in `MODEL_CONFIG_KEYS` and `DEFAULT_MODEL_CONFIG`); `ModelConfig.from_dict` accepts a dict without `h_last` (M003 checkpoints) and rejects any other missing key.
- `lattice_scorer.model.ModelBatch.reading_last: torch.Tensor` — int64 `[B]`, token index of each sample's last reading character (`reading_start + reading_length - 1`).
- `lattice_scorer.model.LatticeScorer.score_nodes(hidden: Tensor[B, T, d], node_sample: Tensor[N] int64, span_start: Tensor[N] int64, span_end: Tensor[N] int64, reading_last: Tensor[B] int64, cand: Tensor[N, C]) -> Tensor[N]` — raw node scores before BOS/EOS zeroing; the MLP input is `concat(h_s, h_e, h_e - h_s, cand)`, or `concat(h_s, h_e, h_e - h_s, h_last, cand)` with `h_last = hidden[node_sample, reading_last[node_sample]]` when `config.h_last`. `forward(batch)` keeps its signature and returns `(node_scores fp32 [N], edge_scores fp32 [E])`.

## Intent coverage

- SC1

## Acceptance criteria

1. SC1: `measure_latency` exports the timing ONNX (reading encoder + node MLP, candidate vectors as input) with dynamo and dynamic T/N, runs it with onnxruntime on one CPU thread, and returns p50/p95 ms per target length 10/20/40 with the case's real reading length and node count, for causal, bidirectional, and causal+h_last models.
2. E8 (held-out, `test_e8_timing_onnx_parity_and_cases`): 計時用 ONNX（読みエンコーダ＋ノード MLP、候補ベクトルは事前計算済みの入力）は、PyTorch の出力と 1e-4 以内で一致する。計時は評価セットのうち読み長が 10／20／40 に最も近い実際のラティスを使い、ウォームアップ後に一定回数を回して p50／p95 を出す. The test exports each model variant once and checks parity ≤ 1e-4 at several (T, N) sizes, picks cases by nearest length with the tie rule, and checks warm-up/repeat counts and p50 ≤ p95.
3. `onnx` and `onnxscript` are in a default dependency group: `uv sync --extra cpu` installs them, `uv lock --check` passes, and `tests/test_lock.py` and `tests/test_env.py` pass.

## Verify

```bash
test -s lattice_scorer/tests/test_latency.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv lock --check && uv run python -c "import onnx, onnxscript, onnxruntime" && cd tests && uv run pytest -rs test_latency.py test_lock.py test_env.py test_model.py'
```

Heavy: no

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T006: added default dependency group `onnx = ["onnx", "onnxscript"]` (`[tool.uv] default-groups = ["dev", "onnx"]`), relocked (onnx 1.23.2, onnxscript 0.7.2, onnx-ir 1.2.0, ml-dtypes 0.7.0 from PyPI; no other version changes; rocm extra still gfx1201-only). New `evaluation/latency.py`: `LATENCY_LENGTHS`, `LatencyCase`, `LatencyError`, `pick_cases` (nearest length, ties to lowest index, rejects gold-packed items), `measure_latency` (CPU fp32 eval copy wrapped as reading encoder + `score_nodes` with precomputed `candidate_vectors`; dynamo export with dynamic T/N, `reading_last` input only for h_last; ORT 1 intra/1 inter thread, sequential; per-case parity ≤ 1e-4 else `LatencyError` naming the case; warm-up then `repeats` perf_counter runs, nearest-rank p50/p95; ONNX written only under `work_dir`). Tests `tests/test_latency.py` (E8 for causal/bidirectional/causal+h_last, tie rules, injected parity failure, lock check). Coder Verify via dispatch_driver: pass (51 passed, 1 skipped — ROCm-only env check).
- 2026-12-14 — orchestrator Verify (sidecar gsd-path-verify/task-t006-verify): pass, exit 0; output tail:
  ```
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
  Resolved 54 packages in 1ms
  ```
