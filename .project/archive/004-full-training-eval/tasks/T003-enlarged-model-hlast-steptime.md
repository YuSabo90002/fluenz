---
id: T003
title: Enlarge the model into 10-20M parameters, add the default-off h_last feature with M003 checkpoint compatibility, and split step time into CPU and device parts
wave: 1
deps: []
status: done
agent: build_T003
base: bd7f629083174f66f186ea0ab77920c9443557b6
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/model/__init__.py
  - lattice_scorer/src/lattice_scorer/model/config.py
  - lattice_scorer/src/lattice_scorer/model/features.py
  - lattice_scorer/src/lattice_scorer/model/scorer.py
  - lattice_scorer/src/lattice_scorer/training/steptime.py
  - lattice_scorer/configs/train-m004-2m-causal.yaml
  - lattice_scorer/configs/train-m004-2m-bidirectional.yaml
  - lattice_scorer/configs/train-m004-400k-causal.yaml
  - lattice_scorer/configs/train-m004-400k-causal-hlast.yaml
  - lattice_scorer/tests/test_model.py
  - lattice_scorer/tests/test_steptime.py
  - lattice_scorer/reports/m004/steptime-cpu.json
---

# T003 — Enlarge the model into 10-20M parameters, add the default-off h_last feature with M003 checkpoint compatibility, and split step time into CPU and device parts

## Context

Spec §7.1 targets 10-20M parameters overall; the M003 configs give
7,069,442 (DOCS-AUDIT #14 → fix-code in M004; SYNTHESIS Settled "Model
size"). M004 also trials `h_last`, the reading encoder's hidden state at the
reading's last token, appended to the node features of the causal model,
default off, trained once at 400k (SYNTHESIS Settled "h_last option";
evidence-codebase.md "Adding h_last"). `ModelConfig.from_dict` rejects
missing keys, so a new key must default or every M003 `checkpoint.pt` and
`configs/eval-compare*.yaml` run stops loading. The report must give the
CPU side (data loading, feature building) and the device side of one
training step and a full-scale time estimate (INTENT SC4); the steptime
tool today reports only the DataLoader wait and the whole step. The RX 9070
measurement happens in T008 (ROCm work is confined to the main-training
task); this task measures on CPU.

## Approach

- `lattice_scorer/src/lattice_scorer/model/config.py`: add `h_last` (bool) to `MODEL_CONFIG_KEYS` and
  `DEFAULT_MODEL_CONFIG` with default `False`; `from_dict` fills it when
  absent (the only defaulted key; other missing keys still raise naming the
  key) and validates it as a bool. `to_dict` includes it.
- `lattice_scorer/src/lattice_scorer/model/features.py`: `ModelBatch` gains `reading_last` (int64 `[B]`, the
  token index `reading_start + reading_length - 1` of each sample's last
  reading character; for an empty reading use `reading_start - 1`, the SEP
  token), built by `build_batch` and moved by `ModelBatch.to`.
- `lattice_scorer/src/lattice_scorer/model/scorer.py`: factor the node scoring into
  `LatticeScorer.score_nodes` (Interface contract) and call it from
  `forward`; with `config.h_last` the node MLP input is
  `concat(h_s, h_e, h_e - h_s, h_last, cand)` (`4d + cand` wide), otherwise
  exactly M003's `concat(h_s, h_e, h_e - h_s, cand)` so M003 weights load
  with identical outputs. Keep the numerics split (bf16-able MLPs, fp32
  node scores and α term).
- Model size: choose `d_model`/`layers`/`heads`/`ffn`/`cand_hidden` for the
  four `configs/train-m004-*.yaml` so `LatticeScorer` has between
  10,000,000 and 20,000,000 parameters for character vocabulary sizes 6,000
  and 12,000 (the 2M charset is larger than M003's and is only known after
  T008's build), with `heads` dividing `d_model`; the 2m-causal,
  2m-bidirectional, and 400k-causal configs differ only in `direction` and
  `trainset`, the 400k-causal-hlast config only adds `h_last: true`.
  `trainset` paths: `data/trainset/m004-2m` and `data/trainset/m004-400k`.
  Keep the M003 optim/runtime keys (this task does not add training keys;
  T004 adds `train.mix_shards` and `runtime.snapshot_every`, T008 sets
  `train.steps`); write a provisional `train.steps` and say so in a comment.
  Do not edit `lattice_scorer/configs/train-causal.yaml`, `lattice_scorer/configs/train-bidirectional.yaml`,
  or the smoke train configs (pinned by the M003 report test).
- `lattice_scorer/src/lattice_scorer/training/steptime.py`: add a CPU/device split without changing the
  existing keys or meanings (`STEPTIME_KEYS` stays as is: the committed M003
  `reports/m003/steptime-*.json` are checked against it). New tuple
  `STEPTIME_BREAKDOWN_KEYS` (Interface contract) of medians measured in the
  main process with no DataLoader workers for the breakdown: shard read and
  sample fetch, `build_batch` (feature building), host-to-device copy, and
  the device step (forward, fp32 CRF, backward, optimizer, synchronized on
  GPU); also `num_parameters`. The existing whole-step timings stay as
  before. `steptime.md` shows the split.
- Commit `lattice_scorer/reports/m004/steptime-cpu.json` from
  `uv run python -m lattice_scorer.training.steptime --config configs/train-m004-2m-causal.yaml --device cpu --steps 20 --warmup 3 --trainset data/trainset/smoke --out-dir data/steptime-m004-cpu`
  (the M003 smoke trainset built with `lattice_scorer/configs/trainset-smoke.yaml`);
  record in the Log the projected CPU-only time per 1,000 steps.
- Tests (`lattice_scorer/tests/test_model.py`, `lattice_scorer/tests/test_steptime.py`):
  the parameter-count range for each M004 config at vocab 6,000 and 12,000;
  a config dict without `h_last` loads with `h_last == False`, and a
  state dict saved from such a model loads into a new model with identical
  node scores (M003 checkpoint compatibility); `h_last` on changes node
  scores only through the last reading token (a causal model's node scores
  then change when a later reading character changes, and are unchanged
  without h_last); `reading_last` values for empty and non-empty context;
  forward on CPU in fp32 and the breakdown keys present and positive on a
  synthetic trainset; the committed `lattice_scorer/reports/m004/steptime-cpu.json` has
  every `STEPTIME_KEYS` and `STEPTIME_BREAKDOWN_KEYS` key with positive
  values and `config` ending in `train-m004-2m-causal.yaml` (its
  `num_parameters` reflects the small smoke vocabulary, so it is not held
  to the 10-20M range; AC1 is). Keep the existing M003 tests in both
  files passing.

## Interface contract

- `lattice_scorer.model.ModelConfig.h_last: bool` (default `False`; `"h_last"` in `MODEL_CONFIG_KEYS` and `DEFAULT_MODEL_CONFIG`); `ModelConfig.from_dict` accepts a dict without `h_last` (M003 checkpoints) and rejects any other missing key.
- `lattice_scorer.model.ModelBatch.reading_last: torch.Tensor` — int64 `[B]`, token index of each sample's last reading character (`reading_start + reading_length - 1`).
- `lattice_scorer.model.LatticeScorer.score_nodes(hidden: Tensor[B, T, d], node_sample: Tensor[N] int64, span_start: Tensor[N] int64, span_end: Tensor[N] int64, reading_last: Tensor[B] int64, cand: Tensor[N, C]) -> Tensor[N]` — raw node scores before BOS/EOS zeroing; the MLP input is `concat(h_s, h_e, h_e - h_s, cand)`, or `concat(h_s, h_e, h_e - h_s, h_last, cand)` with `h_last = hidden[node_sample, reading_last[node_sample]]` when `config.h_last`. `forward(batch)` keeps its signature and returns `(node_scores fp32 [N], edge_scores fp32 [E])`.
- `lattice_scorer.training.steptime.STEPTIME_BREAKDOWN_KEYS: tuple[str, ...]` = `("read_ms_median", "featurize_ms_median", "to_device_ms_median", "device_ms_median", "num_parameters")`; `steptime.json` holds every `STEPTIME_KEYS` key and every `STEPTIME_BREAKDOWN_KEYS` key; the CLI is unchanged (`--config --device --steps --warmup --trainset --out-dir`).
- Run config files: `lattice_scorer/configs/train-m004-2m-causal.yaml`, `train-m004-2m-bidirectional.yaml` (trainset `data/trainset/m004-2m`), `train-m004-400k-causal.yaml`, `train-m004-400k-causal-hlast.yaml` (trainset `data/trainset/m004-400k`; `model.h_last: true` only in the last).

## Intent coverage

- None

## Acceptance criteria

1. A `LatticeScorer` built from each of the four `configs/train-m004-*.yaml` model sections has between 10,000,000 and 20,000,000 parameters at vocabulary sizes 6,000 and 12,000 (DOCS-AUDIT #14); the four configs differ only as stated (direction, trainset, h_last).
2. A model config without `h_last` loads with `h_last` False, and an M003-shaped state dict loads with node scores identical to before this change; `h_last: true` adds `h_last` to the node features as specified.
3. `steptime.json` keeps every `STEPTIME_KEYS` key and adds `STEPTIME_BREAKDOWN_KEYS`; the committed `lattice_scorer/reports/m004/steptime-cpu.json` was produced by the command in Approach and passes the test.
4. The M003 tests pass: `test_model.py`, `test_steptime.py` (including the committed `reports/m003` step-time checks), `test_train.py`, and `test_eval_compare.py`; `configs/train-causal.yaml`, `configs/train-bidirectional.yaml`, and the smoke train configs are unchanged.

## Verify

```bash
test -s lattice_scorer/configs/train-m004-2m-causal.yaml && test -s lattice_scorer/reports/m004/steptime-cpu.json && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && cd tests && uv run pytest -rs test_model.py test_steptime.py test_train.py test_eval_compare.py'
```

Heavy: no

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T003: `ModelConfig.h_last` (default False; the only key `from_dict` fills when absent; validated as bool), `ModelBatch.reading_last` (SEP index for an empty reading), `LatticeScorer.score_nodes` (M003 layout without h_last; `4d + cand` input with it), four `configs/train-m004-*.yaml` (d_model 384, 6 layers, 6 heads, FFN 1536, cand_hidden 384: 14,270,594 params at vocab 6,000 and 16,574,594 at 12,000; h_last adds 147,456; `train.steps: 10000` provisional), `STEPTIME_BREAKDOWN_KEYS` split in steptime.py (main process, no workers), tests in test_model.py / test_steptime.py.
- 2026-12-14 — build_T003: `reports/m004/steptime-cpu.json` from the Approach command (smoke trainset read from the primary checkout via a temporary git-ignored symlink, since removed): total median 576.846 ms/step (load 10.536, step 546.353); split read 0.13, featurize 7.549, to_device 0.156, device 536.774 ms; num_parameters 13,182,594 (smoke vocab). Projected CPU-only time per 1,000 steps ≈ 577 s (≈ 9.6 min) at batch 32, 8 threads; host load average 4.61 before / 10.35 after (sibling tasks running), so this is an upper-side figure.
- 2026-12-14 — orchestrator Verify (sidecar gsd-path-verify/task-t003-verify): pass, exit 0; output tail:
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
