---
id: T004
title: Mix shards in the training loader with bounded memory, keep evaluation snapshots, log the parameter count, and add the smoke causal+h_last run
wave: 2
deps: [T002, T003]
status: done
agent: build_T004
base: 8fd54de5b64fa6700779d370c6cd71b465b409a1
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/training/config.py
  - lattice_scorer/src/lattice_scorer/training/loop.py
  - lattice_scorer/src/lattice_scorer/training/checkpoint.py
  - lattice_scorer/configs/train-smoke-causal-hlast.yaml
  - lattice_scorer/configs/train-m004-2m-causal.yaml
  - lattice_scorer/configs/train-m004-2m-bidirectional.yaml
  - lattice_scorer/configs/train-m004-400k-causal.yaml
  - lattice_scorer/configs/train-m004-400k-causal-hlast.yaml
  - lattice_scorer/tests/test_train.py
---

# T004 — Mix shards in the training loader with bounded memory, keep evaluation snapshots, log the parameter count, and add the smoke causal+h_last run

## Context

Shards are written subset by subset in buffered-shuffle order, and the M003
loader walks one 1,000-sample shard at a time, so about 31 consecutive
batches come from one subset's neighbouring rows; at 2M samples and about
one epoch this correlates gradient batches strongly (evidence-codebase.md
"Training data order is shard-local"). INTENT Scope: in requires mixing
subsets and nearby rows on write or read; this task does it on read.
`epoch_order` also materializes two int64 arrays of the full epoch length,
which does not scale to the full dataset. Long ROCm runs need evaluation
snapshots kept beside the single overwritten `checkpoint.pt` (INTENT Scope:
in "途中の評価用スナップショットを残す"; evidence-codebase.md "Training run length
is frozen into resume identity"). SC3 requires the training log to carry
seed, config, Mozc commit, dataset revision, subsets and counts, and device
— M003's `start` record does; this task adds the parameter count needed to
show the 10-20M model size.

## Approach

- `lattice_scorer/src/lattice_scorer/training/config.py`: new optional keys with defaults so M003 configs
  load unchanged — `train.mix_shards` (int ≥ 1, default 1; part of the
  resume identity because it changes data order) and
  `runtime.snapshot_every` (int ≥ 0, default 0 = none; not identity).
  Unknown keys still raise naming the dotted key; `to_dict` includes both.
- `lattice_scorer/src/lattice_scorer/training/loop.py`: with `mix_shards = 1` the batch order must equal the
  M003 `epoch_order` order exactly (same seeded draws), so M003 behaviour and
  the existing resume tests hold. With `mix_shards = k > 1`, each epoch draws
  the seeded shard permutation, takes consecutive windows of k shards, and
  draws a seeded permutation over all samples of the window; at most k
  shards are held in memory. The order is a pure function of
  `(seed, epoch, shard_sizes, mix_shards)` and resume at any step reproduces
  it (the M003 E9 property). Compute orders per window lazily; do not
  materialize full-epoch arrays.
- Snapshots: every `runtime.snapshot_every` steps (and never at step 0),
  write `snapshot-<step>.pt` in the out dir atomically (temp file + rename),
  loadable by `training.checkpoint.load_checkpoint_model` (same payload keys
  as `checkpoint.pt`; the optimizer and RNG state may be omitted). Resume
  never reads snapshots. Log a `snapshot` record `{"event": "snapshot",
  "step": n, "file": "snapshot-<n>.pt"}`.
- `start` log record: add `num_parameters` (int, total parameters of the
  model) after the existing keys; update `START_KEYS` in
  `lattice_scorer/tests/test_train.py` accordingly. Keep every other record
  shape unchanged.
- Configs: `lattice_scorer/configs/train-smoke-causal-hlast.yaml` — the M003 smoke causal
  model shape with `h_last: true`, `train.mix_shards: 2`,
  `runtime.snapshot_every: 4`, `trainset: data/trainset/smoke-parallel`,
  steps 8, CPU. In the four `configs/train-m004-*.yaml` add
  `train.mix_shards` (a value that mixes both subsets in every window, for
  example 16) and `runtime.snapshot_every` (several snapshots per run); leave
  their model sections and T008-owned `train.steps` semantics alone.
- Do not edit `lattice_scorer/configs/train-causal.yaml`, `lattice_scorer/configs/train-bidirectional.yaml`,
  `lattice_scorer/configs/train-smoke-causal.yaml`, or `lattice_scorer/configs/train-smoke-bidirectional.yaml`.
- Tests in `lattice_scorer/tests/test_train.py` (offline, synthetic
  trainsets as today): `mix_shards: 1` order equals the M003 `epoch_order`;
  `mix_shards: 3` batches mix samples of different shards within the first
  window and still cover every sample exactly once per epoch; resume with
  `mix_shards > 1` matches an uninterrupted run (losses and final weights, as
  the M003 E9 test does); snapshots appear at the configured steps and load
  with `load_checkpoint_model`; `num_parameters` in the start record; an
  M003-shaped config without the new keys loads; the h_last smoke model
  trains on CPU.

## Interface contract

- Config files and output dirs: `lattice_scorer/configs/trainset-m004-2m.yaml` → `data/trainset/m004-2m` (1,000,000 per subset); `lattice_scorer/configs/trainset-m004-400k.yaml` → `data/trainset/m004-400k` (200,000 per subset); `lattice_scorer/configs/trainset-smoke-parallel.yaml` → `data/trainset/smoke-parallel`.
- `lattice_scorer.model.ModelConfig.h_last: bool` (default `False`; `"h_last"` in `MODEL_CONFIG_KEYS` and `DEFAULT_MODEL_CONFIG`); `ModelConfig.from_dict` accepts a dict without `h_last` (M003 checkpoints) and rejects any other missing key.
- Run config files: `lattice_scorer/configs/train-m004-2m-causal.yaml`, `train-m004-2m-bidirectional.yaml` (trainset `data/trainset/m004-2m`), `train-m004-400k-causal.yaml`, `train-m004-400k-causal-hlast.yaml` (trainset `data/trainset/m004-400k`; `model.h_last: true` only in the last).
- Training config keys: `train.mix_shards` (int ≥ 1, default 1, in `TrainConfig.identity()`), `runtime.snapshot_every` (int ≥ 0, default 0, not in identity); `TrainConfig.to_dict()` includes both.
- Run directory files: `config.yaml`, `log.jsonl`, `checkpoint.pt`, and `snapshot-<step>.pt` (loadable by `lattice_scorer.training.load_checkpoint_model(path, device)`). The first `start` record of `log.jsonl` has the M003 keys in order (`event`, `seed`, `config`, `mozc_commit`, `dataset_revision`, `subsets`, `total_samples`, `device`, `torch_version`, `threads`, `resumed_from_step`) followed by `num_parameters` (int); the last record of a finished run is `{"event": "done", "step": <train.steps>}`.
- `lattice_scorer/configs/train-smoke-causal-hlast.yaml` writes nothing outside its `--out-dir`; the smoke run used by the project Verify and T005 is `--out-dir data/runs/smoke-causal-hlast` → checkpoint.pt in `data/runs/smoke-causal-hlast`.
- Main-run commands (T008): `uv run python train.py --config configs/train-m004-<run>.yaml --out-dir data/runs/m004-<run>` for `<run>` in `2m-causal`, `2m-bidirectional`, `400k-causal`, `400k-causal-hlast`.

## Intent coverage

- SC3

## Acceptance criteria

1. SC3: `train.py` with `configs/train-smoke-causal-hlast.yaml` stopped at step 2 and resumed by the same command ends with a `done` record at `train.steps`; its first `start` record carries seed, the whole config (with `model.h_last: true` and `train.mix_shards`), `mozc_commit`, `dataset_revision`, `subsets` with per-subset counts, `total_samples`, `device`, and `num_parameters`; the env-gated `test_real_smoke_log` passes on that log.
2. With `train.mix_shards > 1` a batch window mixes samples from several shards, every sample appears once per epoch, at most `mix_shards` shards are loaded at once, and resume matches the uninterrupted run; with the default 1 the order equals M003's.
3. `snapshot-<step>.pt` files are written every `runtime.snapshot_every` steps, atomically, and load through `load_checkpoint_model`; resume ignores them.
4. M003 configs and checkpoints keep working: configs without the new keys load, the M003 tests in `lattice_scorer/tests/test_train.py` pass (start-record key list extended only by `num_parameters`), and the four M003 train config files are unchanged.

## Verify

```bash
test -s lattice_scorer/configs/train-smoke-causal-hlast.yaml && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && cd tests && uv run pytest -rs test_train.py test_model.py test_steptime.py && cd .. && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml && uv run python train.py --config=configs/train-smoke-causal-hlast.yaml --out-dir data/runs/smoke-causal-hlast --stop-after-steps 2 && uv run python train.py --config=configs/train-smoke-causal-hlast.yaml --out-dir data/runs/smoke-causal-hlast && ls data/runs/smoke-causal-hlast | grep -q "^snapshot-" && cd tests && LATTICE_TRAIN_LOG=$PWD/../data/runs/smoke-causal-hlast/log.jsonl uv run pytest -rs test_train.py'
```

Heavy: yes

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T004: config.py adds `train.mix_shards` (default 1, in identity) and `runtime.snapshot_every` (default 0, runtime-only); loop.py adds lazy `epoch_windows` (k=1 draws identical to `epoch_order`), window-scoped shard cache in `BatchItems` (`max_loaded`), `snapshot-<step>.pt` via atomic `save_checkpoint` + `snapshot` log record, `num_parameters` appended to every `start` record; checkpoint.py adds snapshot payload (no optimizer/rng) and fills M004 defaults (`train.mix_shards`, `model.h_last`) in stored M003 configs before the resume comparison. New smoke h_last config; m004 configs get `mix_shards: 16`, `snapshot_every: 2000`. Tests: START_KEYS + `num_parameters`, M003 train-dict assertion now includes `mix_shards: 1`, 7 new tests. Coder Verify (dispatch_driver verify): pass (57 passed/2 skipped; then 21 passed/1 skipped with LATTICE_TRAIN_LOG).
- 2026-12-14 — orchestrator Verify (sidecar gsd-path-verify/task-t004-verify): pass, exit 0; output tail:
  ```
   + torch==2.15.0+cpu
   + tqdm==4.70.1
   + truststore==0.10.5
   + typing-extensions==4.16.0
   + tzdata==2026.6
   + xxhash==4.1.0
  loading Mozc id.def from mozc/ (each of 2 workers loads the dictionary) ...
  train_wikipedia.jsonl: streaming and selecting up to 100 covered training rows ...
  train_wikipedia.jsonl: selected 100 of 193 prepared (1230 streamed, 1193 train-partition); partial 25, head_to_context 12, empty_context 10, no_inner_boundary 2, cut_rejected 0
  train_llm-jp-corpus-v3.jsonl: streaming and selecting up to 100 covered training rows ...
  train_llm-jp-corpus-v3.jsonl: selected 100 of 150 prepared (1189 streamed, 1150 train-partition); partial 23, head_to_context 22, empty_context 5, no_inner_boundary 0, cut_rejected 0
  wrote 200 samples in 7 shards to /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t004-verify/lattice_scorer/data/trainset/smoke-parallel in 21.2 s (9.4 samples/s)
  starting step 0 of 8 on cpu (200 samples, batch 8, threads 8)
  step 2/8 loss 15.6129 alpha 0.000915 (0.7 s)
  stopped at step 2; rerun the same command to resume
  resuming at step 2 of 8 on cpu (200 samples, batch 8, threads 8)
  step 4/8 loss 8.8139 alpha 0.000934 (0.7 s)
  step 6/8 loss 13.9865 alpha 0.000948 (0.8 s)
  step 8/8 loss 17.9046 alpha 0.000952 (0.9 s)
  done at step 8
  ```
- 2026-12-14 — orchestrator regression Verify of T003 (sidecar gsd-path-verify/task-t004-verify): pass, exit 0; output tail:
  ```
  ============================= test session starts ==============================
  platform linux -- Python 3.12.13, pytest-9.2.0, pluggy-1.7.0
  rootdir: /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t004-verify/lattice_scorer
  configfile: pyproject.toml
  plugins: anyio-4.16.0
  collected 70 items
  
  test_model.py ................................                           [ 45%]
  test_steptime.py .....                                                   [ 52%]
  test_train.py ..........s...s.......                                     [ 84%]
  test_eval_compare.py ..........s                                         [100%]
  
  =========================== short test summary info ============================
  SKIPPED [1] test_train.py:404: GPU not available (torch.cuda.is_available() is False)
  SKIPPED [1] test_train.py:534: LATTICE_TRAIN_LOG not set (names the log.jsonl of the stop-then-resume smoke run)
  SKIPPED [1] test_eval_compare.py:414: set LATTICE_COMPARE_JSON to a CLI-produced compare.json
  ======================== 67 passed, 3 skipped in 5.90s =========================
  warning: Git tree '/home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t004-verify' is dirty
  Resolved 50 packages in 1ms
  Checked 39 packages in 0.24ms
  ```
