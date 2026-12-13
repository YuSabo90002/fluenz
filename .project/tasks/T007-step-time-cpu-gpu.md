---
id: T007
title: Measure a real training step on CPU and on the RX 9070, run the GPU checks, and commit the probe and timing artifacts
wave: 3
deps: [T001, T003, T005]
status: pending
agent: null
base: null
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/training/steptime.py
  - lattice_scorer/tests/test_steptime.py
  - lattice_scorer/reports/m003/probe.json
  - lattice_scorer/reports/m003/steptime-cpu.json
  - lattice_scorer/reports/m003/steptime-gpu.json
  - lattice_scorer/reports/m003/gpu-checks.txt
---

# T007 — Measure a real training step on CPU and on the RX 9070, run the GPU checks, and commit the probe and timing artifacts

## Context

M002 decision point 3 and INTENT Scope: in ask for a CPU vs GPU
re-measurement of one training step with the real CRF and data loader
(packing, encoder, two CRF forwards, backward, optimizer), and SC5 needs
the ROCm (RX 9070) trainability result in the M003 report. T001 locked the
rocm extra and added the probe; T005 exposes `Trainer` with `batches()` and
`train_step()`. The result also decides which device T008 uses for the
full trainings. ROCm may be unusable (wheel, sandbox, or RDNA4 crash); then
M003 continues on CPU and the reason is recorded (INTENT User rulings item
8; Risks). Committed artifacts carry only settings and timings — no dataset
text. The rocm environment is multi-GB and host-dependent, so GPU work is
done by the coder in this task's worktree and committed; this task's Verify
runs in the cpu env and checks the committed artifacts.

## Approach

- `lattice_scorer/src/lattice_scorer/training/steptime.py` (`python -m
  lattice_scorer.training.steptime --config CONFIG --device cpu|cuda --steps
  N [--warmup W] [--trainset DIR] --out-dir DIR`): builds `Trainer` from the
  train config (with `--trainset` overriding the config's trainset path),
  runs W warm-up steps, then times N steps: `load_ms` (time waiting for the
  next CPU batch from `Trainer.batches()`, i.e. the DataLoader with workers
  and packing), `step_ms` (`Trainer.train_step`, including the host→device
  copy, forward, CRF, backward, optimizer; synchronize the GPU before
  reading the clock), and `total_ms`; writes `steptime.json` and
  `steptime.md` with medians, samples per second, device, device name, torch
  and HIP versions, threads, num_workers, batch size, model direction, and
  the config path. Call `configure_rocm_env()` first. No checkpoints, no
  log files, no dataset text.
- Measurement runs (coder, in this worktree): build the smoke trainset
  (`uv run python -m lattice_scorer.trainset build --config configs/trainset-smoke.yaml`;
  real Mozc lattices from real rows), then run steptime with the full model
  config `lattice_scorer/configs/train-causal.yaml` and `--trainset
  data/trainset/smoke` on CPU (cpu env) and on `cuda` (rocm env, `uv sync
  --extra rocm`). Copy the outputs to `lattice_scorer/reports/m003/steptime-cpu.json`
  and `lattice_scorer/reports/m003/steptime-gpu.json`.
- In the rocm env also: run the T001 probe and copy `probe.json` to
  `lattice_scorer/reports/m003/probe.json`; run the GPU-gated tests
  (`cd tests && uv run --extra rocm pytest -rs test_crf_packed.py
  test_crf_batched.py test_train.py test_model.py`, which include T002's
  GPU parity and T005's E5 CPU-vs-GPU loss check) and save the pytest summary
  (test ids, pass/skip/fail lines, and the E5 relative loss difference if the
  test prints it) to `lattice_scorer/reports/m003/gpu-checks.txt`. A failing
  GPU test is recorded as found, not hidden; a crash or hang is recorded
  with its error and the GPU is then treated as unusable.
- If the GPU is unusable at any step, `probe.json` (or `gpu-checks.txt`)
  records the reason, `steptime-gpu.json` is not created, and the Log says so;
  CPU measurement is still required.
- `lattice_scorer/tests/test_steptime.py`: an offline CPU test that runs the
  steptime module for 2 steps on a synthetic trainset (written with
  `write_trainset` and a tiny train config in `tmp_path`) and checks the
  output keys; and committed-artifact checks: `steptime-cpu.json` exists with
  device `cpu` and positive timings; `probe.json` exists with the T001 probe
  keys; when `probe.json` says `gpu_available` is true and records no
  `reason`, `steptime-gpu.json` exists with a GPU device and `gpu-checks.txt`
  exists; otherwise `reason` is non-empty.

## Interface contract

- `lattice_scorer.device.configure_rocm_env() -> None` sets `ROCR_VISIBLE_DEVICES` to `"0"` when it is unset (leaves an existing value); CLIs call it before the first GPU call.
- `lattice_scorer.device.resolve_device(name: str) -> torch.device`: `"cpu"` → `torch.device("cpu")`; `"cuda"` → `torch.device("cuda", 0)`, raising `RuntimeError` when `torch.cuda.is_available()` is False; `"auto"` → `cuda:0` when available, else `cpu`; any other name raises `ValueError`. ROCm torch exposes the HIP GPU as `cuda`.
- Probe command, run from `lattice_scorer/`: `uv run python -m lattice_scorer.device probe --out-dir DIR [--require-hip]` writes `probe.json` and `probe.md` into DIR with the keys `torch_version`, `hip_version`, `rocr_visible_devices`, `gpu_available`, `device_name`, `gcn_arch`, `attention_math`, `attention_fused`, `bf16_autocast`, `train_step`, `reason` (`null` for values that do not apply); exits 0 whether or not a GPU is usable; with `--require-hip` exits 1 when `torch.version.hip` is None.
- `lattice_scorer.trainset.write_trainset(out_dir: pathlib.Path, samples: Iterable[TrainSample], meta: Mapping[str, Any], shard_size: int) -> None` writes `meta.json` and shard files `shard-00000.npz`, `shard-00001.npz`, … (`shard_size` samples each, last one shorter) deterministically; `meta` is written as given plus `shard_sizes`.
- Trainset commands, run from `lattice_scorer/`: `uv run python -m lattice_scorer.trainset build --config CONFIG [--out-dir DIR] [--mozc-dir data/mozc]` (DIR defaults to the config's `out_dir`); `uv run python -m lattice_scorer.trainset check --config CONFIG [--shards DIR]` prints `overlap: 0` and exits 0 when every row's original belongs to the training partition and no row's content hash is in the M002 manifest, otherwise prints `overlap: <n>` plus one `subset row_index` line per failing row and exits 1; a bad config or missing input exits 2 with `error: ...`.
- Trainset config files: `lattice_scorer/configs/trainset.yaml` (50,000 rows per subset, out_dir data/trainset/m003) and `lattice_scorer/configs/trainset-smoke.yaml` (small, out_dir data/trainset/smoke).
- Train config keys: `seed` (int), `trainset` (path), `model` (a `ModelConfig` dict), `optim` (object), `train` (object with at least `steps` and `batch_size`), `runtime` (object with `device`, `threads` default 8, `num_workers`, `log_every`, `checkpoint_every`). The checkpoint mismatch check compares every key except those under `runtime`.
- Train config files: `lattice_scorer/configs/train-causal.yaml`, `lattice_scorer/configs/train-bidirectional.yaml` (trainset data/trainset/m003), `lattice_scorer/configs/train-smoke-causal.yaml`, `lattice_scorer/configs/train-smoke-bidirectional.yaml` (trainset data/trainset/smoke).
- `lattice_scorer.training.load_train_config(path: pathlib.Path) -> TrainConfig` (raises `lattice_scorer.training.TrainConfigError`, a `ValueError` naming the key); `lattice_scorer.training.Trainer(cfg: TrainConfig, device: torch.device)` builds the trainset reader, vocabulary, model, and optimizer from `cfg` starting at step 0; `Trainer.batches() -> Iterator[ModelBatch]` yields CPU batches in training order; `Trainer.train_step(batch: ModelBatch) -> float` moves the batch to the device, runs forward (bf16 autocast on GPU), fp32 `crf_loss`, backward, and the optimizer step, increments the step, and returns the mean loss; `TrainConfig.trainset` (path) and `TrainConfig.train_batch_size` (int) are readable.
- Step-time command, run from `lattice_scorer/`: `uv run python -m lattice_scorer.training.steptime --config CONFIG --device cpu|cuda --steps N [--warmup W] [--trainset DIR] --out-dir DIR` writes `steptime.json` and `steptime.md` into DIR. `steptime.json` keys: `device`, `device_name`, `torch_version`, `hip_version`, `threads`, `num_workers`, `batch_size`, `direction`, `steps`, `warmup`, `load_ms_median`, `step_ms_median`, `total_ms_median`, `samples_per_second`, `config`, `trainset`.
- Committed T007 artifacts: `lattice_scorer/reports/m003/steptime-cpu.json` (always), `lattice_scorer/reports/m003/steptime-gpu.json` (only when the GPU was usable), `lattice_scorer/reports/m003/probe.json` (the probe keys, from the rocm env), `lattice_scorer/reports/m003/gpu-checks.txt` (pytest summary of the GPU-gated tests in the rocm env, or the error that prevented them).

## Intent coverage

- None

## Acceptance criteria

1. The steptime command measures, with the full causal model config on real smoke-set lattices, the median data-loader wait (packing included), the training step (forward, fp32 CRF, backward, optimizer), and the total per step, plus samples per second; `lattice_scorer/reports/m003/steptime-cpu.json` is committed from a CPU run.
2. In the rocm env the coder runs the probe, the GPU-gated tests, and steptime on `cuda`; `lattice_scorer/reports/m003/probe.json`, `lattice_scorer/reports/m003/gpu-checks.txt`, and (when usable) `lattice_scorer/reports/m003/steptime-gpu.json` are committed; when the GPU is unusable the probe or gpu-checks file records the concrete reason and the Log states that M003 continues on CPU.
3. The Log states which device T008 should use for the full trainings and the projected time per epoch of 100,000 samples on that device, computed from the committed samples per second.
4. Committed artifacts contain settings, versions, test ids, and timings only (no dataset text, no checkpoints), and `lattice_scorer/tests/test_steptime.py` passes in the cpu env.

## Verify

```bash
test -s lattice_scorer/reports/m003/steptime-cpu.json && test -s lattice_scorer/reports/m003/probe.json && test -s lattice_scorer/tests/test_steptime.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && cd tests && uv run pytest -rs test_steptime.py test_train.py'
```

Heavy: no

## Log

- 2026-12-14 — created by planner
