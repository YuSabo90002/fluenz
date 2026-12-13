"""Training step time on CPU or GPU with the real CRF and data loader (M002 decision point 3; INTENT SC5).

Usage (from the ``lattice_scorer`` directory)::

    uv run python -m lattice_scorer.training.steptime --config CONFIG --device cpu|cuda \\
        --steps N [--warmup W] [--trainset DIR] --out-dir DIR

Builds ``Trainer`` from the training config (``--trainset`` overrides the
config's trainset path), runs W warm-up steps, then times N steps:

- ``load_ms``: wait for the next CPU batch from ``Trainer.batches()`` (the
  DataLoader with ``runtime.num_workers`` workers and packing);
- ``step_ms``: ``Trainer.train_step`` (host-to-device copy, forward, fp32
  CRF, backward, optimizer); the GPU is synchronized before the clock is read;
- ``total_ms``: ``load_ms + step_ms``.

Writes ``steptime.json`` and ``steptime.md`` (medians, samples per second,
device, versions, threads, workers, batch size, direction, config and
trainset paths) into DIR. No checkpoints, no logs, no dataset text.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import torch

from lattice_scorer.device import configure_rocm_env, resolve_device
from lattice_scorer.training.config import TrainConfig, TrainConfigError, load_train_config
from lattice_scorer.training.loop import Trainer

STEPTIME_KEYS: tuple[str, ...] = (
    "device",
    "device_name",
    "torch_version",
    "hip_version",
    "threads",
    "num_workers",
    "batch_size",
    "direction",
    "steps",
    "warmup",
    "load_ms_median",
    "step_ms_median",
    "total_ms_median",
    "samples_per_second",
    "config",
    "trainset",
)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return _cpu_name()


def _loadavg() -> list[float] | None:
    try:
        return [round(v, 2) for v in os.getloadavg()]
    except OSError:
        return None


def measure(cfg: TrainConfig, device: torch.device, steps: int, warmup: int) -> dict[str, Any]:
    """Per-step ``load_ms`` / ``step_ms`` / ``total_ms`` lists for ``steps`` timed steps after ``warmup``."""
    trainer = Trainer(cfg, device)
    batches = trainer.batches(limit=warmup + steps)
    load_ms: list[float] = []
    step_ms: list[float] = []
    losses: list[float] = []
    try:
        for index in range(warmup + steps):
            t0 = time.perf_counter()
            batch = next(batches)
            t1 = time.perf_counter()
            loss = trainer.train_step(batch)
            _sync(device)
            t2 = time.perf_counter()
            if index >= warmup:
                load_ms.append((t1 - t0) * 1000.0)
                step_ms.append((t2 - t1) * 1000.0)
                losses.append(loss)
        for _ in batches:  # exhaust the finite stream so the workers exit cleanly
            pass
    finally:
        shutdown = getattr(batches, "_shutdown_workers", None)
        if shutdown is not None:
            shutdown()
    return {
        "load_ms": load_ms,
        "step_ms": step_ms,
        "total_ms": [a + b for a, b in zip(load_ms, step_ms)],
        "losses": losses,
    }


def build_record(
    cfg: TrainConfig,
    device: torch.device,
    steps: int,
    warmup: int,
    config_arg: str,
    trainset_arg: str,
    samples: dict[str, Any],
    loadavg_before: list[float] | None,
) -> dict[str, Any]:
    load_med = statistics.median(samples["load_ms"])
    step_med = statistics.median(samples["step_ms"])
    total_med = statistics.median(samples["total_ms"])
    record: dict[str, Any] = {
        "device": str(device),
        "device_name": _device_name(device),
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
        "threads": torch.get_num_threads(),
        "num_workers": cfg.runtime.num_workers,
        "batch_size": cfg.train_batch_size,
        "direction": cfg.model.direction,
        "steps": steps,
        "warmup": warmup,
        "load_ms_median": round(load_med, 3),
        "step_ms_median": round(step_med, 3),
        "total_ms_median": round(total_med, 3),
        "samples_per_second": round(cfg.train_batch_size / (total_med / 1000.0), 3) if total_med > 0 else None,
        "config": config_arg,
        "trainset": trainset_arg,
        # Supporting settings and timings (no dataset text).
        "load_ms_mean": round(statistics.fmean(samples["load_ms"]), 3),
        "step_ms_mean": round(statistics.fmean(samples["step_ms"]), 3),
        "total_ms_mean": round(statistics.fmean(samples["total_ms"]), 3),
        "step_ms_min": round(min(samples["step_ms"]), 3),
        "step_ms_max": round(max(samples["step_ms"]), 3),
        "model": cfg.model.to_dict(),
        "host_loadavg_before": loadavg_before,
        "host_loadavg_after": _loadavg(),
        "host_cpu_count": os.cpu_count(),
        "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES"),
    }
    return record


def render_md(record: dict[str, Any]) -> str:
    lines = [
        "# Training step time",
        "",
        f"Device `{record['device']}` ({record['device_name']}), torch {record['torch_version']}, "
        f"HIP {record['hip_version']}, threads {record['threads']}, num_workers {record['num_workers']}, "
        f"batch {record['batch_size']}, direction {record['direction']}, "
        f"{record['steps']} timed steps after {record['warmup']} warm-up.",
        "",
        "| Phase | Median ms | Mean ms |",
        "|-------|-----------|---------|",
        f"| data loader wait (packing included) | {record['load_ms_median']} | {record['load_ms_mean']} |",
        f"| train step (copy, forward, CRF, backward, optimizer) | {record['step_ms_median']} | {record['step_ms_mean']} |",
        f"| total | {record['total_ms_median']} | {record['total_ms_mean']} |",
        "",
        f"Samples per second (batch / median total): {record['samples_per_second']}",
        "",
        f"Config `{record['config']}`, trainset `{record['trainset']}`; "
        f"host load average before {record['host_loadavg_before']}, after {record['host_loadavg_after']}.",
    ]
    return "\n".join(lines) + "\n"


def _error(msg: str) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lattice_scorer.training.steptime",
        description="Time training steps (data loader wait, train step, total) on cpu or cuda.",
    )
    parser.add_argument("--config", required=True, help="training config (configs/train-*.yaml)")
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--steps", type=int, required=True, help="timed steps")
    parser.add_argument("--warmup", type=int, default=3, help="untimed warm-up steps (default 3)")
    parser.add_argument("--trainset", default=None, help="trainset directory overriding the config's trainset")
    parser.add_argument("--out-dir", required=True, help="directory for steptime.json and steptime.md")
    args = parser.parse_args(argv)

    configure_rocm_env()  # before the first HIP call
    if args.steps < 1:
        return _error(f"--steps must be >= 1, got {args.steps}")
    if args.warmup < 0:
        return _error(f"--warmup must be >= 0, got {args.warmup}")
    try:
        cfg = load_train_config(Path(args.config))
    except TrainConfigError as exc:
        return _error(str(exc))
    trainset_arg = cfg.trainset_value
    if args.trainset is not None:
        trainset_arg = args.trainset
        cfg = dataclasses.replace(cfg, trainset_value=args.trainset, trainset=Path(args.trainset).resolve())
    try:
        device = resolve_device(args.device)
    except (RuntimeError, ValueError) as exc:
        return _error(str(exc))
    torch.set_num_threads(cfg.runtime.threads)
    loadavg_before = _loadavg()
    try:
        samples = measure(cfg, device, args.steps, args.warmup)
    except (TrainConfigError, FileNotFoundError) as exc:
        return _error(str(exc))
    record = build_record(cfg, device, args.steps, args.warmup, args.config, trainset_arg, samples, loadavg_before)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "steptime.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = render_md(record)
    (out_dir / "steptime.md").write_text(md, encoding="utf-8")
    print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
