"""Per-row time bound of the first-bunsetsu confidence over the fixed eval set (INTENT E3).

Usage (from the ``lattice_scorer`` directory)::

    uv run python -m lattice_scorer.evaluation.firstseg_timing --config configs/eval.yaml --out-dir DIR \
        [--mozc-dir data/mozc] [--max-ms 2000] [--workers 0]

For every record of the regenerated fixed eval set: build the lattice from its
input alone, score it with the neural-free scores at the fitted scale
(``scale.beta = scale.alpha`` in the config), take the Viterbi path and its
first segment, and time ``first_segment_probability`` only. Writes
``firstseg-timing.json`` into DIR (aggregates and settings, no dataset text)
and prints a summary. Exit 0 when every row is within ``--max-ms``, 1 when a
row exceeds it (or a row fails), 2 on a bad config or missing input.

Workers are a ``spawn`` pool (never forked after torch threads); ``--workers 0``
uses every CPU. Timings are wall-clock per row inside a worker.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import os
import platform
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from lattice_scorer.crf.firstseg import first_segment, first_segment_probability
from lattice_scorer.crf.reference import viterbi
from lattice_scorer.crf.scores import neural_free_scores
from lattice_scorer.evaluation import (
    DEFAULT_CONFIG,
    DEFAULT_MOZC_DIR,
    ConfigError,
    EvalError,
    MissingInputError,
    Resources,
    load_eval_config,
    load_inputs,
    load_resources,
    missing_mozc_files,
    record_lattice,
)

OUTPUT_FILE = "firstseg-timing.json"
DEFAULT_MAX_MS = 2000.0
START_METHOD = "spawn"

_WORKER: dict[str, Any] = {}


def _init_worker(config: Path, mozc_dir: Path) -> None:
    _WORKER["config"] = config
    _WORKER["mozc_dir"] = mozc_dir


def _worker_state() -> tuple[Resources, float, float]:
    """Loaded once per worker on first use, so a load error reaches the parent."""
    if "resources" not in _WORKER:
        cfg = load_eval_config(_WORKER["config"])
        _WORKER["resources"] = load_resources(cfg, _WORKER["mozc_dir"])
        _WORKER["scale"] = (cfg.beta, cfg.alpha)
    beta, alpha = _WORKER["scale"]
    return _WORKER["resources"], beta, alpha


def time_record(record: Mapping[str, Any], res: Resources, beta: float, alpha: float) -> tuple[float, int, float]:
    """``(milliseconds, node count, confidence)`` for one record; only the confidence call is timed."""
    lattice = record_lattice(record, res)
    scores = neural_free_scores(lattice, res.connection, beta, alpha)
    path = viterbi(lattice, scores)
    end, surface = first_segment(lattice, path, res.is_boundary)
    started = time.perf_counter()
    p = first_segment_probability(lattice, scores, res.is_boundary, end, surface)
    ms = (time.perf_counter() - started) * 1000.0
    return ms, len(lattice.nodes), p


def _worker_task(record: Mapping[str, Any]) -> tuple[float, int, float]:
    res, beta, alpha = _worker_state()
    return time_record(record, res, beta, alpha)


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (``q`` in 0..100) of a non-empty list."""
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100.0 * len(ordered)))
    return ordered[rank - 1]


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def run(config: Path, out_dir: Path, mozc_dir: Path, max_ms: float, workers: int, log=lambda m: print(m, file=sys.stderr, flush=True)) -> dict[str, Any]:
    started = time.perf_counter()
    cfg = load_eval_config(config)
    records, _meta, manifest_sha = load_inputs(cfg.evalset)
    workers = workers or os.cpu_count() or 1
    log(f"timing first-segment confidence on {len(records)} records with {workers} worker(s) ...")
    results: list[tuple[float, int, float]] = []
    if workers <= 1:
        res = load_resources(cfg, mozc_dir, log)
        for record in records:
            results.append(time_record(record, res, cfg.beta, cfg.alpha))
            if len(results) % 500 == 0:
                log(f"{len(results)}/{len(records)} records")
    else:
        ctx = multiprocessing.get_context(START_METHOD)
        with ctx.Pool(workers, initializer=_init_worker, initargs=(Path(config), Path(mozc_dir))) as pool:
            for out in pool.imap(_worker_task, records, chunksize=4):
                results.append(out)
                if len(results) % 500 == 0:
                    log(f"{len(results)}/{len(records)} records")
    times = [ms for ms, _, _ in results]
    worst = max(range(len(results)), key=lambda i: times[i]) if results else None
    report: dict[str, Any] = {
        "rows": len(results),
        "max_ms": round(times[worst], 3) if worst is not None else None,
        "p50_ms": round(percentile(times, 50), 3) if times else None,
        "p95_ms": round(percentile(times, 95), 3) if times else None,
        "p99_ms": round(percentile(times, 99), 3) if times else None,
        "max_ms_row": None
        if worst is None
        else {
            "manifest_index": worst,
            "subset": records[worst]["subset"],
            "reading_length": records[worst]["cut_reading"],
            "node_count": results[worst][1],
        },
        "max_ms_bound": max_ms,
        "beta": cfg.beta,
        "alpha": cfg.alpha,
        "evalset_manifest_sha256": manifest_sha,
        "workers": workers,
        "cpu": cpu_name(),
        "runtime_seconds": round(time.perf_counter() - started, 2),
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / OUTPUT_FILE).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def _error(msg: str) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lattice_scorer.evaluation.firstseg_timing",
        description="Time the first-bunsetsu confidence of the Viterbi first segment on every eval-set row.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="default: configs/eval.yaml")
    parser.add_argument("--out-dir", type=Path, required=True, help=f"directory for {OUTPUT_FILE}")
    parser.add_argument("--mozc-dir", type=Path, default=DEFAULT_MOZC_DIR, help="default: data/mozc")
    parser.add_argument("--max-ms", type=float, default=DEFAULT_MAX_MS, help="per-row bound in ms (default 2000)")
    parser.add_argument("--workers", type=int, default=0, help="worker processes (0 = all CPUs)")
    args = parser.parse_args(argv)

    if not args.config.is_file():
        return _error(f"config file not found: {args.config}")
    if not math.isfinite(args.max_ms) or args.max_ms <= 0:
        return _error(f"--max-ms must be a positive number, got {args.max_ms}")
    if args.workers < 0:
        return _error(f"--workers must be non-negative, got {args.workers}")
    try:
        load_eval_config(args.config)
    except (ConfigError, ValueError) as exc:
        return _error(f"{args.config}: {exc}")
    missing = missing_mozc_files(args.mozc_dir)
    if missing:
        return _error(
            f"Mozc files missing in {args.mozc_dir}: {', '.join(missing)} (run `uv run python -m lattice_scorer.dict.fetch`)"
        )
    try:
        report = run(args.config, args.out_dir, args.mozc_dir, args.max_ms, args.workers)
    except ConfigError as exc:
        return _error(f"{args.config}: {exc}")
    except MissingInputError as exc:
        return _error(str(exc))
    except EvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    summary = {k: report[k] for k in ("rows", "max_ms", "p50_ms", "p95_ms", "p99_ms", "max_ms_bound", "runtime_seconds")}
    print(json.dumps(summary, ensure_ascii=False))
    print(f"wrote {Path(args.out_dir) / OUTPUT_FILE}", file=sys.stderr)
    if report["max_ms"] is not None and report["max_ms"] > args.max_ms:
        print(f"error: max_ms {report['max_ms']} exceeds --max-ms {args.max_ms}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
