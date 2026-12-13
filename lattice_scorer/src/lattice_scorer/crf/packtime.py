"""Packing vs CRF timing on real Mozc lattices (M002 report decision point 3).

Usage (from the ``lattice_scorer`` directory)::

    uv run python -m lattice_scorer.crf.packtime --out-dir DIR [--mozc-dir data/mozc] [--threads 8]

Builds one real lattice per fixed hiragana reading of
``lattice_scorer.crf.timing.READINGS`` (lengths 10, 20, 40, 60; no dataset
text) with ``timing.load_resources`` / ``timing.build_reading_lattice``. The
gold output is the surface of the lattice's Viterbi path under neural-free
scores with the M002 scale of ``configs/eval.yaml`` (``scale.beta`` /
``scale.alpha``), and ``gold_paths`` gives its gold DAG. A batch is
``BATCH_SIZE`` copies of that lattice. Per reading length and device, median
milliseconds of:

- ``pack_ms``: ``pack_lattices`` + ``pack_gold`` of the batch (the M002 path,
  rebuilt every step without stored arrays);
- ``pack_sample_ms``: ``pack_sample`` of one sample (paid once at shard build);
- ``collate_ms``: ``collate`` of the batch's stored samples (CPU);
  ``collate_speedup`` = ``pack_ms / collate_ms``;
- ``crf_forward_ms`` / ``crf_backward_ms``: ``crf_loss`` over the collated
  batch on the device (scores ``-beta * cost`` and ``-alpha *
  edge_conn_cost``) and ``loss.sum().backward()``;
- ``bytes_raw``: total ``nbytes`` of ``to_arrays()`` of one sample;
  ``bytes_npz``: size of ``numpy.savez_compressed`` of those arrays.

``max_rel_loss_diff`` compares the collated loss with the ``pack_lattices`` +
``pack_gold`` loss on the same scores. Runs on CPU and, when
``torch.cuda.is_available()``, also on the GPU (``cuda`` rows: the collated
batch is moved with ``.to`` once, outside the timing). The intra-op thread
count is set explicitly (``--threads``, default 8) and recorded with the host
load average. Writes ``packtime.json`` and ``packtime.md`` into DIR only.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from lattice_scorer.crf import reference, timing
from lattice_scorer.crf.batched import crf_loss, neural_free_batch_scores, pack_gold, pack_lattices
from lattice_scorer.crf.packed import collate, pack_sample
from lattice_scorer.crf.scores import neural_free_scores
from lattice_scorer.dict.fetch import MOZC_COMMIT
from lattice_scorer.lattice import gold_paths

EVAL_CONFIG_PATH = timing.PROJECT_DIR / "configs" / "eval.yaml"
BATCH_SIZE = 32
DEFAULT_THREADS = 8
PACK_REPEATS = 5
SAMPLE_REPEATS = 5
COLLATE_REPEATS = 10
CRF_REPEATS = 10

TABLE_HEADER = (
    "| device | reading_length | nodes | edges | batch_size | pack_ms | pack_sample_ms | collate_ms "
    "| collate_speedup | crf_forward_ms | crf_backward_ms | bytes_raw | bytes_npz | max_rel_loss_diff |"
)
COLUMNS = (
    "device",
    "reading_length",
    "nodes",
    "edges",
    "batch_size",
    "pack_ms",
    "pack_sample_ms",
    "collate_ms",
    "collate_speedup",
    "crf_forward_ms",
    "crf_backward_ms",
    "bytes_raw",
    "bytes_npz",
    "max_rel_loss_diff",
)
METADATA_KEYS = ("torch_version", "threads", "devices", "cpu_count", "loadavg_before", "loadavg_after", "mozc_commit", "beta", "alpha")


def load_scale(path: Path = EVAL_CONFIG_PATH) -> tuple[float, float]:
    with Path(path).open(encoding="utf-8") as fh:
        scale = yaml.safe_load(fh)["scale"]
    return float(scale["beta"]), float(scale["alpha"])


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _median_ms(fn: Callable[[], Any], repeats: int, device: torch.device | None = None) -> float:
    fn()  # warm-up
    times = []
    for _ in range(repeats):
        if device is not None:
            _sync(device)
        t0 = time.perf_counter()
        fn()
        if device is not None:
            _sync(device)
        times.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(times)


def _npz_bytes(arrays: dict[str, np.ndarray]) -> int:
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return len(buf.getvalue())


def time_reading(lattice, mozc, beta: float, alpha: float, devices: list[torch.device]) -> list[dict[str, Any]]:
    scores = neural_free_scores(lattice, mozc.connection, beta=beta, alpha=alpha)
    path = reference.viterbi(lattice, scores)
    output = "".join(lattice.nodes[i].surface for i in path)
    gold = gold_paths(lattice, output)
    if gold is None:
        raise AssertionError(f"Viterbi surface {output!r} has no gold path")
    lattices = [lattice] * BATCH_SIZE
    golds = [gold] * BATCH_SIZE

    def pack():
        batch = pack_lattices(lattices)
        return batch, pack_gold(batch, golds)

    pack_ms = _median_ms(pack, PACK_REPEATS)
    pack_sample_ms = _median_ms(lambda: pack_sample(lattice, mozc.connection, gold), SAMPLE_REPEATS)
    sample = pack_sample(lattice, mozc.connection, gold)
    samples = [sample] * BATCH_SIZE
    collate_ms = _median_ms(lambda: collate(samples), COLLATE_REPEATS)
    arrays = sample.to_arrays()
    bytes_raw = int(sum(a.nbytes for a in arrays.values()))
    bytes_npz = _npz_bytes(arrays)

    ref_batch, ref_gold = pack()
    packed = collate(samples)
    node_cpu = torch.from_numpy(-beta * np.concatenate([sample.node_cost] * BATCH_SIZE).astype(np.float64)).float()
    edge_cpu = (-alpha * packed.edge_conn_cost.double()).float()
    ref_node, ref_edge = neural_free_batch_scores(ref_batch, mozc.connection, beta, alpha)
    with torch.no_grad():
        ref_loss = crf_loss(ref_batch, ref_gold, ref_node, ref_edge)

    rows = []
    for device in devices:
        batch = packed.to(device)
        node0 = node_cpu.to(device)
        edge0 = edge_cpu.to(device)

        def forward():
            n = node0.clone().requires_grad_(True)
            e = edge0.clone().requires_grad_(True)
            return crf_loss(batch.lattice, batch.gold, n, e)

        fwd_ms = _median_ms(forward, CRF_REPEATS, device)
        bwd_times = []
        for _ in range(CRF_REPEATS + 1):
            loss = forward()
            _sync(device)
            t0 = time.perf_counter()
            loss.sum().backward()
            _sync(device)
            bwd_times.append((time.perf_counter() - t0) * 1000.0)
        loss = forward().detach().cpu().double()
        rel = float(((loss - ref_loss.double()).abs() / ref_loss.double().abs().clamp_min(1e-12)).max())
        rows.append(
            {
                "device": device.type,
                "reading_length": len(lattice.reading),
                "nodes": len(lattice.nodes),
                "edges": sample.num_edges,
                "batch_size": BATCH_SIZE,
                "pack_ms": pack_ms,
                "pack_sample_ms": pack_sample_ms,
                "collate_ms": collate_ms,
                "collate_speedup": pack_ms / collate_ms,
                "crf_forward_ms": fwd_ms,
                "crf_backward_ms": statistics.median(bwd_times[1:]),
                "bytes_raw": bytes_raw,
                "bytes_npz": bytes_npz,
                "max_rel_loss_diff": rel,
            }
        )
    return rows


def run(mozc_dir: Path, threads: int) -> dict[str, Any]:
    torch.set_num_threads(threads)
    load_before = os.getloadavg()
    beta, alpha = load_scale()
    normalizer, mozc, config = timing.load_resources(mozc_dir)
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    rows: list[dict[str, Any]] = []
    for length in sorted(timing.READINGS):
        reading = timing.READINGS[length]
        lattice = timing.build_reading_lattice(reading, normalizer, mozc, config)
        rows.extend(time_reading(lattice, mozc, beta, alpha, devices))
        print(f"timed reading length {length}", file=sys.stderr)
    rows.sort(key=lambda r: (r["device"] != "cpu", r["device"], r["reading_length"]))
    metadata = {
        "torch_version": torch.__version__,
        "threads": torch.get_num_threads(),
        "devices": ",".join(d.type if d.type == "cpu" else torch.cuda.get_device_name(d) for d in devices),
        "cpu_count": os.cpu_count(),
        "loadavg_before": " ".join(f"{x:.2f}" for x in load_before),
        "loadavg_after": " ".join(f"{x:.2f}" for x in os.getloadavg()),
        "mozc_commit": MOZC_COMMIT,
        "beta": beta,
        "alpha": alpha,
    }
    return {"rows": rows, "metadata": metadata}


def _cell(key: str, value: Any) -> str:
    if key == "max_rel_loss_diff":
        return f"{value:.3e}"
    if key.endswith("_ms"):
        return f"{value:.3f}"
    if key == "collate_speedup":
        return f"{value:.1f}"
    return str(value)


def render_markdown(result: dict[str, Any]) -> str:
    lines = [TABLE_HEADER, "|" + "|".join("---" for _ in COLUMNS) + "|"]
    for row in result["rows"]:
        lines.append("| " + " | ".join(_cell(k, row[k]) for k in COLUMNS) + " |")
    lines.append("")
    lines.extend(f"- {k}: {result['metadata'][k]}" for k in METADATA_KEYS)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Time pack_lattices+pack_gold vs pack_sample/collate and the CRF loss.")
    parser.add_argument("--mozc-dir", type=Path, default=timing.DEFAULT_MOZC_DIR)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=DEFAULT_THREADS)
    args = parser.parse_args(argv)
    if not (args.mozc_dir / "id.def").is_file():
        print(f"error: Mozc dictionary not found in {args.mozc_dir}; run python -m lattice_scorer.dict.fetch", file=sys.stderr)
        return 2
    if args.threads < 1:
        print("error: --threads must be at least 1", file=sys.stderr)
        return 2
    result = run(args.mozc_dir, args.threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "packtime.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "packtime.md").write_text(render_markdown(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
