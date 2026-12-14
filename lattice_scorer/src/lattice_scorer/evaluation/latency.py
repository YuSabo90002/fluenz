"""Per-keystroke latency of the neural scorer with onnxruntime on one CPU thread (spec §9, §10.1; INTENT SC1, E8).

A *timing* ONNX, not the formal M005 ``scorer.onnx``/``cand_encoder.onnx``
(INTENT Scope: out): the reading encoder plus the node MLP, with the
candidate vectors precomputed by ``LatticeScorer.candidate_vectors`` and
passed in as an input (the candidate encoder is context-free, spec
§10.1/§10.2). The graph takes ``tokens``/``token_mask`` ``[1, T]``,
``span_start``/``span_end`` ``[N]``, ``cand`` ``[N, C]`` and, only when
``config.h_last``, ``reading_last`` ``[1]``; it returns the raw node scores
``[N]`` of ``LatticeScorer.score_nodes`` (no feature concatenation is
duplicated here). It is exported on CPU in fp32 with
``torch.onnx.export(dynamo=True)`` and dynamic ``T`` and ``N``
(SYNTHESIS Settled "Latency").

``pick_cases`` takes, for each target reading length (10/20/40), the eval
item whose reading length is nearest (ties to the earliest in manifest
order). Items must be packed without gold (N2): the inputs are the item's
left context, reading and lattice only. ``measure_latency`` checks parity
of onnxruntime against the PyTorch wrapper on every case (max |diff| above
``PARITY_TOLERANCE`` raises ``LatencyError`` naming the case), then times
only the ONNX run: ``warmup`` untimed runs, then ``repeats`` runs timed with
``time.perf_counter``; p50/p95 are nearest-rank percentiles of the sorted
times. Lattice building, the DP and the candidate encoder are outside the
timing (spec §10.1). onnxruntime runs with ``intra_op_num_threads=1``,
``inter_op_num_threads=1`` and sequential execution. The ONNX file is
written only under the caller's ``work_dir`` (the git-ignored ``data/``).
This module runs in the evaluating process and never forks.
"""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from lattice_scorer.model import CostStats, LatticeScorer, ModelItem, Vocab, build_batch

LATENCY_LENGTHS: tuple[int, ...] = (10, 20, 40)
PARITY_TOLERANCE = 1e-4
INTRA_OP_NUM_THREADS = 1
LATENCY_KEYS: tuple[str, ...] = (
    "target_length",
    "reading_length",
    "num_nodes",
    "p50_ms",
    "p95_ms",
    "parity_max_abs_diff",
    "warmup",
    "repeats",
    "intra_op_num_threads",
)


class LatencyError(RuntimeError):
    """A bad latency case or an ONNX/PyTorch parity failure (the message names the case)."""


@dataclass(frozen=True, eq=False)
class LatencyCase:
    target_length: int
    manifest_index: int
    item: ModelItem


def pick_cases(items: Sequence[ModelItem], lengths: Sequence[int] = LATENCY_LENGTHS) -> list[LatencyCase]:
    """One case per target length: the item with the nearest ``len(item.reading)``, ties to the lowest index.

    ``items`` are in manifest order and packed without gold (N2).
    """
    items = list(items)
    if not items:
        raise LatencyError("no eval items to pick latency cases from")
    for index, item in enumerate(items):
        if item.packed.has_gold:
            raise LatencyError(f"item {index}: latency inputs must be packed without gold")
    cases = []
    for target in lengths:
        index = min(range(len(items)), key=lambda i: (abs(len(items[i].reading) - int(target)), i))
        cases.append(LatencyCase(target_length=int(target), manifest_index=index, item=items[index]))
    return cases


# --------------------------------------------------------------------------- timing graph


class TimingGraph(nn.Module):
    """Reading encoder + node MLP of one sample; ``cand`` is precomputed."""

    def __init__(self, model: LatticeScorer) -> None:
        super().__init__()
        self.model = model

    def scores(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        span_start: torch.Tensor,
        span_end: torch.Tensor,
        cand: torch.Tensor,
        reading_last: torch.Tensor,
    ) -> torch.Tensor:
        hidden = self.model.encoder(tokens, token_mask)
        node_sample = torch.zeros_like(span_start)
        return self.model.score_nodes(hidden, node_sample, span_start, span_end, reading_last, cand)

    def forward(
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        span_start: torch.Tensor,
        span_end: torch.Tensor,
        cand: torch.Tensor,
    ) -> torch.Tensor:
        return self.scores(tokens, token_mask, span_start, span_end, cand, torch.zeros_like(tokens[:, 0]))


class TimingGraphHLast(TimingGraph):
    """``TimingGraph`` with the extra ``reading_last`` ``[1]`` input of an ``h_last`` model."""

    def forward(  # type: ignore[override]
        self,
        tokens: torch.Tensor,
        token_mask: torch.Tensor,
        span_start: torch.Tensor,
        span_end: torch.Tensor,
        cand: torch.Tensor,
        reading_last: torch.Tensor,
    ) -> torch.Tensor:
        return self.scores(tokens, token_mask, span_start, span_end, cand, reading_last)


def timing_graph(model: LatticeScorer) -> TimingGraph:
    """A CPU fp32 eval-mode copy of ``model`` wrapped for export (the caller's model is untouched)."""
    cpu = copy.deepcopy(model).to(device="cpu", dtype=torch.float32).eval()
    graph = TimingGraphHLast(cpu) if cpu.config.h_last else TimingGraph(cpu)
    return graph.eval()


def input_names(h_last: bool) -> list[str]:
    names = ["tokens", "token_mask", "span_start", "span_end", "cand"]
    return names + ["reading_last"] if h_last else names


def case_inputs(
    graph: TimingGraph, item: ModelItem, vocab: Vocab, cost_stats: CostStats, ctx_max_len: int
) -> dict[str, torch.Tensor]:
    """The timing-graph inputs of one item (left context, reading, gold-free lattice only; N2)."""
    if item.packed.has_gold:
        raise LatencyError("latency inputs must be packed without gold")
    batch = build_batch([item], vocab, cost_stats, ctx_max_len)
    with torch.no_grad():
        cand = graph.model.candidate_vectors(batch).float()
    inputs = {
        "tokens": batch.tokens,
        "token_mask": batch.token_mask,
        "span_start": batch.span_start,
        "span_end": batch.span_end,
        "cand": cand.contiguous(),
    }
    if graph.model.config.h_last:
        inputs["reading_last"] = batch.reading_last
    return inputs


def export_onnx(graph: TimingGraph, example: dict[str, torch.Tensor], path: Path) -> Path:
    """Export ``graph`` with dynamo and dynamic ``T``/``N`` to ``path``."""
    h_last = graph.model.config.h_last
    t_dim = torch.export.Dim("T", min=2, max=graph.model.encoder.num_positions)
    n_dim = torch.export.Dim("N", min=2)
    dynamic_shapes: dict[str, Any] = {
        "tokens": {1: t_dim},
        "token_mask": {1: t_dim},
        "span_start": {0: n_dim},
        "span_end": {0: n_dim},
        "cand": {0: n_dim},
    }
    if h_last:
        dynamic_shapes["reading_last"] = None
    args = tuple(example[name] for name in input_names(h_last))
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        program = torch.onnx.export(
            graph,
            args,
            dynamo=True,
            input_names=input_names(h_last),
            output_names=["node_scores"],
            dynamic_shapes=dynamic_shapes,
            external_data=False,
            verbose=False,
        )
        program.save(str(path))
    except Exception as exc:  # noqa: BLE001 - surface any exporter failure as a latency error
        raise LatencyError(f"timing ONNX export failed: {type(exc).__name__}: {exc}") from exc
    return path


def ort_session(path: Path) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = INTRA_OP_NUM_THREADS
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def torch_reference(graph: TimingGraph, inputs: dict[str, torch.Tensor]) -> np.ndarray:
    """The PyTorch wrapper output on the same inputs (eval mode, CPU, fp32)."""
    with torch.no_grad():
        return graph(*inputs.values()).float().numpy()


def ort_feed(inputs: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    return {name: tensor.numpy() for name, tensor in inputs.items()}


def nearest_rank(sorted_values: Sequence[float], percent: float) -> float:
    """Nearest-rank percentile of already sorted values."""
    if not sorted_values:
        raise LatencyError("no timed runs")
    rank = max(1, math.ceil(percent / 100.0 * len(sorted_values)))
    return float(sorted_values[rank - 1])


def check_parity(session: Any, graph: TimingGraph, inputs: dict[str, torch.Tensor], label: str) -> float:
    """Max |ORT - PyTorch| over the node scores; ``LatencyError`` naming ``label`` above ``PARITY_TOLERANCE``."""
    expected = torch_reference(graph, inputs)
    (got,) = session.run(["node_scores"], ort_feed(inputs))
    if got.shape != expected.shape:
        raise LatencyError(f"{label}: ONNX output shape {got.shape} != PyTorch {expected.shape}")
    diff = float(np.max(np.abs(got.astype(np.float64) - expected.astype(np.float64)))) if expected.size else 0.0
    if not diff <= PARITY_TOLERANCE:
        raise LatencyError(f"{label}: ONNX/PyTorch parity {diff:.3g} exceeds {PARITY_TOLERANCE:g}")
    return diff


def time_runs(session: Any, feed: dict[str, np.ndarray], warmup: int, repeats: int) -> list[float]:
    """``warmup`` untimed runs, then ``repeats`` runs timed in milliseconds (ONNX run only)."""
    for _ in range(warmup):
        session.run(["node_scores"], feed)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        session.run(["node_scores"], feed)
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def onnx_file_name(model: LatticeScorer) -> str:
    suffix = "-h_last" if model.config.h_last else ""
    return f"timing-{model.config.direction}{suffix}.onnx"


def measure_latency(
    loaded: Any, cases: Sequence[LatencyCase], warmup: int, repeats: int, work_dir: Path
) -> list[dict[str, Any]]:
    """p50/p95 onnxruntime latency (ms) of the timing ONNX per case, with the case's parity.

    ``loaded`` is a ``lattice_scorer.training.LoadedModel``. One dict per
    case with keys ``LATENCY_KEYS`` in order; ``LatencyError`` when parity
    exceeds ``PARITY_TOLERANCE``.
    """
    cases = list(cases)
    if not cases:
        raise LatencyError("no latency cases")
    if warmup < 0 or repeats < 1:
        raise LatencyError(f"need warmup >= 0 and repeats >= 1, got warmup={warmup} repeats={repeats}")
    graph = timing_graph(loaded.model)
    ctx_max_len = loaded.model_config.ctx_max_len
    inputs = [case_inputs(graph, case.item, loaded.vocab, loaded.cost_stats, ctx_max_len) for case in cases]
    path = export_onnx(graph, inputs[0], Path(work_dir) / onnx_file_name(graph.model))
    session = ort_session(path)
    rows = []
    for case, case_in in zip(cases, inputs):
        label = f"L{case.target_length} (manifest index {case.manifest_index})"
        diff = check_parity(session, graph, case_in, label)
        times = sorted(time_runs(session, ort_feed(case_in), warmup, repeats))
        rows.append(
            {
                "target_length": case.target_length,
                "reading_length": len(case.item.reading),
                "num_nodes": case.item.packed.num_nodes,
                "p50_ms": nearest_rank(times, 50),
                "p95_ms": nearest_rank(times, 95),
                "parity_max_abs_diff": diff,
                "warmup": warmup,
                "repeats": repeats,
                "intra_op_num_threads": INTRA_OP_NUM_THREADS,
            }
        )
    return rows
