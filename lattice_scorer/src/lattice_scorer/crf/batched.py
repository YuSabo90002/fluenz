"""Batched fp32 torch lattice CRF forward (spec §7.4, §8.1).

Log-space forward batched by (batch, end position) with ``-inf`` masking, in
fp32 (SYNTHESIS Settled "CRF loss", "Training numerics"). Packing builds CPU
tensors; ``LatticeBatch.to(device)`` / ``DagBatch.to(device)`` move every index
tensor, and the forward allocates its work tensors on the device of the score
tensors, so the DP runs on whichever device holds the batch and the scores.
``lattice_scorer.crf.packed`` builds the same batches from stored per-sample
arrays without ``Lattice`` objects. The exact
float64 oracle is ``lattice_scorer.crf.reference``; this module must agree
with it. The API is internal to M002 and is what M003 training consumes.

Packing (Python, once per batch, outside the DP):

- ``pack_lattices(lattices) -> LatticeBatch`` flattens the lattices into one
  global node numbering (sample ``i`` owns nodes ``node_offsets[i] ..
  node_offsets[i + 1] - 1`` in ``Lattice.nodes`` order) and one global edge
  list ``(edge_src[e], edge_dst[e])``: for every sample and every reading
  position ``p`` the pairs ``ending_at(p) × starting_at(p)``.
- ``pack_gold(batch, golds) -> DagBatch`` builds the gold numerator graph from
  ``GoldDag.state_edges`` only (states ``(node index, output position after
  that node)``), never from the node-level ``GoldDag.edges`` projection, which
  over-admits paths. Every state edge reuses the score of its lattice edge, so
  the numerator and the partition share one ``edge_scores`` tensor.

Scores (fp32 tensors, gradients flow through both):

- ``node_scores``: shape ``[batch.num_nodes]``, global node order.
- ``edge_scores``: shape ``[batch.num_edges]``, global edge order.
- ``neural_free_batch_scores(batch, connection, beta, alpha)`` gives
  ``-beta * cost`` per node and ``-alpha * connection.matrix[rid_prev,
  lid_next]`` per edge (one gather from the dense int32 matrix), the same
  values as ``lattice_scorer.crf.scores.neural_free_scores``.
- ``scores_to_tensors(batch, scores)`` converts per-lattice ``LatticeScores``
  (tests and the reference path; Python loop over edges).

Forward (``batched_log_partition``, ``batched_gold_log_partition``,
``crf_loss``): ``alpha[v]`` is the log-sum of BOS→v prefix scores including
``node[v]``. Sources (BOS, or the gold source state) start at their node
score, every other vertex at ``-inf``. The DP runs one step per end position
``p`` = 0 .. max reading length: all edges whose predecessor ends at ``p``,
across every sample at once, are combined with a grouped logsumexp (scatter
``amax`` + ``index_add``) into the vertices starting at ``p``. There is no
per-sample Python loop inside the DP; the step count is the longest reading
length plus one, independent of the batch size. The result per sample is the
logsumexp over its sink vertices (EOS, or the gold sink state).

Masking: a group whose inputs are all ``-inf`` yields ``-inf`` (not NaN), and
the masked branch is selected by ``torch.where`` so gradients stay finite
(zero) through unreachable vertices; a lattice with no BOS→EOS path has log
partition ``-inf``. ``crf_loss = log_partition - gold_log_partition`` is the
per-sample negative log-likelihood, differentiable w.r.t. node and edge
scores.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from lattice_scorer.crf.scores import LatticeScores
from lattice_scorer.dict.loader import ConnectionMatrix
from lattice_scorer.lattice.gold import GoldDag
from lattice_scorer.lattice.node import Lattice

DTYPE = torch.float32
NEG_INF = float("-inf")


@dataclass(frozen=True)
class DagStep:
    """Edges whose predecessor ends at ``position``, grouped by destination vertex.

    ``src[k]`` → ``targets[inverse[k]]`` uses edge score ``edge_scores[edge[k]]``.
    """

    position: int
    src: torch.Tensor
    edge: torch.Tensor
    targets: torch.Tensor
    inverse: torch.Tensor

    def to(self, device: torch.device | str) -> DagStep:
        return DagStep(
            position=self.position,
            src=self.src.to(device),
            edge=self.edge.to(device),
            targets=self.targets.to(device),
            inverse=self.inverse.to(device),
        )


@dataclass(frozen=True)
class DagBatch:
    """A batch of DAGs whose vertices score global lattice nodes.

    ``vertex_node[v]`` is the global node index whose score vertex ``v``
    carries; ``sources`` start at that score; ``sinks``/``sink_sample`` are
    combined per sample by logsumexp into the result of shape ``[batch_size]``.
    """

    batch_size: int
    num_vertices: int
    vertex_node: torch.Tensor
    sources: torch.Tensor
    sinks: torch.Tensor
    sink_sample: torch.Tensor
    steps: tuple[DagStep, ...]

    def to(self, device: torch.device | str) -> DagBatch:
        """A copy with every index tensor on ``device``."""
        return DagBatch(
            batch_size=self.batch_size,
            num_vertices=self.num_vertices,
            vertex_node=self.vertex_node.to(device),
            sources=self.sources.to(device),
            sinks=self.sinks.to(device),
            sink_sample=self.sink_sample.to(device),
            steps=tuple(step.to(device) for step in self.steps),
        )


@dataclass(frozen=True)
class LatticeBatch:
    """Flattened lattices; see the module docstring for the numbering.

    ``lattices`` holds the source ``Lattice`` objects when built by
    ``pack_lattices``; ``lattice_scorer.crf.packed.collate`` builds batches
    from arrays and leaves it empty (``batch_size`` comes from ``graph``).
    """

    lattices: tuple[Lattice, ...]
    node_offsets: tuple[int, ...]
    num_nodes: int
    num_edges: int
    edge_src: torch.Tensor
    edge_dst: torch.Tensor
    graph: DagBatch

    @property
    def batch_size(self) -> int:
        return self.graph.batch_size

    def to(self, device: torch.device | str) -> LatticeBatch:
        """A copy with every index tensor (edges and DP graph) on ``device``."""
        return LatticeBatch(
            lattices=self.lattices,
            node_offsets=self.node_offsets,
            num_nodes=self.num_nodes,
            num_edges=self.num_edges,
            edge_src=self.edge_src.to(device),
            edge_dst=self.edge_dst.to(device),
            graph=self.graph.to(device),
        )


def _build_dag(
    batch_size: int,
    vertex_node: np.ndarray,
    sources: np.ndarray,
    sinks: np.ndarray,
    sink_sample: np.ndarray,
    e_src: np.ndarray,
    e_dst: np.ndarray,
    e_pos: np.ndarray,
    e_id: np.ndarray,
) -> DagBatch:
    order = np.argsort(e_pos, kind="stable")
    e_src, e_dst, e_pos, e_id = e_src[order], e_dst[order], e_pos[order], e_id[order]
    steps = []
    if len(e_pos):
        positions, starts = np.unique(e_pos, return_index=True)
        bounds = list(starts) + [len(e_pos)]
        for k, p in enumerate(positions):
            lo, hi = bounds[k], bounds[k + 1]
            targets, inverse = np.unique(e_dst[lo:hi], return_inverse=True)
            steps.append(
                DagStep(
                    position=int(p),
                    src=torch.from_numpy(np.ascontiguousarray(e_src[lo:hi])),
                    edge=torch.from_numpy(np.ascontiguousarray(e_id[lo:hi])),
                    targets=torch.from_numpy(targets),
                    inverse=torch.from_numpy(inverse.reshape(-1).astype(np.int64)),
                )
            )
    return DagBatch(
        batch_size=batch_size,
        num_vertices=int(len(vertex_node)),
        vertex_node=torch.from_numpy(vertex_node.astype(np.int64)),
        sources=torch.from_numpy(sources.astype(np.int64)),
        sinks=torch.from_numpy(sinks.astype(np.int64)),
        sink_sample=torch.from_numpy(sink_sample.astype(np.int64)),
        steps=tuple(steps),
    )


def pack_lattices(lattices: Sequence[Lattice]) -> LatticeBatch:
    """Flatten ``lattices`` into one node/edge numbering and per-end-position DP steps."""
    lattices = tuple(lattices)
    offsets = [0]
    src_parts, dst_parts, pos_parts = [], [], []
    for lat in lattices:
        off = offsets[-1]
        for p in range(len(lat.reading) + 1):
            ends = lat.ending_at(p)
            starts = lat.starting_at(p)
            if not ends or not starts:
                continue
            a = np.asarray(ends, dtype=np.int64) + off
            b = np.asarray(starts, dtype=np.int64) + off
            src_parts.append(np.repeat(a, len(b)))
            dst_parts.append(np.tile(b, len(a)))
            pos_parts.append(np.full(len(a) * len(b), p, dtype=np.int64))
        offsets.append(off + len(lat.nodes))
    empty = np.zeros(0, dtype=np.int64)
    e_src = np.concatenate(src_parts) if src_parts else empty
    e_dst = np.concatenate(dst_parts) if dst_parts else empty
    e_pos = np.concatenate(pos_parts) if pos_parts else empty
    num_nodes = offsets[-1]
    bos = np.asarray(offsets[:-1], dtype=np.int64)
    eos = np.asarray(offsets[1:], dtype=np.int64) - 1
    graph = _build_dag(
        len(lattices),
        np.arange(num_nodes, dtype=np.int64),
        bos,
        eos,
        np.arange(len(lattices), dtype=np.int64),
        e_src,
        e_dst,
        e_pos,
        np.arange(len(e_src), dtype=np.int64),
    )
    return LatticeBatch(
        lattices=lattices,
        node_offsets=tuple(offsets),
        num_nodes=num_nodes,
        num_edges=int(len(e_src)),
        edge_src=torch.from_numpy(e_src),
        edge_dst=torch.from_numpy(e_dst),
        graph=graph,
    )


def pack_gold(batch: LatticeBatch, golds: Sequence[GoldDag]) -> DagBatch:
    """Gold numerator graph over ``GoldDag.state_edges``; ``ValueError`` when a gold lacks them."""
    golds = list(golds)
    if len(golds) != batch.batch_size:
        raise ValueError(f"expected {batch.batch_size} golds, got {len(golds)}")
    edge_index = {
        (s, d): k for k, (s, d) in enumerate(zip(batch.edge_src.tolist(), batch.edge_dst.tolist()))
    }
    vertex_node: list[int] = []
    sources: list[int] = []
    sinks: list[int] = []
    sink_sample: list[int] = []
    e_src: list[int] = []
    e_dst: list[int] = []
    e_pos: list[int] = []
    e_id: list[int] = []
    for i, (lat, gold) in enumerate(zip(batch.lattices, golds)):
        if gold is None or gold.state_edges is None:
            raise ValueError(f"sample {i}: GoldDag has no state_edges; build it with gold_paths")
        off = batch.node_offsets[i]
        vid: dict[tuple[int, int], int] = {}
        has_pred: set[tuple[int, int]] = set()
        has_succ: set[tuple[int, int]] = set()
        for a, b in sorted(gold.state_edges):
            for s in (a, b):
                if s not in vid:
                    vid[s] = len(vertex_node)
                    vertex_node.append(off + s[0])
            has_succ.add(a)
            has_pred.add(b)
            key = (off + a[0], off + b[0])
            if key not in edge_index:
                raise ValueError(f"sample {i}: state edge {a}->{b} is not a lattice edge")
            e_src.append(vid[a])
            e_dst.append(vid[b])
            e_pos.append(lat.nodes[a[0]].end)
            e_id.append(edge_index[key])
        for s, v in vid.items():
            if s not in has_pred:
                sources.append(v)
            if s not in has_succ:
                sinks.append(v)
                sink_sample.append(i)
    as_np = lambda xs: np.asarray(xs, dtype=np.int64)  # noqa: E731
    return _build_dag(
        batch.batch_size,
        as_np(vertex_node),
        as_np(sources),
        as_np(sinks),
        as_np(sink_sample),
        as_np(e_src),
        as_np(e_dst),
        as_np(e_pos),
        as_np(e_id),
    )


# ---------------------------------------------------------------------------
# Scores


def neural_free_batch_scores(
    batch: LatticeBatch, connection: ConnectionMatrix, beta: float, alpha: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 ``(node_scores, edge_scores)``: ``-beta * cost`` and ``-alpha * conn[rid_prev, lid_next]``."""
    cost = np.fromiter((n.cost for lat in batch.lattices for n in lat.nodes), dtype=np.float64, count=batch.num_nodes)
    lid = np.fromiter((n.lid for lat in batch.lattices for n in lat.nodes), dtype=np.int64, count=batch.num_nodes)
    rid = np.fromiter((n.rid for lat in batch.lattices for n in lat.nodes), dtype=np.int64, count=batch.num_nodes)
    src = batch.edge_src.numpy()
    dst = batch.edge_dst.numpy()
    conn = connection.matrix[rid[src], lid[dst]].astype(np.float64)
    node = torch.from_numpy(-beta * cost).to(DTYPE)
    edge = torch.from_numpy(-alpha * conn).to(DTYPE)
    return node, edge


def scores_to_tensors(batch: LatticeBatch, scores: Sequence[LatticeScores]) -> tuple[torch.Tensor, torch.Tensor]:
    """fp32 ``(node_scores, edge_scores)`` from one ``LatticeScores`` per lattice."""
    scores = list(scores)
    if len(scores) != batch.batch_size:
        raise ValueError(f"expected {batch.batch_size} scores, got {len(scores)}")
    node: list[float] = []
    for sc in scores:
        node.extend(sc.node)
    offsets = batch.node_offsets
    sample = np.searchsorted(np.asarray(offsets[1:]), batch.edge_src.numpy(), side="right")
    edge = [
        scores[s].edge(a - offsets[s], b - offsets[s])
        for s, a, b in zip(sample.tolist(), batch.edge_src.tolist(), batch.edge_dst.tolist())
    ]
    return torch.tensor(node, dtype=DTYPE), torch.tensor(edge, dtype=DTYPE)


# ---------------------------------------------------------------------------
# Forward


def _grouped_logsumexp(values: torch.Tensor, inverse: torch.Tensor, size: int) -> torch.Tensor:
    """``out[g] = logsumexp(values[inverse == g])``; ``-inf`` (never NaN) for empty or all ``-inf`` groups."""
    peak = torch.full((size,), NEG_INF, dtype=values.dtype, device=values.device).scatter_reduce(
        0, inverse, values.detach(), reduce="amax", include_self=True
    )
    peak = torch.where(torch.isfinite(peak), peak, torch.zeros_like(peak))
    total = torch.zeros(size, dtype=values.dtype, device=values.device).index_add(0, inverse, torch.exp(values - peak[inverse]))
    positive = total > 0
    safe = torch.where(positive, total, torch.ones_like(total))
    return torch.where(positive, torch.log(safe) + peak, torch.full_like(total, NEG_INF))


def _check_scores(batch: LatticeBatch, node_scores: torch.Tensor, edge_scores: torch.Tensor) -> None:
    if node_scores.dtype != DTYPE or edge_scores.dtype != DTYPE:
        raise TypeError(f"scores must be {DTYPE}, got {node_scores.dtype} and {edge_scores.dtype}")
    if tuple(node_scores.shape) != (batch.num_nodes,):
        raise ValueError(f"node_scores shape {tuple(node_scores.shape)} != ({batch.num_nodes},)")
    if tuple(edge_scores.shape) != (batch.num_edges,):
        raise ValueError(f"edge_scores shape {tuple(edge_scores.shape)} != ({batch.num_edges},)")


def dag_forward(graph: DagBatch, node_scores: torch.Tensor, edge_scores: torch.Tensor) -> torch.Tensor:
    """Per-sample logsumexp of source→sink walk scores over ``graph``; shape ``[batch_size]``."""
    vscore = node_scores[graph.vertex_node]
    alpha = torch.full((graph.num_vertices,), NEG_INF, dtype=node_scores.dtype, device=node_scores.device)
    alpha = alpha.index_put((graph.sources,), vscore[graph.sources])
    for step in graph.steps:
        values = alpha[step.src] + edge_scores[step.edge]
        lse = _grouped_logsumexp(values, step.inverse, len(step.targets))
        alpha = alpha.index_put((step.targets,), vscore[step.targets] + lse)
    return _grouped_logsumexp(alpha[graph.sinks], graph.sink_sample, graph.batch_size)


def batched_log_partition(batch: LatticeBatch, node_scores: torch.Tensor, edge_scores: torch.Tensor) -> torch.Tensor:
    """fp32 log partition of every lattice, shape ``[batch_size]`` (``-inf`` when no path)."""
    _check_scores(batch, node_scores, edge_scores)
    return dag_forward(batch.graph, node_scores, edge_scores)


def batched_gold_log_partition(
    batch: LatticeBatch, gold: DagBatch, node_scores: torch.Tensor, edge_scores: torch.Tensor
) -> torch.Tensor:
    """fp32 log-sum of exactly the gold paths (``pack_gold`` over ``state_edges``), shape ``[batch_size]``."""
    _check_scores(batch, node_scores, edge_scores)
    return dag_forward(gold, node_scores, edge_scores)


def crf_loss(batch: LatticeBatch, gold: DagBatch, node_scores: torch.Tensor, edge_scores: torch.Tensor) -> torch.Tensor:
    """Per-sample CRF negative log-likelihood ``log_partition - gold_log_partition``, shape ``[batch_size]``."""
    return batched_log_partition(batch, node_scores, edge_scores) - batched_gold_log_partition(
        batch, gold, node_scores, edge_scores
    )
