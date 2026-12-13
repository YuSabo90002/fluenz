"""Per-sample packed lattices and a vectorized collate (SYNTHESIS Settled "Training data").

``pack_sample`` is the one-time per-sample cost, paid when a shard is built;
``collate`` turns stored samples into the same ``LatticeBatch`` / ``DagBatch``
that ``pack_lattices`` / ``pack_gold`` build from ``Lattice`` objects, with
NumPy over the stored arrays only (offsets added per sample, concatenation,
grouping by position) and no Python loop over edges or gold state edges.

Per-sample layout (``PackedLattice``, all in ``Lattice.nodes`` order, BOS at
index 0 and EOS last, ``N`` nodes, ``E`` lattice edges):

- ``node_start``, ``node_end``, ``node_lid``, ``node_rid``, ``node_cost``:
  int32 ``[N]``; ``node_is_unk``: int8 ``[N]``.
- ``surface_codepoints`` (int32) and ``surface_offsets`` (int32 ``[N+1]``):
  node ``i``'s surface is ``surface_codepoints[surface_offsets[i]:
  surface_offsets[i + 1]]``.
- Lattice edges are not stored as index arrays: their order is the one of
  ``pack_lattices`` (for each reading position ``p``, ``ending_at(p) ×
  starting_at(p)``, source-major, both in node index order), which is a
  function of ``node_start``/``node_end`` alone, and ``collate`` rebuilds them
  with vectorized ``repeat``/index arithmetic. Storing ``E`` pairs would
  triple the bytes per sample. ``edge_conn_cost`` (float32 ``[E]``) is
  ``connection.cost(rid[src], lid[dst])`` per local edge in that order; its
  length is checked against the rebuilt edge count.
- Gold (only when ``has_gold``): the numerator graph of ``pack_gold`` for this
  sample, with local indices. Vertices are the states ``(node, output
  position)`` numbered in first-appearance order over ``sorted(state_edges)``
  exactly as ``pack_gold`` numbers them: ``gold_vertex_node`` (int32 ``[V]``,
  local node index), ``gold_sources`` / ``gold_sinks`` (int32, local vertex
  indices), and per state edge in sorted order ``gold_edge_src`` /
  ``gold_edge_dst`` (int32, local vertex indices) and ``gold_edge_id`` (int32,
  local lattice edge index, so ``collate`` never needs an edge lookup).

``collate`` returns CPU tensors whose global node order is sample by sample
and whose edge order, DP steps, and gold graph equal those of
``pack_lattices`` + ``pack_gold`` on the same lattices, so ``crf_loss`` gives
the same values for the same fp32 scores.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields

import numpy as np
import torch

from lattice_scorer.crf.batched import DagBatch, DagStep, LatticeBatch, _build_dag
from lattice_scorer.dict.loader import ConnectionMatrix
from lattice_scorer.lattice.gold import GoldDag
from lattice_scorer.lattice.node import Lattice

_NODE_INT32 = ("node_start", "node_end", "node_lid", "node_rid", "node_cost")
_GOLD_FIELDS = ("gold_vertex_node", "gold_sources", "gold_sinks", "gold_edge_src", "gold_edge_dst", "gold_edge_id")
_DTYPES: dict[str, np.dtype] = {
    **{k: np.dtype(np.int32) for k in _NODE_INT32},
    "node_is_unk": np.dtype(np.int8),
    "surface_codepoints": np.dtype(np.int32),
    "surface_offsets": np.dtype(np.int32),
    "edge_conn_cost": np.dtype(np.float32),
    **{k: np.dtype(np.int32) for k in _GOLD_FIELDS},
}


@dataclass(frozen=True, eq=False)
class PackedLattice:
    """One lattice (and optionally its gold graph) as NumPy arrays; see the module docstring."""

    reading_length: int
    node_start: np.ndarray
    node_end: np.ndarray
    node_lid: np.ndarray
    node_rid: np.ndarray
    node_cost: np.ndarray
    node_is_unk: np.ndarray
    surface_codepoints: np.ndarray
    surface_offsets: np.ndarray
    edge_conn_cost: np.ndarray
    has_gold: bool
    gold_vertex_node: np.ndarray | None = None
    gold_sources: np.ndarray | None = None
    gold_sinks: np.ndarray | None = None
    gold_edge_src: np.ndarray | None = None
    gold_edge_dst: np.ndarray | None = None
    gold_edge_id: np.ndarray | None = None

    @property
    def num_nodes(self) -> int:
        return int(len(self.node_start))

    @property
    def num_edges(self) -> int:
        return int(len(self.edge_conn_cost))

    def surface(self, i: int) -> str:
        lo, hi = int(self.surface_offsets[i]), int(self.surface_offsets[i + 1])
        return "".join(map(chr, self.surface_codepoints[lo:hi].tolist()))

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Every stored field as a NumPy array (scalars as 0-d arrays); gold keys only when ``has_gold``."""
        out: dict[str, np.ndarray] = {
            "reading_length": np.asarray(self.reading_length, dtype=np.int32),
            "has_gold": np.asarray(self.has_gold, dtype=np.bool_),
        }
        for f in fields(self):
            if f.name in out:
                continue
            value = getattr(self, f.name)
            if value is None:
                continue
            out[f.name] = value
        return out

    @classmethod
    def from_arrays(cls, arrays: Mapping[str, np.ndarray]) -> PackedLattice:
        """Inverse of ``to_arrays``; ``ValueError`` on missing keys or wrong dtypes."""
        has_gold = bool(np.asarray(arrays["has_gold"]).item())
        kwargs: dict[str, object] = {
            "reading_length": int(np.asarray(arrays["reading_length"]).item()),
            "has_gold": has_gold,
        }
        for name, dtype in _DTYPES.items():
            if name in _GOLD_FIELDS and not has_gold:
                if name in arrays:
                    raise ValueError(f"{name} present but has_gold is False")
                continue
            if name not in arrays:
                raise ValueError(f"missing array {name!r}")
            value = np.asarray(arrays[name])
            if value.dtype != dtype or value.ndim != 1:
                raise ValueError(f"{name}: expected 1-d {dtype}, got {value.ndim}-d {value.dtype}")
            kwargs[name] = value
        return cls(**kwargs)  # type: ignore[arg-type]


@dataclass(frozen=True)
class PackedBatch:
    """``collate`` output: CRF batch, gold graph, per-edge connection costs, and offsets."""

    lattice: LatticeBatch
    gold: DagBatch | None
    edge_conn_cost: torch.Tensor
    node_sample: torch.Tensor
    node_offsets: tuple[int, ...]
    edge_offsets: tuple[int, ...]
    batch_size: int
    num_nodes: int
    num_edges: int

    def to(self, device: torch.device | str) -> PackedBatch:
        """A copy with every tensor (including the batch and gold index tensors) on ``device``."""
        return PackedBatch(
            lattice=self.lattice.to(device),
            gold=None if self.gold is None else self.gold.to(device),
            edge_conn_cost=self.edge_conn_cost.to(device),
            node_sample=self.node_sample.to(device),
            node_offsets=self.node_offsets,
            edge_offsets=self.edge_offsets,
            batch_size=self.batch_size,
            num_nodes=self.num_nodes,
            num_edges=self.num_edges,
        )


# ---------------------------------------------------------------------------
# Edge layout shared by pack_sample and collate


def _exclusive_cumsum(x: np.ndarray) -> np.ndarray:
    out = np.zeros(len(x), dtype=np.int64)
    if len(x) > 1:
        np.cumsum(x[:-1], out=out[1:])
    return out


@dataclass(frozen=True)
class _EdgeLayout:
    """Lattice edges in ``pack_lattices`` order, grouped by ``key = sample * P + position``.

    ``groups`` are the keys with at least one edge, ascending (sample-major,
    position-minor); group ``g`` owns edges ``g_edge_start[g] ..
    g_edge_start[g] + g_pairs[g] - 1``, the product of ``cnt_e[key]`` ending
    nodes (``ends_sorted[off_e[key]:]``) and ``cnt_s[key]`` starting nodes
    (``starts_sorted[off_s[key]:]``).
    """

    P: int
    src: np.ndarray
    dst: np.ndarray
    j: np.ndarray
    groups: np.ndarray
    g_pairs: np.ndarray
    g_edge_start: np.ndarray
    cnt_s: np.ndarray
    off_s: np.ndarray
    starts_sorted: np.ndarray


def _edge_layout(
    start: np.ndarray, end: np.ndarray, node_sample: np.ndarray, is_bos: np.ndarray, is_eos: np.ndarray, batch_size: int, max_len: int
) -> _EdgeLayout:
    P = max_len + 1
    size = batch_size * P
    ends_idx = np.flatnonzero(~is_eos)
    key_e = node_sample[ends_idx] * P + end[ends_idx]
    ends_sorted = ends_idx[np.argsort(key_e, kind="stable")]
    cnt_e = np.bincount(key_e, minlength=size)
    starts_idx = np.flatnonzero(~is_bos)
    key_s = node_sample[starts_idx] * P + start[starts_idx]
    starts_sorted = starts_idx[np.argsort(key_s, kind="stable")]
    cnt_s = np.bincount(key_s, minlength=size)
    off_e = _exclusive_cumsum(cnt_e)
    off_s = _exclusive_cumsum(cnt_s)
    pairs = cnt_e * cnt_s
    groups = np.flatnonzero(pairs)
    g_pairs = pairs[groups]
    g_edge_start = _exclusive_cumsum(g_pairs)
    num_edges = int(g_pairs.sum())
    edge_group = np.repeat(groups, g_pairs)
    t = np.arange(num_edges, dtype=np.int64) - np.repeat(g_edge_start, g_pairs)
    b = cnt_s[edge_group]
    i = t // b
    j = t - i * b
    src = ends_sorted[off_e[edge_group] + i]
    dst = starts_sorted[off_s[edge_group] + j]
    return _EdgeLayout(P, src, dst, j, groups, g_pairs, g_edge_start, cnt_s, off_s, starts_sorted)


def _lattice_graph(layout: _EdgeLayout, num_nodes: int, bos: np.ndarray, eos: np.ndarray, batch_size: int) -> DagBatch:
    """The DP graph ``_build_dag`` would build from ``layout``'s edges, without sorting edges.

    Steps group edges by end position across samples, sample by sample, which
    is the stable ``argsort`` of ``_build_dag``; a step's targets are the
    starting nodes of its groups in sample order (ascending global index, as
    ``np.unique``), so each edge's ``inverse`` is its group's target block
    offset plus its starting-node rank ``j``.
    """
    P = layout.P
    g_pos = layout.groups % P
    g_sample = layout.groups // P
    gorder = np.lexsort((g_sample, g_pos))  # by position, then sample
    pairs_o = layout.g_pairs[gorder]
    new_start = _exclusive_cumsum(pairs_o)
    num_edges = int(pairs_o.sum())
    perm = np.repeat(layout.g_edge_start[gorder] - new_start, pairs_o) + np.arange(num_edges, dtype=np.int64)
    cnt_t = layout.cnt_s[layout.groups[gorder]]
    tgt_start = _exclusive_cumsum(cnt_t)
    pos_o = g_pos[gorder]
    steps: list[DagStep] = []
    if len(gorder):
        positions, first = np.unique(pos_o, return_index=True)
        step_of_group = np.repeat(np.arange(len(positions)), np.diff(np.append(first, len(gorder))))
        block = tgt_start - tgt_start[first][step_of_group]
        inverse = np.repeat(block, pairs_o) + layout.j[perm]
        total_t = int(cnt_t.sum())
        tpos = np.arange(total_t, dtype=np.int64) - np.repeat(tgt_start, cnt_t)
        targets = layout.starts_sorted[np.repeat(layout.off_s[layout.groups[gorder]], cnt_t) + tpos]
        src = layout.src[perm]
        e_bounds = np.append(new_start[first], num_edges)
        t_bounds = np.append(tgt_start[first], total_t)
        for k, p in enumerate(positions.tolist()):
            lo, hi = int(e_bounds[k]), int(e_bounds[k + 1])
            tlo, thi = int(t_bounds[k]), int(t_bounds[k + 1])
            steps.append(
                DagStep(
                    position=int(p),
                    src=torch.from_numpy(src[lo:hi]),
                    edge=torch.from_numpy(perm[lo:hi]),
                    targets=torch.from_numpy(targets[tlo:thi]),
                    inverse=torch.from_numpy(inverse[lo:hi]),
                )
            )
    return DagBatch(
        batch_size=batch_size,
        num_vertices=num_nodes,
        vertex_node=torch.arange(num_nodes, dtype=torch.int64),
        sources=torch.from_numpy(bos),
        sinks=torch.from_numpy(eos),
        sink_sample=torch.arange(batch_size, dtype=torch.int64),
        steps=tuple(steps),
    )


# ---------------------------------------------------------------------------
# Packing one sample


def pack_sample(lattice: Lattice, connection: ConnectionMatrix, gold: GoldDag | None = None) -> PackedLattice:
    """Arrays for one lattice and, with ``gold``, its numerator graph; ``ValueError`` without state edges."""
    if gold is not None and gold.state_edges is None:
        raise ValueError("GoldDag has no state_edges; build it with gold_paths")
    nodes = lattice.nodes
    n = len(nodes)
    start = np.fromiter((x.start for x in nodes), dtype=np.int32, count=n)
    end = np.fromiter((x.end for x in nodes), dtype=np.int32, count=n)
    lid = np.fromiter((x.lid for x in nodes), dtype=np.int32, count=n)
    rid = np.fromiter((x.rid for x in nodes), dtype=np.int32, count=n)
    cost = np.fromiter((x.cost for x in nodes), dtype=np.int32, count=n)
    is_unk = np.fromiter((x.is_unk for x in nodes), dtype=np.int8, count=n)
    lengths = np.fromiter((len(x.surface) for x in nodes), dtype=np.int32, count=n)
    offsets = np.zeros(n + 1, dtype=np.int32)
    np.cumsum(lengths, out=offsets[1:])
    joined = "".join(x.surface for x in nodes)
    codepoints = np.frombuffer(joined.encode("utf-32-le"), dtype="<u4").astype(np.int32)

    idx = np.arange(n)
    layout = _edge_layout(
        start.astype(np.int64), end.astype(np.int64), np.zeros(n, dtype=np.int64), idx == 0, idx == n - 1, 1, len(lattice.reading)
    )
    conn = connection.matrix[rid[layout.src], lid[layout.dst]].astype(np.float32)

    gold_arrays: dict[str, np.ndarray] = {}
    if gold is not None:
        gold_arrays = _pack_gold_sample(lattice, gold, layout)
    return PackedLattice(
        reading_length=len(lattice.reading),
        node_start=start,
        node_end=end,
        node_lid=lid,
        node_rid=rid,
        node_cost=cost,
        node_is_unk=is_unk,
        surface_codepoints=codepoints,
        surface_offsets=offsets,
        edge_conn_cost=conn,
        has_gold=gold is not None,
        **gold_arrays,
    )


def _pack_gold_sample(lattice: Lattice, gold: GoldDag, layout: _EdgeLayout) -> dict[str, np.ndarray]:
    """``pack_gold``'s numbering for one sample, with the lattice edge id by index arithmetic."""
    assert gold.state_edges is not None
    n = len(lattice.nodes)
    vid: dict[tuple[int, int], int] = {}
    vertex_node: list[int] = []
    has_pred: set[tuple[int, int]] = set()
    has_succ: set[tuple[int, int]] = set()
    e_src: list[int] = []
    e_dst: list[int] = []
    a_nodes: list[int] = []
    b_nodes: list[int] = []
    for a, b in sorted(gold.state_edges):
        for s in (a, b):
            if s not in vid:
                vid[s] = len(vertex_node)
                vertex_node.append(s[0])
        has_succ.add(a)
        has_pred.add(b)
        e_src.append(vid[a])
        e_dst.append(vid[b])
        a_nodes.append(a[0])
        b_nodes.append(b[0])
    sources = [v for s, v in vid.items() if s not in has_pred]
    sinks = [v for s, v in vid.items() if s not in has_succ]

    # Local edge id of (a, b): the group of position end[a] owns a product
    # block; a's rank among the nodes ending there times the block width plus
    # b's rank among the nodes starting there.
    nodes = lattice.nodes
    P = layout.P
    rank_e = np.full(n, -1, dtype=np.int64)
    rank_s = np.full(n, -1, dtype=np.int64)
    for p in range(len(lattice.reading) + 1):
        for r, k in enumerate(lattice.ending_at(p)):
            rank_e[k] = r
        for r, k in enumerate(lattice.starting_at(p)):
            rank_s[k] = r
    group_start = np.full(P, -1, dtype=np.int64)
    group_start[layout.groups] = layout.g_edge_start
    an = np.asarray(a_nodes, dtype=np.int64)
    bn = np.asarray(b_nodes, dtype=np.int64)
    pos = np.fromiter((nodes[k].end for k in a_nodes), dtype=np.int64, count=len(a_nodes))
    bstart = np.fromiter((nodes[k].start for k in b_nodes), dtype=np.int64, count=len(b_nodes))
    ok = (bstart == pos) & (rank_e[an] >= 0) & (rank_s[bn] >= 0) & (group_start[pos] >= 0)
    if not ok.all():
        k = int(np.flatnonzero(~ok)[0])
        raise ValueError(f"state edge {a_nodes[k]}->{b_nodes[k]} is not a lattice edge")
    edge_id = group_start[pos] + rank_e[an] * layout.cnt_s[pos] + rank_s[bn]
    as32 = lambda xs: np.asarray(xs, dtype=np.int32)  # noqa: E731
    return {
        "gold_vertex_node": as32(vertex_node),
        "gold_sources": as32(sources),
        "gold_sinks": as32(sinks),
        "gold_edge_src": as32(e_src),
        "gold_edge_dst": as32(e_dst),
        "gold_edge_id": edge_id.astype(np.int32),
    }


# ---------------------------------------------------------------------------
# Collate


def _offsets(counts: np.ndarray) -> np.ndarray:
    out = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=out[1:])
    return out


def _cat(samples: Sequence[PackedLattice], name: str) -> np.ndarray:
    return np.concatenate([getattr(s, name) for s in samples]).astype(np.int64)


def collate(samples: Sequence[PackedLattice]) -> PackedBatch:
    """CPU ``PackedBatch`` equal to ``pack_lattices`` + ``pack_gold`` of the same lattices."""
    samples = tuple(samples)
    if not samples:
        raise ValueError("collate needs at least one sample")
    batch_size = len(samples)
    n_nodes = np.fromiter((s.num_nodes for s in samples), dtype=np.int64, count=batch_size)
    node_off = _offsets(n_nodes)
    num_nodes = int(node_off[-1])
    node_sample = np.repeat(np.arange(batch_size, dtype=np.int64), n_nodes)
    local = np.arange(num_nodes, dtype=np.int64) - node_off[:-1][node_sample]
    is_bos = local == 0
    is_eos = local == n_nodes[node_sample] - 1
    start = _cat(samples, "node_start")
    end = _cat(samples, "node_end")
    max_len = max(s.reading_length for s in samples)

    layout = _edge_layout(start, end, node_sample, is_bos, is_eos, batch_size, max_len)
    num_edges = len(layout.src)
    n_edges = np.fromiter((s.num_edges for s in samples), dtype=np.int64, count=batch_size)
    edge_off = _offsets(n_edges)
    if int(edge_off[-1]) != num_edges:
        raise ValueError(f"stored edge_conn_cost has {int(edge_off[-1])} edges, node spans give {num_edges}")
    built = np.bincount(layout.groups // layout.P, weights=layout.g_pairs, minlength=batch_size).astype(np.int64)
    if not np.array_equal(built, n_edges):
        raise ValueError("per-sample edge_conn_cost lengths do not match the node spans")

    bos = node_off[:-1].copy()
    eos = node_off[1:] - 1
    graph = _lattice_graph(layout, num_nodes, bos, eos, batch_size)
    lattice = LatticeBatch(
        lattices=(),
        node_offsets=tuple(int(x) for x in node_off),
        num_nodes=num_nodes,
        num_edges=num_edges,
        edge_src=torch.from_numpy(layout.src),
        edge_dst=torch.from_numpy(layout.dst),
        graph=graph,
    )
    gold = _collate_gold(samples, node_off, edge_off, end) if all(s.has_gold for s in samples) else None
    return PackedBatch(
        lattice=lattice,
        gold=gold,
        edge_conn_cost=torch.from_numpy(np.concatenate([s.edge_conn_cost for s in samples]).astype(np.float32, copy=False)),
        node_sample=torch.from_numpy(node_sample),
        node_offsets=lattice.node_offsets,
        edge_offsets=tuple(int(x) for x in edge_off),
        batch_size=batch_size,
        num_nodes=num_nodes,
        num_edges=num_edges,
    )


def _collate_gold(samples: Sequence[PackedLattice], node_off: np.ndarray, edge_off: np.ndarray, end: np.ndarray) -> DagBatch:
    batch_size = len(samples)
    count = lambda name: np.fromiter((len(getattr(s, name)) for s in samples), dtype=np.int64, count=batch_size)  # noqa: E731
    sample_ids = np.arange(batch_size, dtype=np.int64)
    n_vert = count("gold_vertex_node")
    v_off = _offsets(n_vert)
    n_src, n_sink, n_edge = count("gold_sources"), count("gold_sinks"), count("gold_edge_src")
    vertex_node = _cat(samples, "gold_vertex_node") + np.repeat(node_off[:-1], n_vert)
    sources = _cat(samples, "gold_sources") + np.repeat(v_off[:-1], n_src)
    sinks = _cat(samples, "gold_sinks") + np.repeat(v_off[:-1], n_sink)
    sink_sample = np.repeat(sample_ids, n_sink)
    e_vert_off = np.repeat(v_off[:-1], n_edge)
    e_src = _cat(samples, "gold_edge_src") + e_vert_off
    e_dst = _cat(samples, "gold_edge_dst") + e_vert_off
    e_id = _cat(samples, "gold_edge_id") + np.repeat(edge_off[:-1], n_edge)
    e_pos = end[vertex_node[e_src]]
    return _build_dag(batch_size, vertex_node, sources, sinks, sink_sample, e_src, e_dst, e_pos, e_id)
