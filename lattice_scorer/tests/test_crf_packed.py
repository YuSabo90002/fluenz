"""Packed per-sample lattices and the vectorized collate (lattice_scorer.crf.packed).

Offline: seeded random and hand-made lattices with a small ``ConnectionMatrix``.
``collate`` must rebuild exactly what ``pack_lattices`` + ``pack_gold`` build
from the same lattices, so the brute-force parity of test_crf_batched.py
carries over; GPU cases skip unless ``torch.cuda.is_available()``.
"""

from __future__ import annotations

import ast
import inspect
import random
import textwrap

import numpy as np
import pytest
import torch

from lattice_scorer.crf import packed as packed_module
from lattice_scorer.crf.batched import (
    LatticeBatch,
    DagBatch,
    batched_gold_log_partition,
    batched_log_partition,
    crf_loss,
    neural_free_batch_scores,
    pack_gold,
    pack_lattices,
    scores_to_tensors,
)
from lattice_scorer.crf.packed import PackedBatch, PackedLattice, collate, pack_sample
from lattice_scorer.dict.loader import ConnectionMatrix
from lattice_scorer.lattice import GoldDag, gold_paths
from lattice_scorer.lattice.node import Lattice, Node

from test_crf_batched import all_paths, bf_gold_log_z, bf_log_z, bos, eos, hand_lattice, random_lattice, table_scores

CUDA = torch.cuda.is_available()
gpu = pytest.mark.skipif(not CUDA, reason="no GPU: torch.cuda.is_available() is False")


def connection(seed: int = 5) -> ConnectionMatrix:
    rng = np.random.default_rng(seed)
    return ConnectionMatrix(rng.integers(-500, 6000, size=(4, 4)).astype(np.int32))


def unicode_lattice() -> Lattice:
    # Multi-code-point and non-BMP surfaces exercise surface_codepoints.
    return Lattice(
        "かな",
        [bos(), Node(0, 1, "仮", 1, 2, 30, 0), Node(0, 2, "𠮷野", 2, 3, 70, 1), Node(1, 2, "な", 3, 1, 5, 0), eos(2)],
    )


def gold_batch(rng: random.Random, count: int, lengths: tuple[int, int] = (0, 6)) -> tuple[list[Lattice], list[GoldDag], list[str]]:
    lattices, golds, outputs = [], [], []
    while len(lattices) < count:
        lat = random_lattice(rng, rng.randint(*lengths))
        paths = all_paths(lat)
        if not paths:
            continue
        out = "".join(lat.nodes[i].surface for i in rng.choice(paths))
        gold = gold_paths(lat, out)
        assert gold is not None
        lattices.append(lat)
        golds.append(gold)
        outputs.append(out)
    return lattices, golds, outputs


def assert_dag_equal(got: DagBatch, want: DagBatch) -> None:
    assert got.batch_size == want.batch_size and got.num_vertices == want.num_vertices
    for name in ("vertex_node", "sources", "sinks", "sink_sample"):
        a, b = getattr(got, name), getattr(want, name)
        assert a.dtype == b.dtype and torch.equal(a, b), name
    assert len(got.steps) == len(want.steps)
    for s, t in zip(got.steps, want.steps):
        assert s.position == t.position
        for name in ("src", "edge", "targets", "inverse"):
            a, b = getattr(s, name), getattr(t, name)
            assert a.dtype == b.dtype and torch.equal(a, b), (s.position, name)


def assert_batch_equal(got: LatticeBatch, want: LatticeBatch) -> None:
    assert got.batch_size == want.batch_size
    assert got.node_offsets == want.node_offsets
    assert (got.num_nodes, got.num_edges) == (want.num_nodes, want.num_edges)
    assert torch.equal(got.edge_src, want.edge_src) and torch.equal(got.edge_dst, want.edge_dst)
    assert_dag_equal(got.graph, want.graph)


# ---------------------------------------------------------------------------
# Round trip and layout


def test_round_trip_exact_with_and_without_gold() -> None:
    rng = random.Random(41)
    conn = connection()
    lat = unicode_lattice()
    samples = [pack_sample(lat, conn), pack_sample(lat, conn, gold_paths(lat, "𠮷野"))]
    lattices, golds, _ = gold_batch(rng, 10)
    samples += [pack_sample(x, conn, g) for x, g in zip(lattices, golds)]
    for sample in samples:
        arrays = sample.to_arrays()
        assert all(k.isidentifier() for k in arrays)
        assert all(isinstance(v, np.ndarray) for v in arrays.values())
        assert arrays["reading_length"].ndim == 0 and arrays["has_gold"].ndim == 0
        back = PackedLattice.from_arrays(arrays)
        again = back.to_arrays()
        assert set(again) == set(arrays)
        for k, v in arrays.items():
            assert again[k].dtype == v.dtype and np.array_equal(again[k], v), k
        assert back.reading_length == sample.reading_length and back.has_gold == sample.has_gold
        # Through an npz file too (the shard path).
        import io

        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        buf.seek(0)
        with np.load(buf) as z:
            loaded = PackedLattice.from_arrays(dict(z))
        for k, v in loaded.to_arrays().items():
            assert v.dtype == arrays[k].dtype and np.array_equal(v, arrays[k]), k


def test_pack_sample_fields() -> None:
    lat = unicode_lattice()
    conn = connection()
    s = pack_sample(lat, conn)
    assert s.reading_length == 2 and s.has_gold is False
    assert s.gold_vertex_node is None and "gold_edge_id" not in s.to_arrays()
    for name in ("node_start", "node_end", "node_lid", "node_rid", "node_cost"):
        assert getattr(s, name).dtype == np.int32
    assert s.node_is_unk.dtype == np.int8 and s.edge_conn_cost.dtype == np.float32
    assert s.node_start.tolist() == [n.start for n in lat.nodes]
    assert s.node_cost.tolist() == [n.cost for n in lat.nodes]
    assert s.node_is_unk.tolist() == [n.is_unk for n in lat.nodes]
    assert s.surface_offsets.dtype == np.int32 and len(s.surface_offsets) == len(lat.nodes) + 1
    assert [s.surface(i) for i in range(len(lat.nodes))] == [n.surface for n in lat.nodes]
    assert s.num_edges == pack_lattices([lat]).num_edges

    with pytest.raises(ValueError):
        pack_sample(lat, conn, GoldDag(node_ids=frozenset(), edges=frozenset()))
    with pytest.raises(ValueError):
        PackedLattice.from_arrays({k: v for k, v in s.to_arrays().items() if k != "node_end"})
    bad = s.to_arrays()
    bad["node_cost"] = bad["node_cost"].astype(np.int64)
    with pytest.raises(ValueError):
        PackedLattice.from_arrays(bad)


def test_edge_conn_cost_equals_connection_cost_per_global_edge() -> None:
    rng = random.Random(8)
    conn = connection(11)
    for _ in range(10):
        lattices = [random_lattice(rng, rng.randint(0, 6)) for _ in range(rng.randint(1, 5))]
        batch = collate([pack_sample(x, conn) for x in lattices])
        ref = pack_lattices(lattices)
        lid = [n.lid for x in lattices for n in x.nodes]
        rid = [n.rid for x in lattices for n in x.nodes]
        want = [conn.cost(rid[a], lid[b]) for a, b in zip(ref.edge_src.tolist(), ref.edge_dst.tolist())]
        assert batch.edge_conn_cost.dtype == torch.float32
        assert batch.edge_conn_cost.tolist() == [float(w) for w in want]
        # Same values neural_free_batch_scores gathers as -alpha * conn.
        _, edge = neural_free_batch_scores(ref, conn, 1.0, 1.0)
        assert torch.equal(-batch.edge_conn_cost, edge)


def test_collate_layout_equals_pack_lattices_and_pack_gold() -> None:
    rng = random.Random(20261214)
    conn = connection()
    for _ in range(30):
        lattices, golds, _ = gold_batch(rng, rng.randint(1, 6))
        batch = collate([pack_sample(x, conn, g) for x, g in zip(lattices, golds)])
        ref = pack_lattices(lattices)
        assert_batch_equal(batch.lattice, ref)
        assert batch.gold is not None
        assert_dag_equal(batch.gold, pack_gold(ref, golds))
        sizes = [len(x.nodes) for x in lattices]
        assert batch.batch_size == len(lattices)
        assert batch.node_offsets == ref.node_offsets and batch.num_nodes == ref.num_nodes
        assert batch.node_sample.dtype == torch.int64
        assert batch.node_sample.tolist() == [i for i, n in enumerate(sizes) for _ in range(n)]
        src_sample = np.searchsorted(np.asarray(ref.node_offsets[1:]), ref.edge_src.numpy(), side="right")
        assert list(batch.edge_offsets) == [0, *np.cumsum(np.bincount(src_sample, minlength=len(lattices))).tolist()]
        assert batch.num_edges == ref.num_edges == batch.edge_offsets[-1]


def test_collate_loss_values_and_gradients_match_pack_mixed_lengths() -> None:
    rng = random.Random(1214)
    conn = connection()
    single = Lattice("a", [bos(), Node(0, 1, "x", 1, 2, 3, 0), Node(0, 1, "y", 2, 1, 4, 0), eos(1)])
    checked = 0
    for trial in range(25):
        lattices, golds, outputs = gold_batch(rng, rng.randint(1, 6))
        if trial % 5 == 0:
            lattices.insert(0, single)
            outputs.insert(0, "y")
            golds.insert(0, gold_paths(single, "y"))
        scores = [table_scores(x, rng) for x in lattices]
        ref = pack_lattices(lattices)
        ref_gold = pack_gold(ref, golds)
        batch = collate([pack_sample(x, conn, g) for x, g in zip(lattices, golds)])
        node, edge = scores_to_tensors(ref, scores)
        results = []
        for lb, gb in ((ref, ref_gold), (batch.lattice, batch.gold)):
            n = node.clone().requires_grad_(True)
            e = edge.clone().requires_grad_(True)
            loss = crf_loss(lb, gb, n, e)
            log_z = batched_log_partition(lb, n, e)
            gold_z = batched_gold_log_partition(lb, gb, n, e)
            loss.sum().backward()
            results.append((loss.detach(), log_z.detach(), gold_z.detach(), n.grad, e.grad))
        for a, b in zip(*results):
            assert torch.equal(a, b)
        for x, out, sc, value in zip(lattices, outputs, scores, results[1][0].tolist()):
            want = bf_log_z(x, sc) - bf_gold_log_z(x, out, sc)
            assert abs(value - want) <= max(1e-4, 1e-4 * abs(want))
            checked += 1
    assert checked > 60


def test_no_gold_gives_none_and_hand_lattice() -> None:
    conn = connection()
    lat = hand_lattice()
    gold = gold_paths(lat, "xxz")
    with_gold = pack_sample(lat, conn, gold)
    without = pack_sample(lat, conn)
    assert without.has_gold is False
    assert collate([without]).gold is None
    assert collate([with_gold, without]).gold is None
    batch = collate([with_gold, with_gold])
    assert batch.gold is not None
    assert_batch_equal(batch.lattice, pack_lattices([lat, lat]))
    empty = Lattice("", [bos(), eos(0)])
    batch = collate([pack_sample(empty, conn, gold_paths(empty, "")), with_gold])
    assert_batch_equal(batch.lattice, pack_lattices([empty, lat]))
    assert_dag_equal(batch.gold, pack_gold(pack_lattices([empty, lat]), [gold_paths(empty, ""), gold]))
    with pytest.raises(ValueError):
        collate([])


def test_collate_has_no_python_loop_over_edges() -> None:
    """Loops in collate and its helpers run only over samples, per-sample offsets, or DP positions."""
    per_sample = ("samples", "positions", "node_off", "edge_off")
    for fn in (packed_module.collate, packed_module._collate_gold, packed_module._edge_layout, packed_module._lattice_graph):
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
        for node in ast.walk(tree):
            if isinstance(node, (ast.For, ast.comprehension)):
                text = ast.unparse(node.iter)
                assert any(name in text for name in per_sample), (fn.__name__, text)
            assert not isinstance(node, ast.While), fn.__name__


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=gpu)])
def test_packed_batch_to_device(device: str) -> None:
    rng = random.Random(3)
    conn = connection()
    lattices, golds, outputs = gold_batch(rng, 5)
    batch = collate([pack_sample(x, conn, g) for x, g in zip(lattices, golds)])
    moved = batch.to(device)
    assert isinstance(moved, PackedBatch)
    dev = torch.device(device)
    tensors = [moved.edge_conn_cost, moved.node_sample, moved.lattice.edge_src, moved.lattice.edge_dst]
    for dag in (moved.lattice.graph, moved.gold):
        tensors += [dag.vertex_node, dag.sources, dag.sinks, dag.sink_sample]
        for step in dag.steps:
            tensors += [step.src, step.edge, step.targets, step.inverse]
    assert all(t.device.type == dev.type for t in tensors)
    scores = [table_scores(x, rng) for x in lattices]
    node, edge = scores_to_tensors(pack_lattices(lattices), scores)
    loss = crf_loss(moved.lattice, moved.gold, node.to(device), edge.to(device))
    assert loss.device.type == dev.type
    for x, out, sc, value in zip(lattices, outputs, scores, loss.cpu().tolist()):
        want = bf_log_z(x, sc) - bf_gold_log_z(x, out, sc)
        assert abs(value - want) <= max(1e-4, 1e-4 * abs(want))
