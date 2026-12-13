"""Batched fp32 torch forward (lattice_scorer.crf.batched) against the float64
reference and an in-test brute force, plus the real-Mozc timing command.

The brute force enumerates every BOS->EOS path of small hand-made and seeded
random lattices, independent of both modules under test. The real-Mozc test
needs ``data/mozc`` (the Verify fetches it first, so it does not skip there).
"""

from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from lattice_scorer.crf import reference
from lattice_scorer.crf.batched import (
    batched_gold_log_partition,
    batched_log_partition,
    crf_loss,
    neural_free_batch_scores,
    pack_gold,
    pack_lattices,
    scores_to_tensors,
)
from lattice_scorer.crf.scores import LatticeScores, neural_free_scores
from lattice_scorer.dict.loader import ConnectionMatrix, DictEntry
from lattice_scorer.lattice import GoldDag, LatticeConfig, build_lattice, gold_paths
from lattice_scorer.lattice.node import Lattice, Node
from lattice_scorer.normalize import load_normalizer

UNK = 1847
NORMALIZER = load_normalizer()
REL = 1e-5


# ---------------------------------------------------------------------------
# Brute force, independent of the modules under test


def all_paths(lat: Lattice) -> list[tuple[int, ...]]:
    nodes = lat.nodes
    eos = len(nodes) - 1
    out: list[tuple[int, ...]] = []

    def rec(path: tuple[int, ...]) -> None:
        last = path[-1]
        if last == eos:
            out.append(path)
            return
        for j in range(1, len(nodes)):
            if nodes[j].start == nodes[last].end:
                rec(path + (j,))

    rec((0,))
    return out


def bf_score(scores: LatticeScores, path: tuple[int, ...]) -> float:
    return math.fsum([scores.node[i] for i in path] + [scores.edge(a, b) for a, b in zip(path, path[1:])])


def bf_lse(values: list[float]) -> float:
    if not values:
        return float("-inf")
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


def bf_log_z(lat: Lattice, scores: LatticeScores) -> float:
    return bf_lse([bf_score(scores, p) for p in all_paths(lat)])


def bf_gold_log_z(lat: Lattice, output: str, scores: LatticeScores) -> float:
    return bf_lse(
        [bf_score(scores, p) for p in all_paths(lat) if "".join(lat.nodes[i].surface for i in p) == output]
    )


def close(got: float, want: float, rel: float = 1e-4, abs_tol: float = 1e-4) -> bool:
    """fp32 vs float64 agreement for small hand-made magnitudes (log Z may be near 0)."""
    if want == float("-inf"):
        return got == float("-inf")
    return math.isfinite(got) and abs(got - want) <= max(abs_tol, rel * abs(want))


# ---------------------------------------------------------------------------
# Lattices and scores


def bos() -> Node:
    return Node(0, 0, "", 0, 0, 0, 0)


def eos(n: int) -> Node:
    return Node(n, n, "", 0, 0, 0, 0)


def table_scores(lat: Lattice, rng: random.Random) -> LatticeScores:
    node = tuple(rng.uniform(-3.0, 3.0) for _ in lat.nodes)
    edges = {(a, b): rng.uniform(-3.0, 3.0) for a in range(len(lat.nodes)) for b in range(len(lat.nodes))}
    return LatticeScores(node=node, edge=lambda a, b: edges[(a, b)])


def random_lattice(rng: random.Random, n: int) -> Lattice:
    reading = "".join(rng.choice("abc") for _ in range(n))
    body = []
    for _ in range(rng.randint(0, 3 * n + 2) if n else 0):
        s = rng.randrange(n)
        e = rng.randint(s + 1, min(n, s + 3))
        body.append(Node(s, e, rng.choice(["x", "xx", "y", "xy"]), rng.randint(1, 3), rng.randint(1, 3), rng.randint(0, 50), 0))
    if rng.random() < 0.85:
        for s in range(n):
            body.append(Node(s, s + 1, rng.choice(["x", "y"]), rng.randint(1, 3), rng.randint(1, 3), rng.randint(0, 50), 1))
    rng.shuffle(body)
    return Lattice(reading, [bos(), *body, eos(n)])


def hand_lattice() -> Lattice:
    # Reading length 3; several BOS->EOS paths of different node counts.
    return Lattice(
        "abc",
        [
            bos(),
            Node(0, 1, "x", 1, 2, 10, 0),
            Node(0, 2, "xx", 2, 1, 5, 0),
            Node(1, 2, "y", 1, 1, 3, 0),
            Node(1, 3, "yy", 2, 2, 7, 0),
            Node(2, 3, "z", 1, 2, 1, 0),
            eos(3),
        ],
    )


def check_batch(lattices: list[Lattice], scores: list[LatticeScores]) -> torch.Tensor:
    batch = pack_lattices(lattices)
    node, edge = scores_to_tensors(batch, scores)
    got = batched_log_partition(batch, node, edge)
    assert got.dtype == torch.float32 and got.shape == (len(lattices),)
    assert not torch.isnan(got).any()
    for lat, sc, value in zip(lattices, scores, got.tolist()):
        ref = reference.log_partition(lat, sc)
        assert close(value, ref), (value, ref)
        assert close(value, bf_log_z(lat, sc)), (value, ref)
    return got


# ---------------------------------------------------------------------------
# Tests


def test_hand_made_lattice_matches_reference_and_brute_force() -> None:
    lat = hand_lattice()
    rng = random.Random(3)
    scores = [table_scores(lat, rng) for _ in range(3)]
    check_batch([lat] * 3, scores)

    output = "xxz"
    gold = gold_paths(lat, output)
    assert gold is not None
    batch = pack_lattices([lat])
    node, edge = scores_to_tensors(batch, scores[:1])
    got = batched_gold_log_partition(batch, pack_gold(batch, [gold]), node, edge).item()
    assert close(got, reference.gold_log_partition(lat, gold, scores[0]))
    assert close(got, bf_gold_log_z(lat, output, scores[0]))


def test_seeded_random_batches_with_mixed_lengths_match_brute_force() -> None:
    rng = random.Random(20261213)
    gold_checked = 0
    for _ in range(40):
        lattices = [random_lattice(rng, rng.randint(0, 5)) for _ in range(rng.randint(1, 6))]
        scores = [table_scores(lat, rng) for lat in lattices]
        check_batch(lattices, scores)

        # Gold numerator for every sample that has some gold path.
        picked, outputs, picked_scores = [], [], []
        for lat, sc in zip(lattices, scores):
            paths = all_paths(lat)
            if not paths:
                continue
            output = "".join(lat.nodes[i].surface for i in rng.choice(paths))
            picked.append(lat)
            outputs.append(output)
            picked_scores.append(sc)
        if not picked:
            continue
        golds = [gold_paths(lat, out) for lat, out in zip(picked, outputs)]
        batch = pack_lattices(picked)
        node, edge = scores_to_tensors(batch, picked_scores)
        got = batched_gold_log_partition(batch, pack_gold(batch, golds), node, edge).tolist()
        for lat, out, gold, sc, value in zip(picked, outputs, golds, picked_scores, got):
            assert close(value, reference.gold_log_partition(lat, gold, sc))
            assert close(value, bf_gold_log_z(lat, out, sc))
            gold_checked += 1
    assert gold_checked > 50


def _index(entries: list[DictEntry]) -> dict[str, list[DictEntry]]:
    out: dict[str, list[DictEntry]] = {}
    for e in entries:
        out.setdefault(e.key, []).append(e)
    return out


def test_gold_numerator_uses_state_edges_kashiki() -> None:
    entries = [
        DictEntry("か", 1, 1, 1, "x"),
        DictEntry("か", 1, 1, 2, "xx"),
        DictEntry("し", 1, 1, 1, "x"),
        DictEntry("き", 1, 1, 1, "x"),
        DictEntry("き", 1, 1, 2, "xx"),
    ]
    original = "かしき"
    lat = build_lattice(NORMALIZER.normalize(original), original, _index(entries), LatticeConfig(unk_pos_id=UNK))
    rng = random.Random(9)
    scores = table_scores(lat, rng)
    gold = gold_paths(lat, "xxxx")
    assert gold is not None

    # Node-level projection admits more paths than the gold set.
    succ: dict[int, list[int]] = {}
    for a, b in gold.edges:
        succ.setdefault(a, []).append(b)
    node_level: list[tuple[int, ...]] = []

    def walk(path: tuple[int, ...]) -> None:
        if path[-1] == len(lat.nodes) - 1:
            node_level.append(path)
            return
        for b in succ.get(path[-1], []):
            walk(path + (b,))

    walk((0,))
    assert len(node_level) > len(list(gold.paths()))
    projected = bf_lse([bf_score(scores, p) for p in node_level])

    batch = pack_lattices([lat, Lattice("", [bos(), eos(0)])])
    empty_scores = LatticeScores(node=(0.5, -0.25), edge=lambda a, b: 1.0)
    empty_gold = gold_paths(batch.lattices[1], "")
    node, edge = scores_to_tensors(batch, [scores, empty_scores])
    got = batched_gold_log_partition(batch, pack_gold(batch, [gold, empty_gold]), node, edge).tolist()
    want = reference.gold_log_partition(lat, gold, scores)
    assert close(got[0], want)
    assert close(got[0], bf_gold_log_z(lat, "xxxx", scores))
    assert abs(got[0] - projected) > 1e-3
    assert close(got[1], 0.5 + 1.0 - 0.25)

    no_states = GoldDag(node_ids=gold.node_ids, edges=gold.edges)
    with pytest.raises(ValueError):
        pack_gold(pack_lattices([lat]), [no_states])


def test_e3_fp32_matches_float64_and_masks_without_nan() -> None:
    rng = random.Random(1213)
    matrix = ConnectionMatrix(np.asarray([[rng.randint(0, 6000) for _ in range(4)] for _ in range(4)], dtype=np.int32))
    lattices = []
    for _ in range(30):
        lat = random_lattice(rng, rng.randint(1, 6))
        nodes = [bos()] + [
            Node(n.start, n.end, n.surface, n.lid, n.rid, rng.randint(100, 9000), n.is_unk) for n in lat.nodes[1:-1]
        ] + [lat.nodes[-1]]
        lattices.append(Lattice(lat.reading, nodes))
    # A lattice with a gap: no BOS->EOS path, every later node unreachable.
    lattices.append(Lattice("abc", [bos(), Node(0, 1, "x", 1, 1, 50, 0), Node(2, 3, "z", 1, 1, 50, 0), eos(3)]))
    for beta in (1.0, 0.01, 0.0037):
        scores = [neural_free_scores(lat, matrix, beta, beta) for lat in lattices]
        batch = pack_lattices(lattices)
        node, edge = neural_free_batch_scores(batch, matrix, beta, beta)
        ref_node, ref_edge = scores_to_tensors(batch, scores)
        assert torch.equal(node, ref_node) and torch.equal(edge, ref_edge)
        node.requires_grad_(True)
        got = batched_log_partition(batch, node, edge)
        assert not torch.isnan(got).any()
        for lat, sc, value in zip(lattices, scores, got.tolist()):
            want = bf_log_z(lat, sc)
            assert want == reference.log_partition(lat, sc) or abs(want - reference.log_partition(lat, sc)) < 1e-9 * abs(want)
            if want == float("-inf"):
                assert value == float("-inf")
            else:
                assert abs(value - want) <= REL * abs(want), (value, want, beta)
        assert got[-1].item() == float("-inf")
        got[torch.isfinite(got)].sum().backward()
        assert node.grad is not None and torch.isfinite(node.grad).all()
        # Every unreachable node gets zero gradient.
        last = batch.node_offsets[-2]
        assert torch.all(node.grad[last:] == 0)


def test_dp_steps_over_positions_mixed_lengths_and_crf_loss_gradients() -> None:
    rng = random.Random(77)
    lattices = [
        Lattice("", [bos(), eos(0)]),
        Lattice("a", [bos(), Node(0, 1, "x", 1, 2, 3, 0), Node(0, 1, "y", 2, 1, 4, 0), eos(1)]),
    ]
    while len(lattices) < 5:
        lat = random_lattice(rng, rng.randint(5, 6))
        if all_paths(lat):
            lattices.append(lat)
    max_len = max(len(lat.reading) for lat in lattices)
    assert max_len >= 5 and sorted(len(lat.reading) for lat in lattices)[:2] == [0, 1]
    scores = [table_scores(lat, rng) for lat in lattices]
    batch = pack_lattices(lattices)
    # One DP step per end position across the batch, not per sample.
    assert len(batch.graph.steps) <= max_len + 1
    assert [s.position for s in batch.graph.steps] == sorted({s.position for s in batch.graph.steps})
    check_batch(lattices, scores)

    golds = []
    outputs = []
    for lat in lattices:
        path = rng.choice(all_paths(lat))
        outputs.append("".join(lat.nodes[i].surface for i in path))
        golds.append(gold_paths(lat, outputs[-1]))
    gold = pack_gold(batch, golds)
    node, edge = scores_to_tensors(batch, scores)
    node.requires_grad_(True)
    edge.requires_grad_(True)
    loss = crf_loss(batch, gold, node, edge)
    for lat, out, sc, value in zip(lattices, outputs, scores, loss.tolist()):
        want = bf_log_z(lat, sc) - bf_gold_log_z(lat, out, sc)
        assert want >= -1e-9 and close(value, want)
    loss.sum().backward()
    assert torch.isfinite(node.grad).all() and torch.isfinite(edge.grad).all()
    assert node.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU"))],
)
def test_device_brute_force_parity_through_to(device: str) -> None:
    """The brute-force parity cases with every batch tensor and score on ``device`` (M003)."""
    rng = random.Random(20261214)
    matrix = ConnectionMatrix(np.asarray([[rng.randint(0, 6000) for _ in range(4)] for _ in range(4)], dtype=np.int32))
    lattices, outputs = [], []
    while len(lattices) < 24:
        lat = random_lattice(rng, rng.randint(1, 6))
        nodes = [bos()] + [
            Node(n.start, n.end, n.surface, n.lid, n.rid, rng.randint(100, 9000), n.is_unk) for n in lat.nodes[1:-1]
        ] + [lat.nodes[-1]]
        lat = Lattice(lat.reading, nodes)
        paths = all_paths(lat)
        if not paths:
            continue
        lattices.append(lat)
        outputs.append("".join(lat.nodes[i].surface for i in rng.choice(paths)))
    golds = [gold_paths(lat, out) for lat, out in zip(lattices, outputs)]
    cpu_batch = pack_lattices(lattices)
    cpu_gold = pack_gold(cpu_batch, golds)
    batch = cpu_batch.to(device)
    gold = cpu_gold.to(device)
    dev = torch.device(device)
    assert batch.edge_src.device.type == dev.type and batch.graph.vertex_node.device.type == dev.type
    assert all(t.device.type == dev.type for st in gold.steps for t in (st.src, st.edge, st.targets, st.inverse))
    for beta in (1.0, 0.01, 0.0037):
        node, edge = neural_free_batch_scores(cpu_batch, matrix, beta, beta)
        node = node.to(device).requires_grad_(True)
        edge = edge.to(device).requires_grad_(True)
        log_z = batched_log_partition(batch, node, edge)
        gold_z = batched_gold_log_partition(batch, gold, node, edge)
        loss = crf_loss(batch, gold, node, edge)
        assert log_z.device.type == gold_z.device.type == loss.device.type == dev.type
        for lat, out, z, gz in zip(lattices, outputs, log_z.tolist(), gold_z.tolist()):
            sc = neural_free_scores(lat, matrix, beta, beta)
            want = bf_log_z(lat, sc)
            want_gold = bf_gold_log_z(lat, out, sc)
            assert abs(z - want) <= REL * abs(want), (z, want, beta)
            assert abs(gz - want_gold) <= REL * abs(want_gold), (gz, want_gold, beta)
        loss.sum().backward()
        assert torch.isfinite(node.grad).all() and torch.isfinite(edge.grad).all()


def test_real_mozc_length_60_and_timing_command(mozc_dir: Path, tmp_path: Path) -> None:
    from lattice_scorer.crf import timing

    normalizer, mozc, config = timing.load_resources(mozc_dir)
    lat = timing.build_reading_lattice(timing.READINGS[60], normalizer, mozc, config)
    assert len(lat.reading) == 60
    lattices = [lat, timing.build_reading_lattice(timing.READINGS[10], normalizer, mozc, config)]
    batch = pack_lattices(lattices)
    node, edge = neural_free_batch_scores(batch, mozc.connection, 1.0, 1.0)
    got = batched_log_partition(batch, node, edge).tolist()
    for one, value in zip(lattices, got):
        want = reference.log_partition(one, neural_free_scores(one, mozc.connection, 1.0, 1.0))
        assert math.isfinite(want) and abs(value - want) <= REL * abs(want)
    # A smaller shared scale, so the logsumexp is not just the max path.
    node, edge = neural_free_batch_scores(batch, mozc.connection, 0.01, 0.01)
    value = batched_log_partition(batch, node, edge)[0].item()
    want = reference.log_partition(lat, neural_free_scores(lat, mozc.connection, 0.01, 0.01))
    assert abs(value - want) <= REL * abs(want)

    out = tmp_path / "timing"
    assert timing.main(["--mozc-dir", str(mozc_dir), "--out-dir", str(out)]) == 0
    lines = (out / "timing.md").read_text(encoding="utf-8").splitlines()
    assert lines[0] == (
        "| reading_length | nodes | edges | batch_size | batched_forward_ms | reference_forward_ms "
        "| reference_viterbi_ms | reference_nbest10_ms | max_rel_log_z_diff |"
    )
    assert lines[0] == timing.TABLE_HEADER
    assert set(lines[1].replace("|", "").replace(" ", "")) <= {"-", ":"}
    rows = [line.strip("|").split("|") for line in lines[2:6]]
    assert [int(r[0]) for r in rows] == [10, 20, 40, 60]
    for r in rows:
        assert len(r) == 9
        for cell in r[4:]:
            assert math.isfinite(float(cell))
        assert float(r[8]) <= 1e-5
    meta = [line for line in lines[6:] if line.strip()]
    assert [m.split(":", 1)[0] for m in meta] == ["- torch_version", "- threads", "- mozc_commit", "- beta", "- alpha"]
    import json

    data = json.loads((out / "timing.json").read_text(encoding="utf-8"))
    assert [row["reading_length"] for row in data["rows"]] == [10, 20, 40, 60]
    assert set(data["metadata"]) == {"torch_version", "threads", "mozc_commit", "beta", "alpha"}
