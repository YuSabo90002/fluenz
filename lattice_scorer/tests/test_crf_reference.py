"""Reference CRF (spec §7.4-§8.2) checked against an exhaustive brute force.

Every quantity — log partition, Viterbi, N-best, node marginals, break
probabilities, the first-bunsetsu table, gold log partition, and best gold
path — is recomputed here by enumerating every BOS->EOS path of small
hand-made and seeded random lattices. Offline only: no Mozc data, no network.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable

import numpy as np
import pytest

from lattice_scorer.crf.reference import (
    Marginals,
    best_gold_path,
    gold_log_partition,
    log_partition,
    marginals,
    nbest,
    path_boundaries,
    path_order_key,
    path_score,
    viterbi,
)
from lattice_scorer.crf.scores import LatticeScores, neural_free_scores
from lattice_scorer.dict.loader import ConnectionMatrix, DictEntry
from lattice_scorer.lattice import GoldDag, LatticeConfig, build_lattice, gold_paths
from lattice_scorer.lattice.node import Lattice, Node
from lattice_scorer.normalize import load_normalizer

TOL = 1e-9
UNK = 1847
NORMALIZER = load_normalizer()


# ---------------------------------------------------------------------------
# Brute force, independent of the module under test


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


def bf_key(lat: Lattice, path: tuple[int, ...]) -> tuple:
    return tuple((lat.nodes[i].start, lat.nodes[i].end, lat.nodes[i].surface, lat.nodes[i].lid, lat.nodes[i].rid, i) for i in path)


def bf_ranked(lat: Lattice, scores: LatticeScores, paths: list[tuple[int, ...]]) -> list[tuple[int, ...]]:
    return sorted(paths, key=lambda p: (-bf_score(scores, p), bf_key(lat, p)))


def bf_boundaries(lat: Lattice, path: tuple[int, ...], is_boundary: Callable[[int, int], bool]) -> list[int]:
    n = len(lat.reading)
    return [
        lat.nodes[a].end
        for a, b in zip(path, path[1:])
        if 0 < lat.nodes[a].end < n and is_boundary(lat.nodes[a].rid, lat.nodes[b].lid)
    ]


def bf_marginals(lat: Lattice, scores: LatticeScores, is_boundary: Callable[[int, int], bool]) -> Marginals:
    n = len(lat.reading)
    paths = all_paths(lat)
    log_z = bf_lse([bf_score(scores, p) for p in paths])
    node = [0.0] * len(lat.nodes)
    boundary = [0.0] * max(n - 1, 0)
    first: dict[tuple[int, str], float] = {}
    for p in paths:
        w = math.exp(bf_score(scores, p) - log_z)
        for i in p:
            node[i] += w
        bs = bf_boundaries(lat, p, is_boundary)
        for q in bs:
            boundary[q - 1] += w
        if n > 0:
            end = bs[0] if bs else n
            surface = "".join(lat.nodes[i].surface for i in p if lat.nodes[i].end <= end)
            first[(end, surface)] = first.get((end, surface), 0.0) + w
    return Marginals(log_z, tuple(node), tuple(boundary), first)


def bf_gold(lat: Lattice, output: str) -> list[tuple[int, ...]]:
    return [p for p in all_paths(lat) if "".join(lat.nodes[i].surface for i in p) == output]


def bf_states(lat: Lattice, path: tuple[int, ...]) -> tuple[tuple[int, int], ...]:
    out, q = [], 0
    for i in path:
        q += len(lat.nodes[i].surface)
        out.append((i, q))
    return tuple(out)


# ---------------------------------------------------------------------------
# Lattices and scores


def bos() -> Node:
    return Node(0, 0, "", 0, 0, 0, 0)


def eos(n: int) -> Node:
    return Node(n, n, "", 0, 0, 0, 0)


def table_scores(lat: Lattice, rng: random.Random, integer: bool) -> LatticeScores:
    draw = (lambda: float(rng.randint(-3, 3))) if integer else (lambda: rng.uniform(-3.0, 3.0))
    node = tuple(draw() for _ in lat.nodes)
    edges: dict[tuple[int, int], float] = {}
    for a in range(len(lat.nodes)):
        for b in range(len(lat.nodes)):
            edges[(a, b)] = draw()
    return LatticeScores(node=node, edge=lambda a, b: edges[(a, b)])


def random_lattice(rng: random.Random, max_len: int = 5) -> Lattice:
    n = rng.randint(0, max_len)
    reading = "".join(rng.choice("abc") for _ in range(n))
    body = []
    for _ in range(rng.randint(0, 3 * n + 2) if n else 0):
        s = rng.randrange(n)
        e = rng.randint(s + 1, min(n, s + 3))
        body.append(Node(s, e, rng.choice(["x", "xx", "y", "xy"]), rng.randint(1, 3), rng.randint(1, 3), rng.randint(0, 50), 0))
    # Usually make it connected with single-character nodes; sometimes not.
    if rng.random() < 0.85:
        for s in range(n):
            body.append(Node(s, s + 1, rng.choice(["x", "y"]), rng.randint(1, 3), rng.randint(1, 3), rng.randint(0, 50), 1))
    rng.shuffle(body)
    return Lattice(reading, [bos(), *body, eos(n)])


def random_predicate(rng: random.Random) -> Callable[[int, int], bool]:
    table = {(r, l): rng.random() < 0.5 for r in range(4) for l in range(4)}
    return lambda r, l: table[(r, l)]


def check_against_brute_force(lat: Lattice, scores: LatticeScores, is_boundary: Callable[[int, int], bool]) -> None:
    paths = all_paths(lat)
    expected_z = bf_lse([bf_score(scores, p) for p in paths])
    got_z = log_partition(lat, scores)
    if paths:
        assert got_z == pytest.approx(expected_z, abs=TOL)
    else:
        assert got_z == float("-inf")

    ranked = bf_ranked(lat, scores, paths)
    if paths:
        assert viterbi(lat, scores) == ranked[0]
    else:
        with pytest.raises(ValueError):
            viterbi(lat, scores)
    for k in (1, 2, 3, len(paths) + 2):
        got = nbest(lat, scores, k)
        assert got == ranked[:k]
    for p in paths:
        assert path_score(lat, scores, p) == pytest.approx(bf_score(scores, p), abs=TOL)
        assert path_order_key(lat, p) == bf_key(lat, p)
        assert list(path_boundaries(lat, p, is_boundary)) == bf_boundaries(lat, p, is_boundary)

    if not paths:
        return
    got_m = marginals(lat, scores, is_boundary)
    exp_m = bf_marginals(lat, scores, is_boundary)
    assert got_m.log_z == pytest.approx(exp_m.log_z, abs=TOL)
    assert len(got_m.node) == len(exp_m.node)
    for g, e in zip(got_m.node, exp_m.node):
        assert g == pytest.approx(e, abs=TOL)
    assert len(got_m.boundary) == max(len(lat.reading) - 1, 0)
    for g, e in zip(got_m.boundary, exp_m.boundary):
        assert g == pytest.approx(e, abs=TOL)
    for key in set(got_m.first_segment) | set(exp_m.first_segment):
        assert got_m.first_segment.get(key, 0.0) == pytest.approx(exp_m.first_segment.get(key, 0.0), abs=TOL), key
    if lat.reading:
        assert math.fsum(got_m.first_segment.values()) == pytest.approx(1.0, abs=TOL)


def check_gold(lat: Lattice, output: str, scores: LatticeScores) -> GoldDag | None:
    expected = bf_gold(lat, output)
    gold = gold_paths(lat, output)
    if not expected:
        assert gold is None
        return None
    assert gold is not None
    want_z = bf_lse([bf_score(scores, p) for p in expected])
    assert gold_log_partition(lat, gold, scores) == pytest.approx(want_z, abs=TOL)
    assert gold_log_partition(lat, gold, scores) == pytest.approx(
        bf_lse([bf_score(scores, p) for p in gold.paths()]), abs=TOL
    )
    best = bf_ranked(lat, scores, expected)[0]
    got = best_gold_path(lat, gold, scores)
    assert got == bf_states(lat, best)
    assert got[0] == (0, 0) and got[-1] == (len(lat.nodes) - 1, len(output))
    return gold


# ---------------------------------------------------------------------------
# Tests


def test_hand_made_lattice_matches_brute_force() -> None:
    nodes = [
        bos(),
        Node(0, 1, "記", 10, 10, 3, 0),
        Node(0, 3, "記者", 13, 13, 2, 0),
        Node(0, 3, "汽車", 14, 14, 2, 0),
        Node(1, 3, "者", 12, 12, 4, 0),
        Node(1, 2, "シ", 2, 2, 5, 1),
        Node(2, 3, "ャ", 2, 2, 5, 1),
        eos(3),
    ]
    lat = Lattice("きしゃ", nodes)
    rng = random.Random(7)
    for integer in (True, False):
        check_against_brute_force(lat, table_scores(lat, rng, integer), lambda r, l: r != 10)
        check_against_brute_force(lat, table_scores(lat, rng, integer), lambda r, l: True)
        check_against_brute_force(lat, table_scores(lat, rng, integer), lambda r, l: False)


def test_seeded_random_lattices_match_brute_force() -> None:
    rng = random.Random(20261213)
    for _ in range(400):
        lat = random_lattice(rng)
        check_against_brute_force(lat, table_scores(lat, rng, integer=rng.random() < 0.5), random_predicate(rng))


def test_neural_free_scores_on_random_lattices_match_brute_force() -> None:
    rng = random.Random(42)
    matrix = ConnectionMatrix(np.array([[rng.randint(-20, 200) for _ in range(4)] for _ in range(4)], dtype=np.int32))
    for _ in range(100):
        lat = random_lattice(rng)
        scores = neural_free_scores(lat, matrix, 1.0, 1.0)
        check_against_brute_force(lat, scores, random_predicate(rng))
        check_against_brute_force(lat, neural_free_scores(lat, matrix, 0.5, 0.5), random_predicate(rng))


def test_e1_empty_and_single_char_reading() -> None:
    lat = Lattice("", [bos(), eos(0)])
    scores = LatticeScores(node=(1.5, -0.25), edge=lambda a, b: 2.0)
    assert log_partition(lat, scores) == pytest.approx(1.5 + 2.0 - 0.25, abs=TOL)
    assert viterbi(lat, scores) == (0, 1)
    assert nbest(lat, scores, 5) == [(0, 1)]
    m = marginals(lat, scores, lambda r, l: True)
    assert m.node == (1.0, 1.0)
    assert m.boundary == ()
    assert m.first_segment == {}
    check_against_brute_force(lat, scores, lambda r, l: True)

    rng = random.Random(1)
    one = Lattice("a", [bos(), Node(0, 1, "x", 1, 1, 3, 0), Node(0, 1, "y", 2, 2, 1, 0), eos(1)])
    for _ in range(5):
        scores = table_scores(one, rng, integer=False)
        check_against_brute_force(one, scores, random_predicate(rng))
        m = marginals(one, scores, lambda r, l: True)
        assert m.boundary == ()
        assert set(m.first_segment) <= {(1, "x"), (1, "y")}


def test_e2_tie_order_is_lexicographic_and_stable() -> None:
    # Index order deliberately disagrees with key order.
    nodes = [
        bos(),
        Node(0, 2, "X", 5, 5, 0, 0),  # 1
        Node(0, 2, "W", 7, 7, 0, 0),  # 2
        Node(0, 2, "W", 6, 9, 0, 0),  # 3: same surface, smaller lid
        Node(1, 2, "b", 1, 1, 0, 0),  # 4
        Node(0, 1, "a", 1, 1, 0, 0),  # 5
        eos(2),
    ]
    lat = Lattice("ab", nodes)
    zero = LatticeScores(node=tuple(0.0 for _ in nodes), edge=lambda a, b: 0.0)
    expected = [(0, 5, 4, 6), (0, 3, 6), (0, 2, 6), (0, 1, 6)]
    assert nbest(lat, zero, 10) == expected
    assert viterbi(lat, zero) == expected[0]
    for _ in range(5):
        assert nbest(lat, zero, 10) == expected
        assert nbest(lat, zero, 2) == expected[:2]
        assert viterbi(lat, zero) == expected[0]
    assert [path_order_key(lat, p) for p in expected] == sorted(path_order_key(lat, p) for p in expected)

    # Score still dominates the tie order.
    boosted = LatticeScores(node=tuple(1.0 if i == 1 else 0.0 for i in range(len(nodes))), edge=lambda a, b: 0.0)
    assert nbest(lat, boosted, 10) == [(0, 1, 6), (0, 5, 4, 6), (0, 3, 6), (0, 2, 6)]

    # Gold ties use the same order: both 'ab'-surface segmentations tie.
    gold_lat = Lattice("ab", [bos(), Node(0, 2, "ab", 3, 3, 0, 0), Node(0, 1, "a", 1, 1, 0, 0), Node(1, 2, "b", 1, 1, 0, 0), eos(2)])
    gzero = LatticeScores(node=(0.0,) * 5, edge=lambda a, b: 0.0)
    gold = gold_paths(gold_lat, "ab")
    assert gold is not None
    assert best_gold_path(gold_lat, gold, gzero) == ((0, 0), (2, 1), (3, 2), (4, 2))


def test_e4_nbest_more_than_paths_and_n1() -> None:
    rng = random.Random(4)
    for _ in range(50):
        lat = random_lattice(rng)
        paths = all_paths(lat)
        if not paths:
            continue
        scores = table_scores(lat, rng, integer=True)
        got = nbest(lat, scores, len(paths) + 7)
        assert len(got) == len(paths)
        assert len(set(got)) == len(got)
        assert set(got) == set(paths)
        assert nbest(lat, scores, 1) == [viterbi(lat, scores)]
    lat = Lattice("", [bos(), eos(0)])
    for bad in (0, -1):
        with pytest.raises(ValueError):
            nbest(lat, LatticeScores(node=(0.0, 0.0), edge=lambda a, b: 0.0), bad)


def _index(entries: list[DictEntry]) -> dict[str, list[DictEntry]]:
    out: dict[str, list[DictEntry]] = {}
    for e in entries:
        out.setdefault(e.key, []).append(e)
    return out


def _built(original: str, entries: list[DictEntry]) -> Lattice:
    return build_lattice(NORMALIZER.normalize(original), original, _index(entries), LatticeConfig(unk_pos_id=UNK))


def test_gold_partition_uses_state_edges_not_node_projection() -> None:
    entries = [
        DictEntry("か", 1, 1, 1, "x"),
        DictEntry("か", 1, 1, 2, "xx"),
        DictEntry("し", 1, 1, 1, "x"),
        DictEntry("き", 1, 1, 1, "x"),
        DictEntry("き", 1, 1, 2, "xx"),
    ]
    lat = _built("かしき", entries)
    rng = random.Random(9)
    scores = table_scores(lat, rng, integer=False)
    gold = check_gold(lat, "xxxx", scores)
    assert gold is not None

    # Forward over the node-level projection admits the extra x+x+x path.
    succ: dict[int, list[int]] = {}
    for a, b in gold.edges:
        succ.setdefault(a, []).append(b)
    node_level = []

    def walk(path: tuple[int, ...]) -> None:
        if path[-1] == len(lat.nodes) - 1:
            node_level.append(path)
            return
        for b in succ.get(path[-1], []):
            walk(path + (b,))

    walk((0,))
    assert len(node_level) > len(list(gold.paths()))
    projected = bf_lse([bf_score(scores, p) for p in node_level])
    assert abs(gold_log_partition(lat, gold, scores) - projected) > 1e-6

    no_states = GoldDag(node_ids=gold.node_ids, edges=gold.edges)
    with pytest.raises(ValueError):
        gold_log_partition(lat, no_states, scores)
    with pytest.raises(ValueError):
        best_gold_path(lat, no_states, scores)


def test_gold_on_seeded_random_lattices_matches_brute_force() -> None:
    rng = random.Random(1213)
    checked = 0
    for _ in range(300):
        lat = random_lattice(rng)
        scores = table_scores(lat, rng, integer=rng.random() < 0.5)
        outputs = {"", "x", "xx", "xxx", "xy"}
        paths = all_paths(lat)
        if paths:
            outputs.add("".join(lat.nodes[i].surface for i in rng.choice(paths)))
        for output in sorted(outputs):
            if check_gold(lat, output, scores) is not None:
                checked += 1
    assert checked > 100


def test_neural_free_scores_values() -> None:
    matrix = ConnectionMatrix(np.array([[0, 5, 7], [11, 13, 17], [19, 23, 29]], dtype=np.int32))
    lat = Lattice("ab", [bos(), Node(0, 1, "A", 1, 2, 100, 0), Node(1, 2, "B", 2, 1, 40, 0), eos(2)])
    scores = neural_free_scores(lat, matrix, 0.5, 0.25)
    assert scores.node == (-0.0, -50.0, -20.0, -0.0)
    assert scores.edge(0, 1) == -0.25 * matrix.cost(0, 1)
    assert scores.edge(1, 2) == -0.25 * matrix.cost(2, 2)
    assert scores.edge(2, 3) == -0.25 * matrix.cost(1, 0)
    for a in range(4):
        for b in range(4):
            assert scores.edge(a, b) == -0.25 * matrix.cost(lat.nodes[a].rid, lat.nodes[b].lid)
    assert path_score(lat, scores, (0, 1, 2, 3)) == -50.0 - 20.0 - 0.25 * (5 + 29 + 11)
