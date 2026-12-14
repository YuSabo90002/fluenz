"""First-bunsetsu confidence without enumeration (INTENT E3, E4, E5) against the reference table.

``crf.reference.marginals(...).first_segment`` (itself checked against a brute
force in ``test_crf_reference.py``) is the oracle on small lattices. Offline
only: hand-made and seeded random lattices, no Mozc data.
"""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable

import numpy as np

from lattice_scorer.crf.firstseg import first_segment, first_segment_probability, gold_first_segment
from lattice_scorer.crf.reference import log_partition, marginals, viterbi
from lattice_scorer.crf.scores import LatticeScores, neural_free_scores
from lattice_scorer.dict.loader import ConnectionMatrix
from lattice_scorer.lattice.gold import gold_paths
from lattice_scorer.lattice.node import Lattice, Node

TOL = 1e-6


def bos() -> Node:
    return Node(0, 0, "", 0, 0, 0, 0)


def eos(n: int) -> Node:
    return Node(n, n, "", 0, 0, 0, 0)


def table_scores(lat: Lattice, rng: random.Random, integer: bool) -> LatticeScores:
    draw = (lambda: float(rng.randint(-3, 3))) if integer else (lambda: rng.uniform(-3.0, 3.0))
    node = tuple(draw() for _ in lat.nodes)
    edges = {(a, b): draw() for a in range(len(lat.nodes)) for b in range(len(lat.nodes))}
    return LatticeScores(node=node, edge=lambda a, b: edges[(a, b)])


def path_scores(lat: Lattice, preferred: dict[int, float]) -> LatticeScores:
    """Zero edges; node ``i`` scores ``preferred.get(i, 0.0)``."""
    return LatticeScores(node=tuple(preferred.get(i, 0.0) for i in range(len(lat.nodes))), edge=lambda a, b: 0.0)


def random_lattice(rng: random.Random, max_len: int = 6) -> Lattice:
    n = rng.randint(0, max_len)
    body = []
    for _ in range(rng.randint(0, 3 * n + 2) if n else 0):
        s = rng.randrange(n)
        e = rng.randint(s + 1, min(n, s + 3))
        body.append(Node(s, e, rng.choice(["x", "xx", "y", "xy"]), rng.randint(1, 3), rng.randint(1, 3), rng.randint(0, 50), 0))
    if rng.random() < 0.85:
        for s in range(n):
            body.append(Node(s, s + 1, rng.choice(["x", "y"]), rng.randint(1, 3), rng.randint(1, 3), rng.randint(0, 50), 1))
    rng.shuffle(body)
    return Lattice("a" * n, [bos(), *body, eos(n)])


def random_predicate(rng: random.Random) -> Callable[[int, int], bool]:
    table = {(r, l): rng.random() < 0.5 for r in range(4) for l in range(4)}
    return lambda r, l: table[(r, l)]


def kisha() -> Lattice:
    nodes = [
        bos(),
        Node(0, 1, "記", 10, 10, 3, 0),
        Node(0, 3, "記者", 13, 13, 2, 0),
        Node(0, 3, "汽車", 14, 14, 2, 0),
        Node(1, 3, "者", 12, 12, 4, 0),
        Node(1, 2, "シ", 2, 2, 5, 1),
        Node(2, 3, "ャ", 2, 2, 5, 1),
        Node(0, 1, "き", 2, 2, 5, 1),
        eos(3),
    ]
    return Lattice("きしゃ", nodes)


def check_matches_reference(lat: Lattice, scores: LatticeScores, is_boundary: Callable[[int, int], bool]) -> None:
    table = marginals(lat, scores, is_boundary).first_segment
    for (end, surface), want in table.items():
        assert abs(first_segment_probability(lat, scores, is_boundary, end, surface) - want) <= TOL, (end, surface)
    n = len(lat.reading)
    absent = [(n, "zz"), (1, ""), (n + 1, "x"), (0, ""), (max(n, 1), "q" * n)]
    for key in absent:
        if key not in table:
            assert first_segment_probability(lat, scores, is_boundary, *key) == 0.0, key
    if table:
        got = math.fsum(first_segment_probability(lat, scores, is_boundary, *key) for key in table)
        assert abs(got - 1.0) <= TOL


def test_e3_confidence_matches_reference_without_enumeration() -> None:
    rng = random.Random(20261214)
    lat = kisha()
    predicates = [lambda r, l: r != 10, lambda r, l: True, lambda r, l: False, lambda r, l: l == 12]
    for integer in (True, False):  # integer scores produce exact ties
        for pred in predicates:
            check_matches_reference(lat, table_scores(lat, rng, integer), pred)
    for _ in range(300):
        lat = random_lattice(rng)
        check_matches_reference(lat, table_scores(lat, rng, integer=rng.random() < 0.5), random_predicate(rng))
    matrix = ConnectionMatrix(np.array([[rng.randint(-20, 200) for _ in range(4)] for _ in range(4)], dtype=np.int32))
    for _ in range(100):
        lat = random_lattice(rng)
        check_matches_reference(lat, neural_free_scores(lat, matrix, 0.0009, 0.0009), random_predicate(rng))

    # Long boundary-free lattice: the reference table would hold 3**60 prefix
    # surfaces; the constrained pass stays bounded.
    n = 60
    body = [Node(s, s + 1, c, 1, 1, rng.randint(0, 50), 0) for s in range(n) for c in "xyz"]
    body += [Node(s, s + 2, c, 1, 1, rng.randint(0, 50), 0) for s in range(n - 1) for c in ("xy", "zz")]
    long_lat = Lattice("a" * n, [bos(), *body, eos(n)])
    scores = table_scores(long_lat, rng, integer=False)
    never = lambda r, l: False  # noqa: E731
    started = time.perf_counter()
    path = viterbi(long_lat, scores)
    end, surface = first_segment(long_lat, path, never)
    p = first_segment_probability(long_lat, scores, never, end, surface)
    elapsed = time.perf_counter() - started
    assert end == n and len(surface) >= n // 2
    assert 0.0 < p <= 1.0
    assert elapsed < 1.0, elapsed


def test_e4_gold_and_predicted_first_segment() -> None:
    nodes = [
        bos(),
        Node(0, 1, "X", 1, 1, 10, 0),  # 1
        Node(1, 3, "Y", 2, 2, 10, 0),  # 2
        Node(0, 3, "XY", 3, 3, 5, 0),  # 3
        Node(0, 2, "X", 4, 4, 10, 0),  # 4
        Node(2, 3, "Y", 2, 2, 10, 0),  # 5
        Node(0, 1, "Z", 5, 5, 0, 0),  # 6
        eos(3),
    ]
    lat = Lattice("abc", nodes)
    always = lambda r, l: True  # noqa: E731
    gold = gold_paths(lat, "XY")
    assert gold is not None and len(list(gold.paths())) == 3

    # Neural-free gold scores prefer the single node "XY" (cost 5 < 10 + 10).
    nf = neural_free_scores(lat, ConnectionMatrix(np.zeros((6, 6), dtype=np.int32)), 1.0, 1.0)
    assert gold_first_segment(lat, gold, nf, always) == (3, "XY")
    # Other scores would pick another gold path; the supplied scores decide.
    assert gold_first_segment(lat, gold, path_scores(lat, {1: 5.0, 2: 5.0}), always) == (1, "X")
    assert gold_first_segment(lat, gold, path_scores(lat, {4: 5.0, 5: 5.0}), always) == (2, "X")

    # Prediction: the Viterbi path's first segment, from model scores alone (N2).
    model = path_scores(lat, {6: 9.0, 2: 1.0})
    predicted_path = viterbi(lat, model)
    assert predicted_path == (0, 6, 2, 7)
    predicted = first_segment(lat, predicted_path, always)
    assert predicted == (1, "Z")
    # Correct only when both end and surface match.
    gold_x1 = gold_first_segment(lat, gold, path_scores(lat, {1: 5.0, 2: 5.0}), always)
    gold_x2 = gold_first_segment(lat, gold, path_scores(lat, {4: 5.0, 5: 5.0}), always)
    assert predicted[0] == gold_x1[0] and predicted != gold_x1  # same end, other surface
    assert gold_x1[1] == gold_x2[1] and gold_x1 != gold_x2  # same surface, other end
    assert first_segment(lat, (0, 1, 2, 7), always) == gold_x1

    check_matches_reference(lat, model, always)
    check_matches_reference(lat, nf, always)


def test_e5_single_segment_path_and_no_path() -> None:
    lat = kisha()
    never = lambda r, l: False  # noqa: E731
    scores = table_scores(lat, random.Random(3), integer=False)
    # Single node path: the whole reading is the first segment.
    assert first_segment(lat, (0, 2, 8), never) == (3, "記者")
    assert first_segment(lat, (0, 2, 8), lambda r, l: True) == (3, "記者")
    # Multi-node path with no boundary is one segment too.
    assert first_segment(lat, (0, 7, 5, 6, 8), never) == (3, "きシャ")
    want = marginals(lat, scores, never).first_segment
    for key in ((3, "記者"), (3, "きシャ"), (3, "記シャ"), (3, "汽車")):
        assert abs(first_segment_probability(lat, scores, never, *key) - want[key]) <= TOL

    # No BOS->EOS path: log_z = -inf gives 0.0.
    broken = Lattice("abc", [bos(), Node(0, 1, "x", 1, 1, 0, 0), Node(2, 3, "y", 1, 1, 0, 0), eos(3)])
    zero = LatticeScores(node=(0.0,) * 4, edge=lambda a, b: 0.0)
    assert log_partition(broken, zero) == float("-inf")
    assert first_segment_probability(broken, zero, never, 3, "xy") == 0.0
    assert first_segment_probability(broken, zero, never, 1, "x") == 0.0

    # Empty reading: no first segment.
    empty = Lattice("", [bos(), eos(0)])
    assert first_segment(empty, (0, 1), never) == (0, "")
    assert first_segment_probability(empty, LatticeScores(node=(0.0, 0.0), edge=lambda a, b: 0.0), never, 0, "") == 0.0
