"""First-bunsetsu confidence without enumerating prefix surfaces (spec §9, INTENT E3/E4).

``crf.reference.marginals(...).first_segment`` builds a table keyed by every
boundary-free prefix surface, which explodes on long boundary-free lattices.
Calibration only needs one entry of that table: the probability of the
predicted first segment ``(end, surface)``. With the target surface fixed, a
constrained forward pass over states ``(node, matched prefix length of the
target surface)`` gives the numerator in O(nodes x len(surface) x degree).

Semantics equal the reference exactly: a path's bunsetsu boundaries are
``crf.reference.path_boundaries`` (meeting points ``0 < p < n`` where
``is_boundary(rid_prev, lid_next)`` holds); its first segment ends at the
smallest boundary, or at ``n = len(lattice.reading)`` when there is none, and
its surface is the concatenation of the node surfaces inside ``[0, end)``.

N2: ``first_segment`` and ``first_segment_probability`` see only the lattice,
its scores, and the segmenter; gold data enters only ``gold_first_segment``,
which is used for scoring.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from lattice_scorer.crf.reference import (
    NEG_INF,
    _backward,
    _forward,
    _lattice_order,
    best_gold_path,
    logsumexp,
    path_boundaries,
)
from lattice_scorer.crf.scores import LatticeScores
from lattice_scorer.lattice.gold import GoldDag
from lattice_scorer.lattice.node import Lattice


def first_segment(
    lattice: Lattice, path: Sequence[int], is_boundary: Callable[[int, int], bool]
) -> tuple[int, str]:
    """``(end, surface)`` of the path's first bunsetsu: the smallest path boundary (or ``n``) and its node surfaces."""
    bounds = path_boundaries(lattice, tuple(path), is_boundary)
    end = bounds[0] if bounds else len(lattice.reading)
    nodes = lattice.nodes
    surface = "".join(nodes[i].surface for i in path if nodes[i].end <= end)
    return end, surface


def first_segment_probability(
    lattice: Lattice,
    scores: LatticeScores,
    is_boundary: Callable[[int, int], bool],
    end: int,
    surface: str,
) -> float:
    """Probability under ``p(path) = exp(score(path) - log_z)`` that the path's first segment is ``(end, surface)``.

    Equals ``crf.reference.marginals(...).first_segment.get((end, surface), 0.0)``;
    0.0 when ``log_z`` is ``-inf`` or the reading is empty.
    """
    nodes = lattice.nodes
    n = len(lattice.reading)
    if n == 0 or not 0 < end <= n:
        return 0.0
    bos, eos = lattice.bos, lattice.eos
    order = _lattice_order(lattice)
    alpha = _forward(lattice, scores, order)
    log_z = alpha[eos]
    if log_z == NEG_INF:
        return 0.0
    beta = _backward(lattice, scores, order)
    target_len = len(surface)

    # prefix[v][m]: log scores of BOS..v prefixes with no boundary at any
    # meeting point after BOS whose concatenated surface is ``surface[:m]``.
    prefix: dict[int, dict[int, list[float]]] = {}

    def extend(b: int, m: int, x: float) -> None:
        node = nodes[b]
        if node.end > end or not surface.startswith(node.surface, m):
            return
        prefix.setdefault(b, {}).setdefault(m + len(node.surface), []).append(x)

    for b in lattice.starting_at(0):
        extend(b, 0, alpha[bos] + scores.edge(bos, b) + scores.node[b])

    numerator: list[float] = []
    for pos in range(1, end + 1):
        for a in lattice.ending_at(pos):
            table = prefix.get(a)
            if not table:
                continue
            for m, logs in sorted(table.items()):
                val = logsumexp(logs)
                if val == NEG_INF:
                    continue
                complete = pos == end and m == target_len
                for b in lattice.starting_at(pos):
                    x = val + scores.edge(a, b) + scores.node[b]
                    if b == eos:
                        if complete:
                            numerator.append(x)
                    elif is_boundary(nodes[a].rid, nodes[b].lid):
                        if complete:
                            numerator.append(x + beta[b])
                    elif pos < end:
                        extend(b, m, x)
    total = logsumexp(numerator)
    return math.exp(total - log_z) if total != NEG_INF else 0.0


def gold_first_segment(
    lattice: Lattice,
    gold: GoldDag,
    gold_scores: LatticeScores,
    is_boundary: Callable[[int, int], bool],
) -> tuple[int, str]:
    """``first_segment`` of the best gold path under ``gold_scores`` (neural-free; M003 E6); scoring only."""
    gold_nodes = tuple(node for node, _ in best_gold_path(lattice, gold, gold_scores))
    return first_segment(lattice, gold_nodes, is_boundary)
