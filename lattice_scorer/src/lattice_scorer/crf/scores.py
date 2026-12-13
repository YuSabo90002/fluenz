"""Path scores over a lattice (spec §7.4, §8.1).

A path's score is the sum of its node scores plus the edge scores of its
consecutive node pairs. The neural-free mode (the Mozc-equivalent baseline,
SYNTHESIS Settled "Neural-free scoring") uses

    node_score = -beta * mozc_cost
    edge_score = -alpha * conn_cost[prev.rid][next.lid]

with beta = alpha one shared value fitted later on a dev split. With
beta = alpha > 0 every ranking (Viterbi, N-best, best gold path) is invariant
to the shared scale, so callers may rank with ``beta = alpha = 1.0``, whose
float64 sums of integer costs are exact.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from lattice_scorer.dict.loader import ConnectionMatrix
from lattice_scorer.lattice.node import Lattice


@dataclass(frozen=True)
class LatticeScores:
    """``node[i]`` scores ``lattice.nodes[i]``; ``edge(a, b)`` scores the move from node ``a`` to node ``b``."""

    node: tuple[float, ...]
    edge: Callable[[int, int], float]


def neural_free_scores(lattice: Lattice, connection: ConnectionMatrix, beta: float, alpha: float) -> LatticeScores:
    """Mozc costs as scores: ``-beta * cost`` per node, ``-alpha * conn(prev.rid, next.lid)`` per edge."""
    nodes = lattice.nodes
    node = tuple(float(-beta * n.cost) for n in nodes)
    rid = [n.rid for n in nodes]
    lid = [n.lid for n in nodes]

    def edge(a: int, b: int) -> float:
        return float(-alpha * connection.cost(rid[a], lid[b]))

    return LatticeScores(node=node, edge=edge)
