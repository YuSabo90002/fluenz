"""Exact float64 reference lattice CRF (spec §7.4-§8.2).

The oracle for the batched torch forward and the future Rust port: clear
Python, exact dynamic programs in log space, no sampling or approximation
(SYNTHESIS Settled "CRF loss"). A path is a ``tuple[int, ...]`` of
``Lattice.nodes`` indices from BOS ``0`` to EOS ``len(nodes) - 1``; the lattice
has no edge list, node ``a`` connects to every node in
``lattice.starting_at(nodes[a].end)``. A path's score is the sum of its node
scores plus the edge scores of its consecutive pairs (``LatticeScores``).

- ``log_partition``/``marginals``: forward/backward in reading-position order
  over ``Lattice.starting_at``/``ending_at``. Unreachable nodes stay at
  ``-inf`` and never produce NaN.
- ``gold_log_partition``/``best_gold_path``: the numerator walks
  ``GoldDag.state_edges`` (states ``(node index, output position after that
  node)``) only, never the node-level ``GoldDag.edges`` projection, which
  over-admits paths when one node lies on gold paths at two output positions
  (SYNTHESIS Settled "Gold-restricted numerator").
- ``viterbi``/``nbest``: exact k-best Viterbi. Ranking is score descending,
  ties by ``path_order_key`` (INTENT E2): per node ``(start, end, surface,
  lid, rid, index)`` in path order, compared lexicographically. Two prefixes
  ending at the same node first differ at a position both have, so that order
  is decided by the prefixes and each node's top-k list extends exactly.

Ties are exact float comparisons of left-to-right sums, so exact tie order
needs exactly representable sums. With ``beta = alpha > 0`` every ranking
(Viterbi, N-best, best gold path) is invariant to the shared scale, so callers
may rank neural-free scores with ``beta = alpha = 1.0``, whose float64 sums of
integer Mozc costs are exact.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Hashable, Iterable, Sequence
from dataclasses import dataclass

from lattice_scorer.crf.scores import LatticeScores
from lattice_scorer.lattice.gold import GoldDag
from lattice_scorer.lattice.node import Lattice

NEG_INF = float("-inf")

_NodeKey = tuple[int, int, str, int, int, int]
_Entry = tuple[float, tuple[_NodeKey, ...], tuple]  # (score, order key, vertices)


@dataclass(frozen=True)
class Marginals:
    """Posterior quantities under ``p(path) = exp(score(path) - log_z)``.

    ``node[i]``: probability that node ``i`` is on the path.
    ``boundary[p - 1]``: probability that ``p`` is in ``path_boundaries`` for
    ``p`` in ``1 .. n - 1`` (empty when ``n <= 1``).
    ``first_segment[(end, surface)]``: probability that the first bunsetsu
    spans ``[0, end)`` with concatenated node surfaces ``surface``; it ends at
    the smallest path boundary, or at ``n`` when there is none (empty when
    ``n == 0``). ``n = len(lattice.reading)``.
    """

    log_z: float
    node: tuple[float, ...]
    boundary: tuple[float, ...]
    first_segment: dict[tuple[int, str], float]


def logsumexp(values: Iterable[float]) -> float:
    """float64 log(sum(exp(v))); ``-inf`` for no values or all ``-inf``."""
    vals = list(values)
    if not vals:
        return NEG_INF
    m = max(vals)
    if m == NEG_INF or m == math.inf:
        return m
    return m + math.log(math.fsum(math.exp(v - m) for v in vals))


def path_order_key(lattice: Lattice, path: tuple[int, ...]) -> tuple[_NodeKey, ...]:
    """``(start, end, surface, lid, rid, i)`` per node index ``i`` on the path; smaller ranks first among ties."""
    return tuple(_node_key(lattice, i) for i in path)


def _node_key(lattice: Lattice, i: int) -> _NodeKey:
    n = lattice.nodes[i]
    return (n.start, n.end, n.surface, n.lid, n.rid, i)


def path_score(lattice: Lattice, scores: LatticeScores, path: tuple[int, ...]) -> float:
    """Sum of the path's node scores plus the edge scores of its consecutive pairs."""
    terms = [scores.node[i] for i in path]
    terms.extend(scores.edge(a, b) for a, b in zip(path, path[1:]))
    return math.fsum(terms)


def path_boundaries(
    lattice: Lattice, path: tuple[int, ...], is_boundary: Callable[[int, int], bool]
) -> tuple[int, ...]:
    """Ascending reading positions ``0 < p < n`` where consecutive nodes meet and ``is_boundary(rid, lid)`` holds."""
    nodes = lattice.nodes
    n = len(lattice.reading)
    out = []
    for a, b in zip(path, path[1:]):
        p = nodes[a].end
        if 0 < p < n and is_boundary(nodes[a].rid, nodes[b].lid):
            out.append(p)
    return tuple(out)


# ---------------------------------------------------------------------------
# Lattice order


def _lattice_order(lattice: Lattice) -> list[int]:
    """BOS, then every other node grouped by start position (predecessors first)."""
    order = [lattice.bos]
    for pos in range(len(lattice.reading) + 1):
        order.extend(lattice.starting_at(pos))
    return order


def _forward(lattice: Lattice, scores: LatticeScores, order: list[int]) -> list[float]:
    """``alpha[v]``: log-sum of scores of BOS->v prefixes, including ``node[v]``."""
    nodes = lattice.nodes
    alpha = [NEG_INF] * len(nodes)
    alpha[lattice.bos] = scores.node[lattice.bos]
    for v in order[1:]:
        preds = lattice.ending_at(nodes[v].start)
        alpha[v] = scores.node[v] + logsumexp(alpha[u] + scores.edge(u, v) for u in preds)
    return alpha


def _backward(lattice: Lattice, scores: LatticeScores, order: list[int]) -> list[float]:
    """``beta[v]``: log-sum of scores of v->EOS suffixes, excluding ``node[v]``."""
    nodes = lattice.nodes
    eos = lattice.eos
    beta = [NEG_INF] * len(nodes)
    beta[eos] = 0.0
    for v in reversed(order):
        if v == eos:
            continue
        succ = lattice.starting_at(nodes[v].end)
        beta[v] = logsumexp(scores.edge(v, w) + scores.node[w] + beta[w] for w in succ)
    return beta


def log_partition(lattice: Lattice, scores: LatticeScores) -> float:
    """float64 logsumexp of all BOS->EOS path scores (``-inf`` when there is none)."""
    return _forward(lattice, scores, _lattice_order(lattice))[lattice.eos]


# ---------------------------------------------------------------------------
# k-best over a DAG whose vertices map to lattice nodes


def _rank(entry: _Entry) -> tuple[float, tuple[_NodeKey, ...]]:
    return (-entry[0], entry[1])


def _kbest(
    lattice: Lattice,
    scores: LatticeScores,
    order: Sequence[Hashable],
    preds: Callable[[Hashable], Iterable[Hashable]],
    node_of: Callable[[Hashable], int],
    sources: set,
    sinks: Iterable[Hashable],
    k: int,
) -> list[_Entry]:
    best: dict[Hashable, list[_Entry]] = {}
    for v in order:
        i = node_of(v)
        key_v = _node_key(lattice, i)
        if v in sources:
            best[v] = [(scores.node[i], (key_v,), (v,))]
            continue
        cands = []
        for u in preds(v):
            entries = best.get(u)
            if not entries:
                continue
            e = scores.edge(node_of(u), i)
            for s, key, verts in entries:
                cands.append(((s + e) + scores.node[i], key, verts))
        top = heapq.nsmallest(k, cands, key=_rank)
        best[v] = [(s, key + (key_v,), verts + (v,)) for s, key, verts in top]
    finals = [entry for t in sinks for entry in best.get(t, ())]
    return heapq.nsmallest(k, finals, key=_rank)


def _lattice_kbest(lattice: Lattice, scores: LatticeScores, k: int) -> list[tuple[int, ...]]:
    nodes = lattice.nodes
    order = _lattice_order(lattice)
    found = _kbest(
        lattice,
        scores,
        order,
        lambda v: lattice.ending_at(nodes[v].start),
        lambda v: v,
        {lattice.bos},
        [lattice.eos],
        k,
    )
    return [verts for _, _, verts in found]


def viterbi(lattice: Lattice, scores: LatticeScores) -> tuple[int, ...]:
    """Highest-scoring BOS->EOS path, ties by ``path_order_key``; ``ValueError`` when no path exists."""
    found = _lattice_kbest(lattice, scores, 1)
    if not found:
        raise ValueError("lattice has no BOS->EOS path")
    return found[0]


def nbest(lattice: Lattice, scores: LatticeScores, n: int) -> list[tuple[int, ...]]:
    """Top ``min(n, number of paths)`` distinct paths, score descending, ties by ``path_order_key``."""
    if not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive int, got {n!r}")
    return _lattice_kbest(lattice, scores, n)


# ---------------------------------------------------------------------------
# Gold numerator over GoldDag.state_edges

_State = tuple[int, int]


def _state_graph(gold: GoldDag) -> tuple[list[_State], dict[_State, list[_State]], set[_State], list[_State]]:
    """Topological state order, predecessor lists, sources, and sinks of ``gold.state_edges``."""
    if gold.state_edges is None:
        raise ValueError("GoldDag has no state_edges; build it with gold_paths")
    preds: dict[_State, list[_State]] = {}
    succ: dict[_State, list[_State]] = {}
    states: set[_State] = set()
    for a, b in gold.state_edges:
        preds.setdefault(b, []).append(a)
        succ.setdefault(a, []).append(b)
        states.update((a, b))
    indeg = {s: len(preds.get(s, ())) for s in states}
    sources = {s for s in states if indeg[s] == 0}
    sinks = sorted(s for s in states if s not in succ)
    ready = sorted(sources)
    order: list[_State] = []
    while ready:
        s = ready.pop(0)
        order.append(s)
        for t in sorted(succ.get(s, ())):
            indeg[t] -= 1
            if indeg[t] == 0:
                ready.append(t)
        ready.sort()
    if len(order) != len(states):
        raise ValueError("GoldDag.state_edges has a cycle")
    for s in preds:
        preds[s].sort()
    return order, preds, sources, sinks


def gold_log_partition(lattice: Lattice, gold: GoldDag, scores: LatticeScores) -> float:
    """float64 logsumexp of the scores of exactly the paths of ``gold.paths()``, over ``gold.state_edges``."""
    order, preds, sources, sinks = _state_graph(gold)
    alpha: dict[_State, float] = {}
    for s in order:
        i = s[0]
        if s in sources:
            alpha[s] = scores.node[i]
        else:
            alpha[s] = scores.node[i] + logsumexp(alpha[u] + scores.edge(u[0], i) for u in preds[s])
    return logsumexp(alpha[t] for t in sinks)


def best_gold_path(lattice: Lattice, gold: GoldDag, scores: LatticeScores) -> tuple[tuple[int, int], ...]:
    """Highest-scoring gold path as its states ``(node index, output position after it)``, ties by ``path_order_key``."""
    order, preds, sources, sinks = _state_graph(gold)
    found = _kbest(lattice, scores, order, lambda s: preds.get(s, ()), lambda s: s[0], sources, sinks, 1)
    if not found:
        raise ValueError("GoldDag.state_edges has no complete path")
    return found[0][2]


# ---------------------------------------------------------------------------
# Marginals


def marginals(lattice: Lattice, scores: LatticeScores, is_boundary: Callable[[int, int], bool]) -> Marginals:
    """Node marginals, per-position bunsetsu-break probabilities, and the first-bunsetsu table (exact)."""
    nodes = lattice.nodes
    n = len(lattice.reading)
    bos, eos = lattice.bos, lattice.eos
    order = _lattice_order(lattice)
    alpha = _forward(lattice, scores, order)
    beta = _backward(lattice, scores, order)
    log_z = alpha[eos]

    if log_z == NEG_INF:
        return Marginals(log_z, tuple(0.0 for _ in nodes), tuple(0.0 for _ in range(max(n - 1, 0))), {})

    def prob(log_value: float) -> float:
        return math.exp(log_value - log_z) if log_value != NEG_INF else 0.0

    node_p = tuple(prob(alpha[i] + beta[i]) for i in range(len(nodes)))

    boundary = []
    for p in range(1, n):
        terms = []
        for a in lattice.ending_at(p):
            for b in lattice.starting_at(p):
                if is_boundary(nodes[a].rid, nodes[b].lid):
                    terms.append(alpha[a] + scores.edge(a, b) + scores.node[b] + beta[b])
        boundary.append(prob(logsumexp(terms)))

    # First bunsetsu: ``prefix[v][surface]`` collects log scores of BOS..v
    # prefixes with no boundary at any meeting point after BOS.
    first: dict[tuple[int, str], list[float]] = {}
    if n > 0:
        prefix: dict[int, dict[str, list[float]]] = {}
        for b in lattice.starting_at(0):
            x = alpha[bos] + scores.edge(bos, b) + scores.node[b]
            prefix.setdefault(b, {}).setdefault(nodes[b].surface, []).append(x)
        for pos in range(1, n + 1):
            for a in lattice.ending_at(pos):
                table = prefix.get(a)
                if not table:
                    continue
                for surface, logs in sorted(table.items()):
                    val = logsumexp(logs)
                    for b in lattice.starting_at(pos):
                        x = val + scores.edge(a, b) + scores.node[b]
                        if b == eos:
                            first.setdefault((pos, surface), []).append(x)
                        elif is_boundary(nodes[a].rid, nodes[b].lid):
                            first.setdefault((pos, surface), []).append(x + beta[b])
                        else:
                            prefix.setdefault(b, {}).setdefault(surface + nodes[b].surface, []).append(x)
    first_segment = {}
    for key, logs in first.items():
        total = logsumexp(logs)
        if total != NEG_INF:
            first_segment[key] = prob(total)

    return Marginals(log_z=log_z, node=node_p, boundary=tuple(boundary), first_segment=first_segment)
