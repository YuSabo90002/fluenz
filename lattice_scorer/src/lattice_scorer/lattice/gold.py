"""Gold-path search over a lattice (spec §6.2 step 5).

A gold path is any BOS->EOS path whose concatenated surfaces equal the output.
All of them are kept (記者 and 記+者 both survive). The search is a forward DP
over states ``(node index, output position after that node)`` in node start
order, pruned so each surface must match the output at the current position,
followed by a backward pass that keeps only states on a complete path. No
virtual nodes are added: a row with no gold path gets ``None``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

from lattice_scorer.lattice.node import Lattice

_State = tuple[int, int]  # (node index, output position after the node)


@dataclass(frozen=True)
class GoldDag:
    """Gold nodes and edges over ``Lattice.nodes`` indices.

    ``node_ids``/``edges`` project the gold paths onto lattice nodes.
    ``paths()`` yields exactly the gold BOS->EOS paths: when one node lies on
    gold paths at two different output positions, the node-level projection
    alone could join a prefix of one path to a suffix of another, so
    ``paths()`` walks the state edges recorded by ``gold_paths`` when present.
    """

    node_ids: frozenset[int]
    edges: frozenset[tuple[int, int]]
    state_edges: frozenset[tuple[_State, _State]] | None = field(default=None, repr=False, compare=False)

    def paths(self) -> Iterator[tuple[int, ...]]:
        if self.state_edges is not None:
            succ: dict[_State, list[_State]] = {}
            has_pred: set[_State] = set()
            states: set[_State] = set()
            for a, b in self.state_edges:
                succ.setdefault(a, []).append(b)
                has_pred.add(b)
                states.update((a, b))
            sources = sorted(s for s in states if s not in has_pred)
            for src in sources:
                yield from _walk(src, succ, lambda s: s[0])
            return
        nsucc: dict[int, list[int]] = {}
        npred: set[int] = set()
        for a, b in self.edges:
            nsucc.setdefault(a, []).append(b)
            npred.add(b)
        for src in sorted(i for i in self.node_ids if i not in npred):
            yield from _walk(src, nsucc, lambda s: s)


def _walk(src, succ, key) -> Iterator[tuple[int, ...]]:
    # Iterative DFS; every source-to-sink path is yielded once.
    stack = [(src, (key(src),))]
    while stack:
        cur, path = stack.pop()
        nxt = succ.get(cur)
        if not nxt:
            yield path
            continue
        for b in sorted(nxt, reverse=True):
            stack.append((b, path + (key(b),)))


def gold_paths(lattice: Lattice, output: str) -> GoldDag | None:
    nodes = lattice.nodes
    bos, eos = 0, len(nodes) - 1
    n = len(lattice.reading)
    m = len(output)

    # Forward: reachable states, processed by node start position. Every
    # non-BOS node has start < end, so all predecessors of a node starting at
    # ``pos`` are final once ``pos`` is reached.
    reach: dict[int, set[int]] = {bos: {0}}
    back: dict[_State, list[_State]] = {}
    for pos in range(n + 1):
        for b in lattice.starting_at(pos):
            node = nodes[b]
            surface = node.surface
            for a in lattice.ending_at(pos):
                for p in reach.get(a, ()):
                    q = p + len(surface)
                    if q > m or output[p:q] != surface:
                        continue
                    if b == eos and q != m:
                        continue
                    reach.setdefault(b, set()).add(q)
                    back.setdefault((b, q), []).append((a, p))

    final = (eos, m)
    if final not in back:
        return None

    # Backward: keep states on some complete path.
    keep: set[_State] = {final}
    state_edges: set[tuple[_State, _State]] = set()
    stack = [final]
    while stack:
        s = stack.pop()
        for prev in back.get(s, ()):
            state_edges.add((prev, s))
            if prev not in keep:
                keep.add(prev)
                stack.append(prev)

    return GoldDag(
        node_ids=frozenset(i for i, _ in keep),
        edges=frozenset((a[0], b[0]) for a, b in state_edges),
        state_edges=frozenset(state_edges),
    )
