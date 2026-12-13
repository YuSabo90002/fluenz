"""Lattice nodes and the lattice container (spec §5.2)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Node:
    """One lattice node over normalized reading positions ``[start, end)``.

    BOS and EOS use Mozc id 0 for ``lid``/``rid`` and have ``start == end``.
    """

    start: int
    end: int
    surface: str
    lid: int
    rid: int
    cost: int
    is_unk: int


class Lattice:
    """Nodes over a normalized reading.

    ``nodes[0]`` is BOS ``Node(0, 0, "", 0, 0, 0, 0)`` and ``nodes[-1]`` is EOS
    ``Node(n, n, "", 0, 0, 0, 0)`` with ``n = len(reading)``. A node ``a`` may be
    followed by any node in ``starting_at(a.end)``.

    ``starting_at(pos)`` lists every node index starting at ``pos`` except BOS
    (so EOS appears at ``pos == n``); ``ending_at(pos)`` lists every node index
    ending at ``pos`` except EOS (so BOS appears at ``pos == 0``).
    """

    def __init__(self, reading: str, nodes: list[Node]) -> None:
        n = len(reading)
        if len(nodes) < 2:
            raise ValueError("a lattice needs at least BOS and EOS")
        if nodes[0] != Node(0, 0, "", 0, 0, 0, 0):
            raise ValueError(f"nodes[0] must be BOS, got {nodes[0]!r}")
        if nodes[-1] != Node(n, n, "", 0, 0, 0, 0):
            raise ValueError(f"nodes[-1] must be EOS at {n}, got {nodes[-1]!r}")
        for node in nodes[1:-1]:
            if not 0 <= node.start < node.end <= n:
                raise ValueError(f"node span out of range for reading of length {n}: {node!r}")
        self.reading: str = reading
        self.nodes: list[Node] = nodes
        self._starting: list[list[int]] = [[] for _ in range(n + 1)]
        self._ending: list[list[int]] = [[] for _ in range(n + 1)]
        eos = len(nodes) - 1
        for i, node in enumerate(nodes):
            if i != 0:
                self._starting[node.start].append(i)
            if i != eos:
                self._ending[node.end].append(i)

    @property
    def bos(self) -> int:
        return 0

    @property
    def eos(self) -> int:
        return len(self.nodes) - 1

    def starting_at(self, pos: int) -> list[int]:
        return list(self._starting[pos])

    def ending_at(self, pos: int) -> list[int]:
        return list(self._ending[pos])
