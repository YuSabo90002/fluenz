"""Load the Mozc OSS dictionary, connection cost matrix, and id.def.

Formats (Mozc commit pinned in ``lattice_scorer.dict.fetch.MOZC_COMMIT``):

- ``dictionary0[0-9].txt``: TSV ``key lid rid cost value`` with an optional
  6th column whose only value is ``SPELLING_CORRECTION``; those rows are
  skipped and counted.
- ``connection_single_column.txt``: first line ``N``, then N*N integers;
  value index ``i`` maps to ``rid_prev = i // N``, ``lid_next = i % N``.
- ``id.def``: ``id POS-string`` per line; id 0 is ``BOS/EOS``.

Malformed lines raise ``ValueError`` naming the file and line number.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

DICTIONARY_FILES: tuple[str, ...] = tuple(f"dictionary0{i}.txt" for i in range(10))
CONNECTION_FILE = "connection_single_column.txt"
ID_DEF_FILE = "id.def"
SPELLING_CORRECTION = "SPELLING_CORRECTION"

#: Exact id.def POS string for 名詞,一般 at the pinned Mozc commit.
UNKNOWN_POS_LABEL: str = "名詞,一般,*,*,*,*,*"


@dataclass(frozen=True, slots=True)
class DictEntry:
    key: str
    lid: int
    rid: int
    cost: int
    surface: str


class ConnectionMatrix:
    """Mozc connection costs; ``cost(rid_prev, lid_next)`` reads index ``rid_prev * N + lid_next``."""

    def __init__(self, matrix: np.ndarray) -> None:
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"connection matrix must be square, got shape {matrix.shape}")
        self.matrix = matrix
        self.size: int = int(matrix.shape[0])

    def cost(self, rid_prev: int, lid_next: int) -> int:
        return int(self.matrix[rid_prev, lid_next])


@dataclass
class MozcDict:
    entries: dict[str, list[DictEntry]]
    connection: ConnectionMatrix
    pos: dict[int, str]
    skipped_spelling_correction: int = 0
    _pos_index: dict[str, list[int]] = field(default_factory=dict, repr=False)

    def pos_id(self, label: str) -> int:
        """Return the unique id whose POS string equals ``label``; KeyError otherwise."""
        if not self._pos_index:
            for i, s in self.pos.items():
                self._pos_index.setdefault(s, []).append(i)
        ids = self._pos_index.get(label, [])
        if len(ids) != 1:
            raise KeyError(f"POS label {label!r} matches {len(ids)} ids in id.def, expected exactly 1")
        return ids[0]


def _lines(path: Path):
    with open(path, encoding="utf-8", newline="") as fh:
        for lineno, raw in enumerate(fh, start=1):
            line = raw.rstrip("\n")
            if line.endswith("\r"):
                line = line[:-1]
            yield lineno, line


def load_connection(path: Path) -> ConnectionMatrix:
    path = Path(path)
    lines = path.read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if not lines:
        raise ValueError(f"{path}: empty connection file")
    try:
        n = int(lines[0])
    except ValueError:
        raise ValueError(f"{path}:1: malformed size line {lines[0]!r}") from None
    if n <= 0:
        raise ValueError(f"{path}:1: size must be positive, got {n}")
    expected = n * n
    if len(lines) - 1 != expected:
        raise ValueError(f"{path}: expected {expected} cost lines after size {n}, got {len(lines) - 1}")
    values = np.empty(expected, dtype=np.int32)
    for i, text in enumerate(lines[1:]):
        try:
            values[i] = int(text)
        except (ValueError, OverflowError):
            raise ValueError(f"{path}:{i + 2}: malformed cost line {text!r}") from None
    return ConnectionMatrix(values.reshape(n, n))


def load_id_def(path: Path) -> dict[int, str]:
    path = Path(path)
    pos: dict[int, str] = {}
    for lineno, line in _lines(path):
        parts = line.split(" ", 1)
        if len(parts) != 2 or not parts[1]:
            raise ValueError(f"{path}:{lineno}: malformed id.def line {line!r}")
        try:
            pid = int(parts[0])
        except ValueError:
            raise ValueError(f"{path}:{lineno}: malformed id {parts[0]!r}") from None
        if pid in pos:
            raise ValueError(f"{path}:{lineno}: duplicate id {pid}")
        pos[pid] = parts[1]
    if not pos:
        raise ValueError(f"{path}: empty id.def")
    return pos


def load_dictionary(
    paths: list[Path], key_normalizer: Callable[[str], str] | None = None
) -> tuple[dict[str, list[DictEntry]], int]:
    """Load dictionary TSV files; return (entries keyed by key, skipped SPELLING_CORRECTION rows)."""
    entries: dict[str, list[DictEntry]] = {}
    skipped = 0
    for path in paths:
        path = Path(path)
        for lineno, line in _lines(path):
            cols = line.split("\t")
            if len(cols) == 6:
                if cols[5] != SPELLING_CORRECTION:
                    raise ValueError(f"{path}:{lineno}: unknown 6th column {cols[5]!r}")
                skipped += 1
                continue
            if len(cols) != 5:
                raise ValueError(f"{path}:{lineno}: expected 5 or 6 tab-separated columns, got {len(cols)}")
            key, lid_s, rid_s, cost_s, surface = cols
            if not key or not surface:
                raise ValueError(f"{path}:{lineno}: empty key or value in {line!r}")
            try:
                lid, rid, cost = int(lid_s), int(rid_s), int(cost_s)
            except ValueError:
                raise ValueError(f"{path}:{lineno}: non-integer lid/rid/cost in {line!r}") from None
            if key_normalizer is not None:
                key = key_normalizer(key)
            entries.setdefault(key, []).append(DictEntry(key, lid, rid, cost, surface))
    return entries, skipped


def load_mozc(mozc_dir: Path, key_normalizer: Callable[[str], str] | None = None) -> MozcDict:
    mozc_dir = Path(mozc_dir)
    pos = load_id_def(mozc_dir / ID_DEF_FILE)
    connection = load_connection(mozc_dir / CONNECTION_FILE)
    if connection.size != len(pos):
        raise ValueError(
            f"{mozc_dir}: connection size {connection.size} does not match {len(pos)} ids in {ID_DEF_FILE}"
        )
    entries, skipped = load_dictionary([mozc_dir / name for name in DICTIONARY_FILES], key_normalizer)
    logger.info("skipped %d %s dictionary rows", skipped, SPELLING_CORRECTION)
    return MozcDict(entries=entries, connection=connection, pos=pos, skipped_spelling_correction=skipped)
