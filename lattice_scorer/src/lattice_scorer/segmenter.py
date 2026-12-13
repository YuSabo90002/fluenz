"""Simplified bunsetsu segmenter applying Mozc ``segmenter.def`` over id.def POS.

Spec §8.2: grouping word nodes into bunsetsu follows Mozc's segmenter rules
(``src/data/rules/segmenter.def``); SYNTHESIS Settled "Segmenter": first
match over the left node's rid POS and the right node's lid POS from id.def,
BOS/EOS always a boundary, default true, no ``special_pos.def``.

Source: ``segmenter.def`` and ``id.def`` from Mozc commit
``40437a0731f6b358a5478b74f346e8c121c37342`` (fetched by
``python -m lattice_scorer.dict.fetch``). Pattern semantics follow Mozc's
generator at that commit, ``src/converter/gen_segmenter_code.py``
(``PatternToRegexp`` / ``GetRange``):

- A rule line is ``left right result``, split on whitespace runs (some lines
  use two or more spaces). Lines that are blank or start with ``#`` are
  skipped. ``result`` is ``true``/``false``, case-insensitive.
- A pattern of exactly ``*`` matches every id. Any other pattern is a Python
  regular expression with every ``*`` replaced by ``[^,]+``, applied with
  ``re.match`` to the whole id.def POS string. Matching is therefore a
  string-prefix match: ``名詞,数`` matches ``名詞,数,アラビア数字,...``,
  ``名詞,接尾`` also matches ``名詞,接尾可能,...``, and ``(a|b)``, ``^``,
  ``$`` and a trailing comma keep their regex meaning.
- ``is_boundary(rid, lid)`` is True when either id is 0 (BOS/EOS);
  otherwise the first rule whose left pattern matches ``pos[rid]`` and whose
  right pattern matches ``pos[lid]`` decides; no match means True.

Differences from Mozc's segmenter:

- ``special_pos.def`` is not loaded, so its extra POS ids (beyond id.def)
  have no decisions here; lattice nodes only carry id.def ids.
- Mozc's generator aborts when a pattern matches no POS string; this module
  does not. Every non-default rule matching at least one POS is checked in
  ``tests/test_segmenter.py`` against the real file instead.
- Mozc compiles the rules into id ranges over the POS strings in sorted
  order. This module tests every id directly, which gives the same result
  because id.def at the pinned commit is sorted by POS string.

Decisions are precomputed into a dense ``(N, N)`` boolean table
(N = max id + 1), so ``is_boundary`` is one array lookup.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MOZC_COMMIT = "40437a0731f6b358a5478b74f346e8c121c37342"


@dataclass(frozen=True)
class SegmenterRule:
    """One parsed ``segmenter.def`` rule and the id.def ids its patterns match."""

    line: int
    left: str
    right: str
    value: bool
    left_ids: frozenset[int]
    right_ids: frozenset[int]


def _pattern_to_regexp(pattern: str) -> str:
    # Mozc gen_segmenter_code.py PatternToRegexp.
    return pattern.replace("*", "[^,]+")


def _match_ids(pattern: str, pos: Mapping[int, str], where: str) -> frozenset[int]:
    if pattern == "*":
        return frozenset(pos)
    try:
        regex = re.compile(_pattern_to_regexp(pattern))
    except re.error as exc:
        raise ValueError(f"{where}: invalid pattern {pattern!r}: {exc}") from None
    return frozenset(i for i, s in pos.items() if regex.match(s))


class Segmenter:
    """Bunsetsu boundary decisions between adjacent nodes."""

    def __init__(self, rules: tuple[SegmenterRule, ...], pos: Mapping[int, str]) -> None:
        if not pos:
            raise ValueError("empty POS table")
        if min(pos) < 0:
            raise ValueError(f"negative POS id {min(pos)}")
        size = max(pos) + 1
        table = np.ones((size, size), dtype=bool)
        decided = np.zeros((size, size), dtype=bool)
        for rule in rules:
            left = np.zeros(size, dtype=bool)
            left[list(rule.left_ids)] = True
            right = np.zeros(size, dtype=bool)
            right[list(rule.right_ids)] = True
            hit = np.logical_and.outer(left, right) & ~decided
            table[hit] = rule.value
            decided |= hit
        table[0, :] = True
        table[:, 0] = True
        self.rules = rules
        self._table = table

    @property
    def rule_count(self) -> int:
        return len(self.rules)

    def is_boundary(self, rid_prev: int, lid_next: int) -> bool:
        if rid_prev == 0 or lid_next == 0:
            return True
        return bool(self._table[rid_prev, lid_next])


def parse_rules(text: str, pos: Mapping[int, str], source: str = "<string>") -> tuple[SegmenterRule, ...]:
    """Parse ``segmenter.def`` text; malformed lines raise ``ValueError`` naming source:line."""
    rules: list[SegmenterRule] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        where = f"{source}:{lineno}"
        parts = line.split()
        if len(parts) != 3:
            raise ValueError(f"{where}: expected 'left right true|false', got {raw!r}")
        left, right, result = parts
        result = result.lower()
        if result not in ("true", "false"):
            raise ValueError(f"{where}: result must be true or false, got {parts[2]!r}")
        rules.append(
            SegmenterRule(
                line=lineno,
                left=left,
                right=right,
                value=result == "true",
                left_ids=_match_ids(left, pos, where),
                right_ids=_match_ids(right, pos, where),
            )
        )
    return tuple(rules)


def load_segmenter(segmenter_def: Path, pos: Mapping[int, str]) -> Segmenter:
    """Load ``segmenter_def`` against ``pos`` (``MozcDict.pos``: id.def id -> POS string)."""
    text = Path(segmenter_def).read_text(encoding="utf-8")
    return Segmenter(parse_rules(text, pos, str(segmenter_def)), pos)
