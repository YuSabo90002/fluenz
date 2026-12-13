"""Config-driven reading normalization with a normalized-to-original offset map.

One rule table (default ``lattice_scorer/configs/normalization.yaml``) is
applied identically to Mozc dictionary keys and to dataset readings. The
table is an ordered list of steps; this module only interprets it:

- ``map``: explicit mapping; each key (one or more characters, longest match
  first) becomes exactly one character.
- ``shift``: inclusive code point ranges (``"U+XXXX"``) shifted by ``offset``.
- ``compose``: a base character followed by a mark listed in ``marks`` folds
  into ``tables[marks[mark]][base]``.

Characters no step matches pass through unchanged. Every step emits one
output character per consumed source span, so the result carries offsets:
normalized character ``i`` comes from ``original[offsets[i]:offsets[i + 1]]``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

DEFAULT_RULES_PATH = Path(__file__).resolve().parents[2] / "configs" / "normalization.yaml"


@dataclass(frozen=True)
class NormalizedReading:
    """Normalized text plus offsets into the original string.

    ``len(offsets) == len(text) + 1``; ``offsets[0] == 0``;
    ``offsets[-1] == len(original)``; offsets are non-decreasing.
    """

    text: str
    offsets: tuple[int, ...]


# A step maps a string to (output string, spans) where spans[i] is the
# (start, end) range of the input consumed to produce output character i.
# Spans are contiguous and cover the whole input.
_Spans = list[tuple[int, int]]


class _MapStep:
    def __init__(self, name: str, mapping: Mapping[str, str]) -> None:
        if not mapping:
            raise ValueError(f"step {name!r}: empty mapping")
        table: dict[str, str] = {}
        for src, dst in mapping.items():
            if not isinstance(src, str) or not isinstance(dst, str) or not src or len(dst) != 1:
                raise ValueError(
                    f"step {name!r}: mapping {src!r} -> {dst!r} must map a non-empty "
                    "string to exactly one character"
                )
            table[src] = dst
        self._table = table
        self._lengths = sorted({len(k) for k in table}, reverse=True)

    def apply(self, s: str) -> tuple[str, _Spans]:
        out: list[str] = []
        spans: _Spans = []
        i = 0
        n = len(s)
        while i < n:
            for length in self._lengths:
                if i + length <= n:
                    dst = self._table.get(s[i : i + length])
                    if dst is not None:
                        out.append(dst)
                        spans.append((i, i + length))
                        i += length
                        break
            else:
                out.append(s[i])
                spans.append((i, i + 1))
                i += 1
        return "".join(out), spans


def _codepoint(value: Any, name: str) -> int:
    if isinstance(value, str) and value.upper().startswith("U+"):
        return int(value[2:], 16)
    raise ValueError(f"step {name!r}: code point {value!r} must be written as 'U+XXXX'")


class _ShiftStep:
    def __init__(self, name: str, ranges: list[Mapping[str, Any]]) -> None:
        if not ranges:
            raise ValueError(f"step {name!r}: empty ranges")
        parsed: list[tuple[int, int, int]] = []
        for r in ranges:
            start = _codepoint(r["start"], name)
            end = _codepoint(r["end"], name)
            offset = r["offset"]
            if not isinstance(offset, int) or start > end:
                raise ValueError(f"step {name!r}: invalid range {dict(r)!r}")
            parsed.append((start, end, offset))
        self._ranges = parsed

    def apply(self, s: str) -> tuple[str, _Spans]:
        out: list[str] = []
        for ch in s:
            cp = ord(ch)
            for start, end, offset in self._ranges:
                if start <= cp <= end:
                    ch = chr(cp + offset)
                    break
            out.append(ch)
        return "".join(out), [(i, i + 1) for i in range(len(s))]


class _ComposeStep:
    def __init__(
        self, name: str, marks: Mapping[str, str], tables: Mapping[str, Mapping[str, str]]
    ) -> None:
        if not marks:
            raise ValueError(f"step {name!r}: empty marks")
        pairs: dict[str, str] = {}
        for mark, table_name in marks.items():
            if table_name not in tables:
                raise ValueError(f"step {name!r}: mark {mark!r} names unknown table {table_name!r}")
            for base, composed in tables[table_name].items():
                if len(base) != 1 or len(composed) != 1 or len(mark) != 1:
                    raise ValueError(
                        f"step {name!r}: {base!r} + {mark!r} -> {composed!r} must be single characters"
                    )
                pairs[base + mark] = composed
        self._map = _MapStep(name, pairs)

    def apply(self, s: str) -> tuple[str, _Spans]:
        return self._map.apply(s)


def _build_step(raw: Mapping[str, Any]) -> _MapStep | _ShiftStep | _ComposeStep:
    name = raw.get("name", "<unnamed>")
    kind = raw.get("kind")
    if kind == "map":
        return _MapStep(name, raw.get("mapping") or {})
    if kind == "shift":
        return _ShiftStep(name, raw.get("ranges") or [])
    if kind == "compose":
        return _ComposeStep(name, raw.get("marks") or {}, raw.get("tables") or {})
    raise ValueError(f"step {name!r}: unknown kind {kind!r}")


class Normalizer:
    """Applies an ordered rule table and tracks offsets to the original."""

    def __init__(self, steps: list[Mapping[str, Any]]) -> None:
        self._steps = [_build_step(step) for step in steps]

    def normalize(self, original: str) -> NormalizedReading:
        text = original
        offsets = list(range(len(original) + 1))
        for step in self._steps:
            text, spans = step.apply(text)
            offsets = [offsets[start] for start, _ in spans] + [offsets[-1]]
        return NormalizedReading(text=text, offsets=tuple(offsets))

    def normalize_key(self, key: str) -> str:
        return self.normalize(key).text


def load_normalizer(path: Path = DEFAULT_RULES_PATH) -> Normalizer:
    """Load a rule table (default ``lattice_scorer/configs/normalization.yaml``)."""
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, Mapping) or not isinstance(data.get("steps"), list):
        raise ValueError(f"{path}: expected a mapping with a 'steps' list")
    return Normalizer(data["steps"])
