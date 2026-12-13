"""Build a reading lattice from dictionary entries (spec §5).

- Dictionary nodes: every start position and every length up to
  ``max_word_len``; per span ``(start, end)`` only the ``topk_per_span``
  lowest-cost entries survive (§5.4, ties keep dictionary order).
- Unknown nodes (§5.3, never pruned), only over all-kana spans, where kana
  means hiragana U+3041-U+3096 plus ー (U+30FC) after normalization: at each
  kana start a 1-character hiragana node and a 1-character katakana node
  (``unk_char_cost``), and a whole-span katakana node for every all-kana span
  of length 2..``unk_max_len`` (``unk_span_cost``). Length 1 is the
  1-character katakana node itself, as in Mozc, which only adds the
  whole-span node when the run is longer than one character. A node whose
  surface would repeat another unknown node on the same span (ー is its own
  katakana form) is emitted once.
- Identity nodes (SYNTHESIS "Digit, symbol, ASCII, and space characters in
  readings"): at each non-kana start one 1-character pass-through node whose
  surface is the original text of that position via the offset map
  (``identity_cost``).

Unknown and identity nodes carry ``is_unk=1`` and ``lid == rid ==
unk_pos_id``. No number, kansuji, suffix, romaji, or English-word candidates
are generated and no virtual gold nodes are added.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from lattice_scorer.dict.loader import DictEntry
from lattice_scorer.lattice.node import Lattice, Node
from lattice_scorer.normalize import NormalizedReading

#: Mozc ``kMaxCost`` at commit 40437a0731f6b358a5478b74f346e8c121c37342,
#: src/converter/immutable_converter.cc line 87 (``constexpr int kMaxCost = 32767;``).
#: AddCharacterTypeBasedNodes there gives 1-character nodes ``kMaxCost`` and
#: same-type runs ``kMaxCost / 2``.
MOZC_K_MAX_COST: int = 32767

_HIRA_FIRST = 0x3041
_HIRA_LAST = 0x3096
_PROLONGED = "ー"
_HIRA_TO_KATA = 0x60


@dataclass(frozen=True, slots=True)
class LatticeConfig:
    unk_pos_id: int
    max_word_len: int = 16
    topk_per_span: int = 32
    unk_max_len: int = 8
    unk_char_cost: int = MOZC_K_MAX_COST
    identity_cost: int = MOZC_K_MAX_COST
    unk_span_cost: int = MOZC_K_MAX_COST // 2

    def __post_init__(self) -> None:
        for name in ("max_word_len", "topk_per_span", "unk_max_len"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"LatticeConfig.{name} must be a positive int, got {value!r}")
        if not isinstance(self.unk_pos_id, int) or self.unk_pos_id < 0:
            raise ValueError(f"LatticeConfig.unk_pos_id must be a non-negative int, got {self.unk_pos_id!r}")


def is_kana(ch: str) -> bool:
    """True for hiragana U+3041-U+3096 and ー (U+30FC)."""
    return ch == _PROLONGED or _HIRA_FIRST <= ord(ch) <= _HIRA_LAST


def to_katakana(text: str) -> str:
    """Hiragana U+3041-U+3096 to katakana; ー and everything else unchanged."""
    return "".join(
        chr(ord(c) + _HIRA_TO_KATA) if _HIRA_FIRST <= ord(c) <= _HIRA_LAST else c for c in text
    )


def _check_reading(reading: NormalizedReading, original: str) -> None:
    offsets = reading.offsets
    if len(offsets) != len(reading.text) + 1:
        raise ValueError(f"offsets length {len(offsets)} != len(text) + 1 = {len(reading.text) + 1}")
    if offsets[0] != 0 or offsets[-1] != len(original):
        raise ValueError(f"offsets must run from 0 to len(original) = {len(original)}, got {offsets!r}")
    if any(a > b for a, b in zip(offsets, offsets[1:])):
        raise ValueError(f"offsets must be non-decreasing, got {offsets!r}")


def build_lattice(
    reading: NormalizedReading,
    original: str,
    entries: Mapping[str, Sequence[DictEntry]],
    config: LatticeConfig,
) -> Lattice:
    _check_reading(reading, original)
    text = reading.text
    n = len(text)
    unk = config.unk_pos_id
    kana = [is_kana(c) for c in text]

    nodes: list[Node] = [Node(0, 0, "", 0, 0, 0, 0)]
    for start in range(n):
        # Length of the all-kana run beginning at ``start``.
        run = 0
        while start + run < n and kana[start + run]:
            run += 1
        for end in range(start + 1, min(n, start + config.max_word_len) + 1):
            found = entries.get(text[start:end], ())
            ranked = sorted(found, key=lambda e: e.cost)[: config.topk_per_span]
            for e in ranked:
                nodes.append(Node(start, end, e.surface, e.lid, e.rid, e.cost, 0))
        # Unknown and identity nodes, never pruned.
        if kana[start]:
            ch = text[start]
            surfaces = [ch]
            kata = to_katakana(ch)
            if kata != ch:
                surfaces.append(kata)
            for s in surfaces:
                nodes.append(Node(start, start + 1, s, unk, unk, config.unk_char_cost, 1))
            for length in range(2, min(run, config.unk_max_len) + 1):
                end = start + length
                nodes.append(Node(start, end, to_katakana(text[start:end]), unk, unk, config.unk_span_cost, 1))
        else:
            surface = original[reading.offsets[start] : reading.offsets[start + 1]]
            nodes.append(Node(start, start + 1, surface, unk, unk, config.identity_cost, 1))

    # Keep nodes grouped by start, then end (dictionary before unknown per span).
    body = sorted(nodes[1:], key=lambda node: (node.start, node.end, node.is_unk))
    return Lattice(text, [nodes[0], *body, Node(n, n, "", 0, 0, 0, 0)])
