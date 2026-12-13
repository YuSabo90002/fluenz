"""Core evaluation metrics (INTENT E5-E8), frozen from M002 for M003's comparison.

- E5 top-N: the first N *distinct surface strings* in N-best order; paths
  whose concatenated surfaces are equal (記者 as one node, 記+者 as two)
  count once. ``distinct_surfaces`` keeps first occurrences in order.
- E6 sentence accuracy: exact string equality of the predicted surface and
  the original ``output``, no normalization. CER is the sum of Unicode
  code-point Levenshtein distances divided by the sum of gold code points.
- E7 区切り (bunsetsu boundary) F1: boundaries are normalized-reading
  positions ``0 < p < n`` (``path_boundaries``). Micro average: precision =
  Σ|pred ∩ gold| / Σ|pred|, recall = Σ|pred ∩ gold| / Σ|gold|,
  F1 = 2·Σ|pred ∩ gold| / (Σ|pred| + Σ|gold|) (the harmonic mean of the two).
  A sentence with no boundary on either side adds nothing to any
  denominator.
- E8: a cell with count 0 reports count 0 and ``n/a`` for every metric; a
  ratio whose denominator is 0 is also ``n/a``.

Everything here is pure and offline; no dataset text leaves these functions.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

NA = "n/a"


def distinct_surfaces(surfaces: Iterable[str], n: int) -> list[str]:
    """The first ``n`` distinct strings of ``surfaces``, in order (E5)."""
    if n < 1:
        raise ValueError(f"n must be positive, got {n!r}")
    out: list[str] = []
    seen: set[str] = set()
    for s in surfaces:
        if s in seen:
            continue
        seen.add(s)
        out.append(s)
        if len(out) == n:
            break
    return out


def exact_match(predicted: str, gold: str) -> bool:
    """E6: the predicted surface equals the original output exactly (no normalization)."""
    return predicted == gold


def levenshtein(a: str, b: str) -> int:
    """Edit distance over Unicode code points (insert, delete, substitute; unit costs)."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


@dataclass(frozen=True)
class RecordScore:
    """Per-sentence tallies; aggregate with ``CellTotals``."""

    top1: bool
    top_n: bool
    edit_distance: int
    gold_chars: int
    pred_boundaries: int
    gold_boundaries: int
    matched_boundaries: int


def boundary_counts(pred: Sequence[int], gold: Sequence[int]) -> tuple[int, int, int]:
    """``(|pred|, |gold|, |pred ∩ gold|)`` over boundary positions (E7)."""
    p, g = set(pred), set(gold)
    return len(p), len(g), len(p & g)


def score_strings(
    top1_surface: str,
    top_n_surfaces: Sequence[str],
    gold_output: str,
    pred_boundaries: Sequence[int],
    gold_boundaries: Sequence[int],
) -> RecordScore:
    """Score one sentence from its predictions and its gold output and boundaries."""
    n_pred, n_gold, n_match = boundary_counts(pred_boundaries, gold_boundaries)
    return RecordScore(
        top1=exact_match(top1_surface, gold_output),
        top_n=any(exact_match(s, gold_output) for s in top_n_surfaces),
        edit_distance=levenshtein(top1_surface, gold_output),
        gold_chars=len(gold_output),
        pred_boundaries=n_pred,
        gold_boundaries=n_gold,
        matched_boundaries=n_match,
    )


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


@dataclass
class CellTotals:
    """Micro totals of one subset x input cell."""

    count: int = 0
    top1: int = 0
    top_n: int = 0
    edit_distance: int = 0
    gold_chars: int = 0
    pred_boundaries: int = 0
    gold_boundaries: int = 0
    matched_boundaries: int = 0

    def add(self, score: RecordScore) -> None:
        self.count += 1
        self.top1 += score.top1
        self.top_n += score.top_n
        self.edit_distance += score.edit_distance
        self.gold_chars += score.gold_chars
        self.pred_boundaries += score.pred_boundaries
        self.gold_boundaries += score.gold_boundaries
        self.matched_boundaries += score.matched_boundaries

    def merge(self, other: CellTotals) -> None:
        for key in self.tallies():
            setattr(self, key, getattr(self, key) + getattr(other, key))

    def tallies(self) -> dict[str, int]:
        return {
            "count": self.count,
            "top1": self.top1,
            "top_n": self.top_n,
            "edit_distance": self.edit_distance,
            "gold_chars": self.gold_chars,
            "pred_boundaries": self.pred_boundaries,
            "gold_boundaries": self.gold_boundaries,
            "matched_boundaries": self.matched_boundaries,
        }

    def metrics(self) -> dict[str, float | None]:
        """Ratios in [0, 1] (CER may exceed 1); None means n/a. Every metric is None when count is 0 (E8)."""
        names = ("top1", "topN", "cer", "boundary_precision", "boundary_recall", "boundary_f1")
        if self.count == 0:
            return dict.fromkeys(names)
        return {
            "top1": _ratio(self.top1, self.count),
            "topN": _ratio(self.top_n, self.count),
            "cer": _ratio(self.edit_distance, self.gold_chars),
            "boundary_precision": _ratio(self.matched_boundaries, self.pred_boundaries),
            "boundary_recall": _ratio(self.matched_boundaries, self.gold_boundaries),
            "boundary_f1": _ratio(2 * self.matched_boundaries, self.pred_boundaries + self.gold_boundaries),
        }


def format_percent(value: float | None) -> str:
    """``12.34%`` (two decimals) or ``n/a`` for None."""
    return NA if value is None else f"{value * 100:.2f}%"
