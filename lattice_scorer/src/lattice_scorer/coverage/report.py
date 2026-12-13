"""Per-subset coverage counts and their JSON/Markdown rendering.

Reports carry aggregate integer counts and settings only, never dataset row
text (INTENT N3). Output is deterministic for equal inputs: no timestamps,
host names, or absolute paths, and a fixed key order.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from lattice_scorer.coverage.classify import COVERED, REASONS
from lattice_scorer.data.stream import Row

#: Metadata keys written to coverage.md, in this order (Interface contract).
METADATA_KEYS: tuple[str, ...] = (
    "sampling_method",
    "seed",
    "rows_per_subset",
    "buffer_size",
    "stride",
    "mozc_commit",
    "dataset_revision",
    "max_word_len",
    "topk_per_span",
    "unk_max_len",
    "unk_pos_id",
    "unk_char_cost",
    "identity_cost",
    "unk_span_cost",
    "skipped_spelling_correction",
)

TABLE_HEADER = "| subset | extracted | covered | coverage | " + " | ".join(REASONS) + " |"


@dataclass
class SubsetCounts:
    subset: str
    extracted: int = 0
    covered: int = 0
    reasons: dict[str, int] = field(default_factory=lambda: {r: 0 for r in REASONS})

    def add(self, outcome: str) -> None:
        if outcome != COVERED and outcome not in self.reasons:
            raise ValueError(f"unknown classification outcome {outcome!r}")
        self.extracted += 1
        if outcome == COVERED:
            self.covered += 1
        else:
            self.reasons[outcome] += 1

    @property
    def coverage(self) -> float:
        """covered / extracted, 0.0 for an empty subset."""
        return self.covered / self.extracted if self.extracted else 0.0


def count_subset(
    subset: str,
    rows: Iterable[Row],
    classify: Callable[[Row], str],
    progress: Callable[[int], None] | None = None,
) -> SubsetCounts:
    counts = SubsetCounts(subset)
    for row in rows:
        counts.add(classify(row))
        if progress is not None:
            progress(counts.extracted)
    return counts


def coverage_percent(counts: SubsetCounts) -> str:
    return f"{100 * counts.coverage:.2f}%"


def build_report(metadata: Mapping[str, Any], subsets: Sequence[SubsetCounts]) -> dict[str, Any]:
    missing = [k for k in METADATA_KEYS if k not in metadata]
    if missing:
        raise KeyError(f"report metadata is missing keys: {missing}")
    return {
        "metadata": {k: metadata[k] for k in METADATA_KEYS}
        | {k: metadata[k] for k in metadata if k not in METADATA_KEYS},
        "reasons": list(REASONS),
        "subsets": [
            {
                "subset": c.subset,
                "extracted": c.extracted,
                "covered": c.covered,
                "coverage": round(c.coverage, 6),
                "reasons": {r: c.reasons[r] for r in REASONS},
            }
            for c in subsets
        ],
    }


def render_json(report: Mapping[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2) + "\n"


def _md_value(value: Any) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return str(value)


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Gold-path coverage", "", TABLE_HEADER, "|" + "---|" * (4 + len(REASONS))]
    for s in report["subsets"]:
        pct = f"{100 * s['covered'] / s['extracted']:.2f}%" if s["extracted"] else "0.00%"
        cells = [s["subset"], str(s["extracted"]), str(s["covered"]), pct]
        cells += [str(s["reasons"][r]) for r in REASONS]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Metadata", ""]
    meta = report["metadata"]
    lines += [f"- {k}: {_md_value(meta[k])}" for k in METADATA_KEYS]
    return "\n".join(lines) + "\n"
