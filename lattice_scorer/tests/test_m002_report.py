"""Structure and consistency checks for the M002 milestone report.

The report (lattice_scorer/reports/M002-baseline.md) copies the eval table
and metadata produced by ``eval.py`` at configs/eval.yaml and the timing table
and metadata produced by ``python -m lattice_scorer.crf.timing``. These tests
parse it and check the section order, the table headers and row order, the
count consistency with the committed eval-set meta.json, the pinned Mozc
commit, dataset revision, and beta/alpha, the N4 sentence, and the numbered
decision points. They read only committed files (no network, no Mozc data).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from lattice_scorer.crf.timing import METADATA_KEYS as TIMING_METADATA_KEYS
from lattice_scorer.crf.timing import TABLE_HEADER as TIMING_TABLE_HEADER
from lattice_scorer.data.stream import DATASET_REVISION, SUBSETS
from lattice_scorer.dict.fetch import MOZC_COMMIT
from lattice_scorer.evaluation import METADATA_KEYS, TABLE_HEADER

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORT = PROJECT_DIR / "reports" / "M002-baseline.md"
META_JSON = PROJECT_DIR / "evalsets" / "m002" / "meta.json"
EVAL_CONFIG = PROJECT_DIR / "configs" / "eval.yaml"
SECTIONS = ("結果の要約", "ベースライン評価", "評価セット", "計時", "次の判断点")
EVAL_ROWS = (
    ("train_wikipedia.jsonl", "full"),
    ("train_wikipedia.jsonl", "partial"),
    ("train_llm-jp-corpus-v3.jsonl", "full"),
    ("train_llm-jp-corpus-v3.jsonl", "partial"),
    ("all", "all"),
)
TIMING_LENGTHS = (10, 20, 40, 60)
N4_SENTENCE = "Mozc の変換エンジンとは直接比較していない"
CELL = re.compile(r"^(\d+\.\d{2}%|n/a)$")


def _text() -> str:
    assert REPORT.is_file(), f"missing report {REPORT}"
    return REPORT.read_text(encoding="utf-8")


def _section_order(text: str) -> list[str]:
    return re.findall(r"^## (.+?)\s*$", text, flags=re.MULTILINE)


def _sections(text: str) -> dict[str, str]:
    """Body of every level-2 section, keyed by heading text."""
    out: dict[str, str] = {}
    current: str | None = None
    for line in text.splitlines():
        m = re.match(r"^## (.+?)\s*$", line)
        if m:
            current = m.group(1)
            out[current] = ""
        elif current is not None:
            out[current] += line + "\n"
    return out


def _table(body: str, header: str) -> list[list[str]]:
    lines = body.splitlines()
    assert header in lines, f"table header not found verbatim: {header}"
    start = lines.index(header)
    assert re.fullmatch(r"\|(---\|)+", lines[start + 1]), "missing separator line"
    rows: list[list[str]] = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def _metadata(body: str, keys: tuple[str, ...]) -> dict[str, str]:
    meta: dict[str, str] = {}
    for line in body.splitlines():
        m = re.match(r"^- (\w+): (.*)$", line)
        if m and m.group(1) in keys:
            assert m.group(1) not in meta, f"duplicate metadata key {m.group(1)}"
            meta[m.group(1)] = m.group(2).strip()
    return meta


def _meta_json() -> dict:
    return json.loads(META_JSON.read_text(encoding="utf-8"))


def test_sections_present_in_order_and_non_empty() -> None:
    text = _text()
    order = [s for s in _section_order(text) if s in SECTIONS]
    assert order == list(SECTIONS), f"sections missing or out of order: {order}"
    sections = _sections(text)
    for name in SECTIONS:
        assert sections[name].strip(), f"section ## {name} is empty"


def test_eval_table_header_rows_and_cells() -> None:
    rows = _table(_sections(_text())["ベースライン評価"], TABLE_HEADER)
    assert [(r[0], r[1]) for r in rows] == list(EVAL_ROWS)
    width = len(TABLE_HEADER.strip().strip("|").split("|"))
    for row in rows:
        assert len(row) == width
        assert row[2].isdigit()
        for cell in row[3:]:
            assert CELL.match(cell), f"bad cell {cell!r} in row {row[:2]}"


def test_eval_counts_match_meta_json() -> None:
    per_subset = _meta_json()["per_subset"]
    rows = {(r[0], r[1]): r for r in _table(_sections(_text())["ベースライン評価"], TABLE_HEADER)}
    total_covered = total_extracted = 0
    for subset in SUBSETS:
        info = per_subset[subset]
        full = int(rows[(subset, "full")][2])
        partial = int(rows[(subset, "partial")][2])
        assert full == info["full"] and partial == info["partial"]
        assert full + partial == info["covered"]
        coverage = f"{100 * info['covered'] / info['extracted']:.2f}%"
        assert rows[(subset, "full")][9] == coverage == rows[(subset, "partial")][9]
        total_covered += info["covered"]
        total_extracted += info["extracted"]
    assert int(rows[("all", "all")][2]) == total_covered
    assert rows[("all", "all")][9] == f"{100 * total_covered / total_extracted:.2f}%"


def test_evalset_section_counts_match_meta_json() -> None:
    per_subset = _meta_json()["per_subset"]
    header = "| subset | extracted | covered | full | partial |"
    rows = {r[0]: r for r in _table(_sections(_text())["評価セット"], header)}
    assert list(rows) == list(SUBSETS)
    for subset in SUBSETS:
        info = per_subset[subset]
        extracted, covered, full, partial = (int(c) for c in rows[subset][1:5])
        assert (extracted, covered, full, partial) == (
            info["extracted"],
            info["covered"],
            info["full"],
            info["partial"],
        )
        assert full + partial == covered
    body = _sections(_text())["評価セット"]
    assert "overlap: 0" in body


def test_eval_metadata_pins() -> None:
    meta = _metadata(_sections(_text())["ベースライン評価"], METADATA_KEYS)
    assert list(meta) == list(METADATA_KEYS)
    config = yaml.safe_load(EVAL_CONFIG.read_text(encoding="utf-8"))
    assert meta["mode"] == "neural-free"
    assert meta["mozc_commit"] == MOZC_COMMIT
    assert meta["dataset_revision"] == DATASET_REVISION
    assert float(meta["beta"]) == float(config["scale"]["beta"])
    assert float(meta["alpha"]) == float(config["scale"]["alpha"])
    assert int(meta["top_n"]) == int(config["top_n"])
    assert re.fullmatch(r"[0-9a-f]{64}", meta["evalset_manifest_sha256"])
    assert float(meta["runtime_seconds"]) > 0


def test_timing_table_and_metadata() -> None:
    body = _sections(_text())["計時"]
    rows = _table(body, TIMING_TABLE_HEADER)
    assert [int(r[0]) for r in rows] == list(TIMING_LENGTHS)
    width = len(TIMING_TABLE_HEADER.strip().strip("|").split("|"))
    for row in rows:
        assert len(row) == width
        assert float(row[-1]) <= 1e-5
    meta = _metadata(body, TIMING_METADATA_KEYS)
    assert list(meta) == list(TIMING_METADATA_KEYS)
    assert meta["mozc_commit"] == MOZC_COMMIT


def test_n4_sentence_present() -> None:
    text = _text()
    assert N4_SENTENCE in text
    assert N4_SENTENCE in _sections(text)["次の判断点"]


def test_decision_points_numbered_with_recommendation() -> None:
    body = _sections(_text())["次の判断点"]
    numbers = [int(n) for n in re.findall(r"^(\d+)\. ", body, flags=re.MULTILINE)]
    assert numbers and numbers == list(range(1, len(numbers) + 1))
    blocks = re.split(r"^\d+\. ", body, flags=re.MULTILINE)[1:]
    for block in blocks:
        assert "推奨" in block, f"decision point without recommendation: {block[:40]!r}"
    assert "Mozc 相当" in blocks[0], "first decision point must address Mozc equivalence"



def test_no_dataset_text_fields() -> None:
    """N3: the report carries aggregates only, never dataset records or text keys."""
    text = _text()
    for key in ("left_context", '"input"', '"output"', "eval.jsonl の内容"):
        assert key not in text, f"report must not carry dataset text ({key})"
