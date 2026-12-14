"""Structure and consistency checks for the M004 milestone report (T009; INTENT SC4).

The report (lattice_scorer/reports/M004-full-training.md) copies the tables and
metadata written by ``eval.py --mode full`` (committed as reports/m004/full.md
and full.json), the M003 comparison (reports/m003/compare.json), the step-time
measurements (reports/m004/steptime-*.json), and the other committed M004
aggregates. These tests read only committed files (no network, no Mozc data,
no checkpoints, no GPU).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from lattice_scorer.evaluation import TABLE_HEADER, format_percent
from lattice_scorer.evaluation.full import (
    BOUNDARY_TABLE_HEADER,
    CALIBRATION_TABLE_HEADER,
    CONTEXT_TABLE_HEADER,
    FULL_METADATA_KEYS,
    FULL_TABLE_HEADER,
    LATENCY_TABLE_HEADER,
    RELIABILITY_BINS,
    THETA_TABLE_HEADER,
)
from lattice_scorer.training.steptime import STEPTIME_BREAKDOWN_KEYS

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORT = PROJECT_DIR / "reports" / "M004-full-training.md"
M002_REPORT = PROJECT_DIR / "reports" / "M002-baseline.md"
REPORTS = PROJECT_DIR / "reports"
ART = REPORTS / "m004"
SECTIONS = (
    "結果の要約",
    "学習データ",
    "学習",
    "全指標評価",
    "データ量に対する伸び",
    "h_last の試行",
    "左文脈の内訳",
    "区切りの低下の内訳",
    "計時と全件規模の見積もり",
    "sweet-ime 用 JSONL",
    "次の判断点",
)
BASELINE_NAME = "Mozc のコストモデルによる最小コスト経路ベースライン"
SCALING_HEADER = "| point | source | mode | train_samples | parameters | steps | top1 | topN | cer | boundary_f1 |"
HLAST_HEADER = "| mode | h_last | parameters | top1 | topN | cer | boundary_f1 | ece | p50_ms at length 40 |"
STEPTIME_FILES = ("steptime-gpu-causal.json", "steptime-gpu-bidirectional.json")
STEPTIME_MEDIANS = ("load_ms_median", "step_ms_median", "total_ms_median")
# full.json model label -> committed run directory under reports/m004/runs/
RUN_OF_MODE = {
    "causal": "2m-causal",
    "bidirectional": "2m-bidirectional",
    "causal-400k": "400k-causal",
    "causal-hlast-400k": "400k-causal-hlast",
}


def _text() -> str:
    assert REPORT.is_file(), f"missing report {REPORT}"
    return REPORT.read_text(encoding="utf-8")


def _sections(text: str) -> dict[str, str]:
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


def _table_lines(body: str, header: str) -> list[str]:
    lines = body.splitlines()
    assert header in lines, f"table header not found verbatim: {header}"
    start = lines.index(header)
    out = [lines[start]]
    for line in lines[start + 1 :]:
        if not line.startswith("|"):
            break
        out.append(line)
    return out


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _full_md() -> str:
    return (ART / "full.md").read_text(encoding="utf-8")


def _full_json() -> dict:
    return json.loads((ART / "full.json").read_text(encoding="utf-8"))


def _overall(data: dict) -> dict[str, dict]:
    return {r["mode"]: r["values"] for r in data["rows"] if r["subset"] == "all" and r["input"] == "all"}


def _log_start(run: str) -> dict:
    lines = (ART / "runs" / run / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return next(json.loads(line) for line in lines if line.strip() and json.loads(line)["event"] == "start")


def test_sections_present_in_order_and_non_empty() -> None:
    text = _text()
    order = [s for s in re.findall(r"^## (.+?)\s*$", text, flags=re.MULTILINE) if s in SECTIONS]
    assert order == list(SECTIONS), f"sections missing or out of order: {order}"
    sections = _sections(text)
    for name in SECTIONS:
        assert sections[name].strip(), f"section ## {name} is empty"


def test_full_tables_equal_committed_full_md() -> None:
    full_md = _full_md()
    sections = _sections(_text())
    body = sections["全指標評価"]
    for header in (FULL_TABLE_HEADER, THETA_TABLE_HEADER, LATENCY_TABLE_HEADER):
        assert _table_lines(body, header) == _table_lines(full_md, header), header
    assert _table_lines(sections["左文脈の内訳"], CONTEXT_TABLE_HEADER) == _table_lines(full_md, CONTEXT_TABLE_HEADER)
    assert _table_lines(sections["区切りの低下の内訳"], BOUNDARY_TABLE_HEADER) == _table_lines(
        full_md, BOUNDARY_TABLE_HEADER
    )


def test_calibration_rows_copied_including_every_all_cell() -> None:
    committed = _table_lines(_full_md(), CALIBRATION_TABLE_HEADER)
    reported = _table_lines(_sections(_text())["全指標評価"], CALIBRATION_TABLE_HEADER)
    assert reported[:2] == committed[:2]
    assert set(reported[2:]) <= set(committed[2:]), "calibration row not in full.md"
    modes = list(_overall(_full_json()))
    expected_all = [line for line in committed[2:] if _cells(line)[1:3] == ["all", "all"]]
    assert len(expected_all) == RELIABILITY_BINS * len(modes)
    for line in expected_all:
        assert line in reported, f"missing all-cell calibration row: {line}"


def test_metadata_lines_copied() -> None:
    full_md = _full_md()
    body = _sections(_text())["全指標評価"].splitlines()
    meta = _full_json()["metadata"]
    assert list(meta) == list(FULL_METADATA_KEYS)
    for key in FULL_METADATA_KEYS:
        line = next(ln for ln in full_md.splitlines() if ln.startswith(f"- {key}: "))
        assert line in body, f"metadata line not copied: {line}"
    assert meta["confidence_scale"] == 0.0009
    assert "0.0009" in _sections(_text())["全指標評価"]


def test_neural_free_rows_equal_m002_report() -> None:
    m002 = _sections(M002_REPORT.read_text(encoding="utf-8"))["ベースライン評価"]
    m002_rows = [_cells(line) for line in _table_lines(m002, TABLE_HEADER)[2:]]
    rows = [_cells(line) for line in _table_lines(_sections(_text())["全指標評価"], FULL_TABLE_HEADER)[2:]]
    neural_free = [r[1:-1] for r in rows if r[0] == "neural-free"]  # drop mode and the ece column
    assert neural_free == m002_rows


def test_scaling_table_matches_committed_json() -> None:
    lines = _table_lines(_sections(_text())["データ量に対する伸び"], SCALING_HEADER)[2:]
    sources = {_cells(line)[1] for line in lines}
    assert sources == {"reports/m003/compare.json", "reports/m004/full.json"}
    m003_total = json.loads((REPORTS / "m003" / "trainset-meta.json").read_text(encoding="utf-8"))["total"]
    seen_m004 = set()
    for line in lines:
        cells = _cells(line)
        source, mode = cells[1], cells[2]
        overall = _overall(json.loads((REPORTS / source.removeprefix("reports/")).read_text(encoding="utf-8")))
        values = overall[mode]
        assert cells[6:10] == [format_percent(values[k]) for k in ("top1", "topN", "cer", "boundary_f1")], line
        if source == "reports/m003/compare.json":
            assert int(cells[3]) == m003_total
        else:
            seen_m004.add(mode)
            start = _log_start(RUN_OF_MODE[mode])
            assert int(cells[3]) == start["total_samples"]
            assert int(cells[4]) == start["num_parameters"]
    assert {"causal-400k", "causal", "bidirectional"} <= seen_m004


def test_hlast_table_matches_full_json() -> None:
    data = _full_json()
    overall = _overall(data)
    models = data["metadata"]["models"]
    lines = _table_lines(_sections(_text())["h_last の試行"], HLAST_HEADER)[2:]
    assert [_cells(line)[0] for line in lines] == ["causal-400k", "causal-hlast-400k"]
    for line in lines:
        cells = _cells(line)
        mode = cells[0]
        assert cells[1] == str(models[mode]["h_last"]).lower()
        assert int(cells[2]) == models[mode]["num_parameters"]
        assert cells[3:8] == [format_percent(overall[mode][k]) for k in ("top1", "topN", "cer", "boundary_f1", "ece")]
        p50 = next(r["p50_ms"] for r in data["latency"] if r["mode"] == mode and r["target_length"] == 40)
        assert cells[8] == f"{p50:.3f}"


def test_steptime_values_and_sources_in_timing_section() -> None:
    body = _sections(_text())["計時と全件規模の見積もり"]
    for name in STEPTIME_FILES:
        assert f"reports/m004/{name}" in body, name
        data = json.loads((ART / name).read_text(encoding="utf-8"))
        for key in STEPTIME_MEDIANS + tuple(k for k in STEPTIME_BREAKDOWN_KEYS if k.endswith("_median")):
            assert str(data[key]) in body, f"{name} {key} = {data[key]} not cited"
    for name in (
        "steptime-cpu.json",
        "trainset-2m-build-log.jsonl",
        "trainset-throughput.json",
        "subset-counts.json",
        "firstseg-timing.json",
        "full.json",
    ):
        assert f"reports/m004/{name}" in body, name
    counts = json.loads((ART / "subset-counts.json").read_text(encoding="utf-8"))
    report = _text()
    for subset, values in counts["subsets"].items():
        assert str(values["rows"]) in report, subset


def test_cited_m004_files_exist() -> None:
    cited = set(re.findall(r"reports/m004/[A-Za-z0-9_./-]*[A-Za-z0-9_]", _text()))
    assert cited
    for path in cited:
        assert (REPORTS / path.removeprefix("reports/")).exists(), f"cited file missing: {path}"


def test_decision_points_numbered_with_theta_and_latin_filter() -> None:
    body = _sections(_text())["次の判断点"]
    numbers = [int(n) for n in re.findall(r"^(\d+)\. ", body, flags=re.MULTILINE)]
    assert numbers and numbers == list(range(1, len(numbers) + 1))
    assert "latin_read_as_kana" in body
    assert "θ" in body
    assert "エービーシー → ABC" in body


def test_baseline_and_comparison_wording() -> None:
    text = _text()
    assert BASELINE_NAME in text
    assert "直接比較していない" in text
    assert "Mozc と同等" not in text
    assert "zenz より上" not in text
    jsonl = _sections(text)["sweet-ime 用 JSONL"]
    assert "被覆率 62.00%" in jsonl and "偏" in jsonl
    assert "直接比較していない" in jsonl


def test_no_dataset_text_fields() -> None:
    text = _text()
    for key in ("left_context", '"input"', '"output"', "charset"):
        assert key not in text, f"report must not carry dataset text ({key})"
