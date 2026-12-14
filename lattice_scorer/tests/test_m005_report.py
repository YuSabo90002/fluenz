"""Structure and consistency checks for the M005 milestone report (T005; INTENT SC5, N4).

The report (lattice_scorer/reports/M005-onnx-export.md) doubles as the
program's final report. It copies the parity and latency tables and the
metadata lines of the committed ``export.check`` output
(reports/m005/check.md and check.json) and describes the attachment and the
committed testvectors (testvectors/NN.json.gz). These tests read only
committed files (no network, no Mozc data, no checkpoints, no ONNX).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from lattice_scorer import testvectors as tv
from lattice_scorer.export import EXPECTED_DTYPES
from lattice_scorer.export.attachment import ATTACHMENT_KEYS
from lattice_scorer.export.check import LATENCY_TABLE_HEADER, PARITY_TABLE_HEADER

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORT = PROJECT_DIR / "reports" / "M005-onnx-export.md"
ART = PROJECT_DIR / "reports" / "m005"
TV_DIR = PROJECT_DIR / "testvectors"
SECTIONS = (
    "結果の要約",
    "エクスポート",
    "付属ファイル",
    "一致検証",
    "レイテンシ",
    "テストベクタ",
    "sweet-ime 側の組み込み手順",
    "次の判断点",
)
GRAPH_FILES = {"cand_encoder": "cand_encoder.onnx", "scorer": "scorer.onnx"}
REQUIRED_PHRASES = ("直接比較していない", "sweet-ime 側での一致は未確認")
FORBIDDEN_PHRASES = ("Mozc と同等", "zenz より上")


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


def _check_md() -> str:
    return (ART / "check.md").read_text(encoding="utf-8")


def _check_json() -> dict:
    return json.loads((ART / "check.json").read_text(encoding="utf-8"))


def _md_section(md: str, title: str) -> list[str]:
    """Lines of the ``## title`` section of check.md."""
    return _sections(md)[title].splitlines()


def _numbered(body: str) -> list[int]:
    return [int(m.group(1)) for m in re.finditer(r"^(\d+)\. ", body, flags=re.MULTILINE)]


def test_sections_present_in_order_and_non_empty() -> None:
    text = _text()
    order = [s for s in re.findall(r"^## (.+?)\s*$", text, flags=re.MULTILINE) if s in SECTIONS]
    assert order == list(SECTIONS), f"sections missing or out of order: {order}"
    sections = _sections(text)
    for name in SECTIONS:
        assert sections[name].strip(), f"section ## {name} is empty"


def test_each_section_names_its_reproducing_command() -> None:
    sections = _sections(_text())
    assert "uv run python export.py --checkpoint /home/yuta/Documents/fluenz/lattice_scorer/data/" in sections["エクスポート"]
    assert "uv run python -m lattice_scorer.export.check --checkpoint /home/yuta/Documents/fluenz/lattice_scorer/data/" in (
        sections["一致検証"]
    )
    assert "--testvectors testvectors" in sections["一致検証"]
    body = sections["テストベクタ"]
    assert "uv run python -m lattice_scorer.testvectors generate --checkpoint /home/yuta/Documents/fluenz/" in body
    assert "uv run python -m lattice_scorer.testvectors check --dir testvectors" in body
    assert "コミットしていない" in sections["エクスポート"]


def test_parity_and_latency_tables_equal_committed_check_md() -> None:
    md = _check_md()
    sections = _sections(_text())
    assert _table_lines(sections["一致検証"], PARITY_TABLE_HEADER) == _table_lines(md, PARITY_TABLE_HEADER)
    assert _table_lines(sections["レイテンシ"], LATENCY_TABLE_HEADER) == _table_lines(md, LATENCY_TABLE_HEADER)


def test_metadata_reference_and_result_lines_copied() -> None:
    md = _check_md()
    body = _sections(_text())["一致検証"].splitlines()
    meta_lines = [line for line in _md_section(md, "Metadata") if line.startswith("- ")]
    assert len(meta_lines) == len(_check_json()["metadata"])
    for line in meta_lines:
        assert line in body, f"metadata line not copied: {line}"
    parity_section = next(k for k in _sections(md) if k.startswith("Parity"))
    for line in _md_section(md, parity_section):
        if line.startswith("- `") or line.startswith("References"):
            assert line in body, f"reference legend line not copied: {line}"
    result = next(line for line in md.splitlines() if line.startswith("**Result:"))
    assert result in body


def test_parity_maxima_and_reference_stated() -> None:
    data = _check_json()
    body = _sections(_text())["一致検証"]
    by_graph: dict[str, float] = {}
    for row in data["parity"]:
        by_graph[row["graph"]] = max(by_graph.get(row["graph"], 0.0), row["max_abs_diff"])
    for graph, value in by_graph.items():
        assert f"`{graph}`" in body
        assert f"{value:.3e}" in body, f"maximum for {graph} not stated"
    overall = max(by_graph.values())
    summary = _sections(_text())["結果の要約"]
    assert f"{overall:.3e}" in summary
    assert f"{len(data['parity'])} 行" in summary
    assert data["pass"] is True
    for phrase in ("fp32", "build_batch", "生のコスト", "graph-eager", "export_example"):
        assert phrase in body, phrase


def test_latency_rows_cover_both_graphs_and_lengths() -> None:
    rows = _check_json()["latency"]
    assert {(r["graph"], r["target_length"]) for r in rows} == {
        (g, n) for g in ("cand_encoder", "scorer") for n in (10, 20, 40)
    }
    assert all(r["intra_op_num_threads"] == 1 for r in rows)
    body = _sections(_text())["レイテンシ"]
    assert "1 本" in body and "DP" in body
    assert "lattice_scorer/reports/m004/full.md" in body


def test_export_section_names_axes_dtypes_and_split() -> None:
    body = _sections(_text())["エクスポート"]
    lines = body.splitlines()
    dim_params = _check_json()["metadata"]["dim_params"]
    for graph, io in dim_params.items():
        file = GRAPH_FILES[graph]
        for name, shape in io.items():
            want_shape = "`[" + ", ".join(str(a) for a in shape) + "]`"
            dtype = EXPECTED_DTYPES[file][name]
            hits = [ln for ln in lines if f"| {file} |" in ln and f"`{name}`" in ln]
            assert len(hits) == 1, f"{file} {name}: {hits}"
            assert want_shape in hits[0] and f"| {dtype} |" in hits[0], hits[0]
    assert "D = 384" in body
    for phrase in ("BOS", "EOS", "L ≤ 97", "(node_cost − mean) / std"):
        assert phrase in body, phrase


def test_attachment_keys_described_in_order() -> None:
    body = _sections(_text())["付属ファイル"]
    keys = [m.group(1) for m in re.finditer(r"^- `([a-z_]+)`: \S", body, flags=re.MULTILINE)]
    assert keys == list(ATTACHMENT_KEYS)


def test_testvector_section() -> None:
    body = _sections(_text())["テストベクタ"]
    for key in tv.TESTVECTOR_KEYS:
        assert f"`{key}`" in body, key
    assert tv.TESTVECTOR_SUFFIX in body
    files = sorted(p.name for p in TV_DIR.glob(f"*{tv.TESTVECTOR_SUFFIX}"))
    assert len(files) == 20
    assert f"{len(files)} ファイル" in body
    total = sum((TV_DIR / f).stat().st_size for f in files)
    assert f"{total:,} バイト" in body
    for phrase in ("C1", "gunzip", "path_order_key", "1e-9", "上位 5", "is_boundary", "manifest.tsv"):
        assert phrase in body, phrase
    mismatched = []
    for name in files:
        data = tv.read_vector(TV_DIR / name)
        if data["nbest"][0]["surface"] != data["output"]:
            mismatched.append(data["id"])
    assert f"20 例中 {20 - len(mismatched)} 例" in body
    for vid in mismatched:
        assert f"{vid}（" in body


def test_integration_steps_numbered_and_complete() -> None:
    body = _sections(_text())["sweet-ime 側の組み込み手順"]
    steps = _numbered(body)
    assert steps == list(range(1, len(steps) + 1)) and len(steps) >= 8
    for phrase in ("read_offset", "node_cost", "BOS", "EOS", "32", "SEP", "64", "97", "reference.py", "segmenter", "1e-4", "1e-9"):
        assert phrase in body, phrase
    assert "-alpha" in body or "−α" in body


def test_decision_points_numbered_and_cover_carried_items() -> None:
    body = _sections(_text())["次の判断点"]
    points = _numbered(body)
    assert points == list(range(1, len(points) + 1)) and len(points) >= 7
    for phrase in ("§10.4", "配布", "ライセンス", "θ", "latin_read_as_kana", "h_last", "推奨"):
        assert phrase in body, phrase


def test_n4_wording() -> None:
    text = _text()
    for phrase in REQUIRED_PHRASES:
        assert phrase in text, f"missing: {phrase}"
    for phrase in FORBIDDEN_PHRASES:
        assert phrase not in text, f"forbidden: {phrase}"
    assert "ベンチのときに詰める" in text


def test_cited_m005_and_testvector_paths_exist() -> None:
    text = _text()
    cited = set(re.findall(r"(?:lattice_scorer/)?(?:reports/m005|testvectors)/[\w.\-]+", text))
    assert cited, "no committed artifact path cited"
    for path in cited:
        rel = path.removeprefix("lattice_scorer/")
        assert (PROJECT_DIR / rel).is_file(), f"cited path does not exist: {path}"
