"""Structure and consistency checks for the M003 milestone report.

The report (lattice_scorer/reports/M003-training.md) copies the comparison
table written by ``eval.py --mode compare`` (committed as
reports/m003/compare.md and compare.json), the training-set aggregates
(reports/m003/trainset-meta.json, trainset-check.txt), the two training logs
and config copies (reports/m003/{causal,bidirectional}/), and the T007
step-time and ROCm artifacts. These tests read only committed files (no
network, no Mozc data, no checkpoints).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml

from lattice_scorer.data.stream import DATASET_REVISION, SUBSETS
from lattice_scorer.dict.fetch import MOZC_COMMIT
from lattice_scorer.evaluation import TABLE_HEADER
from lattice_scorer.evaluation.compare import COMPARE_METADATA_KEYS, COMPARE_MODES, COMPARE_TABLE_HEADER

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = PROJECT_DIR.parent
REPORT = PROJECT_DIR / "reports" / "M003-training.md"
M002_REPORT = PROJECT_DIR / "reports" / "M002-baseline.md"
ART = PROJECT_DIR / "reports" / "m003"
MANIFEST = PROJECT_DIR / "evalsets" / "m002" / "manifest.tsv"
SPEC = REPO_DIR / "lattice_scorer_spec.md"
SECTIONS = ("結果の要約", "学習データ", "学習", "比較評価", "ROCm と計時", "見直しの記録", "次の判断点")
BASELINE_NAME = "Mozc のコストモデルによる最小コスト経路ベースライン"
GATE_TOP1 = 0.6416
ROWS_PER_SUBSET = 50000
MODELS = ("causal", "bidirectional")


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


def _compare_json() -> dict:
    return json.loads((ART / "compare.json").read_text(encoding="utf-8"))


def _log(model: str) -> list[dict]:
    lines = (ART / model / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_sections_present_in_order_and_non_empty() -> None:
    text = _text()
    order = [s for s in re.findall(r"^## (.+?)\s*$", text, flags=re.MULTILINE) if s in SECTIONS]
    assert order == list(SECTIONS), f"sections missing or out of order: {order}"
    sections = _sections(text)
    for name in SECTIONS:
        assert sections[name].strip(), f"section ## {name} is empty"


def test_report_compare_table_equals_committed_compare_md() -> None:
    committed = _table_lines((ART / "compare.md").read_text(encoding="utf-8"), COMPARE_TABLE_HEADER)
    assert len(committed) == 2 + 5 * len(COMPARE_MODES)
    reported = _table_lines(_sections(_text())["比較評価"], COMPARE_TABLE_HEADER)
    assert reported == committed
    # The metadata lines are copied too.
    compare_md = (ART / "compare.md").read_text(encoding="utf-8")
    body = _sections(_text())["比較評価"]
    for key in COMPARE_METADATA_KEYS:
        line = next(ln for ln in compare_md.splitlines() if ln.startswith(f"- {key}: "))
        assert line in body.splitlines(), f"metadata line not copied: {line}"


def test_neural_free_rows_equal_m002_report() -> None:
    m002 = _sections(M002_REPORT.read_text(encoding="utf-8"))["ベースライン評価"]
    m002_rows = [_cells(line) for line in _table_lines(m002, TABLE_HEADER)[2:]]
    rows = [_cells(line) for line in _table_lines((ART / "compare.md").read_text(encoding="utf-8"), COMPARE_TABLE_HEADER)[2:]]
    neural_free = [r[1:] for r in rows if r[0] == "neural-free"]
    assert neural_free == m002_rows


def test_compare_metadata_gate_pass() -> None:
    data = _compare_json()
    meta = data["metadata"]
    assert list(meta) == list(COMPARE_METADATA_KEYS)
    assert meta["mode"] == "compare"
    assert meta["evalset_manifest_sha256"] == hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    assert meta["top_n"] == 10
    assert meta["mozc_commit"] == MOZC_COMMIT
    assert meta["dataset_revision"] == DATASET_REVISION
    assert meta["gate_baseline_top1"] == GATE_TOP1
    assert meta["gate"] == "pass"
    overall = {r["mode"]: r for r in data["rows"] if r["subset"] == "all" and r["input"] == "all"}
    assert overall["neural-free"]["values"]["top1"] == GATE_TOP1
    for model in MODELS:
        assert overall[model]["values"]["top1"] > GATE_TOP1, model
        steps = yaml.safe_load((ART / model / "config.yaml").read_text(encoding="utf-8"))["train"]["steps"]
        assert meta[f"{model}_step"] == steps
    assert "- gate: pass" in (ART / "compare.md").read_text(encoding="utf-8").splitlines()


def test_training_logs_and_config_copies() -> None:
    for model in MODELS:
        copied = (ART / model / "config.yaml").read_bytes()
        assert copied == (PROJECT_DIR / "configs" / f"train-{model}.yaml").read_bytes(), model
        config = yaml.safe_load(copied)
        records = _log(model)
        start = next(r for r in records if r["event"] == "start")
        assert records[0] is start
        assert start["seed"] == config["seed"]
        assert start["config"]["model"]["direction"] == model
        assert start["config"]["train"]["steps"] == config["train"]["steps"]
        assert start["mozc_commit"] == MOZC_COMMIT
        assert start["dataset_revision"] == DATASET_REVISION
        assert start["subsets"] == {s: ROWS_PER_SUBSET for s in SUBSETS}
        assert start["device"]
        assert start["resumed_from_step"] is None
        assert records[-1] == {"event": "done", "step": config["train"]["steps"]}
        last_step = [r for r in records if r["event"] == "step"][-1]
        assert last_step["step"] == config["train"]["steps"]


def test_trainset_meta_and_check() -> None:
    meta = json.loads((ART / "trainset-meta.json").read_text(encoding="utf-8"))
    assert "charset" not in meta
    assert meta["subsets"] == {s: ROWS_PER_SUBSET for s in SUBSETS}
    for subset in SUBSETS:
        assert meta["per_subset"][subset]["selected"] == ROWS_PER_SUBSET
    assert meta["total"] == ROWS_PER_SUBSET * len(SUBSETS)
    assert meta["mozc_commit"] == MOZC_COMMIT
    assert meta["dataset_revision"] == DATASET_REVISION
    check = (ART / "trainset-check.txt").read_text(encoding="utf-8")
    assert check.strip().splitlines()[-1] == "overlap: 0"
    body = _sections(_text())["学習データ"]
    assert "overlap: 0" in body
    for subset in SUBSETS:
        assert subset in body


def test_t007_artifacts_cited() -> None:
    body = _sections(_text())["ROCm と計時"]
    for name in ("probe.json", "gpu-checks.txt", "steptime-cpu.json", "steptime-gpu.json"):
        assert f"reports/m003/{name}" in body, name
    for name in ("steptime-cpu.json", "steptime-gpu.json"):
        data = json.loads((ART / name).read_text(encoding="utf-8"))
        for key in ("step_ms_median", "load_ms_median", "total_ms_median"):
            assert str(data[key]) in body, f"{name} {key} not cited"


def test_baseline_wording() -> None:
    text = _text()
    assert BASELINE_NAME in text
    assert "Mozc と同等" not in text
    assert "直接比較していない" in text
    spec = SPEC.read_text(encoding="utf-8")
    assert "Mozc 相当" not in spec
    assert BASELINE_NAME in spec


def test_decision_points_numbered() -> None:
    body = _sections(_text())["次の判断点"]
    numbers = [int(n) for n in re.findall(r"^(\d+)\. ", body, flags=re.MULTILINE)]
    assert numbers and numbers == list(range(1, len(numbers) + 1))


def test_no_dataset_text_fields() -> None:
    text = _text()
    for key in ("left_context", '"input"', '"output"', "charset"):
        assert key not in text, f"report must not carry dataset text ({key})"
