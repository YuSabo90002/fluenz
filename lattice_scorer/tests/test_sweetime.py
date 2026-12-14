"""sweet-ime JSONL export (INTENT SC2, E10) on a tiny synthetic eval set.

Offline: the eval set, manifest, and meta are written to ``tmp_path`` and the
export's data root is redirected there. ``test_real_sweetime_jsonl`` checks a
CLI-produced JSONL only when LATTICE_SWEETIME_JSONL names one.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
import yaml

from lattice_scorer import sweetime
from lattice_scorer.data.stream import SUBSETS
from lattice_scorer.evalset.build import FULL, PARTIAL, ManifestRow, parse_text, read_manifest, render_manifest, render_text
from lattice_scorer.evalset.partition import content_hash
from lattice_scorer.normalize import load_normalizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
EVALSET_CONFIG = PROJECT_DIR / "configs" / "evalset.yaml"
NORMALIZER = load_normalizer()
WIKI, LLM = SUBSETS
MOZC_COMMIT = "40437a0731f6b358a5478b74f346e8c121c37342"
DATASET_REVISION = "7d9c9ea36347b638a627c1d264da48ebc7eb38aa"
KEYS = ["left_context", "input", "output", "reading"]


def _record(
    subset: str,
    index: int,
    full_input: str,
    full_output: str,
    cut: tuple[int, int] | None = None,
    left_context: str | None = None,
) -> dict:
    reading = NORMALIZER.normalize(full_input)
    kind = FULL if cut is None else PARTIAL
    cut_reading, cut_output = cut or (len(reading.text), len(full_output))
    return {
        "subset": subset,
        "row_index": index,
        "content_hash": content_hash(reading.text, full_output),
        "kind": kind,
        "cut_reading": cut_reading,
        "cut_output": cut_output,
        "input": full_input[: reading.offsets[cut_reading]],
        "output": full_output[:cut_output],
        "left_context": left_context,
        "full_input": full_input,
        "full_output": full_output,
    }


def _records() -> list[dict]:
    return [
        _record(WIKI, 0, "キシャ", "記者", left_context=None),
        _record(WIKI, 3, "キシャノキシャガ", "貴社の記者が", cut=(3, 2), left_context="昨日、"),
        _record(WIKI, 7, "トウキョウ", "東京", left_context="  前の文\tです。 "),
        _record(LLM, 2, "キシャ", "汽車"),
    ]


def _write_evalset(tmp_path: Path, records: list[dict], *, write_text: bool = True, table: str | None = None) -> Path:
    d = tmp_path / "evalset"
    d.mkdir(exist_ok=True)
    manifest = [
        ManifestRow(r["subset"], r["row_index"], r["content_hash"], r["kind"], r["cut_reading"], r["cut_output"])
        for r in records
    ]
    (d / "manifest.tsv").write_bytes(render_manifest(manifest).encode("utf-8"))
    per_subset = {
        WIKI: {"extracted": 5, "covered": 3, "full": 2, "partial": 1},
        LLM: {"extracted": 3, "covered": 1, "full": 1, "partial": 0},
    }
    meta = {"dataset_revision": DATASET_REVISION, "mozc_commit": MOZC_COMMIT, "per_subset": per_subset}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if write_text:
        (d / "eval.jsonl").write_bytes(render_text(records).encode("utf-8"))
    cfg = yaml.safe_load(EVALSET_CONFIG.read_text(encoding="utf-8"))
    cfg["manifest"] = str(d / "manifest.tsv")
    cfg["meta"] = str(d / "meta.json")
    cfg["text"] = str(d / "eval.jsonl")
    if table is not None:
        cfg["normalization_table"] = table
    path = tmp_path / "evalset.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setattr(sweetime, "DATA_DIR", d)
    return d


def _run(config: Path, out: Path) -> int:
    return sweetime.main(["--config", str(config), "--out", str(out)])


def _lines(path: Path) -> list[dict]:
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8")
    assert text.endswith("\n") and "\r" not in text
    return [json.loads(line, object_pairs_hook=lambda pairs: pairs) for line in text.split("\n")[:-1]]


def test_e10_jsonl_fields_and_key_order(tmp_path: Path, data_dir: Path) -> None:
    records = _records()
    config = _write_evalset(tmp_path, records)
    out = data_dir / "sweetime" / "m002-eval.jsonl"
    assert _run(config, out) == 0
    lines = _lines(out)
    assert len(lines) == len(records)
    for pairs in lines:
        assert [k for k, _ in pairs] == KEYS
    rows = [dict(pairs) for pairs in lines]

    # Row with no left context in the dataset: "" (never null).
    assert records[0]["left_context"] is None
    assert rows[0]["left_context"] == ""
    assert all(isinstance(r["left_context"], str) for r in rows)
    # Raw left context kept as-is (not stripped or truncated).
    assert rows[1]["left_context"] == "昨日、"
    assert rows[2]["left_context"] == "  前の文\tです。 "

    # Partial row: input is the dataset katakana cut at the original offset; reading is the cut input's reading.
    assert records[1]["kind"] == PARTIAL
    assert rows[1]["input"] == "キシャ"
    assert rows[1]["output"] == "貴社"
    assert rows[1]["reading"] == "きしゃ"
    assert rows[1]["reading"] == NORMALIZER.normalize(rows[1]["input"]).text

    # Full row whose katakana input differs from its normalized hiragana reading.
    assert rows[2]["input"] == "トウキョウ"
    assert rows[2]["output"] == "東京"
    assert rows[2]["reading"] == "とうきょう"
    assert rows[2]["input"] != rows[2]["reading"]

    # Serialization: UTF-8 without escapes, compact separators.
    assert out.read_bytes().split(b"\n")[0] == '{"left_context":"","input":"キシャ","output":"記者","reading":"きしゃ"}'.encode()


def test_rebuild_is_byte_identical(tmp_path: Path, data_dir: Path) -> None:
    config = _write_evalset(tmp_path, _records())
    out = data_dir / "sweetime" / "m002-eval.jsonl"
    assert _run(config, out) == 0
    first = out.read_bytes()
    first_meta = sweetime.meta_path(out).read_bytes()
    out.write_bytes(b"stale\n")
    assert _run(config, out) == 0
    assert out.read_bytes() == first
    assert sweetime.meta_path(out).read_bytes() == first_meta
    assert sorted(p.name for p in out.parent.iterdir()) == ["m002-eval.jsonl", "m002-eval.meta.json"]


def test_manifest_order_and_row_count(tmp_path: Path, data_dir: Path) -> None:
    records = _records()
    config = _write_evalset(tmp_path, records)
    out = data_dir / "m002-eval.jsonl"
    assert _run(config, out) == 0
    rows = [dict(p) for p in _lines(out)]
    assert len(rows) == len(records)
    assert [(r["input"], r["output"]) for r in rows] == [(r["input"], r["output"]) for r in records]


def test_meta_contents(tmp_path: Path, data_dir: Path) -> None:
    config = _write_evalset(tmp_path, _records())
    out = data_dir / "m002-eval.jsonl"
    assert _run(config, out) == 0
    meta_file = out.with_name("m002-eval.meta.json")
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    assert list(meta) == [
        "rows",
        "evalset_manifest",
        "evalset_manifest_sha256",
        "keys",
        "jsonl_sha256",
        "dataset_revision",
        "description",
    ]
    assert meta["rows"] == 4
    assert meta["keys"] == KEYS
    assert meta["jsonl_sha256"] == hashlib.sha256(out.read_bytes()).hexdigest()
    manifest = tmp_path / "evalset" / "manifest.tsv"
    assert meta["evalset_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert meta["dataset_revision"] == DATASET_REVISION
    assert "被覆" in meta["description"] and "50%（4/8）" in meta["description"]
    assert "zenz" in meta["description"] and "直接比較はしていない" in meta["description"]
    assert str(tmp_path) not in meta_file.read_text(encoding="utf-8").replace(meta["evalset_manifest"], "")


@pytest.mark.parametrize(
    "out_rel",
    ["outside/m002-eval.jsonl", "data/../outside.jsonl", "data/m002-eval.txt"],
)
def test_out_outside_data_is_refused(
    tmp_path: Path, data_dir: Path, out_rel: str, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_evalset(tmp_path, _records())
    out = tmp_path / out_rel
    assert _run(config, out) == 2
    assert capsys.readouterr().err.startswith("error: ")
    assert not out.exists()


def test_default_data_dir_is_git_ignored_tree() -> None:
    assert sweetime.DATA_DIR == PROJECT_DIR / "data"
    ignore = (PROJECT_DIR.parent / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "/lattice_scorer/data/" in ignore
    with pytest.raises(sweetime.SweetimeError):
        sweetime.check_out(PROJECT_DIR / "reports" / "x.jsonl")


def test_missing_text_exits_2(tmp_path: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _write_evalset(tmp_path, _records(), write_text=False)
    out = data_dir / "m002-eval.jsonl"
    assert _run(config, out) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "eval.jsonl" in err
    assert not out.exists()


def test_manifest_mismatch_exits_2(tmp_path: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    records = _records()
    config = _write_evalset(tmp_path, records)
    text = tmp_path / "evalset" / "eval.jsonl"
    swapped = [records[1], records[0], *records[2:]]
    text.write_bytes(render_text(swapped).encode("utf-8"))
    out = data_dir / "m002-eval.jsonl"
    assert _run(config, out) == 2
    assert "does not match manifest" in capsys.readouterr().err
    assert not out.exists()
    text.write_bytes(render_text(records[:-1]).encode("utf-8"))
    assert _run(config, out) == 2
    assert "manifest has 4 rows" in capsys.readouterr().err


def test_missing_normalization_table_exits_2(
    tmp_path: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = _write_evalset(tmp_path, _records(), table=str(tmp_path / "absent.yaml"))
    assert _run(config, data_dir / "m002-eval.jsonl") == 2
    assert "normalization table not found" in capsys.readouterr().err


def test_missing_config_exits_2(tmp_path: Path, data_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(tmp_path / "absent.yaml", data_dir / "m002-eval.jsonl") == 2
    assert "config file not found" in capsys.readouterr().err


REAL_ENV = "LATTICE_SWEETIME_JSONL"


@pytest.mark.skipif(not os.environ.get(REAL_ENV), reason=f"set {REAL_ENV} to a CLI-produced JSONL")
def test_real_sweetime_jsonl() -> None:
    path = Path(os.environ[REAL_ENV])
    lines = _lines(path)
    assert len(lines) == 5000
    for pairs in lines:
        assert [k for k, _ in pairs] == KEYS
        row = dict(pairs)
        assert isinstance(row["left_context"], str)
        assert all(isinstance(row[k], str) and row[k] for k in ("input", "output", "reading"))
        assert row["reading"] == NORMALIZER.normalize(row["input"]).text
    manifest = read_manifest(PROJECT_DIR / "evalsets" / "m002" / "manifest.tsv")
    assert len(manifest) == len(lines)
    text_path = PROJECT_DIR / "data" / "evalset" / "m002" / "eval.jsonl"
    assert text_path.is_file(), f"regenerate the eval set first: {text_path}"
    records = parse_text(text_path.read_bytes().decode("utf-8"))
    assert [(r["subset"], r["row_index"]) for r in records] == [(m.subset, m.row_index) for m in manifest]
    assert [(r["input"], r["output"], r["left_context"] or "") for r in records] == [
        (d["input"], d["output"], d["left_context"]) for d in map(dict, lines)
    ]
    meta = json.loads(path.with_name(path.stem + ".meta.json").read_text(encoding="utf-8"))
    assert meta["jsonl_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert meta["rows"] == 5000
    assert meta["keys"] == KEYS
    assert meta["evalset_manifest_sha256"] == hashlib.sha256(
        (PROJECT_DIR / "evalsets" / "m002" / "manifest.tsv").read_bytes()
    ).hexdigest()
    assert "62%" in meta["description"]
