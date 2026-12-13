"""eval.py CLI and the scale fit on a fixture Mozc directory and a tiny synthetic eval set.

Offline: the eval set and Mozc files are written to ``tmp_path``; the fit uses
an in-memory row stream. ``test_real_eval_json`` checks a CLI-produced
eval.json only when the environment variable LATTICE_EVAL_JSON names one.
"""

from __future__ import annotations

import json
import os
import runpy
from pathlib import Path

import pytest
import yaml

from lattice_scorer import evaluation as cli
from lattice_scorer.data.stream import SUBSETS, Row
from lattice_scorer.evalset.build import FULL, PARTIAL, ManifestRow, render_manifest, render_text
from lattice_scorer.evalset.partition import content_hash, is_train_row
from lattice_scorer.evaluation import fit_scale
from lattice_scorer.normalize import load_normalizer

PROJECT_DIR = Path(__file__).resolve().parent.parent
EVALSET_CONFIG = PROJECT_DIR / "configs" / "evalset.yaml"
EVAL_CONFIG = PROJECT_DIR / "configs" / "eval.yaml"
NORMALIZER = load_normalizer()
WIKI, LLM = SUBSETS
MOZC_COMMIT = "40437a0731f6b358a5478b74f346e8c121c37342"
DATASET_REVISION = "7d9c9ea36347b638a627c1d264da48ebc7eb38aa"


def _fixture_mozc(mozc_dir: Path) -> None:
    """A tiny Mozc-format dictionary (3 POS ids, 3x3 zero connection matrix) and segmenter.def."""
    mozc_dir.mkdir()
    (mozc_dir / "id.def").write_text(
        "0 BOS/EOS,*,*,*,*,*,*\n1 名詞,一般,*,*,*,*,*\n2 名詞,サ変接続,*,*,*,*,*\n", encoding="utf-8"
    )
    (mozc_dir / "connection_single_column.txt").write_text("3\n" + "0\n" * 9, encoding="utf-8")
    dict_lines = "きしゃ\t2\t2\t100\t記者\nき\t2\t2\t200\t記\nしゃ\t2\t2\t200\t者\nきしゃ\t1\t1\t300\t汽車\n"
    for i in range(10):
        (mozc_dir / f"dictionary0{i}.txt").write_text(dict_lines if i == 0 else "", encoding="utf-8")
    (mozc_dir / "segmenter.def").write_text("名詞,サ変接続 名詞,サ変接続 false\n", encoding="utf-8")


def _record(subset: str, index: int, full_input: str, full_output: str, cut: tuple[int, int] | None = None) -> dict:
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
        "left_context": None,
        "full_input": full_input,
        "full_output": full_output,
    }


SECRET_INPUT = "キシャ"
SECRET_OUTPUT = "記者"


def _records() -> list[dict]:
    return [
        _record(WIKI, 0, SECRET_INPUT, SECRET_OUTPUT),
        _record(WIKI, 3, "キシャ", "汽車"),
        _record(WIKI, 7, "キシャ", "記者", cut=(1, 1)),
        _record(LLM, 2, "キシャ", "記者"),
    ]


def _write_evalset(tmp_path: Path, records: list[dict], write_text: bool = True) -> Path:
    d = tmp_path / "evalset"
    d.mkdir(exist_ok=True)
    manifest = [
        ManifestRow(r["subset"], r["row_index"], r["content_hash"], r["kind"], r["cut_reading"], r["cut_output"])
        for r in records
    ]
    (d / "manifest.tsv").write_bytes(render_manifest(manifest).encode("utf-8"))
    per_subset = {
        WIKI: {"extracted": 4, "covered": 3, "full": 2, "partial": 1},
        LLM: {"extracted": 2, "covered": 1, "full": 1, "partial": 0},
    }
    meta = {"dataset_revision": DATASET_REVISION, "mozc_commit": MOZC_COMMIT, "per_subset": per_subset}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if write_text:
        (d / "eval.jsonl").write_bytes(render_text(records).encode("utf-8"))
    cfg = yaml.safe_load(EVALSET_CONFIG.read_text(encoding="utf-8"))
    cfg["manifest"] = str(d / "manifest.tsv")
    cfg["meta"] = str(d / "meta.json")
    cfg["text"] = str(d / "eval.jsonl")
    cfg["lattice"]["unk_pos_id"] = 1
    path = tmp_path / "evalset.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def _write_eval_config(tmp_path: Path, evalset: Path, name: str = "eval.yaml", **overrides) -> Path:
    cfg = yaml.safe_load(EVAL_CONFIG.read_text(encoding="utf-8"))
    cfg["evalset_config"] = str(evalset)
    cfg["workers"] = 1
    cfg.update(overrides)
    path = tmp_path / name
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def _setup(tmp_path: Path, records: list[dict] | None = None, write_text: bool = True, **overrides) -> tuple[Path, Path]:
    mozc = tmp_path / "mozc"
    if not mozc.exists():
        _fixture_mozc(mozc)
    evalset = _write_evalset(tmp_path, _records() if records is None else records, write_text)
    return _write_eval_config(tmp_path, evalset, **overrides), mozc


def _main(config: Path, mozc: Path, out: Path, *extra: str) -> int:
    return cli.main(["--config", str(config), "--out-dir", str(out), "--mozc-dir", str(mozc), *extra])


def test_cli_success_output_format(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config, mozc = _setup(tmp_path)
    assert _main(config, mozc, tmp_path / "out", "--mode", "neural-free") == 0
    err = capsys.readouterr().err
    assert f"{WIKI}: 3/3 records scored" in err
    md = (tmp_path / "out" / "eval.md").read_text(encoding="utf-8")
    data = json.loads((tmp_path / "out" / "eval.json").read_text(encoding="utf-8"))
    lines = md.splitlines()
    i = lines.index(cli.TABLE_HEADER)
    assert lines[i + 1].startswith("|---|")
    rows = [line.strip("| ").split(" | ") for line in lines[i + 2 : i + 7]]
    assert [(r[0], r[1]) for r in rows] == list(cli.ROW_KEYS)
    assert [int(r[2]) for r in rows] == [2, 1, 1, 0, 4]
    for r in rows:
        for cell in r[3:]:
            assert cell == "n/a" or (cell.endswith("%") and len(cell.split(".")[1]) == 3), r
    # wiki full: 記者 correct, 汽車 wrong at top-1 (記者 ranks first) but in top-N.
    assert rows[0][3:5] == ["50.00%", "100.00%"]
    # coverage = covered / extracted from meta.json; all = sums over subsets.
    assert rows[0][9] == rows[1][9] == "75.00%"
    assert rows[2][9] == "50.00%" and rows[4][9] == f"{4 / 6 * 100:.2f}%"
    # E8: the empty llm partial cell.
    assert rows[3][2:] == ["0"] + ["n/a"] * 7
    bullets = [line[2:].split(": ", 1) for line in lines if line.startswith("- ")]
    assert [k for k, _ in bullets] == list(cli.METADATA_KEYS)
    meta = dict(bullets)
    assert meta["mode"] == "neural-free"
    assert meta["mozc_commit"] == MOZC_COMMIT and meta["dataset_revision"] == DATASET_REVISION
    assert meta["top_n"] == "10"
    assert [(r["subset"], r["input"], r["count"]) for r in data["rows"]] == [
        (r[0], r[1], int(r[2])) for r in rows
    ]
    assert [list(r["cells"].values()) for r in data["rows"]] == [r[3:] for r in rows]
    assert list(data["metadata"]) == list(cli.METADATA_KEYS)
    # Aggregates and settings only: no dataset text and no absolute paths.
    for text in (md, json.dumps(data, ensure_ascii=False)):
        for fragment in (SECRET_INPUT, SECRET_OUTPUT, "汽車", str(tmp_path)):
            assert fragment not in text


def test_cli_workers_do_not_change_results(tmp_path: Path) -> None:
    config, mozc = _setup(tmp_path)
    parallel = _write_eval_config(tmp_path, tmp_path / "evalset.yaml", name="par.yaml", workers=2)
    assert _main(config, mozc, tmp_path / "a") == 0
    assert _main(parallel, mozc, tmp_path / "b") == 0
    a = json.loads((tmp_path / "a" / "eval.json").read_text(encoding="utf-8"))
    b = json.loads((tmp_path / "b" / "eval.json").read_text(encoding="utf-8"))
    assert a["rows"] == b["rows"]


def test_cli_missing_text_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config, mozc = _setup(tmp_path, write_text=False)
    assert _main(config, mozc, tmp_path / "out") == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "eval.jsonl" in err
    assert not (tmp_path / "out").exists()


def test_cli_unknown_mode_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config, mozc = _setup(tmp_path)
    assert _main(config, mozc, tmp_path / "out", "--mode", "neural") == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and "neural" in err


def test_cli_missing_mozc_and_bad_config_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config, mozc = _setup(tmp_path)
    (mozc / "segmenter.def").unlink()
    assert _main(config, mozc, tmp_path / "out") == 2
    assert "error: " in (err := capsys.readouterr().err) and "segmenter.def" in err
    _fixture_mozc(tmp_path / "mozc2")
    bad = yaml.safe_load(config.read_text(encoding="utf-8"))
    del bad["scale"]["alpha"]
    config.write_text(yaml.safe_dump(bad, allow_unicode=True), encoding="utf-8")
    assert _main(config, tmp_path / "mozc2", tmp_path / "out") == 2
    assert "scale.alpha" in capsys.readouterr().err
    bad["scale"]["alpha"] = bad["scale"]["beta"] * 2
    config.write_text(yaml.safe_dump(bad, allow_unicode=True), encoding="utf-8")
    assert _main(config, tmp_path / "mozc2", tmp_path / "out") == 2
    assert "scale.beta and scale.alpha" in capsys.readouterr().err


def test_cli_record_without_gold_path_fails_naming_row(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    records = _records()
    records[1] = _record(WIKI, 3, "キシャ", "貴社")
    config, mozc = _setup(tmp_path, records)
    assert _main(config, mozc, tmp_path / "out") != 0
    assert f"{WIKI} row_index 3" in capsys.readouterr().err


def test_eval_py_wraps_the_package_main(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config, mozc = _setup(tmp_path)
    argv = ["eval.py", "--config", str(config), "--out-dir", str(tmp_path / "out"), "--mozc-dir", str(mozc)]
    monkeypatch.setattr("sys.argv", argv)
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(PROJECT_DIR / "eval.py"), run_name="__main__")
    assert exc.value.code == 0
    assert (tmp_path / "out" / "eval.md").is_file()


# --- scale fit --------------------------------------------------------------------


def _eval_partition_row() -> Row:
    for i in range(10000):
        row = Row(WIKI, "キシャ" * (1 + i % 3), "記者" * (1 + i % 3) + "x" * (i // 3), None)
        if not is_train_row(row, NORMALIZER):
            return row
    raise AssertionError("no eval-partition row found")


def test_fit_uses_training_rows_only_and_writes_grid(tmp_path: Path) -> None:
    config, mozc = _setup(tmp_path, fit={"dev_rows_per_subset": 2, "seed": 1, "buffer_size": 2, "grid": [0.5, 1.0, 2.0]})
    cfg = cli.load_eval_config(config)
    eval_row = _eval_partition_row()
    train = [Row(WIKI, "キシャ", "記者", None), Row(WIKI, "キシャ", "汽車", None), Row(WIKI, "キシャキ", "記者記", None)]
    assert all(is_train_row(r, NORMALIZER) for r in train)
    streams = {WIKI: [eval_row, *train], LLM: [eval_row, train[0]]}
    result = fit_scale.run_fit(cfg, tmp_path / "fit", mozc, stream=lambda s: iter(streams[s]), log=lambda m: None)
    # The eval-partition row is never examined; only training rows are.
    assert result["per_subset"][WIKI]["dev_rows"] == 2
    assert result["per_subset"][WIKI]["examined"] <= len(train)
    assert result["per_subset"][LLM] == {"dev_rows": 1, "examined": 1}
    assert result["grid"] == [0.5, 1.0, 2.0] and len(result["log_likelihood"]) == 3
    lls = result["log_likelihood"]
    assert result["chosen"] == result["grid"][max(range(3), key=lambda i: (lls[i], -i))]
    saved = json.loads((tmp_path / "fit" / "fit.json").read_text(encoding="utf-8"))
    assert saved["chosen"] == result["chosen"] and saved["seed"] == 1
    md = (tmp_path / "fit" / "fit.md").read_text(encoding="utf-8")
    assert "記者" not in md and "キシャ" not in md


def test_shipped_eval_config() -> None:
    cfg = cli.load_eval_config(EVAL_CONFIG)
    assert cfg.beta == cfg.alpha and cfg.beta in cfg.fit.grid
    assert cfg.top_n == 10
    assert cfg.evalset.manifest == PROJECT_DIR / "evalsets" / "m002" / "manifest.tsv"


# --- real output (only with LATTICE_EVAL_JSON) -------------------------------------

REAL_JSON = os.environ.get("LATTICE_EVAL_JSON")


@pytest.mark.skipif(not REAL_JSON, reason="set LATTICE_EVAL_JSON to a CLI-produced eval.json")
def test_real_eval_json() -> None:
    path = Path(REAL_JSON)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [(r["subset"], r["input"]) for r in data["rows"]] == list(cli.ROW_KEYS)
    meta_json = json.loads((PROJECT_DIR / "evalsets" / "m002" / "meta.json").read_text(encoding="utf-8"))
    by_key = {(r["subset"], r["input"]): r for r in data["rows"]}
    for subset in SUBSETS:
        covered = meta_json["per_subset"][subset]["covered"]
        assert by_key[(subset, FULL)]["count"] + by_key[(subset, PARTIAL)]["count"] == covered, subset
        assert by_key[(subset, FULL)]["count"] == meta_json["per_subset"][subset]["full"]
    assert by_key[("all", "all")]["count"] == sum(meta_json["per_subset"][s]["covered"] for s in SUBSETS)
    meta = data["metadata"]
    assert list(meta) == list(cli.METADATA_KEYS)
    cfg = cli.load_eval_config(EVAL_CONFIG)
    assert meta["mode"] == "neural-free"
    assert meta["mozc_commit"] == MOZC_COMMIT
    assert meta["dataset_revision"] == DATASET_REVISION
    assert meta["beta"] == meta["alpha"] == cfg.beta == cfg.alpha
    assert meta["top_n"] == cfg.top_n == 10
    manifest = PROJECT_DIR / "evalsets" / "m002" / "manifest.tsv"
    import hashlib

    assert meta["evalset_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert meta["runtime_seconds"] > 0
    md = (path.parent / "eval.md").read_text(encoding="utf-8").splitlines()
    i = md.index(cli.TABLE_HEADER)
    assert [tuple(line.strip("| ").split(" | ")[:2]) for line in md[i + 2 : i + 7]] == list(cli.ROW_KEYS)
    assert [line[2:].split(":", 1)[0] for line in md if line.startswith("- ")] == list(cli.METADATA_KEYS)
