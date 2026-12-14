"""eval.py full-metrics mode (lattice_scorer.evaluation.full; INTENT SC1, E5, E6, E7, E9, N2).

Offline and CPU-only: the fixture Mozc directory and tiny synthetic eval set
of ``test_eval_compare.py``, and tiny checkpoints from
``lattice_scorer.training.main`` (causal, bidirectional, causal with
``h_last``). ``test_real_full_json`` checks a CLI-produced full.json only
when LATTICE_FULL_JSON names one.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

import lattice_scorer.evaluation.compare as compare
import lattice_scorer.evaluation.full as full
from lattice_scorer import evaluation as cli
from lattice_scorer.crf.firstseg import first_segment, first_segment_probability
from lattice_scorer.crf.scores import LatticeScores, neural_free_scores
from lattice_scorer.data.stream import SUBSETS
from lattice_scorer.dict.loader import ConnectionMatrix
from lattice_scorer.lattice import gold_paths
from lattice_scorer.lattice.node import Lattice, Node
from lattice_scorer.training import main as train_main
from test_eval_cli import (
    DATASET_REVISION,
    MOZC_COMMIT,
    SECRET_INPUT,
    SECRET_OUTPUT,
    _fixture_mozc,
    _write_eval_config,
    _write_evalset,
)
from test_eval_compare import CTX, LONG_CONTEXT, NUM_POS, _records, _train_samples, _write_trainset

PROJECT_DIR = Path(__file__).resolve().parent.parent
LABELS = ("causal", "bidirectional", "causal-hlast")
MODES = ("neural-free", *LABELS)
SCALE = 0.0009


@pytest.fixture(autouse=True)
def _keep_threads():
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


# --------------------------------------------------------------------------- environment


def _train(tmp: Path, trainset: Path, direction: str, h_last: bool) -> Path:
    config = {
        "seed": 5,
        "trainset": str(trainset),
        "model": {"direction": direction, "d_model": 16, "layers": 1, "heads": 2, "ffn": 32, "dropout": 0.1,
                  "ctx_max_len": CTX, "max_reading_len": 16, "cand_hidden": 8, "pos_dim": 4,
                  "attention_backend": "auto", "alpha_init": 0.0009, "h_last": h_last},
        "optim": {"lr": 0.01, "alpha_lr": 0.001, "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1.0e-8,
                  "warmup_steps": 1, "schedule": "cosine", "min_lr_ratio": 0.1, "grad_clip": 1.0},
        "train": {"steps": 2, "batch_size": 4},
        "runtime": {"device": "cpu", "threads": 1, "num_workers": 0, "log_every": 1, "checkpoint_every": 2},
    }
    name = f"{direction}{'-hlast' if h_last else ''}"
    path = tmp / f"train-{name}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    out = tmp / f"run-{name}"
    assert train_main(["--config", str(path), "--out-dir", str(out)]) == 0
    return out / "checkpoint.pt"


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    tmp = tmp_path_factory.mktemp("full")
    threads = torch.get_num_threads()
    mozc = tmp / "mozc"
    _fixture_mozc(mozc)
    evalset = _write_evalset(tmp, _records())
    eval_config = _write_eval_config(tmp, evalset)
    trainset = tmp / "trainset"
    _write_trainset(trainset, _train_samples(mozc, evalset))
    checkpoints = {
        "causal": _train(tmp, trainset, "causal", False),
        "bidirectional": _train(tmp, trainset, "bidirectional", False),
        "causal-hlast": _train(tmp, trainset, "causal", True),
    }
    torch.set_num_threads(threads)
    return {"tmp": tmp, "mozc": mozc, "eval_config": eval_config, "checkpoints": checkpoints}


def _full_config(env: dict[str, Any], name: str, **overrides: Any) -> Path:
    cfg: dict[str, Any] = {
        "eval_config": str(env["eval_config"]),
        "models": {label: str(env["checkpoints"][label]) for label in LABELS},
        "device": "cpu",
        "batch_size": 2,
        "workers": 1,
        "latency": {"warmup": 1, "repeats": 3},
    }
    cfg.update(overrides)
    path = env["tmp"] / name
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def _run(env: dict[str, Any], config: Path, out: Path) -> int:
    return cli.main(["--mode", "full", "--config", str(config), "--out-dir", str(out), "--mozc-dir", str(env["mozc"])])


def _load(out: Path) -> tuple[str, dict[str, Any]]:
    return (out / "full.md").read_text(encoding="utf-8"), json.loads((out / "full.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def batches(env: dict[str, Any]) -> list[list[tuple[str, str, bool]]]:
    """Every ``build_batch`` call of the workers=1 run: (left_context, reading, has_gold) per item."""
    return []


@pytest.fixture(scope="module")
def run_a(env: dict[str, Any], batches: list) -> Path:
    out = env["tmp"] / "out-a"
    real = compare.build_batch

    def spy(items, vocab, cost_stats, ctx_max_len):
        batches.append([(it.left_context, it.reading, it.packed.has_gold) for it in items])
        return real(items, vocab, cost_stats, ctx_max_len)

    compare.build_batch = spy
    try:
        assert _run(env, _full_config(env, "a.yaml"), out) == 0
    finally:
        compare.build_batch = real
    return out


# --------------------------------------------------------------------------- SC1: output format


def _table(lines: list[str], header: str) -> list[list[str]]:
    i = lines.index(header)
    assert lines[i + 1] == "|" + "---|" * (header.count("|") - 1)
    out = []
    for line in lines[i + 2 :]:
        if not line.startswith("|"):
            break
        out.append(line.strip("| ").split(" | "))
    return out


def test_full_output_format(env: dict[str, Any], run_a: Path) -> None:
    md, data = _load(run_a)
    assert list(data) == ["metadata", "rows", "calibration", "theta", "context", "boundary", "latency"]
    assert not (run_a / "eval.md").exists() and not (run_a / "compare.md").exists()
    meta = data["metadata"]
    assert list(meta) == list(full.FULL_METADATA_KEYS)
    for key in ("mode", "mozc_commit", "dataset_revision", "beta", "alpha", "confidence_scale", "top_n",
                "evalset_manifest_sha256", "models", "device", "onnxruntime_version", "latency_threads", "runtime_seconds"):
        assert key in full.FULL_METADATA_KEYS
    assert meta["mode"] == full.FULL_MODE == "full"
    assert meta["mozc_commit"] == MOZC_COMMIT and meta["dataset_revision"] == DATASET_REVISION
    assert meta["evalset_manifest_sha256"] == hashlib.sha256((env["tmp"] / "evalset" / "manifest.tsv").read_bytes()).hexdigest()
    assert meta["latency_threads"] == 1 and meta["device"] == "cpu"
    assert list(meta["models"]) == list(LABELS)
    for label, m in meta["models"].items():
        assert list(m) == ["checkpoint", "step", "alpha", "ctx_max_len", "direction", "h_last", "num_parameters"]
        assert m["step"] == 2 and m["ctx_max_len"] == CTX and m["num_parameters"] > 0
        assert m["h_last"] == (label == "causal-hlast")
        assert m["direction"] == ("bidirectional" if label == "bidirectional" else "causal")
    keys = [(mode, s, k) for mode in MODES for s, k in cli.ROW_KEYS]
    assert [(r["mode"], r["subset"], r["input"]) for r in data["rows"]] == keys
    for r in data["rows"]:
        assert list(r["values"]) == [*cli.COLUMNS, "ece"]
    assert [r["count"] for r in data["rows"]] == [2, 1, 2, 0, 5] * len(MODES)
    assert [(c["mode"], c["subset"], c["input"]) for c in data["calibration"]] == keys
    assert all(len(c["bins"]) == full.RELIABILITY_BINS for c in data["calibration"])
    assert [(t["mode"], t["subset"], t["input"], t["theta"]) for t in data["theta"]] == [
        (*k, th) for k in keys for th in full.THETAS
    ]
    assert [(c["mode"], c["group"]) for c in data["context"]] == [(m, g) for m in MODES for g in full.CONTEXT_GROUPS]
    assert [(b["mode"], b["group"]) for b in data["boundary"]] == [
        (m, g) for m in MODES for g in ("single_gold", "multi_gold", "shifted_boundary")
    ]
    assert [(r["mode"], r["target_length"]) for r in data["latency"]] == [(m, t) for m in LABELS for t in (10, 20, 40)]
    for r in data["latency"]:
        assert list(r) == ["mode", *full.LATENCY_KEYS]
        assert r["p50_ms"] <= r["p95_ms"] and r["parity_max_abs_diff"] <= 1e-4 and r["intra_op_num_threads"] == 1
    lines = md.splitlines()
    assert len(_table(lines, full.FULL_TABLE_HEADER)) == len(keys)
    assert len(_table(lines, full.CALIBRATION_TABLE_HEADER)) == len(keys) * full.RELIABILITY_BINS
    assert len(_table(lines, full.THETA_TABLE_HEADER)) == len(keys) * len(full.THETAS)
    assert len(_table(lines, full.CONTEXT_TABLE_HEADER)) == len(MODES) * 3
    assert len(_table(lines, full.BOUNDARY_TABLE_HEADER)) == len(MODES) * 3
    assert len(_table(lines, full.LATENCY_TABLE_HEADER)) == len(LABELS) * 3
    for header in (full.FULL_TABLE_HEADER, full.CALIBRATION_TABLE_HEADER, full.THETA_TABLE_HEADER,
                   full.CONTEXT_TABLE_HEADER, full.BOUNDARY_TABLE_HEADER, full.LATENCY_TABLE_HEADER):
        assert header.startswith("| mode |")
    for row, cells in zip(data["rows"], _table(lines, full.FULL_TABLE_HEADER)):
        assert cells[:4] == [row["mode"], row["subset"], row["input"], str(row["count"])]
        assert cells[4:] == [cli.format_percent(row["values"][c]) for c in (*cli.COLUMNS, "ece")]
    bullets = [line[2:].split(": ", 1)[0] for line in lines if line.startswith("- ")]
    assert bullets == list(full.FULL_METADATA_KEYS)
    # Aggregates and settings only: no dataset text and no absolute paths.
    for text in (md, json.dumps(data, ensure_ascii=False)):
        for fragment in (SECRET_INPUT, SECRET_OUTPUT, "汽車", LONG_CONTEXT, "短", str(env["tmp"])):
            assert fragment not in text


def test_neural_free_rows_equal_neural_free_mode(env: dict[str, Any], run_a: Path, tmp_path: Path) -> None:
    assert cli.main(["--config", str(env["eval_config"]), "--out-dir", str(tmp_path / "nf"), "--mozc-dir", str(env["mozc"])]) == 0
    nf = json.loads((tmp_path / "nf" / "eval.json").read_text(encoding="utf-8"))
    _, data = _load(run_a)
    rows = [r for r in data["rows"] if r["mode"] == "neural-free"]
    assert len(rows) == len(nf["rows"]) == 5
    for r, n in zip(rows, nf["rows"]):
        assert (r["subset"], r["input"], r["count"]) == (n["subset"], n["input"], n["count"])
        assert {c: r["values"][c] for c in cli.COLUMNS} == n["values"]


def test_results_independent_of_workers(env: dict[str, Any], run_a: Path, tmp_path: Path,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    methods: list[str | None] = []
    real = full.multiprocessing.get_context

    def spy(method: str | None = None):
        methods.append(method)
        return real(method)

    monkeypatch.setattr(full.multiprocessing, "get_context", spy)
    assert _run(env, _full_config(env, "b.yaml", workers=2), tmp_path / "b") == 0
    assert methods == ["spawn"] and full.START_METHOD == "spawn"
    _, a = _load(run_a)
    _, b = _load(tmp_path / "b")
    for key in ("rows", "calibration", "theta", "context", "boundary"):
        assert a[key] == b[key], key
    timing = ("p50_ms", "p95_ms")
    assert [{k: v for k, v in r.items() if k not in timing} for r in a["latency"]] == [
        {k: v for k, v in r.items() if k not in timing} for r in b["latency"]
    ]
    drop = ("runtime_seconds",)
    assert {k: v for k, v in a["metadata"].items() if k not in drop} == {k: v for k, v in b["metadata"].items() if k not in drop}


# --------------------------------------------------------------------------- errors (exit 2)


def test_missing_checkpoint_exits_2(env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = env["tmp"] / "nowhere" / "checkpoint.pt"
    models = {"causal": str(env["checkpoints"]["causal"]), "causal-hlast": str(missing)}
    assert _run(env, _full_config(env, "m.yaml", models=models), tmp_path / "out") == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and str(missing) in err and "causal-hlast" in err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("override", "needle"),
    [
        ({"models": {"neural-free": "x.pt"}}, "models"),
        ({"models": {"Causal": "x.pt"}}, "models"),
        ({"models": {}}, "models"),
        ({"device": "tpu"}, "device"),
        ({"batch_size": 0}, "batch_size"),
        ({"latency": {"warmup": 1}}, "latency.repeats"),
        ({"latency": {"warmup": 1, "repeats": 0}}, "latency.repeats"),
        ({"extra": 1}, "extra"),
    ],
)
def test_bad_config_exits_2(env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str],
                            override: dict[str, Any], needle: str) -> None:
    assert _run(env, _full_config(env, "bad.yaml", **override), tmp_path / "out") == 2
    assert needle in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_missing_key_exits_2(env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw = yaml.safe_load(_full_config(env, "k.yaml").read_text(encoding="utf-8"))
    del raw["latency"]
    path = env["tmp"] / "k2.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert _run(env, path, tmp_path / "out") == 2
    assert "latency" in capsys.readouterr().err


def test_missing_eval_text_exits_2(env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sub = tmp_path / "noset"
    sub.mkdir()
    eval_config = _write_eval_config(sub, _write_evalset(sub, _records(), write_text=False))
    assert _run(env, _full_config(env, "t.yaml", eval_config=str(eval_config)), tmp_path / "out") == 2
    assert "eval.jsonl" in capsys.readouterr().err


def test_missing_mozc_exits_2(env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _full_config(env, "z.yaml")
    code = cli.main(["--mode", "full", "--config", str(config), "--out-dir", str(tmp_path / "out"),
                     "--mozc-dir", str(tmp_path / "no-mozc")])
    assert code == 2
    assert "segmenter.def" in capsys.readouterr().err


def test_shipped_full_configs() -> None:
    cfg = full.load_full_config(PROJECT_DIR / "configs" / "eval-full.yaml")
    runs = PROJECT_DIR / "data" / "runs"
    assert cfg.eval_config_path == PROJECT_DIR / "configs" / "eval.yaml"
    assert cfg.models == {
        "causal": runs / "m004-2m-causal" / "checkpoint.pt",
        "bidirectional": runs / "m004-2m-bidirectional" / "checkpoint.pt",
        "causal-400k": runs / "m004-400k-causal" / "checkpoint.pt",
        "causal-hlast-400k": runs / "m004-400k-causal-hlast" / "checkpoint.pt",
    }
    assert list(cfg.models) == ["causal", "bidirectional", "causal-400k", "causal-hlast-400k"]
    assert (cfg.device, cfg.warmup, cfg.repeats) == ("auto", 50, 500)
    smoke = full.load_full_config(PROJECT_DIR / "configs" / "eval-full-smoke.yaml")
    assert smoke.models == {label: runs / f"smoke-{label}" / "checkpoint.pt" for label in LABELS}
    assert (smoke.device, smoke.warmup, smoke.repeats) == ("cpu", 3, 20)
    assert cli.DEFAULT_FULL_CONFIG == PROJECT_DIR / "configs" / "eval-full.yaml"
    assert "full" in cli.MODES


# --------------------------------------------------------------------------- E5, E6, E7, E9


def _kisha() -> tuple[Lattice, ConnectionMatrix]:
    nodes = [
        Node(0, 0, "", 0, 0, 0, 0),
        Node(0, 3, "記者", 2, 2, 100, 0),
        Node(0, 1, "記", 2, 2, 200, 0),
        Node(1, 3, "者", 2, 2, 200, 0),
        Node(0, 3, "汽車", 1, 1, 300, 0),
        Node(3, 3, "", 0, 0, 0, 0),
    ]
    return Lattice("きしゃ", nodes), ConnectionMatrix(np.zeros((NUM_POS, NUM_POS), dtype=np.int32))


def test_e5_single_segment_and_empty_cells(run_a: Path) -> None:
    lattice, _ = _kisha()
    # Predicted path with one bunsetsu (the whole reading): that bunsetsu is the first segment.
    assert first_segment(lattice, (0, 1, 5), lambda rid, lid: True) == (3, "記者")
    assert first_segment(lattice, (0, 2, 3, 5), lambda rid, lid: False) == (3, "記者")
    assert first_segment(lattice, (0, 2, 3, 5), lambda rid, lid: True) == (1, "記")
    # Empty cell: every bin and θ row is n/a, never a division by zero.
    bins, ece = full.calibration([], [])
    assert ece is None and len(bins) == 10
    assert all(b["count"] == 0 and b["accuracy"] is None and b["confidence"] is None for b in bins)
    assert all(t["detached"] == 0 and t["detached_rate"] is None and t["error_rate"] is None for t in full.theta_rows([], []))
    # Non-empty cell with nothing detached: error_rate n/a, detached_rate 0.
    rows = full.theta_rows([0.2], [True])
    assert all(t["detached"] == 0 and t["detached_rate"] == 0.0 and t["error_rate"] is None for t in rows)
    # Through the CLI: the empty LLM partial cell and the empty bins print n/a.
    md, data = _load(run_a)
    lines = md.splitlines()
    empty = [c for c in data["calibration"] if c["input"] == "partial" and c["subset"] == SUBSETS[1]]
    assert empty and all(c["ece"] is None and all(b["count"] == 0 for b in c["bins"]) for c in empty)
    for cells in _table(lines, full.CALIBRATION_TABLE_HEADER):
        if cells[2] == "partial" and cells[1] == SUBSETS[1]:
            assert cells[4:] == ["0", "n/a", "n/a"]
    for cells in _table(lines, full.THETA_TABLE_HEADER):
        if cells[2] == "partial" and cells[1] == SUBSETS[1]:
            assert cells[4:] == ["0", "n/a", "n/a"]
    for cells in _table(lines, full.FULL_TABLE_HEADER):
        if cells[2] == "partial" and cells[1] == SUBSETS[1]:
            assert cells[3] == "0" and set(cells[4:]) == {"n/a"}
    assert any(cells[4] == "0" and cells[5:] == ["n/a", "n/a"] for cells in _table(lines, full.CALIBRATION_TABLE_HEADER))


def test_e6_bins_ece_and_theta() -> None:
    conf = [0.0, 0.05, 0.1, 0.15, 0.5, 0.9, 0.95, 0.99, 1.0, 0.899999]
    ok = [False, True, False, True, True, False, True, True, True, False]
    bins, ece = full.calibration(conf, ok)
    assert [(b["lo"], b["hi"]) for b in bins] == [(i / 10, (i + 1) / 10) for i in range(10)]
    assert [b["count"] for b in bins] == [2, 2, 0, 0, 0, 1, 0, 0, 1, 4]
    # 0.1 is in [0.1, 0.2); 0.9, 0.95, 0.99, 1.0 are in [0.9, 1.0]; 0.899999 in [0.8, 0.9).
    assert bins[1]["accuracy"] == 0.5 and bins[1]["confidence"] == pytest.approx(0.125)
    assert bins[9]["accuracy"] == 0.75 and bins[9]["confidence"] == pytest.approx((0.9 + 0.95 + 0.99 + 1.0) / 4)
    assert bins[2]["accuracy"] is None and bins[2]["confidence"] is None
    n = len(conf)
    expected = (
        2 / n * abs(0.5 - 0.025)
        + 2 / n * abs(0.5 - 0.125)
        + 1 / n * abs(1.0 - 0.5)
        + 1 / n * abs(0.0 - 0.899999)
        + 4 / n * abs(0.75 - (0.9 + 0.95 + 0.99 + 1.0) / 4)
    )
    assert ece == pytest.approx(expected, abs=1e-12)
    rows = full.theta_rows(conf, ok)
    assert [t["theta"] for t in rows] == list(full.THETAS) == [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    detached = {t["theta"]: t["detached"] for t in rows}
    assert detached == {0.5: 6, 0.6: 5, 0.7: 5, 0.8: 5, 0.9: 4, 0.95: 3, 0.99: 2}
    by = {t["theta"]: t for t in rows}
    assert by[0.9]["detached_rate"] == pytest.approx(4 / n) and by[0.9]["error_rate"] == pytest.approx(1 / 4)
    assert by[0.95]["error_rate"] == 0.0 and by[0.5]["error_rate"] == pytest.approx(2 / 6)
    assert full.RELIABILITY_BINS == 10


def test_e7_neural_free_confidence_scale(run_a: Path) -> None:
    lattice, connection = _kisha()
    res = cli.Resources(None, {}, connection, None, lambda rid, lid: True, 3)
    mp = full.predict_neural_free(lattice, res, SCALE)
    ranking = cli.predict(lattice, cli.rank_scores(lattice, connection), 3)
    assert mp.prediction == ranking  # rankings unchanged (scale 1.0, as M002)
    assert mp.prediction == cli.predict(lattice, neural_free_scores(lattice, connection, SCALE, SCALE), 3)
    end, surface = mp.first_segment
    at_scale = first_segment_probability(lattice, neural_free_scores(lattice, connection, SCALE, SCALE), res.is_boundary, end, surface)
    at_one = first_segment_probability(lattice, neural_free_scores(lattice, connection, 1.0, 1.0), res.is_boundary, end, surface)
    assert mp.confidence == at_scale
    assert not math.isclose(at_scale, at_one, rel_tol=1e-3)
    md, data = _load(run_a)
    assert data["metadata"]["confidence_scale"] == SCALE and data["metadata"]["ranking_scale"] == 1.0
    assert f"- confidence_scale: {SCALE}" in md.splitlines()
    assert f"confidence_scale ({SCALE})" in md


def test_e9_forced_empty_context_rows(run_a: Path, batches: list[list[tuple[str, str, bool]]]) -> None:
    _, data = _load(run_a)
    ordered = [r for s in SUBSETS for r in _records() if r["subset"] == s]
    has = [r for r in ordered if r["left_context"]]
    assert len(has) == 2
    for mode in MODES:
        ctx = {c["group"]: c for c in data["context"] if c["mode"] == mode}
        assert ctx["has_context"]["count"] == ctx["has_context_forced_empty"]["count"] == len(has)
        assert ctx["no_context"]["count"] == len(ordered) - len(has)
    nf = {c["group"]: c for c in data["context"] if c["mode"] == "neural-free"}
    assert nf["has_context_forced_empty"]["values"] == nf["has_context"]["values"]
    # Model inputs: per model a main pass over every row, then a forced pass over the has-context rows
    # that differs from the main pass only in its empty context; never packed with gold.
    seen = [x for batch in batches for x in batch]
    main = [((r["left_context"] or "")[-CTX:], ) for r in ordered]
    per_model = len(ordered) + len(has)
    assert len(seen) >= per_model * len(LABELS)
    for k in range(len(LABELS)):
        chunk = seen[k * per_model : (k + 1) * per_model]
        assert [(c,) for c, _, _ in chunk[: len(ordered)]] == main
        forced = chunk[len(ordered) :]
        main_has = [chunk[i] for i, r in enumerate(ordered) if r["left_context"]]
        assert [("", reading, g) for _, reading, g in main_has] == forced
        assert not any(g for _, _, g in chunk)


def test_gold_path_count_and_n2_order() -> None:
    lattice, connection = _kisha()
    gold = gold_paths(lattice, "記者")
    assert gold is not None and full.gold_path_count(gold) == 2
    one = gold_paths(lattice, "汽車")
    assert one is not None and full.gold_path_count(one) == 1
    # Predictions are computed from the lattice and scores alone: a model scoring 記+者 predicts it
    # whatever the output is; the gold side (neural-free best gold path 記者) only scores it.
    model = LatticeScores(node=(0.0, -10.0, 5.0, 5.0, -10.0, 0.0), edge=lambda a, b: 0.0)
    res = cli.Resources(None, {}, connection, None, lambda rid, lid: True, 3)
    mp = full.predict_model(lattice, model, res)
    assert mp.first_segment == (1, "記")
    nf_side = cli.rank_scores(lattice, connection)
    from lattice_scorer.crf.firstseg import gold_first_segment

    gfs = gold_first_segment(lattice, gold, nf_side, res.is_boundary)
    assert gfs == (3, "記者")
    result = full.score_mode(lattice, mp, gold, "記者", nf_side, gfs, (), res)
    assert result.score.top1 and not result.correct and result.shifted


# --------------------------------------------------------------------------- real output (only with LATTICE_FULL_JSON)

REAL_JSON = os.environ.get("LATTICE_FULL_JSON")


def _m002_table() -> list[list[str]]:
    text = (PROJECT_DIR / "reports" / "M002-baseline.md").read_text(encoding="utf-8")
    body = text.split("## ベースライン評価", 1)[1].split("\n## ", 1)[0]
    lines = body.splitlines()
    i = lines.index(cli.TABLE_HEADER)
    return [line.strip("| ").split(" | ") for line in lines[i + 2 : i + 7]]


@pytest.mark.skipif(not REAL_JSON, reason="set LATTICE_FULL_JSON to a CLI-produced full.json")
def test_real_full_json() -> None:
    path = Path(REAL_JSON)
    data = json.loads(path.read_text(encoding="utf-8"))
    meta = data["metadata"]
    assert list(meta) == list(full.FULL_METADATA_KEYS)
    labels = list(meta["models"])
    nf_rows = [r for r in data["rows"] if r["mode"] == "neural-free"]
    got = [[r["subset"], r["input"], str(r["count"]), *(cli.format_percent(r["values"][c]) for c in cli.COLUMNS)] for r in nf_rows]
    assert got == _m002_table()
    manifest = PROJECT_DIR / "evalsets" / "m002" / "manifest.tsv"
    assert meta["evalset_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert meta["confidence_scale"] == SCALE
    for mode in ["neural-free", *labels]:
        counts = {c["group"]: c["count"] for c in data["context"] if c["mode"] == mode}
        assert counts == {"has_context": 1780, "no_context": 3220, "has_context_forced_empty": 1780}
    assert {(r["mode"], r["target_length"]) for r in data["latency"]} == {(m, t) for m in labels for t in (10, 20, 40)}
    md = (path.parent / "full.md").read_text(encoding="utf-8").splitlines()
    for header in (full.FULL_TABLE_HEADER, full.CALIBRATION_TABLE_HEADER, full.THETA_TABLE_HEADER,
                   full.CONTEXT_TABLE_HEADER, full.BOUNDARY_TABLE_HEADER, full.LATENCY_TABLE_HEADER):
        assert header in md
