"""eval.py compare mode on a fixture Mozc directory, a tiny synthetic eval set, and tiny trained checkpoints.

Offline and CPU-only: the eval set and Mozc files are written to a temporary
directory (the setup of ``test_eval_cli.py``); the causal and bidirectional
checkpoints come from ``lattice_scorer.training.main`` run for two steps on a
synthetic trainset written with ``write_trainset``. ``test_real_compare_json``
checks a CLI-produced compare.json only when LATTICE_COMPARE_JSON names one.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

import lattice_scorer.evaluation.compare as compare
from lattice_scorer import evaluation as cli
from lattice_scorer.crf.packed import pack_sample
from lattice_scorer.crf.reference import best_gold_path
from lattice_scorer.crf.scores import LatticeScores
from lattice_scorer.data.stream import SUBSETS
from lattice_scorer.dict.loader import ConnectionMatrix, load_mozc
from lattice_scorer.evalset.config import load_evalset_config
from lattice_scorer.lattice import gold_paths
from lattice_scorer.lattice.build import build_lattice
from lattice_scorer.lattice.node import Lattice, Node
from lattice_scorer.model import Vocab, build_batch
from lattice_scorer.trainset import TrainSample, write_trainset
from lattice_scorer.training import main as train_main
from test_eval_cli import (
    DATASET_REVISION,
    LLM,
    MOZC_COMMIT,
    NORMALIZER,
    SECRET_INPUT,
    SECRET_OUTPUT,
    WIKI,
    _fixture_mozc,
    _record,
    _write_eval_config,
    _write_evalset,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
CTX = 4
LONG_CONTEXT = "前置きの文脈ABCDEFG"
NUM_POS = 3


@pytest.fixture(autouse=True)
def _keep_threads():
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


def _records() -> list[dict]:
    records = [
        _record(WIKI, 0, SECRET_INPUT, SECRET_OUTPUT),
        _record(WIKI, 3, "キシャ", "汽車"),
        _record(WIKI, 7, "キシャ", "記者", cut=(1, 1)),
        _record(LLM, 2, "キシャ", "記者"),
        _record(LLM, 5, "キシャキシャ", "記者汽車"),
    ]
    records[1]["left_context"] = LONG_CONTEXT
    records[4]["left_context"] = "短"
    return records


# --------------------------------------------------------------------------- environment


def _train_samples(mozc_dir: Path, evalset_yaml: Path) -> list[TrainSample]:
    lattice_cfg = load_evalset_config(evalset_yaml).lattice
    mozc = load_mozc(mozc_dir, key_normalizer=NORMALIZER.normalize_key)
    specs = [("キシャ", "記者", ""), ("キシャ", "汽車", "汽笛"), ("キシャキ", "記者記", "x"), ("キシャ", "記者", "会見の")]
    out = []
    for i in range(8):
        text, output, context = specs[i % len(specs)]
        reading = NORMALIZER.normalize(text)
        lattice = build_lattice(reading, text, mozc.entries, lattice_cfg)
        gold = gold_paths(lattice, output)
        assert gold is not None, output
        out.append(
            TrainSample(subset=WIKI if i % 2 == 0 else LLM, source_row_index=i, source_content_hash=f"{i:064x}",
                        left_context=context[-CTX:], reading=lattice.reading,
                        packed=pack_sample(lattice, mozc.connection, gold), augment=())
        )
    return out


def _write_trainset(path: Path, samples: list[TrainSample]) -> None:
    chars: set[str] = set()
    costs: list[int] = []
    for s in samples:
        chars.update(s.reading + s.left_context)
        chars.update("".join(s.packed.surface(i) for i in range(s.packed.num_nodes)))
        costs.extend(s.packed.node_cost[1:-1].tolist())
    meta = {
        "dataset_revision": DATASET_REVISION,
        "mozc_commit": MOZC_COMMIT,
        "seed": 1,
        "ctx_max_len": CTX,
        "subsets": {WIKI: sum(s.subset == WIKI for s in samples), LLM: sum(s.subset == LLM for s in samples)},
        "total": len(samples),
        "charset": "".join(sorted(chars)),
        "cost_stats": {"mean": float(np.mean(costs)), "std": float(np.std(costs)) or 1.0},
        "num_pos_ids": NUM_POS,
        "reading_length": {"min": 3, "max": 4},
    }
    write_trainset(path, samples, meta, shard_size=4)


def _train(tmp: Path, trainset: Path, direction: str) -> Path:
    config = {
        "seed": 5,
        "trainset": str(trainset),
        "model": {"direction": direction, "d_model": 16, "layers": 1, "heads": 2, "ffn": 32, "dropout": 0.1,
                  "ctx_max_len": CTX, "max_reading_len": 16, "cand_hidden": 8, "pos_dim": 4,
                  "attention_backend": "auto", "alpha_init": 0.0009},
        "optim": {"lr": 0.01, "alpha_lr": 0.001, "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1.0e-8,
                  "warmup_steps": 1, "schedule": "cosine", "min_lr_ratio": 0.1, "grad_clip": 1.0},
        "train": {"steps": 2, "batch_size": 4},
        "runtime": {"device": "cpu", "threads": 1, "num_workers": 0, "log_every": 1, "checkpoint_every": 2},
    }
    path = tmp / f"train-{direction}.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    out = tmp / f"run-{direction}"
    assert train_main(["--config", str(path), "--out-dir", str(out)]) == 0
    return out / "checkpoint.pt"


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    tmp = tmp_path_factory.mktemp("compare")
    threads = torch.get_num_threads()
    mozc = tmp / "mozc"
    _fixture_mozc(mozc)
    evalset = _write_evalset(tmp, _records())
    eval_config = _write_eval_config(tmp, evalset)
    trainset = tmp / "trainset"
    _write_trainset(trainset, _train_samples(mozc, evalset))
    checkpoints = {d: _train(tmp, trainset, d) for d in ("causal", "bidirectional")}
    torch.set_num_threads(threads)
    return {"tmp": tmp, "mozc": mozc, "eval_config": eval_config, "checkpoints": checkpoints}


def _compare_config(env: dict[str, Any], name: str, **overrides: Any) -> Path:
    cfg: dict[str, Any] = {
        "eval_config": str(env["eval_config"]),
        "models": {mode: str(path) for mode, path in env["checkpoints"].items()},
        "device": "cpu",
        "batch_size": 2,
        "workers": 1,
    }
    cfg.update(overrides)
    path = env["tmp"] / name
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def _run(env: dict[str, Any], config: Path, out: Path) -> int:
    return cli.main(["--mode", "compare", "--config", str(config), "--out-dir", str(out), "--mozc-dir", str(env["mozc"])])


def _load(out: Path) -> tuple[str, dict[str, Any]]:
    return (out / "compare.md").read_text(encoding="utf-8"), json.loads((out / "compare.json").read_text(encoding="utf-8"))


EXPECTED_KEYS = [(mode, s, k) for mode in compare.COMPARE_MODES for s, k in cli.ROW_KEYS]


# --------------------------------------------------------------------------- output format and gate


def test_compare_output_format_and_gate(env: dict[str, Any], tmp_path: Path) -> None:
    out = tmp_path / "out"
    assert _run(env, _compare_config(env, "c.yaml"), out) == 0
    md, data = _load(out)
    lines = md.splitlines()
    i = lines.index(compare.COMPARE_TABLE_HEADER)
    assert lines[i + 1] == "|" + "---|" * 11
    rows = [line.strip("| ").split(" | ") for line in lines[i + 2 : i + 17]]
    assert lines[i + 17] == ""
    assert [tuple(r[:3]) for r in rows] == EXPECTED_KEYS
    for r in rows:
        assert len(r) == 11
        for cell in r[4:]:
            assert cell == "n/a" or (cell.endswith("%") and len(cell.split(".")[1]) == 3), r
    counts = [int(r[3]) for r in rows]
    assert counts == [2, 1, 2, 0, 5] * 3
    bullets = [line[2:].split(": ", 1) for line in lines if line.startswith("- ")]
    assert [k for k, _ in bullets] == list(compare.COMPARE_METADATA_KEYS)
    meta = data["metadata"]
    assert list(meta) == list(compare.COMPARE_METADATA_KEYS)
    assert meta["mode"] == "compare" and meta["top_n"] == 10 and meta["device"] == "cpu"
    assert meta["mozc_commit"] == MOZC_COMMIT and meta["dataset_revision"] == DATASET_REVISION
    assert meta["evalset_manifest_sha256"] == hashlib.sha256((env["tmp"] / "evalset" / "manifest.tsv").read_bytes()).hexdigest()
    for mode in compare.MODEL_MODES:
        assert meta[f"{mode}_step"] == 2 and meta[f"{mode}_ctx_max_len"] == CTX
        assert isinstance(meta[f"{mode}_alpha"], float)
    # JSON rows mirror the table; every column of COLUMNS is a key.
    assert [(r["mode"], r["subset"], r["input"]) for r in data["rows"]] == EXPECTED_KEYS
    for r, cells in zip(data["rows"], rows):
        assert r["count"] == int(cells[3])
        assert [r[c] for c in cli.COLUMNS] == cells[4:]
    # Gate: both neural overall top-1 strictly above the neural-free overall top-1 of the same run.
    top1 = {r["mode"]: r["values"]["top1"] for r in data["rows"] if r["subset"] == r["input"] == "all"}
    assert meta["gate_baseline_top1"] == top1["neural-free"]
    expected = "pass" if top1["causal"] > top1["neural-free"] and top1["bidirectional"] > top1["neural-free"] else "fail"
    assert meta["gate"] == expected
    # Aggregates and settings only: no dataset text and no absolute paths.
    for text in (md, json.dumps(data, ensure_ascii=False)):
        for fragment in (SECRET_INPUT, SECRET_OUTPUT, "汽車", LONG_CONTEXT, str(env["tmp"]), str(tmp_path)):
            assert fragment not in text


def test_gate_verdict_is_strict() -> None:
    assert compare.gate_verdict(0.5, 0.6, 0.7) == "pass"
    assert compare.gate_verdict(0.5, 0.5, 0.7) == "fail"
    assert compare.gate_verdict(0.5, 0.7, 0.4) == "fail"
    assert compare.gate_verdict(0.5, None, 0.7) == "fail"


def test_neural_free_rows_equal_neural_free_mode(env: dict[str, Any], tmp_path: Path) -> None:
    assert _run(env, _compare_config(env, "c.yaml"), tmp_path / "cmp") == 0
    assert cli.main(["--config", str(env["eval_config"]), "--out-dir", str(tmp_path / "nf"), "--mozc-dir", str(env["mozc"])]) == 0
    _, data = _load(tmp_path / "cmp")
    nf = json.loads((tmp_path / "nf" / "eval.json").read_text(encoding="utf-8"))
    nf_rows = [r for r in data["rows"] if r["mode"] == "neural-free"]
    assert len(nf_rows) == len(nf["rows"]) == 5
    for c, n in zip(nf_rows, nf["rows"]):
        assert (c["subset"], c["input"], c["count"]) == (n["subset"], n["input"], n["count"])
        assert {k: c[k] for k in cli.COLUMNS} == n["cells"]
        assert c["values"] == n["values"] and c["tallies"] == n["tallies"]
    md = (tmp_path / "nf" / "eval.md").read_text(encoding="utf-8").splitlines()
    i = md.index(cli.TABLE_HEADER)
    cmp_md, _ = _load(tmp_path / "cmp")
    cmp_lines = cmp_md.splitlines()
    j = cmp_lines.index(compare.COMPARE_TABLE_HEADER)
    assert [line.replace("| neural-free | ", "| ", 1) for line in cmp_lines[j + 2 : j + 7]] == md[i + 2 : i + 7]


def test_results_independent_of_batch_size_and_workers(
    env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    methods: list[str] = []
    real = compare.multiprocessing.get_context

    def spy(method: str | None = None):
        methods.append(method)
        return real(method)

    monkeypatch.setattr(compare.multiprocessing, "get_context", spy)
    assert _run(env, _compare_config(env, "a.yaml", batch_size=1, workers=1), tmp_path / "a") == 0
    assert methods == []
    assert _run(env, _compare_config(env, "b.yaml", batch_size=3, workers=2), tmp_path / "b") == 0
    assert methods == ["spawn"] and compare.START_METHOD == "spawn"
    _, a = _load(tmp_path / "a")
    _, b = _load(tmp_path / "b")
    assert a["rows"] == b["rows"]
    drop = ("runtime_seconds",)
    assert {k: v for k, v in a["metadata"].items() if k not in drop} == {k: v for k, v in b["metadata"].items() if k not in drop}


def test_missing_checkpoint_exits_2(env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = env["tmp"] / "nowhere" / "checkpoint.pt"
    config = _compare_config(env, "m.yaml", models={"causal": str(env["checkpoints"]["causal"]), "bidirectional": str(missing)})
    assert _run(env, config, tmp_path / "out") == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and str(missing) in err and "bidirectional" in err
    assert not (tmp_path / "out").exists()


def test_bad_compare_config_exits_2(env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    config = _compare_config(env, "bad.yaml", models={"causal": str(env["checkpoints"]["causal"])})
    assert _run(env, config, tmp_path / "out") == 2
    assert "models" in capsys.readouterr().err
    config = _compare_config(env, "bad2.yaml", device="tpu")
    assert _run(env, config, tmp_path / "out") == 2
    assert "device" in capsys.readouterr().err
    raw = yaml.safe_load(_compare_config(env, "bad3.yaml").read_text(encoding="utf-8"))
    del raw["batch_size"]
    (env["tmp"] / "bad3.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert _run(env, env["tmp"] / "bad3.yaml", tmp_path / "out") == 2
    assert "batch_size" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_missing_eval_text_exits_2(env: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sub = tmp_path / "noset"
    sub.mkdir()
    evalset = _write_evalset(sub, _records(), write_text=False)
    eval_config = _write_eval_config(sub, evalset)
    config = _compare_config(env, "t.yaml", eval_config=str(eval_config))
    assert _run(env, config, tmp_path / "out") == 2
    assert "eval.jsonl" in capsys.readouterr().err


def test_shipped_compare_configs() -> None:
    for name, run_prefix in (("eval-compare.yaml", "m003"), ("eval-compare-smoke.yaml", "smoke")):
        cfg = compare.load_compare_config(PROJECT_DIR / "configs" / name)
        assert cfg.eval_config_path == PROJECT_DIR / "configs" / "eval.yaml"
        assert cfg.eval.top_n == 10
        assert cfg.models == {
            mode: PROJECT_DIR / "data" / "runs" / f"{run_prefix}-{mode}" / "checkpoint.pt" for mode in compare.MODEL_MODES
        }
    assert cli.DEFAULT_COMPARE_CONFIG == PROJECT_DIR / "configs" / "eval-compare.yaml"


# --------------------------------------------------------------------------- E6, E8, N2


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


def test_e6_gold_boundaries_use_neural_free_scores() -> None:
    lattice, connection = _kisha()
    gold = gold_paths(lattice, "記者")
    assert gold is not None
    res = cli.Resources(None, {}, connection, None, lambda rid, lid: True, 3)
    nf = cli.rank_scores(lattice, connection)
    # Two gold paths: 記者 (neural-free best, no inner boundary) and 記+者 (boundary at 1).
    assert [n for n, _ in best_gold_path(lattice, gold, nf)] == [0, 1, 5]
    model = LatticeScores(node=(0.0, -10.0, 5.0, 5.0, -10.0, 0.0), edge=lambda a, b: 0.0)
    assert [n for n, _ in best_gold_path(lattice, gold, model)] == [0, 2, 3, 5]
    record = {"output": "記者"}
    neural_free, neural = compare.score_modes(record, lattice, gold, res, [model])
    assert neural_free == cli.score_neural_free(record, lattice, gold, res)
    assert (neural_free.pred_boundaries, neural_free.gold_boundaries, neural_free.matched_boundaries) == (0, 0, 0)
    # The model predicts 記+者 (one boundary); the gold side stays the neural-free best gold path (none).
    assert (neural.pred_boundaries, neural.gold_boundaries, neural.matched_boundaries) == (1, 0, 0)
    pred = cli.predict(lattice, model, 3)
    from_model_gold = cli.score_prediction(lattice, model, pred, gold, "記者", res.is_boundary)
    assert from_model_gold.gold_boundaries == 1 and from_model_gold != neural
    assert neural == cli.score_prediction(lattice, model, pred, gold, "記者", res.is_boundary, gold_scores=nf)


def test_e8_neural_input_truncates_left_context_without_augmentation(
    env: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lattice, connection = _kisha()
    packed = pack_sample(lattice, connection)
    assert not packed.has_gold
    vocab = Vocab.build("".join(sorted(set(LONG_CONTEXT + "きしゃ"))))
    record = {"left_context": LONG_CONTEXT}
    item = compare.model_item(record, "きしゃ", packed, CTX)
    assert item.left_context == LONG_CONTEXT[-CTX:] and item.reading == "きしゃ" and item.packed is packed
    batch = build_batch([item], vocab, compare_stats(), CTX)
    assert batch.tokens[0].tolist() == vocab.encode(LONG_CONTEXT[-CTX:]) + [Vocab.SEP] + vocab.encode("きしゃ")
    for empty in ({"left_context": None}, {"left_context": ""}, {}):
        item = compare.model_item(empty, "きしゃ", packed, CTX)
        assert item.left_context == ""
        assert build_batch([item], vocab, compare_stats(), CTX).tokens[0].tolist() == [Vocab.SEP] + vocab.encode("きしゃ")
    with pytest.raises(ValueError):
        compare.model_item(record, "きしゃ", pack_sample(lattice, connection, gold_paths(lattice, "記者")), CTX)

    # Through the CLI: every model input is the row's own context cut to ctx_max_len and its whole
    # normalized reading, packed without gold, identical across runs (no augmentation).
    seen: list[list[tuple[str, str, bool]]] = []
    real = compare.build_batch

    def spy(items, vocab, cost_stats, ctx_max_len):
        seen.append([(it.left_context, it.reading, it.packed.has_gold) for it in items])
        return real(items, vocab, cost_stats, ctx_max_len)

    monkeypatch.setattr(compare, "build_batch", spy)
    assert _run(env, _compare_config(env, "e8.yaml", batch_size=100), tmp_path / "a") == 0
    first = [x for batch in seen for x in batch]
    seen.clear()
    assert _run(env, _compare_config(env, "e8.yaml", batch_size=100), tmp_path / "b") == 0
    assert [x for batch in seen for x in batch] == first
    ordered = [r for s in SUBSETS for r in _records() if r["subset"] == s]
    expected = [((r["left_context"] or "")[-CTX:], NORMALIZER.normalize(r["input"]).text, False) for r in ordered]
    assert first == expected * 2  # causal, then bidirectional
    assert ("ABCDEFG"[-CTX:], "きしゃ", False) in first


def compare_stats():
    from lattice_scorer.model import CostStats

    return CostStats(mean=200.0, std=100.0)


# --------------------------------------------------------------------------- real output (only with LATTICE_COMPARE_JSON)

REAL_JSON = os.environ.get("LATTICE_COMPARE_JSON")


def _report_table() -> list[list[str]]:
    text = (PROJECT_DIR / "reports" / "M002-baseline.md").read_text(encoding="utf-8")
    body = text.split("## ベースライン評価", 1)[1].split("\n## ", 1)[0]
    lines = body.splitlines()
    i = lines.index(cli.TABLE_HEADER)
    return [line.strip("| ").split(" | ") for line in lines[i + 2 : i + 7]]


@pytest.mark.skipif(not REAL_JSON, reason="set LATTICE_COMPARE_JSON to a CLI-produced compare.json")
def test_real_compare_json() -> None:
    path = Path(REAL_JSON)
    data = json.loads(path.read_text(encoding="utf-8"))
    rows = data["rows"]
    assert len(rows) == 15
    assert [(r["mode"], r["subset"], r["input"]) for r in rows] == EXPECTED_KEYS
    report = _report_table()
    nf_rows = [r for r in rows if r["mode"] == "neural-free"]
    assert [[r["subset"], r["input"], str(r["count"]), *(r[c] for c in cli.COLUMNS)] for r in nf_rows] == report
    assert report[-1][3] == "64.16%"
    meta = data["metadata"]
    assert list(meta) == list(compare.COMPARE_METADATA_KEYS)
    manifest = PROJECT_DIR / "evalsets" / "m002" / "manifest.tsv"
    assert meta["evalset_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert meta["top_n"] == 10
    assert meta["gate"] in {"pass", "fail"}
    assert meta["gate_baseline_top1"] == nf_rows[-1]["values"]["top1"]
    md = (path.parent / "compare.md").read_text(encoding="utf-8").splitlines()
    assert compare.COMPARE_TABLE_HEADER in md
