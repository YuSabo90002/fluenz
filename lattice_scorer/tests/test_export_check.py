"""ONNX parity and latency check: ``python -m lattice_scorer.export.check`` (INTENT SC3, E2, E10, N3).

Offline and CPU: a tiny random-weight causal model saved as a checkpoint
under ``tmp_path``, exported with ``lattice_scorer.export.export_graphs``,
a minimal ``attachment.json`` carrying the checkpoint sha256, and
``check.DATA_DIR`` monkeypatched to a temporary ``data`` directory. The CLI
runs with ``--skip-latency``; the latency function is tested directly on
synthetic lattices. A CLI-produced ``check.json`` of a real run is checked
only when ``LATTICE_EXPORT_CHECK_JSON`` names it (set by the project Verify).
"""

from __future__ import annotations

import gzip
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

import lattice_scorer.export.check as check
from lattice_scorer.export import ATTACHMENT_FILE, CAND_ENCODER_FILE, EXPORT_EXAMPLE, SCORER_FILE, export_graphs
from lattice_scorer.export.attachment import sha256_file
from lattice_scorer.export.check import (
    CHECK_JSON,
    CHECK_LATENCY_KEYS,
    CHECK_MD,
    CHECK_METADATA_KEYS,
    LATENCY_TABLE_HEADER,
    PARITY_KEYS,
    PARITY_TABLE_HEADER,
    Sessions,
    render_markdown,
)
from lattice_scorer.export.inputs import MAX_TOKENS, spec_inputs
from lattice_scorer.lattice.node import Lattice, Node
from lattice_scorer.model import DEFAULT_MODEL_CONFIG, CostStats, LatticeScorer, ModelConfig, Vocab
from lattice_scorer.training import load_checkpoint_model
from lattice_scorer.training.checkpoint import CHECKPOINT_FORMAT, save_checkpoint

NUM_POS = 6
STATS = CostStats(mean=7526.238698985087, std=7628.673827492459)
CHARS = "あいうえおかきくけこさしすせそたちつてと雨飴目日木火水金土月今日はいい天気ですね"
TOLERANCE = 1e-4
CHECK_ENV = "LATTICE_EXPORT_CHECK_JSON"


def model_config(h_last: bool = False) -> ModelConfig:
    return ModelConfig.from_dict(
        {**DEFAULT_MODEL_CONFIG, "d_model": 32, "layers": 2, "heads": 4, "ffn": 64, "cand_hidden": 16, "pos_dim": 8, "h_last": h_last}
    )


def write_checkpoint(path: Path, h_last: bool = False, seed: int = 11) -> None:
    config = model_config(h_last)
    torch.manual_seed(seed)
    vocab = Vocab.build(CHARS)
    model = LatticeScorer(config, len(vocab), NUM_POS).eval()
    payload = {
        "format": CHECKPOINT_FORMAT,
        "step": 77,
        "model": model.state_dict(),
        "config": {"seed": 0, "model": config.to_dict()},
        "mozc_commit": "0" * 40,
        "dataset_revision": "1" * 40,
        "subsets": {"train_wikipedia.jsonl": 1},
        "vocab": vocab.to_dict(),
        "cost_stats": {"mean": STATS.mean, "std": STATS.std},
        "num_pos_ids": NUM_POS,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(path, payload)


@dataclass
class Tiny:
    root: Path
    checkpoint: Path
    onnx_dir: Path
    data_dir: Path
    testvectors: Path


def write_testvector(path: Path, tiny_checkpoint: Path, sha: str | None = None) -> None:
    """A minimal ``.json.gz`` testvector (only the fields the check reads) from the checkpoint's PyTorch output."""
    loaded = load_checkpoint_model(tiny_checkpoint, torch.device("cpu"))
    reading = "あめがふる"
    nodes = [Node(0, 0, "", 0, 0, 0, 0)]
    for s in range(len(reading)):
        nodes.append(Node(s, s + 1, reading[s], 1, 2, 3000 + 100 * s, 0))
        nodes.append(Node(s, s + 1, "雨", 3, 3, 32767, 1))
    nodes += [Node(0, 2, "雨が", 2, 4, 5000, 0), Node(5, 5, "", 0, 0, 0, 0)]
    lattice = Lattice(reading, nodes)
    inputs = spec_inputs("今日は", lattice, loaded.vocab)
    _, scores = check.reference_scores(loaded, "今日は", lattice)
    data = {
        "format": 1,
        "id": 1,
        "model": {"checkpoint_sha256": sha or sha256_file(tiny_checkpoint), "step": loaded.step, "alpha": 0.001},
        "onnx_inputs": {
            "tokens": inputs.tokens.tolist(),
            "read_offset": int(inputs.read_offset),
            "node_start": inputs.node_start.tolist(),
            "node_end": inputs.node_end.tolist(),
            "node_lid": inputs.node_lid.tolist(),
            "node_rid": inputs.node_rid.tolist(),
            "node_cost": inputs.node_cost.tolist(),
            "node_unk": inputs.node_unk.tolist(),
            "surface_ids": inputs.surface_ids.tolist(),
            "surface_len": inputs.surface_len.tolist(),
        },
        "node_scores": [float(x) for x in scores],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    path.write_bytes(gzip.compress(payload, mtime=0))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Tiny:
    root = tmp_path_factory.mktemp("check")
    checkpoint = root / "runs" / "tiny" / "checkpoint.pt"
    write_checkpoint(checkpoint)
    loaded = load_checkpoint_model(checkpoint, torch.device("cpu"))
    onnx_dir = root / "export"
    onnx_dir.mkdir()
    export_graphs(loaded, onnx_dir)
    (onnx_dir / ATTACHMENT_FILE).write_text(
        json.dumps({"format": 1, "checkpoint": {"file": "checkpoint.pt", "sha256": sha256_file(checkpoint), "step": 77}}),
        encoding="utf-8",
    )
    data_dir = root / "data"
    data_dir.mkdir()
    testvectors = root / "testvectors"
    write_testvector(testvectors / "01.json.gz", checkpoint)
    return Tiny(root, checkpoint, onnx_dir, data_dir, testvectors)


def cli(tiny: Tiny, out: Path, *extra: str, skip_latency: bool = True) -> int:
    argv = ["--checkpoint", str(tiny.checkpoint), "--onnx-dir", str(tiny.onnx_dir), "--out-dir", str(out), *extra]
    if skip_latency:
        argv.append("--skip-latency")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check, "DATA_DIR", tiny.data_dir)
        return check.main(argv)


@pytest.fixture(scope="module")
def report(tiny: Tiny) -> dict[str, Any]:
    out = tiny.data_dir / "export-check" / "tiny"
    assert cli(tiny, out, "--testvectors", str(tiny.testvectors)) == 0
    return json.loads((out / CHECK_JSON).read_text(encoding="utf-8"))


def required_present(rows: list[dict[str, Any]], graph: str) -> dict[str, bool]:
    mine = [r for r in rows if r["graph"] == graph]
    return {
        "N = 1": any(r["N"] == 1 for r in mine),
        "N = 2": any(r["N"] == 2 for r in mine),
        "L = 97": any(r["L"] == MAX_TOKENS for r in mine),
        "N >= 1000": any(r["N"] >= 1000 for r in mine),
    }


# --------------------------------------------------------------------------- E2


def test_e2_boundary_cases_run_and_match(report: dict[str, Any]) -> None:
    cfg = check.load_config(check.DEFAULT_CONFIG)
    assert any(c.N == 1 for c in cfg.cases) and any(c.N == 2 for c in cfg.cases)
    assert any(c.L == MAX_TOKENS for c in cfg.cases) and any(c.N >= 1000 for c in cfg.cases)
    assert list(report) == ["metadata", "parity", "latency", "pass"]
    rows = report["parity"]
    assert all(list(r) == list(PARITY_KEYS) for r in rows)
    for graph in ("scorer", "chain"):
        assert all(required_present(rows, graph).values()), (graph, required_present(rows, graph))
    cand = [(r["N"], r["S"]) for r in rows if r["graph"] == "cand_encoder"]
    assert len(set(cand)) >= 2 and (1, 1) in cand and any(s == 16 for _, s in cand)
    assert {r["graph"] for r in rows} == {"cand_encoder", "scorer", "chain", "testvector"}
    for r in rows:
        assert isinstance(r["max_abs_diff"], float) and r["max_abs_diff"] <= TOLERANCE, r
        assert r["pass"] is True
    # N3: no case has the export example's shape, and every scorer feed carries raw costs.
    assert report["metadata"]["export_example"] == EXPORT_EXAMPLE
    for r in rows:
        if r["graph"] == "cand_encoder":
            assert (r["N"], r["S"]) != (EXPORT_EXAMPLE["cand_encoder"]["N"], EXPORT_EXAMPLE["cand_encoder"]["S"])
        else:
            assert (r["L"], r["N"]) != (EXPORT_EXAMPLE["scorer"]["L"], EXPORT_EXAMPLE["scorer"]["N"])
            assert r["raw_cost"] is True
    assert {r["reference"] for r in rows if r["graph"] in ("scorer", "chain")} == {"build_batch", "graph-eager"}
    assert report["pass"] is True
    assert report["latency"] == [] and report["metadata"]["latency_skipped"] is True


def test_raw_costs_reach_the_scorer(tiny: Tiny, monkeypatch: pytest.MonkeyPatch) -> None:
    """N3: the node_cost fed to scorer.onnx is the raw Mozc cost, never the standardized one."""
    loaded = check.load_model(tiny.checkpoint)
    cfg = check.load_config(check.DEFAULT_CONFIG)
    sessions = Sessions(check.ort_session(tiny.onnx_dir / CAND_ENCODER_FILE), check.ort_session(tiny.onnx_dir / SCORER_FILE))
    fed: list[np.ndarray] = []
    real_run = sessions.scorer.run

    class Spy:
        def run(self, names: list[str], feed: dict[str, np.ndarray]) -> Any:
            fed.append(feed["node_cost"].copy())
            return real_run(names, feed)

    sessions.scorer = Spy()
    small = [c for c in cfg.cases if c.name == "small"]
    cfg = check.CheckConfig(cfg.path, cfg.seed, cfg.synthetic, tuple(small), cfg.cand_cases[:1], 0, 1, cfg.readings)
    check.parity_rows(loaded, sessions, cfg)
    _, _, nodes = check.synthetic_case(small[0], cfg, loaded.vocab.chars, NUM_POS)
    raw = np.array([n.cost for n in nodes], dtype=np.float32)
    assert fed and all(np.array_equal(f, raw) for f in fed)
    assert raw.max() > 100  # raw integer Mozc costs, not standardized values


# --------------------------------------------------------------------------- E10


def test_e10_cpu_fp32_reference(tiny: Tiny, report: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    import onnx

    calls: list[dict[str, Any]] = []
    real_forward = LatticeScorer.forward

    def spy(self: LatticeScorer, batch: Any) -> Any:
        node_scores, edge_scores = real_forward(self, batch)
        calls.append(
            {
                "autocast_cpu": torch.is_autocast_enabled("cpu"),
                "autocast_cuda": torch.is_autocast_enabled("cuda"),
                "grad": torch.is_grad_enabled(),
                "dtype": node_scores.dtype,
                "device": node_scores.device.type,
                "param_dtypes": {p.dtype for p in self.parameters()},
            }
        )
        return node_scores, edge_scores

    monkeypatch.setattr(LatticeScorer, "forward", spy)
    loaded = check.load_model(tiny.checkpoint)
    cfg = check.load_config(check.DEFAULT_CONFIG)
    small = tuple(c for c in cfg.cases if c.name in ("small", "no-context"))
    cfg = check.CheckConfig(cfg.path, cfg.seed, cfg.synthetic, small, cfg.cand_cases[1:2], 0, 1, cfg.readings)
    sessions = Sessions(check.ort_session(tiny.onnx_dir / CAND_ENCODER_FILE), check.ort_session(tiny.onnx_dir / SCORER_FILE))
    rows = check.parity_rows(loaded, sessions, cfg)
    assert rows and all(r["pass"] for r in rows)
    assert calls
    for c in calls:
        assert c["autocast_cpu"] is False and c["autocast_cuda"] is False
        assert c["grad"] is False
        assert c["dtype"] == torch.float32 and c["device"] == "cpu"
        assert c["param_dtypes"] == {torch.float32}
    for name in (CAND_ENCODER_FILE, SCORER_FILE):
        model = onnx.load(str(tiny.onnx_dir / name))
        floating = {onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.BFLOAT16, onnx.TensorProto.DOUBLE}
        float_types = {init.data_type for init in model.graph.initializer if init.data_type in floating}
        assert float_types == {onnx.TensorProto.FLOAT}, (name, float_types)
        for value in list(model.graph.input) + list(model.graph.output):
            assert value.type.tensor_type.elem_type in (onnx.TensorProto.FLOAT, onnx.TensorProto.INT64)
    meta = report["metadata"]
    assert list(meta) == list(CHECK_METADATA_KEYS)
    assert meta["reference"] == "pytorch-cpu-fp32"
    assert meta["tolerance"] == TOLERANCE
    assert meta["torch_version"] == torch.__version__
    assert meta["intra_op_num_threads"] == 1
    assert set(meta["dim_params"]) == {"cand_encoder", "scorer"}
    assert meta["dim_params"]["scorer"]["tokens"] == ["L"]


def test_no_device_option(tiny: Tiny) -> None:
    with pytest.raises(SystemExit) as exc:
        check.main(["--checkpoint", str(tiny.checkpoint), "--onnx-dir", str(tiny.onnx_dir), "--out-dir", "x", "--device", "cuda"])
    assert exc.value.code == 2


# --------------------------------------------------------------------------- failure paths


def test_perturbed_output_fails_with_both_files(tiny: Tiny, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    real = check.ort_session

    class Perturbed:
        def __init__(self, session: Any) -> None:
            self.session = session

        def run(self, names: list[str], feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            return [out + np.float32(1e-3) for out in self.session.run(names, feed)]

    def session(path: Path) -> Any:
        s = real(path)
        return Perturbed(s) if Path(path).name == SCORER_FILE else s

    monkeypatch.setattr(check, "ort_session", session)
    out = tiny.data_dir / "perturbed"
    assert cli(tiny, out) == 1
    data = json.loads((out / CHECK_JSON).read_text(encoding="utf-8"))
    assert data["pass"] is False
    assert all(not r["pass"] for r in data["parity"] if r["graph"] in ("scorer", "chain"))
    assert all(r["pass"] for r in data["parity"] if r["graph"] == "cand_encoder")
    md = (out / CHECK_MD).read_text(encoding="utf-8")
    assert md == render_markdown(data) and "FAIL" in md
    assert "error: parity above" in capsys.readouterr().err


def test_check_md_is_rendered_from_check_json(tiny: Tiny, report: dict[str, Any]) -> None:
    md = (tiny.data_dir / "export-check" / "tiny" / CHECK_MD).read_text(encoding="utf-8")
    assert md == render_markdown(report)
    assert PARITY_TABLE_HEADER in md.splitlines()
    assert "Result: pass" in md
    # Each parity row's reference is named, and the legend explains every reference (graph-eager for N = 1).
    for name in check.REFERENCES:
        assert f"- `{name}`: " in md
    assert "N = 1" in check.REFERENCE_NOTES["graph-eager"]
    with_latency = {**report, "latency": [dict.fromkeys(CHECK_LATENCY_KEYS, 1)]}
    assert LATENCY_TABLE_HEADER in render_markdown(with_latency).splitlines()


def _snapshot(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_testvector_sha_mismatch_exit_2(tiny: Tiny, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_testvector(tmp_path / "tv" / "01.json.gz", tiny.checkpoint, sha="f" * 64)
    before = _snapshot(tiny.data_dir)
    assert cli(tiny, tiny.data_dir / "tv-mismatch", "--testvectors", str(tmp_path / "tv")) == 2
    assert "checkpoint_sha256" in capsys.readouterr().err
    assert _snapshot(tiny.data_dir) == before


def test_testvectors_read_only_json_gz(tiny: Tiny, report: dict[str, Any], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # The committed .json.gz row is named by its id; a directory of plain *.json or a file that does not gunzip is exit 2.
    assert [r["case"] for r in report["parity"] if r["graph"] == "testvector"] == ["01"]
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "01.json").write_bytes(gzip.decompress((tiny.testvectors / "01.json.gz").read_bytes()))
    before = _snapshot(tiny.data_dir)
    assert cli(tiny, tiny.data_dir / "tv-plain", "--testvectors", str(plain)) == 2
    assert "no *.json.gz testvectors" in capsys.readouterr().err
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "01.json.gz").write_bytes(b"{}")
    assert cli(tiny, tiny.data_dir / "tv-broken", "--testvectors", str(broken)) == 2
    assert "cannot read testvector 01.json.gz" in capsys.readouterr().err
    assert _snapshot(tiny.data_dir) == before


def test_attachment_sha_mismatch_exit_2(tiny: Tiny, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    other = tmp_path / "onnx"
    other.mkdir()
    for name in (CAND_ENCODER_FILE, SCORER_FILE):
        (other / name).write_bytes((tiny.onnx_dir / name).read_bytes())
    (other / ATTACHMENT_FILE).write_text(json.dumps({"checkpoint": {"sha256": "0" * 64}}), encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check, "DATA_DIR", tiny.data_dir)
        argv = ["--checkpoint", str(tiny.checkpoint), "--onnx-dir", str(other), "--out-dir", str(tiny.data_dir / "a"), "--skip-latency"]
        assert check.main(argv) == 2
    assert "checkpoint.sha256" in capsys.readouterr().err
    assert not (tiny.data_dir / "a").exists()


def test_bad_inputs_exit_2(tiny: Tiny, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # OUT outside DATA_DIR.
    assert cli(tiny, tmp_path / "outside") == 2
    assert "inside the git-ignored data directory" in capsys.readouterr().err
    assert not (tmp_path / "outside").exists()
    # Missing checkpoint.
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check, "DATA_DIR", tiny.data_dir)
        argv = ["--checkpoint", str(tmp_path / "nope.pt"), "--onnx-dir", str(tiny.onnx_dir), "--out-dir", str(tiny.data_dir / "b")]
        assert check.main(argv + ["--skip-latency"]) == 2
    assert "checkpoint not found" in capsys.readouterr().err
    # h_last checkpoint.
    hlast = tmp_path / "hlast.pt"
    write_checkpoint(hlast, h_last=True)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check, "DATA_DIR", tiny.data_dir)
        argv = ["--checkpoint", str(hlast), "--onnx-dir", str(tiny.onnx_dir), "--out-dir", str(tiny.data_dir / "b"), "--skip-latency"]
        assert check.main(argv) == 2
    assert "h_last" in capsys.readouterr().err
    # Missing ONNX file.
    empty = tmp_path / "empty-onnx"
    empty.mkdir()
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(check, "DATA_DIR", tiny.data_dir)
        argv = ["--checkpoint", str(tiny.checkpoint), "--onnx-dir", str(empty), "--out-dir", str(tiny.data_dir / "b"), "--skip-latency"]
        assert check.main(argv) == 2
    assert CAND_ENCODER_FILE in capsys.readouterr().err
    # Missing Mozc files when latency is on.
    assert cli(tiny, tiny.data_dir / "b", "--mozc-dir", str(tmp_path / "no-mozc"), skip_latency=False) == 2
    assert "Mozc files missing" in capsys.readouterr().err
    assert not (tiny.data_dir / "b").exists()


@pytest.mark.parametrize("drop", ["n1-one-node", "n2-bos-eos", "l97-max-tokens", "n1200-dense", "no-context", "n1-s1", "n32-s16"])
def test_config_without_required_case_exit_2(tiny: Tiny, tmp_path: Path, drop: str, capsys: pytest.CaptureFixture[str]) -> None:
    raw = yaml.safe_load(check.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    raw["cases"] = [c for c in raw["cases"] if c["name"] != drop]
    raw["cand_encoder_cases"] = [c for c in raw["cand_encoder_cases"] if c["name"] != drop]
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    assert cli(tiny, tiny.data_dir / "c", "--config", str(path)) == 2
    assert "required boundary case" in capsys.readouterr().err
    assert not (tiny.data_dir / "c").exists()


def test_config_equal_to_export_example_exit_2(tiny: Tiny, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    raw = yaml.safe_load(check.DEFAULT_CONFIG.read_text(encoding="utf-8"))
    # L = 7 + 1 + 16 = 24, N = 38 + 2 = 40: the scorer export example.
    raw["cases"].append({"name": "example", "context": 7, "reading": 16, "spans": 38})
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    assert cli(tiny, tiny.data_dir / "d", "--config", str(path)) == 2
    assert "export example" in capsys.readouterr().err


def test_default_latency_readings_are_hand_written_hiragana() -> None:
    cfg = check.load_config(check.DEFAULT_CONFIG)
    assert sorted(cfg.readings) == [10, 20, 40]
    for target, text in cfg.readings.items():
        assert len(text) == target and check._is_hiragana(text)
    assert cfg.warmup >= 0 and cfg.repeats >= 1


# --------------------------------------------------------------------------- latency


def synthetic_lattice(length: int, seed: int) -> Lattice:
    rng = np.random.default_rng(seed)
    reading = "".join(CHARS[i] for i in rng.integers(0, 20, size=length))
    nodes = [Node(0, 0, "", 0, 0, 0, 0)]
    for s in range(length):
        nodes.append(Node(s, s + 1, reading[s], 1, 1, int(rng.integers(1000, 6000)), 0))
        if s + 2 <= length:
            nodes.append(Node(s, s + 2, "雨日", 2, 3, int(rng.integers(1000, 9000)), 0))
    nodes.append(Node(length, length, "", 0, 0, 0, 0))
    return Lattice(reading, nodes)


def test_latency_rows(tiny: Tiny) -> None:
    loaded = check.load_model(tiny.checkpoint)
    sessions = Sessions(check.ort_session(tiny.onnx_dir / CAND_ENCODER_FILE), check.ort_session(tiny.onnx_dir / SCORER_FILE))
    lattices = [(t, synthetic_lattice(t, t)) for t in (10, 20, 40)]
    rows = check.measure_latency(sessions, lattices, loaded, warmup=2, repeats=7)
    assert [(r["graph"], r["target_length"]) for r in rows] == [
        (g, t) for g in ("cand_encoder", "scorer") for t in (10, 20, 40)
    ]
    for r, (t, lat) in zip(rows, lattices * 2):
        assert list(r) == list(CHECK_LATENCY_KEYS)
        assert r["intra_op_num_threads"] == 1
        assert 0 < r["p50_ms"] <= r["p95_ms"]
        assert r["reading_length"] == t and r["num_nodes"] == len(lat.nodes) and r["L"] == t + 1
        assert (r["warmup"], r["repeats"]) == (2, 7)
    with pytest.raises(ValueError):
        check.measure_latency(sessions, lattices, loaded, warmup=0, repeats=0)


# --------------------------------------------------------------------------- real run (env-gated)


def test_real_check_json() -> None:
    value = os.environ.get(CHECK_ENV)
    if not value:
        pytest.skip(f"{CHECK_ENV} is not set (set by the project Verify to a CLI-produced check.json)")
    path = Path(value)
    assert path.is_file(), path
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["pass"] is True
    assert list(data["metadata"]) == list(CHECK_METADATA_KEYS)
    assert data["metadata"]["reference"] == "pytorch-cpu-fp32"
    rows = data["parity"]
    for graph in ("scorer", "chain"):
        assert all(required_present(rows, graph).values()), (graph, required_present(rows, graph))
    assert all(r["max_abs_diff"] is not None and r["max_abs_diff"] <= TOLERANCE for r in rows)
    assert all(r["raw_cost"] is True for r in rows if r["graph"] != "cand_encoder")
    assert any(r["graph"] == "testvector" for r in rows)
    latency = {(r["graph"], r["target_length"]) for r in data["latency"]}
    assert latency == {(g, t) for g in ("cand_encoder", "scorer") for t in (10, 20, 40)}
    assert all(r["intra_op_num_threads"] == 1 for r in data["latency"])
    assert (path.parent / CHECK_MD).read_text(encoding="utf-8") == render_markdown(data)
