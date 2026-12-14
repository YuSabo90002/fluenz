"""Consistency checks for the committed M004 main-run artifacts (T008; INTENT SC1, SC3).

T008 ran, on the RX 9070, the subset count, the parallel 2M and 400k
training-set builds, the GPU step-time measurement, the four main runs
(2m-causal, 2m-bidirectional, 400k-causal, 400k-causal-hlast), and
``eval.py --mode full --config configs/eval-full.yaml``. Only aggregates,
logs, configs and timings are committed under lattice_scorer/reports/m004/
(never shards, checkpoints, ONNX files or dataset text; INTENT N1, N4).
These tests read only committed files (no network, no Mozc data, no GPU).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from lattice_scorer.data.stream import DATASET_REVISION, SUBSETS
from lattice_scorer.dict.fetch import MOZC_COMMIT
from lattice_scorer.evaluation import COLUMNS, TABLE_HEADER, format_percent
from lattice_scorer.evaluation import full
from lattice_scorer.training.config import load_train_config
from lattice_scorer.training.steptime import STEPTIME_BREAKDOWN_KEYS, STEPTIME_KEYS

PROJECT_DIR = Path(__file__).resolve().parent.parent
ART = PROJECT_DIR / "reports" / "m004"
CONFIGS = PROJECT_DIR / "configs"
M002_REPORT = PROJECT_DIR / "reports" / "M002-baseline.md"
MANIFEST = PROJECT_DIR / "evalsets" / "m002" / "manifest.tsv"

# run name -> rows per subset of its training set
RUNS: dict[str, int] = {
    "2m-causal": 1_000_000,
    "2m-bidirectional": 1_000_000,
    "400k-causal": 200_000,
    "400k-causal-hlast": 200_000,
}
TRAINSETS: dict[str, int] = {"2m": 1_000_000, "400k": 200_000}
FULL_MODES = ("neural-free", "causal", "bidirectional", "causal-400k", "causal-hlast-400k")
LATENCY_LENGTHS = (10, 20, 40)
PARITY_BOUND = 1e-4
PARAMS_MIN, PARAMS_MAX = 10_000_000, 20_000_000


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _json(name: str) -> dict:
    return json.loads((ART / name).read_text(encoding="utf-8"))


def _config(run: str) -> dict:
    return yaml.safe_load((CONFIGS / f"train-m004-{run}.yaml").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- run logs and configs


@pytest.mark.parametrize("run", list(RUNS))
def test_run_log_and_config_copy(run: str) -> None:
    run_dir = ART / "runs" / run
    copied = (run_dir / "config.yaml").read_bytes()
    assert copied == (CONFIGS / f"train-m004-{run}.yaml").read_bytes(), run
    config = yaml.safe_load(copied)
    parsed = load_train_config(run_dir / "config.yaml")
    records = _records(run_dir / "log.jsonl")
    start = records[0]
    assert start["event"] == "start"
    assert start["seed"] == config["seed"]
    assert start["config"] == parsed.to_dict()
    assert start["mozc_commit"] == MOZC_COMMIT
    assert start["dataset_revision"] == DATASET_REVISION
    assert start["subsets"] == {s: RUNS[run] for s in SUBSETS}
    assert start["total_samples"] == RUNS[run] * len(SUBSETS)
    assert str(start["device"]).startswith("cuda")
    assert PARAMS_MIN <= start["num_parameters"] <= PARAMS_MAX
    assert records[-1] == {"event": "done", "step": config["train"]["steps"]}
    steps = [r for r in records if r["event"] == "step"]
    assert steps and steps[-1]["step"] == config["train"]["steps"]
    for record in records:
        if record["event"] == "start":
            assert str(record["device"]).startswith("cuda"), run


def test_run_configs_share_steps_and_differ_only_in_direction_trainset_hlast() -> None:
    configs = {run: _config(run) for run in RUNS}
    steps = {c["train"]["steps"] for c in configs.values()}
    assert len(steps) == 1
    # About one epoch of the 2M set or less (Approach budget rule), at least 30,000 steps.
    assert 30_000 <= steps.pop()

    def strip(c: dict) -> dict:
        c = json.loads(json.dumps(c))
        c["model"].pop("direction")
        c["model"].pop("h_last", None)
        c.pop("trainset")
        return c

    base = strip(configs["2m-causal"])
    for run, c in configs.items():
        assert strip(c) == base, run
    assert configs["2m-causal"]["model"]["direction"] == "causal"
    assert configs["2m-bidirectional"]["model"]["direction"] == "bidirectional"
    assert configs["400k-causal"]["model"]["direction"] == "causal"
    assert configs["400k-causal-hlast"]["model"]["direction"] == "causal"
    assert configs["400k-causal-hlast"]["model"]["h_last"] is True
    for run in ("2m-causal", "2m-bidirectional", "400k-causal"):
        assert not configs[run]["model"].get("h_last", False), run
    for run in RUNS:
        size = run.split("-", 1)[0]
        assert configs[run]["trainset"] == f"data/trainset/m004-{size}", run


# --------------------------------------------------------------------------- training sets


@pytest.mark.parametrize("name", list(TRAINSETS))
def test_trainset_meta_check_and_build_log(name: str) -> None:
    rows = TRAINSETS[name]
    meta = _json(f"trainset-{name}-meta.json")
    assert "charset" not in meta
    assert meta["subsets"] == {s: rows for s in SUBSETS}
    assert meta["total"] == rows * len(SUBSETS)
    assert meta["mozc_commit"] == MOZC_COMMIT
    assert meta["dataset_revision"] == DATASET_REVISION
    for subset in SUBSETS:
        per = meta["per_subset"][subset]
        assert per["selected"] == rows
        assert per["streamed"] > rows
        assert isinstance(per["dropped"], dict) and per["dropped"]
        assert all(isinstance(v, int) and v >= 0 for v in per["dropped"].values())
    check = (ART / f"trainset-{name}-check.txt").read_text(encoding="utf-8")
    assert check.strip().splitlines()[-1] == "overlap: 0"
    log = _records(ART / f"trainset-{name}-build-log.jsonl")
    assert {r["event"] for r in log} <= {"start", "resume", "progress", "stopped", "done"}
    done = [r for r in log if r["event"] == "done"]
    assert done and done[-1]["workers"] > 1
    assert done[-1]["samples"] == rows * len(SUBSETS)
    for key in ("seconds", "samples_per_second"):
        assert done[-1][key] > 0


def test_subset_counts() -> None:
    counts = _json("subset-counts.json")
    assert counts["dataset_revision"] == DATASET_REVISION
    assert counts["seconds"] > 0
    meta = _json("trainset-2m-meta.json")
    for subset in SUBSETS:
        entry = counts["subsets"][subset]
        assert entry["rows"] > 0
        assert 0 < entry["train_partition"] <= entry["rows"]
        assert entry["rows"] >= meta["per_subset"][subset]["streamed"]


@pytest.mark.parametrize("direction", ["causal", "bidirectional"])
def test_steptime_gpu(direction: str) -> None:
    data = _json(f"steptime-gpu-{direction}.json")
    for key in (*STEPTIME_KEYS, *STEPTIME_BREAKDOWN_KEYS):
        assert key in data, key
    assert str(data["device"]).startswith("cuda")
    assert data["direction"] == direction
    assert data["config"] == f"configs/train-m004-2m-{direction}.yaml"
    assert PARAMS_MIN <= data["num_parameters"] <= PARAMS_MAX
    assert data["total_ms_median"] > 0


# --------------------------------------------------------------------------- full-metrics evaluation


def _m002_rows() -> list[list[str]]:
    text = M002_REPORT.read_text(encoding="utf-8")
    body = text.split("## ベースライン評価", 1)[1].split("\n## ", 1)[0]
    lines = body.splitlines()
    i = lines.index(TABLE_HEADER)
    out = []
    for line in lines[i + 2 :]:
        if not line.startswith("|"):
            break
        out.append([c.strip() for c in line.strip().strip("|").split("|")])
    return out


def test_full_json_metadata_and_modes() -> None:
    data = _json("full.json")
    meta = data["metadata"]
    assert list(meta) == list(full.FULL_METADATA_KEYS)
    assert meta["mode"] == full.FULL_MODE
    assert meta["mozc_commit"] == MOZC_COMMIT
    assert meta["dataset_revision"] == DATASET_REVISION
    assert meta["evalset_manifest_sha256"] == hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    assert meta["device"]
    assert list(meta["models"]) == list(FULL_MODES[1:])
    eval_cfg = yaml.safe_load((CONFIGS / "eval-full.yaml").read_text(encoding="utf-8"))
    assert list(eval_cfg["models"]) == list(FULL_MODES[1:])
    steps = _config("2m-causal")["train"]["steps"]
    for label, model in meta["models"].items():
        assert model["step"] == steps, label
        assert PARAMS_MIN <= model["num_parameters"] <= PARAMS_MAX, label
    assert meta["models"]["causal-hlast-400k"]["h_last"] is True
    assert meta["models"]["bidirectional"]["direction"] == "bidirectional"
    modes = []
    for row in data["rows"]:
        if row["mode"] not in modes:
            modes.append(row["mode"])
    assert modes == list(FULL_MODES)
    for section in ("calibration", "theta", "context", "boundary"):
        assert {r["mode"] for r in data[section]} == set(FULL_MODES), section


def test_full_neural_free_rows_equal_m002_report() -> None:
    data = _json("full.json")
    nf = [r for r in data["rows"] if r["mode"] == "neural-free"]
    got = [[r["subset"], r["input"], str(r["count"]), *(format_percent(r["values"][c]) for c in COLUMNS)] for r in nf]
    assert got == _m002_rows()


def test_full_calibration_theta_context() -> None:
    data = _json("full.json")
    for cell in data["calibration"]:
        assert len(cell["bins"]) == full.RELIABILITY_BINS
    cells = {(c["mode"], c["subset"], c["input"]) for c in data["calibration"]}
    for key in cells:
        thetas = [t["theta"] for t in data["theta"] if (t["mode"], t["subset"], t["input"]) == key]
        assert tuple(thetas) == full.THETAS, key
    for mode in FULL_MODES:
        groups = [c["group"] for c in data["context"] if c["mode"] == mode]
        assert tuple(groups) == full.CONTEXT_GROUPS, mode


def test_full_latency_per_model() -> None:
    data = _json("full.json")
    got = {(r["mode"], r["target_length"]) for r in data["latency"]}
    assert got == {(m, t) for m in FULL_MODES[1:] for t in LATENCY_LENGTHS}
    for r in data["latency"]:
        assert r["parity_max_abs_diff"] <= PARITY_BOUND, r
        assert 0 < r["p50_ms"] <= r["p95_ms"], r
        assert r["intra_op_num_threads"] == 1


def test_full_md_renders_full_json() -> None:
    data = _json("full.json")
    md = (ART / "full.md").read_text(encoding="utf-8")
    assert md == full.render_markdown(data)
    lines = md.splitlines()
    for header in (
        full.FULL_TABLE_HEADER,
        full.CALIBRATION_TABLE_HEADER,
        full.THETA_TABLE_HEADER,
        full.CONTEXT_TABLE_HEADER,
        full.BOUNDARY_TABLE_HEADER,
        full.LATENCY_TABLE_HEADER,
    ):
        assert header in lines, header


def test_no_dataset_text_in_committed_artifacts() -> None:
    for path in ART.rglob("*"):
        if path.is_file() and path.suffix in (".json", ".jsonl", ".md", ".txt"):
            text = path.read_text(encoding="utf-8")
            for key in ('"charset"', '"left_context"', '"output"'):
                assert key not in text, f"{path}: {key}"
