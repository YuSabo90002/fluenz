"""Training step-time command and the committed M003 timing/probe artifacts (T007; INTENT SC5 input).

``test_steptime_cli_on_synthetic_trainset`` runs the steptime module on CPU
for 2 steps on a synthetic trainset written with ``write_trainset`` (offline,
``tmp_path`` only). The other tests check the committed artifacts under
``reports/m003/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from lattice_scorer.device import PROBE_KEYS
from lattice_scorer.training.steptime import STEPTIME_BREAKDOWN_KEYS, STEPTIME_KEYS, main
from test_train import write_config, write_set

PROJECT_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_DIR / "reports" / "m003"
M004_DIR = PROJECT_DIR / "reports" / "m004"
TIMINGS = ("load_ms_median", "step_ms_median", "total_ms_median", "samples_per_second")


@pytest.fixture(autouse=True)
def _keep_threads():
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


def _load(name: str) -> dict:
    return json.loads((REPORT_DIR / name).read_text(encoding="utf-8"))


def test_steptime_cli_on_synthetic_trainset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trainset = tmp_path / "trainset"
    write_set(trainset)
    # The config names a missing trainset; --trainset overrides it.
    config = write_config(tmp_path / "train.yaml", tmp_path / "nowhere")
    out = tmp_path / "out"
    code = main(["--config", str(config), "--device", "cpu", "--steps", "2", "--warmup", "1",
                 "--trainset", str(trainset), "--out-dir", str(out)])
    assert code == 0
    record = json.loads((out / "steptime.json").read_text(encoding="utf-8"))
    for key in STEPTIME_KEYS:
        assert key in record, key
    assert record["device"] == "cpu" and record["hip_version"] in (None, torch.version.hip)
    assert record["steps"] == 2 and record["warmup"] == 1
    assert record["batch_size"] == 5 and record["direction"] == "causal" and record["num_workers"] == 0
    assert record["threads"] == 2 and record["trainset"] == str(trainset) and record["config"] == str(config)
    for key in TIMINGS:
        assert record[key] > 0, key
    assert record["total_ms_median"] >= record["step_ms_median"]
    md = (out / "steptime.md").read_text(encoding="utf-8")
    assert "data loader wait" in md and "Samples per second" in md
    # M004 CPU/device split, measured in the main process.
    assert STEPTIME_BREAKDOWN_KEYS == (
        "read_ms_median", "featurize_ms_median", "to_device_ms_median", "device_ms_median", "num_parameters")
    for key in STEPTIME_BREAKDOWN_KEYS:
        assert record[key] > 0, key
    assert isinstance(record["num_parameters"], int)
    assert "feature building" in md and "device step" in md
    # No checkpoints or logs.
    assert sorted(p.name for p in out.iterdir()) == ["steptime.json", "steptime.md"]
    capsys.readouterr()


def test_steptime_rejects_bad_steps(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trainset = tmp_path / "trainset"
    write_set(trainset)
    config = write_config(tmp_path / "train.yaml", trainset)
    assert main(["--config", str(config), "--device", "cpu", "--steps", "0", "--out-dir", str(tmp_path / "o")]) == 2
    assert "--steps" in capsys.readouterr().err


def test_committed_cpu_steptime() -> None:
    record = _load("steptime-cpu.json")
    for key in STEPTIME_KEYS:
        assert key in record, key
    assert record["device"] == "cpu"
    for key in TIMINGS:
        assert record[key] > 0, key
    assert record["direction"] == "causal" and record["config"].endswith("train-causal.yaml")


def test_committed_probe_and_gpu_artifacts() -> None:
    probe = _load("probe.json")
    assert set(PROBE_KEYS) <= probe.keys()
    gpu_json = REPORT_DIR / "steptime-gpu.json"
    if probe["gpu_available"] is True and not probe["reason"]:
        record = _load("steptime-gpu.json")
        for key in STEPTIME_KEYS:
            assert key in record, key
        assert record["device"].startswith("cuda") and record["hip_version"]
        for key in TIMINGS:
            assert record[key] > 0, key
        assert (REPORT_DIR / "gpu-checks.txt").is_file() and (REPORT_DIR / "gpu-checks.txt").stat().st_size > 0
    else:
        assert isinstance(probe["reason"], str) and probe["reason"].strip()
        assert not gpu_json.exists()


def test_committed_m004_cpu_steptime() -> None:
    record = json.loads((M004_DIR / "steptime-cpu.json").read_text(encoding="utf-8"))
    for key in STEPTIME_KEYS + STEPTIME_BREAKDOWN_KEYS:
        assert key in record, key
    assert record["device"] == "cpu"
    for key in TIMINGS + STEPTIME_BREAKDOWN_KEYS:
        assert record[key] > 0, key
    assert record["direction"] == "causal" and record["config"].endswith("train-m004-2m-causal.yaml")
    # The smoke vocabulary is small, so num_parameters is not held to the 10-20M range here.
    assert record["model"]["d_model"] == 384 and record["model"]["h_last"] is False
