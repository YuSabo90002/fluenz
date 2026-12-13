"""CPU, offline tests for lattice_scorer.device (device resolution, env helper, attention, probe CLI)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from lattice_scorer import device
from lattice_scorer.device import (
    ATTENTION_BACKENDS,
    PROBE_KEYS,
    attention,
    configure_rocm_env,
    resolve_device,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------------- resolve_device


def test_resolve_cpu() -> None:
    assert resolve_device("cpu") == torch.device("cpu")


def test_resolve_cuda_and_auto_when_available(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("cuda") == torch.device("cuda", 0)
    assert resolve_device("auto") == torch.device("cuda", 0)


def test_resolve_cuda_unavailable_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        resolve_device("cuda")
    assert resolve_device("auto") == torch.device("cpu")


@pytest.mark.parametrize("name", ["gpu", "CUDA", "cuda:0", "", "rocm"])
def test_resolve_unknown_raises(name: str) -> None:
    with pytest.raises(ValueError):
        resolve_device(name)


# --------------------------------------------------------------------------- configure_rocm_env


def test_configure_rocm_env_sets_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    configure_rocm_env()
    assert os.environ["ROCR_VISIBLE_DEVICES"] == "0"


def test_configure_rocm_env_keeps_existing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ROCR_VISIBLE_DEVICES", "1")
    configure_rocm_env()
    assert os.environ["ROCR_VISIBLE_DEVICES"] == "1"


# --------------------------------------------------------------------------- attention


def _reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: torch.Tensor | None,
    is_causal: bool,
) -> torch.Tensor:
    """Hand-written softmax attention (True in the mask = may attend)."""
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    allowed = torch.ones(scores.shape, dtype=torch.bool)
    if is_causal:
        lq, lk = scores.shape[-2:]
        allowed = allowed & torch.ones(lq, lk, dtype=torch.bool).tril()
    if attn_mask is not None:
        allowed = allowed & attn_mask
    scores = scores.masked_fill(~allowed, float("-inf"))
    return torch.softmax(scores, dim=-1) @ v


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(123)
    q, k, v = (torch.randn(2, 3, 7, 8, generator=gen) for _ in range(3))
    lengths = torch.tensor([7, 4])
    key_padding = (torch.arange(7)[None, :] < lengths[:, None])[:, None, None, :]
    return q, k, v, key_padding


def test_attention_backends_tuple() -> None:
    assert ATTENTION_BACKENDS == ("auto", "math", "fused")


@pytest.mark.parametrize("backend", ["auto", "math"])
@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_attention_matches_hand_written(backend: str, is_causal: bool, masked: bool) -> None:
    q, k, v, key_padding = _inputs()
    mask = key_padding if masked else None
    out = attention(q, k, v, attn_mask=mask, is_causal=is_causal, backend=backend)
    expected = _reference_attention(q, k, v, mask, is_causal)
    assert out.shape == (2, 3, 7, 8)
    assert torch.allclose(out, expected, atol=1e-5, rtol=0), float((out - expected).abs().max())


@pytest.mark.parametrize("backend", ["", "MATH", "flash", "default", "efficient"])
def test_attention_unknown_backend_raises(backend: str) -> None:
    q, k, v, _ = _inputs()
    with pytest.raises(ValueError):
        attention(q, k, v, backend=backend)


def test_auto_is_math_on_rocm(monkeypatch: pytest.MonkeyPatch) -> None:
    """auto forces the MATH kernel when torch.version.hip is set."""
    seen: list[list] = []
    real = device.sdpa_kernel

    def spy(backends):  # type: ignore[no-untyped-def]
        seen.append(list(backends))
        return real(backends)

    monkeypatch.setattr(device, "sdpa_kernel", spy)
    q, k, v, _ = _inputs()
    monkeypatch.setattr(torch.version, "hip", "7.14.0-test")
    attention(q, k, v, backend="auto")
    assert seen == [[device.SDPBackend.MATH]]
    seen.clear()
    monkeypatch.setattr(torch.version, "hip", None)
    attention(q, k, v, backend="auto")
    assert seen == []  # torch's default kernel selection on non-ROCm builds


def test_fused_excludes_math(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list] = []
    real = device.sdpa_kernel

    def spy(backends):  # type: ignore[no-untyped-def]
        seen.append(list(backends))
        return real(backends)

    monkeypatch.setattr(device, "sdpa_kernel", spy)
    q, k, v, _ = _inputs()
    try:
        attention(q, k, v, backend="fused")
    except RuntimeError:
        pass  # no fused kernel for this input on this build: an error, never a MATH fallback
    assert seen and device.SDPBackend.MATH not in seen[0]


# --------------------------------------------------------------------------- probe CLI


def _run_probe(out_dir: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "lattice_scorer.device", "probe", "--out-dir", str(out_dir), *extra],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_probe_writes_both_files(tmp_path: Path) -> None:
    out_dir = tmp_path / "probe"
    result = _run_probe(out_dir)
    assert result.returncode == 0, result.stderr
    record = json.loads((out_dir / "probe.json").read_text(encoding="utf-8"))
    assert set(record) == set(PROBE_KEYS)
    assert record["torch_version"] == torch.__version__
    assert record["hip_version"] == torch.version.hip
    assert isinstance(record["gpu_available"], bool)
    for key in ("attention_math", "attention_fused", "bf16_autocast", "train_step"):
        assert isinstance(record[key], dict), key
    if not record["gpu_available"]:
        assert record["device_name"] is None and record["gcn_arch"] is None
        assert isinstance(record["reason"], str) and record["reason"]
        assert record["train_step"]["ok"] is True  # the CPU path still trains
    md = (out_dir / "probe.md").read_text(encoding="utf-8")
    for key in PROBE_KEYS:
        assert f"`{key}`" in md, key


def test_probe_require_hip_fails_on_cpu_build(tmp_path: Path) -> None:
    if torch.version.hip is not None:
        pytest.skip("ROCm torch build: --require-hip succeeds here")
    result = _run_probe(tmp_path / "probe", "--require-hip")
    assert result.returncode == 1
    assert (tmp_path / "probe" / "probe.json").is_file()
