"""Environment checks: the devShell + uv environment provides the pinned stack."""

from __future__ import annotations

import platform
import sys

import pytest


def test_interpreter_is_cpython_312() -> None:
    assert platform.python_implementation() == "CPython"
    assert sys.version_info[:2] == (3, 12)


def test_torch_is_pinned_cpu_build() -> None:
    import torch

    if torch.version.hip is not None:
        pytest.skip(f"ROCm torch build (hip {torch.version.hip}); the CPU-build check applies to `uv sync --extra cpu`")
    assert torch.__version__.startswith("2.15.0"), torch.__version__
    assert torch.version.cuda is None, torch.version.cuda
    assert torch.version.hip is None, torch.version.hip
    assert torch.tensor([1.0, 2.0]).sum().item() == 3.0


def test_torch_is_pinned_rocm_build() -> None:
    import torch

    if torch.version.hip is None:
        pytest.skip("CPU torch build; the ROCm-build check applies to `uv sync --extra rocm`")
    assert torch.__version__.startswith("2.15.0"), torch.__version__
    assert "rocm" in torch.__version__, torch.__version__
    assert torch.version.cuda is None, torch.version.cuda
    assert torch.tensor([1.0, 2.0]).sum().item() == 3.0


def test_onnxruntime_has_cpu_provider() -> None:
    import onnxruntime

    assert "CPUExecutionProvider" in onnxruntime.get_available_providers()


def test_datasets_imports() -> None:
    import datasets

    assert datasets.__version__


def test_package_imports() -> None:
    import lattice_scorer

    assert lattice_scorer.__version__
