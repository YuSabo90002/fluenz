"""Offline checks on lattice_scorer/uv.lock: torch per extra and the gfx1201-only rocm extra."""

from __future__ import annotations

import tomllib
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
CPU_INDEX = "https://download.pytorch.org/whl/cpu"
ROCM_INDEX = "https://download.pytorch.org/whl/rocm7.14"
PYPI = "https://pypi.org/simple"
ROCM_ONLY = ("torch", "rocm", "triton-rocm", "rocm-sdk-core", "rocm-sdk-libraries")


def _lock() -> dict:
    return tomllib.loads((PROJECT_DIR / "uv.lock").read_text(encoding="utf-8"))


def _project(lock: dict) -> dict:
    (entry,) = [p for p in lock["package"] if p["name"] == "lattice-scorer"]
    return entry


def _registry(package: dict) -> str | None:
    return package.get("source", {}).get("registry")


def _all_device_packs_allowed() -> bool:
    text = (PROJECT_DIR / "pyproject.toml").read_text(encoding="utf-8")
    return "all-device-pack fallback in use" in text


def test_torch_once_per_extra_from_its_index() -> None:
    extras = _project(_lock())["optional-dependencies"]
    cpu = [d for d in extras["cpu"] if d["name"] == "torch"]
    rocm = [d for d in extras["rocm"] if d["name"] == "torch"]
    assert cpu and len(rocm) == 1
    assert {d["version"].split("+")[0] for d in cpu} == {"2.15.0"}
    assert all(d["source"]["registry"] == CPU_INDEX for d in cpu)
    # The Linux cpu wheel (the plain 2.15.0 entry is the macOS wheel of the same index).
    assert any(d["version"] == "2.15.0+cpu" for d in cpu)
    assert rocm[0]["version"] == "2.15.0+rocm7.14"
    assert rocm[0]["source"]["registry"] == ROCM_INDEX


def test_cpu_and_rocm_extras_conflict() -> None:
    lock = _lock()
    groups = [{(c["package"], c["extra"]) for c in group} for group in lock.get("conflicts", [])]
    assert {("lattice-scorer", "cpu"), ("lattice-scorer", "rocm")} in groups


def test_torch_and_rocm_packages_never_from_pypi() -> None:
    for package in _lock()["package"]:
        if package["name"] in ROCM_ONLY or package["name"].startswith("rocm-sdk-"):
            registry = _registry(package)
            assert registry in (CPU_INDEX, ROCM_INDEX), (package["name"], package["version"], registry)
            assert registry != PYPI
            if package["name"] != "torch":
                assert registry == ROCM_INDEX, (package["name"], registry)


def test_rocm_extra_resolves_rocm_stack_from_rocm_index() -> None:
    lock = _lock()
    names = {p["name"]: p for p in lock["package"]}
    for name in ("rocm", "rocm-sdk-core", "rocm-sdk-libraries", "triton-rocm"):
        assert name in names, name
        assert _registry(names[name]) == ROCM_INDEX, name
    assert names["rocm"]["version"].startswith("7.14")


def test_device_pack_is_gfx1201_only() -> None:
    packs = sorted(p["name"] for p in _lock()["package"] if p["name"].startswith("rocm-sdk-device-"))
    assert "rocm-sdk-device-gfx1201" in packs
    if not _all_device_packs_allowed():
        assert packs == ["rocm-sdk-device-gfx1201"], packs
