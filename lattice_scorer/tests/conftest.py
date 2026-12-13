"""Shared pytest infrastructure for lattice_scorer tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

NETWORK_ENV = "LATTICE_NETWORK_TESTS"
MOZC_DIR = Path(__file__).resolve().parent.parent / "data" / "mozc"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        f"network: test needs network access; runs only when {NETWORK_ENV}=1",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get(NETWORK_ENV) == "1":
        return
    skip_network = pytest.mark.skip(reason=f"network test; set {NETWORK_ENV}=1 to run")
    for item in items:
        if "network" in item.keywords:
            item.add_marker(skip_network)


@pytest.fixture
def mozc_dir() -> Path:
    """Directory lattice_scorer/data/mozc; skips when id.def is absent."""
    if not (MOZC_DIR / "id.def").is_file():
        pytest.skip(f"Mozc dictionary not downloaded: {MOZC_DIR / 'id.def'} is absent")
    return MOZC_DIR
