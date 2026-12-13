"""Eval-set configuration (``configs/evalset.yaml``) with strict validation.

Every bad or missing key raises ``ConfigError`` naming the key. Relative
paths resolve against the ``lattice_scorer/`` directory.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from lattice_scorer.coverage.classify import Filters
from lattice_scorer.data.sample import METHODS
from lattice_scorer.data.stream import SUBSETS
from lattice_scorer.lattice.build import LatticeConfig

PROJECT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "evalset.yaml"

LATTICE_KEYS: tuple[str, ...] = (
    "max_word_len",
    "topk_per_span",
    "unk_max_len",
    "unk_pos_id",
    "unk_char_cost",
    "identity_cost",
    "unk_span_cost",
)


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class EvalsetConfig:
    manifest: Path
    meta: Path
    text: Path
    normalization_table: Path
    filters: Filters
    lattice: LatticeConfig
    subsets: tuple[str, ...] = SUBSETS
    rows_per_subset: int = 2500
    partial_fraction: float = 0.5
    selection_method: str = "buffered_shuffle"
    seed: int = 0
    buffer_size: int = 5000
    stride: int = 50


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_DIR / p


def display_path(path: Path) -> str:
    """``path`` relative to ``lattice_scorer/`` when inside it, else its file name (no absolute paths)."""
    try:
        return Path(path).resolve().relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return Path(path).name


def _get(mapping: Any, key: str, kind: type | tuple[type, ...], where: str) -> Any:
    if not isinstance(mapping, Mapping) or key not in mapping:
        raise ConfigError(f"missing config key {where}{key}")
    value = mapping[key]
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if isinstance(value, bool) and bool not in kinds:
        raise ConfigError(f"config key {where}{key} must be {'/'.join(k.__name__ for k in kinds)}, got {value!r}")
    if not isinstance(value, kinds):
        raise ConfigError(f"config key {where}{key} must be {'/'.join(k.__name__ for k in kinds)}, got {value!r}")
    return value


def _path(raw: Any, key: str) -> Path:
    value = _get(raw, key, str, "")
    if not value:
        raise ConfigError(f"config key {key} must be a non-empty path")
    return resolve(value)


def load_evalset_config(path: Path) -> EvalsetConfig:
    """Read and validate evalset.yaml; raise ConfigError naming the bad key."""
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, Mapping):
        raise ConfigError("config must be a mapping")
    rows = _get(raw, "rows_per_subset", int, "")
    if rows < 0:
        raise ConfigError("config key rows_per_subset must be non-negative")
    fraction = float(_get(raw, "partial_fraction", (int, float), ""))
    if not 0.0 <= fraction <= 1.0:
        raise ConfigError("config key partial_fraction must be within [0, 1]")
    selection = _get(raw, "selection", Mapping, "")
    method = _get(selection, "method", str, "selection.")
    if method not in METHODS:
        raise ConfigError(f"config key selection.method must be one of {METHODS}, got {method!r}")
    seed = _get(selection, "seed", int, "selection.")
    buffer_size = _get(selection, "buffer_size", int, "selection.")
    stride = _get(selection, "stride", int, "selection.")
    if buffer_size < 1 or stride < 1:
        raise ConfigError("config keys selection.buffer_size and selection.stride must be positive")
    subsets = _get(raw, "subsets", list, "")
    unknown = [s for s in subsets if s not in SUBSETS]
    if not subsets or unknown or len(set(subsets)) != len(subsets):
        raise ConfigError(f"config key subsets must list distinct names from {SUBSETS}, got {subsets!r}")
    length = _get(raw, "reading_length", Mapping, "")
    min_len = _get(length, "min", int, "reading_length.")
    max_len = _get(length, "max", int, "reading_length.")
    if not 0 <= min_len <= max_len:
        raise ConfigError("config keys reading_length.min/max must satisfy 0 <= min <= max")
    lattice_raw = _get(raw, "lattice", Mapping, "")
    lattice_values = {key: _get(lattice_raw, key, int, "lattice.") for key in LATTICE_KEYS}
    try:
        lattice = LatticeConfig(**lattice_values)
    except ValueError as exc:
        raise ConfigError(f"config key lattice: {exc}") from exc
    return EvalsetConfig(
        manifest=_path(raw, "manifest"),
        meta=_path(raw, "meta"),
        text=_path(raw, "text"),
        normalization_table=_path(raw, "normalization_table"),
        filters=Filters(min_len, max_len),
        lattice=lattice,
        subsets=tuple(s for s in SUBSETS if s in subsets),
        rows_per_subset=rows,
        partial_fraction=fraction,
        selection_method=method,
        seed=seed,
        buffer_size=buffer_size,
        stride=stride,
    )
