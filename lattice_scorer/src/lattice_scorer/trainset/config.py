"""Training-set configuration (``configs/trainset.yaml``) with strict validation.

Every bad, missing, or unknown key raises ``ConfigError`` naming the key.
Relative paths resolve against the ``lattice_scorer/`` directory. Filters,
lattice settings, the normalization table, and the M002 manifest come from
the eval-set config named by ``evalset_config`` (read, never changed).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from lattice_scorer.data.stream import SUBSETS
from lattice_scorer.evalset.config import ConfigError, EvalsetConfig, display_path, load_evalset_config, resolve

__all__ = ["ALL_ROWS", "AUGMENT_KINDS", "ConfigError", "TrainsetConfig", "load_trainset_config"]

#: ``rows_per_subset`` value meaning "no cap: process each subset to the end of its stream".
ALL_ROWS = "all"

#: Augmentation kinds, in the order they are applied and listed in ``TrainSample.augment``.
AUGMENT_KINDS: tuple[str, ...] = ("partial", "head_to_context", "empty_context")

_TOP_KEYS = (
    "evalset_config",
    "out_dir",
    "subsets",
    "rows_per_subset",
    "ctx_max_len",
    "augment",
    "selection",
    "shard_size",
    "workers",
)
_SELECTION_KEYS = ("seed", "buffer_size")


@dataclass(frozen=True)
class TrainsetConfig:
    """``rows_per_subset`` is an int cap or ``None`` (``all`` in the YAML: no cap).

    ``workers`` (build processes, default 1) never reaches ``as_meta``: the
    built set does not depend on it.
    """

    evalset_config: Path
    evalset: EvalsetConfig
    out_dir: Path
    subsets: tuple[str, ...]
    rows_per_subset: int | None
    ctx_max_len: int
    fractions: dict[str, float]
    seed: int
    buffer_size: int
    shard_size: int
    workers: int = 1

    def as_meta(self) -> dict[str, Any]:
        """The build config as plain JSON data (paths relative to ``lattice_scorer/``)."""
        return {
            "evalset_config": display_path(self.evalset_config),
            "out_dir": display_path(self.out_dir),
            "subsets": list(self.subsets),
            "rows_per_subset": ALL_ROWS if self.rows_per_subset is None else self.rows_per_subset,
            "ctx_max_len": self.ctx_max_len,
            "augment": {kind: self.fractions[kind] for kind in AUGMENT_KINDS},
            "selection": {"method": "buffered_shuffle", "seed": self.seed, "buffer_size": self.buffer_size},
            "shard_size": self.shard_size,
        }


def _get(mapping: Any, key: str, kind: type | tuple[type, ...], where: str) -> Any:
    if not isinstance(mapping, Mapping) or key not in mapping:
        raise ConfigError(f"missing config key {where}{key}")
    value = mapping[key]
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if (isinstance(value, bool) and bool not in kinds) or not isinstance(value, kinds):
        raise ConfigError(f"config key {where}{key} must be {'/'.join(k.__name__ for k in kinds)}, got {value!r}")
    return value


def _no_unknown(mapping: Mapping[str, Any], allowed: tuple[str, ...], where: str) -> None:
    for key in mapping:
        if key not in allowed:
            raise ConfigError(f"unknown config key {where}{key}")


def load_trainset_config(path: Path) -> TrainsetConfig:
    """Read and validate trainset.yaml (and the eval-set config it names); raise ConfigError naming the key."""
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, Mapping):
        raise ConfigError("config must be a mapping")
    _no_unknown(raw, _TOP_KEYS, "")

    evalset_value = _get(raw, "evalset_config", str, "")
    out_value = _get(raw, "out_dir", str, "")
    if not evalset_value or not out_value:
        raise ConfigError("config keys evalset_config and out_dir must be non-empty paths")
    subsets = _get(raw, "subsets", list, "")
    unknown = [s for s in subsets if s not in SUBSETS]
    if not subsets or unknown or len(set(subsets)) != len(subsets):
        raise ConfigError(f"config key subsets must list distinct names from {SUBSETS}, got {subsets!r}")
    rows_value = _get(raw, "rows_per_subset", (int, str), "")
    if isinstance(rows_value, str):
        if rows_value != ALL_ROWS:
            raise ConfigError(f"config key rows_per_subset must be a non-negative int or {ALL_ROWS!r}, got {rows_value!r}")
        rows: int | None = None
    else:
        if rows_value < 0:
            raise ConfigError("config key rows_per_subset must be non-negative")
        rows = rows_value
    ctx_max_len = _get(raw, "ctx_max_len", int, "")
    if ctx_max_len < 0:
        raise ConfigError("config key ctx_max_len must be non-negative")

    augment = _get(raw, "augment", Mapping, "")
    _no_unknown(augment, AUGMENT_KINDS, "augment.")
    fractions: dict[str, float] = {}
    for kind in AUGMENT_KINDS:
        value = float(_get(augment, kind, (int, float), "augment."))
        if not 0.0 <= value <= 1.0:
            raise ConfigError(f"config key augment.{kind} must be within [0, 1]")
        fractions[kind] = value

    selection = _get(raw, "selection", Mapping, "")
    _no_unknown(selection, _SELECTION_KEYS, "selection.")
    seed = _get(selection, "seed", int, "selection.")
    buffer_size = _get(selection, "buffer_size", int, "selection.")
    if buffer_size < 1:
        raise ConfigError("config key selection.buffer_size must be positive")
    shard_size = _get(raw, "shard_size", int, "")
    if shard_size < 1:
        raise ConfigError("config key shard_size must be positive")
    workers = 1
    if "workers" in raw:
        workers = _get(raw, "workers", int, "")
        if workers < 1:
            raise ConfigError("config key workers must be at least 1")

    evalset_path = resolve(evalset_value)
    if not evalset_path.is_file():
        raise ConfigError(f"config key evalset_config: file not found: {evalset_path}")
    try:
        evalset = load_evalset_config(evalset_path)
    except ConfigError as exc:
        raise ConfigError(f"config key evalset_config ({display_path(evalset_path)}): {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"config key evalset_config ({display_path(evalset_path)}): {exc}") from exc

    return TrainsetConfig(
        evalset_config=evalset_path,
        evalset=evalset,
        out_dir=resolve(out_value),
        subsets=tuple(s for s in SUBSETS if s in subsets),
        rows_per_subset=rows,
        ctx_max_len=ctx_max_len,
        fractions=fractions,
        seed=seed,
        buffer_size=buffer_size,
        shard_size=shard_size,
        workers=workers,
    )
