"""Model hyperparameters (spec §7.1-§7.4; SYNTHESIS Settled "Model").

``ModelConfig.from_dict`` follows the repo config convention: a missing or
unknown key, a wrong type, or a bad value raises ``ModelConfigError`` (a
``ValueError``) whose message names the key. ``DEFAULT_MODEL_CONFIG`` is the
spec's initial size (d_model 256, 6 layers, 4 heads, FFN 1024), the
``ctx_max_len`` of INTENT E3 (32 characters), and α initialised to 0.0009
(M002 decision point 4, INTENT User rulings item 3).

``h_last`` (M004, default False) appends the reading encoder's hidden state at
the reading's last token to the node features. It is the only key
``from_dict`` fills when absent, so M003 checkpoints and configs (written
before the key existed) keep loading with the M003 model shape.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from lattice_scorer.device import ATTENTION_BACKENDS

DIRECTIONS: tuple[str, ...] = ("causal", "bidirectional")

MODEL_CONFIG_KEYS: tuple[str, ...] = (
    "direction",
    "d_model",
    "layers",
    "heads",
    "ffn",
    "dropout",
    "ctx_max_len",
    "max_reading_len",
    "cand_hidden",
    "pos_dim",
    "attention_backend",
    "alpha_init",
    "h_last",
)

# Keys ``from_dict`` fills from ``DEFAULT_MODEL_CONFIG`` when absent (M003 compatibility).
DEFAULTED_MODEL_CONFIG_KEYS: tuple[str, ...] = ("h_last",)

DEFAULT_MODEL_CONFIG: dict[str, Any] = {
    "direction": "causal",
    "d_model": 256,
    "layers": 6,
    "heads": 4,
    "ffn": 1024,
    "dropout": 0.1,
    "ctx_max_len": 32,
    "max_reading_len": 64,
    "cand_hidden": 256,
    "pos_dim": 64,
    "attention_backend": "auto",
    "alpha_init": 0.0009,
    "h_last": False,
}


class ModelConfigError(ValueError):
    pass


def _int(d: Mapping[str, Any], key: str, minimum: int) -> int:
    value = d[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelConfigError(f"model config key {key} must be int, got {value!r}")
    if value < minimum:
        raise ModelConfigError(f"model config key {key} must be >= {minimum}, got {value!r}")
    return value


def _float(d: Mapping[str, Any], key: str) -> float:
    value = d[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelConfigError(f"model config key {key} must be a number, got {value!r}")
    if not math.isfinite(float(value)):
        raise ModelConfigError(f"model config key {key} must be finite, got {value!r}")
    return float(value)


def _bool(d: Mapping[str, Any], key: str) -> bool:
    value = d[key]
    if not isinstance(value, bool):
        raise ModelConfigError(f"model config key {key} must be a bool, got {value!r}")
    return value


def _choice(d: Mapping[str, Any], key: str, choices: tuple[str, ...]) -> str:
    value = d[key]
    if not isinstance(value, str) or value not in choices:
        raise ModelConfigError(f"model config key {key} must be one of {choices}, got {value!r}")
    return value


@dataclass(frozen=True)
class ModelConfig:
    direction: str
    d_model: int
    layers: int
    heads: int
    ffn: int
    dropout: float
    ctx_max_len: int
    max_reading_len: int
    cand_hidden: int
    pos_dim: int
    attention_backend: str
    alpha_init: float
    h_last: bool = False

    @property
    def causal(self) -> bool:
        return self.direction == "causal"

    @property
    def num_positions(self) -> int:
        """Position-table size: ``ctx_max_len`` context characters, SEP, and the reading."""
        return self.ctx_max_len + 1 + self.max_reading_len

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ModelConfig:
        if not isinstance(d, Mapping):
            raise ModelConfigError("model config must be a mapping")
        for key in d:
            if key not in MODEL_CONFIG_KEYS:
                raise ModelConfigError(f"unknown model config key {key}")
        d = {**{k: DEFAULT_MODEL_CONFIG[k] for k in DEFAULTED_MODEL_CONFIG_KEYS if k not in d}, **d}
        for key in MODEL_CONFIG_KEYS:
            if key not in d:
                raise ModelConfigError(f"missing model config key {key}")
        d_model = _int(d, "d_model", 1)
        heads = _int(d, "heads", 1)
        if d_model % heads:
            raise ModelConfigError(f"model config key heads must divide d_model={d_model}, got {heads}")
        dropout = _float(d, "dropout")
        if not 0.0 <= dropout < 1.0:
            raise ModelConfigError(f"model config key dropout must be within [0, 1), got {dropout!r}")
        return cls(
            direction=_choice(d, "direction", DIRECTIONS),
            d_model=d_model,
            layers=_int(d, "layers", 1),
            heads=heads,
            ffn=_int(d, "ffn", 1),
            dropout=dropout,
            ctx_max_len=_int(d, "ctx_max_len", 0),
            max_reading_len=_int(d, "max_reading_len", 1),
            cand_hidden=_int(d, "cand_hidden", 1),
            pos_dim=_int(d, "pos_dim", 1),
            attention_backend=_choice(d, "attention_backend", ATTENTION_BACKENDS),
            alpha_init=_float(d, "alpha_init"),
            h_last=_bool(d, "h_last"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
