"""Training config (``configs/train-*.yaml``): strict loading that names the bad key.

Top-level keys: ``seed`` (int >= 0), ``trainset`` (path; relative paths are
resolved against ``lattice_scorer/``), ``model`` (a ``ModelConfig`` dict),
``optim`` (object), ``train`` (``steps``, ``batch_size``, optional
``mix_shards`` default 1), and ``runtime`` (``device``, ``threads`` default 8,
``num_workers``, ``log_every``, ``checkpoint_every``, optional
``snapshot_every`` default 0 = no snapshots). A missing or unknown key, a wrong type, or a bad
value raises ``TrainConfigError`` (a ``ValueError``) naming the dotted key.

``TrainConfig.to_dict`` is the normalized config (defaults filled in); the
checkpoint stores it and the resume check compares every key except those
under ``runtime`` (device, threads, and workers may change between
invocations, for example resuming on CPU after a GPU crash). ``train.mix_shards``
changes the data order, so it is part of the identity; ``runtime.snapshot_every``
is not. Both new keys (M004) have defaults, so M003 configs load unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from lattice_scorer.evalset.config import resolve
from lattice_scorer.model import ModelConfig, ModelConfigError

TOP_KEYS: tuple[str, ...] = ("seed", "trainset", "model", "optim", "train", "runtime")
SCHEDULES: tuple[str, ...] = ("constant", "cosine")
DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")

OPTIM_DEFAULTS: dict[str, Any] = {
    "alpha_lr": None,  # None: same as lr
    "weight_decay": 0.01,
    "betas": [0.9, 0.999],
    "eps": 1e-8,
    "warmup_steps": 0,
    "schedule": "constant",
    "min_lr_ratio": 0.0,
    "grad_clip": 1.0,
}
OPTIM_KEYS: tuple[str, ...] = ("lr", *OPTIM_DEFAULTS)
TRAIN_KEYS: tuple[str, ...] = ("steps", "batch_size", "mix_shards")
TRAIN_REQUIRED: tuple[str, ...] = ("steps", "batch_size")
TRAIN_DEFAULTS: dict[str, Any] = {"mix_shards": 1}
RUNTIME_DEFAULTS: dict[str, Any] = {
    "device": "auto",
    "threads": 8,
    "num_workers": 0,
    "log_every": 10,
    "checkpoint_every": 100,
    "snapshot_every": 0,
}


class TrainConfigError(ValueError):
    """A bad training config; the message names the dotted key."""


@dataclass(frozen=True)
class OptimConfig:
    lr: float
    alpha_lr: float
    weight_decay: float
    betas: tuple[float, float]
    eps: float
    warmup_steps: int
    schedule: str
    min_lr_ratio: float
    grad_clip: float

    def lr_factor(self, step_index: int, total_steps: int) -> float:
        """Multiplier on ``lr``/``alpha_lr`` for the step with 0-based index ``step_index`` (a pure function)."""
        if step_index < self.warmup_steps:
            return (step_index + 1) / self.warmup_steps
        if self.schedule == "constant":
            return 1.0
        span = max(1, total_steps - self.warmup_steps)
        progress = min(1.0, (step_index - self.warmup_steps) / span)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine


@dataclass(frozen=True)
class RuntimeConfig:
    device: str
    threads: int
    num_workers: int
    log_every: int
    checkpoint_every: int
    snapshot_every: int = 0


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    trainset_value: str
    trainset: Path
    model: ModelConfig
    optim: OptimConfig
    steps: int
    train_batch_size: int
    runtime: RuntimeConfig
    mix_shards: int = 1

    def to_dict(self) -> dict[str, Any]:
        o = self.optim
        return {
            "seed": self.seed,
            "trainset": self.trainset_value,
            "model": self.model.to_dict(),
            "optim": {
                "lr": o.lr,
                "alpha_lr": o.alpha_lr,
                "weight_decay": o.weight_decay,
                "betas": list(o.betas),
                "eps": o.eps,
                "warmup_steps": o.warmup_steps,
                "schedule": o.schedule,
                "min_lr_ratio": o.min_lr_ratio,
                "grad_clip": o.grad_clip,
            },
            "train": {"steps": self.steps, "batch_size": self.train_batch_size, "mix_shards": self.mix_shards},
            "runtime": {
                "device": self.runtime.device,
                "threads": self.runtime.threads,
                "num_workers": self.runtime.num_workers,
                "log_every": self.runtime.log_every,
                "checkpoint_every": self.runtime.checkpoint_every,
                "snapshot_every": self.runtime.snapshot_every,
            },
        }

    def identity(self) -> dict[str, Any]:
        """The config compared on resume: everything except ``runtime``."""
        d = self.to_dict()
        del d["runtime"]
        return d


def _mapping(value: Any, where: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TrainConfigError(f"config key {where} must be a mapping, got {value!r}")
    return value


def _check_keys(d: Mapping[str, Any], allowed: tuple[str, ...], required: tuple[str, ...], where: str) -> None:
    prefix = f"{where}." if where else ""
    for key in d:
        if key not in allowed:
            raise TrainConfigError(f"unknown config key {prefix}{key}")
    for key in required:
        if key not in d:
            raise TrainConfigError(f"missing config key {prefix}{key}")


def _int(value: Any, key: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TrainConfigError(f"config key {key} must be int, got {value!r}")
    if value < minimum:
        raise TrainConfigError(f"config key {key} must be >= {minimum}, got {value!r}")
    return value


def _float(value: Any, key: str, minimum: float, *, strict: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise TrainConfigError(f"config key {key} must be a finite number, got {value!r}")
    value = float(value)
    if value < minimum or (strict and value == minimum):
        raise TrainConfigError(f"config key {key} must be {'>' if strict else '>='} {minimum}, got {value!r}")
    return value


def _choice(value: Any, key: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise TrainConfigError(f"config key {key} must be one of {', '.join(choices)}, got {value!r}")
    return value


def _optim(raw: Any) -> OptimConfig:
    d = _mapping(raw, "optim")
    _check_keys(d, OPTIM_KEYS, ("lr",), "optim")
    v = {**OPTIM_DEFAULTS, **d}
    lr = _float(v["lr"], "optim.lr", 0.0, strict=True)
    alpha_lr = lr if v["alpha_lr"] is None else _float(v["alpha_lr"], "optim.alpha_lr", 0.0)
    betas = v["betas"]
    if not isinstance(betas, list) or len(betas) != 2:
        raise TrainConfigError(f"config key optim.betas must be a list of two numbers, got {betas!r}")
    b1, b2 = (_float(b, "optim.betas", 0.0) for b in betas)
    if not (b1 < 1.0 and b2 < 1.0):
        raise TrainConfigError(f"config key optim.betas must be within [0, 1), got {betas!r}")
    ratio = _float(v["min_lr_ratio"], "optim.min_lr_ratio", 0.0)
    if ratio > 1.0:
        raise TrainConfigError(f"config key optim.min_lr_ratio must be <= 1, got {ratio!r}")
    return OptimConfig(
        lr=lr,
        alpha_lr=alpha_lr,
        weight_decay=_float(v["weight_decay"], "optim.weight_decay", 0.0),
        betas=(b1, b2),
        eps=_float(v["eps"], "optim.eps", 0.0, strict=True),
        warmup_steps=_int(v["warmup_steps"], "optim.warmup_steps", 0),
        schedule=_choice(v["schedule"], "optim.schedule", SCHEDULES),
        min_lr_ratio=ratio,
        grad_clip=_float(v["grad_clip"], "optim.grad_clip", 0.0),
    )


def _runtime(raw: Any) -> RuntimeConfig:
    d = _mapping({} if raw is None else raw, "runtime")
    _check_keys(d, tuple(RUNTIME_DEFAULTS), (), "runtime")
    v = {**RUNTIME_DEFAULTS, **d}
    return RuntimeConfig(
        device=_choice(v["device"], "runtime.device", DEVICES),
        threads=_int(v["threads"], "runtime.threads", 1),
        num_workers=_int(v["num_workers"], "runtime.num_workers", 0),
        log_every=_int(v["log_every"], "runtime.log_every", 1),
        checkpoint_every=_int(v["checkpoint_every"], "runtime.checkpoint_every", 1),
        snapshot_every=_int(v["snapshot_every"], "runtime.snapshot_every", 0),
    )


def parse_train_config(raw: Any) -> TrainConfig:
    """Validate a parsed config mapping; ``TrainConfigError`` naming the key."""
    d = _mapping(raw, "(top level)")
    _check_keys(d, TOP_KEYS, ("seed", "trainset", "model", "optim", "train"), "")
    trainset_value = d["trainset"]
    if not isinstance(trainset_value, str) or not trainset_value:
        raise TrainConfigError(f"config key trainset must be a non-empty path string, got {trainset_value!r}")
    try:
        model = ModelConfig.from_dict(_mapping(d["model"], "model"))
    except ModelConfigError as exc:
        raise TrainConfigError(f"config key model: {exc}") from exc
    train = _mapping(d["train"], "train")
    _check_keys(train, TRAIN_KEYS, TRAIN_REQUIRED, "train")
    train = {**TRAIN_DEFAULTS, **train}
    return TrainConfig(
        seed=_int(d["seed"], "seed", 0),
        trainset_value=trainset_value,
        trainset=resolve(trainset_value),
        model=model,
        optim=_optim(d["optim"]),
        steps=_int(train["steps"], "train.steps", 1),
        train_batch_size=_int(train["batch_size"], "train.batch_size", 1),
        runtime=_runtime(d.get("runtime")),
        mix_shards=_int(train["mix_shards"], "train.mix_shards", 1),
    )


def load_train_config(path: Path) -> TrainConfig:
    """Read and validate a training config file; ``TrainConfigError`` names the bad key."""
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise TrainConfigError(f"config file not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise TrainConfigError(f"{path}: invalid YAML: {exc}") from exc
    return parse_train_config(raw)


def flatten(d: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """``{"a": {"b": 1}}`` -> ``{"a.b": 1}`` (lists stay values)."""
    out: dict[str, Any] = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(flatten(value, name + "."))
        else:
            out[name] = value
    return out


def first_difference(a: Mapping[str, Any], b: Mapping[str, Any]) -> str | None:
    """The first (sorted) dotted key whose value differs between two nested dicts, or None."""
    fa, fb = flatten(a), flatten(b)
    for key in sorted(set(fa) | set(fb)):
        va, vb = fa.get(key, _MISSING), fb.get(key, _MISSING)
        if isinstance(va, tuple):
            va = list(va)
        if isinstance(vb, tuple):
            vb = list(vb)
        if va != vb:
            return key
    return None


_MISSING = object()
