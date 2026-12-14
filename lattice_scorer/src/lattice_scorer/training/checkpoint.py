"""Training checkpoints: atomic write, load, resume identity, and the evaluation loader.

``checkpoint.pt`` holds the model and optimizer state dicts, the torch CPU
(and CUDA when used) RNG states plus the Python and NumPy RNG states, the
step, the normalized config dict, the trainset identity (``mozc_commit``,
``dataset_revision``, ``subsets``), the vocabulary dict, the cost statistics,
and ``num_pos_ids`` (SYNTHESIS "Checkpoint and resume"; INTENT SC3, E4,
E9-E11). It is written to ``checkpoint.pt.tmp``, flushed and fsynced, then
renamed over ``checkpoint.pt`` with ``os.replace`` (atomic on one
filesystem), so an interrupted write leaves the previous checkpoint intact.
Every stored value is a tensor or a plain Python container, so the file
loads with ``torch.load(weights_only=True)``.

``snapshot-<step>.pt`` (M004, ``runtime.snapshot_every``) is an evaluation
snapshot kept beside the overwritten ``checkpoint.pt``: the same payload
without the optimizer and RNG states, written the same atomic way, loadable by
``load_checkpoint_model``. Resume never reads snapshots.
"""

from __future__ import annotations

import os
import random
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lattice_scorer.model import CostStats, LatticeScorer, ModelConfig, Vocab
from lattice_scorer.model.config import DEFAULT_MODEL_CONFIG, DEFAULTED_MODEL_CONFIG_KEYS
from lattice_scorer.training.config import TRAIN_DEFAULTS, first_difference

CHECKPOINT_FILE = "checkpoint.pt"
SNAPSHOT_PREFIX = "snapshot-"
SNAPSHOT_RESUME_EXCLUDED: tuple[str, ...] = ("optimizer", "rng")
CHECKPOINT_FORMAT = 1
META_IDENTITY_KEYS: tuple[str, ...] = ("mozc_commit", "dataset_revision", "subsets")

# Indirection so a test can interrupt the serializer mid-write (INTENT E10).
_serialize = torch.save


class CheckpointError(RuntimeError):
    """An unreadable or malformed checkpoint (the message names the file); exit 1."""


def temp_path(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def save_checkpoint(path: Path, payload: Mapping[str, Any]) -> None:
    """Write ``payload`` to ``<path>.tmp``, fsync, then ``os.replace`` it over ``path``.

    A stale temporary file from an interrupted write is simply overwritten.
    """
    path = Path(path)
    tmp = temp_path(path)
    with open(tmp, "wb") as fh:
        _serialize(dict(payload), fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    try:
        dir_fd = os.open(path.parent, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def load_checkpoint(path: Path) -> dict[str, Any]:
    """The stored payload; ``FileNotFoundError`` naming a missing file, ``CheckpointError`` when unreadable."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001 - any unpickling failure is a bad file
        raise CheckpointError(f"cannot read checkpoint {path}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("format") != CHECKPOINT_FORMAT:
        raise CheckpointError(f"{path}: not a training checkpoint (format {CHECKPOINT_FORMAT})")
    return payload


def snapshot_name(step: int) -> str:
    return f"{SNAPSHOT_PREFIX}{step}.pt"


def snapshot_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """A checkpoint payload without the optimizer and RNG states (evaluation only)."""
    return {k: v for k, v in payload.items() if k not in SNAPSHOT_RESUME_EXCLUDED}


# --------------------------------------------------------------------------- RNG


def capture_rng(device: torch.device) -> dict[str, Any]:
    np_state = np.random.get_state()
    py_state = random.getstate()
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "python": [py_state[0], list(py_state[1]), py_state[2]],
        "numpy": [np_state[0], np_state[1].tolist(), int(np_state[2]), int(np_state[3]), float(np_state[4])],
    }


def restore_rng(state: Mapping[str, Any], device: torch.device) -> None:
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and state.get("cuda") is not None:
        torch.cuda.set_rng_state(state["cuda"], device)
    version, internal, gauss = state["python"]
    random.setstate((version, tuple(internal), gauss))
    name, keys, pos, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, has_gauss, cached))


# --------------------------------------------------------------------------- resume identity


def mismatch(payload: Mapping[str, Any], identity: Mapping[str, Any], meta: Mapping[str, Any]) -> str | None:
    """The first mismatching item (``config.<dotted key>``, ``mozc_commit``, ``dataset_revision``, ``subsets``), or None.

    ``identity`` is the current config without ``runtime``; ``meta`` the
    current trainset ``meta.json``.
    """
    stored = dict(payload.get("config", {}))
    stored.pop("runtime", None)
    # Keys added in M004 with defaults: an M003 checkpoint stored without them.
    if isinstance(stored.get("train"), Mapping):
        stored["train"] = {**stored["train"], **{k: v for k, v in TRAIN_DEFAULTS.items() if k not in stored["train"]}}
    if isinstance(stored.get("model"), Mapping):
        missing = {k: DEFAULT_MODEL_CONFIG[k] for k in DEFAULTED_MODEL_CONFIG_KEYS if k not in stored["model"]}
        stored["model"] = {**stored["model"], **missing}
    key = first_difference(stored, identity)
    if key is not None:
        return f"config.{key}"
    for name in META_IDENTITY_KEYS:
        if payload.get(name) != meta.get(name):
            return name
    return None


# --------------------------------------------------------------------------- evaluation loader


@dataclass(frozen=True, eq=False)
class LoadedModel:
    model: LatticeScorer
    vocab: Vocab
    model_config: ModelConfig
    cost_stats: CostStats
    step: int
    meta: dict[str, Any]


def build_model(payload: Mapping[str, Any]) -> tuple[LatticeScorer, Vocab, ModelConfig, CostStats]:
    model_config = ModelConfig.from_dict(payload["config"]["model"])
    vocab = Vocab.from_dict(payload["vocab"])
    stats = payload["cost_stats"]
    cost_stats = CostStats(mean=float(stats["mean"]), std=float(stats["std"]))
    model = LatticeScorer(model_config, len(vocab), int(payload["num_pos_ids"]))
    return model, vocab, model_config, cost_stats


def load_checkpoint_model(path: Path, device: torch.device) -> LoadedModel:
    """The trained model (eval mode, on ``device``) with the vocabulary saved alongside it (INTENT E4)."""
    payload = load_checkpoint(Path(path))
    model, vocab, model_config, cost_stats = build_model(payload)
    model.load_state_dict(payload["model"])
    model.to(device)
    model.eval()
    meta = {
        "seed": payload["config"]["seed"],
        "config": payload["config"],
        "mozc_commit": payload["mozc_commit"],
        "dataset_revision": payload["dataset_revision"],
        "subsets": payload["subsets"],
    }
    return LoadedModel(
        model=model, vocab=vocab, model_config=model_config, cost_stats=cost_stats, step=int(payload["step"]), meta=meta
    )
