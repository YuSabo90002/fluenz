"""Training loop and CLI (spec §8, §13; INTENT SC1, SC3; SYNTHESIS "Training numerics", "Checkpoint and resume").

Data order is a pure function of ``(seed, epoch, shard_sizes, mix_shards)``:
a seeded permutation of the shard order, cut into consecutive windows of
``train.mix_shards`` shards, and inside each window a seeded permutation of
all its samples, so each shard is read once per epoch and at most
``mix_shards`` shards are held in memory. Window orders are drawn lazily, one
window at a time. With ``mix_shards = 1`` (the default) the draws and the
order are exactly M003's ``epoch_order``. The samples of all epochs form one stream and batch
``k`` is samples ``[k * batch_size, (k + 1) * batch_size)`` of that stream,
so the resume position follows from the step alone. The main process reads
shards and cuts batches; DataLoader workers (``runtime.num_workers``, spawn
context, one intra-op thread each) only run ``build_batch`` and return CPU
tensors, with no randomness, so results do not depend on the worker count.
The DataLoader gets its own generator so it never draws from the global
torch RNG (which dropout uses and the checkpoint restores).

Numerics: on a GPU device the model forward runs under bf16 autocast; the
model returns fp32 scores and ``crf_loss`` (forward/backward, logsumexp, the
α term) runs in fp32 outside autocast. CPU is fp32. Loss = mean per-sample
``crf_loss``; a non-finite loss stops the run (exit 1) naming the step.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from lattice_scorer.crf.batched import crf_loss
from lattice_scorer.device import configure_rocm_env, resolve_device
from lattice_scorer.model import CostStats, LatticeScorer, ModelBatch, ModelItem, Vocab, build_batch
from lattice_scorer.trainset import Trainset, open_trainset
from lattice_scorer.training.checkpoint import (
    CHECKPOINT_FILE,
    CHECKPOINT_FORMAT,
    CheckpointError,
    build_model,
    capture_rng,
    load_checkpoint,
    mismatch,
    restore_rng,
    save_checkpoint,
    snapshot_name,
    snapshot_payload,
)
from lattice_scorer.training.config import TrainConfig, TrainConfigError, load_train_config

LOG_FILE = "log.jsonl"
CONFIG_COPY = "config.yaml"


class NonFiniteLossError(RuntimeError):
    def __init__(self, step: int, value: float) -> None:
        super().__init__(f"non-finite loss {value} at step {step}")
        self.step = step


# --------------------------------------------------------------------------- data order


def epoch_order(seed: int, epoch: int, shard_sizes: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """``(shard index, index within shard)`` of every sample of ``epoch``, in training order."""
    rng = np.random.default_rng([seed, epoch])
    shards, locals_ = [], []
    for shard in rng.permutation(len(shard_sizes)):
        size = shard_sizes[int(shard)]
        shards.append(np.full(size, shard, dtype=np.int64))
        locals_.append(rng.permutation(size).astype(np.int64))
    if not shards:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    return np.concatenate(shards), np.concatenate(locals_)


def epoch_windows(
    seed: int, epoch: int, shard_sizes: Sequence[int], mix_shards: int = 1
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """``(shard index, index within shard)`` arrays of each window of ``epoch``, in training order, drawn lazily.

    One seeded generator per epoch draws the shard permutation, then, window by
    window (``mix_shards`` consecutive shards of it), a permutation over all
    samples of the window. With ``mix_shards = 1`` the draws equal
    ``epoch_order``'s, so the concatenated windows equal its arrays.
    """
    if mix_shards < 1:
        raise ValueError(f"mix_shards must be >= 1, got {mix_shards}")
    rng = np.random.default_rng([seed, epoch])
    order = rng.permutation(len(shard_sizes))
    for start in range(0, len(order), mix_shards):
        window = [int(s) for s in order[start:start + mix_shards]]
        sizes = np.array([shard_sizes[s] for s in window], dtype=np.int64)
        perm = rng.permutation(int(sizes.sum())).astype(np.int64)
        bounds = np.cumsum(sizes)
        position = np.searchsorted(bounds, perm, side="right")
        starts = bounds - sizes
        yield np.asarray(window, dtype=np.int64)[position], perm - starts[position]


class BatchItems:
    """Re-iterable stream of ``list[ModelItem]`` batches starting at ``start_step``; endless unless ``limit``.

    Shards are read per window of ``mix_shards`` and released when the window
    ends; ``max_loaded`` records the most shards held at once.
    """

    def __init__(
        self, trainset: Trainset, seed: int, batch_size: int, start_step: int, limit: int | None = None,
        mix_shards: int = 1,
    ) -> None:
        self.trainset = trainset
        self.seed = seed
        self.batch_size = batch_size
        self.start_step = start_step
        self.limit = limit
        self.mix_shards = mix_shards
        self.max_loaded = 0

    def _samples(self, epoch: int, offset: int) -> Iterator[tuple[int, int, Any]]:
        """``(shard, local index, sample)`` from position ``offset`` of ``epoch`` onwards, across epochs."""
        sizes = self.trainset.shard_sizes
        while True:
            for shard_of, local_of in epoch_windows(self.seed, epoch, sizes, self.mix_shards):
                n = len(shard_of)
                if offset >= n:
                    offset -= n
                    continue
                loaded: dict[int, Any] = {}
                for i in range(offset, n):
                    shard, local = int(shard_of[i]), int(local_of[i])
                    if shard not in loaded:
                        loaded[shard] = self.trainset.read_shard(shard)
                        self.max_loaded = max(self.max_loaded, len(loaded))
                    yield shard, local, loaded[shard][local]
                offset = 0
                loaded.clear()
            epoch += 1

    def __iter__(self) -> Iterator[list[ModelItem]]:
        total = len(self.trainset)
        epoch, offset = divmod(self.start_step * self.batch_size, total)
        stream = self._samples(epoch, offset)
        batch: list[ModelItem] = []
        produced = 0
        while self.limit is None or produced < self.limit:
            shard, local, sample = next(stream)
            if not sample.packed.has_gold:
                raise ValueError(f"trainset sample without gold graph: shard {shard}, index {local}")
            batch.append(ModelItem(left_context=sample.left_context, reading=sample.reading, packed=sample.packed))
            if len(batch) == self.batch_size:
                yield batch
                produced += 1
                batch = []


class _BatchBuilder(Dataset):
    """Worker side: ``build_batch`` on the item list the sampler hands over (no randomness)."""

    def __init__(self, vocab: Vocab, cost_stats: CostStats, ctx_max_len: int) -> None:
        self.vocab = vocab
        self.cost_stats = cost_stats
        self.ctx_max_len = ctx_max_len

    def __getitem__(self, items: list[ModelItem]) -> ModelBatch:  # type: ignore[override]
        return build_batch(items, self.vocab, self.cost_stats, self.ctx_max_len)


def _identity(batch: ModelBatch) -> ModelBatch:
    return batch


def _worker_init(_worker_id: int) -> None:
    torch.set_num_threads(1)


# --------------------------------------------------------------------------- trainer


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)


def batch_loss(
    model: LatticeScorer, batch: ModelBatch, autocast_device: str | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(mean loss, node_scores, edge_scores)``; the forward runs under bf16 autocast on ``autocast_device``.

    ``crf_loss`` always runs in fp32 outside autocast.
    """
    ctx = torch.autocast(autocast_device, dtype=torch.bfloat16) if autocast_device else nullcontext()
    with ctx:
        node_scores, edge_scores = model(batch)
    node_scores, edge_scores = node_scores.float(), edge_scores.float()
    packed = batch.packed
    if packed.gold is None:
        raise ValueError("batch has no gold graph")
    losses = crf_loss(packed.lattice, packed.gold, node_scores, edge_scores)
    return losses.mean(), node_scores, edge_scores


def checkpoint_meta(trainset: Trainset) -> dict[str, Any]:
    meta = trainset.meta
    return {"mozc_commit": meta.get("mozc_commit"), "dataset_revision": meta.get("dataset_revision"), "subsets": meta.get("subsets")}


def check_trainset_compat(cfg: TrainConfig, meta: dict[str, Any]) -> None:
    """``TrainConfigError`` when the model config cannot read this trainset."""
    ctx = meta.get("ctx_max_len")
    if ctx != cfg.model.ctx_max_len:
        raise TrainConfigError(
            f"config key model.ctx_max_len ({cfg.model.ctx_max_len}) must equal the trainset meta ctx_max_len ({ctx})"
        )
    longest = (meta.get("reading_length") or {}).get("max")
    if isinstance(longest, int) and longest > cfg.model.max_reading_len:
        raise TrainConfigError(
            f"config key model.max_reading_len ({cfg.model.max_reading_len}) is below the trainset's longest reading ({longest})"
        )
    for key in ("charset", "cost_stats", "num_pos_ids"):
        if key not in meta:
            raise TrainConfigError(f"trainset meta.json has no {key}")


class Trainer:
    """Trainset reader, vocabulary, model, and optimizer for ``cfg`` on ``device``.

    Starts at step 0; with ``resume`` (a checkpoint payload) it reuses the
    saved vocabulary and cost statistics, loads the model and optimizer
    states, restores the RNG states, and continues at the saved step.
    """

    def __init__(self, cfg: TrainConfig, device: torch.device, *, resume: dict[str, Any] | None = None) -> None:
        self.cfg = cfg
        self.device = torch.device(device)
        self.trainset = open_trainset(cfg.trainset)
        meta = self.trainset.meta
        check_trainset_compat(cfg, meta)
        if len(self.trainset) == 0:
            raise TrainConfigError(f"trainset {cfg.trainset} has no samples")
        seed_everything(cfg.seed)
        if resume is None:
            self.vocab = Vocab.build(meta["charset"])
            stats = meta["cost_stats"]
            self.cost_stats = CostStats(mean=float(stats["mean"]), std=float(stats["std"]))
            self.num_pos_ids = int(meta["num_pos_ids"])
            self.model = LatticeScorer(cfg.model, len(self.vocab), self.num_pos_ids)
        else:
            self.model, self.vocab, _, self.cost_stats = build_model(resume)
            self.num_pos_ids = int(resume["num_pos_ids"])
        self.model.to(self.device)
        self.model.train()
        decay, no_decay = [], []
        for name, param in self.model.named_parameters():
            if name == "alpha":
                continue
            (decay if param.ndim >= 2 else no_decay).append(param)
        o = cfg.optim
        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay, "weight_decay": o.weight_decay, "base_lr": o.lr},
                {"params": no_decay, "weight_decay": 0.0, "base_lr": o.lr},
                {"params": [self.model.alpha], "weight_decay": 0.0, "base_lr": o.alpha_lr},
            ],
            lr=o.lr,
            betas=o.betas,
            eps=o.eps,
        )
        self.step = 0
        if resume is not None:
            self.model.load_state_dict(resume["model"])
            self.optimizer.load_state_dict(resume["optimizer"])
            self.step = int(resume["step"])
            restore_rng(resume["rng"], self.device)
        self.autocast_device = "cuda" if self.device.type == "cuda" else None

    @property
    def lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def batches(self, limit: int | None = None) -> Iterator[ModelBatch]:
        """CPU batches in training order, starting at the current step (endless, or ``limit`` batches).

        With a ``limit`` the iterator ends after that many batches, which also
        shuts the DataLoader workers down cleanly.
        """
        workers = self.cfg.runtime.num_workers
        loader = DataLoader(
            _BatchBuilder(self.vocab, self.cost_stats, self.cfg.model.ctx_max_len),
            batch_size=None,
            sampler=BatchItems(self.trainset, self.cfg.seed, self.cfg.train_batch_size, self.step, limit,
                               mix_shards=self.cfg.mix_shards),
            num_workers=workers,
            collate_fn=_identity,
            generator=torch.Generator().manual_seed(self.cfg.seed),
            multiprocessing_context="spawn" if workers > 0 else None,
            worker_init_fn=_worker_init if workers > 0 else None,
        )
        return iter(loader)

    def train_step(self, batch: ModelBatch) -> float:
        """One optimizer step on ``batch``; returns the mean loss. ``NonFiniteLossError`` names the step."""
        step_number = self.step + 1
        factor = self.cfg.optim.lr_factor(self.step, self.cfg.steps)
        for group in self.optimizer.param_groups:
            group["lr"] = group["base_lr"] * factor
        self.model.train()
        batch = batch.to(self.device)
        self.optimizer.zero_grad(set_to_none=True)
        loss, _, _ = batch_loss(self.model, batch, self.autocast_device)
        value = float(loss.detach())
        if not np.isfinite(value):
            raise NonFiniteLossError(step_number, value)
        loss.backward()
        if self.cfg.optim.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.optim.grad_clip)
        self.optimizer.step()
        self.step = step_number
        return value

    @property
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.model.parameters())

    def checkpoint_payload(self) -> dict[str, Any]:
        return {
            "format": CHECKPOINT_FORMAT,
            "step": self.step,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "rng": capture_rng(self.device),
            "config": self.cfg.to_dict(),
            **checkpoint_meta(self.trainset),
            "vocab": self.vocab.to_dict(),
            "cost_stats": {"mean": self.cost_stats.mean, "std": self.cost_stats.std},
            "num_pos_ids": self.num_pos_ids,
        }


# --------------------------------------------------------------------------- run


class _Log:
    def __init__(self, path: Path) -> None:
        self.path = path

    def write(self, record: dict[str, Any]) -> None:
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()


def _error(msg: str) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return 2


def run(
    cfg: TrainConfig,
    config_path: Path,
    out_dir: Path,
    device: torch.device,
    stop_after: int | None = None,
    progress: Callable[[str], None] = lambda msg: print(msg, file=sys.stderr, flush=True),
) -> int:
    """Train ``cfg`` into ``out_dir``; returns the exit code (2 for config/trainset/checkpoint mismatch)."""
    try:
        trainset = open_trainset(cfg.trainset)
        check_trainset_compat(cfg, trainset.meta)
    except FileNotFoundError as exc:
        return _error(str(exc))
    except (TrainConfigError, ValueError) as exc:
        return _error(f"{config_path}: {exc}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / CHECKPOINT_FILE
    resume = load_checkpoint(ckpt_path) if ckpt_path.is_file() else None
    if resume is not None:
        item = mismatch(resume, cfg.identity(), trainset.meta)
        if item is not None:
            return _error(f"checkpoint mismatch: {item}")
    shutil.copyfile(config_path, out_dir / CONFIG_COPY)
    log = _Log(out_dir / LOG_FILE)
    start = {
        "event": "start",
        "seed": cfg.seed,
        "config": cfg.to_dict(),
        "mozc_commit": trainset.meta.get("mozc_commit"),
        "dataset_revision": trainset.meta.get("dataset_revision"),
        "subsets": trainset.meta.get("subsets"),
        "total_samples": len(trainset),
        "device": str(device),
        "torch_version": torch.__version__,
        "threads": torch.get_num_threads(),
        "resumed_from_step": None if resume is None else int(resume["step"]),
    }
    if resume is not None and int(resume["step"]) >= cfg.steps:
        start["num_parameters"] = sum(p.numel() for p in build_model(resume)[0].parameters())
        log.write(start)
        log.write({"event": "already_complete", "step": int(resume["step"])})
        progress(f"already complete at step {int(resume['step'])} (train.steps {cfg.steps})")
        return 0
    try:
        trainer = Trainer(cfg, device, resume=resume)
    except TrainConfigError as exc:
        return _error(f"{config_path}: {exc}")
    start["num_parameters"] = trainer.num_parameters
    log.write(start)
    target = cfg.steps if stop_after is None else min(cfg.steps, stop_after)
    progress(
        f"{'resuming at' if resume else 'starting'} step {trainer.step} of {cfg.steps} on {device} "
        f"({len(trainset)} samples, batch {cfg.train_batch_size}, threads {torch.get_num_threads()})"
    )

    def checkpoint() -> None:
        save_checkpoint(ckpt_path, trainer.checkpoint_payload())
        log.write({"event": "checkpoint", "step": trainer.step})

    def snapshot() -> None:
        name = snapshot_name(trainer.step)
        save_checkpoint(out_dir / name, snapshot_payload(trainer.checkpoint_payload()))
        log.write({"event": "snapshot", "step": trainer.step, "file": name})

    t0 = time.perf_counter()
    last_saved = trainer.step if resume is not None else -1
    if trainer.step < target:
        batches = trainer.batches(limit=target - trainer.step)
        try:
            while trainer.step < target:
                loss = trainer.train_step(next(batches))
                step = trainer.step
                if step % cfg.runtime.log_every == 0 or step == cfg.steps or step == target:
                    seconds = time.perf_counter() - t0
                    log.write(
                        {"event": "step", "step": step, "loss": loss, "alpha": float(trainer.model.alpha.detach()),
                         "lr": trainer.lr, "seconds": round(seconds, 3)}
                    )
                    progress(f"step {step}/{cfg.steps} loss {loss:.4f} alpha {float(trainer.model.alpha.detach()):.6f} ({seconds:.1f} s)")
                if step % cfg.runtime.checkpoint_every == 0 or step == target:
                    checkpoint()
                    last_saved = step
                if cfg.runtime.snapshot_every and step % cfg.runtime.snapshot_every == 0:
                    snapshot()
            for _ in batches:  # exhaust the finite stream so the workers exit cleanly
                pass
        finally:
            shutdown = getattr(batches, "_shutdown_workers", None)
            if shutdown is not None:  # stop DataLoader workers now, not at interpreter exit
                shutdown()
    if last_saved != trainer.step:
        checkpoint()
    if trainer.step >= cfg.steps:
        log.write({"event": "done", "step": trainer.step})
        progress(f"done at step {trainer.step}")
    else:
        log.write({"event": "stopped", "step": trainer.step})
        progress(f"stopped at step {trainer.step}; rerun the same command to resume")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="train.py",
        description="Train the neural lattice scorer from trainset shards (resumes from OUT_DIR/checkpoint.pt).",
    )
    parser.add_argument("--config", type=Path, required=True, help="training config (configs/train-*.yaml)")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for config.yaml, log.jsonl, checkpoint.pt")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default=None, help="default: runtime.device")
    parser.add_argument("--stop-after-steps", type=int, default=None, metavar="K",
                        help="stop (checkpoint, exit 0) after step K; rerun the same command to resume")
    args = parser.parse_args(argv)

    if args.stop_after_steps is not None and args.stop_after_steps < 0:
        return _error(f"--stop-after-steps must be >= 0, got {args.stop_after_steps}")
    if not args.config.is_file():
        return _error(f"config file not found: {args.config}")
    try:
        cfg = load_train_config(args.config)
    except TrainConfigError as exc:
        return _error(f"{args.config}: {exc}")
    configure_rocm_env()
    try:
        device = resolve_device(args.device or cfg.runtime.device)
    except (RuntimeError, ValueError) as exc:
        return _error(str(exc))
    torch.set_num_threads(cfg.runtime.threads)
    try:
        return run(cfg, args.config, args.out_dir, device, args.stop_after_steps)
    except (NonFiniteLossError, CheckpointError, OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
