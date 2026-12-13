"""Build the augmented training set into shards, and check it against the M002 eval set (INTENT SC1).

Selection, per subset: stream rows in file order, keep rows with
``is_train_row(row, normalizer)`` (evaluated on the original full row, before
any augmentation), select among them with the seeded buffered shuffle of the
M002 eval-set builder, run ``prepare_row`` with the eval-set filters and
lattice settings, and keep COVERED rows until ``rows_per_subset`` are kept.
Rows without a gold path (and other drop reasons) are dropped and counted.
Each selected row yields exactly one sample (``augment.augment_row``), packed
with ``pack_sample``; samples are written in selection order, subset by
subset, so the order is fixed by the config and seed (E1).

Check: for every shard row recompute the source row's content hash from the
stored original input/output; the row fails when the hash differs from the
stored one, belongs to the eval partition, or appears in the M002 manifest
(N1).
"""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from lattice_scorer.coverage.classify import COVERED, REASONS, prepare_row
from lattice_scorer.crf.packed import pack_sample
from lattice_scorer.data.stream import DATASET_ID, DATASET_REVISION, Row
from lattice_scorer.dict.fetch import MOZC_COMMIT
from lattice_scorer.dict.loader import ConnectionMatrix, DictEntry
from lattice_scorer.evalset.build import CUT_RULE, PARTITION_RULE, _buffered_shuffle, derived_rng, read_manifest
from lattice_scorer.evalset.config import LATTICE_KEYS, display_path
from lattice_scorer.evalset.partition import TRAIN, content_hash, is_train_row, partition_of
from lattice_scorer.normalize import NormalizedReading
from lattice_scorer.trainset.augment import COUNTER_KEYS, Working, augment_row
from lattice_scorer.trainset.config import TrainsetConfig
from lattice_scorer.trainset.shards import SHARD_FORMAT, ShardWriter, TrainSample, Trainset

Stream = Callable[[str], Iterable[Row]]
Log = Callable[[str], None]

#: Integer counters under ``meta.json`` ``per_subset.<subset>``.
SUBSET_COUNTERS: tuple[str, ...] = ("streamed", "train_partition", "prepared", "covered", "selected", *COUNTER_KEYS)


class _Normalizer(Protocol):
    def normalize(self, original: str) -> NormalizedReading: ...


def _new_stats() -> dict[str, Any]:
    stats: dict[str, Any] = {key: 0 for key in SUBSET_COUNTERS}
    stats["dropped"] = {reason: 0 for reason in REASONS}
    return stats


def subset_samples(
    cfg: TrainsetConfig,
    subset: str,
    rows: Iterable[Row],
    normalizer: _Normalizer,
    entries: Mapping[str, Sequence[DictEntry]],
    connection: ConnectionMatrix,
    stats: dict[str, Any],
    log: Log = lambda msg: None,
) -> Iterator[TrainSample]:
    """Yield one subset's samples in selection order, updating ``stats`` (see ``SUBSET_COUNTERS``)."""
    if cfg.rows_per_subset <= 0:
        return
    ev = cfg.evalset

    def train_rows() -> Iterator[tuple[int, Row]]:
        for index, row in enumerate(rows):
            stats["streamed"] = index + 1
            # The partition is decided on the original full row, before any augmentation (N1).
            if is_train_row(row, normalizer):
                stats["train_partition"] += 1
                yield index, row

    candidates = _buffered_shuffle(train_rows(), derived_rng(cfg.seed, "select", subset), cfg.buffer_size)
    started = time.monotonic()
    try:
        for index, row in candidates:
            prepared = prepare_row(row, normalizer, entries, ev.lattice, ev.filters)
            stats["prepared"] += 1
            if prepared.reason != COVERED:
                stats["dropped"][prepared.reason] += 1
                continue
            stats["covered"] += 1
            assert prepared.reading is not None and prepared.lattice is not None and prepared.gold is not None
            start = Working(
                prepared.original, prepared.reading, row.output, row.left_context or "", prepared.lattice, prepared.gold
            )
            result = augment_row(
                start,
                seed=cfg.seed,
                subset=subset,
                row_index=index,
                fractions=cfg.fractions,
                ctx_max_len=cfg.ctx_max_len,
                normalizer=normalizer,
                entries=entries,
                connection=connection,
                lattice_config=ev.lattice,
            )
            for key, value in result.counts.items():
                stats[key] += value
            w = result.sample
            yield TrainSample(
                subset=subset,
                source_row_index=index,
                source_content_hash=content_hash(prepared.reading.text, row.output),
                left_context=w.context,
                reading=w.reading.text,
                packed=pack_sample(w.lattice, connection, w.gold),
                augment=result.augment,
                source_input=row.input,
                source_output=row.output,
            )
            stats["selected"] += 1
            if stats["selected"] % 500 == 0:
                rate = stats["selected"] / max(time.monotonic() - started, 1e-9)
                log(
                    f"{subset}: {stats['selected']} selected of {stats['prepared']} prepared, "
                    f"{stats['streamed']} streamed ({rate:.1f} samples/s)"
                )
            if stats["selected"] == cfg.rows_per_subset:
                break
    finally:
        close = getattr(candidates, "close", None)
        if close is not None:
            close()


class _Aggregates:
    """Charset and node-cost moments over the written samples (exact integer sums)."""

    def __init__(self) -> None:
        self.chars: set[str] = set()
        self.count = 0
        self.total = 0
        self.total_sq = 0

    def add(self, sample: TrainSample) -> None:
        p = sample.packed
        self.chars.update(sample.reading)
        self.chars.update(sample.left_context)
        self.chars.update(map(chr, np.unique(p.surface_codepoints).tolist()))
        costs = p.node_cost[1:-1].astype(np.int64)
        self.count += int(costs.size)
        self.total += int(costs.sum())
        self.total_sq += int((costs * costs).sum())

    def charset(self) -> str:
        return "".join(sorted(self.chars))

    def cost_stats(self) -> dict[str, float]:
        if self.count == 0:
            return {"mean": 0.0, "std": 0.0}
        n = self.count
        var = (self.total_sq * n - self.total * self.total) / (n * n)
        return {"mean": self.total / n, "std": math.sqrt(max(var, 0.0))}


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_trainset(
    cfg: TrainsetConfig,
    out_dir: Path,
    normalizer: _Normalizer,
    entries: Mapping[str, Sequence[DictEntry]],
    connection: ConnectionMatrix,
    num_pos_ids: int,
    stream: Stream,
    log: Log = lambda msg: None,
) -> dict[str, Any]:
    """Select, augment, pack, and write the training set; return the written meta."""
    writer = ShardWriter(out_dir, cfg.shard_size)
    agg = _Aggregates()
    per_subset: dict[str, dict[str, Any]] = {}
    for subset in cfg.subsets:
        log(f"{subset}: streaming and selecting up to {cfg.rows_per_subset} covered training rows ...")
        stats = _new_stats()
        per_subset[subset] = stats
        for sample in subset_samples(cfg, subset, stream(subset), normalizer, entries, connection, stats, log):
            agg.add(sample)
            writer.add(sample)
        log(
            f"{subset}: selected {stats['selected']} of {stats['prepared']} prepared "
            f"({stats['streamed']} streamed, {stats['train_partition']} train-partition); "
            + ", ".join(f"{k} {stats[k]}" for k in COUNTER_KEYS)
        )
    ev = cfg.evalset
    meta: dict[str, Any] = {
        "shard_format": SHARD_FORMAT,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "mozc_commit": MOZC_COMMIT,
        "seed": cfg.seed,
        "ctx_max_len": cfg.ctx_max_len,
        "subsets": {subset: per_subset[subset]["selected"] for subset in cfg.subsets},
        "total": sum(per_subset[subset]["selected"] for subset in cfg.subsets),
        "per_subset": per_subset,
        "charset": agg.charset(),
        "cost_stats": agg.cost_stats(),
        "num_pos_ids": int(num_pos_ids),
        "config": cfg.as_meta(),
        "partition": {"rule": PARTITION_RULE, "kept": TRAIN, "applied_to": "the original full row, before augmentation"},
        "cut_rule": CUT_RULE,
        "evalset_manifest": display_path(ev.manifest),
        "evalset_manifest_sha256": _file_sha256(ev.manifest) if ev.manifest.is_file() else None,
        "normalization_table": display_path(ev.normalization_table),
        "normalization_table_sha256": _file_sha256(ev.normalization_table),
        "reading_length": {"min": ev.filters.min_len, "max": ev.filters.max_len},
        "lattice": {key: getattr(ev.lattice, key) for key in LATTICE_KEYS},
    }
    return writer.close(meta)


# --- check --------------------------------------------------------------------


def manifest_hashes(path: Path) -> frozenset[str]:
    """Content hashes of every row of the M002 eval-set manifest."""
    return frozenset(m.content_hash for m in read_manifest(path))


def check_trainset(
    trainset: Trainset, eval_hashes: Collection[str], normalizer: _Normalizer
) -> tuple[int, list[tuple[str, int]]]:
    """Return ``(rows checked, failing (subset, source_row_index))`` over every shard row."""
    failing: list[tuple[str, int]] = []
    checked = 0
    for index in range(len(trainset.shard_sizes)):
        for src in trainset.read_sources(index):
            checked += 1
            try:
                reading = normalizer.normalize(src.source_input)
            except Exception:
                failing.append((src.subset, src.source_row_index))
                continue
            h = content_hash(reading.text, src.source_output)
            row = Row(src.subset, src.source_input, src.source_output, None)
            if (
                h != src.source_content_hash
                or partition_of(h) != TRAIN
                or not is_train_row(row, normalizer)
                or h in eval_hashes
            ):
                failing.append((src.subset, src.source_row_index))
    return checked, failing
