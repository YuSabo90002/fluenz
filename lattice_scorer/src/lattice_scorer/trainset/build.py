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

M004 (INTENT SC3, E1, E2): ``rows_per_subset`` may be ``None`` (``all``: each
subset to the end of its stream). The parent draws candidates in selection
order; ``process_candidate`` (prepare, augment, pack) depends only on the row
and its index, so it runs in ``workers`` spawn processes
(``trainset.parallel``) while results are consumed in candidate order: the
shards and ``meta.json`` are the same for every worker count. Each complete
shard is followed by an atomic progress record (shard sizes, candidates
consumed, counters, aggregates); rerunning resumes by replaying the cheap
selection up to that point, so an interrupted build ends identical to an
uninterrupted one. Timings and the worker count go only to ``build-log.jsonl``.

Check: for every shard row recompute the source row's content hash from the
stored original input/output; the row fails when the hash differs from the
stored one, belongs to the eval partition, or appears in the M002 manifest
(N1).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from lattice_scorer.coverage.classify import COVERED, REASONS, prepare_row
from lattice_scorer.crf.packed import pack_sample
from lattice_scorer.data.stream import DATASET_ID, DATASET_REVISION, Row
from lattice_scorer.dict.fetch import MOZC_COMMIT
from lattice_scorer.dict.loader import ConnectionMatrix, DictEntry, load_mozc
from lattice_scorer.evalset.build import CUT_RULE, PARTITION_RULE, _buffered_shuffle, derived_rng, read_manifest
from lattice_scorer.evalset.config import LATTICE_KEYS, display_path
from lattice_scorer.evalset.partition import TRAIN, content_hash, is_train_row, partition_of
from lattice_scorer.normalize import NormalizedReading, load_normalizer
from lattice_scorer.trainset.augment import COUNTER_KEYS, Working, augment_row
from lattice_scorer.trainset.config import TrainsetConfig
from lattice_scorer.trainset.parallel import OrderedPool
from lattice_scorer.trainset.shards import (
    META_FILE,
    SHARD_FORMAT,
    ShardWriter,
    TrainSample,
    Trainset,
    render_json,
    shard_name,
    write_atomic,
)

Stream = Callable[[str], Iterable[Row]]
Log = Callable[[str], None]

#: Resumable-build progress record (replaced atomically after each shard; removed when meta.json is written).
PROGRESS_FILE = ".build-progress.json"
#: Append-only JSON-lines build log (timings, workers, resume events); not part of the built set.
BUILD_LOG_FILE = "build-log.jsonl"
#: Candidates per worker task.
CHUNK_SIZE = 32

#: Integer counters under ``meta.json`` ``per_subset.<subset>``.
SUBSET_COUNTERS: tuple[str, ...] = ("streamed", "train_partition", "prepared", "covered", "selected", *COUNTER_KEYS)


class _Normalizer(Protocol):
    def normalize(self, original: str) -> NormalizedReading: ...


def _new_stats() -> dict[str, Any]:
    stats: dict[str, Any] = {key: 0 for key in SUBSET_COUNTERS}
    stats["dropped"] = {reason: 0 for reason in REASONS}
    return stats


def process_candidate(
    cfg: TrainsetConfig,
    subset: str,
    index: int,
    row: Row,
    normalizer: _Normalizer,
    entries: Mapping[str, Sequence[DictEntry]],
    connection: ConnectionMatrix,
) -> tuple[str, TrainSample | None, dict[str, int] | None]:
    """``(reason, sample, augmentation counts)`` for one candidate; sample and counts are None unless COVERED.

    Depends only on the row, its index, and the config (augmentation draws come
    from ``derived_rng(seed, kind, subset, row_index)``), so any process may run it.
    """
    ev = cfg.evalset
    prepared = prepare_row(row, normalizer, entries, ev.lattice, ev.filters)
    if prepared.reason != COVERED:
        return prepared.reason, None, None
    assert prepared.reading is not None and prepared.lattice is not None and prepared.gold is not None
    start = Working(prepared.original, prepared.reading, row.output, row.left_context or "", prepared.lattice, prepared.gold)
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
    w = result.sample
    sample = TrainSample(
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
    return COVERED, sample, dict(result.counts)


# --- worker side ----------------------------------------------------------------

#: A chunk of candidates: ``(subset, [(row_index, row, streamed, train_partition), ...])``;
#: the last two are the stream counters at the moment the candidate was drawn.
Chunk = tuple[str, list[tuple[int, Row, int, int]]]
ChunkResult = list[tuple[str, "TrainSample | None", "dict[str, int] | None"]]


@dataclass(frozen=True)
class InlineResources:
    """Worker resources passed by value (small fixture dictionaries in tests)."""

    normalization_table: Path
    entries: Mapping[str, Sequence[DictEntry]]
    connection: ConnectionMatrix

    def load(self) -> tuple[Any, Mapping[str, Sequence[DictEntry]], ConnectionMatrix]:
        return load_normalizer(self.normalization_table), self.entries, self.connection


@dataclass(frozen=True)
class MozcResources:
    """Worker resources loaded once per worker: the normalizer and the Mozc dictionary."""

    normalization_table: Path
    mozc_dir: Path

    def load(self) -> tuple[Any, Mapping[str, Sequence[DictEntry]], ConnectionMatrix]:
        normalizer = load_normalizer(self.normalization_table)
        mozc = load_mozc(self.mozc_dir, key_normalizer=normalizer.normalize_key)
        return normalizer, mozc.entries, mozc.connection


_WORKER: tuple[TrainsetConfig, Any, Mapping[str, Sequence[DictEntry]], ConnectionMatrix] | None = None


def _init_worker(cfg: TrainsetConfig, resources: InlineResources | MozcResources) -> None:
    global _WORKER
    normalizer, entries, connection = resources.load()
    _WORKER = (cfg, normalizer, entries, connection)


def _process_chunk(chunk: Chunk) -> ChunkResult:
    assert _WORKER is not None, "worker not initialized"
    cfg, normalizer, entries, connection = _WORKER
    subset, items = chunk
    return [process_candidate(cfg, subset, index, row, normalizer, entries, connection) for index, row, _, _ in items]


# --- parent side ----------------------------------------------------------------


class _StreamCounter:
    def __init__(self) -> None:
        self.streamed = 0
        self.train_partition = 0


def _candidates(
    cfg: TrainsetConfig, subset: str, rows: Iterable[Row], normalizer: _Normalizer, counter: _StreamCounter
) -> Iterator[tuple[int, Row, int, int]]:
    """Training-partition rows in selection order, each with the stream counters at its draw."""

    def train_rows() -> Iterator[tuple[int, Row]]:
        for index, row in enumerate(rows):
            counter.streamed = index + 1
            # The partition is decided on the original full row, before any augmentation (N1).
            if is_train_row(row, normalizer):
                counter.train_partition += 1
                yield index, row

    shuffled = _buffered_shuffle(train_rows(), derived_rng(cfg.seed, "select", subset), cfg.buffer_size)
    for index, row in shuffled:
        yield index, row, counter.streamed, counter.train_partition


def _chunked(subset: str, items: Iterator[tuple[int, Row, int, int]], size: int) -> Iterator[Chunk]:
    while True:
        chunk = list(itertools.islice(items, size))
        if not chunk:
            return
        yield subset, chunk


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

    def state(self) -> dict[str, Any]:
        return {"chars": self.charset(), "count": self.count, "total": self.total, "total_sq": self.total_sq}

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> _Aggregates:
        agg = cls()
        agg.chars = set(state["chars"])
        agg.count, agg.total, agg.total_sq = int(state["count"]), int(state["total"]), int(state["total_sq"])
        return agg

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


class TrainsetDirError(Exception):
    """The output directory holds another build or unknown files (the CLI exits 2)."""


def _static_meta(cfg: TrainsetConfig, num_pos_ids: int) -> dict[str, Any]:
    """The meta keys fixed by the config and inputs (everything except counts, aggregates, shard sizes)."""
    ev = cfg.evalset
    static: dict[str, Any] = {
        "shard_format": SHARD_FORMAT,
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "mozc_commit": MOZC_COMMIT,
        "seed": cfg.seed,
        "ctx_max_len": cfg.ctx_max_len,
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
    return json.loads(render_json(static))  # JSON-normalized, comparable with a stored copy


_SHARD_RE = re.compile(r"shard-(\d{5})\.npz")
_KNOWN_FILES = (META_FILE, META_FILE + ".tmp", PROGRESS_FILE, PROGRESS_FILE + ".tmp", BUILD_LOG_FILE)


def _differing(stored: Mapping[str, Any], static: Mapping[str, Any], prefix: str = "") -> list[str]:
    """Dotted keys whose values differ (nested mappings are compared key by key)."""
    out: list[str] = []
    for k in sorted(set(stored) | set(static)):
        a, b = stored.get(k), static.get(k)
        if isinstance(a, Mapping) and isinstance(b, Mapping):
            out.extend(_differing(a, b, f"{prefix}{k}."))
        elif a != b:
            out.append(prefix + k)
    return out


def _inspect_dir(out_dir: Path, static: Mapping[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """``("fresh", None)``, ``("complete", meta)``, or ``("resume", progress)``; TrainsetDirError otherwise."""
    if not out_dir.exists():
        return "fresh", None
    if not out_dir.is_dir():
        raise TrainsetDirError(f"{out_dir} is not a directory")
    names = sorted(p.name for p in out_dir.iterdir())
    unknown = [
        n for n in names if n not in _KNOWN_FILES and not _SHARD_RE.fullmatch(n.removesuffix(".tmp"))
    ]
    if unknown:
        raise TrainsetDirError(f"{out_dir} holds files that are not part of a trainset build: {', '.join(unknown)}")
    if META_FILE in names:
        meta = json.loads((out_dir / META_FILE).read_bytes().decode("utf-8"))
        stored = {k: meta.get(k) for k in static}
        diff = _differing(stored, static)
        if diff:
            raise TrainsetDirError(
                f"{out_dir} holds a complete build of a different config (differs in: {', '.join(diff)})"
            )
        return "complete", meta
    if PROGRESS_FILE in names:
        progress = json.loads((out_dir / PROGRESS_FILE).read_bytes().decode("utf-8"))
        diff = _differing(progress.get("static", {}), static)
        if diff:
            raise TrainsetDirError(
                f"{out_dir} holds an unfinished build of a different config (differs in: {', '.join(diff)})"
            )
        return "resume", progress
    if any(_SHARD_RE.fullmatch(n) for n in names):
        raise TrainsetDirError(f"{out_dir} holds shards without {META_FILE} or build progress; refusing to overwrite")
    return "fresh", None


class _BuildLog:
    """Append-only ``build-log.jsonl`` (timings, workers, resume events; never part of the built set)."""

    def __init__(self, path: Path | None) -> None:
        self.path = path

    def write(self, event: str, **fields: Any) -> None:
        if self.path is None:
            return
        record = {"event": event, "time": datetime.now(timezone.utc).isoformat(timespec="seconds"), **fields}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())


class _Stopped(Exception):
    pass


def build_trainset(
    cfg: TrainsetConfig,
    out_dir: Path,
    normalizer: _Normalizer,
    entries: Mapping[str, Sequence[DictEntry]],
    connection: ConnectionMatrix,
    num_pos_ids: int,
    stream: Stream,
    log: Log = lambda msg: None,
    *,
    workers: int | None = None,
    resources: InlineResources | MozcResources | None = None,
    stop_after_shards: int | None = None,
    build_log: bool = False,
    chunk_size: int = CHUNK_SIZE,
) -> dict[str, Any] | None:
    """Select, augment, pack, and write the training set; return the written meta.

    Resumable: a progress record (``.build-progress.json``) is replaced
    atomically after each complete shard; rerunning with the same config
    continues from the last complete shard and ends byte-identical to an
    uninterrupted build. A directory with a complete build of the same
    config is a no-op (its meta is returned); another build or unknown files
    raise ``TrainsetDirError``. ``workers`` (default ``cfg.workers``) spawn
    processes run ``process_candidate``; ``resources`` tells them how to load
    the normalizer and dictionary (default: ``entries``/``connection`` by
    value). ``stop_after_shards=K`` stops after K shards written by this call
    and returns None. ``build_log`` appends events to ``build-log.jsonl``.
    """
    out_dir = Path(out_dir)
    workers = cfg.workers if workers is None else workers
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if stop_after_shards is not None and stop_after_shards < 1:
        raise ValueError("stop_after_shards must be at least 1")
    static = _static_meta(cfg, num_pos_ids)
    kind, record = _inspect_dir(out_dir, static)
    blog = _BuildLog(out_dir / BUILD_LOG_FILE if build_log else None)
    if kind == "complete":
        assert record is not None
        for name in (PROGRESS_FILE, PROGRESS_FILE + ".tmp", META_FILE + ".tmp"):
            (out_dir / name).unlink(missing_ok=True)  # left by a crash right after meta.json was written
        log(f"already complete: {out_dir} holds this config's build ({record.get('total')} samples); nothing to do")
        return record

    out_dir.mkdir(parents=True, exist_ok=True)
    per_subset: dict[str, dict[str, Any]] = {}
    if kind == "resume":
        assert record is not None
        shard_sizes = [int(n) for n in record["shard_sizes"]]
        for name in sorted(p.name for p in out_dir.iterdir()):
            m = _SHARD_RE.fullmatch(name)
            if name.endswith(".tmp") or (m is not None and int(m.group(1)) >= len(shard_sizes)):
                (out_dir / name).unlink()  # partial or unrecorded shard: rewritten below
        missing = [shard_name(i) for i in range(len(shard_sizes)) if not (out_dir / shard_name(i)).is_file()]
        if missing:
            raise TrainsetDirError(f"{out_dir}: recorded shards are missing: {', '.join(missing)}")
        per_subset = {k: v for k, v in record["per_subset"].items()}
        agg = _Aggregates.from_state(record["aggregates"])
        position = {"subset_index": int(record["subset_index"]), "consumed": int(record["consumed"])}
        log(f"resuming after {len(shard_sizes)} complete shards ({sum(shard_sizes)} samples)")
        blog.write("resume", workers=workers, shards=len(shard_sizes), samples=sum(shard_sizes))
    else:
        shard_sizes = []
        agg = _Aggregates()
        position = {"subset_index": 0, "consumed": 0}
        blog.write("start", workers=workers)

    run = {"shards": 0, "samples": 0}
    started = time.monotonic()

    def checkpoint(sizes: list[int]) -> None:
        progress = {
            "static": static,
            "shard_sizes": sizes,
            "subset_index": position["subset_index"],
            "consumed": position["consumed"],
            "per_subset": per_subset,
            "aggregates": agg.state(),
        }
        write_atomic(out_dir / PROGRESS_FILE, render_json(progress))
        run["shards"] += 1
        elapsed = time.monotonic() - started
        blog.write(
            "progress",
            workers=workers,
            shards=len(sizes),
            total=sum(sizes),
            samples=run["samples"],
            seconds=round(elapsed, 3),
            samples_per_second=round(run["samples"] / max(elapsed, 1e-9), 3),
        )
        if stop_after_shards is not None and run["shards"] >= stop_after_shards:
            raise _Stopped

    if kind == "fresh":
        checkpoint_record = {
            "static": static,
            "shard_sizes": [],
            "subset_index": 0,
            "consumed": 0,
            "per_subset": {},
            "aggregates": agg.state(),
        }
        write_atomic(out_dir / PROGRESS_FILE, render_json(checkpoint_record))

    writer = ShardWriter(out_dir, cfg.shard_size, resume_sizes=shard_sizes, on_shard=checkpoint)
    if resources is None:
        resources = InlineResources(cfg.evalset.normalization_table, entries, connection)

    def process_local(chunk: Chunk) -> ChunkResult:
        subset, items = chunk
        return [process_candidate(cfg, subset, index, row, normalizer, entries, connection) for index, row, _, _ in items]

    cap = cfg.rows_per_subset
    pool = OrderedPool(workers, initializer=_init_worker, initargs=(cfg, resources))
    try:
        for si, subset in enumerate(cfg.subsets):
            if si < position["subset_index"]:
                continue
            stats = per_subset.setdefault(subset, _new_stats())
            skip = position["consumed"] if si == position["subset_index"] else 0
            position["subset_index"], position["consumed"] = si, skip
            if cap == 0:
                continue
            log(
                f"{subset}: streaming and selecting "
                + ("every" if cap is None else f"up to {cap}")
                + " covered training rows ..."
            )
            counter = _StreamCounter()
            cands = _candidates(cfg, subset, stream(subset), normalizer, counter)
            if skip:
                log(f"{subset}: replaying the selection over {skip} recorded candidates ...")
                if sum(1 for _ in itertools.islice(cands, skip)) != skip:
                    raise TrainsetDirError(f"{out_dir}: {subset} stream ended before the {skip} recorded candidates")
            results = pool.map(process_local if workers == 1 else _process_chunk, _chunked(subset, cands, chunk_size))
            exhausted = True
            try:
                for (_, items), outs in results:
                    for (index, _row, snap_streamed, snap_train), (reason, sample, counts) in zip(items, outs):
                        if cap is not None and stats["selected"] >= cap:
                            exhausted = False
                            break
                        position["consumed"] += 1
                        stats["streamed"], stats["train_partition"] = snap_streamed, snap_train
                        stats["prepared"] += 1
                        if reason != COVERED:
                            stats["dropped"][reason] += 1
                            continue
                        assert sample is not None and counts is not None
                        stats["covered"] += 1
                        for key, value in counts.items():
                            stats[key] += value
                        stats["selected"] += 1
                        agg.add(sample)
                        run["samples"] += 1
                        writer.add(sample)
                        if stats["selected"] % 500 == 0:
                            rate = run["samples"] / max(time.monotonic() - started, 1e-9)
                            log(
                                f"{subset}: {stats['selected']} selected of {stats['prepared']} prepared, "
                                f"{stats['streamed']} streamed ({rate:.1f} samples/s)"
                            )
                    if not exhausted:
                        break
            finally:
                results.close()
                cands.close()
            if exhausted:
                stats["streamed"], stats["train_partition"] = counter.streamed, counter.train_partition
            log(
                f"{subset}: selected {stats['selected']} of {stats['prepared']} prepared "
                f"({stats['streamed']} streamed, {stats['train_partition']} train-partition); "
                + ", ".join(f"{k} {stats[k]}" for k in COUNTER_KEYS)
            )
    except _Stopped:
        elapsed = time.monotonic() - started
        log(f"stopped after {run['shards']} shards written by this run; rerun the same command to resume")
        blog.write(
            "stopped",
            workers=workers,
            shards=len(writer.shard_sizes),
            samples=run["samples"],
            seconds=round(elapsed, 3),
            samples_per_second=round(run["samples"] / max(elapsed, 1e-9), 3),
        )
        return None
    finally:
        pool.close()

    for subset in cfg.subsets:
        per_subset.setdefault(subset, _new_stats())
    meta: dict[str, Any] = {
        **static,
        "subsets": {subset: per_subset[subset]["selected"] for subset in cfg.subsets},
        "total": sum(per_subset[subset]["selected"] for subset in cfg.subsets),
        "per_subset": {subset: per_subset[subset] for subset in cfg.subsets},
        "charset": agg.charset(),
        "cost_stats": agg.cost_stats(),
    }
    full = writer.close(meta)
    (out_dir / PROGRESS_FILE).unlink(missing_ok=True)
    elapsed = time.monotonic() - started
    blog.write(
        "done",
        workers=workers,
        samples=run["samples"],
        total=full["total"],
        shards=len(full["shard_sizes"]),
        seconds=round(elapsed, 3),
        samples_per_second=round(run["samples"] / max(elapsed, 1e-9), 3),
    )
    return full


def count_subsets(cfg: TrainsetConfig, normalizer: _Normalizer, stream: Stream, log: Log = lambda msg: None) -> dict[str, Any]:
    """Stream every configured subset to its end: total rows and training-partition rows (no text)."""
    started = time.monotonic()
    subsets: dict[str, dict[str, int]] = {}
    for subset in cfg.subsets:
        rows = train = 0
        for row in stream(subset):
            rows += 1
            if is_train_row(row, normalizer):
                train += 1
            if rows % 1_000_000 == 0:
                log(f"{subset}: {rows} rows streamed ({time.monotonic() - started:.0f} s)")
        log(f"{subset}: {rows} rows, {train} training-partition rows")
        subsets[subset] = {"rows": rows, "train_partition": train}
    return {"dataset_revision": DATASET_REVISION, "subsets": subsets, "seconds": round(time.monotonic() - started, 3)}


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
