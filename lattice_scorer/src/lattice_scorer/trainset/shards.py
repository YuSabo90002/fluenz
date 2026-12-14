"""Training samples and their deterministic on-disk shards.

Layout of a trainset directory::

    meta.json            aggregates and settings (sorted keys, no text rows)
    shard-00000.npz      ``shard_size`` samples
    shard-00001.npz      ...

A shard is a standard ``.npz`` (a zip of ``.npy`` members) written with fixed
member order (sorted names), a fixed ``ZipInfo`` date (1980-01-01), fixed
permissions, and deflate, so the same samples always give the same bytes
(INTENT E1). Members:

- for every ``PackedLattice`` array field ``f`` (node, surface, edge, and gold
  arrays): ``f`` (the samples' arrays concatenated in stored order) and
  ``len__f`` (int64, one length per sample); samples without gold store zero
  gold lengths;
- ``reading_length`` (int32) and ``has_gold`` (bool), one value per sample;
- ``rows_json`` (uint8): UTF-8 JSON list, one object per sample with the text
  fields of ``TrainSample`` (sorted keys).

``read_shard`` loads one shard only; nothing reads the whole set at once.
The source row's original ``input``/``output`` stay in the shard row
(``source_input``/``source_output``) so the check command can recompute the
original content hash; they are written only under the git-ignored
``lattice_scorer/data/`` tree.
"""

from __future__ import annotations

import io
import json
import os
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from lattice_scorer.crf.packed import _DTYPES, _GOLD_FIELDS, PackedLattice

META_FILE = "meta.json"
SHARD_FORMAT = 1
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)
_ARRAY_FIELDS: tuple[str, ...] = tuple(_DTYPES)
_ROW_KEYS = ("subset", "source_row_index", "source_content_hash", "left_context", "reading", "augment", "source_input", "source_output")


@dataclass(frozen=True)
class TrainSample:
    """One training sample; see the module docstring of ``lattice_scorer.trainset``.

    ``source_input``/``source_output`` are the source row's original text,
    kept for the overlap check (empty when a caller does not supply them).
    """

    subset: str
    source_row_index: int
    source_content_hash: str
    left_context: str
    reading: str
    packed: PackedLattice
    augment: tuple[str, ...]
    source_input: str = ""
    source_output: str = ""


@dataclass(frozen=True)
class SourceRow:
    """The identity and original text of one stored sample (no lattice)."""

    subset: str
    source_row_index: int
    source_content_hash: str
    source_input: str
    source_output: str


def shard_name(index: int) -> str:
    return f"shard-{index:05d}.npz"


def render_json(meta: Mapping[str, Any]) -> bytes:
    return (json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def _npy_bytes(array: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.lib.format.write_array(buf, np.ascontiguousarray(array), allow_pickle=False)
    return buf.getvalue()


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def write_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` via a fsynced ``.tmp`` file renamed into place."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _write_zip(path: Path, members: Mapping[str, np.ndarray]) -> None:
    # Written under a temporary name, fsynced, then renamed: a shard file with
    # its final name is always complete (INTENT M004 E2).
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        with zipfile.ZipFile(fh, "w") as zf:
            for name in sorted(members):
                info = zipfile.ZipInfo(name + ".npy", date_time=_ZIP_DATE)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                info.create_system = 3
                zf.writestr(info, _npy_bytes(members[name]), compresslevel=6)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def _shard_members(samples: list[TrainSample]) -> dict[str, np.ndarray]:
    members: dict[str, np.ndarray] = {}
    arrays = [s.packed.to_arrays() for s in samples]
    for name in _ARRAY_FIELDS:
        dtype = _DTYPES[name]
        parts = [a.get(name, np.zeros(0, dtype=dtype)) for a in arrays]
        members[name] = np.concatenate(parts).astype(dtype, copy=False) if parts else np.zeros(0, dtype=dtype)
        members["len__" + name] = np.asarray([len(p) for p in parts], dtype=np.int64)
    members["reading_length"] = np.asarray([s.packed.reading_length for s in samples], dtype=np.int32)
    members["has_gold"] = np.asarray([s.packed.has_gold for s in samples], dtype=np.bool_)
    rows = [
        {
            "subset": s.subset,
            "source_row_index": int(s.source_row_index),
            "source_content_hash": s.source_content_hash,
            "left_context": s.left_context,
            "reading": s.reading,
            "augment": list(s.augment),
            "source_input": s.source_input,
            "source_output": s.source_output,
        }
        for s in samples
    ]
    text = json.dumps(rows, ensure_ascii=False, sort_keys=True).encode("utf-8")
    members["rows_json"] = np.frombuffer(text, dtype=np.uint8)
    return members


class ShardWriter:
    """Streams samples into ``shard-NNNNN.npz`` files; ``close(meta)`` writes ``meta.json`` last.

    By default (``resume_sizes`` is ``None``) existing ``shard-*.npz`` and
    ``meta.json`` in ``out_dir`` are removed first, so a rebuild never leaves
    stale shards behind. With ``resume_sizes`` the writer continues after
    those complete shards and removes nothing (the resumable build checks the
    directory itself). ``on_shard(shard_sizes)`` runs after each shard is
    renamed into place.
    """

    def __init__(
        self,
        out_dir: Path,
        shard_size: int,
        *,
        resume_sizes: Iterable[int] | None = None,
        on_shard: Callable[[list[int]], None] | None = None,
    ) -> None:
        if shard_size < 1:
            raise ValueError("shard_size must be positive")
        self.out_dir = Path(out_dir)
        self.shard_size = shard_size
        self.shard_sizes: list[int] = [] if resume_sizes is None else list(resume_sizes)
        self._pending: list[TrainSample] = []
        self._on_shard = on_shard
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if resume_sizes is None:
            for stale in [*self.out_dir.glob("shard-*.npz"), *self.out_dir.glob("shard-*.npz.tmp"), self.out_dir / META_FILE]:
                if stale.is_file():
                    stale.unlink()

    def add(self, sample: TrainSample) -> None:
        self._pending.append(sample)
        if len(self._pending) == self.shard_size:
            self._flush()

    def _flush(self) -> None:
        if not self._pending:
            return
        _write_zip(self.out_dir / shard_name(len(self.shard_sizes)), _shard_members(self._pending))
        self.shard_sizes.append(len(self._pending))
        self._pending = []
        if self._on_shard is not None:
            self._on_shard(list(self.shard_sizes))

    def close(self, meta: Mapping[str, Any]) -> dict[str, Any]:
        on_shard, self._on_shard = self._on_shard, None  # the last (short) shard is followed by meta.json
        self._flush()
        self._on_shard = on_shard
        full = dict(meta)
        full["shard_sizes"] = list(self.shard_sizes)
        write_atomic(self.out_dir / META_FILE, render_json(full))
        return full


def write_trainset(out_dir: Path, samples: Iterable[TrainSample], meta: Mapping[str, Any], shard_size: int) -> None:
    """Write ``meta.json`` (``meta`` plus ``shard_sizes``) and the shards, deterministically."""
    writer = ShardWriter(out_dir, shard_size)
    for sample in samples:
        writer.add(sample)
    writer.close(meta)


# --- reading ------------------------------------------------------------------


def _load_members(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as npz:
        return {name: npz[name] for name in npz.files}


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with np.load(path, allow_pickle=False) as npz:
        data = npz["rows_json"]
    return json.loads(data.tobytes().decode("utf-8"))


class Trainset:
    """A trainset directory opened lazily: ``meta`` up front, shards on demand."""

    def __init__(self, path: Path, meta: dict[str, Any]) -> None:
        self.path = Path(path)
        self.meta = meta
        sizes = meta.get("shard_sizes")
        if not isinstance(sizes, list) or not all(isinstance(n, int) and not isinstance(n, bool) and n >= 0 for n in sizes):
            raise ValueError(f"{self.path / META_FILE}: shard_sizes must be a list of non-negative integers")
        self.shard_sizes: tuple[int, ...] = tuple(sizes)

    def __len__(self) -> int:
        return sum(self.shard_sizes)

    def shard_path(self, index: int) -> Path:
        if not 0 <= index < len(self.shard_sizes):
            raise IndexError(f"shard index {index} out of range for {len(self.shard_sizes)} shards")
        path = self.path / shard_name(index)
        if not path.is_file():
            raise FileNotFoundError(f"shard not found: {path}")
        return path

    def read_shard(self, index: int) -> list[TrainSample]:
        """The samples of one shard, in stored order (loads only that shard)."""
        path = self.shard_path(index)
        members = _load_members(path)
        rows = json.loads(members["rows_json"].tobytes().decode("utf-8"))
        count = len(rows)
        if count != self.shard_sizes[index] or len(members["reading_length"]) != count:
            raise ValueError(f"{path}: expected {self.shard_sizes[index]} samples, found {count}")
        offsets: dict[str, np.ndarray] = {}
        for name in _ARRAY_FIELDS:
            lengths = members["len__" + name]
            off = np.zeros(count + 1, dtype=np.int64)
            np.cumsum(lengths, out=off[1:])
            offsets[name] = off
        samples: list[TrainSample] = []
        for i, row in enumerate(rows):
            has_gold = bool(members["has_gold"][i])
            arrays: dict[str, np.ndarray] = {
                "reading_length": members["reading_length"][i],
                "has_gold": members["has_gold"][i],
            }
            for name in _ARRAY_FIELDS:
                if name in _GOLD_FIELDS and not has_gold:
                    continue
                off = offsets[name]
                arrays[name] = members[name][off[i] : off[i + 1]]
            samples.append(
                TrainSample(
                    subset=row["subset"],
                    source_row_index=int(row["source_row_index"]),
                    source_content_hash=row["source_content_hash"],
                    left_context=row["left_context"],
                    reading=row["reading"],
                    packed=PackedLattice.from_arrays(arrays),
                    augment=tuple(row["augment"]),
                    source_input=row["source_input"],
                    source_output=row["source_output"],
                )
            )
        return samples

    def read_sources(self, index: int) -> list[SourceRow]:
        """Identity and original text of one shard's samples, without decoding lattices."""
        rows = _load_rows(self.shard_path(index))
        return [
            SourceRow(r["subset"], int(r["source_row_index"]), r["source_content_hash"], r["source_input"], r["source_output"])
            for r in rows
        ]

    def __iter__(self) -> Iterator[TrainSample]:
        for index in range(len(self.shard_sizes)):
            yield from self.read_shard(index)


def open_trainset(path: Path) -> Trainset:
    """Open a trainset directory; ``FileNotFoundError`` naming the path when it or ``meta.json`` is missing."""
    path = Path(path)
    if not path.is_dir():
        raise FileNotFoundError(f"trainset directory not found: {path}")
    meta_path = path / META_FILE
    if not meta_path.is_file():
        raise FileNotFoundError(f"trainset meta not found: {meta_path}")
    meta = json.loads(meta_path.read_bytes().decode("utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"{meta_path}: meta must be a JSON object")
    return Trainset(path, meta)
