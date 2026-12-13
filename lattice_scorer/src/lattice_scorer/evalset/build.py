"""Build, regenerate, and check the fixed hash-partitioned eval set (INTENT SC3).

Build: stream each subset in file order, keep the rows whose content hash is
in the eval partition, select among them with the config seed (a buffered
shuffle or a stride over eval-partition rows, so the selection is not just the
head of the ordered file), run the M001 row pipeline (``prepare_row``), and
stop at ``rows_per_subset`` covered rows. A seeded ``partial_fraction`` of
them become partial-input samples cut by the E9 rule; a chosen row with no
inner boundary stays full. The committed manifest identifies rows by subset
and 0-based stream index and carries no dataset text (N3).

E9 cut rule: rank gold paths with ``best_gold_path`` under
``neural_free_scores(lattice, connection, 1.0, 1.0)`` (with beta = alpha the
argmax does not depend on the shared scale; 1.0 keeps integer sums exact),
take that path's inner node boundaries (reading positions other than 0 and
n), and choose one with a seeded RNG. ``cut_output`` is the output position
of the state ``(node, output position after that node)`` at that boundary.

Regenerate: re-stream the pinned dataset revision and write one JSON line per
manifest row, in manifest order, after checking each row's content hash.

Check: recompute each regenerated row's content hash, require it to match the
manifest, to be in the eval partition, and to be excluded by
``is_train_row``; any failing row counts as overlap.

Determinism (E10): no timestamps, host names, or absolute paths; stable key
order; RNGs derived from the seed and fixed labels only.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from lattice_scorer.coverage.classify import COVERED, prepare_row
from lattice_scorer.crf.reference import best_gold_path
from lattice_scorer.crf.scores import neural_free_scores
from lattice_scorer.data.stream import DATASET_ID, DATASET_REVISION, SUBSETS, Row
from lattice_scorer.dict.fetch import MOZC_COMMIT
from lattice_scorer.dict.loader import ConnectionMatrix, DictEntry
from lattice_scorer.evalset.config import LATTICE_KEYS, EvalsetConfig, display_path
from lattice_scorer.evalset.partition import EVAL, EVAL_MODULUS, content_hash, is_train_row, partition_of
from lattice_scorer.lattice.build import build_lattice
from lattice_scorer.lattice.gold import GoldDag, gold_paths
from lattice_scorer.lattice.node import Lattice
from lattice_scorer.normalize import NormalizedReading

MANIFEST_COLUMNS: tuple[str, ...] = ("subset", "row_index", "content_hash", "kind", "cut_reading", "cut_output")
MANIFEST_HEADER: str = "\t".join(MANIFEST_COLUMNS)
TEXT_KEYS: tuple[str, ...] = (
    "subset",
    "row_index",
    "content_hash",
    "kind",
    "cut_reading",
    "cut_output",
    "input",
    "output",
    "left_context",
    "full_input",
    "full_output",
)
FULL = "full"
PARTIAL = "partial"

CUT_RULE = (
    "best gold path under neural-free scores with beta = alpha = 1.0 (ties by path_order_key); "
    "seeded choice among its inner node boundaries (reading positions other than 0 and n); "
    "cut_output is the output position of the gold state at that boundary; "
    "a row chosen for partial input with no inner boundary stays full"
)
PARTITION_RULE = (
    'sha256((normalized_reading + "\\x00" + output).encode("utf-8")) as lowercase hex; '
    f"eval when int(hash[:8], 16) % {EVAL_MODULUS} == 0, else train"
)

Stream = Callable[[str], Iterable[Row]]


class EvalsetError(RuntimeError):
    """A build, regenerate, or manifest-read failure that must stop the command."""


class _Normalizer(Protocol):
    def normalize(self, original: str) -> NormalizedReading: ...


@dataclass(frozen=True)
class ManifestRow:
    subset: str
    row_index: int
    content_hash: str
    kind: str
    cut_reading: int
    cut_output: int


@dataclass(frozen=True)
class SubsetStats:
    extracted: int
    covered: int
    full: int
    partial: int
    streamed: int


# --- seeded helpers ---------------------------------------------------------


def derived_rng(seed: int, *labels: object) -> random.Random:
    """An RNG seeded from ``seed`` and fixed labels via sha256 (independent of PYTHONHASHSEED)."""
    material = "\x1f".join([str(seed), *map(str, labels)]).encode("utf-8")
    return random.Random(int.from_bytes(hashlib.sha256(material).digest()[:8], "big"))


def _buffered_shuffle(items: Iterable[Any], rng: random.Random, buffer_size: int) -> Iterator[Any]:
    # Same scheme as lattice_scorer.data.sample, generic over item type.
    buffer: list[Any] = []
    for item in items:
        if len(buffer) < buffer_size:
            buffer.append(item)
            continue
        index = rng.randrange(buffer_size)
        yield buffer[index]
        buffer[index] = item
    rng.shuffle(buffer)
    yield from buffer


def _stride(items: Iterable[Any], offset: int, stride: int) -> Iterator[Any]:
    for position, item in enumerate(items):
        if position % stride == offset:
            yield item


# --- E9 cut rule ------------------------------------------------------------


def cut_candidates(lattice: Lattice, states: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """Inner node boundaries ``(reading position, output position)`` of a gold state path."""
    n = len(lattice.reading)
    out: list[tuple[int, int]] = []
    for node, output_pos in states[1:-1]:
        end = lattice.nodes[node].end
        if 0 < end < n:
            out.append((end, output_pos))
    return out


def choose_cut(
    lattice: Lattice, gold: GoldDag, connection: ConnectionMatrix, rng: random.Random
) -> tuple[int, int] | None:
    """The E9 cut ``(cut_reading, cut_output)``, or None when the best gold path has no inner boundary."""
    states = best_gold_path(lattice, gold, neural_free_scores(lattice, connection, 1.0, 1.0))
    candidates = cut_candidates(lattice, states)
    if not candidates:
        return None
    return candidates[rng.randrange(len(candidates))]


# --- build ------------------------------------------------------------------


def _eval_rows(rows: Iterable[Row], normalizer: _Normalizer, counter: list[int]) -> Iterator[tuple[int, Row, str]]:
    for index, row in enumerate(rows):
        counter[0] = index + 1
        try:
            reading = normalizer.normalize(row.input)
        except Exception:
            continue
        h = content_hash(reading.text, row.output)
        if partition_of(h) == EVAL:
            yield index, row, h


def _select(cfg: EvalsetConfig, items: Iterable[Any], subset: str) -> Iterator[Any]:
    if cfg.selection_method == "buffered_shuffle":
        return _buffered_shuffle(items, derived_rng(cfg.seed, "select", subset), cfg.buffer_size)
    return _stride(items, cfg.seed % cfg.stride, cfg.stride)


def build_subset(
    cfg: EvalsetConfig,
    subset: str,
    rows: Iterable[Row],
    normalizer: _Normalizer,
    entries: Mapping[str, Sequence[DictEntry]],
    connection: ConnectionMatrix,
    log: Callable[[str], None] = lambda msg: None,
) -> tuple[list[ManifestRow], SubsetStats]:
    """Select, prepare, and cut one subset's eval rows."""
    counter = [0]
    chosen: list[tuple[int, Row, str, Any]] = []
    extracted = 0
    if cfg.rows_per_subset > 0:
        candidates = _select(cfg, _eval_rows(rows, normalizer, counter), subset)
        try:
            for index, row, h in candidates:
                prepared = prepare_row(row, normalizer, entries, cfg.lattice, cfg.filters)
                extracted += 1
                if prepared.reason == COVERED:
                    chosen.append((index, row, h, prepared))
                    if len(chosen) % 500 == 0:
                        log(f"{subset}: {len(chosen)} covered of {extracted} extracted")
                    if len(chosen) == cfg.rows_per_subset:
                        break
        finally:
            close = getattr(candidates, "close", None)
            if close is not None:
                close()
    chosen.sort(key=lambda item: item[0])

    n_partial = int(len(chosen) * cfg.partial_fraction)
    partial_positions = set(derived_rng(cfg.seed, "partial", subset).sample(range(len(chosen)), n_partial))

    manifest: list[ManifestRow] = []
    for position, (index, row, h, prepared) in enumerate(chosen):
        reading = prepared.reading
        full_cut = (len(reading.text), len(row.output))
        cut = None
        if position in partial_positions:
            cut = choose_cut(prepared.lattice, prepared.gold, connection, derived_rng(cfg.seed, "cut", subset, index))
        if cut is None:
            manifest.append(ManifestRow(subset, index, h, FULL, *full_cut))
            continue
        cut_reading, cut_output = cut
        _assert_cut(subset, index, row, prepared.original, reading, cut_reading, cut_output, normalizer, entries, cfg)
        manifest.append(ManifestRow(subset, index, h, PARTIAL, cut_reading, cut_output))

    partial = sum(1 for m in manifest if m.kind == PARTIAL)
    stats = SubsetStats(
        extracted=extracted,
        covered=len(chosen),
        full=len(manifest) - partial,
        partial=partial,
        streamed=counter[0],
    )
    return manifest, stats


def _assert_cut(
    subset: str,
    index: int,
    row: Row,
    original: str,
    reading: NormalizedReading,
    cut_reading: int,
    cut_output: int,
    normalizer: _Normalizer,
    entries: Mapping[str, Sequence[DictEntry]],
    cfg: EvalsetConfig,
) -> None:
    where = f"{subset} row_index {index}"
    cut_original = original[: reading.offsets[cut_reading]]
    try:
        cut_norm = normalizer.normalize(cut_original)
    except Exception as exc:
        raise EvalsetError(f"{where}: normalizing the cut input failed: {exc}") from exc
    if cut_norm.text != reading.text[:cut_reading]:
        raise EvalsetError(
            f"{where}: cut input normalizes to {len(cut_norm.text)} characters that differ from the "
            f"reading prefix of length {cut_reading}"
        )
    cut_lattice = build_lattice(cut_norm, cut_original, entries, cfg.lattice)
    if gold_paths(cut_lattice, row.output[:cut_output]) is None:
        raise EvalsetError(f"{where}: the cut sample has no gold path in its own lattice")


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_meta(cfg: EvalsetConfig, stats: Mapping[str, SubsetStats]) -> dict[str, Any]:
    """Aggregate counts and settings only; no text, timestamps, or absolute paths."""
    return {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "mozc_commit": MOZC_COMMIT,
        "subsets": list(cfg.subsets),
        "rows_per_subset": cfg.rows_per_subset,
        "partial_fraction": cfg.partial_fraction,
        "selection": {
            "method": cfg.selection_method,
            "seed": cfg.seed,
            "buffer_size": cfg.buffer_size,
            "stride": cfg.stride,
            "unit": "eval-partition rows in stream order",
        },
        "partition": {"rule": PARTITION_RULE, "eval_modulus": EVAL_MODULUS},
        "cut_rule": CUT_RULE,
        "normalization_table": display_path(cfg.normalization_table),
        "normalization_table_sha256": _file_sha256(cfg.normalization_table),
        "reading_length": {"min": cfg.filters.min_len, "max": cfg.filters.max_len},
        "lattice": {key: getattr(cfg.lattice, key) for key in LATTICE_KEYS},
        "per_subset": {
            subset: {
                "extracted": s.extracted,
                "covered": s.covered,
                "full": s.full,
                "partial": s.partial,
                "streamed": s.streamed,
            }
            for subset, s in stats.items()
        },
    }


def build_evalset(
    cfg: EvalsetConfig,
    normalizer: _Normalizer,
    entries: Mapping[str, Sequence[DictEntry]],
    connection: ConnectionMatrix,
    stream: Stream,
    log: Callable[[str], None] = lambda msg: None,
) -> tuple[list[ManifestRow], dict[str, Any]]:
    manifest: list[ManifestRow] = []
    stats: dict[str, SubsetStats] = {}
    for subset in cfg.subsets:
        log(f"{subset}: streaming and selecting up to {cfg.rows_per_subset} covered eval rows ...")
        rows, s = build_subset(cfg, subset, stream(subset), normalizer, entries, connection, log)
        log(f"{subset}: covered {s.covered}/{s.extracted} extracted; {s.partial} partial, {s.full} full")
        manifest.extend(rows)
        stats[subset] = s
    order = {s: i for i, s in enumerate(SUBSETS)}
    manifest.sort(key=lambda m: (order[m.subset], m.row_index))
    return manifest, build_meta(cfg, stats)


# --- serialization ----------------------------------------------------------


def render_manifest(rows: Iterable[ManifestRow]) -> str:
    lines = [MANIFEST_HEADER]
    for m in rows:
        lines.append("\t".join(str(v) for v in (m.subset, m.row_index, m.content_hash, m.kind, m.cut_reading, m.cut_output)))
    return "\n".join(lines) + "\n"


def render_meta(meta: Mapping[str, Any]) -> str:
    return json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=2) + "\n"


def write_build(out_dir: Path, rows: Sequence[ManifestRow], meta: Mapping[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.tsv").write_bytes(render_manifest(rows).encode("utf-8"))
    (out_dir / "meta.json").write_bytes(render_meta(meta).encode("utf-8"))


def parse_manifest(text: str) -> list[ManifestRow]:
    lines = text.split("\n")
    if not lines or lines[0] != MANIFEST_HEADER:
        raise EvalsetError(f"manifest header must be {MANIFEST_HEADER!r}")
    if lines[-1] != "":
        raise EvalsetError("manifest must end with a newline")
    rows: list[ManifestRow] = []
    for number, line in enumerate(lines[1:-1], start=2):
        fields = line.split("\t")
        if len(fields) != len(MANIFEST_COLUMNS):
            raise EvalsetError(f"manifest line {number}: expected {len(MANIFEST_COLUMNS)} fields")
        subset, index, h, kind, cut_reading, cut_output = fields
        if subset not in SUBSETS or kind not in (FULL, PARTIAL):
            raise EvalsetError(f"manifest line {number}: bad subset or kind")
        try:
            rows.append(ManifestRow(subset, int(index), h, kind, int(cut_reading), int(cut_output)))
        except ValueError as exc:
            raise EvalsetError(f"manifest line {number}: {exc}") from exc
    return rows


def read_manifest(path: Path) -> list[ManifestRow]:
    return parse_manifest(Path(path).read_bytes().decode("utf-8"))


# --- regenerate -------------------------------------------------------------


def regenerate_records(manifest: Sequence[ManifestRow], normalizer: _Normalizer, stream: Stream) -> list[dict[str, Any]]:
    """Re-stream the rows named by the manifest and rebuild their text, in manifest order."""
    found: dict[tuple[str, int], Row] = {}
    for subset in SUBSETS:
        wanted = {m.row_index for m in manifest if m.subset == subset}
        if not wanted:
            continue
        last = max(wanted)
        for index, row in enumerate(stream(subset)):
            if index in wanted:
                found[(subset, index)] = row
            if index >= last:
                break
    records: list[dict[str, Any]] = []
    for m in manifest:
        where = f"{m.subset} row_index {m.row_index}"
        row = found.get((m.subset, m.row_index))
        if row is None:
            raise EvalsetError(f"{where}: row not found in the stream")
        try:
            reading = normalizer.normalize(row.input)
        except Exception as exc:
            raise EvalsetError(f"{where}: normalization failed: {exc}") from exc
        h = content_hash(reading.text, row.output)
        if h != m.content_hash:
            raise EvalsetError(f"{where}: content hash {h} differs from the manifest {m.content_hash}")
        if not (0 <= m.cut_reading <= len(reading.text) and 0 <= m.cut_output <= len(row.output)):
            raise EvalsetError(f"{where}: cut position out of range")
        records.append(
            {
                "subset": m.subset,
                "row_index": m.row_index,
                "content_hash": m.content_hash,
                "kind": m.kind,
                "cut_reading": m.cut_reading,
                "cut_output": m.cut_output,
                "input": row.input[: reading.offsets[m.cut_reading]],
                "output": row.output[: m.cut_output],
                "left_context": row.left_context,
                "full_input": row.input,
                "full_output": row.output,
            }
        )
    return records


def render_text(records: Iterable[Mapping[str, Any]]) -> str:
    return "".join(json.dumps(dict(r), ensure_ascii=False, sort_keys=True) + "\n" for r in records)


def parse_text(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.split("\n") if line]


# --- check ------------------------------------------------------------------


def check_records(
    records: Sequence[Mapping[str, Any]], manifest: Sequence[ManifestRow], normalizer: _Normalizer
) -> list[tuple[str, Any]]:
    """Return ``(subset, row_index)`` of every row that fails the eval/train separation checks."""
    failing: list[tuple[str, Any]] = []
    for i in range(max(len(records), len(manifest))):
        m = manifest[i] if i < len(manifest) else None
        r = records[i] if i < len(records) else None
        if r is None:
            failing.append((m.subset, m.row_index))
            continue
        ident = (r.get("subset"), r.get("row_index"))
        if (
            m is None
            or set(r) != set(TEXT_KEYS)
            or ident != (m.subset, m.row_index)
            or r.get("content_hash") != m.content_hash
            or not isinstance(r.get("full_input"), str)
            or not isinstance(r.get("full_output"), str)
        ):
            failing.append(ident)
            continue
        try:
            reading = normalizer.normalize(r["full_input"])
        except Exception:
            failing.append(ident)
            continue
        h = content_hash(reading.text, r["full_output"])
        row = Row(m.subset, r["full_input"], r["full_output"], r.get("left_context"))
        if h != m.content_hash or partition_of(h) != EVAL or is_train_row(row, normalizer):
            failing.append(ident)
    return failing
