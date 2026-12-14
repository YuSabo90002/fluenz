"""Baseline evaluation over the fixed M002 eval set (spec §9, INTENT SC2).

Usage (from the ``lattice_scorer`` directory)::

    uv run python eval.py [--config configs/eval.yaml] [--mode neural-free] --out-dir DIR [--mozc-dir data/mozc]
    uv run python eval.py --mode compare [--config configs/eval-compare.yaml] --out-dir DIR [--mozc-dir data/mozc]
    uv run python eval.py --mode full [--config configs/eval-full.yaml] --out-dir DIR [--mozc-dir data/mozc]
    uv run python -m lattice_scorer.evaluation ...   (same arguments)

``--mode compare`` (M003) is ``lattice_scorer.evaluation.compare``: the
neural-free, causal, and bidirectional rows in one table (``compare.json``,
``compare.md``); ``--mode full`` (M004) is ``lattice_scorer.evaluation.full``:
every spec §9 metric in ``full.json``/``full.md``; everything below
describes the neural-free mode, whose outputs are unchanged from M002.

Reads the regenerated eval-set text named by ``configs/evalset.yaml`` (via
``evalset_config`` in ``configs/eval.yaml``), checks it against the committed
manifest, and for every record: normalizes ``input``, builds the lattice with
the eval-set lattice settings (the length filter is not reapplied: partial
cuts may be shorter than its minimum), finds the gold paths of ``output``,
predicts, and scores. Writes ``eval.json`` and ``eval.md`` into DIR with
sentence accuracy top-1/top-N, CER, 区切り precision/recall/F1, and coverage
per subset x {full, partial} plus an ``all`` row (definitions:
``lattice_scorer.evaluation.metrics``). Outputs carry aggregate numbers and
settings only, no dataset text. Progress goes to stderr.

Neural-free mode (the only M002 mode) scores lattices with
``node_score = -beta * mozc_cost`` and ``edge_score = -alpha * conn_cost``,
beta = alpha one shared value fitted by ``lattice_scorer.evaluation.fit_scale``
and recorded in ``configs/eval.yaml`` and the report metadata. With
beta = alpha > 0 every ranking used here (Viterbi, N-best, best gold path) is
invariant to the shared scale, so rankings are computed with
``neural_free_scores(lattice, connection, 1.0, 1.0)``, whose float64 sums of
integer costs are exact and keep the E2 tie order exact. Marginals do depend
on the scale; they are not an M002 metric.

N2 (prediction never sees gold): ``predict`` takes only the full lattice and
its neural-free scores. Gold data (``GoldDag``, ``output``, the best gold
path) enters only ``score_prediction``, which scores the predictions and
builds the gold side of 区切り F1.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import multiprocessing
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from lattice_scorer.crf.reference import best_gold_path, nbest, path_boundaries
from lattice_scorer.crf.scores import LatticeScores, neural_free_scores
from lattice_scorer.data.stream import DATASET_REVISION, SUBSETS
from lattice_scorer.dict.fetch import MOZC_COMMIT
from lattice_scorer.dict.loader import (
    CONNECTION_FILE,
    DICTIONARY_FILES,
    ID_DEF_FILE,
    UNKNOWN_POS_LABEL,
    ConnectionMatrix,
    DictEntry,
    load_mozc,
)
from lattice_scorer.evalset.build import FULL, PARTIAL, TEXT_KEYS, EvalsetError, parse_text, read_manifest
from lattice_scorer.evalset.config import PROJECT_DIR, EvalsetConfig, load_evalset_config, resolve
from lattice_scorer.evalset.config import ConfigError as EvalsetConfigError
from lattice_scorer.evalset.partition import content_hash
from lattice_scorer.evaluation.metrics import CellTotals, RecordScore, format_percent, score_strings
from lattice_scorer.lattice.build import LatticeConfig, build_lattice
from lattice_scorer.lattice.gold import GoldDag, gold_paths
from lattice_scorer.lattice.node import Lattice
from lattice_scorer.normalize import load_normalizer
from lattice_scorer.segmenter import load_segmenter

DEFAULT_CONFIG = PROJECT_DIR / "configs" / "eval.yaml"
DEFAULT_COMPARE_CONFIG = PROJECT_DIR / "configs" / "eval-compare.yaml"
DEFAULT_FULL_CONFIG = PROJECT_DIR / "configs" / "eval-full.yaml"
DEFAULT_MOZC_DIR = PROJECT_DIR / "data" / "mozc"
SEGMENTER_FILE = "segmenter.def"
MODES: tuple[str, ...] = ("neural-free", "compare", "full")
ALL = "all"
INPUT_KINDS: tuple[str, str] = (FULL, PARTIAL)

TABLE_HEADER = (
    "| subset | input | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 | coverage |"
)
COLUMNS: tuple[str, ...] = (
    "top1",
    "topN",
    "cer",
    "boundary_precision",
    "boundary_recall",
    "boundary_f1",
    "coverage",
)
METADATA_KEYS: tuple[str, ...] = (
    "mode",
    "mozc_commit",
    "dataset_revision",
    "beta",
    "alpha",
    "top_n",
    "evalset_manifest_sha256",
    "runtime_seconds",
)
#: Table rows: (subset, input) in report order.
ROW_KEYS: tuple[tuple[str, str], ...] = tuple((s, k) for s in SUBSETS for k in INPUT_KINDS) + ((ALL, ALL),)


class ConfigError(ValueError):
    """A bad or missing key in configs/eval.yaml (the message names the key)."""


class EvalError(RuntimeError):
    """A problem that stops the evaluation (the message names the file or row); exit 1."""


class MissingInputError(EvalError):
    """A missing input file (the message names it); exit 2."""


# --- configuration ------------------------------------------------------------


@dataclass(frozen=True)
class FitConfig:
    dev_rows_per_subset: int
    seed: int
    buffer_size: int
    grid: tuple[float, ...]


@dataclass(frozen=True)
class EvalConfig:
    evalset_config: Path
    evalset: EvalsetConfig
    beta: float
    alpha: float
    top_n: int
    workers: int
    fit: FitConfig


def _get(mapping: Any, key: str, kind: type | tuple[type, ...], where: str = "") -> Any:
    if not isinstance(mapping, Mapping) or key not in mapping:
        raise ConfigError(f"missing config key {where}{key}")
    value = mapping[key]
    kinds = kind if isinstance(kind, tuple) else (kind,)
    if (isinstance(value, bool) and bool not in kinds) or not isinstance(value, kinds):
        raise ConfigError(f"config key {where}{key} must be {'/'.join(k.__name__ for k in kinds)}, got {value!r}")
    return value


def _positive_float(mapping: Any, key: str, where: str) -> float:
    value = float(_get(mapping, key, (int, float), where))
    if not math.isfinite(value) or value <= 0:
        raise ConfigError(f"config key {where}{key} must be a positive finite number, got {value!r}")
    return value


def load_eval_config(path: Path) -> EvalConfig:
    """Read and validate eval.yaml (and the evalset.yaml it names); raise ConfigError naming the bad key."""
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, Mapping):
        raise ConfigError("config must be a mapping")
    evalset_value = _get(raw, "evalset_config", str)
    evalset_path = resolve(evalset_value)
    if not evalset_path.is_file():
        raise ConfigError(f"config key evalset_config: file not found: {evalset_value}")
    try:
        evalset = load_evalset_config(evalset_path)
    except (EvalsetConfigError, yaml.YAMLError) as exc:
        raise ConfigError(f"config key evalset_config ({evalset_value}): {exc}") from exc
    scale = _get(raw, "scale", Mapping)
    beta = _positive_float(scale, "beta", "scale.")
    alpha = _positive_float(scale, "alpha", "scale.")
    if beta != alpha:
        raise ConfigError(f"config keys scale.beta and scale.alpha must be equal, got {beta!r} and {alpha!r}")
    top_n = _get(raw, "top_n", int)
    if top_n < 1:
        raise ConfigError(f"config key top_n must be positive, got {top_n!r}")
    workers = _get(raw, "workers", int)
    if workers < 0:
        raise ConfigError(f"config key workers must be non-negative (0 = all CPUs), got {workers!r}")
    fit = _get(raw, "fit", Mapping)
    dev_rows = _get(fit, "dev_rows_per_subset", int, "fit.")
    if dev_rows < 1:
        raise ConfigError("config key fit.dev_rows_per_subset must be positive")
    seed = _get(fit, "seed", int, "fit.")
    buffer_size = _get(fit, "buffer_size", int, "fit.")
    if buffer_size < 1:
        raise ConfigError("config key fit.buffer_size must be positive")
    grid_raw = _get(fit, "grid", list, "fit.")
    grid: list[float] = []
    for value in grid_raw:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ConfigError(f"config key fit.grid must list positive numbers, got {value!r}")
        grid.append(float(value))
    if not grid or any(a >= b for a, b in zip(grid, grid[1:])):
        raise ConfigError("config key fit.grid must be a non-empty, strictly increasing list")
    return EvalConfig(
        evalset_config=evalset_path,
        evalset=evalset,
        beta=beta,
        alpha=alpha,
        top_n=top_n,
        workers=workers,
        fit=FitConfig(dev_rows, seed, buffer_size, tuple(grid)),
    )


def missing_mozc_files(mozc_dir: Path) -> list[str]:
    names = [*DICTIONARY_FILES, CONNECTION_FILE, ID_DEF_FILE, SEGMENTER_FILE]
    return [name for name in names if not (Path(mozc_dir) / name).is_file()]


def rank_scores(lattice: Lattice, connection: ConnectionMatrix) -> LatticeScores:
    """Neural-free scores used for every ranking (beta = alpha = 1.0; rankings are scale-invariant)."""
    return neural_free_scores(lattice, connection, 1.0, 1.0)


# --- prediction (N2: lattice and scores only) ------------------------------------


@dataclass(frozen=True)
class Prediction:
    top1_path: tuple[int, ...]
    top1_surface: str
    top_n_surfaces: tuple[str, ...]


def path_surface(lattice: Lattice, path: Sequence[int]) -> str:
    return "".join(lattice.nodes[i].surface for i in path)


def _distinct_nbest(lattice: Lattice, scores: LatticeScores, n: int) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """The best path and the first ``n`` distinct surfaces in N-best order (E5).

    Requests ``n`` paths, then doubles the request until ``n`` distinct
    surfaces are found or the lattice runs out of paths.
    """
    k = n
    while True:
        paths = nbest(lattice, scores, k)
        if not paths:
            raise ValueError("lattice has no BOS->EOS path")
        surfaces: list[str] = []
        for path in paths:
            s = path_surface(lattice, path)
            if s not in surfaces:
                surfaces.append(s)
                if len(surfaces) == n:
                    return paths[0], tuple(surfaces)
        if len(paths) < k:
            return paths[0], tuple(surfaces)
        k *= 2


def top_n_surfaces(lattice: Lattice, scores: LatticeScores, n: int) -> tuple[str, ...]:
    """The first ``n`` distinct surfaces in N-best order (E5)."""
    return _distinct_nbest(lattice, scores, n)[1]


def predict(lattice: Lattice, scores: LatticeScores, top_n: int) -> Prediction:
    """Viterbi (N-best rank 1) and distinct-surface top-N over the full lattice; no gold input (N2)."""
    top1, surfaces = _distinct_nbest(lattice, scores, top_n)
    return Prediction(top1_path=top1, top1_surface=path_surface(lattice, top1), top_n_surfaces=surfaces)


# --- scoring (the only place gold data is used) ---------------------------------


def score_prediction(
    lattice: Lattice,
    scores: LatticeScores,
    prediction: Prediction,
    gold: GoldDag,
    output: str,
    is_boundary: Callable[[int, int], bool],
    *,
    gold_scores: LatticeScores | None = None,
) -> RecordScore:
    """Score a prediction against ``output``; the gold 区切り side is the best gold path's boundaries (E7).

    ``gold_scores`` ranks the gold paths (default ``scores``). Compare mode
    passes the neural-free scores there for every mode (M003 E6), so model
    scores reach only the prediction side.
    """
    gold_nodes = tuple(node for node, _ in best_gold_path(lattice, gold, scores if gold_scores is None else gold_scores))
    pred_boundaries = path_boundaries(lattice, prediction.top1_path, is_boundary)
    gold_boundaries = path_boundaries(lattice, gold_nodes, is_boundary)
    return score_strings(prediction.top1_surface, prediction.top_n_surfaces, output, pred_boundaries, gold_boundaries)


# --- per-record pipeline ----------------------------------------------------------


@dataclass(frozen=True)
class Resources:
    normalizer: Any
    entries: Mapping[str, Sequence[DictEntry]]
    connection: ConnectionMatrix
    lattice_config: LatticeConfig
    is_boundary: Callable[[int, int], bool]
    top_n: int


def _where(record: Mapping[str, Any]) -> str:
    return f"{record['subset']} row_index {record['row_index']}"


def record_lattice(record: Mapping[str, Any], res: Resources) -> Lattice:
    """The record's full lattice from its ``input`` alone (no gold data; N2)."""
    where = _where(record)
    try:
        reading = res.normalizer.normalize(record["input"])
    except Exception as exc:
        raise EvalError(f"{where}: normalizing the input failed: {exc}") from exc
    if len(reading.text) != record["cut_reading"]:
        raise EvalError(f"{where}: normalized input length {len(reading.text)} != cut_reading {record['cut_reading']}")
    return build_lattice(reading, record["input"], res.entries, res.lattice_config)


def record_gold(record: Mapping[str, Any], lattice: Lattice) -> GoldDag:
    """The gold paths of ``output`` in ``lattice``; used for scoring only."""
    gold = gold_paths(lattice, record["output"])
    if gold is None:
        raise EvalError(f"{_where(record)}: no gold path in the lattice")
    return gold


def score_neural_free(record: Mapping[str, Any], lattice: Lattice, gold: GoldDag, res: Resources) -> RecordScore:
    """The M002 neural-free prediction and its score."""
    scores = rank_scores(lattice, res.connection)
    prediction = predict(lattice, scores, res.top_n)
    return score_prediction(lattice, scores, prediction, gold, record["output"], res.is_boundary)


def evaluate_record(record: Mapping[str, Any], res: Resources) -> RecordScore:
    """Build the record's lattice and gold paths, predict, then score."""
    lattice = record_lattice(record, res)
    gold = record_gold(record, lattice)
    return score_neural_free(record, lattice, gold, res)


_WORKER: dict[str, Any] = {}


def _worker_eval(index: int) -> RecordScore:
    return evaluate_record(_WORKER["records"][index], _WORKER["resources"])


def evaluate_records(
    records: Sequence[Mapping[str, Any]],
    res: Resources,
    workers: int,
    progress: Callable[[int], None] = lambda done: None,
) -> list[RecordScore]:
    """Evaluate every record in order; ``workers > 1`` uses forked processes (results stay in record order)."""
    if workers <= 1 or len(records) < 2:
        out = []
        for i, record in enumerate(records):
            out.append(evaluate_record(record, res))
            progress(i + 1)
        return out
    _WORKER["records"] = records
    _WORKER["resources"] = res
    try:
        ctx = multiprocessing.get_context("fork")
        with ctx.Pool(workers) as pool:
            out = []
            for score in pool.imap(_worker_eval, range(len(records)), chunksize=4):
                out.append(score)
                progress(len(out))
            return out
    finally:
        _WORKER.clear()


# --- inputs -------------------------------------------------------------------------


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_inputs(cfg: EvalsetConfig) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """Records, meta.json, and the manifest sha256; EvalError names any missing or inconsistent file."""
    for label, path in (("manifest", cfg.manifest), ("meta", cfg.meta)):
        if not path.is_file():
            raise MissingInputError(f"eval-set {label} not found: {path}")
    if not cfg.text.is_file():
        raise MissingInputError(f"eval-set text not found: {cfg.text} (run `uv run python -m lattice_scorer.evalset regenerate`)")
    try:
        manifest = read_manifest(cfg.manifest)
    except (EvalsetError, ValueError) as exc:
        raise EvalError(f"{cfg.manifest}: {exc}") from exc
    try:
        meta = json.loads(cfg.meta.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise EvalError(f"{cfg.meta}: {exc}") from exc
    if not isinstance(meta, dict) or not isinstance(meta.get("per_subset"), dict):
        raise EvalError(f"{cfg.meta}: missing per_subset")
    if meta.get("dataset_revision") != DATASET_REVISION:
        raise EvalError(f"{cfg.meta}: dataset_revision {meta.get('dataset_revision')!r} != pinned {DATASET_REVISION}")
    if meta.get("mozc_commit") != MOZC_COMMIT:
        raise EvalError(f"{cfg.meta}: mozc_commit {meta.get('mozc_commit')!r} != pinned {MOZC_COMMIT}")
    try:
        records = parse_text(cfg.text.read_bytes().decode("utf-8"))
    except ValueError as exc:
        raise EvalError(f"{cfg.text}: {exc}") from exc
    if len(records) != len(manifest):
        raise EvalError(f"{cfg.text}: {len(records)} records but the manifest has {len(manifest)} rows")
    for i, (record, m) in enumerate(zip(records, manifest)):
        ident = (m.subset, m.row_index, m.content_hash, m.kind, m.cut_reading, m.cut_output)
        got = tuple(record.get(k) for k in ("subset", "row_index", "content_hash", "kind", "cut_reading", "cut_output"))
        if not isinstance(record, dict) or set(record) != set(TEXT_KEYS) or got != ident:
            raise EvalError(f"{cfg.text}: record {i + 1} does not match manifest row {m.subset} row_index {m.row_index}")
    return records, meta, _sha256(cfg.manifest)


# --- report -------------------------------------------------------------------------


def _coverage(meta: Mapping[str, Any], subsets: Sequence[str]) -> float | None:
    per = meta["per_subset"]
    covered = sum(int(per[s]["covered"]) for s in subsets if s in per)
    extracted = sum(int(per[s]["extracted"]) for s in subsets if s in per)
    return covered / extracted if extracted else None


def build_rows(
    records: Sequence[Mapping[str, Any]], scores: Sequence[RecordScore], meta: Mapping[str, Any]
) -> list[dict[str, Any]]:
    cells: dict[tuple[str, str], CellTotals] = {key: CellTotals() for key in ROW_KEYS}
    for record, score in zip(records, scores):
        cells[(record["subset"], record["kind"])].add(score)
    for key in ROW_KEYS[:-1]:
        cells[(ALL, ALL)].merge(cells[key])
    rows = []
    for subset, kind in ROW_KEYS:
        totals = cells[(subset, kind)]
        values: dict[str, float | None] = totals.metrics()
        cov_subsets = list(SUBSETS) if subset == ALL else [subset]
        values["coverage"] = _coverage(meta, cov_subsets) if totals.count else None
        rows.append(
            {
                "subset": subset,
                "input": kind,
                "count": totals.count,
                "cells": {c: format_percent(values[c]) for c in COLUMNS},
                "values": {c: values[c] for c in COLUMNS},
                "tallies": totals.tallies(),
            }
        )
    return rows


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Neural-free baseline evaluation", "", TABLE_HEADER, "|" + "---|" * 10]
    for row in report["rows"]:
        cells = [row["subset"], row["input"], str(row["count"]), *(row["cells"][c] for c in COLUMNS)]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    meta = report["metadata"]
    lines.extend(f"- {key}: {meta[key]}" for key in METADATA_KEYS)
    return "\n".join(lines) + "\n"


def render_json(report: Mapping[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2) + "\n"


def _resolve_workers(workers: int) -> int:
    return workers or os.cpu_count() or 1


def load_resources(
    cfg: EvalConfig, mozc_dir: Path, log: Callable[[str], None] = lambda msg: None
) -> Resources:
    """Normalizer, Mozc dictionary and connection matrix, lattice settings, and segmenter for ``cfg``."""
    es = cfg.evalset
    normalizer = load_normalizer(es.normalization_table)
    log(f"loading Mozc dictionary from {Path(mozc_dir).name}/ ...")
    mozc = load_mozc(mozc_dir, key_normalizer=normalizer.normalize_key)
    loaded_unk = mozc.pos_id(UNKNOWN_POS_LABEL)
    if loaded_unk != es.lattice.unk_pos_id:
        raise ConfigError(
            f"config key lattice.unk_pos_id is {es.lattice.unk_pos_id} but {ID_DEF_FILE} maps "
            f"{UNKNOWN_POS_LABEL!r} to {loaded_unk}"
        )
    segmenter = load_segmenter(Path(mozc_dir) / SEGMENTER_FILE, mozc.pos)
    return Resources(normalizer, mozc.entries, mozc.connection, es.lattice, segmenter.is_boundary, cfg.top_n)


def run(
    cfg: EvalConfig,
    out_dir: Path,
    mozc_dir: Path,
    mode: str = "neural-free",
    log: Callable[[str], None] = lambda msg: print(msg, file=sys.stderr, flush=True),
) -> dict[str, Any]:
    """Evaluate the fixed eval set and write eval.json and eval.md into ``out_dir``."""
    started = time.perf_counter()
    records, meta, manifest_sha = load_inputs(cfg.evalset)
    res = load_resources(cfg, mozc_dir, log)
    workers = _resolve_workers(cfg.workers)

    scores: list[RecordScore] = []
    for subset in SUBSETS:
        subset_records = [r for r in records if r["subset"] == subset]
        log(f"{subset}: scoring {len(subset_records)} records with {workers} worker(s) ...")

        def progress(done: int, subset: str = subset, total: int = len(subset_records)) -> None:
            if done % 500 == 0 or done == total:
                log(f"{subset}: {done}/{total} records scored")

        scores.extend(evaluate_records(subset_records, res, workers, progress))
    ordered = [r for s in SUBSETS for r in records if r["subset"] == s]
    rows = build_rows(ordered, scores, meta)
    metadata = {
        "mode": mode,
        "mozc_commit": MOZC_COMMIT,
        "dataset_revision": DATASET_REVISION,
        "beta": cfg.beta,
        "alpha": cfg.alpha,
        "top_n": cfg.top_n,
        "evalset_manifest_sha256": manifest_sha,
        "runtime_seconds": round(time.perf_counter() - started, 2),
    }
    report = {"rows": rows, "metadata": metadata}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "eval.json").write_text(render_json(report), encoding="utf-8")
    (out_dir / "eval.md").write_text(render_markdown(report), encoding="utf-8")
    log(f"wrote eval.json and eval.md to {out_dir} in {metadata['runtime_seconds']} s")
    return report


# --- CLI ------------------------------------------------------------------------------


def _error(msg: str) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return 2


def load_config_or_error(path: Path) -> EvalConfig | int:
    """Shared CLI config loading: exit code 2 with ``error: ...`` on a missing file or bad key."""
    if not Path(path).is_file():
        return _error(f"config file not found: {path}")
    try:
        cfg = load_eval_config(path)
    except (ConfigError, yaml.YAMLError) as exc:
        return _error(f"{path}: {exc}")
    if not cfg.evalset.normalization_table.is_file():
        return _error(f"normalization table not found: {cfg.evalset.normalization_table}")
    return cfg


def check_mozc_or_error(mozc_dir: Path) -> int:
    missing = missing_mozc_files(mozc_dir)
    if missing:
        return _error(
            f"Mozc files missing in {mozc_dir}: {', '.join(missing)} (run `uv run python -m lattice_scorer.dict.fetch`)"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="eval.py",
        description="Evaluate the fixed eval set: top-1/top-N, CER, 区切り F1, coverage per subset and input kind.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="default: configs/eval.yaml (configs/eval-compare.yaml with --mode compare, configs/eval-full.yaml with --mode full)",
    )
    parser.add_argument("--mode", default="neural-free", help=f"scoring mode: {' or '.join(MODES)}")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for eval.json/eval.md (compare.json/compare.md, full.json/full.md)")
    parser.add_argument("--mozc-dir", type=Path, default=DEFAULT_MOZC_DIR, help="default: data/mozc")
    args = parser.parse_args(argv)

    if args.mode not in MODES:
        return _error(f"unknown --mode {args.mode!r}; accepted: {', '.join(MODES)}")
    if args.mode == "compare":
        from lattice_scorer.evaluation import compare

        return compare.main_compare(args.config or DEFAULT_COMPARE_CONFIG, args.out_dir, args.mozc_dir)
    if args.mode == "full":
        from lattice_scorer.evaluation import full

        return full.main_full(args.config or DEFAULT_FULL_CONFIG, args.out_dir, args.mozc_dir)
    if args.config is None:
        args.config = DEFAULT_CONFIG
    cfg = load_config_or_error(args.config)
    if isinstance(cfg, int):
        return cfg
    code = check_mozc_or_error(args.mozc_dir)
    if code:
        return code
    try:
        run(cfg, args.out_dir, args.mozc_dir, args.mode)
    except ConfigError as exc:
        return _error(f"{args.config}: {exc}")
    except MissingInputError as exc:
        return _error(str(exc))
    except EvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
