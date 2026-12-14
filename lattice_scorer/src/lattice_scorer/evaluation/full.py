"""Full-metrics mode: spec §9 metrics for neural-free and every configured model (M004 SC1).

Usage (from the ``lattice_scorer`` directory)::

    uv run python eval.py --mode full [--config configs/eval-full.yaml] --out-dir DIR [--mozc-dir data/mozc]

Writes ``full.json`` and ``full.md`` into DIR, separate from ``eval.md``
(M002) and ``compare.md`` (M003), whose constants and code paths stay
unchanged. Aggregates and settings only, no dataset text.

The config names the frozen ``configs/eval.yaml`` (eval set, beta = alpha,
top_n), an ordered mapping of model labels (``[a-z0-9-]+``, not
``neural-free``) to ``checkpoint.pt`` files, the inference device, the batch
size, the worker count, and the latency settings (``warmup``, ``repeats``).

Per record and mode (``neural-free`` first, then the models in config order):

- Prediction (N2: lattice, model scores, left context, reading only):
  Viterbi and distinct top-N through ``evaluation.predict``; the first
  segment of the Viterbi path (``crf.firstseg.first_segment``) and its
  confidence ``first_segment_probability`` under the mode's scores. The
  neural-free ranking uses ``rank_scores`` (scale 1.0, exactly as M002); its
  confidence uses ``neural_free_scores(lattice, connection, beta, alpha)``
  with the fitted ``beta = alpha`` of ``configs/eval.yaml`` (0.0009; E7),
  recorded as ``confidence_scale``.
- Scoring (the only place gold enters): the M002/M003 metrics through
  ``score_prediction(..., gold_scores=<neural-free scores>)`` (M003 E6), the
  gold first segment ``gold_first_segment`` of the neural-free-best gold
  path (E4), and correctness = end and surface both equal.

Tables (each cell is ``(subset, input)`` of ``ROW_KEYS``, plus ``all``):

- main: top-1, top-N, CER, 区切り P/R/F1, coverage (as M002), and ECE;
- calibration (E6): ``RELIABILITY_BINS`` bins ``[0.0, 0.1)`` .. ``[0.9, 1.0]``
  (1.0 in the last bin) with count, accuracy, mean confidence; ECE =
  Σ_b (n_b / N)·|acc_b − conf_b|;
- θ detach (E6): for θ in ``THETAS`` a row is detached when its confidence
  is ≥ θ; detached count, detached share of the cell, and the share of the
  detached rows whose first segment is wrong;
- left context (E9): ``has_context`` / ``no_context`` (the row's own
  ``left_context`` non-empty or not) and ``has_context_forced_empty`` (the
  has-context rows re-scored with ``left_context = ""``; neural-free is
  context-free, so its values are those of ``has_context``);
- boundary drop: ``single_gold`` / ``multi_gold`` (the row's output has one
  or several gold paths in the lattice) with 区切り P/R/F1, and
  ``shifted_boundary``: the count of rows whose top-1 surface is exact but
  whose predicted boundaries differ from the gold side;
- latency: ``evaluation.latency`` p50/p95 of each model's timing ONNX on one
  onnxruntime CPU thread at reading length 10/20/40 (neural-free has none).

Empty bins, cells and θ rows are ``null`` in JSON and ``n/a`` in Markdown
(E5). Lattice packing and scoring run in ``spawn`` workers (``workers > 1``),
inference in the parent; results do not depend on ``workers`` or
``batch_size`` (up to batched-inference floating point).
"""

from __future__ import annotations

import json
import multiprocessing
import re
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

from lattice_scorer.crf.firstseg import first_segment, first_segment_probability, gold_first_segment
from lattice_scorer.crf.packed import PackedLattice
from lattice_scorer.crf.reference import _state_graph, best_gold_path, path_boundaries
from lattice_scorer.crf.scores import LatticeScores, neural_free_scores
from lattice_scorer.data.stream import DATASET_REVISION, SUBSETS
from lattice_scorer.device import configure_rocm_env, resolve_device
from lattice_scorer.dict.fetch import MOZC_COMMIT
from lattice_scorer.evalset.config import PROJECT_DIR, resolve
from lattice_scorer.evaluation import (
    ALL,
    DEFAULT_FULL_CONFIG,
    COLUMNS,
    ROW_KEYS,
    ConfigError,
    EvalConfig,
    EvalError,
    MissingInputError,
    Prediction,
    Resources,
    _error,
    _resolve_workers,
    build_rows,
    check_mozc_or_error,
    load_eval_config,
    load_inputs,
    load_resources,
    predict,
    rank_scores,
    record_gold,
    record_lattice,
    score_prediction,
)
from lattice_scorer.evaluation.compare import (
    DEVICES,
    START_METHOD,
    ScoreArrays,
    _init_worker,
    _pack_task,
    _worker_resources,
    infer,
    model_item,
    pack_record,
    scores_from_arrays,
)
from lattice_scorer.evaluation.latency import INTRA_OP_NUM_THREADS, LATENCY_KEYS, LatencyError, measure_latency, pick_cases
from lattice_scorer.evaluation.metrics import CellTotals, RecordScore, format_percent
from lattice_scorer.lattice.gold import GoldDag
from lattice_scorer.lattice.node import Lattice

FULL_MODE = "full"
NEURAL_FREE = "neural-free"
RELIABILITY_BINS = 10
THETAS: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
CONTEXT_GROUPS: tuple[str, ...] = ("has_context", "no_context", "has_context_forced_empty")
BOUNDARY_GROUPS: tuple[str, ...] = ("single_gold", "multi_gold")
SHIFTED_GROUP = "shifted_boundary"
#: Rankings stay at the M002 scale (1.0); only confidences use the fitted beta = alpha (E7).
RANKING_SCALE = 1.0

ROW_VALUE_KEYS: tuple[str, ...] = (*COLUMNS, "ece")
CONTEXT_VALUE_KEYS: tuple[str, ...] = (*(c for c in COLUMNS if c != "coverage"), "ece")
BOUNDARY_VALUE_KEYS: tuple[str, ...] = ("boundary_precision", "boundary_recall", "boundary_f1")

FULL_TABLE_HEADER = (
    "| mode | subset | input | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 "
    "| coverage | ece |"
)
CALIBRATION_TABLE_HEADER = "| mode | subset | input | bin | count | accuracy | confidence |"
THETA_TABLE_HEADER = "| mode | subset | input | theta | detached | detached_rate | error_rate |"
CONTEXT_TABLE_HEADER = (
    "| mode | group | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 | ece |"
)
BOUNDARY_TABLE_HEADER = "| mode | group | count | boundary_precision | boundary_recall | boundary_f1 |"
LATENCY_TABLE_HEADER = (
    "| mode | target_length | reading_length | num_nodes | p50_ms | p95_ms | parity_max_abs_diff | warmup | repeats "
    "| intra_op_num_threads |"
)
FULL_METADATA_KEYS: tuple[str, ...] = (
    "mode",
    "mozc_commit",
    "dataset_revision",
    "beta",
    "alpha",
    "confidence_scale",
    "ranking_scale",
    "top_n",
    "evalset_manifest_sha256",
    "reliability_bins",
    "thetas",
    "models",
    "device",
    "onnxruntime_version",
    "latency_threads",
    "runtime_seconds",
)
FULL_CONFIG_KEYS: tuple[str, ...] = ("eval_config", "models", "device", "batch_size", "workers", "latency")
LATENCY_CONFIG_KEYS: tuple[str, ...] = ("warmup", "repeats")
LABEL_RE = re.compile(r"[a-z0-9-]+")


# --- configuration ------------------------------------------------------------


@dataclass(frozen=True)
class FullConfig:
    eval_config_path: Path
    eval: EvalConfig
    models: dict[str, Path]  # config order
    device: str
    batch_size: int
    workers: int
    warmup: int
    repeats: int


def _int(raw: Mapping[str, Any], key: str, minimum: int, where: str = "") -> int:
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"config key {where}{key} must be an integer >= {minimum}, got {value!r}")
    return value


def _strict_keys(raw: Mapping[str, Any], keys: Sequence[str], where: str = "") -> None:
    for key in raw:
        if key not in keys:
            raise ConfigError(f"unknown config key {where}{key}")
    for key in keys:
        if key not in raw:
            raise ConfigError(f"missing config key {where}{key}")


def load_full_config(path: Path) -> FullConfig:
    """Read and validate an eval-full config; ``ConfigError`` names the bad key (exit 2)."""
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, Mapping):
        raise ConfigError("config must be a mapping")
    _strict_keys(raw, FULL_CONFIG_KEYS)
    if not isinstance(raw["eval_config"], str):
        raise ConfigError(f"config key eval_config must be a path, got {raw['eval_config']!r}")
    eval_path = resolve(raw["eval_config"])
    if not eval_path.is_file():
        raise ConfigError(f"config key eval_config: file not found: {raw['eval_config']}")
    try:
        cfg = load_eval_config(eval_path)
    except (ConfigError, yaml.YAMLError) as exc:
        raise ConfigError(f"config key eval_config ({raw['eval_config']}): {exc}") from exc
    if not cfg.evalset.normalization_table.is_file():
        raise ConfigError(f"config key eval_config: normalization table not found: {cfg.evalset.normalization_table}")
    models = raw["models"]
    if not isinstance(models, Mapping) or not models:
        raise ConfigError(f"config key models must be a non-empty mapping of label to checkpoint, got {models!r}")
    paths: dict[str, Path] = {}
    for label, value in models.items():
        if not isinstance(label, str) or not LABEL_RE.fullmatch(label) or label == NEURAL_FREE:
            raise ConfigError(f"config key models: bad label {label!r} (use [a-z0-9-]+, not {NEURAL_FREE})")
        if not isinstance(value, str):
            raise ConfigError(f"config key models.{label} must be a checkpoint path, got {value!r}")
        paths[label] = resolve(value)
    device = raw["device"]
    if device not in DEVICES:
        raise ConfigError(f"config key device must be one of {', '.join(DEVICES)}, got {device!r}")
    latency = raw["latency"]
    if not isinstance(latency, Mapping):
        raise ConfigError(f"config key latency must be a mapping, got {latency!r}")
    _strict_keys(latency, LATENCY_CONFIG_KEYS, "latency.")
    return FullConfig(
        eval_config_path=eval_path,
        eval=cfg,
        models=paths,
        device=device,
        batch_size=_int(raw, "batch_size", 1),
        workers=_int(raw, "workers", 0),
        warmup=_int(latency, "warmup", 0, "latency."),
        repeats=_int(latency, "repeats", 1, "latency."),
    )


# --- prediction side (N2: lattice, scores, left context, reading only) --------------


@dataclass(frozen=True)
class ModePrediction:
    prediction: Prediction
    first_segment: tuple[int, str]
    confidence: float


def predict_mode(
    lattice: Lattice, ranking: LatticeScores, confidence_scores: LatticeScores, res: Resources
) -> ModePrediction:
    """Viterbi + top-N under ``ranking``; first segment of the Viterbi path and its probability under ``confidence_scores``."""
    prediction = predict(lattice, ranking, res.top_n)
    end, surface = first_segment(lattice, prediction.top1_path, res.is_boundary)
    confidence = first_segment_probability(lattice, confidence_scores, res.is_boundary, end, surface)
    return ModePrediction(prediction, (end, surface), confidence)


def predict_neural_free(lattice: Lattice, res: Resources, scale: float) -> ModePrediction:
    """M002 ranking at scale 1.0; confidence at the fitted beta = alpha = ``scale`` (E7)."""
    return predict_mode(
        lattice, rank_scores(lattice, res.connection), neural_free_scores(lattice, res.connection, scale, scale), res
    )


def predict_model(lattice: Lattice, scores: LatticeScores, res: Resources) -> ModePrediction:
    return predict_mode(lattice, scores, scores, res)


# --- scoring (gold data enters only here) ----------------------------------------


@dataclass(frozen=True)
class ModeResult:
    score: RecordScore
    confidence: float
    correct: bool
    shifted: bool


@dataclass(frozen=True)
class FullRecord:
    modes: tuple[ModeResult, ...]  # neural-free, then the models
    forced: tuple[ModeResult, ...] | None  # models only, has-context rows only
    multi_gold: bool


def gold_path_count(gold: GoldDag, cap: int = 2) -> int:
    """Number of gold paths, capped at ``cap`` (DP over the state graph; no enumeration)."""
    order, preds, sources, sinks = _state_graph(gold)
    count: dict[Any, int] = {}
    for s in order:
        count[s] = 1 if s in sources else min(cap, sum(count[u] for u in preds.get(s, ())))
    return min(cap, sum(count[t] for t in sinks))


def score_mode(
    lattice: Lattice,
    mp: ModePrediction,
    gold: GoldDag,
    output: str,
    gold_side: LatticeScores,
    gold_first: tuple[int, str],
    gold_boundaries: tuple[int, ...],
    res: Resources,
) -> ModeResult:
    score = score_prediction(lattice, gold_side, mp.prediction, gold, output, res.is_boundary, gold_scores=gold_side)
    pred_boundaries = path_boundaries(lattice, mp.prediction.top1_path, res.is_boundary)
    shifted = score.top1 and tuple(pred_boundaries) != tuple(gold_boundaries)
    return ModeResult(score, mp.confidence, mp.first_segment == gold_first, shifted)


def score_full_record(
    record: Mapping[str, Any],
    arrays: Sequence[ScoreArrays],
    forced_arrays: Sequence[ScoreArrays] | None,
    scale: float,
    res: Resources,
) -> FullRecord:
    """Predict every mode (no gold), then score against the record's output (E4, M003 E6)."""
    lattice = record_lattice(record, res)
    predictions = [predict_neural_free(lattice, res, scale)]
    predictions.extend(predict_model(lattice, scores_from_arrays(lattice, n, e), res) for n, e in arrays)
    forced_predictions = (
        None
        if forced_arrays is None
        else [predict_model(lattice, scores_from_arrays(lattice, n, e), res) for n, e in forced_arrays]
    )
    # Gold enters only below this line.
    gold = record_gold(record, lattice)
    gold_side = rank_scores(lattice, res.connection)
    gold_first = gold_first_segment(lattice, gold, gold_side, res.is_boundary)
    gold_nodes = tuple(node for node, _ in best_gold_path(lattice, gold, gold_side))
    gold_boundaries = tuple(path_boundaries(lattice, gold_nodes, res.is_boundary))
    output = record["output"]

    def score(mp: ModePrediction) -> ModeResult:
        return score_mode(lattice, mp, gold, output, gold_side, gold_first, gold_boundaries, res)

    return FullRecord(
        modes=tuple(score(mp) for mp in predictions),
        forced=None if forced_predictions is None else tuple(score(mp) for mp in forced_predictions),
        multi_gold=gold_path_count(gold) > 1,
    )


def has_context(record: Mapping[str, Any]) -> bool:
    return bool(record.get("left_context"))


# --- workers (spawn) ----------------------------------------------------------------


def _score_task(task: tuple[Mapping[str, Any], Sequence[ScoreArrays], Sequence[ScoreArrays] | None, float]) -> FullRecord:
    record, arrays, forced, scale = task
    return score_full_record(record, arrays, forced, scale, _worker_resources())


class _Runner:
    """Maps packing and scoring in order: in-process, or over one ``spawn`` pool (compare's worker setup)."""

    def __init__(self, workers: int, eval_config: Path, mozc_dir: Path, cfg: EvalConfig, log: Callable[[str], None]) -> None:
        self.workers = workers
        self.eval_config = eval_config
        self.mozc_dir = mozc_dir
        self.cfg = cfg
        self.log = log
        self.pool: Any = None
        self.res: Resources | None = None

    def __enter__(self) -> _Runner:
        if self.workers > 1:
            ctx = multiprocessing.get_context(START_METHOD)
            self.pool = ctx.Pool(self.workers, initializer=_init_worker, initargs=(self.eval_config, self.mozc_dir))
        else:
            self.res = load_resources(self.cfg, self.mozc_dir, self.log)
        return self

    def __exit__(self, *exc: object) -> None:
        if self.pool is not None:
            if exc[0] is None:
                self.pool.close()
            else:
                self.pool.terminate()
            self.pool.join()

    def map(self, kind: str, tasks: Sequence[Any], label: str) -> list[Any]:
        total = len(tasks)
        out: list[Any] = []

        def progress() -> None:
            if len(out) % 500 == 0 or len(out) == total:
                self.log(f"{label}: {len(out)}/{total} records")

        if self.pool is None:
            assert self.res is not None
            for task in tasks:
                if kind == "pack":
                    out.append(pack_record(task, self.res))
                else:
                    record, arrays, forced, scale = task
                    out.append(score_full_record(record, arrays, forced, scale, self.res))
                progress()
            return out
        fn = _pack_task if kind == "pack" else _score_task
        for result in self.pool.imap(fn, tasks, chunksize=4):
            out.append(result)
            progress()
        return out


# --- aggregation ----------------------------------------------------------------------


def _bin_index(confidence: float) -> int:
    """E6: bin b holds ``[b/10, (b+1)/10)``; 1.0 goes to the last bin."""
    return sum(1 for b in range(1, RELIABILITY_BINS) if confidence >= b / RELIABILITY_BINS)


def _clamp(confidence: float) -> float:
    return min(1.0, max(0.0, float(confidence)))


def calibration(confidences: Sequence[float], correct: Sequence[bool]) -> tuple[list[dict[str, Any]], float | None]:
    """The reliability bins and ECE of one cell (E6); empty bins and cells give ``None`` (E5)."""
    counts = [0] * RELIABILITY_BINS
    hits = [0] * RELIABILITY_BINS
    sums = [0.0] * RELIABILITY_BINS
    for c, ok in zip(confidences, correct):
        c = _clamp(c)
        b = _bin_index(c)
        counts[b] += 1
        hits[b] += bool(ok)
        sums[b] += c
    total = sum(counts)
    bins = []
    ece = 0.0
    for b in range(RELIABILITY_BINS):
        n = counts[b]
        acc = hits[b] / n if n else None
        conf = sums[b] / n if n else None
        if n:
            ece += (n / total) * abs(acc - conf)  # type: ignore[operator]
        bins.append(
            {"lo": b / RELIABILITY_BINS, "hi": (b + 1) / RELIABILITY_BINS, "count": n, "accuracy": acc, "confidence": conf}
        )
    return bins, (ece if total else None)


def theta_rows(confidences: Sequence[float], correct: Sequence[bool]) -> list[dict[str, Any]]:
    """Per θ: detached count (confidence ≥ θ), detached share of the cell, wrong share of the detached (E6, E5)."""
    total = len(confidences)
    out = []
    for theta in THETAS:
        detached = [ok for c, ok in zip(confidences, correct) if _clamp(c) >= theta]
        wrong = sum(1 for ok in detached if not ok)
        out.append(
            {
                "theta": theta,
                "detached": len(detached),
                "detached_rate": len(detached) / total if total else None,
                "error_rate": wrong / len(detached) if detached else None,
            }
        )
    return out


def _cell_values(results: Sequence[ModeResult], keys: Sequence[str]) -> dict[str, float | None]:
    totals = CellTotals()
    for r in results:
        totals.add(r.score)
    metrics = totals.metrics()
    _, ece = calibration([r.confidence for r in results], [r.correct for r in results])
    values: dict[str, float | None] = {**metrics, "ece": ece}
    return {k: values[k] for k in keys}


def _cell_members(records: Sequence[Mapping[str, Any]], subset: str, kind: str) -> list[int]:
    if subset == ALL:
        return list(range(len(records)))
    return [i for i, r in enumerate(records) if r["subset"] == subset and r["kind"] == kind]


def aggregate(
    modes: Sequence[str],
    records: Sequence[Mapping[str, Any]],
    results: Sequence[FullRecord],
    meta: Mapping[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """``rows``, ``calibration``, ``theta``, ``context``, ``boundary`` of ``full.json``."""
    rows: list[dict[str, Any]] = []
    calib: list[dict[str, Any]] = []
    theta: list[dict[str, Any]] = []
    context: list[dict[str, Any]] = []
    boundary: list[dict[str, Any]] = []
    cells = {key: _cell_members(records, *key) for key in ROW_KEYS}
    has = [i for i, r in enumerate(records) if has_context(r)]
    no = [i for i, r in enumerate(records) if not has_context(r)]
    for k, mode in enumerate(modes):
        per = [res.modes[k] for res in results]
        base_rows = build_rows(records, [r.score for r in per], meta)
        for (subset, kind), base in zip(ROW_KEYS, base_rows):
            members = [per[i] for i in cells[(subset, kind)]]
            conf = [r.confidence for r in members]
            ok = [r.correct for r in members]
            bins, ece = calibration(conf, ok)
            values = {c: base["values"][c] for c in COLUMNS}
            values["ece"] = ece
            rows.append({"mode": mode, "subset": subset, "input": kind, "count": base["count"], "values": values})
            calib.append({"mode": mode, "subset": subset, "input": kind, "bins": bins, "ece": ece})
            for t in theta_rows(conf, ok):
                theta.append({"mode": mode, "subset": subset, "input": kind, **t})
        if k == 0:
            forced = [per[i] for i in has]  # neural-free is context-free (E9)
        else:
            forced = []
            for i in has:
                f = results[i].forced
                if f is None:
                    raise EvalError(f"record {i}: missing forced-empty context result")
                forced.append(f[k - 1])
        for group, members in (("has_context", [per[i] for i in has]), ("no_context", [per[i] for i in no]),
                               ("has_context_forced_empty", forced)):
            context.append({"mode": mode, "group": group, "count": len(members),
                            "values": _cell_values(members, CONTEXT_VALUE_KEYS)})
        for group, multi in (("single_gold", False), ("multi_gold", True)):
            members = [per[i] for i, res in enumerate(results) if res.multi_gold == multi]
            boundary.append({"mode": mode, "group": group, "count": len(members),
                             "values": _cell_values(members, BOUNDARY_VALUE_KEYS)})
        boundary.append({"mode": mode, "group": SHIFTED_GROUP, "count": sum(1 for r in per if r.shifted)})
    return {"rows": rows, "calibration": calib, "theta": theta, "context": context, "boundary": boundary}


# --- report ------------------------------------------------------------------------


def _pct(value: float | None) -> str:
    return format_percent(value)


def _num(value: Any, fmt: str = "{:.3f}") -> str:
    return "n/a" if value is None else fmt.format(value)


def _sep(header: str) -> str:
    return "|" + "---|" * (header.count("|") - 1)


def render_markdown(report: Mapping[str, Any]) -> str:
    meta = report["metadata"]
    lines = [
        "# Full-metrics evaluation",
        "",
        f"Neural-free confidence uses beta = alpha = confidence_scale ({meta['confidence_scale']}); "
        f"neural-free rankings use {meta['ranking_scale']} as in M002 (E7). "
        "Bins [0.0, 0.1) .. [0.9, 1.0] (1.0 in the last bin); a row is detached when its confidence >= theta.",
        "",
        "## Metrics",
        "",
        FULL_TABLE_HEADER,
        _sep(FULL_TABLE_HEADER),
    ]
    for row in report["rows"]:
        v = row["values"]
        cells = [row["mode"], row["subset"], row["input"], str(row["count"]), *(_pct(v[c]) for c in ROW_VALUE_KEYS)]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Calibration", "", CALIBRATION_TABLE_HEADER, _sep(CALIBRATION_TABLE_HEADER)]
    for cell in report["calibration"]:
        for b in cell["bins"]:
            close = "]" if b["hi"] >= 1.0 else ")"
            label = f"[{b['lo']:.1f}, {b['hi']:.1f}{close}"
            cells = [cell["mode"], cell["subset"], cell["input"], label, str(b["count"]),
                     _pct(b["accuracy"]), _pct(b["confidence"])]
            lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Detach by theta", "", THETA_TABLE_HEADER, _sep(THETA_TABLE_HEADER)]
    for t in report["theta"]:
        cells = [t["mode"], t["subset"], t["input"], f"{t['theta']:g}", str(t["detached"]),
                 _pct(t["detached_rate"]), _pct(t["error_rate"])]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Left context", "", CONTEXT_TABLE_HEADER, _sep(CONTEXT_TABLE_HEADER)]
    for c in report["context"]:
        cells = [c["mode"], c["group"], str(c["count"]), *(_pct(c["values"][k]) for k in CONTEXT_VALUE_KEYS)]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Boundary drop", "", BOUNDARY_TABLE_HEADER, _sep(BOUNDARY_TABLE_HEADER)]
    for b in report["boundary"]:
        values = b.get("values") or {}
        cells = [b["mode"], b["group"], str(b["count"]), *(_pct(values.get(k)) for k in BOUNDARY_VALUE_KEYS)]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Latency", "", LATENCY_TABLE_HEADER, _sep(LATENCY_TABLE_HEADER)]
    for r in report["latency"]:
        cells = [r["mode"], str(r["target_length"]), str(r["reading_length"]), str(r["num_nodes"]),
                 _num(r["p50_ms"]), _num(r["p95_ms"]), _num(r["parity_max_abs_diff"], "{:.3e}"),
                 str(r["warmup"]), str(r["repeats"]), str(r["intra_op_num_threads"])]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "## Metadata", ""]
    for key in FULL_METADATA_KEYS:
        value = meta[key]
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False, sort_keys=False)
        lines.append(f"- {key}: {value}")
    return "\n".join(lines) + "\n"


def render_json(report: Mapping[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2) + "\n"


# --- run ---------------------------------------------------------------------------


def _display_path(path: Path) -> str:
    """A checkpoint path without absolute prefixes: relative to lattice_scorer/, else its last two parts."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return "/".join(path.parts[-2:])


def model_metadata(label: str, path: Path, loaded: Any) -> dict[str, Any]:
    mc = loaded.model_config
    return {
        "checkpoint": _display_path(path),
        "step": loaded.step,
        "alpha": float(loaded.model.alpha.detach().float().cpu()),
        "ctx_max_len": mc.ctx_max_len,
        "direction": mc.direction,
        "h_last": bool(mc.h_last),
        "num_parameters": sum(p.numel() for p in loaded.model.parameters()),
    }


def _forced_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [{**r, "left_context": ""} for r in records]


def run_full(
    fcfg: FullConfig,
    out_dir: Path,
    mozc_dir: Path,
    device: torch.device,
    log: Callable[[str], None] = lambda msg: print(msg, file=sys.stderr, flush=True),
) -> dict[str, Any]:
    """Evaluate neural-free and every model and write full.json and full.md into ``out_dir``."""
    import onnxruntime

    from lattice_scorer.training import load_checkpoint_model

    started = time.perf_counter()
    cfg = fcfg.eval
    scale = cfg.beta
    records, meta, manifest_sha = load_inputs(cfg.evalset)
    order = [i for s in SUBSETS for i, r in enumerate(records) if r["subset"] == s]
    ordered = [records[i] for i in order]
    labels = list(fcfg.models)
    models = {label: load_checkpoint_model(fcfg.models[label], device) for label in labels}
    modes = [NEURAL_FREE, *labels]
    has = [i for i, r in enumerate(ordered) if has_context(r)]
    workers = _resolve_workers(fcfg.workers)
    out_dir = Path(out_dir)
    with _Runner(workers, fcfg.eval_config_path, Path(mozc_dir), cfg, log) as runner:
        log(f"packing {len(ordered)} lattices with {workers} worker(s) ...")
        packed: list[tuple[str, PackedLattice]] = runner.map("pack", ordered, "packed")
        main_arrays: list[list[ScoreArrays]] = []
        forced_arrays: list[list[ScoreArrays]] = []
        forced_records = _forced_records([ordered[i] for i in has])
        forced_packed = [packed[i] for i in has]
        for label in labels:
            log(f"{label}: inference on {device} (batch {fcfg.batch_size}) ...")
            t0 = time.perf_counter()
            main_arrays.append(infer(models[label], ordered, packed, device, fcfg.batch_size))
            forced_arrays.append(infer(models[label], forced_records, forced_packed, device, fcfg.batch_size))
            log(f"{label}: inference done in {time.perf_counter() - t0:.1f} s")

        # Latency: items in manifest order, left context cut to each model's ctx_max_len, packed without gold.
        position = {orig: k for k, orig in enumerate(order)}
        latency_rows: list[dict[str, Any]] = []
        for label in labels:
            loaded = models[label]
            ctx = loaded.model_config.ctx_max_len
            items = []
            for i, record in enumerate(records):
                reading, p = packed[position[i]]
                items.append(model_item(record, reading, p, ctx))
            cases = pick_cases(items)
            log(f"{label}: onnxruntime latency at {[c.target_length for c in cases]} ...")
            for row in measure_latency(loaded, cases, fcfg.warmup, fcfg.repeats, out_dir / "timing-onnx" / label):
                latency_rows.append({"mode": label, **{k: row[k] for k in LATENCY_KEYS}})
        del packed, forced_packed

        forced_at = {i: k for k, i in enumerate(has)}
        tasks = []
        for i, record in enumerate(ordered):
            arrays = tuple(a[i] for a in main_arrays)
            forced = tuple(a[forced_at[i]] for a in forced_arrays) if i in forced_at else None
            tasks.append((record, arrays, forced, scale))
        del main_arrays, forced_arrays
        log(f"scoring {len(ordered)} records x {len(modes)} modes with {workers} worker(s) ...")
        results: list[FullRecord] = runner.map("score", tasks, "scored")
    tables = aggregate(modes, ordered, results, meta)
    metadata: dict[str, Any] = {
        "mode": FULL_MODE,
        "mozc_commit": MOZC_COMMIT,
        "dataset_revision": DATASET_REVISION,
        "beta": cfg.beta,
        "alpha": cfg.alpha,
        "confidence_scale": scale,
        "ranking_scale": RANKING_SCALE,
        "top_n": cfg.top_n,
        "evalset_manifest_sha256": manifest_sha,
        "reliability_bins": RELIABILITY_BINS,
        "thetas": list(THETAS),
        "models": {label: model_metadata(label, fcfg.models[label], models[label]) for label in labels},
        "device": str(device),
        "onnxruntime_version": onnxruntime.__version__,
        "latency_threads": INTRA_OP_NUM_THREADS,
        "runtime_seconds": round(time.perf_counter() - started, 2),
    }
    report = {"metadata": {k: metadata[k] for k in FULL_METADATA_KEYS}, **tables, "latency": latency_rows}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "full.json").write_text(render_json(report), encoding="utf-8")
    (out_dir / "full.md").write_text(render_markdown(report), encoding="utf-8")
    log(f"wrote full.json and full.md to {out_dir} in {metadata['runtime_seconds']} s")
    return report


def main_full(config: Path, out_dir: Path, mozc_dir: Path) -> int:
    """``eval.py --mode full``: exit 0 on success, 2 for bad/missing inputs, 1 for run errors (incl. ``LatencyError``)."""
    if not Path(config).is_file():
        return _error(f"config file not found: {config}")
    try:
        fcfg = load_full_config(config)
    except (ConfigError, yaml.YAMLError) as exc:
        return _error(f"{config}: {exc}")
    code = check_mozc_or_error(mozc_dir)
    if code:
        return code
    for label, path in fcfg.models.items():
        if not path.is_file():
            return _error(f"{label} checkpoint not found: {path} (train it with train.py)")
    es = fcfg.eval.evalset
    if not es.text.is_file():
        return _error(f"eval-set text not found: {es.text} (run `uv run python -m lattice_scorer.evalset regenerate`)")
    configure_rocm_env()
    try:
        device = resolve_device(fcfg.device)
    except (RuntimeError, ValueError) as exc:
        return _error(str(exc))
    try:
        run_full(fcfg, out_dir, mozc_dir, device)
    except ConfigError as exc:
        return _error(f"{config}: {exc}")
    except (MissingInputError, FileNotFoundError) as exc:
        return _error(str(exc))
    except (EvalError, LatencyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
