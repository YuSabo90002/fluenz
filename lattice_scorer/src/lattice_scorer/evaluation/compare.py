"""Compare mode: neural-free, causal, and bidirectional on the fixed M002 eval set (M003 SC2).

Usage (from the ``lattice_scorer`` directory)::

    uv run python eval.py --mode compare [--config configs/eval-compare.yaml] --out-dir DIR [--mozc-dir data/mozc]

The config names the M002 ``configs/eval.yaml`` (eval set, beta = alpha,
top_n), one ``checkpoint.pt`` per model (written by ``train.py``), the
inference device, the inference batch size, and the worker count. Every
record goes through the same lattice and gold construction as the
neural-free mode (``record_lattice``, ``record_gold``; no length filter),
and the neural-free row comes from the M002 code path
(``score_neural_free``), so its cells equal the M002 report.

Per model, each record becomes ``ModelItem(left_context[-ctx_max_len:],
reading, pack_sample(lattice, connection))``: the row's own left context
(empty when absent) and normalized reading, no augmentation (INTENT E8), and
a lattice packed without gold (N2). Inference runs in the parent in batches
under ``torch.no_grad()`` in fp32; the per-lattice node and edge score
arrays become ``LatticeScores`` (edge lookup through the per-lattice edge
order of ``pack_lattices``) and go to the existing ``predict``. Scoring
uses ``score_prediction(..., gold_scores=<neural-free scores>)``: the 区切り
F1 gold side is the highest neural-free-scoring gold path for every mode
(E6); model scores reach only the prediction side.

Lattice packing and N-best scoring run in ``spawn`` worker processes when
``workers > 1`` (never ``fork`` after torch has started threads or a GPU
context); each worker loads the dictionary itself. Every per-record result
is independent of ``batch_size`` and ``workers`` up to the floating-point
behaviour of batched inference.

Writes ``compare.json`` and ``compare.md`` into DIR: 15 rows (each mode in
``COMPARE_MODES`` order, the five M002 row keys each), then
``COMPARE_METADATA_KEYS``. ``gate`` is ``pass`` only when the causal and the
bidirectional overall top-1 are both strictly greater than the neural-free
overall top-1 of the same run (``gate_baseline_top1``). The command exits 0
either way; aggregates and settings only, no dataset text.
"""

from __future__ import annotations

import json
import multiprocessing
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from lattice_scorer.crf.packed import PackedLattice, pack_sample
from lattice_scorer.crf.scores import LatticeScores
from lattice_scorer.data.stream import DATASET_REVISION, SUBSETS
from lattice_scorer.device import configure_rocm_env, resolve_device
from lattice_scorer.dict.fetch import MOZC_COMMIT
from lattice_scorer.evalset.config import resolve
from lattice_scorer.evaluation import (
    ALL,
    COLUMNS,
    ConfigError,
    EvalConfig,
    EvalError,
    MissingInputError,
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
    score_neural_free,
    score_prediction,
)
from lattice_scorer.evaluation.metrics import RecordScore
from lattice_scorer.lattice.gold import GoldDag
from lattice_scorer.lattice.node import Lattice
from lattice_scorer.model import ModelItem, build_batch

COMPARE_MODES: tuple[str, ...] = ("neural-free", "causal", "bidirectional")
MODEL_MODES: tuple[str, ...] = COMPARE_MODES[1:]
COMPARE_TABLE_HEADER = (
    "| mode | subset | input | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 | coverage |"
)
COMPARE_METADATA_KEYS: tuple[str, ...] = (
    "mode",
    "mozc_commit",
    "dataset_revision",
    "beta",
    "alpha",
    "top_n",
    "evalset_manifest_sha256",
    "causal_step",
    "causal_alpha",
    "causal_ctx_max_len",
    "bidirectional_step",
    "bidirectional_alpha",
    "bidirectional_ctx_max_len",
    "device",
    "gate_baseline_top1",
    "gate",
    "runtime_seconds",
)
COMPARE_CONFIG_KEYS: tuple[str, ...] = ("eval_config", "models", "device", "batch_size", "workers")
DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")
START_METHOD = "spawn"

#: (node scores [N], edge scores [E]) of one lattice, fp32, in ``Lattice.nodes`` / ``pack_lattices`` edge order.
ScoreArrays = tuple[np.ndarray, np.ndarray]


# --- configuration ------------------------------------------------------------


@dataclass(frozen=True)
class CompareConfig:
    eval_config_path: Path
    eval: EvalConfig
    models: dict[str, Path]  # MODEL_MODES order
    device: str
    batch_size: int
    workers: int


def _int(raw: Mapping[str, Any], key: str, minimum: int) -> int:
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigError(f"config key {key} must be an integer >= {minimum}, got {value!r}")
    return value


def load_compare_config(path: Path) -> CompareConfig:
    """Read and validate an eval-compare config; ``ConfigError`` names the bad key (exit 2)."""
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if not isinstance(raw, Mapping):
        raise ConfigError("config must be a mapping")
    for key in raw:
        if key not in COMPARE_CONFIG_KEYS:
            raise ConfigError(f"unknown config key {key}")
    for key in COMPARE_CONFIG_KEYS:
        if key not in raw:
            raise ConfigError(f"missing config key {key}")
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
    if not isinstance(models, Mapping) or set(models) != set(MODEL_MODES):
        got = sorted(models) if isinstance(models, Mapping) else models
        raise ConfigError(f"config key models must hold exactly {', '.join(MODEL_MODES)}, got {got!r}")
    paths: dict[str, Path] = {}
    for mode in MODEL_MODES:
        if not isinstance(models[mode], str):
            raise ConfigError(f"config key models.{mode} must be a checkpoint path, got {models[mode]!r}")
        paths[mode] = resolve(models[mode])
    device = raw["device"]
    if device not in DEVICES:
        raise ConfigError(f"config key device must be one of {', '.join(DEVICES)}, got {device!r}")
    return CompareConfig(
        eval_config_path=eval_path,
        eval=cfg,
        models=paths,
        device=device,
        batch_size=_int(raw, "batch_size", 1),
        workers=_int(raw, "workers", 0),
    )


# --- prediction side (N2: lattice, left context, reading, model scores only) -------


def pack_record(record: Mapping[str, Any], res: Resources) -> tuple[str, PackedLattice]:
    """The normalized reading and the record's lattice packed without gold (N2)."""
    lattice = record_lattice(record, res)
    return lattice.reading, pack_sample(lattice, res.connection)


def model_item(record: Mapping[str, Any], reading: str, packed: PackedLattice, ctx_max_len: int) -> ModelItem:
    """The model input of one eval row: its own left context cut to the last ``ctx_max_len`` characters and its reading.

    No augmentation of any kind (INTENT E8): the reading is the row's whole
    normalized input and the context is the row's ``left_context`` (empty
    when absent).
    """
    if packed.has_gold:
        raise ValueError("evaluation inputs must be packed without gold")
    left = record.get("left_context") or ""
    context = left[-ctx_max_len:] if ctx_max_len > 0 else ""
    return ModelItem(context, reading, packed)


def lattice_edge_order(lattice: Lattice) -> dict[tuple[int, int], int]:
    """Local edge index of ``(src, dst)`` in ``pack_lattices`` order (per position, ``ending_at x starting_at``)."""
    order: dict[tuple[int, int], int] = {}
    for p in range(len(lattice.reading) + 1):
        ends = lattice.ending_at(p)
        starts = lattice.starting_at(p)
        if not ends or not starts:
            continue
        for a in ends:
            for b in starts:
                order[(a, b)] = len(order)
    return order


def scores_from_arrays(lattice: Lattice, node: np.ndarray, edge: np.ndarray) -> LatticeScores:
    """``LatticeScores`` over one lattice from its model node and edge score arrays."""
    if len(node) != len(lattice.nodes):
        raise ValueError(f"expected {len(lattice.nodes)} node scores, got {len(node)}")
    order = lattice_edge_order(lattice)
    if len(edge) != len(order):
        raise ValueError(f"expected {len(order)} edge scores, got {len(edge)}")
    node_scores = tuple(float(x) for x in node.tolist())
    edge_values = [float(x) for x in edge.tolist()]

    def edge_score(a: int, b: int) -> float:
        return edge_values[order[(a, b)]]

    return LatticeScores(node=node_scores, edge=edge_score)


def infer(
    loaded: Any,
    records: Sequence[Mapping[str, Any]],
    packed: Sequence[tuple[str, PackedLattice]],
    device: torch.device,
    batch_size: int,
) -> list[ScoreArrays]:
    """Per-record fp32 (node, edge) score arrays from one model, batched in the parent under ``no_grad``."""
    ctx = loaded.model_config.ctx_max_len
    items = [model_item(r, reading, p, ctx) for r, (reading, p) in zip(records, packed)]
    out: list[ScoreArrays] = []
    model = loaded.model
    model.eval()
    with torch.no_grad():
        for lo in range(0, len(items), batch_size):
            batch = build_batch(items[lo : lo + batch_size], loaded.vocab, loaded.cost_stats, ctx).to(device)
            node, edge = model(batch)
            node_np = node.float().cpu().numpy()
            edge_np = edge.float().cpu().numpy()
            no, eo = batch.packed.node_offsets, batch.packed.edge_offsets
            for b in range(batch.packed.batch_size):
                out.append((node_np[no[b] : no[b + 1]].copy(), edge_np[eo[b] : eo[b + 1]].copy()))
    return out


# --- scoring (gold data enters only here) ------------------------------------------


def score_modes(
    record: Mapping[str, Any], lattice: Lattice, gold: GoldDag, res: Resources, model_scores: Sequence[LatticeScores]
) -> tuple[RecordScore, ...]:
    """Neural-free score (the M002 path), then one score per model.

    Model predictions use only the lattice and the model scores; the gold
    side of 区切り F1 is the best gold path under the neural-free scores (E6).
    """
    out = [score_neural_free(record, lattice, gold, res)]
    gold_side = rank_scores(lattice, res.connection)
    for scores in model_scores:
        prediction = predict(lattice, scores, res.top_n)
        out.append(
            score_prediction(lattice, scores, prediction, gold, record["output"], res.is_boundary, gold_scores=gold_side)
        )
    return tuple(out)


def score_record(record: Mapping[str, Any], arrays: Sequence[ScoreArrays], res: Resources) -> tuple[RecordScore, ...]:
    lattice = record_lattice(record, res)
    model_scores = [scores_from_arrays(lattice, node, edge) for node, edge in arrays]
    gold = record_gold(record, lattice)
    return score_modes(record, lattice, gold, res, model_scores)


# --- workers (spawn) ----------------------------------------------------------------

_WORKER: dict[str, Any] = {}


def _init_worker(eval_config: Path, mozc_dir: Path) -> None:
    _WORKER["eval_config"] = eval_config
    _WORKER["mozc_dir"] = mozc_dir


def _worker_resources() -> Resources:
    """Loaded once per worker on first use (an error here propagates to the parent, unlike in an initializer)."""
    if "resources" not in _WORKER:
        torch.set_num_threads(1)
        cfg = load_eval_config(_WORKER["eval_config"])
        _WORKER["resources"] = load_resources(cfg, _WORKER["mozc_dir"])
    return _WORKER["resources"]


def _pack_task(record: Mapping[str, Any]) -> tuple[str, PackedLattice]:
    return pack_record(record, _worker_resources())


def _score_task(task: tuple[Mapping[str, Any], Sequence[ScoreArrays]]) -> tuple[RecordScore, ...]:
    record, arrays = task
    return score_record(record, arrays, _worker_resources())


class _Runner:
    """Maps the per-record functions in order: in-process, or over one ``spawn`` pool."""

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
                    out.append(score_record(task[0], task[1], self.res))
                progress()
            return out
        fn = _pack_task if kind == "pack" else _score_task
        for result in self.pool.imap(fn, tasks, chunksize=4):
            out.append(result)
            progress()
        return out


# --- report ------------------------------------------------------------------------


def compare_rows(mode: str, rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``build_rows`` output flattened: mode, subset, input, count, one formatted cell per column."""
    out = []
    for row in rows:
        flat: dict[str, Any] = {"mode": mode, "subset": row["subset"], "input": row["input"], "count": row["count"]}
        flat.update({c: row["cells"][c] for c in COLUMNS})
        flat["values"] = dict(row["values"])
        flat["tallies"] = dict(row["tallies"])
        out.append(flat)
    return out


def overall_top1(rows: Sequence[Mapping[str, Any]], mode: str) -> float | None:
    for row in rows:
        if row["mode"] == mode and row["subset"] == ALL and row["input"] == ALL:
            return row["values"]["top1"]
    raise KeyError(mode)


def gate_verdict(baseline: float | None, causal: float | None, bidirectional: float | None) -> str:
    if baseline is None or causal is None or bidirectional is None:
        return "fail"
    return "pass" if causal > baseline and bidirectional > baseline else "fail"


def render_markdown(report: Mapping[str, Any]) -> str:
    lines = ["# Neural-free vs neural comparison", "", COMPARE_TABLE_HEADER, "|" + "---|" * 11]
    for row in report["rows"]:
        cells = [row["mode"], row["subset"], row["input"], str(row["count"]), *(row[c] for c in COLUMNS)]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    meta = report["metadata"]
    lines.extend(f"- {key}: {meta[key]}" for key in COMPARE_METADATA_KEYS)
    return "\n".join(lines) + "\n"


def render_json(report: Mapping[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=False, indent=2) + "\n"


# --- run ---------------------------------------------------------------------------


def load_models(ccfg: CompareConfig, device: torch.device) -> dict[str, Any]:
    from lattice_scorer.training import load_checkpoint_model

    return {mode: load_checkpoint_model(ccfg.models[mode], device) for mode in MODEL_MODES}


def run_compare(
    ccfg: CompareConfig,
    out_dir: Path,
    mozc_dir: Path,
    device: torch.device,
    log: Callable[[str], None] = lambda msg: print(msg, file=sys.stderr, flush=True),
) -> dict[str, Any]:
    """Evaluate the three modes and write compare.json and compare.md into ``out_dir``."""
    started = time.perf_counter()
    cfg = ccfg.eval
    records, meta, manifest_sha = load_inputs(cfg.evalset)
    ordered = [r for s in SUBSETS for r in records if r["subset"] == s]
    models = load_models(ccfg, device)
    workers = _resolve_workers(ccfg.workers)
    with _Runner(workers, ccfg.eval_config_path, Path(mozc_dir), cfg, log) as runner:
        log(f"packing {len(ordered)} lattices with {workers} worker(s) ...")
        packed = runner.map("pack", ordered, "packed")
        per_model: list[list[ScoreArrays]] = []
        for mode in MODEL_MODES:
            log(f"{mode}: inference on {device} (batch {ccfg.batch_size}) ...")
            t0 = time.perf_counter()
            per_model.append(infer(models[mode], ordered, packed, device, ccfg.batch_size))
            log(f"{mode}: inference done in {time.perf_counter() - t0:.1f} s")
        del packed
        tasks = [(record, tuple(arrays[i] for arrays in per_model)) for i, record in enumerate(ordered)]
        del per_model
        log(f"scoring {len(ordered)} records x {len(COMPARE_MODES)} modes with {workers} worker(s) ...")
        results = runner.map("score", tasks, "scored")
    rows: list[dict[str, Any]] = []
    for k, mode in enumerate(COMPARE_MODES):
        rows.extend(compare_rows(mode, build_rows(ordered, [r[k] for r in results], meta)))
    baseline = overall_top1(rows, "neural-free")
    metadata: dict[str, Any] = {
        "mode": "compare",
        "mozc_commit": MOZC_COMMIT,
        "dataset_revision": DATASET_REVISION,
        "beta": cfg.beta,
        "alpha": cfg.alpha,
        "top_n": cfg.top_n,
        "evalset_manifest_sha256": manifest_sha,
    }
    for mode in MODEL_MODES:
        loaded = models[mode]
        metadata[f"{mode}_step"] = loaded.step
        metadata[f"{mode}_alpha"] = float(loaded.model.alpha.detach().float().cpu())
        metadata[f"{mode}_ctx_max_len"] = loaded.model_config.ctx_max_len
    metadata["device"] = str(device)
    metadata["gate_baseline_top1"] = baseline
    metadata["gate"] = gate_verdict(baseline, overall_top1(rows, "causal"), overall_top1(rows, "bidirectional"))
    metadata["runtime_seconds"] = round(time.perf_counter() - started, 2)
    report = {"rows": rows, "metadata": {key: metadata[key] for key in COMPARE_METADATA_KEYS}}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "compare.json").write_text(render_json(report), encoding="utf-8")
    (out_dir / "compare.md").write_text(render_markdown(report), encoding="utf-8")
    log(f"wrote compare.json and compare.md to {out_dir} in {metadata['runtime_seconds']} s (gate {metadata['gate']})")
    return report


def main_compare(config: Path, out_dir: Path, mozc_dir: Path) -> int:
    """``eval.py --mode compare``: exit 0 on success (gate pass or fail), 2 for bad/missing inputs, 1 for run errors."""
    if not Path(config).is_file():
        return _error(f"config file not found: {config}")
    try:
        ccfg = load_compare_config(config)
    except (ConfigError, yaml.YAMLError) as exc:
        return _error(f"{config}: {exc}")
    code = check_mozc_or_error(mozc_dir)
    if code:
        return code
    for mode in MODEL_MODES:
        if not ccfg.models[mode].is_file():
            return _error(f"{mode} checkpoint not found: {ccfg.models[mode]} (train it with train.py)")
    if not ccfg.eval.evalset.text.is_file():
        es = ccfg.eval.evalset
        return _error(f"eval-set text not found: {es.text} (run `uv run python -m lattice_scorer.evalset regenerate`)")
    configure_rocm_env()
    try:
        device = resolve_device(ccfg.device)
    except (RuntimeError, ValueError) as exc:
        return _error(str(exc))
    try:
        run_compare(ccfg, out_dir, mozc_dir, device)
    except ConfigError as exc:
        return _error(f"{config}: {exc}")
    except (MissingInputError, FileNotFoundError) as exc:
        return _error(str(exc))
    except EvalError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
