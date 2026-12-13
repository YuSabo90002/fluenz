"""Fit the shared neural-free scale beta = alpha on a training-partition dev split.

Usage (from the ``lattice_scorer`` directory)::

    uv run python -m lattice_scorer.evaluation.fit_scale [--config configs/eval.yaml] --out-dir DIR [--mozc-dir data/mozc] [--check]

Dev split: for each subset of the eval-set config, stream the pinned dataset
revision in file order, keep only training-partition rows (``is_train_row``;
eval-partition rows are never read past the split test), shuffle them with a
buffer seeded from ``fit.seed`` and the subset name, and keep the first
``fit.dev_rows_per_subset`` rows that the M001 row pipeline (``prepare_row``,
eval-set filters and lattice settings) marks COVERED.

Fit: for each value ``s`` of ``fit.grid`` the dev gold-path log-likelihood is
Σ (``gold_log_partition`` − ``log_partition``) under
``neural_free_scores(lattice, connection, s, s)`` (float64 reference CRF).
The chosen value is the grid argmax (the smallest value on a tie). Writes
``fit.json`` and ``fit.md`` (grid, per-point log-likelihood, dev sizes, seed,
chosen value; no dataset text) into DIR. With ``--check`` the command exits 1
when the chosen value differs from ``scale.beta``/``scale.alpha`` in the
config. Missing inputs or a bad config exit 2 with ``error: ...``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from lattice_scorer.coverage.classify import COVERED, PreparedRow, prepare_row
from lattice_scorer.crf.reference import gold_log_partition, log_partition
from lattice_scorer.crf.scores import neural_free_scores
from lattice_scorer.data.stream import DATASET_REVISION, Row, stream_subset
from lattice_scorer.dict.fetch import MOZC_COMMIT
from lattice_scorer.dict.loader import ConnectionMatrix, ID_DEF_FILE, UNKNOWN_POS_LABEL, load_mozc
from lattice_scorer.evalset.build import _buffered_shuffle, derived_rng
from lattice_scorer.evalset.partition import is_train_row
from lattice_scorer.evaluation import (
    DEFAULT_CONFIG,
    DEFAULT_MOZC_DIR,
    ConfigError,
    EvalConfig,
    check_mozc_or_error,
    load_config_or_error,
)
from lattice_scorer.normalize import load_normalizer

Stream = Callable[[str], Iterable[Row]]


def select_dev_rows(
    cfg: EvalConfig, subset: str, rows: Iterable[Row], normalizer: Any, entries: Mapping[str, Any]
) -> tuple[list[PreparedRow], int]:
    """COVERED training-partition dev rows of one subset and the number of training rows examined."""
    es = cfg.evalset
    train_rows = (row for row in rows if is_train_row(row, normalizer))
    candidates = _buffered_shuffle(train_rows, derived_rng(cfg.fit.seed, "dev", subset), cfg.fit.buffer_size)
    chosen: list[PreparedRow] = []
    examined = 0
    try:
        for row in candidates:
            examined += 1
            prepared = prepare_row(row, normalizer, entries, es.lattice, es.filters)
            if prepared.reason == COVERED:
                chosen.append(prepared)
                if len(chosen) == cfg.fit.dev_rows_per_subset:
                    break
    finally:
        candidates.close()
    return chosen, examined


def log_likelihood(rows: Sequence[PreparedRow], connection: ConnectionMatrix, scale: float) -> float:
    """Σ (gold_log_partition − log_partition) with beta = alpha = ``scale``."""
    total = 0.0
    for prepared in rows:
        scores = neural_free_scores(prepared.lattice, connection, scale, scale)
        total += gold_log_partition(prepared.lattice, prepared.gold, scores) - log_partition(prepared.lattice, scores)
    return total


def fit(rows: Sequence[PreparedRow], connection: ConnectionMatrix, grid: Sequence[float]) -> tuple[float, list[float]]:
    """Grid argmax (first on ties) and the log-likelihood at every grid point."""
    lls = [log_likelihood(rows, connection, s) for s in grid]
    best = max(range(len(grid)), key=lambda i: (lls[i], -i))
    return grid[best], lls


def run_fit(
    cfg: EvalConfig,
    out_dir: Path,
    mozc_dir: Path,
    stream: Stream = stream_subset,
    log: Callable[[str], None] = lambda msg: print(msg, file=sys.stderr, flush=True),
) -> dict[str, Any]:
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
    dev: list[PreparedRow] = []
    per_subset: dict[str, dict[str, int]] = {}
    for subset in es.subsets:
        log(f"{subset}: selecting {cfg.fit.dev_rows_per_subset} covered training-partition dev rows ...")
        rows, examined = select_dev_rows(cfg, subset, stream(subset), normalizer, mozc.entries)
        per_subset[subset] = {"dev_rows": len(rows), "examined": examined}
        dev.extend(rows)
    log(f"fitting over {len(cfg.fit.grid)} grid points on {len(dev)} dev rows ...")
    chosen, lls = fit(dev, mozc.connection, cfg.fit.grid)
    result = {
        "chosen": chosen,
        "configured_beta": cfg.beta,
        "configured_alpha": cfg.alpha,
        "grid": list(cfg.fit.grid),
        "log_likelihood": lls,
        "dev_rows": len(dev),
        "dev_rows_per_subset": cfg.fit.dev_rows_per_subset,
        "per_subset": per_subset,
        "seed": cfg.fit.seed,
        "buffer_size": cfg.fit.buffer_size,
        "partition": "train (is_train_row)",
        "mozc_commit": MOZC_COMMIT,
        "dataset_revision": DATASET_REVISION,
    }
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "fit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "fit.md").write_text(render_markdown(result), encoding="utf-8")
    return result


def render_markdown(result: Mapping[str, Any]) -> str:
    lines = ["# Neural-free scale fit (beta = alpha)", "", "| scale | log_likelihood |", "|---|---|"]
    for s, ll in zip(result["grid"], result["log_likelihood"]):
        mark = " (chosen)" if s == result["chosen"] else ""
        lines.append(f"| {s!r}{mark} | {ll:.4f} |")
    lines.append("")
    for key in ("chosen", "dev_rows", "dev_rows_per_subset", "seed", "buffer_size", "partition", "mozc_commit",
                "dataset_revision"):
        lines.append(f"- {key}: {result[key]}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lattice_scorer.evaluation.fit_scale",
        description="Fit the shared neural-free scale beta = alpha by a 1-D grid search on a dev split.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="default: configs/eval.yaml")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for fit.json and fit.md")
    parser.add_argument("--mozc-dir", type=Path, default=DEFAULT_MOZC_DIR, help="default: data/mozc")
    parser.add_argument("--check", action="store_true", help="exit 1 when the fit differs from scale.beta")
    args = parser.parse_args(argv)

    cfg = load_config_or_error(args.config)
    if isinstance(cfg, int):
        return cfg
    code = check_mozc_or_error(args.mozc_dir)
    if code:
        return code
    try:
        result = run_fit(cfg, args.out_dir, args.mozc_dir)
    except ConfigError as exc:
        print(f"error: {args.config}: {exc}", file=sys.stderr)
        return 2
    print(f"chosen: {result['chosen']!r} (scale.beta = {cfg.beta!r}, scale.alpha = {cfg.alpha!r})")
    if args.check and not (result["chosen"] == cfg.beta == cfg.alpha):
        print(f"error: fitted scale {result['chosen']!r} differs from scale.beta {cfg.beta!r} in {args.config}",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
