"""Coverage report CLI (spec §12 M1).

Usage (from the ``lattice_scorer`` directory)::

    uv run python -m lattice_scorer.coverage [--config CONFIG] --out-dir DIR [--mozc-dir MOZC]

Streams and samples each configured zenz-v2.5-dataset subset, classifies
every sampled row (see ``lattice_scorer.coverage.classify``), and writes
``coverage.json`` and ``coverage.md`` into DIR. Both files hold aggregate
counts and settings only. Progress goes to stderr.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import yaml

from lattice_scorer.coverage.classify import Filters, classify_row
from lattice_scorer.coverage.report import (
    SubsetCounts,
    build_report,
    count_subset,
    render_json,
    render_markdown,
)
from lattice_scorer.data.sample import METHODS, sample_rows
from lattice_scorer.data.stream import DATASET_ID, DATASET_REVISION, SUBSETS, Row, stream_subset
from lattice_scorer.dict.fetch import MOZC_COMMIT
from lattice_scorer.dict.loader import (
    CONNECTION_FILE,
    DICTIONARY_FILES,
    ID_DEF_FILE,
    UNKNOWN_POS_LABEL,
    load_mozc,
)
from lattice_scorer.lattice.build import LatticeConfig
from lattice_scorer.normalize import load_normalizer

PROJECT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "coverage.yaml"
DEFAULT_MOZC_DIR = PROJECT_DIR / "data" / "mozc"

_LATTICE_KEYS = (
    "max_word_len",
    "topk_per_span",
    "unk_max_len",
    "unk_pos_id",
    "unk_char_cost",
    "identity_cost",
    "unk_span_cost",
)


class ConfigError(ValueError):
    pass


def _get(mapping: Any, key: str, kind: type, where: str) -> Any:
    if not isinstance(mapping, Mapping) or key not in mapping:
        raise ConfigError(f"missing config key {where}{key}")
    value = mapping[key]
    if kind is int and (isinstance(value, bool) or not isinstance(value, int)):
        raise ConfigError(f"config key {where}{key} must be an integer, got {value!r}")
    if not isinstance(value, kind):
        raise ConfigError(f"config key {where}{key} must be {kind.__name__}, got {value!r}")
    return value


def load_config(path: Path) -> dict[str, Any]:
    """Read and validate coverage.yaml; raise ConfigError naming the bad key."""
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    cfg: dict[str, Any] = {}
    cfg["rows_per_subset"] = _get(raw, "rows_per_subset", int, "")
    if cfg["rows_per_subset"] < 0:
        raise ConfigError("config key rows_per_subset must be non-negative")
    sampling = _get(raw, "sampling", Mapping, "")
    cfg["sampling_method"] = _get(sampling, "method", str, "sampling.")
    if cfg["sampling_method"] not in METHODS:
        raise ConfigError(f"config key sampling.method must be one of {METHODS}, got {cfg['sampling_method']!r}")
    cfg["seed"] = _get(sampling, "seed", int, "sampling.")
    cfg["buffer_size"] = _get(sampling, "buffer_size", int, "sampling.")
    cfg["stride"] = _get(sampling, "stride", int, "sampling.")
    if cfg["buffer_size"] < 1 or cfg["stride"] < 1:
        raise ConfigError("config keys sampling.buffer_size and sampling.stride must be positive")
    subsets = _get(raw, "subsets", list, "")
    unknown = [s for s in subsets if s not in SUBSETS]
    if not subsets or unknown or len(set(subsets)) != len(subsets):
        raise ConfigError(f"config key subsets must list distinct names from {SUBSETS}, got {subsets!r}")
    cfg["subsets"] = [s for s in SUBSETS if s in subsets]
    cfg["normalization_table"] = _get(raw, "normalization_table", str, "")
    length = _get(raw, "reading_length", Mapping, "")
    cfg["min_reading_length"] = _get(length, "min", int, "reading_length.")
    cfg["max_reading_length"] = _get(length, "max", int, "reading_length.")
    if not 0 <= cfg["min_reading_length"] <= cfg["max_reading_length"]:
        raise ConfigError("config keys reading_length.min/max must satisfy 0 <= min <= max")
    lattice = _get(raw, "lattice", Mapping, "")
    for key in _LATTICE_KEYS:
        cfg[key] = _get(lattice, key, int, "lattice.")
    return cfg


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else PROJECT_DIR / p


def _missing_mozc_files(mozc_dir: Path) -> list[str]:
    names = [*DICTIONARY_FILES, CONNECTION_FILE, ID_DEF_FILE]
    return [name for name in names if not (mozc_dir / name).is_file()]


def run(
    cfg: Mapping[str, Any],
    out_dir: Path,
    mozc_dir: Path,
    stream: Callable[[str], Iterable[Row]] = stream_subset,
    log: Callable[[str], None] = lambda msg: print(msg, file=sys.stderr, flush=True),
) -> dict[str, Any]:
    """Run the coverage pipeline and write coverage.json and coverage.md."""
    normalizer = load_normalizer(_resolve(cfg["normalization_table"]))
    log(f"loading Mozc dictionary from {mozc_dir.name}/ ...")
    mozc = load_mozc(mozc_dir, key_normalizer=normalizer.normalize_key)
    loaded_unk = mozc.pos_id(UNKNOWN_POS_LABEL)
    if loaded_unk != cfg["unk_pos_id"]:
        raise ConfigError(
            f"config key lattice.unk_pos_id is {cfg['unk_pos_id']} but {ID_DEF_FILE} maps "
            f"{UNKNOWN_POS_LABEL!r} to {loaded_unk}"
        )
    lattice_config = LatticeConfig(**{k: cfg[k] for k in _LATTICE_KEYS})
    filters = Filters(cfg["min_reading_length"], cfg["max_reading_length"])

    def classify(row: Row) -> str:
        return classify_row(row, normalizer, mozc.entries, lattice_config, filters)

    results: list[SubsetCounts] = []
    for subset in cfg["subsets"]:
        log(f"{subset}: streaming and sampling up to {cfg['rows_per_subset']} rows ...")
        rows = sample_rows(
            stream(subset),
            cfg["rows_per_subset"],
            cfg["seed"],
            cfg["sampling_method"],
            buffer_size=cfg["buffer_size"],
            stride=cfg["stride"],
        )
        log(f"{subset}: sampled {len(rows)} rows; building lattices ...")

        def progress(done: int, subset: str = subset, total: int = len(rows)) -> None:
            if done % 500 == 0 or done == total:
                log(f"{subset}: {done}/{total} rows classified")

        counts = count_subset(subset, rows, classify, progress)
        log(f"{subset}: covered {counts.covered}/{counts.extracted}")
        results.append(counts)

    metadata = {
        "sampling_method": cfg["sampling_method"],
        "seed": cfg["seed"],
        "rows_per_subset": cfg["rows_per_subset"],
        "buffer_size": cfg["buffer_size"],
        "stride": cfg["stride"],
        "mozc_commit": MOZC_COMMIT,
        "dataset_revision": DATASET_REVISION,
        **{k: cfg[k] for k in _LATTICE_KEYS},
        "skipped_spelling_correction": mozc.skipped_spelling_correction,
        "dataset_id": DATASET_ID,
        "subsets": list(cfg["subsets"]),
        "normalization_table": str(cfg["normalization_table"]),
        "min_reading_length": cfg["min_reading_length"],
        "max_reading_length": cfg["max_reading_length"],
    }
    report = build_report(metadata, results)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "coverage.json").write_text(render_json(report), encoding="utf-8")
    (out_dir / "coverage.md").write_text(render_markdown(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lattice_scorer.coverage",
        description="Report per-subset gold-path coverage and drop reasons.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="default: configs/coverage.yaml")
    parser.add_argument("--out-dir", type=Path, required=True, help="directory for coverage.json and coverage.md")
    parser.add_argument("--mozc-dir", type=Path, default=DEFAULT_MOZC_DIR, help="default: data/mozc")
    args = parser.parse_args(argv)

    if not args.config.is_file():
        print(f"error: config file not found: {args.config}", file=sys.stderr)
        return 2
    try:
        cfg = load_config(args.config)
    except (ConfigError, yaml.YAMLError) as exc:
        print(f"error: {args.config}: {exc}", file=sys.stderr)
        return 2
    norm_path = _resolve(cfg["normalization_table"])
    if not norm_path.is_file():
        print(f"error: normalization table not found: {cfg['normalization_table']}", file=sys.stderr)
        return 2
    missing = _missing_mozc_files(args.mozc_dir)
    if missing:
        print(
            f"error: Mozc files missing in {args.mozc_dir}: {', '.join(missing)} "
            "(run `uv run python -m lattice_scorer.dict.fetch`)",
            file=sys.stderr,
        )
        return 2
    try:
        run(cfg, args.out_dir, args.mozc_dir)
    except ConfigError as exc:
        print(f"error: {args.config}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
