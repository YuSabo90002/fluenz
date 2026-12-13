"""Eval-set CLI (INTENT SC3).

Usage (from the ``lattice_scorer`` directory)::

    uv run python -m lattice_scorer.evalset build [--config CONFIG] --out-dir DIR [--mozc-dir MOZC]
    uv run python -m lattice_scorer.evalset regenerate [--config CONFIG] [--out PATH]
    uv run python -m lattice_scorer.evalset check [--config CONFIG] [--text PATH]

``build`` writes manifest.tsv and meta.json (no dataset text) into DIR.
``regenerate`` re-streams the pinned dataset revision and writes the eval-set
text (default: the config's ``text``, under the git-ignored ``data/``).
``check`` verifies every regenerated row is in the eval partition and
excluded by the training-side split, printing ``overlap: N``. Missing inputs
or a bad config exit 2 with ``error: ...``; a failed build or regeneration
exits 1. Progress goes to stderr.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from lattice_scorer.data.stream import DATASET_REVISION, stream_subset
from lattice_scorer.dict.loader import (
    CONNECTION_FILE,
    DICTIONARY_FILES,
    ID_DEF_FILE,
    UNKNOWN_POS_LABEL,
    load_mozc,
)
from lattice_scorer.evalset.build import (
    EvalsetError,
    build_evalset,
    check_records,
    parse_text,
    read_manifest,
    regenerate_records,
    render_text,
    write_build,
)
from lattice_scorer.evalset.config import (
    DEFAULT_CONFIG,
    PROJECT_DIR,
    ConfigError,
    EvalsetConfig,
    load_evalset_config,
)
from lattice_scorer.normalize import load_normalizer

DEFAULT_MOZC_DIR = PROJECT_DIR / "data" / "mozc"


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _error(msg: str, code: int = 2) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return code


def _load(config: Path) -> EvalsetConfig | int:
    if not config.is_file():
        return _error(f"config file not found: {config}")
    try:
        cfg = load_evalset_config(config)
    except (ConfigError, yaml.YAMLError) as exc:
        return _error(f"{config}: {exc}")
    if not cfg.normalization_table.is_file():
        return _error(f"normalization table not found: {cfg.normalization_table}")
    return cfg


def _build(cfg: EvalsetConfig, config: Path, out_dir: Path, mozc_dir: Path) -> int:
    names = [*DICTIONARY_FILES, CONNECTION_FILE, ID_DEF_FILE]
    missing = [name for name in names if not (mozc_dir / name).is_file()]
    if missing:
        return _error(
            f"Mozc files missing in {mozc_dir}: {', '.join(missing)} "
            "(run `uv run python -m lattice_scorer.dict.fetch`)"
        )
    normalizer = load_normalizer(cfg.normalization_table)
    _log(f"loading Mozc dictionary from {mozc_dir.name}/ ...")
    mozc = load_mozc(mozc_dir, key_normalizer=normalizer.normalize_key)
    loaded_unk = mozc.pos_id(UNKNOWN_POS_LABEL)
    if loaded_unk != cfg.lattice.unk_pos_id:
        return _error(
            f"{config}: config key lattice.unk_pos_id is {cfg.lattice.unk_pos_id} but {ID_DEF_FILE} maps "
            f"{UNKNOWN_POS_LABEL!r} to {loaded_unk}"
        )
    try:
        rows, meta = build_evalset(cfg, normalizer, mozc.entries, mozc.connection, stream_subset, _log)
    except EvalsetError as exc:
        return _error(str(exc), 1)
    write_build(out_dir, rows, meta)
    _log(f"wrote {len(rows)} manifest rows to {out_dir}")
    return 0


def _read_inputs(cfg: EvalsetConfig):
    if not cfg.manifest.is_file():
        return _error(f"manifest not found: {cfg.manifest}")
    if not cfg.meta.is_file():
        return _error(f"meta not found: {cfg.meta}")
    try:
        manifest = read_manifest(cfg.manifest)
        meta = json.loads(cfg.meta.read_text(encoding="utf-8"))
    except (EvalsetError, ValueError) as exc:
        return _error(f"{cfg.manifest}: {exc}")
    return manifest, meta


def _regenerate(cfg: EvalsetConfig, out: Path) -> int:
    inputs = _read_inputs(cfg)
    if isinstance(inputs, int):
        return inputs
    manifest, meta = inputs
    revision = meta.get("dataset_revision") if isinstance(meta, dict) else None
    if revision != DATASET_REVISION:
        return _error(f"meta dataset_revision {revision!r} differs from the pinned revision {DATASET_REVISION}")
    normalizer = load_normalizer(cfg.normalization_table)
    _log(f"regenerating {len(manifest)} rows at revision {DATASET_REVISION} ...")
    try:
        records = regenerate_records(manifest, normalizer, stream_subset)
    except EvalsetError as exc:
        return _error(str(exc), 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(render_text(records).encode("utf-8"))
    _log(f"wrote {len(records)} rows to {out}")
    return 0


def _check(cfg: EvalsetConfig, text: Path) -> int:
    inputs = _read_inputs(cfg)
    if isinstance(inputs, int):
        return inputs
    manifest, _ = inputs
    if not text.is_file():
        return _error(f"eval-set text not found: {text} (run `uv run python -m lattice_scorer.evalset regenerate`)")
    try:
        records = parse_text(text.read_bytes().decode("utf-8"))
    except ValueError as exc:
        return _error(f"{text}: {exc}")
    normalizer = load_normalizer(cfg.normalization_table)
    failing = check_records(records, manifest, normalizer)
    print(f"overlap: {len(failing)}")
    for subset, row_index in failing:
        print(f"{subset}\t{row_index}")
    return 1 if failing else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lattice_scorer.evalset",
        description="Build, regenerate, and check the fixed hash-partitioned eval set.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_build = sub.add_parser("build", help="write manifest.tsv and meta.json")
    p_build.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="default: configs/evalset.yaml")
    p_build.add_argument("--out-dir", type=Path, required=True, help="directory for manifest.tsv and meta.json")
    p_build.add_argument("--mozc-dir", type=Path, default=DEFAULT_MOZC_DIR, help="default: data/mozc")
    p_regen = sub.add_parser("regenerate", help="write the eval-set text")
    p_regen.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="default: configs/evalset.yaml")
    p_regen.add_argument("--out", type=Path, default=None, help="default: the config's text path")
    p_check = sub.add_parser("check", help="verify the eval/train separation")
    p_check.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="default: configs/evalset.yaml")
    p_check.add_argument("--text", type=Path, default=None, help="default: the config's text path")
    args = parser.parse_args(argv)

    cfg = _load(args.config)
    if isinstance(cfg, int):
        return cfg
    if args.command == "build":
        return _build(cfg, args.config, args.out_dir, args.mozc_dir)
    if args.command == "regenerate":
        return _regenerate(cfg, args.out or cfg.text)
    return _check(cfg, args.text or cfg.text)


if __name__ == "__main__":
    sys.exit(main())
