"""Training-set CLI (INTENT SC1).

Usage (from the ``lattice_scorer`` directory)::

    uv run python -m lattice_scorer.trainset build --config CONFIG [--out-dir DIR] [--mozc-dir MOZC] [--workers N] [--stop-after-shards K]
    uv run python -m lattice_scorer.trainset check --config CONFIG [--shards DIR]
    uv run python -m lattice_scorer.trainset count --config CONFIG --out FILE

``build`` streams the training partition at the pinned dataset revision and
writes ``meta.json`` plus ``shard-NNNNN.npz`` into DIR (default: the config's
``out_dir``, under the git-ignored ``data/``), with ``N`` spawn workers
(default: the config's ``workers``, else 1). Rerunning the same command
resumes an interrupted build; a complete build of the same config is a no-op
(exit 0, ``already complete`` on stderr); a directory with another build or
unknown files exits 2. ``--stop-after-shards K`` stops after K shards (exit
0; rerun to resume). Timings go to ``DIR/build-log.jsonl``. ``count`` streams
every configured subset to its end and writes per-subset row and
training-partition row counts as JSON to FILE. ``check`` recomputes every
shard row's original content hash and prints ``overlap: N``: 0 and exit 0
when every row's original belongs to the training partition and no hash is
in the M002 eval-set manifest; otherwise ``N`` plus one ``subset row_index``
line per failing row and exit 1. A bad config or missing input exits 2 with
``error: ...``. Progress goes to stderr.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

from lattice_scorer.data.stream import stream_subset
from lattice_scorer.dict.loader import (
    CONNECTION_FILE,
    DICTIONARY_FILES,
    ID_DEF_FILE,
    UNKNOWN_POS_LABEL,
    MozcDict,
    load_id_def,
    load_mozc,
)
from lattice_scorer.evalset.build import EvalsetError
from lattice_scorer.evalset.config import PROJECT_DIR, ConfigError
from lattice_scorer.normalize import load_normalizer
from lattice_scorer.trainset.build import (
    MozcResources,
    TrainsetDirError,
    build_trainset,
    check_trainset,
    count_subsets,
    manifest_hashes,
)
from lattice_scorer.trainset.config import TrainsetConfig, load_trainset_config
from lattice_scorer.trainset.shards import open_trainset

DEFAULT_CONFIG = PROJECT_DIR / "configs" / "trainset.yaml"
DEFAULT_MOZC_DIR = PROJECT_DIR / "data" / "mozc"


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _error(msg: str, code: int = 2) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return code


def _load(config: Path) -> TrainsetConfig | int:
    if not config.is_file():
        return _error(f"config file not found: {config}")
    try:
        cfg = load_trainset_config(config)
    except (ConfigError, yaml.YAMLError) as exc:
        return _error(f"{config}: {exc}")
    if not cfg.evalset.normalization_table.is_file():
        return _error(f"normalization table not found: {cfg.evalset.normalization_table}")
    return cfg


def _build(
    cfg: TrainsetConfig, config: Path, out_dir: Path, mozc_dir: Path, workers: int | None, stop_after: int | None
) -> int:
    names = [*DICTIONARY_FILES, CONNECTION_FILE, ID_DEF_FILE]
    missing = [name for name in names if not (mozc_dir / name).is_file()]
    if missing:
        return _error(
            f"Mozc files missing in {mozc_dir}: {', '.join(missing)} "
            "(run `uv run python -m lattice_scorer.dict.fetch`)"
        )
    if not cfg.evalset.manifest.is_file():
        return _error(f"eval-set manifest not found: {cfg.evalset.manifest}")
    normalizer = load_normalizer(cfg.evalset.normalization_table)
    workers = cfg.workers if workers is None else workers
    if workers > 1:
        # The workers load the dictionary; the parent only selects candidates and writes shards.
        _log(f"loading Mozc {ID_DEF_FILE} from {mozc_dir.name}/ (each of {workers} workers loads the dictionary) ...")
        mozc = MozcDict(entries={}, connection=None, pos=load_id_def(mozc_dir / ID_DEF_FILE))  # type: ignore[arg-type]
    else:
        _log(f"loading Mozc dictionary from {mozc_dir.name}/ ...")
        mozc = load_mozc(mozc_dir, key_normalizer=normalizer.normalize_key)
    loaded_unk = mozc.pos_id(UNKNOWN_POS_LABEL)
    if loaded_unk != cfg.evalset.lattice.unk_pos_id:
        return _error(
            f"{config}: eval-set config key lattice.unk_pos_id is {cfg.evalset.lattice.unk_pos_id} but "
            f"{ID_DEF_FILE} maps {UNKNOWN_POS_LABEL!r} to {loaded_unk}"
        )
    resources = MozcResources(cfg.evalset.normalization_table.resolve(), mozc_dir.resolve())
    started = time.monotonic()
    try:
        meta = build_trainset(
            cfg,
            out_dir,
            normalizer,
            mozc.entries,
            mozc.connection,
            len(mozc.pos),
            stream_subset,
            _log,
            workers=workers,
            resources=resources,
            stop_after_shards=stop_after,
            build_log=True,
        )
    except TrainsetDirError as exc:
        return _error(str(exc))
    elapsed = time.monotonic() - started
    if meta is None:
        return 0
    _log(
        f"wrote {meta['total']} samples in {len(meta['shard_sizes'])} shards to {out_dir} "
        f"in {elapsed:.1f} s ({meta['total'] / max(elapsed, 1e-9):.1f} samples/s)"
    )
    return 0


def _check(cfg: TrainsetConfig, shards: Path) -> int:
    if not cfg.evalset.manifest.is_file():
        return _error(f"eval-set manifest not found: {cfg.evalset.manifest}")
    try:
        eval_hashes = manifest_hashes(cfg.evalset.manifest)
    except EvalsetError as exc:
        return _error(f"{cfg.evalset.manifest}: {exc}")
    try:
        trainset = open_trainset(shards)
    except FileNotFoundError as exc:
        return _error(f"{exc} (run `uv run python -m lattice_scorer.trainset build`)")
    except ValueError as exc:
        return _error(str(exc))
    normalizer = load_normalizer(cfg.evalset.normalization_table)
    try:
        checked, failing = check_trainset(trainset, eval_hashes, normalizer)
    except FileNotFoundError as exc:
        return _error(str(exc))
    _log(f"checked {checked} rows against {len(eval_hashes)} eval-set hashes")
    print(f"overlap: {len(failing)}")
    for subset, row_index in failing:
        print(f"{subset}\t{row_index}")
    return 1 if failing else 0


def _count(cfg: TrainsetConfig, out: Path) -> int:
    normalizer = load_normalizer(cfg.evalset.normalization_table)
    result = count_subsets(cfg, normalizer, stream_subset, _log)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    _log(f"wrote {out} in {result['seconds']:.1f} s")
    return 0


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lattice_scorer.trainset",
        description="Build and check the augmented training set (training partition only).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    p_build = sub.add_parser("build", help="write meta.json and the shards")
    p_build.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="default: configs/trainset.yaml")
    p_build.add_argument("--out-dir", type=Path, default=None, help="default: the config's out_dir")
    p_build.add_argument("--mozc-dir", type=Path, default=DEFAULT_MOZC_DIR, help="default: data/mozc")
    p_build.add_argument("--workers", type=_positive, default=None, help="default: the config's workers (1)")
    p_build.add_argument(
        "--stop-after-shards", type=_positive, default=None, help="stop after K shards; rerun to resume"
    )
    p_check = sub.add_parser("check", help="verify the training/eval separation")
    p_check.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="default: configs/trainset.yaml")
    p_check.add_argument("--shards", type=Path, default=None, help="default: the config's out_dir")
    p_count = sub.add_parser("count", help="stream every subset to its end and count rows")
    p_count.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="default: configs/trainset.yaml")
    p_count.add_argument("--out", type=Path, required=True, help="JSON output file")
    args = parser.parse_args(argv)

    cfg = _load(args.config)
    if isinstance(cfg, int):
        return cfg
    if args.command == "build":
        return _build(cfg, args.config, args.out_dir or cfg.out_dir, args.mozc_dir, args.workers, args.stop_after_shards)
    if args.command == "count":
        return _count(cfg, args.out)
    return _check(cfg, args.shards or cfg.out_dir)


if __name__ == "__main__":
    sys.exit(main())
