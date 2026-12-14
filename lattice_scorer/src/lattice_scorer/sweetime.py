"""Export the fixed eval set as JSONL for the sweet-ime bench (INTENT SC2, spec §12 M4).

Usage (from the ``lattice_scorer`` directory)::

    uv run python -m lattice_scorer.sweetime [--config configs/evalset.yaml] --out data/sweetime/m002-eval.jsonl

Reads the regenerated eval-set text (``uv run python -m lattice_scorer.evalset
regenerate``), verifies it against the committed manifest, and writes one JSON
object per manifest row, in manifest order, with keys exactly
``left_context``, ``input``, ``output``, ``reading`` (E10):

- ``left_context``: the row's raw left context, ``""`` when the dataset has none;
- ``input``: the dataset's katakana input as-is (partial rows cut);
- ``output``: the gold output (partial rows cut);
- ``reading``: ``normalizer.normalize(input).text``.

A sibling ``<stem>.meta.json`` records the row count, manifest sha256, key
order, JSONL sha256, dataset revision, and a description of the coverage
bias. Both files are written atomically and are byte-identical on rebuild
(no timestamps, host names, or absolute paths). ``--out`` must lie inside the
git-ignored ``lattice_scorer/data/`` tree: the JSONL carries dataset text and
is never committed (N1). Missing or inconsistent inputs exit 2 with
``error: ...``; progress goes to stderr.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

from lattice_scorer.evalset.config import DEFAULT_CONFIG, PROJECT_DIR, ConfigError, display_path, load_evalset_config
from lattice_scorer.evaluation import EvalError, load_inputs
from lattice_scorer.normalize import load_normalizer

DATA_DIR = PROJECT_DIR / "data"
DEFAULT_OUT = DATA_DIR / "sweetime" / "m002-eval.jsonl"
KEYS: tuple[str, ...] = ("left_context", "input", "output", "reading")
DESCRIPTION_TEMPLATE = (
    "M002 固定評価セット（{rows} 行、マニフェスト順）の sweet-ime 用 JSONL。"
    "各行のキーは left_context（データセットに値がないときは空文字列）、input（データセットのカタカナのまま。途中入力は切った位置まで）、"
    "output（正解。途中入力は切った位置まで）、reading（input を正規化した読み）。"
    "この評価セットは Mozc 辞書のラティスで被覆できる文だけを含む（被覆率 {coverage}）。"
    "そのため、この JSONL での zenz とのベンチはラティスで被覆できる文に偏る。"
    "zenz とも Mozc 本体とも直接比較はしていない。"
    "データセット本文を含むため、リポジトリにはコミットしない。"
)


class SweetimeError(RuntimeError):
    """An input or output problem that stops the export (exit 2)."""


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def export_rows(records: Iterable[Mapping[str, Any]], normalizer: Any) -> list[dict[str, str]]:
    """One ``{left_context, input, output, reading}`` dict per record, in record order."""
    rows: list[dict[str, str]] = []
    for i, record in enumerate(records):
        left = record.get("left_context")
        if left is not None and not isinstance(left, str):
            raise SweetimeError(f"record {i + 1}: left_context must be a string or null")
        text_input = record["input"]
        try:
            reading = normalizer.normalize(text_input).text
        except Exception as exc:  # noqa: BLE001 - name the row
            raise SweetimeError(f"record {i + 1}: normalizing the input failed: {exc}") from exc
        rows.append({"left_context": left or "", "input": text_input, "output": record["output"], "reading": reading})
    return rows


def render_jsonl(rows: Iterable[Mapping[str, str]]) -> bytes:
    """UTF-8 (no BOM), one compact JSON object per line in KEYS order, ``\\n`` line ends."""
    lines = [json.dumps({key: row[key] for key in KEYS}, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows]
    return "".join(lines).encode("utf-8")


def coverage_text(meta: Mapping[str, Any]) -> str:
    per = meta.get("per_subset") or {}
    covered = sum(int(s.get("covered", 0)) for s in per.values())
    extracted = sum(int(s.get("extracted", 0)) for s in per.values())
    if not extracted:
        return "n/a"
    return f"{100.0 * covered / extracted:.0f}%（{covered}/{extracted}）"


def build_meta(
    rows: Sequence[Mapping[str, str]], jsonl: bytes, manifest: Path, manifest_sha256: str, evalset_meta: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "rows": len(rows),
        "evalset_manifest": display_path(manifest),
        "evalset_manifest_sha256": manifest_sha256,
        "keys": list(KEYS),
        "jsonl_sha256": _sha256_bytes(jsonl),
        "dataset_revision": evalset_meta.get("dataset_revision"),
        "description": DESCRIPTION_TEMPLATE.format(rows=len(rows), coverage=coverage_text(evalset_meta)),
    }


def render_meta(meta: Mapping[str, Any]) -> bytes:
    return (json.dumps(meta, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def meta_path(out: Path) -> Path:
    return out.with_name(out.stem + ".meta.json")


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def check_out(out: Path, data_dir: Path | None = None) -> Path:
    """Resolve ``out`` and require it inside the git-ignored data tree (N1)."""
    root = (data_dir or DATA_DIR).resolve()
    resolved = Path(os.path.abspath(out if out.is_absolute() else Path.cwd() / out))
    resolved = resolved.parent.resolve() / resolved.name
    if not resolved.is_relative_to(root) or resolved == root:
        raise SweetimeError(f"--out must be inside the git-ignored data directory {display_path(root)}/, got {out}")
    if resolved.suffix != ".jsonl":
        raise SweetimeError(f"--out must end with .jsonl, got {out}")
    return resolved


def export(config: Path, out: Path, data_dir: Path | None = None) -> tuple[Path, Path, int]:
    """Write the JSONL and its meta; return both paths and the row count."""
    target = check_out(out, data_dir)
    if not Path(config).is_file():
        raise SweetimeError(f"config file not found: {config}")
    try:
        cfg = load_evalset_config(config)
    except (ConfigError, yaml.YAMLError) as exc:
        raise SweetimeError(f"{config}: {exc}") from exc
    if not cfg.normalization_table.is_file():
        raise SweetimeError(f"normalization table not found: {cfg.normalization_table}")
    try:
        records, evalset_meta, manifest_sha256 = load_inputs(cfg)
    except EvalError as exc:
        raise SweetimeError(str(exc)) from exc
    _log(f"read {len(records)} eval-set rows matching {display_path(cfg.manifest)}")
    normalizer = load_normalizer(cfg.normalization_table)
    rows = export_rows(records, normalizer)
    jsonl = render_jsonl(rows)
    meta = build_meta(rows, jsonl, cfg.manifest, manifest_sha256, evalset_meta)
    target_meta = meta_path(target)
    _atomic_write(target, jsonl)
    _atomic_write(target_meta, render_meta(meta))
    _log(f"wrote {len(rows)} rows to {display_path(target)} and {display_path(target_meta)}")
    return target, target_meta, len(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lattice_scorer.sweetime",
        description="Export the fixed eval set as JSONL (left_context, input, output, reading) for sweet-ime.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="default: configs/evalset.yaml")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="default: data/sweetime/m002-eval.jsonl")
    args = parser.parse_args(argv)
    try:
        export(args.config, args.out)
    except SweetimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
