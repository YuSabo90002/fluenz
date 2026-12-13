"""Real-size timing of the batched torch forward and the reference CRF (spec §12 M2).

Usage (from the ``lattice_scorer`` directory)::

    uv run python -m lattice_scorer.crf.timing [--mozc-dir data/mozc] --out-dir DIR

Loads the pinned Mozc dictionary with the default normalization table and the
M001 lattice settings of ``configs/coverage.yaml`` (``lattice`` section; the
unknown POS id must match ``UNKNOWN_POS_LABEL`` in the loaded id.def), builds
one lattice for each fixed hiragana reading in ``READINGS`` (lengths 10, 20,
40, 60; no dataset text, no network), scores it with
``neural_free_scores(..., beta=1.0, alpha=1.0)``, and times per-lattice
medians in milliseconds:

- ``batched_forward_ms``: ``batched_log_partition`` over a batch of
  ``BATCH_SIZE`` copies of the lattice (packing and score gathering are done
  once beforehand and excluded), divided by the batch size.
- ``reference_forward_ms`` / ``reference_viterbi_ms`` /
  ``reference_nbest10_ms``: ``reference.log_partition``, ``reference.viterbi``
  and ``reference.nbest(n=10)`` on one lattice.

``max_rel_log_z_diff`` is the largest ``|batched - reference| / |reference|``
over the batch, batched fp32 against reference float64. Writes
``timing.json`` and ``timing.md`` into DIR (format: ``TABLE_HEADER``, a
separator, one row per reading length, then ``- key: value`` metadata).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import yaml

from lattice_scorer.crf import reference
from lattice_scorer.crf.batched import batched_log_partition, neural_free_batch_scores, pack_lattices
from lattice_scorer.crf.scores import neural_free_scores
from lattice_scorer.dict.fetch import MOZC_COMMIT
from lattice_scorer.dict.loader import UNKNOWN_POS_LABEL, MozcDict, load_mozc
from lattice_scorer.lattice.build import LatticeConfig, build_lattice
from lattice_scorer.lattice.node import Lattice
from lattice_scorer.normalize import Normalizer, load_normalizer

PROJECT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_MOZC_DIR = PROJECT_DIR / "data" / "mozc"
LATTICE_CONFIG_PATH = PROJECT_DIR / "configs" / "coverage.yaml"

TABLE_HEADER = (
    "| reading_length | nodes | edges | batch_size | batched_forward_ms | reference_forward_ms "
    "| reference_viterbi_ms | reference_nbest10_ms | max_rel_log_z_diff |"
)
COLUMNS = (
    "reading_length",
    "nodes",
    "edges",
    "batch_size",
    "batched_forward_ms",
    "reference_forward_ms",
    "reference_viterbi_ms",
    "reference_nbest10_ms",
    "max_rel_log_z_diff",
)
METADATA_KEYS = ("torch_version", "threads", "mozc_commit", "beta", "alpha")

#: Fixed hiragana readings, keyed by length in code points.
READINGS: dict[int, str] = {
    10: "きょうはいいてんきだ",
    20: "あしたはともだちとえいがをみにいきますね",
    40: "わたしはまいあさしちじにおきてあさごはんをたべてからでんしゃでかいしゃにいきます",
    60: "きのうかいぎではらいねんどのよさんについてはなしあいましたがけつろんはでずにらいしゅうもういちどあつまることになりました",
}
BETA = 1.0
ALPHA = 1.0
BATCH_SIZE = 8
NBEST_N = 10
BATCHED_REPEATS = 20
REFERENCE_REPEATS = 3

_LATTICE_KEYS = ("max_word_len", "topk_per_span", "unk_max_len", "unk_pos_id", "unk_char_cost", "identity_cost", "unk_span_cost")


def load_lattice_config(mozc: MozcDict, path: Path = LATTICE_CONFIG_PATH) -> LatticeConfig:
    """M001 lattice settings from the ``lattice`` section of coverage.yaml, checked against id.def."""
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    section = raw["lattice"]
    config = LatticeConfig(**{k: section[k] for k in _LATTICE_KEYS})
    expected = mozc.pos_id(UNKNOWN_POS_LABEL)
    if config.unk_pos_id != expected:
        raise ValueError(f"unk_pos_id {config.unk_pos_id} != id.def id {expected} of {UNKNOWN_POS_LABEL!r}")
    return config


def load_resources(mozc_dir: Path) -> tuple[Normalizer, MozcDict, LatticeConfig]:
    normalizer = load_normalizer()
    mozc = load_mozc(mozc_dir, key_normalizer=normalizer.normalize_key)
    return normalizer, mozc, load_lattice_config(mozc)


def build_reading_lattice(reading: str, normalizer: Normalizer, mozc: MozcDict, config: LatticeConfig) -> Lattice:
    normalized = normalizer.normalize(reading)
    if normalized.text != reading:
        raise ValueError(f"timing reading changes under normalization: {reading!r}")
    return build_lattice(normalized, reading, mozc.entries, config)


def _median_ms(fn: Callable[[], Any], repeats: int, divisor: int = 1) -> float:
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000.0 / divisor)
    return statistics.median(times)


def time_reading(lattice: Lattice, mozc: MozcDict) -> dict[str, Any]:
    scores = neural_free_scores(lattice, mozc.connection, beta=BETA, alpha=ALPHA)
    batch = pack_lattices([lattice] * BATCH_SIZE)
    node, edge = neural_free_batch_scores(batch, mozc.connection, beta=BETA, alpha=ALPHA)
    with torch.no_grad():
        batched = batched_log_partition(batch, node, edge)  # warm-up and agreement check
        batched_ms = _median_ms(lambda: batched_log_partition(batch, node, edge), BATCHED_REPEATS, BATCH_SIZE)
    ref = reference.log_partition(lattice, scores)
    rel = max(abs(float(v) - ref) / abs(ref) for v in batched.tolist())
    return {
        "reading_length": len(lattice.reading),
        "nodes": len(lattice.nodes),
        "edges": batch.num_edges // BATCH_SIZE,
        "batch_size": BATCH_SIZE,
        "batched_forward_ms": batched_ms,
        "reference_forward_ms": _median_ms(lambda: reference.log_partition(lattice, scores), REFERENCE_REPEATS),
        "reference_viterbi_ms": _median_ms(lambda: reference.viterbi(lattice, scores), REFERENCE_REPEATS),
        "reference_nbest10_ms": _median_ms(lambda: reference.nbest(lattice, scores, NBEST_N), REFERENCE_REPEATS),
        "max_rel_log_z_diff": rel,
    }


def run(mozc_dir: Path) -> dict[str, Any]:
    normalizer, mozc, config = load_resources(mozc_dir)
    rows = []
    for length in sorted(READINGS):
        reading = READINGS[length]
        if len(reading) != length:
            raise AssertionError(f"reading for length {length} has length {len(reading)}")
        lattice = build_reading_lattice(reading, normalizer, mozc, config)
        rows.append(time_reading(lattice, mozc))
        print(f"timed reading length {length}", file=sys.stderr)
    metadata = {
        "torch_version": torch.__version__,
        "threads": torch.get_num_threads(),
        "mozc_commit": MOZC_COMMIT,
        "beta": BETA,
        "alpha": ALPHA,
    }
    return {"rows": rows, "metadata": metadata}


def _cell(key: str, value: Any) -> str:
    if key == "max_rel_log_z_diff":
        return f"{value:.3e}"
    if key.endswith("_ms"):
        return f"{value:.3f}"
    return str(value)


def render_markdown(result: dict[str, Any]) -> str:
    lines = [TABLE_HEADER, "|" + "|".join("---" for _ in COLUMNS) + "|"]
    for row in result["rows"]:
        lines.append("| " + " | ".join(_cell(k, row[k]) for k in COLUMNS) + " |")
    lines.append("")
    lines.extend(f"- {k}: {result['metadata'][k]}" for k in METADATA_KEYS)
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Time the batched torch lattice forward and the reference CRF.")
    parser.add_argument("--mozc-dir", type=Path, default=DEFAULT_MOZC_DIR)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if not (args.mozc_dir / "id.def").is_file():
        print(f"error: Mozc dictionary not found in {args.mozc_dir}; run python -m lattice_scorer.dict.fetch", file=sys.stderr)
        return 2
    result = run(args.mozc_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "timing.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "timing.md").write_text(render_markdown(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
