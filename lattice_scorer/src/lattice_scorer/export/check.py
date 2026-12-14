"""onnxruntime vs PyTorch parity and single-thread latency of the spec §10.2 graphs (INTENT SC3, SC5, E2, E10, N3).

Usage (from the ``lattice_scorer`` directory)::

    uv run python -m lattice_scorer.export.check --checkpoint CK --onnx-dir DIR --out-dir OUT \\
        [--config configs/export-check.yaml] [--mozc-dir data/mozc] [--testvectors TVDIR] [--skip-latency]

``DIR`` holds ``cand_encoder.onnx``, ``scorer.onnx`` and ``attachment.json``
written by ``export.py`` from ``CK``. Parity rows (``PARITY_KEYS``):

- ``cand_encoder``: ``cand_encoder.onnx`` vs the first ``cand_hidden``
  columns of ``LatticeScorer.candidate_vectors``;
- ``scorer``: ``scorer.onnx`` fed the PyTorch ``cand_vec`` and *raw* Mozc
  costs vs ``LatticeScorer.forward(build_batch(...))`` node scores (BOS/EOS
  included), which standardizes the costs in featurization;
- ``chain``: ``cand_encoder.onnx`` output into ``scorer.onnx`` vs the same
  reference;
- ``testvector`` (with ``--testvectors``): the chain on each ``*.json.gz``
  file's ``onnx_inputs`` (gunzip, then UTF-8 JSON) vs its ``node_scores``.

Cases are the seeded synthetic lattices of ``configs/export-check.yaml``
(``N = 1``, ``N = 2``, ``L = 97``, ``N >= 1000`` and more, none equal to the
export example; E2, N3). The ``N = 1`` case has no BOS/EOS, so no
``Lattice`` exists for it and its reference is the PyTorch graph module
(``graph-eager``). Every reference runs on CPU in fp32 under
``torch.no_grad()`` with autocast disabled (E10). Latency rows
(``CHECK_LATENCY_KEYS``) time each graph separately with onnxruntime on one
thread (``evaluation.latency.ort_session``) on Mozc lattices of the
configured hand-written readings of 10/20/40 characters; only
``session.run`` is inside ``time.perf_counter``; p50/p95 are nearest-rank.

``check.json`` and ``check.md`` (``render_markdown``) are written atomically
into ``OUT``, which must lie inside the git-ignored ``data/`` (``DATA_DIR``).
Exit 0 when every parity row is within ``PARITY_TOLERANCE`` (1e-4), 1 when
any row is not (both files still written with ``pass: false``), 2 with
``error: ...`` for a missing input, a bad config, an ``h_last`` checkpoint,
an attachment or testvector whose checkpoint sha256 differs from ``CK``, or
``OUT`` outside ``data/``. There is no device option: everything runs on CPU.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import yaml

from lattice_scorer.crf.packed import pack_sample
from lattice_scorer.dict.loader import ConnectionMatrix
from lattice_scorer.evalset.config import PROJECT_DIR, display_path
from lattice_scorer.evaluation.latency import INTRA_OP_NUM_THREADS, PARITY_TOLERANCE, nearest_rank, ort_session
from lattice_scorer.export import ATTACHMENT_FILE, CAND_ENCODER_FILE, EXPORT_EXAMPLE, SCORER_FILE, dim_params
from lattice_scorer.export.graphs import build_graphs
from lattice_scorer.export.inputs import (
    CAND_OUTPUT,
    MAX_CONTEXT_CHARS,
    MAX_READING_CHARS,
    MAX_TOKENS,
    SCORER_OUTPUT,
    SpecInputs,
    spec_inputs,
)
from lattice_scorer.lattice.node import Lattice, Node
from lattice_scorer.model import LatticeScorer, ModelItem, build_batch
from lattice_scorer.training import LoadedModel, load_checkpoint_model
from lattice_scorer.training.checkpoint import CheckpointError

DATA_DIR = PROJECT_DIR / "data"
DEFAULT_CONFIG = PROJECT_DIR / "configs" / "export-check.yaml"
DEFAULT_MOZC_DIR = PROJECT_DIR / "data" / "mozc"
EVALSET_CONFIG = PROJECT_DIR / "configs" / "evalset.yaml"

CHECK_JSON = "check.json"
CHECK_MD = "check.md"
REFERENCE = "pytorch-cpu-fp32"
LATENCY_LENGTHS: tuple[int, ...] = (10, 20, 40)
PARITY_KEYS: tuple[str, ...] = ("graph", "case", "L", "N", "S", "raw_cost", "reference", "max_abs_diff", "pass")
CHECK_LATENCY_KEYS: tuple[str, ...] = (
    "graph",
    "target_length",
    "reading_length",
    "num_nodes",
    "L",
    "p50_ms",
    "p95_ms",
    "warmup",
    "repeats",
    "intra_op_num_threads",
)
CHECK_METADATA_KEYS: tuple[str, ...] = (
    "checkpoint",
    "checkpoint_sha256",
    "step",
    "direction",
    "alpha",
    "vocab_size",
    "cand_hidden",
    "cost_mean",
    "cost_std",
    "onnx_dir",
    "cand_encoder_sha256",
    "scorer_sha256",
    "attachment_sha256",
    "dim_params",
    "export_example",
    "config",
    "config_sha256",
    "seed",
    "testvectors",
    "latency_skipped",
    "tolerance",
    "reference",
    "torch_version",
    "onnxruntime_version",
    "intra_op_num_threads",
)
REPORT_KEYS: tuple[str, ...] = ("metadata", "parity", "latency", "pass")
PARITY_TABLE_HEADER = "| graph | case | L | N | S | raw cost | reference | max abs diff | pass |"
LATENCY_TABLE_HEADER = (
    "| graph | target length | reading length | nodes | L | p50 (ms) | p95 (ms) | warmup | repeats | threads |"
)
GRAPHS: tuple[str, ...] = ("cand_encoder", "scorer")
REFERENCES: tuple[str, ...] = ("build_batch", "graph-eager", "testvector")
REFERENCE_NOTES: dict[str, str] = {
    "build_batch": (
        "the model's own path, `LatticeScorer.forward(build_batch(...))` / `candidate_vectors` on CPU fp32, which"
        " standardizes the raw Mozc costs that the ONNX side receives"
    ),
    "graph-eager": (
        "the PyTorch graph modules that were exported, run eagerly on CPU fp32; used for the N = 1 case, which has"
        " no BOS/EOS and so no `Lattice` for `build_batch`"
    ),
    "testvector": "the testvector's committed `node_scores` (PyTorch CPU fp32 output of the generating checkpoint)",
}
TESTVECTOR_SUFFIX = ".json.gz"

__all__ = [
    "CHECK_JSON",
    "CHECK_LATENCY_KEYS",
    "CHECK_MD",
    "CHECK_METADATA_KEYS",
    "DATA_DIR",
    "LATENCY_TABLE_HEADER",
    "PARITY_KEYS",
    "PARITY_TABLE_HEADER",
    "CheckConfig",
    "CheckInputError",
    "main",
    "measure_latency",
    "render_markdown",
]


class CheckInputError(RuntimeError):
    """A missing or inconsistent input (exit 2)."""


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- config


@dataclass(frozen=True)
class Case:
    """One synthetic lattice: ``context`` characters, a ``reading`` of that length, ``spans`` span nodes."""

    name: str
    context: int
    reading: int
    spans: int
    single: bool = False
    surface: int | None = None  # cand_encoder cases: S exactly

    @property
    def L(self) -> int:  # noqa: N802 - the contract's axis name
        return min(self.context, MAX_CONTEXT_CHARS) + 1 + self.reading

    @property
    def N(self) -> int:  # noqa: N802
        return self.spans if self.single else self.spans + 2


@dataclass(frozen=True)
class Synthetic:
    max_span: int
    max_surface: int
    cost_min: int
    cost_max: int
    unk_fraction: float
    unk_costs: tuple[int, ...]


@dataclass(frozen=True)
class CheckConfig:
    path: Path
    seed: int
    synthetic: Synthetic
    cases: tuple[Case, ...]
    cand_cases: tuple[Case, ...]
    warmup: int
    repeats: int
    readings: dict[int, str]


def _int(raw: Mapping[str, Any], key: str, where: str, minimum: int | None = None) -> int:
    value = raw.get(key) if isinstance(raw, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, int):
        raise CheckInputError(f"config {where}{key} must be an integer, got {value!r}")
    if minimum is not None and value < minimum:
        raise CheckInputError(f"config {where}{key} must be >= {minimum}, got {value}")
    return value


def _is_hiragana(text: str) -> bool:
    return all("ぁ" <= c <= "ゖ" or c == "ー" for c in text)


def _case(raw: Any, where: str, cand: bool, synthetic: Synthetic) -> Case:
    if not isinstance(raw, Mapping):
        raise CheckInputError(f"config {where} must be a mapping")
    name = raw.get("name")
    if not isinstance(name, str) or not name:
        raise CheckInputError(f"config {where}name must be a non-empty string")
    single = raw.get("single", False)
    if not isinstance(single, bool):
        raise CheckInputError(f"config {where}single must be true or false")
    case = Case(
        name=name,
        context=_int(raw, "context", where, 0),
        reading=_int(raw, "reading", where, 0),
        spans=_int(raw, "spans", where, 0),
        single=single,
        surface=_int(raw, "surface", where, 1) if cand else None,
    )
    if case.reading > MAX_READING_CHARS:
        raise CheckInputError(f"config {where}reading must be <= {MAX_READING_CHARS}, got {case.reading}")
    if single:
        if case.spans != 1 or not 1 <= case.reading <= synthetic.max_span:
            raise CheckInputError(f"config {where}: a single case needs spans 1 and reading 1..{synthetic.max_span}")
    elif case.spans < case.reading:
        raise CheckInputError(f"config {where}: spans ({case.spans}) must cover every reading position ({case.reading})")
    if cand and case.surface is not None and case.surface > synthetic.max_surface:
        raise CheckInputError(f"config {where}surface must be <= {synthetic.max_surface}")
    if cand and case.spans == 0:
        raise CheckInputError(f"config {where}: a cand_encoder case needs at least one span node")
    return case


def load_config(path: Path) -> CheckConfig:
    """Read and validate the check config; ``CheckInputError`` naming the bad key or the missing boundary case."""
    path = Path(path)
    if not path.is_file():
        raise CheckInputError(f"config not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise CheckInputError(f"cannot read config {path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise CheckInputError(f"config {path} must be a mapping")
    seed = _int(raw, "seed", "")
    syn = raw.get("synthetic")
    if not isinstance(syn, Mapping):
        raise CheckInputError("config synthetic must be a mapping")
    unk_fraction = syn.get("unk_fraction")
    if isinstance(unk_fraction, bool) or not isinstance(unk_fraction, (int, float)) or not 0 <= unk_fraction <= 1:
        raise CheckInputError(f"config synthetic.unk_fraction must be in [0, 1], got {unk_fraction!r}")
    unk_costs = syn.get("unk_costs")
    if not isinstance(unk_costs, list) or not unk_costs or not all(isinstance(c, int) and not isinstance(c, bool) for c in unk_costs):
        raise CheckInputError("config synthetic.unk_costs must be a non-empty list of integers")
    synthetic = Synthetic(
        max_span=_int(syn, "max_span", "synthetic.", 1),
        max_surface=_int(syn, "max_surface", "synthetic.", 1),
        cost_min=_int(syn, "cost_min", "synthetic."),
        cost_max=_int(syn, "cost_max", "synthetic."),
        unk_fraction=float(unk_fraction),
        unk_costs=tuple(unk_costs),
    )
    if synthetic.cost_max < synthetic.cost_min:
        raise CheckInputError("config synthetic.cost_max must be >= cost_min")

    def case_list(key: str, cand: bool) -> tuple[Case, ...]:
        items = raw.get(key)
        if not isinstance(items, list) or not items:
            raise CheckInputError(f"config {key} must be a non-empty list")
        cases = tuple(_case(item, f"{key}[{i}].", cand, synthetic) for i, item in enumerate(items))
        names = [c.name for c in cases]
        if len(set(names)) != len(names):
            raise CheckInputError(f"config {key} has duplicate case names")
        return cases

    cases = case_list("cases", cand=False)
    cand_cases = case_list("cand_encoder_cases", cand=True)

    scorer_example = (EXPORT_EXAMPLE["scorer"]["L"], EXPORT_EXAMPLE["scorer"]["N"])
    cand_example = (EXPORT_EXAMPLE["cand_encoder"]["N"], EXPORT_EXAMPLE["cand_encoder"]["S"])
    for case in cases:
        if (case.L, case.N) == scorer_example:
            raise CheckInputError(f"config case {case.name} equals the export example (L, N) = {scorer_example}")
    for case in cand_cases:
        if (case.N, case.surface) == cand_example:
            raise CheckInputError(f"config cand_encoder case {case.name} equals the export example (N, S) = {cand_example}")
    required = {
        "N = 1": any(c.N == 1 for c in cases),
        "N = 2": any(c.N == 2 for c in cases),
        f"L = {MAX_TOKENS}": any(c.L == MAX_TOKENS for c in cases),
        "N >= 1000": any(c.N >= 1000 for c in cases),
        "no left context": any(c.context == 0 and c.reading > 0 for c in cases),
        "cand_encoder N = 1, S = 1": any(c.N == 1 and c.surface == 1 for c in cand_cases),
        "cand_encoder S = 16": any(c.surface == 16 for c in cand_cases),
    }
    missing = [name for name, present in required.items() if not present]
    if missing:
        raise CheckInputError(f"config {path.name} lacks the required boundary case(s): {', '.join(missing)}")
    if len({(c.N, c.surface) for c in cand_cases}) < 2:
        raise CheckInputError("config cand_encoder_cases needs several (N, S)")

    lat = raw.get("latency")
    if not isinstance(lat, Mapping):
        raise CheckInputError("config latency must be a mapping")
    warmup = _int(lat, "warmup", "latency.", 0)
    repeats = _int(lat, "repeats", "latency.", 1)
    readings_raw = lat.get("readings")
    if not isinstance(readings_raw, Mapping) or sorted(readings_raw) != sorted(LATENCY_LENGTHS):
        raise CheckInputError(f"config latency.readings must map exactly {list(LATENCY_LENGTHS)} to readings")
    readings: dict[int, str] = {}
    for target in LATENCY_LENGTHS:
        text = readings_raw[target]
        if not isinstance(text, str) or len(text) != target or not _is_hiragana(text):
            raise CheckInputError(f"config latency.readings.{target} must be {target} hiragana characters, got {text!r}")
        readings[target] = text
    return CheckConfig(path, seed, synthetic, cases, cand_cases, warmup, repeats, readings)


# --------------------------------------------------------------------------- synthetic inputs


def _rng(seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(name.encode("utf-8"))])


def synthetic_case(case: Case, cfg: CheckConfig, chars: Sequence[str], num_pos: int) -> tuple[str, str, list[Node]]:
    """``(left_context, reading, nodes)``; ``nodes`` includes BOS/EOS unless ``case.single``."""
    syn = cfg.synthetic
    rng = _rng(cfg.seed, case.name)
    pick = lambda k: "".join(chars[i] for i in rng.integers(0, len(chars), size=k))  # noqa: E731
    context = pick(case.context)
    reading = pick(case.reading)
    r = case.reading
    if case.single:
        spans = [(0, r)]
    else:
        spans = [(s, s + 1) for s in range(r)]
        while len(spans) < case.spans:
            s = int(rng.integers(0, r))
            spans.append((s, s + int(rng.integers(1, min(syn.max_span, r - s) + 1))))
        spans.sort()
    max_surface = case.surface or syn.max_surface
    forced = int(rng.integers(0, len(spans))) if case.surface is not None and spans else -1
    nodes = []
    for i, (s, e) in enumerate(spans):
        length = max_surface if i == forced else int(rng.integers(1, max_surface + 1))
        unk = bool(rng.random() < syn.unk_fraction)
        if unk:
            pos = int(rng.integers(0, num_pos))
            lid = rid = pos
            cost = int(syn.unk_costs[int(rng.integers(0, len(syn.unk_costs)))])
        else:
            lid, rid = (int(x) for x in rng.integers(0, num_pos, size=2))
            cost = int(rng.integers(syn.cost_min, syn.cost_max + 1))
        nodes.append(Node(s, e, pick(length), lid, rid, cost, int(unk)))
    if not case.single:
        nodes = [Node(0, 0, "", 0, 0, 0, 0), *nodes, Node(r, r, "", 0, 0, 0, 0)]
    return context, reading, nodes


def _num_pos(model: LatticeScorer) -> int:
    return int(model.candidate_encoder.lid_embedding.num_embeddings)


def _zero_connection(num_pos: int) -> ConnectionMatrix:
    return ConnectionMatrix(np.zeros((num_pos, num_pos), dtype=np.int16))


def _ctx_max_len(loaded: LoadedModel) -> int:
    return int(loaded.model_config.ctx_max_len)


def reference_scores(loaded: LoadedModel, context: str, lattice: Lattice) -> tuple[np.ndarray, np.ndarray]:
    """``(cand_vec [N, D], node_scores [N])`` of ``LatticeScorer`` on ``build_batch`` (CPU fp32, no autocast)."""
    model = loaded.model
    item = ModelItem(left_context=context, reading=lattice.reading, packed=pack_sample(lattice, _zero_connection(_num_pos(model))))
    batch = build_batch([item], loaded.vocab, loaded.cost_stats, _ctx_max_len(loaded))
    with torch.no_grad(), torch.autocast("cpu", enabled=False):
        cand = model.candidate_vectors(batch)[:, : loaded.model_config.cand_hidden]
        node_scores, _ = model(batch)
    return cand.float().numpy(), node_scores.float().numpy()


def _tensors(feed: Mapping[str, np.ndarray]) -> list[torch.Tensor]:
    return [torch.from_numpy(np.ascontiguousarray(v)) for v in feed.values()]


def eager_scores(graphs: tuple[Any, Any], inputs: SpecInputs) -> tuple[np.ndarray, np.ndarray]:
    """``(cand_vec, node_score)`` of the PyTorch graph modules (CPU fp32, no autocast)."""
    cand_graph, scorer_graph = graphs
    with torch.no_grad(), torch.autocast("cpu", enabled=False):
        cand = cand_graph(*_tensors(inputs.cand_feed())).float()
        scores = scorer_graph(*_tensors(inputs.scorer_feed(cand.numpy()))).float()
    return cand.numpy(), scores.numpy()


def max_abs_diff(got: np.ndarray, expected: np.ndarray) -> float | None:
    """Max |got - expected| in float64; ``None`` for a shape mismatch or a non-finite difference."""
    got = np.asarray(got, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    if got.shape != expected.shape:
        return None
    if expected.size == 0:
        return 0.0
    diff = float(np.max(np.abs(got - expected)))
    return diff if math.isfinite(diff) else None


def _row(graph: str, case: str, inputs: SpecInputs, raw_cost: bool | None, reference: str, diff: float | None) -> dict[str, Any]:
    n = int(inputs.node_start.shape[0])
    s = int(inputs.surface_ids.shape[1])
    length = None if graph == "cand_encoder" else int(inputs.tokens.shape[0])
    ok = diff is not None and diff <= PARITY_TOLERANCE
    values = {
        "graph": graph,
        "case": case,
        "L": length,
        "N": n,
        "S": s,
        "raw_cost": raw_cost,
        "reference": reference,
        "max_abs_diff": diff,
        "pass": bool(ok),
    }
    return {k: values[k] for k in PARITY_KEYS}


@dataclass
class Sessions:
    cand: Any
    scorer: Any

    def cand_vec(self, inputs: SpecInputs) -> np.ndarray:
        (out,) = self.cand.run([CAND_OUTPUT], inputs.cand_feed())
        return out

    def scores(self, inputs: SpecInputs, cand_vec: np.ndarray) -> np.ndarray:
        feed = inputs.scorer_feed(cand_vec)
        if feed["node_cost"].dtype != np.float32 or not np.array_equal(feed["node_cost"], inputs.node_cost):
            raise AssertionError("scorer.onnx must be fed the raw node costs")
        (out,) = self.scorer.run([SCORER_OUTPUT], feed)
        return out


def case_inputs(case: Case, cfg: CheckConfig, loaded: LoadedModel) -> tuple[SpecInputs, str, Lattice | None, str]:
    """``(inputs, left_context, lattice or None, reference)`` of one synthetic case."""
    chars = loaded.vocab.chars
    if not chars:
        raise CheckInputError("the checkpoint vocabulary has no characters")
    context, reading, nodes = synthetic_case(case, cfg, chars, _num_pos(loaded.model))
    max_reading = int(loaded.model_config.max_reading_len)
    if case.single:
        lattice_like = SimpleNamespace(reading=reading, nodes=nodes)
        return spec_inputs(context, lattice_like, loaded.vocab, _ctx_max_len(loaded), max_reading), context, None, "graph-eager"  # type: ignore[arg-type]
    lattice = Lattice(reading, nodes)
    return spec_inputs(context, lattice, loaded.vocab, _ctx_max_len(loaded), max_reading), context, lattice, "build_batch"


def parity_rows(
    loaded: LoadedModel, sessions: Sessions, cfg: CheckConfig, testvectors: Sequence[tuple[str, SpecInputs, np.ndarray]] = ()
) -> list[dict[str, Any]]:
    """Every parity row: cand_encoder cases, then scorer, chain, and testvector rows."""
    graphs = build_graphs(loaded)
    rows: list[dict[str, Any]] = []
    for case in cfg.cand_cases:
        inputs, context, lattice, reference = case_inputs(case, cfg, loaded)
        if lattice is None:
            expected, _ = eager_scores(graphs, inputs)
        else:
            expected, _ = reference_scores(loaded, context, lattice)
        rows.append(_row("cand_encoder", case.name, inputs, None, reference, max_abs_diff(sessions.cand_vec(inputs), expected)))
    scorer_rows, chain_rows = [], []
    for case in cfg.cases:
        inputs, context, lattice, reference = case_inputs(case, cfg, loaded)
        if lattice is None:
            torch_cand, expected = eager_scores(graphs, inputs)
        else:
            torch_cand, expected = reference_scores(loaded, context, lattice)
        got = sessions.scores(inputs, torch_cand)
        scorer_rows.append(_row("scorer", case.name, inputs, True, reference, max_abs_diff(got, expected)))
        chained = sessions.scores(inputs, sessions.cand_vec(inputs))
        chain_rows.append(_row("chain", case.name, inputs, True, reference, max_abs_diff(chained, expected)))
    rows += scorer_rows + chain_rows
    for name, inputs, expected in testvectors:
        got = sessions.scores(inputs, sessions.cand_vec(inputs))
        rows.append(_row("testvector", name, inputs, True, "testvector", max_abs_diff(got, expected)))
    return rows


# --------------------------------------------------------------------------- testvectors


_TV_INT = ("tokens", "node_start", "node_end", "node_lid", "node_rid", "surface_ids", "surface_len")
_TV_FLOAT = ("node_cost", "node_unk")


def load_testvectors(tv_dir: Path, checkpoint_sha256: str) -> list[tuple[str, SpecInputs, np.ndarray]]:
    """``(file id, inputs, node_scores)`` per ``*.json.gz`` in sorted order; ``CheckInputError`` on a bad or foreign file.

    Each file is gunzipped, then read as UTF-8 JSON; the id is the file name without ``.json.gz``.
    """
    tv_dir = Path(tv_dir)
    if not tv_dir.is_dir():
        raise CheckInputError(f"testvectors directory not found: {tv_dir}")
    files = sorted(tv_dir.glob(f"*{TESTVECTOR_SUFFIX}"))
    if not files:
        raise CheckInputError(f"no *{TESTVECTOR_SUFFIX} testvectors in {tv_dir}")
    out = []
    for path in files:
        try:
            data = json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
            sha = data["model"]["checkpoint_sha256"]
            oi = data["onnx_inputs"]
            fields: dict[str, np.ndarray] = {k: np.asarray(oi[k], dtype=np.int64) for k in _TV_INT}
            fields.update({k: np.asarray(oi[k], dtype=np.float32) for k in _TV_FLOAT})
            fields["read_offset"] = np.asarray(int(oi["read_offset"]), dtype=np.int64)
            scores = np.asarray(data["node_scores"], dtype=np.float64)
        except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError) as exc:
            raise CheckInputError(f"cannot read testvector {path.name}: {type(exc).__name__}: {exc}") from exc
        if sha != checkpoint_sha256:
            raise CheckInputError(
                f"testvector {path.name}: model.checkpoint_sha256 {sha} differs from the checkpoint sha256 {checkpoint_sha256}"
            )
        if fields["surface_ids"].ndim != 2:
            fields["surface_ids"] = fields["surface_ids"].reshape(len(fields["surface_len"]), -1)
        out.append((path.name[: -len(TESTVECTOR_SUFFIX)], SpecInputs(**fields), scores))
    return out


# --------------------------------------------------------------------------- latency


def latency_lattices(readings: Mapping[int, str], mozc_dir: Path) -> list[tuple[int, Lattice]]:
    """``(target_length, lattice)`` of each hand-written reading with the pinned Mozc dictionary and evalset settings."""
    from lattice_scorer.dict.loader import CONNECTION_FILE, DICTIONARY_FILES, ID_DEF_FILE, UNKNOWN_POS_LABEL, load_mozc
    from lattice_scorer.evalset.config import ConfigError, load_evalset_config
    from lattice_scorer.lattice.build import build_lattice
    from lattice_scorer.normalize import load_normalizer

    mozc_dir = Path(mozc_dir)
    missing = [name for name in (*DICTIONARY_FILES, CONNECTION_FILE, ID_DEF_FILE) if not (mozc_dir / name).is_file()]
    if missing:
        raise CheckInputError(
            f"Mozc files missing in {mozc_dir}: {', '.join(missing)} (run `uv run python -m lattice_scorer.dict.fetch`)"
        )
    try:
        es = load_evalset_config(EVALSET_CONFIG)
    except (OSError, ConfigError) as exc:
        raise CheckInputError(f"cannot read {EVALSET_CONFIG}: {exc}") from exc
    normalizer = load_normalizer(es.normalization_table)
    mozc = load_mozc(mozc_dir, key_normalizer=normalizer.normalize_key)
    unk = mozc.pos_id(UNKNOWN_POS_LABEL)
    if unk != es.lattice.unk_pos_id:
        raise CheckInputError(f"evalset lattice.unk_pos_id {es.lattice.unk_pos_id} != {ID_DEF_FILE} unknown POS id {unk}")
    out = []
    for target in sorted(readings):
        text = readings[target]
        reading = normalizer.normalize(text)
        if len(reading.text) != target:
            raise CheckInputError(f"latency reading {text!r} normalizes to {len(reading.text)} characters, not {target}")
        out.append((target, build_lattice(reading, text, mozc.entries, es.lattice)))
    return out


def _time(session: Any, output: str, feed: Mapping[str, np.ndarray], warmup: int, repeats: int) -> list[float]:
    for _ in range(warmup):
        session.run([output], feed)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        session.run([output], feed)
        times.append((time.perf_counter() - t0) * 1000.0)
    return sorted(times)


def measure_latency(
    sessions: Sessions, lattices: Sequence[tuple[int, Lattice]], loaded: LoadedModel, warmup: int, repeats: int
) -> list[dict[str, Any]]:
    """Single-thread p50/p95 (ms) of each graph on its own inputs per lattice (empty left context); graph-major rows."""
    if warmup < 0 or repeats < 1:
        raise ValueError(f"need warmup >= 0 and repeats >= 1, got warmup={warmup} repeats={repeats}")
    prepared = []
    for target, lattice in lattices:
        inputs = spec_inputs("", lattice, loaded.vocab, _ctx_max_len(loaded), int(loaded.model_config.max_reading_len))
        prepared.append((target, lattice, inputs, sessions.cand_vec(inputs)))
    rows = []
    for graph in GRAPHS:
        for target, lattice, inputs, cand_vec in prepared:
            if graph == "cand_encoder":
                times = _time(sessions.cand, CAND_OUTPUT, inputs.cand_feed(), warmup, repeats)
            else:
                times = _time(sessions.scorer, SCORER_OUTPUT, inputs.scorer_feed(cand_vec), warmup, repeats)
            values = {
                "graph": graph,
                "target_length": int(target),
                "reading_length": len(lattice.reading),
                "num_nodes": len(lattice.nodes),
                "L": int(inputs.tokens.shape[0]),
                "p50_ms": nearest_rank(times, 50),
                "p95_ms": nearest_rank(times, 95),
                "warmup": int(warmup),
                "repeats": int(repeats),
                "intra_op_num_threads": INTRA_OP_NUM_THREADS,
            }
            rows.append({k: values[k] for k in CHECK_LATENCY_KEYS})
    return rows


# --------------------------------------------------------------------------- report


def _cell(value: Any, key: str) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if key == "max_abs_diff":
        return f"{float(value):.3e}"
    if key in ("p50_ms", "p95_ms"):
        return f"{float(value):.3f}"
    return str(value)


def render_markdown(report: Mapping[str, Any]) -> str:
    """``check.md`` from a ``check.json`` report (metadata list, parity table, latency table, pass line)."""
    meta = report["metadata"]
    lines = ["# ONNX parity and latency check", "", "## Metadata", ""]
    for key, value in meta.items():
        shown = json.dumps(value, ensure_ascii=False) if isinstance(value, (Mapping, list, tuple)) else _cell(value, key)
        lines.append(f"- {key}: `{shown}`")
    lines += ["", f"## Parity (onnxruntime CPU vs PyTorch CPU fp32, tolerance {float(meta['tolerance']):g})", ""]
    lines.append(PARITY_TABLE_HEADER)
    lines.append("|" + "---|" * len(PARITY_KEYS))
    for row in report["parity"]:
        lines.append("| " + " | ".join(_cell(row[k], k) for k in PARITY_KEYS) + " |")
    lines += ["", "References (the `reference` column of each row):", ""]
    lines += [f"- `{name}`: {REFERENCE_NOTES[name]}" for name in REFERENCES]
    lines += ["", f"## Latency (onnxruntime CPU, {meta['intra_op_num_threads']} thread)", ""]
    if report["latency"]:
        lines.append(LATENCY_TABLE_HEADER)
        lines.append("|" + "---|" * len(CHECK_LATENCY_KEYS))
        for row in report["latency"]:
            lines.append("| " + " | ".join(_cell(row[k], k) for k in CHECK_LATENCY_KEYS) + " |")
    else:
        lines.append("Skipped (--skip-latency).")
    failed = sum(1 for row in report["parity"] if not row["pass"])
    lines.append("")
    if report["pass"]:
        lines.append(f"**Result: pass** — all {len(report['parity'])} parity rows within {float(meta['tolerance']):g}.")
    else:
        lines.append(
            f"**Result: FAIL** — {failed} of {len(report['parity'])} parity rows exceed {float(meta['tolerance']):g}."
        )
    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, text: str) -> None:
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def write_report(out_dir: Path, report: Mapping[str, Any]) -> None:
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write(out_dir / CHECK_JSON, text)
    _atomic_write(out_dir / CHECK_MD, render_markdown(json.loads(text)))


# --------------------------------------------------------------------------- CLI


def check_out_dir(out_dir: Path) -> Path:
    """The resolved ``OUT``; ``CheckInputError`` unless it lies inside ``DATA_DIR`` and is (or can be) a directory."""
    root = Path(DATA_DIR).resolve()
    target = Path(os.path.abspath(out_dir))
    target = target.parent.resolve() / target.name if target.parent.exists() else target
    if target.exists():
        target = target.resolve()
    if not target.is_relative_to(root) or target == root:
        raise CheckInputError(f"--out-dir must be inside the git-ignored data directory {display_path(root)}/, got {out_dir}")
    if target.exists() and not target.is_dir():
        raise CheckInputError(f"--out-dir is not a directory: {out_dir}")
    return target


def load_model(checkpoint: Path) -> LoadedModel:
    if not Path(checkpoint).is_file():
        raise CheckInputError(f"checkpoint not found: {checkpoint}")
    try:
        loaded = load_checkpoint_model(Path(checkpoint), torch.device("cpu"))
    except (CheckpointError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise CheckInputError(f"cannot read checkpoint {checkpoint}: {type(exc).__name__}: {exc}") from exc
    if loaded.model_config.h_last:
        raise CheckInputError(f"{checkpoint}: h_last checkpoints are outside this export (causal, h_last off only)")
    loaded.model.to(device="cpu", dtype=torch.float32).eval()
    return loaded


def onnx_files(onnx_dir: Path, checkpoint_sha256: str) -> dict[str, Path]:
    onnx_dir = Path(onnx_dir)
    paths = {"cand_encoder": onnx_dir / CAND_ENCODER_FILE, "scorer": onnx_dir / SCORER_FILE, "attachment": onnx_dir / ATTACHMENT_FILE}
    missing = [p.name for p in paths.values() if not p.is_file()]
    if missing:
        raise CheckInputError(f"missing in --onnx-dir {onnx_dir}: {', '.join(missing)}")
    try:
        data = json.loads(paths["attachment"].read_text(encoding="utf-8"))
        sha = data["checkpoint"]["sha256"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise CheckInputError(f"cannot read {paths['attachment']}: {type(exc).__name__}: {exc}") from exc
    if sha != checkpoint_sha256:
        raise CheckInputError(
            f"{ATTACHMENT_FILE}: checkpoint.sha256 {sha} differs from the checkpoint sha256 {checkpoint_sha256}"
        )
    return paths


def run(
    checkpoint: Path,
    onnx_dir: Path,
    out_dir: Path,
    config: Path = DEFAULT_CONFIG,
    mozc_dir: Path = DEFAULT_MOZC_DIR,
    testvectors: Path | None = None,
    skip_latency: bool = False,
) -> dict[str, Any]:
    """Validate every input, compute the parity and latency rows, write both files; the report."""
    import onnxruntime

    target = check_out_dir(out_dir)
    cfg = load_config(config)
    loaded = load_model(checkpoint)
    ck_sha = _sha256(Path(checkpoint))
    paths = onnx_files(onnx_dir, ck_sha)
    vectors = load_testvectors(testvectors, ck_sha) if testvectors is not None else []
    lattices = [] if skip_latency else latency_lattices(cfg.readings, mozc_dir)

    sessions = Sessions(ort_session(paths["cand_encoder"]), ort_session(paths["scorer"]))
    _log(f"checkpoint {display_path(Path(checkpoint))}: step {loaded.step}; parity over {len(cfg.cand_cases) + 2 * len(cfg.cases) + len(vectors)} rows")
    parity = parity_rows(loaded, sessions, cfg, vectors)
    latency = [] if skip_latency else measure_latency(sessions, lattices, loaded, cfg.warmup, cfg.repeats)

    meta_values: dict[str, Any] = {
        "checkpoint": display_path(Path(checkpoint)),
        "checkpoint_sha256": ck_sha,
        "step": int(loaded.step),
        "direction": loaded.model_config.direction,
        "alpha": float(loaded.model.alpha.detach().float().item()),
        "vocab_size": len(loaded.vocab),
        "cand_hidden": int(loaded.model_config.cand_hidden),
        "cost_mean": float(loaded.cost_stats.mean),
        "cost_std": float(loaded.cost_stats.std),
        "onnx_dir": display_path(Path(onnx_dir)),
        "cand_encoder_sha256": _sha256(paths["cand_encoder"]),
        "scorer_sha256": _sha256(paths["scorer"]),
        "attachment_sha256": _sha256(paths["attachment"]),
        "dim_params": {
            "cand_encoder": {k: list(v) for k, v in dim_params(paths["cand_encoder"]).items()},
            "scorer": {k: list(v) for k, v in dim_params(paths["scorer"]).items()},
        },
        "export_example": json.loads(json.dumps(EXPORT_EXAMPLE)),
        "config": display_path(Path(config)),
        "config_sha256": _sha256(Path(config)),
        "seed": cfg.seed,
        "testvectors": None if testvectors is None else display_path(Path(testvectors)),
        "latency_skipped": bool(skip_latency),
        "tolerance": float(PARITY_TOLERANCE),
        "reference": REFERENCE,
        "torch_version": str(torch.__version__),
        "onnxruntime_version": str(onnxruntime.__version__),
        "intra_op_num_threads": INTRA_OP_NUM_THREADS,
    }
    report = {
        "metadata": {k: meta_values[k] for k in CHECK_METADATA_KEYS},
        "parity": parity,
        "latency": latency,
        "pass": all(row["pass"] for row in parity),
    }
    write_report(target, report)
    for name in (CHECK_JSON, CHECK_MD):
        _log(f"wrote {display_path(target / name)}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lattice_scorer.export.check",
        description="Tabulate onnxruntime CPU vs PyTorch CPU fp32 parity and single-thread latency of the exported graphs.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="the checkpoint.pt the graphs were exported from")
    parser.add_argument("--onnx-dir", type=Path, required=True, help="directory with cand_encoder.onnx, scorer.onnx, attachment.json")
    parser.add_argument("--out-dir", type=Path, required=True, help="output directory inside data/ (git-ignored)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="case grid and latency readings")
    parser.add_argument("--mozc-dir", type=Path, default=DEFAULT_MOZC_DIR, help="pinned Mozc dictionary (latency lattices)")
    parser.add_argument("--testvectors", type=Path, default=None, help="directory of *.json.gz testvectors to add as rows")
    parser.add_argument("--skip-latency", action="store_true", help="omit the latency rows (and Mozc); offline tests only")
    args = parser.parse_args(argv)
    try:
        report = run(args.checkpoint, args.onnx_dir, args.out_dir, args.config, args.mozc_dir, args.testvectors, args.skip_latency)
    except CheckInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not report["pass"]:
        failed = [f"{r['graph']}/{r['case']}" for r in report["parity"] if not r["pass"]]
        print(f"error: parity above {PARITY_TOLERANCE:g}: {', '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
