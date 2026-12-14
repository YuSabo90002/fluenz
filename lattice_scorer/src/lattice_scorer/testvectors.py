"""Spec §10.3 testvectors: hand-written sentences to deterministic JSON vectors (INTENT SC4, E6-E9, N1).

Usage (from the ``lattice_scorer`` directory)::

    uv run python -m lattice_scorer.testvectors generate --checkpoint CK --out-dir DIR \\
        [--sentences configs/testvectors.yaml] [--mozc-dir data/mozc] [--evalset-config configs/evalset.yaml]
    uv run python -m lattice_scorer.testvectors check --dir DIR [--manifest evalsets/m002/manifest.tsv]

``generate`` loads the checkpoint on CPU (an ``h_last`` checkpoint is outside
the export, exit 2), the normalizer and lattice settings of the eval set, and
Mozc (dictionary, connection matrix, POS, segmenter). Per hand-written
sentence it normalizes ``input`` into the reading, builds the lattice, scores
its nodes with ``LatticeScorer.forward(build_batch(...))`` on CPU fp32 under
``no_grad`` with one thread (BOS/EOS score 0), scores every lattice edge with
``-alpha * conn_cost`` in float64, and runs the float64 reference DP
(``lattice_scorer.crf.reference``): Viterbi, the path N-best (top
``NBEST_K``, ties by ``path_order_key``; not the evaluation's
distinct-surface N-best, E7), and the marginals. The segmenter decision of
every lattice edge is embedded as ``is_boundary`` (E8), and the §10.2 ONNX
inputs come from ``lattice_scorer.export.inputs.spec_inputs``. One file per
sentence, ``NN.json.gz``, written atomically as
``compress_vector(dump_vector(data))`` (E6, INTENT C1: compact unindented
UTF-8 JSON, fixed key order, ints as ints, floats by ``repr``, no timestamps
or paths, gzip with header mtime 0 and no file name), so regeneration in the
same environment is byte-identical.

``check`` needs neither Mozc data nor a checkpoint: it reads every
``*.json.gz`` (gunzip, then UTF-8 JSON); ``check_vector`` rebuilds
the ``Lattice``, the ``LatticeScores`` and an ``is_boundary(rid, lid)``
lookup from the JSON alone and recomputes every DP result within
``DP_TOLERANCE`` (E9); ``evalset_collisions`` compares the content hashes of
(reading, output) and (reading, N-best surface) with the eval-set manifest
(N1). Exit 0 when every file passes, 1 naming each failing file and reason,
2 for missing inputs.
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
import zlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from lattice_scorer.crf import reference
from lattice_scorer.crf.scores import LatticeScores
from lattice_scorer.lattice.node import Lattice, Node

TESTVECTOR_FORMAT = 1
TESTVECTOR_KEYS: tuple[str, ...] = (
    "format",
    "id",
    "model",
    "left_context",
    "reading",
    "output",
    "onnx_inputs",
    "nodes",
    "node_scores",
    "edges",
    "viterbi",
    "nbest",
    "marginals",
)
NBEST_K = 5
DP_TOLERANCE = 1e-9
TESTVECTOR_SUFFIX = ".json.gz"
GZIP_LEVEL = 9  # fixed so the same payload always compresses to the same bytes (E6)
GZIP_FLAG_FNAME = 0x08

MODEL_KEYS: tuple[str, ...] = ("checkpoint_sha256", "step", "alpha")
ONNX_INPUT_KEYS: tuple[str, ...] = (
    "tokens",
    "read_offset",
    "node_start",
    "node_end",
    "node_lid",
    "node_rid",
    "node_cost",
    "node_unk",
    "surface_ids",
    "surface_len",
)
NODE_KEYS: tuple[str, ...] = ("start", "end", "surface", "lid", "rid", "cost", "is_unk")
EDGE_KEYS: tuple[str, ...] = ("from", "to", "conn_cost", "edge_score", "is_boundary")
VITERBI_KEYS: tuple[str, ...] = ("path", "score")
NBEST_KEYS: tuple[str, ...] = ("path", "score", "surface")
MARGINAL_KEYS: tuple[str, ...] = ("log_z", "node", "boundary", "first_segment")
FIRST_SEGMENT_KEYS: tuple[str, ...] = ("end", "surface", "p")
SENTENCE_KEYS: tuple[str, ...] = ("id", "left_context", "input", "output")

PROJECT_DIR = Path(__file__).resolve().parents[2]  # lattice_scorer/
DEFAULT_SENTENCES = PROJECT_DIR / "configs" / "testvectors.yaml"
DEFAULT_MOZC_DIR = PROJECT_DIR / "data" / "mozc"
DEFAULT_EVALSET_CONFIG = PROJECT_DIR / "configs" / "evalset.yaml"
DEFAULT_MANIFEST = PROJECT_DIR / "evalsets" / "m002" / "manifest.tsv"
SEGMENTER_FILE = "segmenter.def"
SEP_ID = 2  # lattice_scorer.model.Vocab.SEP; kept here so ``check`` imports no torch code
PAD_ID = 0  # lattice_scorer.model.Vocab.PAD


class TestvectorError(RuntimeError):
    """A bad input to ``generate`` or ``check`` (exit 2; the message names it)."""

    __test__ = False


@dataclass(frozen=True)
class Sentence:
    id: int
    left_context: str
    input: str
    output: str


def file_name(vector_id: int) -> str:
    return f"{vector_id:02d}{TESTVECTOR_SUFFIX}"


# --------------------------------------------------------------------------- serialization


def dump_vector(data: Mapping[str, Any]) -> bytes:
    """Canonical uncompressed payload: keys in ``TESTVECTOR_KEYS`` order, UTF-8, no indentation, trailing newline."""
    missing = [k for k in TESTVECTOR_KEYS if k not in data]
    extra = [k for k in data if k not in TESTVECTOR_KEYS]
    if missing or extra:
        raise ValueError(f"testvector keys differ from TESTVECTOR_KEYS: missing {missing}, extra {extra}")
    ordered = {k: data[k] for k in TESTVECTOR_KEYS}
    return (json.dumps(ordered, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def compress_vector(payload: bytes) -> bytes:
    """Deterministic gzip of ``payload``: header mtime 0, no file name, level ``GZIP_LEVEL`` (E6)."""
    return gzip.compress(bytes(payload), compresslevel=GZIP_LEVEL, mtime=0)


def gzip_header_problems(raw: bytes) -> list[str]:
    """Problems with the gzip header of ``raw``: a non-zero mtime or a stored file name (E6)."""
    if len(raw) < 10 or raw[:2] != b"\x1f\x8b":
        return ["file: not a gzip file"]
    problems = []
    mtime = int.from_bytes(raw[4:8], "little")
    if mtime != 0:
        problems.append(f"file: gzip header mtime is {mtime}, not 0")
    if raw[3] & GZIP_FLAG_FNAME:
        problems.append("file: gzip header carries a file name")
    return problems


def read_payload(path: Path) -> bytes:
    """The decompressed payload of one ``.json.gz`` testvector (``OSError``/``EOFError`` if it does not gunzip)."""
    return gzip.decompress(Path(path).read_bytes())


def read_vector(path: Path) -> dict[str, Any]:
    """One testvector: gunzip, then UTF-8 JSON."""
    return json.loads(read_payload(path).decode("utf-8"))


def write_atomic(path: Path, content: bytes) -> None:
    path = Path(path)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# --------------------------------------------------------------------------- DP from numbers


def lattice_edges(lattice: Lattice) -> list[tuple[int, int]]:
    """Every lattice edge ``(a, b)``, ``b`` in ``starting_at(nodes[a].end)``, sorted by ``(a, b)``."""
    eos = lattice.eos
    edges = []
    for a, node in enumerate(lattice.nodes):
        if a == eos:
            continue
        edges.extend((a, b) for b in lattice.starting_at(node.end))
    return sorted(edges)


def path_surface(lattice: Lattice, path: Sequence[int]) -> str:
    return "".join(lattice.nodes[i].surface for i in path)


def dp_results(
    lattice: Lattice,
    node_scores: Sequence[float],
    edge_scores: Mapping[tuple[int, int], float],
    is_boundary: Callable[[int, int], bool],
) -> dict[str, Any]:
    """``viterbi``, ``nbest`` and ``marginals`` JSON values from the float64 reference DP."""

    def edge(a: int, b: int) -> float:
        return edge_scores[(a, b)]

    scores = LatticeScores(node=tuple(float(s) for s in node_scores), edge=edge)
    best = reference.viterbi(lattice, scores)
    paths = reference.nbest(lattice, scores, NBEST_K)
    marg = reference.marginals(lattice, scores, is_boundary)
    first = [
        {"end": end, "surface": surface, "p": float(p)}
        for (end, surface), p in sorted(marg.first_segment.items())
    ]
    return {
        "viterbi": {"path": list(best), "score": reference.path_score(lattice, scores, best)},
        "nbest": [
            {"path": list(p), "score": reference.path_score(lattice, scores, p), "surface": path_surface(lattice, p)}
            for p in paths
        ],
        "marginals": {
            "log_z": float(marg.log_z),
            "node": [float(x) for x in marg.node],
            "boundary": [float(x) for x in marg.boundary],
            "first_segment": first,
        },
    }


# --------------------------------------------------------------------------- building one vector


def _array_list(value: Any) -> Any:
    return value.tolist()


def build_vector(
    sentence: Sentence,
    reading: str,
    lattice: Lattice,
    node_scores: Sequence[float],
    alpha: float,
    connection: Any,
    is_boundary: Callable[[int, int], bool],
    onnx_inputs: Any,
    model_info: Mapping[str, Any],
) -> dict[str, Any]:
    """One testvector from a lattice, its node scores, and the reference DP (no Mozc or torch needed here).

    ``connection`` has ``cost(rid_prev, lid_next)``; ``onnx_inputs`` is a ``SpecInputs``;
    ``model_info`` is ``{checkpoint_sha256, step, alpha}``.
    """
    if lattice.reading != reading:
        raise ValueError(f"sentence {sentence.id}: lattice reading {lattice.reading!r} != {reading!r}")
    nodes = lattice.nodes
    scores = [float(s) for s in node_scores]
    if len(scores) != len(nodes):
        raise ValueError(f"sentence {sentence.id}: {len(scores)} node scores for {len(nodes)} nodes")
    alpha = float(alpha)
    edges = []
    edge_scores: dict[tuple[int, int], float] = {}
    for a, b in lattice_edges(lattice):
        conn_cost = int(connection.cost(nodes[a].rid, nodes[b].lid))
        score = -alpha * float(conn_cost)
        edge_scores[(a, b)] = score
        edges.append(
            {
                "from": a,
                "to": b,
                "conn_cost": conn_cost,
                "edge_score": score,
                "is_boundary": bool(is_boundary(nodes[a].rid, nodes[b].lid)),
            }
        )
    dp = dp_results(lattice, scores, edge_scores, is_boundary)
    spec = {name: _array_list(getattr(onnx_inputs, name)) for name in ONNX_INPUT_KEYS}
    spec["read_offset"] = int(onnx_inputs.read_offset)
    return {
        "format": TESTVECTOR_FORMAT,
        "id": int(sentence.id),
        "model": {k: model_info[k] for k in MODEL_KEYS},
        "left_context": sentence.left_context,
        "reading": reading,
        "output": sentence.output,
        "onnx_inputs": spec,
        "nodes": [
            {
                "start": int(n.start),
                "end": int(n.end),
                "surface": n.surface,
                "lid": int(n.lid),
                "rid": int(n.rid),
                "cost": int(n.cost),
                "is_unk": int(n.is_unk),
            }
            for n in nodes
        ],
        "node_scores": scores,
        "edges": edges,
        **dp,
    }


# --------------------------------------------------------------------------- check


def _close(a: Any, b: Any) -> bool:
    try:
        return math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a) - float(b)) <= DP_TOLERANCE
    except (TypeError, ValueError):
        return False


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _keys(problems: list[str], where: str, obj: Any, keys: tuple[str, ...]) -> bool:
    if not isinstance(obj, Mapping):
        problems.append(f"{where}: not an object")
        return False
    if tuple(obj.keys()) != keys:
        problems.append(f"{where}: keys {list(obj.keys())} != {list(keys)}")
        return False
    return True


def _check_onnx_inputs(problems: list[str], spec: Any, nodes: list[Node], reading: str) -> None:
    if not _keys(problems, "onnx_inputs", spec, ONNX_INPUT_KEYS):
        return
    n = len(nodes)
    tokens = spec["tokens"]
    if not isinstance(tokens, list) or not all(_is_int(t) for t in tokens):
        problems.append("onnx_inputs.tokens: not a list of ints")
        return
    if not _is_int(spec["read_offset"]) or spec["read_offset"] != len(tokens) - len(reading):
        problems.append(f"onnx_inputs.read_offset: {spec['read_offset']!r} != L - len(reading) = {len(tokens) - len(reading)}")
    elif spec["read_offset"] < 1 or tokens[spec["read_offset"] - 1] != SEP_ID:
        problems.append("onnx_inputs.tokens: no SEP right before read_offset")
    if len(tokens) > 97:
        problems.append(f"onnx_inputs.tokens: L = {len(tokens)} > 97")
    expect = {
        "node_start": [x.start for x in nodes],
        "node_end": [x.end for x in nodes],
        "node_lid": [x.lid for x in nodes],
        "node_rid": [x.rid for x in nodes],
        "node_cost": [float(x.cost) for x in nodes],
        "node_unk": [float(x.is_unk) for x in nodes],
        "surface_len": [len(x.surface) for x in nodes],
    }
    for name, values in expect.items():
        got = spec[name]
        kind = _is_int if name not in ("node_cost", "node_unk") else (lambda v: isinstance(v, float))
        if not isinstance(got, list) or len(got) != n or not all(kind(v) for v in got) or got != values:
            problems.append(f"onnx_inputs.{name}: does not match nodes")
    ids = spec["surface_ids"]
    width = max([1, *(len(x.surface) for x in nodes)])
    if not isinstance(ids, list) or len(ids) != n or any(not isinstance(r, list) or len(r) != width for r in ids):
        problems.append(f"onnx_inputs.surface_ids: shape is not [N={n}, S={width}]")
        return
    for i, (row, node) in enumerate(zip(ids, nodes)):
        k = len(node.surface)
        if not all(_is_int(v) for v in row) or any(v == PAD_ID for v in row[:k]) or any(v != PAD_ID for v in row[k:]):
            problems.append(f"onnx_inputs.surface_ids[{i}]: ids/PAD layout does not match surface length {k}")
            return


def check_vector(data: Mapping[str, Any]) -> list[str]:
    """Problems with one testvector (empty = pass); the DP is recomputed from the JSON alone."""
    problems: list[str] = []
    if not isinstance(data, Mapping):
        return ["file: not a JSON object"]
    if tuple(data.keys()) != TESTVECTOR_KEYS:
        return [f"keys: {list(data.keys())} != TESTVECTOR_KEYS"]
    if data["format"] != TESTVECTOR_FORMAT:
        problems.append(f"format: {data['format']!r} != {TESTVECTOR_FORMAT}")
    if not _is_int(data["id"]):
        problems.append("id: not an int")
    for name in ("left_context", "reading", "output"):
        if not isinstance(data[name], str):
            problems.append(f"{name}: not a string")
    model = data["model"]
    alpha = None
    if _keys(problems, "model", model, MODEL_KEYS):
        if not isinstance(model["alpha"], float) or not math.isfinite(model["alpha"]):
            problems.append("model.alpha: not a finite float")
        else:
            alpha = model["alpha"]
        if not _is_int(model["step"]):
            problems.append("model.step: not an int")
        sha = model["checkpoint_sha256"]
        if not isinstance(sha, str) or len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            problems.append("model.checkpoint_sha256: not a lowercase sha256 hex string")
    if problems:
        return problems

    # Lattice.
    raw_nodes = data["nodes"]
    if not isinstance(raw_nodes, list):
        return problems + ["nodes: not a list"]
    nodes: list[Node] = []
    for i, raw in enumerate(raw_nodes):
        if not _keys(problems, f"nodes[{i}]", raw, NODE_KEYS):
            return problems
        if not isinstance(raw["surface"], str) or not all(_is_int(raw[k]) for k in NODE_KEYS if k != "surface"):
            return problems + [f"nodes[{i}]: bad field types"]
        nodes.append(Node(*(raw[k] for k in NODE_KEYS)))
    reading = data["reading"]
    try:
        lattice = Lattice(reading, nodes)
    except ValueError as exc:
        return problems + [f"nodes: not a valid lattice: {exc}"]

    _check_onnx_inputs(problems, data["onnx_inputs"], nodes, reading)

    node_scores = data["node_scores"]
    if not isinstance(node_scores, list) or len(node_scores) != len(nodes) or not all(isinstance(s, float) for s in node_scores):
        return problems + [f"node_scores: not {len(nodes)} floats"]
    if not all(math.isfinite(s) for s in node_scores):
        return problems + ["node_scores: not finite"]
    if node_scores[lattice.bos] != 0.0 or node_scores[lattice.eos] != 0.0:
        problems.append("node_scores: BOS/EOS score is not 0.0")

    # Edges and the embedded boundary decisions.
    raw_edges = data["edges"]
    if not isinstance(raw_edges, list):
        return problems + ["edges: not a list"]
    expected_edges = lattice_edges(lattice)
    pairs = []
    edge_scores: dict[tuple[int, int], float] = {}
    boundary_table: dict[tuple[int, int], bool] = {}
    for j, raw in enumerate(raw_edges):
        if not _keys(problems, f"edges[{j}]", raw, EDGE_KEYS):
            return problems
        a, b = raw["from"], raw["to"]
        if not (_is_int(a) and _is_int(b) and _is_int(raw["conn_cost"]) and isinstance(raw["edge_score"], float)):
            return problems + [f"edges[{j}]: bad field types"]
        if not isinstance(raw["is_boundary"], bool):
            return problems + [f"edges[{j}].is_boundary: not a boolean"]
        pairs.append((a, b))
        edge_scores[(a, b)] = raw["edge_score"]
        if alpha is not None and not _close(raw["edge_score"], -alpha * float(raw["conn_cost"])):
            problems.append(f"edges[{j}].edge_score: {raw['edge_score']!r} != -alpha * conn_cost")
        if 0 <= a < len(nodes) and 0 <= b < len(nodes):
            key = (nodes[a].rid, nodes[b].lid)
            seen = boundary_table.setdefault(key, raw["is_boundary"])
            if seen != raw["is_boundary"]:
                problems.append(f"edges[{j}].is_boundary: disagrees with another edge of (rid, lid) = {key}")
    if pairs != expected_edges:
        return problems + ["edges: not exactly the lattice's edges sorted by (from, to)"]

    missing_lookups: list[tuple[int, int]] = []

    def is_boundary(rid: int, lid: int) -> bool:
        key = (rid, lid)
        if key not in boundary_table:
            missing_lookups.append(key)
            return False
        return boundary_table[key]

    try:
        dp = dp_results(lattice, node_scores, edge_scores, is_boundary)
    except (ValueError, KeyError) as exc:
        return problems + [f"dp: recomputation failed: {exc}"]
    if missing_lookups:
        problems.append(f"edges.is_boundary: no embedded decision for (rid, lid) {sorted(set(missing_lookups))}")

    # Viterbi.
    vit = data["viterbi"]
    if _keys(problems, "viterbi", vit, VITERBI_KEYS):
        if vit["path"] != dp["viterbi"]["path"]:
            problems.append(f"viterbi.path: {vit['path']} != recomputed {dp['viterbi']['path']}")
        if not _close(vit["score"], dp["viterbi"]["score"]):
            problems.append(f"viterbi.score: {vit['score']!r} != recomputed {dp['viterbi']['score']!r}")

    # Path N-best.
    nb = data["nbest"]
    if not isinstance(nb, list) or len(nb) != len(dp["nbest"]):
        problems.append(f"nbest: not {len(dp['nbest'])} entries")
    else:
        for k, (got, want) in enumerate(zip(nb, dp["nbest"])):
            if not _keys(problems, f"nbest[{k}]", got, NBEST_KEYS):
                continue
            if got["path"] != want["path"]:
                problems.append(f"nbest[{k}].path: {got['path']} != recomputed {want['path']}")
            if not _close(got["score"], want["score"]):
                problems.append(f"nbest[{k}].score: {got['score']!r} != recomputed {want['score']!r}")
            if got["surface"] != want["surface"]:
                problems.append(f"nbest[{k}].surface: {got['surface']!r} != {want['surface']!r}")
        if nb and isinstance(vit, Mapping) and isinstance(nb[0], Mapping) and nb[0].get("path") != vit.get("path"):
            problems.append("nbest[0].path: differs from viterbi.path")

    # Marginals.
    marg = data["marginals"]
    want = dp["marginals"]
    if _keys(problems, "marginals", marg, MARGINAL_KEYS):
        if not _close(marg["log_z"], want["log_z"]):
            problems.append(f"marginals.log_z: {marg['log_z']!r} != recomputed {want['log_z']!r}")
        for name in ("node", "boundary"):
            got = marg[name]
            if not isinstance(got, list) or len(got) != len(want[name]):
                problems.append(f"marginals.{name}: not {len(want[name])} values")
                continue
            bad = [i for i, (x, y) in enumerate(zip(got, want[name])) if not _close(x, y)]
            if bad:
                problems.append(f"marginals.{name}[{bad[0]}]: {got[bad[0]]!r} != recomputed {want[name][bad[0]]!r}")
        got_first = marg["first_segment"]
        if not isinstance(got_first, list) or not all(isinstance(e, Mapping) and tuple(e.keys()) == FIRST_SEGMENT_KEYS for e in got_first):
            problems.append("marginals.first_segment: not a list of {end, surface, p}")
        else:
            got_keys = [(e["end"], e["surface"]) for e in got_first]
            want_keys = [(e["end"], e["surface"]) for e in want["first_segment"]]
            if got_keys != want_keys:
                problems.append("marginals.first_segment: (end, surface) entries differ from recomputed")
            else:
                bad = [i for i, (x, y) in enumerate(zip(got_first, want["first_segment"])) if not _close(x["p"], y["p"])]
                if bad:
                    problems.append(f"marginals.first_segment[{bad[0]}].p: differs from recomputed")
    return problems


_MANIFEST_CACHE: dict[tuple[str, int, int], frozenset[str]] = {}


def manifest_hashes(manifest: Path) -> frozenset[str]:
    """The ``content_hash`` column of an eval-set manifest TSV."""
    manifest = Path(manifest)
    stat = manifest.stat()
    key = (str(manifest.resolve()), stat.st_mtime_ns, stat.st_size)
    if key not in _MANIFEST_CACHE:
        lines = manifest.read_text(encoding="utf-8").splitlines()
        if not lines:
            raise TestvectorError(f"manifest is empty: {manifest}")
        header = lines[0].split("\t")
        if "content_hash" not in header:
            raise TestvectorError(f"manifest has no content_hash column: {manifest}")
        col = header.index("content_hash")
        _MANIFEST_CACHE[key] = frozenset(line.split("\t")[col] for line in lines[1:] if line)
    return _MANIFEST_CACHE[key]


def evalset_collisions(data: Mapping[str, Any], manifest: Path) -> list[str]:
    """(reading, output) and (reading, N-best surface) content hashes present in the eval-set manifest (N1)."""
    from lattice_scorer.evalset.partition import content_hash

    hashes = manifest_hashes(manifest)
    reading = data.get("reading")
    if not isinstance(reading, str):
        return []
    candidates: list[tuple[str, str]] = []
    if isinstance(data.get("output"), str):
        candidates.append(("output", data["output"]))
    for k, entry in enumerate(data.get("nbest") or ()):
        if isinstance(entry, Mapping) and isinstance(entry.get("surface"), str):
            candidates.append((f"nbest[{k}].surface", entry["surface"]))
    out = []
    for where, text in candidates:
        h = content_hash(reading, text)
        if h in hashes:
            out.append(f"evalset collision: (reading, {where}) content hash {h} is in {Path(manifest).name}")
    return out


def check_dir(path: Path, manifest: Path) -> dict[str, list[str]]:
    """File name -> problems for every ``*.json.gz`` in ``path`` (sorted): gzip header, ``check_vector``,
    canonical payload, N1."""
    results: dict[str, list[str]] = {}
    for file in sorted(Path(path).glob(f"*{TESTVECTOR_SUFFIX}")):
        compressed = file.read_bytes()
        try:
            raw = gzip.decompress(compressed)
        except (OSError, EOFError, zlib.error) as exc:
            results[file.name] = [f"file: does not gunzip: {exc}"]
            continue
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            results[file.name] = [f"file: not UTF-8 JSON: {exc}"]
            continue
        problems = gzip_header_problems(compressed)
        problems.extend(check_vector(data))
        if isinstance(data, Mapping):
            if not problems:
                if file.name != file_name(data["id"]):
                    problems.append(f"id: file name {file.name} != {file_name(data['id'])}")
                try:
                    canonical = dump_vector(data)
                except ValueError as exc:
                    canonical = None
                    problems.append(f"file: {exc}")
                if canonical is not None and canonical != raw:
                    problems.append("file: payload bytes are not the canonical dump_vector form")
            problems.extend(evalset_collisions(data, manifest))
        results[file.name] = problems
    return results


# --------------------------------------------------------------------------- generate


def load_sentences(path: Path) -> list[Sentence]:
    path = Path(path)
    if not path.is_file():
        raise TestvectorError(f"sentence file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise TestvectorError(f"cannot read sentence file {path}: {exc}") from exc
    entries = raw.get("sentences") if isinstance(raw, Mapping) else None
    if not isinstance(entries, list) or not entries:
        raise TestvectorError(f"{path}: needs a non-empty `sentences` list")
    out = []
    for k, entry in enumerate(entries):
        if not isinstance(entry, Mapping) or set(entry) != set(SENTENCE_KEYS):
            raise TestvectorError(f"{path}: sentences[{k}] must have exactly the keys {list(SENTENCE_KEYS)}")
        if not _is_int(entry["id"]) or not 1 <= entry["id"] <= 99:
            raise TestvectorError(f"{path}: sentences[{k}].id must be an int in 1..99")
        for name in ("left_context", "input", "output"):
            if not isinstance(entry[name], str):
                raise TestvectorError(f"{path}: sentences[{k}].{name} must be a string")
        out.append(Sentence(entry["id"], entry["left_context"], entry["input"], entry["output"]))
    ids = [s.id for s in out]
    if len(set(ids)) != len(ids):
        raise TestvectorError(f"{path}: sentence ids are not unique")
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_node_scores(loaded: Any, left_context: str, lattice: Lattice, connection: Any) -> list[float]:
    """``LatticeScorer.forward(build_batch(...))`` node scores on CPU fp32 under ``no_grad`` (BOS/EOS 0.0)."""
    import torch

    from lattice_scorer.crf.packed import pack_sample
    from lattice_scorer.model import ModelItem, build_batch

    packed = pack_sample(lattice, connection)
    item = ModelItem(left_context=left_context, reading=lattice.reading, packed=packed)
    batch = build_batch([item], loaded.vocab, loaded.cost_stats, loaded.model_config.ctx_max_len)
    with torch.no_grad():
        node_scores, _ = loaded.model(batch)
    return [float(x) for x in node_scores.to(torch.float32).tolist()]


def sentence_vector(
    sentence: Sentence,
    normalizer: Any,
    entries: Mapping[str, Any],
    lattice_config: Any,
    connection: Any,
    is_boundary: Callable[[int, int], bool],
    loaded: Any,
    model_info: Mapping[str, Any],
) -> dict[str, Any]:
    """The testvector of one sentence: normalize, build the lattice, score with the model, run the DP."""
    from lattice_scorer.export.inputs import spec_inputs
    from lattice_scorer.lattice.build import build_lattice

    normalized = normalizer.normalize(sentence.input)
    lattice = build_lattice(normalized, sentence.input, entries, lattice_config)
    ctx = loaded.model_config.ctx_max_len
    onnx_inputs = spec_inputs(sentence.left_context, lattice, loaded.vocab, ctx_max_len=ctx)
    scores = model_node_scores(loaded, sentence.left_context, lattice, connection)
    return build_vector(
        sentence, normalized.text, lattice, scores, model_info["alpha"], connection, is_boundary, onnx_inputs, model_info
    )


def load_model(checkpoint: Path) -> tuple[Any, dict[str, Any]]:
    """The CPU eval-mode model (``h_last`` rejected) and ``{checkpoint_sha256, step, alpha}``."""
    from lattice_scorer.export import ExportInputError
    from lattice_scorer.export import load_model as export_load_model

    try:
        _, loaded = export_load_model(Path(checkpoint))
    except ExportInputError as exc:
        raise TestvectorError(str(exc)) from exc
    info = {
        "checkpoint_sha256": sha256_file(Path(checkpoint)),
        "step": int(loaded.step),
        "alpha": float(loaded.model.alpha.detach().float().item()),
    }
    return loaded, info


def generate(
    checkpoint: Path,
    out_dir: Path,
    sentences_path: Path = DEFAULT_SENTENCES,
    mozc_dir: Path = DEFAULT_MOZC_DIR,
    evalset_config: Path = DEFAULT_EVALSET_CONFIG,
    log: Callable[[str], None] = lambda msg: print(msg, file=sys.stderr, flush=True),
) -> list[Path]:
    """Write one ``NN.json.gz`` per sentence into ``out_dir``; ``TestvectorError`` for a bad input."""
    import torch

    from lattice_scorer import segmenter as segmenter_mod
    from lattice_scorer.dict import loader as loader_mod
    from lattice_scorer.evalset.config import ConfigError, load_evalset_config
    from lattice_scorer.export.inputs import InputError
    from lattice_scorer.normalize import load_normalizer

    sentences = load_sentences(sentences_path)
    if not Path(checkpoint).is_file():
        raise TestvectorError(f"checkpoint not found: {checkpoint}")
    names = [*loader_mod.DICTIONARY_FILES, loader_mod.CONNECTION_FILE, loader_mod.ID_DEF_FILE, SEGMENTER_FILE]
    missing = [n for n in names if not (Path(mozc_dir) / n).is_file()]
    if missing:
        raise TestvectorError(
            f"Mozc files missing in {mozc_dir}: {', '.join(missing)} (run `uv run python -m lattice_scorer.dict.fetch`)"
        )
    if not Path(evalset_config).is_file():
        raise TestvectorError(f"evalset config not found: {evalset_config}")
    try:
        es = load_evalset_config(Path(evalset_config))
    except (ConfigError, yaml.YAMLError) as exc:
        raise TestvectorError(f"{evalset_config}: {exc}") from exc
    if not es.normalization_table.is_file():
        raise TestvectorError(f"normalization table not found: {es.normalization_table}")

    torch.set_num_threads(1)
    loaded, info = load_model(Path(checkpoint))
    normalizer = load_normalizer(es.normalization_table)
    log(f"loading Mozc dictionary from {Path(mozc_dir).name}/ ...")
    mozc = loader_mod.load_mozc(Path(mozc_dir), key_normalizer=normalizer.normalize_key)
    unk = mozc.pos_id(loader_mod.UNKNOWN_POS_LABEL)
    if unk != es.lattice.unk_pos_id:
        raise TestvectorError(f"lattice.unk_pos_id is {es.lattice.unk_pos_id} but id.def maps the unknown POS to {unk}")
    seg = segmenter_mod.load_segmenter(Path(mozc_dir) / SEGMENTER_FILE, mozc.pos)

    vectors = []
    for sentence in sentences:
        try:
            data = sentence_vector(
                sentence, normalizer, mozc.entries, es.lattice, mozc.connection, seg.is_boundary, loaded, info
            )
        except InputError as exc:
            raise TestvectorError(f"sentence {sentence.id}: {exc}") from exc
        vectors.append((file_name(sentence.id), compress_vector(dump_vector(data))))
        log(f"sentence {sentence.id}: {len(data['nodes'])} nodes, {len(data['edges'])} edges")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, content in vectors:
        write_atomic(out_dir / name, content)
        written.append(out_dir / name)
    log(f"wrote {len(written)} testvectors to {out_dir}")
    return written


# --------------------------------------------------------------------------- CLI


def _error(msg: str) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lattice_scorer.testvectors", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="write NN.json.gz testvectors from the hand-written sentences")
    gen.add_argument("--checkpoint", type=Path, required=True)
    gen.add_argument("--out-dir", type=Path, required=True)
    gen.add_argument("--sentences", type=Path, default=DEFAULT_SENTENCES, help="default: configs/testvectors.yaml")
    gen.add_argument("--mozc-dir", type=Path, default=DEFAULT_MOZC_DIR, help="default: data/mozc")
    gen.add_argument("--evalset-config", type=Path, default=DEFAULT_EVALSET_CONFIG, help="default: configs/evalset.yaml")
    chk = sub.add_parser("check", help="recompute every testvector's DP from its JSON (no Mozc, no checkpoint)")
    chk.add_argument("--dir", type=Path, required=True)
    chk.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="default: evalsets/m002/manifest.tsv")
    args = parser.parse_args(argv)

    if args.command == "generate":
        try:
            generate(args.checkpoint, args.out_dir, args.sentences, args.mozc_dir, args.evalset_config)
        except TestvectorError as exc:
            return _error(str(exc))
        return 0

    if not args.dir.is_dir():
        return _error(f"testvector directory not found: {args.dir}")
    if not any(args.dir.glob(f"*{TESTVECTOR_SUFFIX}")):
        return _error(f"no *{TESTVECTOR_SUFFIX} testvectors in {args.dir}")
    if not args.manifest.is_file():
        return _error(f"manifest not found: {args.manifest}")
    try:
        results = check_dir(args.dir, args.manifest)
    except TestvectorError as exc:
        return _error(str(exc))
    failed = 0
    for name, problems in results.items():
        for problem in problems:
            print(f"{name}: {problem}")
        failed += bool(problems)
    print(f"{len(results) - failed}/{len(results)} testvectors pass", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
