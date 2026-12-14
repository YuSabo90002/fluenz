"""``attachment.json`` beside the two graphs (spec §10.2-§10.3; INTENT SC2, E3, N5; SYNTHESIS Settled "Attachment JSON").

Joins the checkpoint (identity, model config, α, vocabulary, cost
statistics), the trainset ``meta.json`` (pruning settings, dataset identity),
and ``configs/normalization.yaml`` (version and sha256) into one UTF-8 JSON
object with the top-level keys ``ATTACHMENT_KEYS`` in order
(``ensure_ascii=False``). The meta must agree with the checkpoint on
``mozc_commit``, ``dataset_revision``, ``cost_stats``, ``num_pos_ids`` and
``ctx_max_len``, and its ``normalization_table_sha256`` with the table on
disk (``MetaMismatch`` naming the key; exit 2). ``cross_check`` re-reads the
written file and compares α, the vocabulary, the cost statistics and the
checkpoint sha256/step with the loaded checkpoint (N5; exit 1 on any
difference). Identity and unknown-node rules restate the
``lattice_scorer.lattice.build`` docstring.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from lattice_scorer.model import Vocab

ATTACHMENT_KEYS: tuple[str, ...] = (
    "format",
    "checkpoint",
    "model",
    "alpha",
    "vocab",
    "mozc_commit",
    "pruning",
    "dataset",
    "normalization",
    "identity_nodes",
    "unknown_nodes",
    "cost_normalization",
    "input_limits",
    "bos_eos",
    "edge_score",
    "graphs",
)
ATTACHMENT_FORMAT = 1
META_CHECK_KEYS: tuple[str, ...] = ("mozc_commit", "dataset_revision", "cost_stats", "num_pos_ids", "ctx_max_len")
PRUNING_KEYS: tuple[str, ...] = (
    "max_word_len",
    "topk_per_span",
    "unk_max_len",
    "unk_pos_id",
    "unk_char_cost",
    "identity_cost",
    "unk_span_cost",
)
NORMALIZATION_TABLE = "configs/normalization.yaml"

IDENTITY_RULE = (
    "At each reading position whose normalized character is not kana (kana = hiragana U+3041-U+3096 and ー U+30FC), "
    "one 1-character pass-through node over [pos, pos+1) whose surface is the original text of that position "
    "through the normalization offset map; cost identity_cost, lid = rid = unk_pos_id, is_unk = 1."
)
UNKNOWN_RULE = (
    "Only over all-kana spans: at each kana start a 1-character hiragana node and a 1-character katakana node "
    "(cost unk_char_cost), and a whole-span katakana node for every all-kana span of length 2..unk_max_len "
    "(cost unk_span_cost); a node whose surface would repeat another unknown node on the same span is emitted once. "
    "Never pruned; lid = rid = unk_pos_id, is_unk = 1. Dictionary nodes: every start and every length up to "
    "max_word_len, per span only the topk_per_span lowest-cost entries (ties keep dictionary order)."
)
CONTEXT_RULE = "left context = its last ctx_max_len characters (all of it when shorter; empty allowed)"
TOKEN_ASSEMBLY = (
    "tokens = char_ids(left_context[-ctx_max_len:]) + [SEP=2] + char_ids(reading); a character outside the "
    "vocabulary is UNK=1; read_offset = len(tokens) - len(reading) (token index of reading position 0); "
    "a node [s, e) uses the hidden states at read_offset + s and read_offset + e - 1"
)
OVER_LIMIT = (
    "a reading longer than max_reading_len characters is an error (not truncated); L = len(tokens) > max_tokens "
    "is outside the graph's position table and is not supported (onnxruntime fails, no silent clipping)"
)
BOS_EOS_ORDER = "Lattice.nodes order: BOS (start = end = 0) first, EOS (start = end = len(reading)) last"
BOS_EOS_RULE = (
    "BOS and EOS rows are passed in node_start/node_end with start == end, surface empty (surface_len 0), "
    "lid = rid = 0, cost 0, unk 0; scorer.onnx returns exactly 0.0 for every row with node_start == node_end"
)
EDGE_FORMULA = "-alpha * conn_cost[prev.rid][next.lid]"
CONNECTION_FILE = "connection_single_column.txt (Mozc OSS dictionary at mozc_commit)"


class MetaMismatch(ValueError):
    """The trainset meta or normalization table disagrees with the checkpoint (message names the key)."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_meta(payload: Mapping[str, Any], meta: Mapping[str, Any], normalization_sha256: str) -> None:
    """``MetaMismatch`` naming the first key in ``META_CHECK_KEYS`` (then the normalization sha) that differs."""
    expected = {
        "mozc_commit": payload.get("mozc_commit"),
        "dataset_revision": payload.get("dataset_revision"),
        "cost_stats": dict(payload.get("cost_stats") or {}),
        "num_pos_ids": payload.get("num_pos_ids"),
        "ctx_max_len": payload["config"]["model"].get("ctx_max_len"),
    }
    for key in META_CHECK_KEYS:
        got = meta.get(key)
        if key == "cost_stats" and isinstance(got, Mapping):
            got = {"mean": got.get("mean"), "std": got.get("std")}
            want = {"mean": expected[key].get("mean"), "std": expected[key].get("std")}
        else:
            want = expected[key]
        if got != want:
            raise MetaMismatch(f"trainset meta {key} {got!r} does not match the checkpoint {want!r}")
    if not isinstance(meta.get("lattice"), Mapping) or any(k not in meta["lattice"] for k in PRUNING_KEYS):
        raise MetaMismatch(f"trainset meta lattice must hold {', '.join(PRUNING_KEYS)}")
    if meta.get("normalization_table_sha256") != normalization_sha256:
        raise MetaMismatch(
            f"trainset meta normalization_table_sha256 {meta.get('normalization_table_sha256')!r} "
            f"does not match {NORMALIZATION_TABLE} ({normalization_sha256})"
        )


def build_attachment(
    *,
    checkpoint_file: str,
    checkpoint_sha256: str,
    payload: Mapping[str, Any],
    loaded: Any,
    meta: Mapping[str, Any],
    normalization_version: Any,
    normalization_sha256: str,
    graphs: Mapping[str, Any],
) -> dict[str, Any]:
    """The attachment dict with keys ``ATTACHMENT_KEYS`` in order. ``loaded`` is a ``LoadedModel``."""
    cfg = loaded.model_config
    model = loaded.model
    lattice = meta["lattice"]
    data: dict[str, Any] = {
        "format": ATTACHMENT_FORMAT,
        "checkpoint": {"file": checkpoint_file, "sha256": checkpoint_sha256, "step": int(payload["step"])},
        "model": {
            "direction": cfg.direction,
            "h_last": cfg.h_last,
            "d_model": cfg.d_model,
            "layers": cfg.layers,
            "heads": cfg.heads,
            "ffn": cfg.ffn,
            "ctx_max_len": cfg.ctx_max_len,
            "max_reading_len": cfg.max_reading_len,
            "cand_hidden": cfg.cand_hidden,
            "pos_dim": cfg.pos_dim,
            "num_pos_ids": int(payload["num_pos_ids"]),
            "vocab_size": len(loaded.vocab),
            "num_parameters": sum(p.numel() for p in model.parameters()),
        },
        "alpha": float(model.alpha.detach().float()),
        "vocab": {
            "pad": Vocab.PAD,
            "unk": Vocab.UNK,
            "sep": Vocab.SEP,
            "first_char_id": Vocab.NUM_SPECIAL,
            "chars": list(loaded.vocab.chars),
        },
        "mozc_commit": payload["mozc_commit"],
        "pruning": {key: lattice[key] for key in PRUNING_KEYS},
        "dataset": {
            "dataset_id": meta.get("dataset_id"),
            "dataset_revision": payload["dataset_revision"],
            "subsets": dict(meta.get("subsets") or payload.get("subsets") or {}),
        },
        "normalization": {"table": NORMALIZATION_TABLE, "version": normalization_version, "sha256": normalization_sha256},
        "identity_nodes": {
            "rule": IDENTITY_RULE,
            "identity_cost": lattice["identity_cost"],
            "unk_pos_id": lattice["unk_pos_id"],
            "is_unk": 1,
        },
        "unknown_nodes": {
            "rule": UNKNOWN_RULE,
            "unk_max_len": lattice["unk_max_len"],
            "unk_char_cost": lattice["unk_char_cost"],
            "unk_span_cost": lattice["unk_span_cost"],
            "unk_pos_id": lattice["unk_pos_id"],
            "is_unk": 1,
        },
        "cost_normalization": {
            "mean": float(loaded.cost_stats.mean),
            "std": float(loaded.cost_stats.std),
            "in_graph": True,
            "formula": "(node_cost - mean) / std",
        },
        "input_limits": {
            "ctx_max_len": cfg.ctx_max_len,
            "max_reading_len": cfg.max_reading_len,
            "max_tokens": cfg.num_positions,
            "context_rule": CONTEXT_RULE,
            "token_assembly": TOKEN_ASSEMBLY,
            "over_limit": OVER_LIMIT,
        },
        "bos_eos": {"node_order": BOS_EOS_ORDER, "rule": BOS_EOS_RULE, "score": 0.0},
        "edge_score": {"formula": EDGE_FORMULA, "computed_by": "caller", "connection_file": CONNECTION_FILE},
        "graphs": dict(graphs),
    }
    assert tuple(data) == ATTACHMENT_KEYS
    return data


def render(data: Mapping[str, Any]) -> bytes:
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def write_attachment(path: Path, data: Mapping[str, Any]) -> None:
    """Write ``data`` as UTF-8 JSON and fsync (monkeypatchable in tests)."""
    with open(path, "wb") as fh:
        fh.write(render(data))
        fh.flush()
        os.fsync(fh.fileno())


def cross_check(path: Path, loaded: Any, checkpoint_sha256: str, step: int) -> None:
    """N5: ``ValueError`` naming the first written value that differs from the loaded checkpoint."""
    written = json.loads(Path(path).read_text(encoding="utf-8"))
    if tuple(written) != ATTACHMENT_KEYS:
        raise ValueError(f"attachment keys {list(written)} != {list(ATTACHMENT_KEYS)}")
    checks = [
        ("alpha", written["alpha"], float(loaded.model.alpha.detach().float())),
        ("vocab.chars", written["vocab"]["chars"], list(loaded.vocab.chars)),
        ("cost_normalization.mean", written["cost_normalization"]["mean"], float(loaded.cost_stats.mean)),
        ("cost_normalization.std", written["cost_normalization"]["std"], float(loaded.cost_stats.std)),
        ("checkpoint.sha256", written["checkpoint"]["sha256"], checkpoint_sha256),
        ("checkpoint.step", written["checkpoint"]["step"], int(step)),
    ]
    for name, got, want in checks:
        if got != want:
            raise ValueError(f"attachment {name} {got!r} does not match the loaded checkpoint {want!r}")
