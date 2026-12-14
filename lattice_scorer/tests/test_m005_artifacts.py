"""Consistency checks for the committed M005 real-model artifacts (T004; INTENT SC3, SC4, E2, E6, E8, E9, N1, N3).

T004 exported ``m004-2m-causal`` with ``export.py`` into the git-ignored
``data/export/m004-2m-causal``, generated the 20 testvectors with
``python -m lattice_scorer.testvectors generate`` into ``testvectors/``
(``NN.json.gz``: compact JSON, gzip with mtime 0 and no file name; INTENT
C1), and ran ``python -m lattice_scorer.export.check --testvectors
testvectors`` with latency; ``check.json``/``check.md`` were copied byte for
byte into ``reports/m005/``. These tests read only committed files: no
``data/``, no Mozc data, no checkpoint, no network, and no skips.
"""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
from typing import Any

import pytest

from lattice_scorer import segmenter as segmenter_mod
from lattice_scorer import testvectors as tv
from lattice_scorer.crf import reference
from lattice_scorer.crf.scores import LatticeScores
from lattice_scorer.dict import loader as loader_mod
from lattice_scorer.export.check import (
    CHECK_LATENCY_KEYS,
    CHECK_METADATA_KEYS,
    LATENCY_TABLE_HEADER,
    PARITY_KEYS,
    PARITY_TABLE_HEADER,
    render_markdown,
)
from lattice_scorer.lattice.node import Lattice, Node

PROJECT_DIR = Path(__file__).resolve().parent.parent
TV_DIR = PROJECT_DIR / "testvectors"
ART = PROJECT_DIR / "reports" / "m005"
MANIFEST = PROJECT_DIR / "evalsets" / "m002" / "manifest.tsv"
NAMES = [f"{i:02d}.json.gz" for i in range(1, 21)]
TOLERANCE = 1e-4

# m004-2m-causal (INTENT Current state; M004 report).
VOCAB_SIZE = 8516
ALPHA = 0.0012388
COST_MEAN = 7526.24
COST_STD = 7628.67


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return json.loads((ART / "check.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def vectors() -> dict[str, dict[str, Any]]:
    return {name: json.loads(gzip.decompress((TV_DIR / name).read_bytes()).decode("utf-8")) for name in NAMES}


def lattice_of(data: dict[str, Any]) -> Lattice:
    return Lattice(data["reading"], [Node(*(n[k] for k in tv.NODE_KEYS)) for n in data["nodes"]])


def _is_kana(ch: str) -> bool:
    return "ぁ" <= ch <= "ゟ" or "゠" <= ch <= "ヿ"


# --------------------------------------------------------------------------- check.json / check.md (SC3)


def test_check_json_shape_and_metadata(report: dict[str, Any]) -> None:
    assert list(report) == ["metadata", "parity", "latency", "pass"]
    meta = report["metadata"]
    assert tuple(meta) == CHECK_METADATA_KEYS
    assert meta["reference"] == "pytorch-cpu-fp32"
    assert meta["tolerance"] == TOLERANCE
    assert meta["vocab_size"] == VOCAB_SIZE
    assert round(meta["alpha"], 7) == ALPHA
    assert round(meta["cost_mean"], 2) == COST_MEAN
    assert round(meta["cost_std"], 2) == COST_STD
    for key in ("checkpoint_sha256", "cand_encoder_sha256", "scorer_sha256", "attachment_sha256"):
        sha = meta[key]
        assert isinstance(sha, str) and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha), key
    assert len({meta["cand_encoder_sha256"], meta["scorer_sha256"], meta["attachment_sha256"]}) == 3
    assert meta["intra_op_num_threads"] == 1
    dims = meta["dim_params"]
    assert dims["scorer"]["tokens"] == ["L"]
    assert dims["scorer"]["node_score"] == ["N"]
    assert dims["scorer"]["cand_vec"] == ["N", 384]
    assert dims["scorer"]["read_offset"] == []
    assert dims["cand_encoder"]["surface_ids"] == ["N", "S"]
    assert dims["cand_encoder"]["cand_vec"] == ["N", 384]


def test_parity_rows_all_within_tolerance(report: dict[str, Any]) -> None:
    rows = report["parity"]
    assert report["pass"] is True
    assert all(tuple(r) == PARITY_KEYS for r in rows)
    for r in rows:
        assert isinstance(r["max_abs_diff"], float) and math.isfinite(r["max_abs_diff"]), r
        assert r["max_abs_diff"] <= TOLERANCE and r["pass"] is True, r
    assert {r["graph"] for r in rows} == {"cand_encoder", "scorer", "chain", "testvector"}
    for r in rows:
        if r["graph"] == "testvector":
            assert r["reference"] == "testvector"
        else:
            # N = 1 has no BOS/EOS, so no Lattice: its reference is the eager graph module.
            assert r["reference"] == ("graph-eager" if r["N"] == 1 else "build_batch"), r


def test_e2_n3_required_shapes_raw_costs_not_export_example(report: dict[str, Any]) -> None:
    rows = report["parity"]
    example = report["metadata"]["export_example"]
    for graph in ("scorer", "chain"):
        mine = [r for r in rows if r["graph"] == graph]
        assert any(r["N"] == 1 for r in mine), graph
        assert any(r["N"] == 2 for r in mine), graph
        assert any(r["L"] == 97 for r in mine), graph
        assert any(r["N"] >= 1000 for r in mine), graph
    for r in rows:
        if r["graph"] in ("scorer", "chain", "testvector"):
            assert r["raw_cost"] is True, r
            assert (r["L"], r["N"]) != (example["scorer"]["L"], example["scorer"]["N"]), r
        else:
            assert (r["N"], r["S"]) != (example["cand_encoder"]["N"], example["cand_encoder"]["S"]), r
    cand = {(r["N"], r["S"]) for r in rows if r["graph"] == "cand_encoder"}
    assert len(cand) >= 3


def test_one_testvector_row_per_committed_file(report: dict[str, Any]) -> None:
    cases = [r["case"] for r in report["parity"] if r["graph"] == "testvector"]
    assert cases == [name[: -len(".json.gz")] for name in NAMES]
    committed = sorted(p.name for p in TV_DIR.iterdir())
    assert len(cases) == len(committed)


def test_latency_rows(report: dict[str, Any]) -> None:
    rows = report["latency"]
    assert all(tuple(r) == CHECK_LATENCY_KEYS for r in rows)
    got = {(r["graph"], r["target_length"]) for r in rows}
    assert got == {(g, t) for g in ("cand_encoder", "scorer") for t in (10, 20, 40)}
    for r in rows:
        assert r["intra_op_num_threads"] == 1
        assert 0 < r["p50_ms"] <= r["p95_ms"], r


def test_check_md_is_rendered_from_check_json(report: dict[str, Any]) -> None:
    md = (ART / "check.md").read_text(encoding="utf-8")
    assert md == render_markdown(report)
    lines = md.splitlines()
    assert PARITY_TABLE_HEADER in lines and LATENCY_TABLE_HEADER in lines
    assert "**Result: pass**" in md


# --------------------------------------------------------------------------- testvectors (SC4)


def test_exactly_the_20_committed_files() -> None:
    assert sorted(p.name for p in TV_DIR.iterdir()) == NAMES


def test_e6_committed_set_is_canonical() -> None:
    for name in NAMES:
        compressed = (TV_DIR / name).read_bytes()
        assert compressed[:2] == b"\x1f\x8b", name
        assert int.from_bytes(compressed[4:8], "little") == 0, name  # gzip mtime 0
        assert not compressed[3] & 0x08, name  # no stored file name
        payload = gzip.decompress(compressed)
        data = json.loads(payload.decode("utf-8"))
        assert tuple(data) == tv.TESTVECTOR_KEYS, name
        assert tv.dump_vector(data) == payload, name
        assert b"\n" not in payload[:-1], name  # unindented (INTENT C1)
        assert tv.file_name(data["id"]) == name


def test_model_identity_matches_check_json(report: dict[str, Any], vectors: dict[str, dict[str, Any]]) -> None:
    meta = report["metadata"]
    for name, data in vectors.items():
        assert data["model"]["checkpoint_sha256"] == meta["checkpoint_sha256"], name
        assert data["model"]["alpha"] == meta["alpha"], name
        assert data["model"]["step"] == meta["step"], name


def test_e8_committed_vectors_check_without_mozc(monkeypatch: pytest.MonkeyPatch, vectors: dict[str, dict[str, Any]]) -> None:
    def boom(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("the committed testvectors must check without Mozc data or the segmenter")

    monkeypatch.setattr(segmenter_mod, "load_segmenter", boom)
    monkeypatch.setattr(loader_mod, "load_mozc", boom)
    results = tv.check_dir(TV_DIR, MANIFEST)
    assert list(results) == NAMES
    assert results == {name: [] for name in NAMES}
    for name, data in vectors.items():
        assert data["edges"], name
        assert all(type(e["is_boundary"]) is bool for e in data["edges"]), name


def test_e9_dp_recomputed_within_1e9(vectors: dict[str, dict[str, Any]]) -> None:
    tol = tv.DP_TOLERANCE
    assert tol == 1e-9
    for name, data in vectors.items():
        lattice = lattice_of(data)
        nodes = lattice.nodes
        edge_scores = {(e["from"], e["to"]): e["edge_score"] for e in data["edges"]}
        boundary = {(nodes[e["from"]].rid, nodes[e["to"]].lid): e["is_boundary"] for e in data["edges"]}
        alpha = data["model"]["alpha"]
        for e in data["edges"]:
            assert abs(e["edge_score"] - (-alpha * e["conn_cost"])) <= tol, name
        scores = LatticeScores(node=tuple(data["node_scores"]), edge=lambda a, b: edge_scores[(a, b)])

        best = reference.viterbi(lattice, scores)
        assert list(best) == data["viterbi"]["path"], name
        assert abs(reference.path_score(lattice, scores, best) - data["viterbi"]["score"]) <= tol, name

        paths = reference.nbest(lattice, scores, tv.NBEST_K)
        assert [list(p) for p in paths] == [e["path"] for e in data["nbest"]], name
        for p, entry in zip(paths, data["nbest"]):
            assert abs(reference.path_score(lattice, scores, p) - entry["score"]) <= tol, name
            assert "".join(nodes[i].surface for i in p) == entry["surface"], name
        assert data["nbest"][0]["path"] == data["viterbi"]["path"], name

        marg = reference.marginals(lattice, scores, lambda rid, lid: boundary[(rid, lid)])
        got = data["marginals"]
        assert abs(marg.log_z - got["log_z"]) <= tol, name
        assert len(marg.node) == len(got["node"]) and all(abs(x - y) <= tol for x, y in zip(marg.node, got["node"])), name
        assert len(marg.boundary) == len(got["boundary"]), name
        assert all(abs(x - y) <= tol for x, y in zip(marg.boundary, got["boundary"])), name
        want_first = sorted(marg.first_segment.items())
        assert [(f["end"], f["surface"]) for f in got["first_segment"]] == [k for k, _ in want_first], name
        assert all(abs(f["p"] - p) <= tol for f, (_, p) in zip(got["first_segment"], want_first)), name


def test_n1_no_evalset_collisions(vectors: dict[str, dict[str, Any]]) -> None:
    for name, data in vectors.items():
        assert tv.evalset_collisions(data, MANIFEST) == [], name


def test_spread(vectors: dict[str, dict[str, Any]]) -> None:
    values = list(vectors.values())
    assert sum(1 for d in values if d["left_context"] == "") >= 6
    assert sum(1 for d in values if d["left_context"] != "") >= 6
    # E3 truncation: a context over 32 characters keeps 32 tokens, then SEP.
    assert any(len(d["left_context"]) > 32 and d["onnx_inputs"]["read_offset"] == 33 for d in values)
    # Identity node: an unknown-word node whose surface is not kana.
    assert any(
        n["is_unk"] == 1 and n["surface"] and not all(_is_kana(c) for c in n["surface"]) for d in values for n in d["nodes"]
    )
    # One bunsetsu: no inner boundary on the Viterbi path (BOS/EOS edges excluded).
    def single_bunsetsu(d: dict[str, Any]) -> bool:
        path = d["viterbi"]["path"]
        bos, eos = 0, len(d["nodes"]) - 1
        table = {(e["from"], e["to"]): e["is_boundary"] for e in d["edges"]}
        inner = [(a, b) for a, b in zip(path, path[1:]) if a != bos and b != eos]
        return not any(table[e] for e in inner)

    assert any(single_bunsetsu(d) for d in values)
    assert all(len(d["reading"]) <= 24 for d in values)
