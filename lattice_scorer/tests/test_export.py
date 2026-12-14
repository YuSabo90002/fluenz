"""Spec §10.2 export: export.py, the two graphs, spec_inputs and attachment.json (INTENT SC1, SC2, E1, E3-E5, E11, N5).

Offline and CPU: a tiny random-weight causal model built from
``DEFAULT_MODEL_CONFIG`` (as in ``test_latency.py``) saved with
``save_checkpoint`` under ``tmp_path``, a tiny trainset meta written here,
synthetic lattices packed with ``pack_sample`` over a small
``ConnectionMatrix``, and ``lattice_scorer.export.DATA_DIR`` monkeypatched to
a temporary ``data`` directory. One module-scoped export is shared by the
read-only checks. The CLI output of a real run is checked only when
``LATTICE_EXPORT_DIR`` names it.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import lattice_scorer.export as export
import lattice_scorer.export.attachment as attachment_mod
from lattice_scorer.crf.packed import pack_sample
from lattice_scorer.dict.loader import ConnectionMatrix
from lattice_scorer.export import (
    ATTACHMENT_FILE,
    CAND_ENCODER_FILE,
    CAND_INPUTS,
    CAND_OUTPUT,
    EXPORT_EXAMPLE,
    SCORER_FILE,
    SCORER_INPUTS,
    SCORER_OUTPUT,
    InputError,
    dim_params,
    spec_inputs,
)
from lattice_scorer.export.attachment import ATTACHMENT_KEYS
from lattice_scorer.export.inputs import MAX_CONTEXT_CHARS, MAX_READING_CHARS, MAX_TOKENS
from lattice_scorer.lattice.node import Lattice, Node
from lattice_scorer.model import DEFAULT_MODEL_CONFIG, CostStats, LatticeScorer, ModelConfig, ModelItem, Vocab, build_batch
from lattice_scorer.training.checkpoint import CHECKPOINT_FORMAT, save_checkpoint

PROJECT_DIR = Path(__file__).resolve().parent.parent
NUM_POS = 6
UNK_POS = 5
STATS = CostStats(mean=7526.238698985087, std=7628.673827492459)
KANA = "あいうえおかきくけこさしすせそたちつてと"
KANJI = "雨飴目日木火水金土月"
CONTEXT = "今日はいい天気ですね"
OOV = "鬱"  # never in the vocabulary -> UNK
MOZC_COMMIT = "40437a0731f6b358a5478b74f346e8c121c37342"
REVISION = "7d9c9ea36347b638a627c1d264da48ebc7eb38aa"
SUBSETS = {"train_wikipedia.jsonl": 3, "train_llm-jp-corpus-v3.jsonl": 2}
CAND_HIDDEN = 16
LATTICE_BLOCK = {
    "identity_cost": 32767,
    "max_word_len": 16,
    "topk_per_span": 32,
    "unk_char_cost": 32767,
    "unk_max_len": 8,
    "unk_pos_id": UNK_POS,
    "unk_span_cost": 16383,
}


def vocab() -> Vocab:
    return Vocab.build(KANA + KANJI + CONTEXT)


def conn() -> ConnectionMatrix:
    rng = np.random.default_rng(7)
    return ConnectionMatrix(rng.integers(-500, 6000, size=(NUM_POS, NUM_POS)).astype(np.int32))


def lattice(length: int, seed: int) -> Lattice:
    """Kana reading; per position a 1-char kana node, a 1-char kanji node, an unk katakana node; 2-char kanji nodes."""
    rng = np.random.default_rng(seed)
    reading = "".join(KANA[i] for i in rng.integers(0, len(KANA), size=length))
    nodes = [Node(0, 0, "", 0, 0, 0, 0)]
    for s in range(length):
        nodes.append(Node(s, s + 1, reading[s], 1, 1, int(rng.integers(1000, 6000)), 0))
        nodes.append(Node(s, s + 1, KANJI[s % len(KANJI)], 2, 3, int(rng.integers(1000, 9000)), 0))
        nodes.append(Node(s, s + 1, chr(ord(reading[s]) + 0x60), UNK_POS, UNK_POS, 32767, 1))
        if s + 2 <= length:
            surface = KANJI[(s + 3) % len(KANJI)] + (OOV if s % 4 == 0 else KANJI[(s + 7) % len(KANJI)])
            nodes.append(Node(s, s + 2, surface, 3, 4, int(rng.integers(1000, 20000)), 0))
    nodes.append(Node(length, length, "", 0, 0, 0, 0))
    return Lattice(reading, nodes)


def model_config(h_last: bool = False) -> ModelConfig:
    return ModelConfig.from_dict(
        {
            **DEFAULT_MODEL_CONFIG,
            "d_model": 32,
            "layers": 2,
            "heads": 4,
            "ffn": 64,
            "cand_hidden": CAND_HIDDEN,
            "pos_dim": 8,
            "h_last": h_last,
        }
    )


def write_checkpoint(path: Path, h_last: bool = False, seed: int = 11) -> LatticeScorer:
    config = model_config(h_last)
    torch.manual_seed(seed)
    v = vocab()
    model = LatticeScorer(config, len(v), NUM_POS).eval()
    with torch.no_grad():
        model.alpha.fill_(0.0012388)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "step": 1234,
        "model": model.state_dict(),
        "config": {"seed": 0, "model": config.to_dict()},
        "mozc_commit": MOZC_COMMIT,
        "dataset_revision": REVISION,
        "subsets": dict(SUBSETS),
        "vocab": v.to_dict(),
        "cost_stats": {"mean": STATS.mean, "std": STATS.std},
        "num_pos_ids": NUM_POS,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(path, payload)
    return model


def normalization_sha() -> str:
    return attachment_mod.sha256_file(PROJECT_DIR / "configs" / "normalization.yaml")


def write_meta(path: Path, **overrides: Any) -> Path:
    meta = {
        "cost_stats": {"mean": STATS.mean, "std": STATS.std},
        "ctx_max_len": 32,
        "dataset_id": "Miwa-Keita/zenz-v2.5-dataset",
        "dataset_revision": REVISION,
        "lattice": dict(LATTICE_BLOCK),
        "mozc_commit": MOZC_COMMIT,
        "normalization_table": "configs/normalization.yaml",
        "normalization_table_sha256": normalization_sha(),
        "num_pos_ids": NUM_POS,
        "subsets": dict(SUBSETS),
    }
    meta.update(overrides)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return path


def session(path: Path) -> Any:
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


@dataclass
class Exported:
    root: Path
    data_dir: Path
    out_dir: Path
    checkpoint: Path
    meta: Path
    model: LatticeScorer
    cand: Any
    scorer: Any

    def run(self, inputs: export.SpecInputs) -> tuple[np.ndarray, np.ndarray]:
        (cand_vec,) = self.cand.run([CAND_OUTPUT], inputs.cand_feed())
        (scores,) = self.scorer.run([SCORER_OUTPUT], inputs.scorer_feed(cand_vec))
        return cand_vec, scores


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> Exported:
    root = tmp_path_factory.mktemp("export")
    data_dir = root / "data"
    data_dir.mkdir()
    checkpoint = root / "runs" / "tiny" / "checkpoint.pt"
    model = write_checkpoint(checkpoint)
    meta = write_meta(root / "trainset-meta.json")
    out_dir = data_dir / "export" / "tiny"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(export, "DATA_DIR", data_dir)
        argv = ["--checkpoint", str(checkpoint), "--trainset-meta", str(meta), "--out-dir", str(out_dir)]
        assert export.main(argv) == 0
        # Rerunning with the same out dir replaces the three files.
        assert export.main(argv) == 0
    return Exported(
        root, data_dir, out_dir, checkpoint, meta, model, session(out_dir / CAND_ENCODER_FILE), session(out_dir / SCORER_FILE)
    )


def torch_scores(model: LatticeScorer, context: str, lat: Lattice, stats: CostStats = STATS) -> np.ndarray:
    item = ModelItem(left_context=context, reading=lat.reading, packed=pack_sample(lat, conn()))
    with torch.no_grad():
        node_scores, _ = model(build_batch([item], vocab(), stats, 32))
    return node_scores.numpy()


def expected_dims() -> dict[str, dict[str, tuple[str | int, ...]]]:
    n = ("N",)
    return {
        CAND_ENCODER_FILE: {"surface_ids": ("N", "S"), "surface_len": n, "cand_vec": ("N", CAND_HIDDEN)},
        SCORER_FILE: {
            "tokens": ("L",),
            "read_offset": (),
            "node_start": n,
            "node_end": n,
            "cand_vec": ("N", CAND_HIDDEN),
            "node_lid": n,
            "node_rid": n,
            "node_cost": n,
            "node_unk": n,
            "node_score": n,
        },
    }


# --------------------------------------------------------------------------- E1


def test_e1_named_dynamic_axes(exported: Exported) -> None:
    assert sorted(p.name for p in exported.out_dir.iterdir()) == sorted([ATTACHMENT_FILE, CAND_ENCODER_FILE, SCORER_FILE])
    for name, want in expected_dims().items():
        got = dim_params(exported.out_dir / name)
        assert got == want, name
        assert list(got) == (list(CAND_INPUTS) + [CAND_OUTPUT] if name == CAND_ENCODER_FILE else list(SCORER_INPUTS) + [SCORER_OUTPUT])
    assert export.expected_dims(CAND_HIDDEN) == expected_dims()
    assert [i.name for i in exported.scorer.get_inputs()] == list(SCORER_INPUTS)
    assert [i.type for i in exported.scorer.get_inputs()] == [
        "tensor(int64)", "tensor(int64)", "tensor(int64)", "tensor(int64)", "tensor(float)",
        "tensor(int64)", "tensor(int64)", "tensor(float)", "tensor(float)",
    ]  # fmt: skip

    # onnxruntime runs shapes other than the export example, including N = 1, and matches PyTorch.
    example = {(EXPORT_EXAMPLE["scorer"]["L"], EXPORT_EXAMPLE["scorer"]["N"])}
    seen = set()
    for length, context, seed in ((3, "", 0), (11, CONTEXT, 1), (30, CONTEXT * 4, 2), (64, CONTEXT * 4, 3)):
        lat = lattice(length, seed)
        inputs = spec_inputs(context, lat, vocab())
        _, scores = exported.run(inputs)
        np.testing.assert_allclose(scores, torch_scores(exported.model, context, lat), atol=1e-4, rtol=0)
        seen.add((len(inputs.tokens), len(lat.nodes)))
    assert len(seen) == 4 and not seen & example

    # N = 1: a single span node (and a single BOS row) with S = 1 surfaces.
    lat = lattice(5, 4)
    full = spec_inputs("今日", lat, vocab())
    for row in (3, 0):
        one = export.SpecInputs(
            tokens=full.tokens,
            read_offset=full.read_offset,
            node_start=full.node_start[row : row + 1],
            node_end=full.node_end[row : row + 1],
            node_lid=full.node_lid[row : row + 1],
            node_rid=full.node_rid[row : row + 1],
            node_cost=full.node_cost[row : row + 1],
            node_unk=full.node_unk[row : row + 1],
            surface_ids=full.surface_ids[row : row + 1, :1],
            surface_len=np.minimum(full.surface_len[row : row + 1], 1),
        )
        cand_vec, scores = exported.run(one)
        assert cand_vec.shape == (1, CAND_HIDDEN) and scores.shape == (1,)
        if row == 0:
            assert scores[0] == 0.0
        else:
            ref = torch_scores(exported.model, "今日", lat)[row]
            assert abs(float(scores[0]) - float(ref)) <= 1e-4


def test_cand_vec_is_surface_part_of_candidate_encoder(exported: Exported) -> None:
    lat = lattice(9, 5)
    inputs = spec_inputs("", lat, vocab())
    cand_vec, _ = exported.run(inputs)
    item = ModelItem(left_context="", reading=lat.reading, packed=pack_sample(lat, conn()))
    with torch.no_grad():
        full = exported.model.candidate_vectors(build_batch([item], vocab(), STATS, 32)).numpy()
    np.testing.assert_allclose(cand_vec, full[:, :CAND_HIDDEN], atol=1e-5, rtol=0)
    # Length 0 (BOS/EOS) pools to zeros -> mlp(0).
    with torch.no_grad():
        zero = exported.model.candidate_encoder.mlp(torch.zeros(1, 32)).numpy()[0]
    np.testing.assert_allclose(cand_vec[0], zero, atol=1e-5, rtol=0)


# --------------------------------------------------------------------------- E3


def test_e3_input_limits(exported: Exported) -> None:
    v = vocab()
    assert (MAX_CONTEXT_CHARS, MAX_READING_CHARS, MAX_TOKENS) == (32, 64, 97)
    context40 = (CONTEXT * 4)[:40]
    lat = lattice(6, 0)
    inputs = spec_inputs(context40, lat, v)
    assert inputs.tokens.tolist()[:32] == v.encode(context40[-32:])
    assert int(inputs.tokens[32]) == Vocab.SEP
    assert int(inputs.read_offset) == 33 and inputs.read_offset.shape == ()
    assert inputs.tokens.tolist()[33:] == v.encode(lat.reading)

    lat64 = lattice(64, 1)
    inputs64 = spec_inputs(CONTEXT * 4, lat64, v)
    assert len(inputs64.tokens) == 97
    _, scores = exported.run(inputs64)
    np.testing.assert_allclose(scores, torch_scores(exported.model, CONTEXT * 4, lat64), atol=1e-4, rtol=0)

    with pytest.raises(InputError, match="65 characters"):
        spec_inputs("", lattice(65, 2), v)

    data = json.loads((exported.out_dir / ATTACHMENT_FILE).read_text(encoding="utf-8"))
    limits = data["input_limits"]
    assert (limits["ctx_max_len"], limits["max_reading_len"], limits["max_tokens"]) == (32, 64, 97)
    assert "last ctx_max_len characters" in limits["context_rule"]
    assert "[SEP=2]" in limits["token_assembly"] and "read_offset" in limits["token_assembly"]
    assert "max_tokens" in limits["over_limit"] and "error" in limits["over_limit"]


# --------------------------------------------------------------------------- E4


def test_e4_bos_eos_rows_score_zero(exported: Exported) -> None:
    v = vocab()
    lat = lattice(7, 6)
    inputs = spec_inputs("今日は", lat, v)
    assert (inputs.node_start[0], inputs.node_end[0]) == (0, 0)
    assert (inputs.node_start[-1], inputs.node_end[-1]) == (7, 7)
    assert int(inputs.read_offset) + 7 == len(inputs.tokens)  # EOS gather would be out of range
    _, scores = exported.run(inputs)
    assert scores[0] == 0.0 and scores[-1] == 0.0
    assert np.all(scores[1:-1] != 0.0)

    for context in ("今日は", ""):
        empty = Lattice("", [Node(0, 0, "", 0, 0, 0, 0), Node(0, 0, "", 0, 0, 0, 0)])
        e_inputs = spec_inputs(context, empty, v)
        assert len(e_inputs.node_start) == 2
        _, e_scores = exported.run(e_inputs)
        assert e_scores.tolist() == [0.0, 0.0]


# --------------------------------------------------------------------------- E5


def test_e5_raw_cost_matches_build_batch(exported: Exported) -> None:
    v = vocab()
    lat = lattice(14, 8)
    assert any(n.is_unk for n in lat.nodes) and any(n.end - n.start > 1 for n in lat.nodes)
    assert any(OOV in n.surface for n in lat.nodes)
    inputs = spec_inputs(CONTEXT, lat, v)
    assert inputs.node_cost.dtype == np.float32
    assert inputs.node_cost.tolist() == [float(n.cost) for n in lat.nodes]  # raw Mozc cost
    assert Vocab.UNK in inputs.surface_ids
    _, scores = exported.run(inputs)
    expected = torch_scores(exported.model, CONTEXT, lat)
    assert float(np.max(np.abs(scores.astype(np.float64) - expected))) <= 1e-4

    # Pre-standardized costs fed to the graph give different scores: standardization is in-graph.
    standardized = export.SpecInputs(**{**inputs.__dict__, "node_cost": STATS.standardize(inputs.node_cost)})
    _, wrong = exported.run(standardized)
    assert float(np.max(np.abs(wrong.astype(np.float64) - expected))) > 1e-3


# --------------------------------------------------------------------------- E11


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "data"
    d.mkdir()
    monkeypatch.setattr(export, "DATA_DIR", d)
    return d


def _snapshot(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*"))


def test_e11_bad_inputs_exit_2_without_files(
    data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = tmp_path / "ck" / "checkpoint.pt"
    write_checkpoint(good)
    hlast = tmp_path / "ck-hlast" / "checkpoint.pt"
    write_checkpoint(hlast, h_last=True)
    meta = write_meta(tmp_path / "meta.json")
    out = data_dir / "export" / "x"
    a_file = data_dir / "export-file"
    a_file.write_text("not a dir", encoding="utf-8")
    readonly = data_dir / "readonly"
    readonly.mkdir()

    cases = [
        ("missing checkpoint", tmp_path / "nope" / "checkpoint.pt", out, "checkpoint not found"),
        ("h_last checkpoint", hlast, out, "h_last"),
        ("out dir outside data", good, tmp_path / "elsewhere", "inside the git-ignored data directory"),
        ("out dir is a file", good, a_file, "not a directory"),
        ("read-only out dir", good, readonly, "not writable"),
    ]
    readonly.chmod(0o555)
    try:
        if os.geteuid() == 0:
            pytest.skip("root ignores directory permissions")
        before = _snapshot(tmp_path)
        for label, ck, out_dir, message in cases:
            code = export.main(["--checkpoint", str(ck), "--trainset-meta", str(meta), "--out-dir", str(out_dir)])
            err = capsys.readouterr().err
            assert code == 2, label
            assert err.startswith("error: ") and message in err, (label, err)
            assert err.count("\n") == 1, label
            assert _snapshot(tmp_path) == before, label
        assert not out.exists() and not (tmp_path / "elsewhere").exists()
        assert list(readonly.iterdir()) == []
    finally:
        readonly.chmod(0o755)


def test_meta_mismatch_exit_2(data_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ck = tmp_path / "ck" / "checkpoint.pt"
    write_checkpoint(ck)
    out = data_dir / "export" / "m"
    out.mkdir(parents=True)
    cases = {
        "cost_stats": {"cost_stats": {"mean": STATS.mean + 1.0, "std": STATS.std}},
        "mozc_commit": {"mozc_commit": "0" * 40},
        "dataset_revision": {"dataset_revision": "1" * 40},
        "num_pos_ids": {"num_pos_ids": NUM_POS + 1},
        "ctx_max_len": {"ctx_max_len": 16},
        "normalization_table_sha256": {"normalization_table_sha256": "f" * 64},
    }
    for key, override in cases.items():
        meta = write_meta(tmp_path / f"meta-{key}.json", **override)
        code = export.main(["--checkpoint", str(ck), "--trainset-meta", str(meta), "--out-dir", str(out)])
        err = capsys.readouterr().err
        assert code == 2 and err.startswith("error: ") and key in err, (key, err)
        assert list(out.iterdir()) == []
    code = export.main(["--checkpoint", str(ck), "--trainset-meta", str(tmp_path / "none.json"), "--out-dir", str(out)])
    assert code == 2 and "trainset meta not found" in capsys.readouterr().err
    assert list(out.iterdir()) == [] and _snapshot(data_dir) == ["export", "export/m"]


# --------------------------------------------------------------------------- SC2 / N5


def test_attachment_keys_and_values(exported: Exported) -> None:
    raw = (exported.out_dir / ATTACHMENT_FILE).read_bytes()
    data = json.loads(raw.decode("utf-8"))
    assert tuple(data) == ATTACHMENT_KEYS
    assert "今" in raw.decode("utf-8")  # ensure_ascii=False
    assert data["format"] == 1
    payload = torch.load(exported.checkpoint, map_location="cpu", weights_only=True)
    assert data["checkpoint"] == {
        "file": exported.checkpoint.name,
        "sha256": attachment_mod.sha256_file(exported.checkpoint),
        "step": 1234,
    }
    model = data["model"]
    assert list(model) == [
        "direction", "h_last", "d_model", "layers", "heads", "ffn", "ctx_max_len", "max_reading_len",
        "cand_hidden", "pos_dim", "num_pos_ids", "vocab_size", "num_parameters",
    ]  # fmt: skip
    assert model["direction"] == "causal" and model["h_last"] is False
    assert (model["d_model"], model["cand_hidden"], model["pos_dim"], model["num_pos_ids"]) == (32, CAND_HIDDEN, 8, NUM_POS)
    assert model["vocab_size"] == len(vocab())
    assert model["num_parameters"] == sum(p.numel() for p in exported.model.parameters())
    assert data["alpha"] == float(exported.model.alpha.detach())
    assert data["vocab"] == {"pad": 0, "unk": 1, "sep": 2, "first_char_id": 3, "chars": list(vocab().chars)}
    assert data["vocab"]["chars"] == payload["vocab"]["chars"]
    assert data["mozc_commit"] == MOZC_COMMIT
    assert data["pruning"] == LATTICE_BLOCK and list(data["pruning"]) == list(attachment_mod.PRUNING_KEYS)
    assert data["dataset"] == {"dataset_id": "Miwa-Keita/zenz-v2.5-dataset", "dataset_revision": REVISION, "subsets": SUBSETS}
    assert data["normalization"] == {"table": "configs/normalization.yaml", "version": 1, "sha256": normalization_sha()}
    assert data["identity_nodes"]["rule"] and data["identity_nodes"]["identity_cost"] == 32767
    assert data["identity_nodes"]["unk_pos_id"] == UNK_POS
    assert data["unknown_nodes"]["rule"] and data["unknown_nodes"]["unk_max_len"] == 8
    assert data["cost_normalization"] == {
        "mean": STATS.mean,
        "std": STATS.std,
        "in_graph": True,
        "formula": "(node_cost - mean) / std",
    }
    assert data["bos_eos"]["score"] == 0.0 and "BOS" in data["bos_eos"]["node_order"]
    assert data["edge_score"]["formula"] == "-alpha * conn_cost[prev.rid][next.lid]"
    assert data["edge_score"]["computed_by"] == "caller" and data["edge_score"]["connection_file"]
    graphs = data["graphs"]
    assert graphs["cand_encoder"]["file"] == CAND_ENCODER_FILE and graphs["scorer"]["file"] == SCORER_FILE
    assert graphs["cand_encoder"]["inputs"] == [
        {"name": "surface_ids", "dtype": "int64", "shape": ["N", "S"]},
        {"name": "surface_len", "dtype": "int64", "shape": ["N"]},
    ]
    assert graphs["cand_encoder"]["outputs"] == [{"name": "cand_vec", "dtype": "float32", "shape": ["N", CAND_HIDDEN]}]
    assert [e["name"] for e in graphs["scorer"]["inputs"]] == list(SCORER_INPUTS)
    assert graphs["scorer"]["inputs"][1] == {"name": "read_offset", "dtype": "int64", "shape": []}
    assert graphs["scorer"]["inputs"][7] == {"name": "node_cost", "dtype": "float32", "shape": ["N"]}
    assert graphs["scorer"]["outputs"] == [{"name": "node_score", "dtype": "float32", "shape": ["N"]}]


def test_n5_tampered_attachment_exit_1_outputs_removed(
    data_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ck = tmp_path / "ck" / "checkpoint.pt"
    write_checkpoint(ck)
    meta = write_meta(tmp_path / "meta.json")
    real = attachment_mod.write_attachment

    def tampered(path: Path, data: dict[str, Any]) -> None:
        real(path, {**data, "cost_normalization": {**data["cost_normalization"], "std": data["cost_normalization"]["std"] + 0.5}})

    monkeypatch.setattr(attachment_mod, "write_attachment", tampered)
    out = data_dir / "export" / "n5"
    code = export.main(["--checkpoint", str(ck), "--trainset-meta", str(meta), "--out-dir", str(out)])
    err = capsys.readouterr().err
    assert code == 1 and "error: " in err and "cost_normalization.std" in err
    assert not out.exists()
    assert _snapshot(data_dir) == []


def test_cli_wrapper_help() -> None:
    result = subprocess.run(
        [sys.executable, "export.py", "--help"], cwd=PROJECT_DIR, capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
    for flag in ("--checkpoint", "--trainset-meta", "--out-dir"):
        assert flag in result.stdout


# --------------------------------------------------------------------------- real output (only with LATTICE_EXPORT_DIR)

REAL_DIR = os.environ.get("LATTICE_EXPORT_DIR")


@pytest.mark.skipif(not REAL_DIR, reason="set LATTICE_EXPORT_DIR to a CLI-produced export directory")
def test_real_export_dir() -> None:
    out = Path(REAL_DIR)
    assert sorted(p.name for p in out.iterdir()) == sorted([ATTACHMENT_FILE, CAND_ENCODER_FILE, SCORER_FILE])
    data = json.loads((out / ATTACHMENT_FILE).read_text(encoding="utf-8"))
    assert tuple(data) == ATTACHMENT_KEYS
    d = data["model"]["cand_hidden"]
    assert dim_params(out / CAND_ENCODER_FILE) == export.expected_dims(d)[CAND_ENCODER_FILE]
    assert dim_params(out / SCORER_FILE) == export.expected_dims(d)[SCORER_FILE]
