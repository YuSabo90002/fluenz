"""Timing ONNX and onnxruntime latency (lattice_scorer.evaluation.latency; INTENT SC1, E8).

Offline and CPU: random-weight tiny models from ``ModelConfig`` and
synthetic lattices packed with ``pack_sample`` and no gold.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pytest
import torch

import lattice_scorer.evaluation.latency as latency
from lattice_scorer.crf.packed import pack_sample
from lattice_scorer.dict.loader import ConnectionMatrix
from lattice_scorer.evaluation.latency import (
    LATENCY_KEYS,
    LATENCY_LENGTHS,
    LatencyCase,
    LatencyError,
    measure_latency,
    pick_cases,
)
from lattice_scorer.lattice.node import Lattice, Node
from lattice_scorer.model import DEFAULT_MODEL_CONFIG, CostStats, LatticeScorer, ModelConfig, ModelItem, Vocab
from lattice_scorer.training import LoadedModel

PROJECT_DIR = Path(__file__).resolve().parent.parent
PYPI = "https://pypi.org/simple"
NUM_POS = 4
STATS = CostStats(mean=3000.0, std=1500.0)
KANA = "あいうえおかきくけこさしすせそたちつてと"
KANJI = "雨飴目日木火水金土月"
CONTEXT = "今日はいい天気ですね"


def conn() -> ConnectionMatrix:
    rng = np.random.default_rng(7)
    return ConnectionMatrix(rng.integers(-500, 6000, size=(NUM_POS, NUM_POS)).astype(np.int32))


def lattice(length: int, seed: int) -> Lattice:
    """A reading of ``length`` kana with 1-char kana nodes, 1-char and 2-char kanji nodes per position."""
    rng = np.random.default_rng(seed)
    reading = "".join(KANA[i] for i in rng.integers(0, len(KANA), size=length))
    nodes = [Node(0, 0, "", 0, 0, 0, 0)]
    for s in range(length):
        nodes.append(Node(s, s + 1, reading[s], 1, 1, int(rng.integers(1000, 6000)), 0))
        nodes.append(Node(s, s + 1, KANJI[s % len(KANJI)], 2, 3, int(rng.integers(1000, 6000)), 0))
        if s + 2 <= length:
            surface = KANJI[(s + 3) % len(KANJI)] + KANJI[(s + 7) % len(KANJI)]
            nodes.append(Node(s, s + 2, surface, 3, 2, int(rng.integers(1000, 9000)), int(s % 5 == 0)))
    nodes.append(Node(length, length, "", 0, 0, 0, 0))
    return Lattice(reading, nodes)


def item(length: int, seed: int, context: str = "") -> ModelItem:
    lat = lattice(length, seed)
    return ModelItem(left_context=context, reading=lat.reading, packed=pack_sample(lat, conn()))


def vocab() -> Vocab:
    return Vocab.build(KANA + KANJI + CONTEXT)


def loaded_model(direction: str, h_last: bool) -> LoadedModel:
    d = {
        **DEFAULT_MODEL_CONFIG,
        "direction": direction,
        "d_model": 32,
        "layers": 2,
        "heads": 4,
        "ffn": 64,
        "cand_hidden": 16,
        "pos_dim": 8,
        "h_last": h_last,
    }
    config = ModelConfig.from_dict(d)
    torch.manual_seed(11)
    v = vocab()
    model = LatticeScorer(config, len(v), NUM_POS).eval()
    return LoadedModel(model=model, vocab=v, model_config=config, cost_stats=STATS, step=0, meta={})


VARIANTS = [("causal", False), ("bidirectional", False), ("causal", True)]


@pytest.mark.parametrize(("direction", "h_last"), VARIANTS, ids=["causal", "bidirectional", "causal+h_last"])
def test_e8_timing_onnx_parity_and_cases(direction: str, h_last: bool, tmp_path: Path) -> None:
    # Manifest-order eval items of several reading lengths (and so several T, N).
    lengths = [3, 9, 11, 18, 22, 37, 44]
    items = [item(n, seed=i, context=CONTEXT[: i % 4 * 3]) for i, n in enumerate(lengths)]
    cases = pick_cases(items)
    assert [c.target_length for c in cases] == list(LATENCY_LENGTHS)
    # 10: |9-10| == |11-10| -> the earlier index 1; 20: 18 and 22 tie -> index 3; 40: 37 and 44 -> 37 (index 5).
    assert [c.manifest_index for c in cases] == [1, 3, 5]
    assert all(c.item is items[c.manifest_index] and not c.item.packed.has_gold for c in cases)

    loaded = loaded_model(direction, h_last)
    before = {k: v.clone() for k, v in loaded.model.state_dict().items()}
    work_dir = tmp_path / "data" / "latency"
    # Parity at more (T, N) sizes than the three timed cases: one export, every case checked.
    extra = [LatencyCase(n, i, items[i]) for i, n in ((0, 3), (6, 44))]
    rows = measure_latency(loaded, cases + extra, warmup=2, repeats=5, work_dir=work_dir)

    onnx_files = list(work_dir.glob("*.onnx"))
    assert len(onnx_files) == 1 and onnx_files[0].stat().st_size > 0
    assert len(rows) == 5
    sizes = set()
    for row, case in zip(rows, cases + extra):
        assert tuple(row) == LATENCY_KEYS
        assert row["target_length"] == case.target_length
        assert row["reading_length"] == len(case.item.reading)
        assert row["num_nodes"] == case.item.packed.num_nodes
        assert row["parity_max_abs_diff"] <= 1e-4
        assert 0 < row["p50_ms"] <= row["p95_ms"]
        assert (row["warmup"], row["repeats"], row["intra_op_num_threads"]) == (2, 5, 1)
        sizes.add((row["reading_length"], row["num_nodes"]))
    assert len(sizes) == 5
    # The caller's model is not moved, cast or changed by the export.
    after = loaded.model.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)

    # The exported graph's inputs: reading_last only for an h_last model; T and N dynamic.
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_files[0]), providers=["CPUExecutionProvider"])
    names = [i.name for i in session.get_inputs()]
    expected = ["tokens", "token_mask", "span_start", "span_end", "cand"] + (["reading_last"] if h_last else [])
    assert names == expected
    shapes = {i.name: i.shape for i in session.get_inputs()}
    assert isinstance(shapes["tokens"][1], str) and isinstance(shapes["cand"][0], str)


def test_h_last_graph_depends_on_reading_last(tmp_path: Path) -> None:
    loaded = loaded_model("causal", True)
    graph = latency.timing_graph(loaded.model)
    inputs = latency.case_inputs(graph, item(12, seed=3, context="今日は"), loaded.vocab, STATS, 32)
    assert int(inputs["reading_last"][0]) == inputs["tokens"].shape[1] - 1
    base = latency.torch_reference(graph, inputs)
    moved = latency.torch_reference(graph, {**inputs, "reading_last": inputs["reading_last"] - 1})
    assert not np.allclose(base, moved)


def test_pick_cases_nearest_and_ties() -> None:
    items = [item(n, seed=i) for i, n in enumerate([15, 5, 25, 15, 41, 39])]
    cases = pick_cases(items, lengths=(10, 20, 40, 15))
    # 10: 5 and 15 tie -> index 0; 20: 15 (idx 0), 25 (idx 2), 15 (idx 3) tie -> 0; 40: 41 and 39 tie -> 4; 15: exact, earliest 0.
    assert [(c.target_length, c.manifest_index) for c in cases] == [(10, 0), (20, 0), (40, 4), (15, 0)]
    assert pick_cases(items[1:2])[0].manifest_index == 0
    assert [c.target_length for c in pick_cases(items)] == [10, 20, 40]


def test_pick_cases_rejects_gold_and_empty() -> None:
    from lattice_scorer.lattice import gold_paths

    lat = lattice(4, seed=0)
    gold = gold_paths(lat, lat.reading)
    with_gold = ModelItem("", lat.reading, pack_sample(lat, conn(), gold))
    with pytest.raises(LatencyError, match="without gold"):
        pick_cases([item(4, seed=1), with_gold])
    with pytest.raises(LatencyError):
        pick_cases([])


def test_injected_parity_failure_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    real = latency.torch_reference
    monkeypatch.setattr(latency, "torch_reference", lambda graph, inputs: real(graph, inputs) + 1e-3)
    loaded = loaded_model("causal", False)
    cases = pick_cases([item(10, seed=0), item(20, seed=1)], lengths=(10, 20))
    with pytest.raises(LatencyError, match=r"L10 \(manifest index 0\).*parity"):
        measure_latency(loaded, cases, warmup=0, repeats=1, work_dir=tmp_path)


def test_nearest_rank_percentiles() -> None:
    values = sorted(float(v) for v in range(1, 21))
    assert latency.nearest_rank(values, 50) == 10.0
    assert latency.nearest_rank(values, 95) == 19.0
    assert latency.nearest_rank([3.0], 95) == 3.0
    with pytest.raises(LatencyError):
        latency.nearest_rank([], 50)


def test_onnx_dependencies_locked_from_pypi_and_importable() -> None:
    lock = tomllib.loads((PROJECT_DIR / "uv.lock").read_text(encoding="utf-8"))
    packages = {p["name"]: p for p in lock["package"]}
    for name in ("onnx", "onnxscript"):
        assert name in packages, name
        assert packages[name]["source"].get("registry") == PYPI, name
    (project,) = [p for p in lock["package"] if p["name"] == "lattice-scorer"]
    group = {d["name"] for d in project["dev-dependencies"]["onnx"]}
    assert {"onnx", "onnxscript"} <= group
    pyproject = tomllib.loads((PROJECT_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    assert "onnx" in pyproject["tool"]["uv"]["default-groups"]
    assert "onnx" not in pyproject["project"]["optional-dependencies"]

    import onnx
    import onnxscript

    assert onnx.__version__ and onnxscript.__version__
