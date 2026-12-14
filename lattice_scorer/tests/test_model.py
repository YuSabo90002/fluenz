"""Model package (lattice_scorer.model): vocabulary, featurization, encoders, scores.

CPU and offline: small hand-made ``Lattice``/``GoldDag`` objects packed with
``pack_sample`` and a small ``ConnectionMatrix``, as the CRF tests do.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import lattice_scorer.model.encoder as encoder_module
from lattice_scorer.crf.batched import crf_loss
from lattice_scorer.crf.packed import collate, pack_sample
from lattice_scorer.device import ATTENTION_BACKENDS
from lattice_scorer.dict.loader import ConnectionMatrix
from lattice_scorer.lattice import gold_paths
from lattice_scorer.lattice.node import Lattice, Node
from lattice_scorer.model import (
    DEFAULT_MODEL_CONFIG,
    CostStats,
    LatticeScorer,
    ModelBatch,
    ModelConfig,
    ModelConfigError,
    ModelItem,
    Vocab,
    build_batch,
)

MODEL_DIR = Path(__file__).resolve().parent.parent / "src" / "lattice_scorer" / "model"
NUM_POS = 4
STATS = CostStats(mean=3000.0, std=1500.0)


def bos() -> Node:
    return Node(0, 0, "", 0, 0, 0, 0)


def eos(n: int) -> Node:
    return Node(n, n, "", 0, 0, 0, 0)


def conn() -> ConnectionMatrix:
    rng = np.random.default_rng(7)
    return ConnectionMatrix(rng.integers(-500, 6000, size=(NUM_POS, NUM_POS)).astype(np.int32))


def lattice_ame() -> Lattice:
    return Lattice(
        "あめ",
        [bos(), Node(0, 2, "雨", 1, 1, 4000, 0), Node(0, 2, "飴", 2, 2, 5000, 0), Node(0, 1, "あ", 3, 3, 3000, 0),
         Node(1, 2, "め", 1, 2, 3500, 0), Node(1, 2, "目", 2, 1, 4200, 0), eos(2)],
    )


def lattice_long() -> Lattice:
    return Lattice(
        "あめがふる",
        [bos(), Node(0, 2, "雨", 1, 1, 4000, 0), Node(0, 2, "飴", 2, 2, 5000, 0), Node(0, 1, "あ", 3, 3, 3000, 0),
         Node(1, 2, "め", 1, 2, 3500, 0), Node(2, 3, "が", 3, 3, 1000, 0), Node(3, 5, "降る", 1, 2, 4500, 0),
         Node(3, 5, "振る", 2, 1, 4600, 0), Node(3, 4, "ふ", 3, 3, 3000, 1), Node(4, 5, "る", 3, 1, 2000, 0),
         Node(2, 5, "ガフル", 1, 3, 9000, 1), eos(5)],
    )


def item(lat: Lattice, output: str | None, context: str = "") -> ModelItem:
    gold = gold_paths(lat, output) if output is not None else None
    return ModelItem(left_context=context, reading=lat.reading, packed=pack_sample(lat, conn(), gold))


def vocab() -> Vocab:
    return Vocab.build("あめがふるぶ雨飴目降振今日はガフル")


def small_config(direction: str = "causal", **over: object) -> ModelConfig:
    d = {**DEFAULT_MODEL_CONFIG, "direction": direction, "d_model": 32, "layers": 2, "heads": 4, "ffn": 64,
         "dropout": 0.0, "ctx_max_len": 8, "max_reading_len": 16, "cand_hidden": 16, "pos_dim": 8}
    d.update(over)
    return ModelConfig.from_dict(d)


def model(direction: str = "causal", seed: int = 0, **over: object) -> LatticeScorer:
    torch.manual_seed(seed)
    m = LatticeScorer(small_config(direction, **over), len(vocab()), NUM_POS)
    m.eval()
    return m


def batch(items: list[ModelItem], ctx_max_len: int = 8) -> ModelBatch:
    return build_batch(items, vocab(), STATS, ctx_max_len)


# ---------------------------------------------------------------------------
# Vocabulary and featurization


def test_vocab_specials_unknown_and_round_trip() -> None:
    v = Vocab.build("cbaab")
    assert (Vocab.PAD, Vocab.UNK, Vocab.SEP) == (0, 1, 2)
    assert v.encode("abc") == [3, 4, 5] and len(v) == 6
    assert v.encode("aZ😀") == [3, Vocab.UNK, Vocab.UNK]
    assert v.encode_codepoints(np.array([ord("c"), ord("Z")], dtype=np.int32)).tolist() == [5, Vocab.UNK]
    back = Vocab.from_dict(json.loads(json.dumps(v.to_dict())))
    assert back == v and back.encode("abcZ") == v.encode("abcZ") and len(back) == len(v)


def test_empty_context_and_truncation() -> None:
    v = vocab()
    lat = lattice_ame()
    b = build_batch([item(lat, None, "")], v, STATS, 8)
    assert b.tokens[0].tolist() == [Vocab.SEP] + v.encode("あめ")
    assert b.reading_start.tolist() == [1]
    b = build_batch([item(lat, None, "今日はあめがふる")], v, STATS, 3)
    assert b.tokens[0].tolist() == v.encode("がふる") + [Vocab.SEP] + v.encode("あめ")
    assert b.reading_start.tolist() == [4]
    b = build_batch([item(lat, None, "今日は")], v, STATS, 0)
    assert b.tokens[0].tolist() == [Vocab.SEP] + v.encode("あめ")
    # Unknown context characters map to UNK without error.
    b = build_batch([item(lat, None, "xyz")], v, STATS, 8)
    assert b.tokens[0].tolist()[:3] == [Vocab.UNK] * 3


def test_build_batch_layout() -> None:
    v = vocab()
    items = [item(lattice_ame(), "雨", "今日は"), item(lattice_long(), "雨が降る")]
    b = build_batch(items, v, STATS, 8)
    assert b.tokens.shape == (2, 6) and b.tokens[1, 6 - 1].item() == v.encode("る")[0]
    assert b.token_mask.sum(1).tolist() == [6, 6]
    assert b.packed.gold is not None
    n0 = items[0].packed.num_nodes
    assert b.packed.num_nodes == n0 + items[1].packed.num_nodes
    # Node 1 of sample 0 is 雨 [0, 2): tokens 4 and 5; BOS/EOS are not spans.
    assert (b.span_start[1].item(), b.span_end[1].item()) == (4, 5)
    assert not b.is_span[0] and not b.is_span[n0 - 1] and not b.is_span[n0]
    # 降る [3, 5) of sample 1 (reading_start 1): tokens 4 and 5.
    k = n0 + 6
    assert (b.span_start[k].item(), b.span_end[k].item()) == (4, 5)
    assert b.surface_ids[k, :2].tolist() == v.encode("降る") and b.surface_mask[k].sum().item() == 2
    assert b.surface_mask[0].sum().item() == 0
    assert torch.allclose(b.node_cost[1], torch.tensor((4000 - 3000) / 1500))
    assert b.node_is_unk.dtype == torch.float32 and b.node_is_unk[n0 + 8].item() == 1.0
    with pytest.raises(ValueError, match="reading"):
        build_batch([ModelItem("", "あめが", items[0].packed)], v, STATS, 8)


# ---------------------------------------------------------------------------
# Config


def test_model_config_round_trip_and_errors() -> None:
    cfg = ModelConfig.from_dict(DEFAULT_MODEL_CONFIG)
    assert ModelConfig.from_dict(cfg.to_dict()) == cfg and cfg.to_dict() == DEFAULT_MODEL_CONFIG
    assert cfg.alpha_init == 0.0009
    cases = {
        "layers": {k: v for k, v in DEFAULT_MODEL_CONFIG.items() if k != "layers"},
        "extra": {**DEFAULT_MODEL_CONFIG, "extra": 1},
        "direction": {**DEFAULT_MODEL_CONFIG, "direction": "both"},
        "attention_backend": {**DEFAULT_MODEL_CONFIG, "attention_backend": "flash"},
        "heads": {**DEFAULT_MODEL_CONFIG, "heads": 3},
        "d_model": {**DEFAULT_MODEL_CONFIG, "d_model": "256"},
        "dropout": {**DEFAULT_MODEL_CONFIG, "dropout": 1.5},
        "alpha_init": {**DEFAULT_MODEL_CONFIG, "alpha_init": True},
    }
    for key, d in cases.items():
        with pytest.raises(ModelConfigError, match=re.escape(key)):
            ModelConfig.from_dict(d)
    assert issubclass(ModelConfigError, ValueError)
    for backend in ATTENTION_BACKENDS:
        ModelConfig.from_dict({**DEFAULT_MODEL_CONFIG, "attention_backend": backend})


def test_default_parameter_count() -> None:
    cfg = ModelConfig.from_dict(DEFAULT_MODEL_CONFIG)
    counts = {}
    for vocab_size in (6000, 8000, 12000):
        m = LatticeScorer(cfg, vocab_size, 2700)
        counts[vocab_size] = sum(p.numel() for p in m.parameters())
    print(f"default-config parameters: {counts} (vocab_size -> count, num_pos_ids 2700)")
    # Spec §7.1 aims at roughly 10-20M; the charset size moves the total.
    assert all(5_000_000 < n < 25_000_000 for n in counts.values())


# ---------------------------------------------------------------------------
# Scores


@pytest.mark.parametrize("direction", ["causal", "bidirectional"])
def test_forward_shapes_dtypes_bos_eos_edges(direction: str) -> None:
    m = model(direction)
    b = batch([item(lattice_ame(), "雨", "今日は"), item(lattice_long(), "雨が降る")])
    node, edge = m(b)
    assert node.dtype == torch.float32 and edge.dtype == torch.float32
    assert node.shape == (b.packed.num_nodes,) and edge.shape == (b.packed.num_edges,)
    bounds = ~b.is_span
    assert int(bounds.sum()) == 4 and torch.equal(node[bounds], torch.zeros(4))
    assert torch.isfinite(node).all() and node[b.is_span].abs().sum() > 0
    assert m.alpha.ndim == 0 and m.alpha.item() == pytest.approx(0.0009)
    assert torch.equal(edge, -m.alpha.detach() * b.packed.edge_conn_cost)


def test_alpha_gradient_through_crf_loss() -> None:
    m = model()
    b = batch([item(lattice_ame(), "飴"), item(lattice_long(), "雨が降る")])
    node, edge = m(b)
    loss = crf_loss(b.packed.lattice, b.packed.gold, node, edge).sum()
    loss.backward()
    assert m.alpha.grad is not None and torch.isfinite(m.alpha.grad) and m.alpha.grad.item() != 0.0
    assert m.candidate_encoder.lid_embedding.weight.grad is not None


def test_bf16_autocast_returns_fp32() -> None:
    m = model()
    b = batch([item(lattice_long(), "雨が降る")])
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        node, edge = m(b)
    assert node.dtype == torch.float32 and edge.dtype == torch.float32
    assert torch.isfinite(node).all() and torch.equal(edge, -m.alpha.detach() * b.packed.edge_conn_cost)
    assert torch.equal(node[~b.is_span], torch.zeros(int((~b.is_span).sum())))


def test_mozc_cost_only_through_candidate_encoder() -> None:
    m = model()
    items = [item(lattice_long(), "雨が降る")]
    b1 = build_batch(items, vocab(), STATS, 8)
    b2 = build_batch(items, vocab(), CostStats(0.0, 100.0), 8)
    n1, _ = m(b1)
    n2, _ = m(b2)
    assert not torch.allclose(n1, n2)
    # With the candidate vector held fixed, the cost cannot reach node scores.
    handle = m.candidate_encoder.register_forward_hook(lambda mod, inp, out: torch.zeros_like(out))
    try:
        z1, _ = m(b1)
        z2, _ = m(b2)
    finally:
        handle.remove()
    assert torch.equal(z1, z2)


def _changed_item(lat: Lattice, pos: int, char: str, context: str) -> ModelItem:
    reading = lat.reading[:pos] + char + lat.reading[pos + 1 :]
    return ModelItem(context, reading, pack_sample(lat, conn()))


@pytest.mark.parametrize("direction", ["causal", "bidirectional"])
def test_direction_and_later_characters(direction: str) -> None:
    m = model(direction)
    lat = lattice_long()
    pos = 3  # ふ -> ぶ
    a = batch([ModelItem("今日は", lat.reading, pack_sample(lat, conn()))])
    c = batch([_changed_item(lat, pos, "ぶ", "今日は")])
    rs = int(a.reading_start[0])
    with torch.no_grad():
        ha = m.encoder(a.tokens, a.token_mask)[0]
        hc = m.encoder(c.tokens, c.token_mask)[0]
        na, _ = m(a)
        nc, _ = m(c)
    end = torch.from_numpy(lat_ends(lat))
    before = end <= pos
    if direction == "causal":
        assert torch.allclose(ha[: rs + pos], hc[: rs + pos], atol=1e-6, rtol=0)
        assert torch.allclose(na[before], nc[before], atol=1e-6, rtol=0)
        assert not torch.allclose(ha[rs + pos :], hc[rs + pos :], atol=1e-4)
    else:
        assert (ha[: rs + pos] - hc[: rs + pos]).abs().max() > 1e-4
        assert (na[before & a.is_span] - nc[before & a.is_span]).abs().max() > 1e-6


def lat_ends(lat: Lattice) -> np.ndarray:
    return np.array([n.end for n in lat.nodes], dtype=np.int64)


@pytest.mark.parametrize("direction", ["causal", "bidirectional"])
def test_padding_invariance(direction: str) -> None:
    m = model(direction)
    short = item(lattice_ame(), "雨", "は")
    long = item(lattice_long(), "雨が降る", "今日は")
    with torch.no_grad():
        alone, _ = m(batch([short]))
        both, edge = m(batch([long, short]))
        alone_long, _ = m(batch([long]))
    n_long = long.packed.num_nodes
    assert torch.allclose(both[n_long:], alone, atol=1e-5, rtol=0)
    assert torch.allclose(both[:n_long], alone_long, atol=1e-5, rtol=0)


def test_candidate_encoder_independent_and_shared_embedding() -> None:
    m = model("bidirectional")
    assert m.candidate_encoder.char_embedding is m.encoder.char_embedding
    shared = sum(1 for p in m.parameters() if p is m.encoder.char_embedding.weight)
    assert shared == 1
    b = batch([item(lattice_ame(), "雨", "今日は"), item(lattice_long(), "雨が降る")])
    with torch.no_grad():
        all_vec = m.candidate_vectors(b)
        for k in range(b.packed.num_nodes):
            width = int(b.surface_mask[k].sum())
            alone = m.candidate_encoder(
                b.surface_ids[k : k + 1, : max(width, 1)],
                b.surface_mask[k : k + 1, : max(width, 1)],
                b.node_lid[k : k + 1],
                b.node_rid[k : k + 1],
                b.node_cost[k : k + 1],
                b.node_is_unk[k : k + 1],
            )
            assert torch.allclose(alone[0], all_vec[k], atol=1e-6, rtol=0), k
        # No reading-encoder state: other readings/contexts give the same vectors.
        other = batch([_changed_item(lattice_ame(), 0, "ふ", ""), _changed_item(lattice_long(), 2, "る", "日")])
        assert torch.equal(m.candidate_vectors(other), all_vec)


def test_attention_goes_through_device_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    for path in MODEL_DIR.glob("*.py"):
        assert "scaled_dot_product_attention" not in path.read_text(encoding="utf-8"), path.name
    seen: list[tuple[str, bool]] = []
    real = encoder_module.attention

    def spy(q, k, v, *, attn_mask=None, is_causal=False, backend="auto"):  # type: ignore[no-untyped-def]
        seen.append((backend, is_causal))
        assert attn_mask is not None
        return real(q, k, v, attn_mask=attn_mask, is_causal=is_causal, backend=backend)

    monkeypatch.setattr(encoder_module, "attention", spy)
    for direction, backend in (("causal", "math"), ("bidirectional", "auto")):
        seen.clear()
        m = model(direction, attention_backend=backend)
        m(batch([item(lattice_ame(), "雨")]))
        assert seen == [(backend, direction == "causal")] * 2


@pytest.mark.parametrize("direction", ["causal", "bidirectional"])
def test_overfit_two_lattices(direction: str) -> None:
    torch.manual_seed(0)
    m = LatticeScorer(small_config(direction), len(vocab()), NUM_POS)
    m.train()
    b = batch([item(lattice_ame(), "飴", "今日は"), item(lattice_long(), "飴が振る")])
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    losses = []
    for _ in range(40):
        opt.zero_grad()
        node, edge = m(b)
        loss = crf_loss(b.packed.lattice, b.packed.gold, node, edge).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    print(f"{direction} overfit crf_loss: first {losses[0]:.4f} last {losses[-1]:.4f}")
    assert all(np.isfinite(losses)) and losses[-1] < 0.5 * losses[0]


def test_model_batch_to_moves_everything() -> None:
    b = batch([item(lattice_ame(), "雨")]).to("cpu")
    assert isinstance(b, ModelBatch) and b.packed.gold is not None
    assert b.packed.num_nodes == collate([item(lattice_ame(), "雨").packed]).num_nodes


# ---------------------------------------------------------------------------
# M004: model size, h_last, reading_last (T003)

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
M004_CONFIGS = (
    "train-m004-2m-causal.yaml",
    "train-m004-2m-bidirectional.yaml",
    "train-m004-400k-causal.yaml",
    "train-m004-400k-causal-hlast.yaml",
)


def _yaml(name: str) -> dict:
    return yaml.safe_load((CONFIG_DIR / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", M004_CONFIGS)
def test_m004_parameter_count_in_spec_range(name: str) -> None:
    cfg = ModelConfig.from_dict(_yaml(name)["model"])
    assert cfg.d_model % cfg.heads == 0
    for vocab_size in (6000, 12000):
        n = sum(p.numel() for p in LatticeScorer(cfg, vocab_size, 2700).parameters())
        print(f"{name} vocab {vocab_size}: {n} parameters")
        assert 10_000_000 <= n <= 20_000_000, (name, vocab_size, n)


def test_m004_configs_differ_only_as_stated() -> None:
    base = _yaml("train-m004-2m-causal.yaml")

    def without(d: dict, *paths: tuple[str, ...]) -> dict:
        d = json.loads(json.dumps(d))
        for path in paths:
            node = d
            for key in path[:-1]:
                node = node[key]
            node.pop(path[-1], None)
        return d

    strip = (("trainset",), ("model", "direction"), ("model", "h_last"))
    expected = {
        "train-m004-2m-bidirectional.yaml": ("data/trainset/m004-2m", "bidirectional", None),
        "train-m004-400k-causal.yaml": ("data/trainset/m004-400k", "causal", None),
        "train-m004-400k-causal-hlast.yaml": ("data/trainset/m004-400k", "causal", True),
    }
    assert (base["trainset"], base["model"]["direction"], base["model"].get("h_last")) == (
        "data/trainset/m004-2m", "causal", None)
    for name, (trainset, direction, h_last) in expected.items():
        other = _yaml(name)
        assert (other["trainset"], other["model"]["direction"], other["model"].get("h_last")) == (trainset, direction, h_last)
        assert without(other, *strip) == without(base, *strip), name


def test_h_last_defaults_false_and_validates() -> None:
    d = {k: v for k, v in DEFAULT_MODEL_CONFIG.items() if k != "h_last"}
    cfg = ModelConfig.from_dict(d)
    assert cfg.h_last is False and cfg.to_dict()["h_last"] is False
    assert ModelConfig.from_dict({**d, "h_last": True}).h_last is True
    with pytest.raises(ModelConfigError, match="h_last"):
        ModelConfig.from_dict({**d, "h_last": 1})
    # Only h_last is defaulted: any other missing key still raises naming it.
    with pytest.raises(ModelConfigError, match="alpha_init"):
        ModelConfig.from_dict({k: v for k, v in d.items() if k != "alpha_init"})


@pytest.mark.parametrize("direction", ["causal", "bidirectional"])
def test_m003_shaped_state_dict_loads_with_identical_scores(direction: str) -> None:
    # An M003 config dict has no h_last key; its state dict must load unchanged.
    m003 = {k: v for k, v in small_config(direction).to_dict().items() if k != "h_last"}
    torch.manual_seed(1)
    old = LatticeScorer(ModelConfig.from_dict(m003), len(vocab()), NUM_POS).eval()
    state = {k: v.clone() for k, v in old.state_dict().items()}
    assert state["node_mlp.0.weight"].shape[1] == 3 * 32 + old.candidate_encoder.output_dim
    new = LatticeScorer(ModelConfig.from_dict(json.loads(json.dumps(m003))), len(vocab()), NUM_POS)
    new.load_state_dict(state)
    new.eval()
    b = batch([item(lattice_ame(), "雨", "今日は"), item(lattice_long(), "雨が降る")])
    with torch.no_grad():
        n_old, e_old = old(b)
        n_new, e_new = new(b)
        hidden = new.encoder(b.tokens, b.token_mask)
        cand = new.candidate_vectors(b)
        h_s = hidden[b.packed.node_sample, b.span_start]
        h_e = hidden[b.packed.node_sample, b.span_end]
        m003_raw = new.node_mlp(torch.cat([h_s, h_e, h_e - h_s, cand], dim=-1)).squeeze(-1).float()
    assert torch.equal(n_old, n_new) and torch.equal(e_old, e_new)
    assert torch.equal(n_new, torch.where(b.is_span, m003_raw, torch.zeros_like(m003_raw)))


def test_reading_last_values() -> None:
    v = vocab()
    b = build_batch([item(lattice_ame(), None, ""), item(lattice_long(), None, "今日は")], v, STATS, 8)
    # Empty context: [SEP] あ め -> last reading token 2; context 今日は: 3 + SEP + 5 -> 8.
    assert b.reading_last.dtype == torch.int64
    assert b.reading_last.tolist() == [2, 8]
    assert torch.equal(b.reading_last, b.reading_start + torch.tensor([2, 5]) - 1)
    assert b.to("cpu").reading_last.tolist() == [2, 8]
    # Empty reading: reading_last is the SEP token (reading_start - 1).
    empty = Lattice("", [bos(), eos(0)])
    e = build_batch([ModelItem("今日", "", pack_sample(empty, conn()))], v, STATS, 8)
    assert e.reading_start.tolist() == [3] and e.reading_last.tolist() == [2]
    assert e.tokens[0, 2].item() == Vocab.SEP


def test_h_last_score_nodes_layout() -> None:
    m = model("causal", h_last=True)
    assert m.node_mlp[0].in_features == 4 * 32 + m.candidate_encoder.output_dim
    b = batch([item(lattice_ame(), "雨", "今日は"), item(lattice_long(), "雨が降る")])
    with torch.no_grad():
        hidden = m.encoder(b.tokens, b.token_mask)
        cand = m.candidate_vectors(b)
        s = b.packed.node_sample
        h_s, h_e = hidden[s, b.span_start], hidden[s, b.span_end]
        h_last = hidden[s, b.reading_last[s]]
        expected = m.node_mlp(torch.cat([h_s, h_e, h_e - h_s, h_last, cand], dim=-1)).squeeze(-1).float()
        raw = m.score_nodes(hidden, s, b.span_start, b.span_end, b.reading_last, cand)
        node, _ = m(b)
    assert raw.dtype == torch.float32 and torch.equal(raw, expected)
    assert torch.equal(node, torch.where(b.is_span, raw, torch.zeros_like(raw)))


@pytest.mark.parametrize("h_last", [False, True])
def test_h_last_makes_causal_scores_see_the_last_reading_token(h_last: bool) -> None:
    m = model("causal", h_last=h_last)
    lat = lattice_long()
    pos = 3  # ふ -> ぶ; nodes ending at or before 3 do not cover it
    a = batch([ModelItem("今日は", lat.reading, pack_sample(lat, conn()))])
    c = batch([_changed_item(lat, pos, "ぶ", "今日は")])
    with torch.no_grad():
        na, _ = m(a)
        nc, _ = m(c)
    before = torch.from_numpy(lat_ends(lat)) <= pos
    diff = (na[before & a.is_span] - nc[before & a.is_span]).abs().max()
    if h_last:
        assert diff > 1e-6
    else:
        assert diff <= 1e-6


def test_h_last_fp32_forward_and_crf_on_cpu() -> None:
    m = model("causal", h_last=True)
    b = batch([item(lattice_ame(), "飴"), item(lattice_long(), "雨が降る")])
    node, edge = m(b)
    assert node.dtype == torch.float32 and edge.dtype == torch.float32 and torch.isfinite(node).all()
    loss = crf_loss(b.packed.lattice, b.packed.gold, node, edge).sum()
    loss.backward()
    assert torch.isfinite(loss) and m.node_mlp[0].weight.grad is not None
