"""Testvectors tool: generate/check, canonical JSON, path N-best, embedded boundaries (INTENT SC4, E6-E9, N1).

Offline and CPU: a tiny random-weight causal checkpoint saved under
``tmp_path``, a tiny Mozc-format directory (six POS ids, a small dictionary,
a random connection matrix, a one-rule ``segmenter.def``) and an evalset
config pointing at it, plus hand-built lattices for the N-best order. No real
Mozc data or trained checkpoint is needed, and nothing is skipped.
"""

from __future__ import annotations

import copy
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

import lattice_scorer.dict.loader as loader_mod
import lattice_scorer.segmenter as segmenter_mod
import lattice_scorer.testvectors as tv
from lattice_scorer.crf import reference
from lattice_scorer.crf.scores import LatticeScores
from lattice_scorer.dict.loader import ConnectionMatrix
from lattice_scorer.evalset.partition import content_hash
from lattice_scorer.evaluation import top_n_surfaces
from lattice_scorer.lattice.node import Lattice, Node
from lattice_scorer.model import DEFAULT_MODEL_CONFIG, LatticeScorer, ModelConfig, Vocab
from lattice_scorer.normalize import load_normalizer
from lattice_scorer.training.checkpoint import CHECKPOINT_FORMAT, save_checkpoint

PROJECT_DIR = Path(__file__).resolve().parent.parent
NUM_POS = 6
UNK_POS = 5
ID_DEF = [
    "0 BOS/EOS",
    "1 助詞,格助詞,一般,*,*,*,が",
    "2 動詞,自立,*,*,五段・ラ行,基本形,降る",
    "3 名詞,固有名詞,一般,*,*,*,*",
    "4 助詞,係助詞,*,*,*,*,は",
    f"{UNK_POS} 名詞,一般,*,*,*,*,*",
]
DICTIONARY = [
    ("あめ", 5, 5, 3000, "雨"),
    ("あめ", 5, 5, 4000, "飴"),
    ("あ", 3, 3, 6000, "亜"),
    ("め", 5, 5, 5000, "目"),
    ("が", 1, 1, 500, "が"),
    ("ふる", 2, 2, 3500, "降る"),
    ("ふる", 3, 3, 5000, "古"),
    ("きょう", 5, 5, 2500, "今日"),
    ("は", 4, 4, 400, "は"),
    ("じ", 3, 3, 2000, "時"),
]
SENTENCES = [
    {"id": 1, "left_context": "", "input": "あめ", "output": "雨"},
    {"id": 2, "left_context": "今日は朝から空が暗くて、傘を持って出かけようか迷っていたけれど、やはり", "input": "あめがふる", "output": "雨が降る"},
    {"id": 3, "left_context": "", "input": "3じ", "output": "3時"},
    {"id": 4, "left_context": "きょうは", "input": "きょうはあめ", "output": "今日は雨"},
]
CHARS = "あいうえおかきくけこがふるめじょはー雨飴亜目降古今日時朝空暗傘持出迷やり3"


# --------------------------------------------------------------------------- fixtures


def write_checkpoint(path: Path, h_last: bool = False, seed: int = 5) -> None:
    config = ModelConfig.from_dict(
        {**DEFAULT_MODEL_CONFIG, "d_model": 32, "layers": 2, "heads": 4, "ffn": 64, "cand_hidden": 16, "pos_dim": 8, "h_last": h_last}
    )
    torch.manual_seed(seed)
    vocab = Vocab.build(CHARS)
    model = LatticeScorer(config, len(vocab), NUM_POS).eval()
    with torch.no_grad():
        model.alpha.fill_(0.0012388)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "step": 321,
        "model": model.state_dict(),
        "config": {"seed": 0, "model": config.to_dict()},
        "mozc_commit": "40437a0731f6b358a5478b74f346e8c121c37342",
        "dataset_revision": "rev",
        "subsets": {"train_wikipedia.jsonl": 1},
        "vocab": vocab.to_dict(),
        "cost_stats": {"mean": 7526.238698985087, "std": 7628.673827492459},
        "num_pos_ids": NUM_POS,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(path, payload)


def write_mozc(mozc: Path) -> Path:
    mozc.mkdir(parents=True, exist_ok=True)
    (mozc / "id.def").write_text("\n".join(ID_DEF) + "\n", encoding="utf-8")
    rng = np.random.default_rng(3)
    costs = rng.integers(-300, 4000, size=NUM_POS * NUM_POS)
    (mozc / "connection_single_column.txt").write_text(
        f"{NUM_POS}\n" + "".join(f"{int(c)}\n" for c in costs), encoding="utf-8"
    )
    rows = "".join(f"{k}\t{lid}\t{rid}\t{cost}\t{s}\n" for k, lid, rid, cost, s in DICTIONARY)
    for name in loader_mod.DICTIONARY_FILES:
        (mozc / name).write_text(rows if name.endswith("00.txt") else "", encoding="utf-8")
    # Noun followed by a particle is not a bunsetsu boundary.
    (mozc / "segmenter.def").write_text("名詞 助詞 false\n", encoding="utf-8")
    return mozc


def write_evalset_config(path: Path) -> Path:
    raw = yaml.safe_load((PROJECT_DIR / "configs" / "evalset.yaml").read_text(encoding="utf-8"))
    raw["lattice"]["unk_pos_id"] = UNK_POS
    raw["normalization_table"] = str(PROJECT_DIR / "configs" / "normalization.yaml")
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return path


def write_sentences(path: Path, sentences: list[dict]) -> Path:
    path.write_text(yaml.safe_dump({"sentences": sentences}, allow_unicode=True), encoding="utf-8")
    return path


class Env:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.checkpoint = root / "ck" / "checkpoint.pt"
        write_checkpoint(self.checkpoint)
        self.mozc = write_mozc(root / "mozc")
        self.evalset = write_evalset_config(root / "evalset.yaml")
        self.sentences = write_sentences(root / "sentences.yaml", SENTENCES)
        self.manifest = root / "manifest.tsv"
        self.manifest.write_text("subset\trow_index\tcontent_hash\tkind\tcut_reading\tcut_output\n", encoding="utf-8")

    def generate(self, out_dir: Path, **kw) -> list[Path]:
        return tv.generate(
            kw.get("checkpoint", self.checkpoint),
            out_dir,
            kw.get("sentences", self.sentences),
            kw.get("mozc", self.mozc),
            self.evalset,
            log=lambda msg: None,
        )

    def argv(self, out_dir: Path, **kw) -> list[str]:
        return [
            "generate",
            "--checkpoint", str(kw.get("checkpoint", self.checkpoint)),
            "--out-dir", str(out_dir),
            "--sentences", str(kw.get("sentences", self.sentences)),
            "--mozc-dir", str(kw.get("mozc", self.mozc)),
            "--evalset-config", str(self.evalset),
        ]


@pytest.fixture(scope="module")
def env(tmp_path_factory: pytest.TempPathFactory) -> Env:
    return Env(tmp_path_factory.mktemp("tv"))


@pytest.fixture(scope="module")
def generated(env: Env) -> Path:
    out = env.root / "vectors"
    env.generate(out)
    return out


def load(path: Path) -> dict:
    return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))


def payload(path: Path) -> bytes:
    return gzip.decompress(path.read_bytes())


NAMES = ["01.json.gz", "02.json.gz", "03.json.gz", "04.json.gz"]


# --------------------------------------------------------------------------- E6


def test_e6_regeneration_is_byte_identical(env: Env, generated: Path, tmp_path: Path) -> None:
    again = tmp_path / "again"
    assert tv.main(env.argv(again)) == 0
    names = sorted(p.name for p in generated.iterdir())
    assert names == NAMES
    assert sorted(p.name for p in again.iterdir()) == names
    for name in names:
        compressed = (generated / name).read_bytes()
        assert compressed == (again / name).read_bytes(), name  # byte-identical .json.gz on regeneration
        # Fixed gzip header: magic, mtime 0, no file name (FNAME flag clear).
        assert compressed[:2] == b"\x1f\x8b"
        assert int.from_bytes(compressed[4:8], "little") == 0
        assert not compressed[3] & 0x08
        raw = gzip.decompress(compressed)
        assert tv.compress_vector(raw) == compressed
        text = raw.decode("utf-8")
        assert "\\u" not in text  # characters as UTF-8, not escapes
        data = json.loads(text)
        assert tuple(data) == tv.TESTVECTOR_KEYS
        assert tv.dump_vector(data) == raw
        assert tv.read_vector(generated / name) == data
        assert raw.endswith(b"}\n")
        # No indentation (INTENT C1): one line, compact separators.
        assert b"\n" not in raw[:-1]
        assert '": ' not in text and '", ' not in text
        # Characters with their ids alongside.
        spec = data["onnx_inputs"]
        assert len(spec["tokens"]) == spec["read_offset"] + len(data["reading"])
        assert spec["tokens"][spec["read_offset"] - 1] == Vocab.SEP
        assert all(isinstance(t, int) for t in spec["tokens"])
        assert [len(n["surface"]) for n in data["nodes"]] == spec["surface_len"]
        # Number format: ints stay ints, floats are JSON numbers.
        assert all(type(n[k]) is int for n in data["nodes"] for k in ("start", "end", "lid", "rid", "cost", "is_unk"))
        assert all(type(e["conn_cost"]) is int and type(e["edge_score"]) is float for e in data["edges"])
        assert all(type(e["is_boundary"]) is bool for e in data["edges"])
        assert all(type(s) is float for s in data["node_scores"])
        assert all(type(c) is float for c in spec["node_cost"]) and type(spec["read_offset"]) is int
        assert type(data["model"]["step"]) is int and type(data["model"]["alpha"]) is float
        assert '"cost":32767,' in text or all(n["cost"] != 32767 for n in data["nodes"])
    v1 = load(generated / "01.json.gz")
    assert v1["reading"] == "あめ" and v1["output"] == "雨" and "雨" in [n["surface"] for n in v1["nodes"]]
    assert '"surface":"雨"' in payload(generated / "01.json.gz").decode("utf-8")


def test_generated_vector_contents(env: Env, generated: Path) -> None:
    import hashlib

    sha = hashlib.sha256(env.checkpoint.read_bytes()).hexdigest()
    loaded, info = tv.load_model(env.checkpoint)
    v2 = load(generated / "02.json.gz")
    assert v2["model"] == {"checkpoint_sha256": sha, "step": 321, "alpha": info["alpha"]}
    # Context longer than 32 characters: only its last 32 reach the tokens.
    ctx = SENTENCES[1]["left_context"]
    assert len(ctx) > 32 and v2["left_context"] == ctx
    assert v2["onnx_inputs"]["tokens"][:32] == loaded.vocab.encode(ctx[-32:])
    assert v2["onnx_inputs"]["read_offset"] == 33
    # BOS/EOS score 0; node scores equal the model forward.
    assert v2["node_scores"][0] == 0.0 and v2["node_scores"][-1] == 0.0
    nodes = [Node(*(n[k] for k in tv.NODE_KEYS)) for n in v2["nodes"]]
    lattice = Lattice(v2["reading"], nodes)
    conn = loader_mod.load_connection(env.mozc / "connection_single_column.txt")
    assert tv.model_node_scores(loaded, ctx, lattice, conn) == v2["node_scores"]
    # Edge scores in float64; every lattice edge once with an embedded boundary decision.
    alpha = v2["model"]["alpha"]
    assert all(e["edge_score"] == -alpha * e["conn_cost"] for e in v2["edges"])
    assert [(e["from"], e["to"]) for e in v2["edges"]] == tv.lattice_edges(lattice)
    pos = loader_mod.load_id_def(env.mozc / "id.def")
    seg = segmenter_mod.load_segmenter(env.mozc / "segmenter.def", pos)
    for e in v2["edges"]:
        assert e["is_boundary"] == seg.is_boundary(nodes[e["from"]].rid, nodes[e["to"]].lid)
    assert any(not e["is_boundary"] for e in v2["edges"])  # 雨 -> が is no boundary
    # Identity node for the digit.
    v3 = load(generated / "03.json.gz")
    assert any(n["surface"] == "3" and n["is_unk"] == 1 and n["lid"] == UNK_POS for n in v3["nodes"])
    # Marginals: probabilities, first segment sorted by (end, surface).
    for name in NAMES:
        data = load(generated / name)
        m = data["marginals"]
        assert len(m["node"]) == len(data["nodes"]) and len(m["boundary"]) == max(len(data["reading"]) - 1, 0)
        keys = [(f["end"], f["surface"]) for f in m["first_segment"]]
        assert keys == sorted(keys) and abs(sum(f["p"] for f in m["first_segment"]) - 1.0) < 1e-9
        assert tv.check_vector(data) == []


# --------------------------------------------------------------------------- E7


def tie_lattice() -> tuple[Lattice, list[float]]:
    """Reading あい: 亜+い / 阿+い / 愛 / あい(two nodes) with ties and a shared surface."""
    nodes = [
        Node(0, 0, "", 0, 0, 0, 0),
        Node(0, 1, "亜", 1, 1, 100, 0),
        Node(0, 1, "阿", 1, 1, 100, 0),
        Node(0, 1, "あ", 2, 2, 100, 0),
        Node(0, 2, "愛", 3, 3, 100, 0),
        Node(0, 2, "あい", 4, 4, 100, 0),
        Node(1, 2, "い", 2, 2, 100, 0),
        Node(2, 2, "", 0, 0, 0, 0),
    ]
    # Every path scores -2.0 except 愛 (-1.0): 亜+い, 阿+い, あ+い, あい tie.
    scores = [0.0, -1.0, -1.0, -1.0, -1.0, -2.0, -1.0, 0.0]
    return Lattice("あい", nodes), scores


class ZeroConn:
    def cost(self, rid: int, lid: int) -> int:
        return 0


def test_e7_path_nbest_top5() -> None:
    lattice, node_scores = tie_lattice()
    vocab = Vocab.build("亜阿あ愛いー")
    from lattice_scorer.export.inputs import spec_inputs

    sentence = tv.Sentence(1, "", "あい", "愛")
    info = {"checkpoint_sha256": "0" * 64, "step": 1, "alpha": 0.5}
    data = tv.build_vector(sentence, "あい", lattice, node_scores, 0.5, ZeroConn(), lambda r, l: True, spec_inputs("", lattice, vocab), info)
    scores = LatticeScores(node=tuple(node_scores), edge=lambda a, b: 0.0)
    want = reference.nbest(lattice, scores, tv.NBEST_K)
    assert tv.NBEST_K == 5
    assert [tuple(e["path"]) for e in data["nbest"]] == want
    assert len(data["nbest"]) == 5
    assert data["nbest"][0]["path"] == data["viterbi"]["path"] == [0, 4, 7]
    # Ties ordered by path_order_key.
    ranked = sorted(want, key=lambda p: (-reference.path_score(lattice, scores, p), reference.path_order_key(lattice, p)))
    assert ranked == want
    assert [e["score"] for e in data["nbest"]] == [-1.0, -2.0, -2.0, -2.0, -2.0]
    # Path N-best keeps both "あい" paths; the evaluation's distinct-surface N-best does not.
    surfaces = [e["surface"] for e in data["nbest"]]
    assert surfaces.count("あい") == 2
    distinct = top_n_surfaces(lattice, scores, 5)
    assert list(distinct) != surfaces and len(set(distinct)) == len(distinct)
    assert tv.check_vector(json.loads(tv.dump_vector(data))) == []


# --------------------------------------------------------------------------- check_vector tampering


def _interior_edge(data: dict) -> int:
    n = len(data["reading"])
    nodes = data["nodes"]
    for j, e in enumerate(data["edges"]):
        p = nodes[e["from"]]["end"]
        if 0 < p < n and e["to"] != len(nodes) - 1:
            return j
    raise AssertionError("no interior edge")


def test_check_vector_detects_tampering(generated: Path) -> None:
    base = load(generated / "02.json.gz")
    assert tv.check_vector(base) == []

    def problems(mutate) -> list[str]:
        data = copy.deepcopy(base)
        mutate(data)
        return tv.check_vector(data)

    def node_score(d: dict) -> None:
        d["node_scores"][1] += 1e-6

    found = problems(node_score)
    assert found and any(p.startswith(("viterbi.score", "marginals.", "nbest[")) for p in found), found

    def edge_score(d: dict) -> None:
        d["edges"][3]["edge_score"] += 1e-3

    assert any(p.startswith("edges[3].edge_score") for p in problems(edge_score))

    def drop_edge(d: dict) -> None:
        del d["edges"][0]

    assert any(p.startswith("edges:") for p in problems(drop_edge))

    j = _interior_edge(base)

    def flip_boundary(d: dict) -> None:
        d["edges"][j]["is_boundary"] = not d["edges"][j]["is_boundary"]

    found = problems(flip_boundary)
    assert found and all("boundary" in p or "first_segment" in p for p in found), found

    def bad_boundary_type(d: dict) -> None:
        d["edges"][j]["is_boundary"] = 1

    assert any("is_boundary" in p for p in problems(bad_boundary_type))

    def marginal(d: dict) -> None:
        d["marginals"]["node"][2] += 1e-6

    assert any(p.startswith("marginals.node[2]") for p in problems(marginal))

    def log_z(d: dict) -> None:
        d["marginals"]["log_z"] += 1e-6

    assert any(p.startswith("marginals.log_z") for p in problems(log_z))

    def first_segment(d: dict) -> None:
        d["marginals"]["first_segment"][0]["p"] += 1e-6

    assert any(p.startswith("marginals.first_segment") for p in problems(first_segment))

    def nbest_path(d: dict) -> None:
        d["nbest"][0], d["nbest"][1] = d["nbest"][1], d["nbest"][0]

    assert any(p.startswith("nbest[0]") for p in problems(nbest_path))

    def key_order(d: dict) -> None:
        d["output"] = d.pop("output")

    d = dict(base)
    key_order(d)
    found = tv.check_vector(d)
    assert found and found[0].startswith("keys:"), found

    def onnx(d: dict) -> None:
        d["onnx_inputs"]["node_cost"][1] += 1.0

    assert any(p.startswith("onnx_inputs.node_cost") for p in problems(onnx))

    def bos_score(d: dict) -> None:
        d["node_scores"][0] = 0.5

    assert any(p.startswith("node_scores") for p in problems(bos_score))


def test_check_dir_names_files_and_canonical_bytes(env: Env, generated: Path, tmp_path: Path, capsys) -> None:
    import shutil

    d = tmp_path / "vectors"
    shutil.copytree(generated, d)
    assert tv.check_dir(d, env.manifest) == {n: [] for n in NAMES}
    # Non-canonical payload (indented JSON), a tampered value, a non-zero gzip mtime,
    # a named gzip header, and a file that does not gunzip.
    data = load(d / "01.json.gz")
    indented = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    (d / "01.json.gz").write_bytes(tv.compress_vector(indented))
    data = load(d / "03.json.gz")
    data["marginals"]["node"][1] += 0.01
    (d / "03.json.gz").write_bytes(tv.compress_vector(tv.dump_vector(data)))
    canonical4 = payload(d / "04.json.gz")
    (d / "04.json.gz").write_bytes(gzip.compress(canonical4, compresslevel=tv.GZIP_LEVEL, mtime=1234567890))
    named = d / "05.json.gz"
    with named.open("wb") as raw_fh, gzip.GzipFile(filename="05.json", mode="wb", fileobj=raw_fh, mtime=0) as fh:
        fh.write(payload(d / "02.json.gz"))
    (d / "06.json.gz").write_bytes(b"not gzip at all")
    result = tv.check_dir(d, env.manifest)
    assert result["01.json.gz"] == ["file: payload bytes are not the canonical dump_vector form"]
    assert result["03.json.gz"] and result["03.json.gz"][0].startswith("marginals.node[1]")
    assert result["04.json.gz"] == ["file: gzip header mtime is 1234567890, not 0"]
    assert "file: gzip header carries a file name" in result["05.json.gz"]
    assert result["06.json.gz"] and result["06.json.gz"][0].startswith("file: does not gunzip")
    assert result["02.json.gz"] == []
    capsys.readouterr()
    assert tv.main(["check", "--dir", str(d), "--manifest", str(env.manifest)]) == 1
    out = capsys.readouterr().out
    assert "01.json.gz: file: payload bytes are not the canonical" in out and "03.json.gz: marginals.node[1]" in out
    assert "04.json.gz: file: gzip header mtime" in out and "05.json.gz: file: gzip header carries a file name" in out
    assert "02.json.gz" not in out


def test_e8_check_needs_no_mozc_or_checkpoint(env: Env, generated: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args, **kwargs):
        raise AssertionError("check must not load Mozc files, the segmenter, or a checkpoint")

    monkeypatch.setattr(segmenter_mod, "load_segmenter", boom)
    monkeypatch.setattr(loader_mod, "load_mozc", boom)
    monkeypatch.setattr(loader_mod, "load_connection", boom)
    monkeypatch.setattr(loader_mod, "load_id_def", boom)
    monkeypatch.setattr(torch, "load", boom)
    assert tv.main(["check", "--dir", str(generated), "--manifest", str(env.manifest)]) == 0
    for path in sorted(generated.glob("*.json.gz")):
        data = load(path)
        assert all(isinstance(e["is_boundary"], bool) for e in data["edges"])
        assert tv.check_vector(data) == []


def test_check_cli_exit_2(env: Env, tmp_path: Path, generated: Path) -> None:
    assert tv.main(["check", "--dir", str(tmp_path / "missing"), "--manifest", str(env.manifest)]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert tv.main(["check", "--dir", str(empty), "--manifest", str(env.manifest)]) == 2
    assert tv.main(["check", "--dir", str(generated), "--manifest", str(tmp_path / "no.tsv")]) == 2


# --------------------------------------------------------------------------- N1


def test_n1_evalset_collisions(env: Env, generated: Path, tmp_path: Path) -> None:
    data = load(generated / "02.json.gz")
    assert tv.evalset_collisions(data, env.manifest) == []
    planted = tmp_path / "manifest.tsv"
    h_out = content_hash(data["reading"], data["output"])
    h_nb = content_hash(data["reading"], data["nbest"][1]["surface"])
    planted.write_text(
        "subset\trow_index\tcontent_hash\tkind\tcut_reading\tcut_output\n"
        f"train_wikipedia.jsonl\t1\t{h_out}\tfull\t5\t4\n"
        f"train_wikipedia.jsonl\t2\t{h_nb}\tfull\t5\t4\n",
        encoding="utf-8",
    )
    found = tv.evalset_collisions(data, planted)
    assert any("(reading, output)" in p and h_out in p for p in found)
    assert any("nbest[1].surface" in p and h_nb in p for p in found)
    result = tv.check_dir(generated, planted)
    assert any("evalset collision" in p for p in result["02.json.gz"])


def test_n1_committed_sentences_do_not_hit_the_evalset() -> None:
    normalizer = load_normalizer()
    sentences = tv.load_sentences(tv.DEFAULT_SENTENCES)
    hashes = tv.manifest_hashes(tv.DEFAULT_MANIFEST)
    for s in sentences:
        assert content_hash(normalizer.normalize(s.input).text, s.output) not in hashes, s.id


def test_sentence_file_spread() -> None:
    raw = yaml.safe_load(tv.DEFAULT_SENTENCES.read_text(encoding="utf-8"))
    entries = raw["sentences"]
    assert len(entries) == 20
    assert all(set(e) == {"id", "left_context", "input", "output"} for e in entries)
    sentences = tv.load_sentences(tv.DEFAULT_SENTENCES)
    assert sorted(s.id for s in sentences) == list(range(1, 21))
    normalizer = load_normalizer()
    readings = [normalizer.normalize(s.input).text for s in sentences]
    assert all(2 <= len(r) <= 24 for r in readings), [len(r) for r in readings]
    assert min(len(r) for r in readings) == 2 and max(len(r) for r in readings) >= 20
    assert sum(s.left_context == "" for s in sentences) >= 6
    assert sum(s.left_context != "" for s in sentences) >= 6
    assert any(len(s.left_context) > 32 for s in sentences)
    assert any(any(c.isascii() and c.isalnum() for c in r) for r in readings)
    assert any(any(c.isdigit() for c in r) for r in readings) and any(any(c.isascii() and c.isalpha() for c in r) for r in readings)
    # At least three one-word inputs (short, single-bunsetsu candidates).
    assert sum(len(r) <= 5 and s.left_context == "" for s, r in zip(sentences, readings)) >= 3
    assert all(s.output and s.output != s.input for s in sentences)


# --------------------------------------------------------------------------- generate errors


def test_generate_exit_2(env: Env, tmp_path: Path, capsys) -> None:
    out = tmp_path / "out"
    assert tv.main(env.argv(out, checkpoint=tmp_path / "missing.pt")) == 2
    assert "error: checkpoint not found" in capsys.readouterr().err

    hlast = tmp_path / "hlast.pt"
    write_checkpoint(hlast, h_last=True)
    assert tv.main(env.argv(out, checkpoint=hlast)) == 2
    assert "h_last" in capsys.readouterr().err

    assert tv.main(env.argv(out, sentences=tmp_path / "none.yaml")) == 2
    assert "sentence file not found" in capsys.readouterr().err

    mozc = write_mozc(tmp_path / "mozc")
    (mozc / "segmenter.def").unlink()
    assert tv.main(env.argv(out, mozc=mozc)) == 2
    assert "segmenter.def" in capsys.readouterr().err

    long_input = "あめ" * 33  # 66 characters > 64
    too_long = write_sentences(tmp_path / "long.yaml", [SENTENCES[0], {"id": 7, "left_context": "", "input": long_input, "output": "x"}])
    assert tv.main(env.argv(out, sentences=too_long)) == 2
    err = capsys.readouterr().err
    assert "error: sentence 7:" in err and "64" in err
    assert not out.exists() or not any(out.iterdir())
