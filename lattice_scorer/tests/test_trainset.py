"""Training set: selection from the training partition, augmentation (E2, E3), shards (E1), and the overlap check (N1).

Offline: fixture dictionaries and synthetic in-memory row streams injected
through the ``stream`` argument; no network, no Mozc.
"""

from __future__ import annotations

import dataclasses
import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from lattice_scorer.coverage.classify import Filters
from lattice_scorer.crf.reference import best_gold_path
from lattice_scorer.crf.scores import neural_free_scores
from lattice_scorer.data.stream import SUBSETS, Row
from lattice_scorer.dict.loader import ConnectionMatrix, DictEntry
from lattice_scorer.evalset.build import ManifestRow, cut_candidates, render_manifest
from lattice_scorer.evalset.config import EvalsetConfig
from lattice_scorer.evalset.partition import EVAL, TRAIN, content_hash, is_train_row, partition_of
from lattice_scorer.lattice import LatticeConfig, build_lattice, gold_paths
from lattice_scorer.normalize import DEFAULT_RULES_PATH, load_normalizer
from lattice_scorer.trainset import TrainSample, open_trainset, write_trainset
from lattice_scorer.trainset import __main__ as cli
from lattice_scorer.trainset.augment import Working, augment_row, truncate_context
from lattice_scorer.trainset.build import TrainsetDirError, build_trainset, check_trainset
from lattice_scorer.trainset.config import ConfigError, TrainsetConfig, load_trainset_config
from lattice_scorer.trainset.shards import shard_name

NORMALIZER = load_normalizer()
PROJECT = Path(__file__).resolve().parent.parent
UNK = 3
LATTICE = LatticeConfig(unk_pos_id=UNK)
NUM_POS_IDS = 4


def _entries(*items: tuple[str, str, int]) -> dict[str, list[DictEntry]]:
    out: dict[str, list[DictEntry]] = {}
    for key, surface, cost in items:
        k = NORMALIZER.normalize_key(key)
        out.setdefault(k, []).append(DictEntry(k, 1, 2, cost, surface))
    return out


ENTRIES = _entries(
    ("きしゃ", "記者", 500),
    ("き", "記", 300),
    ("しゃ", "者", 300),
    ("とうきょう", "東京", 400),
    ("と", "都", 600),
    ("に", "に", 50),
    ("は", "は", 50),
)
CONNECTION = ConnectionMatrix(np.arange(16, dtype=np.int32).reshape(4, 4) * 10)

WORDS = [
    ("キシャ", "記者"),
    ("キ", "記"),
    ("トウキョウ", "東京"),
    ("ト", "都"),
    ("ニ", "に"),
    ("ハ", "は"),
    ("ナニ", "なに"),
    ("モ", "モ"),
    ("１", "１"),  # identity node: the surface keeps the full-width digit, the reading has "1"
    ("カン", "漢"),  # mostly oov
]
CONTEXTS = [None, "", "短い文脈", "とても長い左文脈がここに続いていて三十二文字を超えるように書かれた一文です。"]


def _synthetic_rows(subset: str, count: int, seed: int) -> list[Row]:
    rng = random.Random(seed)
    rows: list[Row] = []
    for i in range(count):
        picks = [rng.choice(WORDS) for _ in range(rng.randint(1, 7))]
        rows.append(Row(subset, "".join(p[0] for p in picks), "".join(p[1] for p in picks), CONTEXTS[i % len(CONTEXTS)]))
    return rows


STREAMS = {s: _synthetic_rows(s, 1500, i) for i, s in enumerate(SUBSETS)}


def _stream(subset: str):
    return iter(STREAMS[subset])


def _evalset(tmp: Path | None = None) -> EvalsetConfig:
    base = Path(tmp) if tmp else Path("/nonexistent")
    return EvalsetConfig(
        manifest=base / "manifest.tsv",
        meta=base / "meta.json",
        text=base / "eval.jsonl",
        normalization_table=DEFAULT_RULES_PATH,
        filters=Filters(2, 60),
        lattice=LATTICE,
    )


def _config(tmp: Path | None = None, **overrides) -> TrainsetConfig:
    values = dict(
        evalset_config=Path("/nonexistent/evalset.yaml"),
        evalset=_evalset(tmp),
        out_dir=Path("/nonexistent/out"),
        subsets=SUBSETS,
        rows_per_subset=60,
        ctx_max_len=32,
        fractions={"partial": 0.3, "head_to_context": 0.2, "empty_context": 0.1},
        seed=20261214,
        buffer_size=50,
        shard_size=16,
    )
    values.update(overrides)
    return TrainsetConfig(**values)


def _build(out: Path, cfg: TrainsetConfig | None = None, stream=_stream) -> dict:
    return build_trainset(cfg or _config(), out, NORMALIZER, ENTRIES, CONNECTION, NUM_POS_IDS, stream)


def _all(path: Path) -> list[TrainSample]:
    return list(open_trainset(path))


def _gold_output(sample: TrainSample) -> str:
    """The output string spelled by the stored gold graph (every gold path spells the same output)."""
    p = sample.packed
    succ: dict[int, int] = {}
    for a, b in zip(p.gold_edge_src.tolist(), p.gold_edge_dst.tolist()):
        succ.setdefault(a, b)
    v = int(p.gold_sources[0])
    out = []
    while True:
        out.append(p.surface(int(p.gold_vertex_node[v])))
        if v not in succ:
            return "".join(out)
        v = succ[v]


def _row(subset: str, index: int) -> Row:
    return STREAMS[subset][index]


# --- E1 ------------------------------------------------------------------------


def _tree_bytes(path: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(path.iterdir())}


def test_e1_rebuild_is_byte_identical(tmp_path: Path) -> None:
    meta_a = _build(tmp_path / "a")
    meta_b = _build(tmp_path / "b")
    a, b = _tree_bytes(tmp_path / "a"), _tree_bytes(tmp_path / "b")
    assert meta_a == meta_b
    assert list(a) == ["meta.json", *[shard_name(i) for i in range(len(meta_a["shard_sizes"]))]]
    assert a == b
    assert meta_a["total"] == 120 and meta_a["shard_sizes"] == [16] * 7 + [8]

    # The decoded content (row order, lattices, gold, augmentation choices) matches too.
    sa, sb = _all(tmp_path / "a"), _all(tmp_path / "b")
    assert [(s.subset, s.source_row_index, s.augment, s.reading, s.left_context) for s in sa] == [
        (s.subset, s.source_row_index, s.augment, s.reading, s.left_context) for s in sb
    ]
    for x, y in zip(sa, sb):
        ax, ay = x.packed.to_arrays(), y.packed.to_arrays()
        assert ax.keys() == ay.keys()
        assert all(np.array_equal(ax[k], ay[k]) and ax[k].dtype == ay[k].dtype for k in ax)

    # M004: building another config into an existing build's directory is refused (never overwritten);
    # the same config is a no-op. A smaller build in a fresh directory has only its own shards;
    # a different seed changes the selection.
    with pytest.raises(TrainsetDirError, match="different config"):
        _build(tmp_path / "a", _config(rows_per_subset=10))
    assert _build(tmp_path / "a") == meta_a and _tree_bytes(tmp_path / "a") == a
    _build(tmp_path / "small", _config(rows_per_subset=10))
    assert sorted(p.name for p in (tmp_path / "small").iterdir()) == ["meta.json", shard_name(0), shard_name(1)]
    _build(tmp_path / "c", _config(seed=1))
    assert _tree_bytes(tmp_path / "c") != b


def test_shard_round_trip_and_lazy_reader(tmp_path: Path) -> None:
    meta = _build(tmp_path)
    ts = open_trainset(tmp_path)
    assert ts.meta == meta
    assert len(ts) == 120 and ts.shard_sizes == tuple(meta["shard_sizes"])
    first = ts.read_shard(0)
    assert len(first) == 16
    for s in first:
        assert isinstance(s, TrainSample)
        assert s.packed.has_gold and s.packed.reading_length == len(s.reading)
        assert set(s.augment) <= {"partial", "head_to_context", "empty_context"}
        assert list(s.augment) == sorted(s.augment, key=["partial", "head_to_context", "empty_context"].index)
    # A TrainSample written by a caller round-trips exactly (other tasks write synthetic sets this way).
    out = tmp_path / "copy"
    write_trainset(out, first[:5], {"note": "x"}, shard_size=2)
    again = open_trainset(out)
    assert again.meta == {"note": "x", "shard_sizes": [2, 2, 1]}
    copy = [s for i in range(3) for s in again.read_shard(i)]
    for x, y in zip(first[:5], copy):
        assert dataclasses.replace(x, packed=None) == dataclasses.replace(y, packed=None)
        ax, ay = x.packed.to_arrays(), y.packed.to_arrays()
        assert ax.keys() == ay.keys() and all(np.array_equal(ax[k], ay[k]) and ax[k].dtype == ay[k].dtype for k in ax)
    with pytest.raises(FileNotFoundError, match="missing"):
        open_trainset(tmp_path / "missing")
    (tmp_path / "nometa").mkdir()
    with pytest.raises(FileNotFoundError, match="meta.json"):
        open_trainset(tmp_path / "nometa")


# --- selection and N1 ------------------------------------------------------------


def test_selection_is_training_partition_covered_rows_only(tmp_path: Path) -> None:
    cfg = _config(rows_per_subset=100000)  # more than the streams hold: every covered train row is selected
    meta = _build(tmp_path, cfg)
    samples = _all(tmp_path)
    for subset in SUBSETS:
        rows = STREAMS[subset]
        stats = meta["per_subset"][subset]
        train_idx = [i for i, r in enumerate(rows) if is_train_row(r, NORMALIZER)]
        eval_idx = [i for i, r in enumerate(rows) if not is_train_row(r, NORMALIZER)]
        assert eval_idx, "the synthetic stream must contain eval-partition rows"
        got = sorted(s.source_row_index for s in samples if s.subset == subset)
        assert set(got) <= set(train_idx) and not set(got) & set(eval_idx)
        assert stats["streamed"] == len(rows) and stats["train_partition"] == len(train_idx)
        assert stats["prepared"] == len(train_idx)
        assert stats["selected"] == stats["covered"] == len(got) == meta["subsets"][subset]
        assert stats["selected"] + sum(stats["dropped"].values()) == stats["prepared"]
        assert stats["dropped"]["oov_or_reading_error"] > 0  # rows without a gold path are dropped and counted
    assert meta["total"] == len(samples)


def test_n1_partition_decided_on_the_original_row(tmp_path: Path) -> None:
    # Every row is cut or shifted; some transformed samples hash into the eval
    # partition, yet each sample is admitted by its original full row only.
    cfg = _config(rows_per_subset=100000, fractions={"partial": 0.5, "head_to_context": 0.5, "empty_context": 0.0})
    _build(tmp_path, cfg)
    samples = _all(tmp_path)
    transformed_eval = 0
    for s in samples:
        row = _row(s.subset, s.source_row_index)
        original_hash = content_hash(NORMALIZER.normalize(row.input).text, row.output)
        assert s.source_content_hash == original_hash and partition_of(original_hash) == TRAIN
        assert (s.source_input, s.source_output) == (row.input, row.output)
        if s.augment and partition_of(content_hash(s.reading, _gold_output(s))) == EVAL:
            transformed_eval += 1
    assert transformed_eval > 0, "the fixture must include a cut sample that would hash into the eval partition"

    # Conversely an eval-partition row is never admitted, even when its cut form would hash into train.
    evals = [(s, i) for s in SUBSETS for i, r in enumerate(STREAMS[s]) if not is_train_row(r, NORMALIZER)]
    selected = {(s.subset, s.source_row_index) for s in samples}
    assert evals and not selected & set(evals)


# --- E2 ------------------------------------------------------------------------


def _working(row: Row) -> Working:
    reading = NORMALIZER.normalize(row.input)
    lattice = build_lattice(reading, row.input, ENTRIES, LATTICE)
    gold = gold_paths(lattice, row.output)
    assert gold is not None
    return Working(row.input, reading, row.output, row.left_context or "", lattice, gold)


def _augment(w: Working, row_index: int, **fractions: float):
    f = {"partial": 0.0, "head_to_context": 0.0, "empty_context": 0.0, **fractions}
    return augment_row(
        w,
        seed=7,
        subset=SUBSETS[0],
        row_index=row_index,
        fractions=f,
        ctx_max_len=32,
        normalizer=NORMALIZER,
        entries=ENTRIES,
        connection=CONNECTION,
        lattice_config=LATTICE,
    )


def test_e2_augmentation_cuts_at_inner_gold_boundaries(tmp_path: Path) -> None:
    # トウキョウトニ -> 東京都に: inner boundaries (reading 5, output 2) and (6, 3).
    # The output cut comes from the gold state, not the reading position.
    w = _working(Row(SUBSETS[0], "トウキョウトニ", "東京都に", "前"))
    states = best_gold_path(w.lattice, w.gold, neural_free_scores(w.lattice, CONNECTION, 1.0, 1.0))
    allowed = dict(cut_candidates(w.lattice, states))
    assert allowed == {5: 2, 6: 3}
    seen_partial, seen_head = set(), set()
    for row_index in range(40):
        p = _augment(w, row_index, partial=1.0)
        assert p.augment == ("partial",) and p.counts["partial"] == 1
        r = len(p.sample.reading.text)
        assert r in allowed and p.sample.reading.text == w.reading.text[:r]
        assert p.sample.original == "トウキョウトニ"[:r] and p.sample.output == "東京都に"[: allowed[r]]
        assert p.sample.context == "前"
        assert gold_paths(p.sample.lattice, p.sample.output) is not None
        seen_partial.add(r)

        h = _augment(w, row_index, head_to_context=1.0)
        assert h.augment == ("head_to_context",)
        r = len(w.reading.text) - len(h.sample.reading.text)
        assert r in allowed and h.sample.reading.text == w.reading.text[r:]
        assert h.sample.output == "東京都に"[allowed[r] :]
        assert h.sample.context == "前" + "東京都に"[: allowed[r]]
        seen_head.add(r)
    assert seen_partial == seen_head == {5, 6}

    # Both: the head shift cuts the partial sample at one of its own inner boundaries.
    both = [_augment(w, i, partial=1.0, head_to_context=1.0) for i in range(40)]
    for b in both:
        assert b.augment in (("partial",), ("partial", "head_to_context"))
        if b.augment == ("partial", "head_to_context"):
            assert b.sample.reading.text == "と" and b.sample.output == "都" and b.sample.context == "前東京"
        else:
            assert b.counts["no_inner_boundary"] == 1  # the partial 東京 has no inner boundary
    assert {b.augment for b in both} == {("partial",), ("partial", "head_to_context")}

    # A row whose best gold path is one node has no inner boundary: kept as is and counted.
    single = _working(Row(SUBSETS[0], "トウキョウ", "東京", None))
    for row_index in range(5):
        r = _augment(single, row_index, partial=1.0, head_to_context=1.0)
        assert r.augment == () and r.counts["no_inner_boundary"] == 2
        assert r.sample.reading == single.reading and r.sample.output == "東京"

    # Built samples: each partial reading is a prefix and each shifted reading a suffix of the source reading.
    cfg = _config(rows_per_subset=100000, fractions={"partial": 0.5, "head_to_context": 0.5, "empty_context": 0.0})
    meta = _build(tmp_path, cfg)
    samples = _all(tmp_path)
    for s in samples:
        row = _row(s.subset, s.source_row_index)
        full = NORMALIZER.normalize(row.input).text
        gold_out = _gold_output(s)
        if s.augment == ("partial",):
            assert full.startswith(s.reading) and len(s.reading) < len(full) and row.output.startswith(gold_out)
        elif s.augment == ("head_to_context",):
            assert full.endswith(s.reading) and len(s.reading) < len(full) and row.output.endswith(gold_out)
            head = row.output[: len(row.output) - len(gold_out)]
            assert truncate_context((row.left_context or "") + head, 32) == s.left_context
        elif s.augment == ():
            assert s.reading == full and gold_out == row.output
    totals = {k: sum(meta["per_subset"][x][k] for x in SUBSETS) for k in ("partial", "head_to_context", "no_inner_boundary")}
    assert totals["partial"] == sum("partial" in s.augment for s in samples) > 0
    assert totals["head_to_context"] == sum("head_to_context" in s.augment for s in samples) > 0
    assert totals["no_inner_boundary"] > 0


# --- E3 ------------------------------------------------------------------------


def test_e3_empty_and_truncated_left_context(tmp_path: Path) -> None:
    assert truncate_context(None, 32) == ""
    assert truncate_context("", 32) == ""
    assert truncate_context("abc", 32) == "abc"
    long = "".join(chr(0x3042 + i % 80) for i in range(50))
    assert truncate_context(long, 32) == long[-32:]
    assert truncate_context("abc", 0) == ""

    # No augmentation: data-side empty contexts stay "", long ones keep their tail.
    none = {"partial": 0.0, "head_to_context": 0.0, "empty_context": 0.0}
    _build(tmp_path / "plain", _config(rows_per_subset=100000, fractions=none, ctx_max_len=8))
    plain = _all(tmp_path / "plain")
    for s in plain:
        row = _row(s.subset, s.source_row_index)
        assert s.augment == ()
        assert s.left_context == truncate_context(row.left_context, 8)
        assert len(s.left_context) <= 8 and isinstance(s.left_context, str)
    assert any(_row(s.subset, s.source_row_index).left_context is None and s.left_context == "" for s in plain)
    assert any(len(_row(s.subset, s.source_row_index).left_context or "") > 8 and len(s.left_context) == 8 for s in plain)

    # empty_context at 100%: every sample's context is "", even after a head shift.
    every = {"partial": 0.0, "head_to_context": 1.0, "empty_context": 1.0}
    _build(tmp_path / "empty", _config(fractions=every))
    empty = _all(tmp_path / "empty")
    assert all(s.left_context == "" and s.augment[-1] == "empty_context" for s in empty)
    # The empty-context draw is a fraction of the rows (seeded, independent per row).
    meta = _build(tmp_path / "some", _config(rows_per_subset=100000))
    n = meta["total"]
    k = sum(meta["per_subset"][x]["empty_context"] for x in SUBSETS)
    assert 0.03 * n < k < 0.2 * n


# --- meta ----------------------------------------------------------------------


def test_meta_counts_charset_and_cost_stats(tmp_path: Path) -> None:
    meta = _build(tmp_path)
    for key in ("dataset_revision", "mozc_commit", "seed", "ctx_max_len", "subsets", "total", "per_subset",
                "charset", "cost_stats", "num_pos_ids", "config", "shard_sizes"):
        assert key in meta
    for subset in SUBSETS:
        stats = meta["per_subset"][subset]
        for key in ("streamed", "train_partition", "covered", "selected", "partial", "head_to_context",
                    "empty_context", "no_inner_boundary"):
            assert isinstance(stats[key], int)
    assert meta["num_pos_ids"] == NUM_POS_IDS and meta["seed"] == 20261214 and meta["ctx_max_len"] == 32
    samples = _all(tmp_path)
    chars: set[str] = set()
    costs = []
    for s in samples:
        chars.update(s.reading)
        chars.update(s.left_context)
        chars.update("".join(s.packed.surface(i) for i in range(s.packed.num_nodes)))
        costs.extend(s.packed.node_cost[1:-1].tolist())
    assert meta["charset"] == "".join(sorted(chars))
    # The identity node keeps the full-width digit; the reading only has "1".
    assert "１" in meta["charset"] and "1" in meta["charset"]
    assert not any("１" in s.reading for s in samples)
    assert meta["cost_stats"]["mean"] == pytest.approx(float(np.mean(costs)))
    assert meta["cost_stats"]["std"] == pytest.approx(float(np.std(costs)))


def test_configs_load() -> None:
    full = load_trainset_config(PROJECT / "configs" / "trainset.yaml")
    assert full.rows_per_subset == 50000 and full.ctx_max_len == 32
    assert full.fractions == {"partial": 0.3, "head_to_context": 0.2, "empty_context": 0.1}
    assert full.subsets == SUBSETS
    assert full.out_dir.as_posix().endswith("lattice_scorer/data/trainset/m003")
    assert full.evalset.manifest.as_posix().endswith("lattice_scorer/evalsets/m002/manifest.tsv")
    smoke = load_trainset_config(PROJECT / "configs" / "trainset-smoke.yaml")
    assert smoke.out_dir.as_posix().endswith("lattice_scorer/data/trainset/smoke")
    assert 0 < smoke.rows_per_subset <= 200
    assert (smoke.fractions, smoke.ctx_max_len, smoke.subsets) == (full.fractions, full.ctx_max_len, full.subsets)


# --- check and CLI -------------------------------------------------------------


def _write_configs(tmp: Path, manifest_rows: list[ManifestRow], **overrides) -> Path:
    (tmp / "manifest.tsv").write_bytes(render_manifest(manifest_rows).encode("utf-8"))
    evalset = yaml.safe_load((PROJECT / "configs" / "evalset.yaml").read_text(encoding="utf-8"))
    evalset.update(manifest=str(tmp / "manifest.tsv"), meta=str(tmp / "meta.json"), text=str(tmp / "eval.jsonl"))
    evalset["normalization_table"] = str(DEFAULT_RULES_PATH)
    (tmp / "evalset.yaml").write_text(yaml.safe_dump(evalset), encoding="utf-8")
    raw = yaml.safe_load((PROJECT / "configs" / "trainset-smoke.yaml").read_text(encoding="utf-8"))
    raw.update(evalset_config=str(tmp / "evalset.yaml"), out_dir=str(tmp / "shards"))
    for key, value in overrides.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    path = tmp / "trainset.yaml"
    path.write_text(yaml.safe_dump(raw, allow_unicode=True), encoding="utf-8")
    return path


def test_check_reports_overlap(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _build(tmp_path / "shards")
    samples = _all(tmp_path / "shards")
    unrelated = ManifestRow(SUBSETS[0], 0, "0" * 64, "full", 2, 2)
    config = _write_configs(tmp_path, [unrelated])

    assert cli.main(["check", "--config", str(config)]) == 0
    assert capsys.readouterr().out == "overlap: 0\n"

    # A planted eval-manifest hash: that row is reported (subset and row index only, no text).
    planted = samples[3]
    config = _write_configs(tmp_path, [unrelated, ManifestRow(planted.subset, 9, planted.source_content_hash, "full", 2, 2)])
    assert cli.main(["check", "--config", str(config), "--shards", str(tmp_path / "shards")]) == 1
    out = capsys.readouterr().out
    assert out.splitlines() == ["overlap: 1", f"{planted.subset}\t{planted.source_row_index}"]

    # A planted eval-partition row (original text from the eval partition) is reported too.
    config = _write_configs(tmp_path, [unrelated])
    evals = [r for r in STREAMS[SUBSETS[1]] if not is_train_row(r, NORMALIZER)]
    bad = dataclasses.replace(
        samples[0],
        source_input=evals[0].input,
        source_output=evals[0].output,
        source_content_hash=content_hash(NORMALIZER.normalize(evals[0].input).text, evals[0].output),
    )
    write_trainset(tmp_path / "bad", [bad, *samples[1:4]], {}, shard_size=2)
    assert cli.main(["check", "--config", str(config), "--shards", str(tmp_path / "bad")]) == 1
    assert capsys.readouterr().out.splitlines() == ["overlap: 1", f"{bad.subset}\t{bad.source_row_index}"]

    eval_hashes = {samples[5].source_content_hash}
    checked, failing = check_trainset(open_trainset(tmp_path / "shards"), eval_hashes, NORMALIZER)
    assert checked == len(samples) and failing == [(samples[5].subset, samples[5].source_row_index)]


def test_cli_errors_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    base = tmp_path / "base"
    base.mkdir()
    good = _write_configs(base, [])
    # Missing shards directory.
    assert cli.main(["check", "--config", str(good), "--shards", str(tmp_path / "none")]) == 2
    assert capsys.readouterr().err.startswith("error: ")
    # Missing config file.
    assert cli.main(["check", "--config", str(tmp_path / "nope.yaml")]) == 2
    assert capsys.readouterr().err.startswith("error: ")
    # Missing Mozc files.
    assert cli.main(["build", "--config", str(good), "--mozc-dir", str(tmp_path / "nomozc")]) == 2
    assert "Mozc files missing" in capsys.readouterr().err

    cases = {
        "rows_per_subset": ("rows_per_subset", True),
        "ctx_max_len": ("ctx_max_len", -1),
        "augment.partial": ("augment", {"partial": 2.0, "head_to_context": 0.2, "empty_context": 0.1}),
        "augment.empty_context": ("augment", {"partial": 0.3, "head_to_context": 0.2}),
        "selection.buffer_size": ("selection", {"seed": 1, "buffer_size": "big"}),
        "shard_size": ("shard_size", 0),
        "subsets": ("subsets", ["nope.jsonl"]),
        "out_dir": ("out_dir", None),
        "unknown config key extra": ("extra", 1),
        "evalset_config": ("evalset_config", str(tmp_path / "missing-evalset.yaml")),
    }
    for i, (expected, (key, value)) in enumerate(cases.items()):
        d = tmp_path / f"c{i}"
        d.mkdir()
        config = _write_configs(d, [], **{key: value})
        assert cli.main(["check", "--config", str(config)]) == 2, expected
        err = capsys.readouterr().err
        assert err.startswith("error: ") and expected in err, (expected, err)
        with pytest.raises(ConfigError, match=expected.split()[-1]):
            load_trainset_config(config)
