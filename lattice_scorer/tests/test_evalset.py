"""Fixed eval set: split rule, E11, E9 cut rule, E10 idempotency, manifest shape, and the overlap check.

Offline: hand-made lattices, fixture dictionaries, and synthetic in-memory row
streams; no network, no Mozc.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pytest

from lattice_scorer.crf.reference import best_gold_path, path_order_key
from lattice_scorer.crf.scores import neural_free_scores
from lattice_scorer.data.stream import SUBSETS, Row
from lattice_scorer.dict.loader import ConnectionMatrix, DictEntry
from lattice_scorer.evalset import __main__ as cli
from lattice_scorer.evalset.build import (
    FULL,
    MANIFEST_HEADER,
    PARTIAL,
    TEXT_KEYS,
    ManifestRow,
    build_evalset,
    check_records,
    choose_cut,
    cut_candidates,
    parse_manifest,
    regenerate_records,
    render_manifest,
    render_meta,
    render_text,
    write_build,
)
from lattice_scorer.evalset.config import ConfigError, EvalsetConfig, load_evalset_config
from lattice_scorer.evalset.partition import EVAL_MODULUS, content_hash, is_train_row, partition_of
from lattice_scorer.coverage.classify import Filters
from lattice_scorer.lattice import LatticeConfig, build_lattice, gold_paths
from lattice_scorer.lattice.node import Lattice, Node
from lattice_scorer.normalize import DEFAULT_RULES_PATH, NormalizedReading, load_normalizer

NORMALIZER = load_normalizer()
CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "evalset.yaml"
UNK = 3
LATTICE = LatticeConfig(unk_pos_id=UNK)


class _RaisingNormalizer:
    def normalize(self, original: str) -> NormalizedReading:
        raise ValueError("rule table failure")


def _find_rows(partition: str, count: int, start: int = 0) -> list[Row]:
    out: list[Row] = []
    i = start
    words = [("キシャ", "記者"), ("トウキョウ", "東京"), ("ニ", "に"), ("ハ", "は"), ("ナニ", "なに")]
    while len(out) < count:
        picks, k = [], i + 1
        while k:
            k, d = divmod(k, len(words))
            picks.append(words[d])
        row = Row(SUBSETS[0], "".join(p[0] for p in picks), "".join(p[1] for p in picks), None)
        if partition_of(content_hash(NORMALIZER.normalize(row.input).text, row.output)) == partition:
            out.append(row)
        i += 1
    return out


# --- hash and partition rule ---------------------------------------------------


def test_content_hash_and_partition_rule() -> None:
    expected = hashlib.sha256("きしゃ\x00記者".encode("utf-8")).hexdigest()
    assert content_hash("きしゃ", "記者") == expected
    assert expected == expected.lower() and len(expected) == 64
    assert EVAL_MODULUS == 32
    assert partition_of("00000000" + "f" * 56) == "eval"
    assert partition_of("00000020" + "0" * 56) == "eval"
    assert partition_of("00000001" + "0" * 56) == "train"
    assert partition_of("0000001f" + "0" * 56) == "train"
    # Only the first 8 hex digits count.
    assert partition_of("00000040" + "1" * 56) == partition_of("00000040" + "2" * 56) == "eval"


def test_is_train_row() -> None:
    train = _find_rows("train", 3)
    evals = _find_rows("eval", 3)
    assert all(is_train_row(r, NORMALIZER) for r in train)
    assert not any(is_train_row(r, NORMALIZER) for r in evals)
    # Normalization failure: neither partition claims the row for training.
    assert is_train_row(train[0], _RaisingNormalizer()) is False


def test_hash_uses_the_normalized_reading() -> None:
    # Katakana and hiragana readings normalize to the same text, so the same content hash.
    a = Row(SUBSETS[0], "キシャ", "記者", None)
    b = Row(SUBSETS[1], "きしゃ", "記者", "left")
    ha = content_hash(NORMALIZER.normalize(a.input).text, a.output)
    hb = content_hash(NORMALIZER.normalize(b.input).text, b.output)
    assert ha == hb
    assert is_train_row(a, NORMALIZER) == is_train_row(b, NORMALIZER)


# --- E11 -----------------------------------------------------------------------


def test_e11_duplicates_land_in_the_same_partition() -> None:
    for row in [*_find_rows("eval", 2), *_find_rows("train", 2)]:
        copy = Row(row.source, row.input, row.output, "different left context")
        stream = [row, Row(row.source, "ナニ", "なに", None), copy]
        hashes = [content_hash(NORMALIZER.normalize(r.input).text, r.output) for r in stream]
        # Row indices 0 and 2: same content, same hash, same partition.
        assert hashes[0] == hashes[2]
        assert partition_of(hashes[0]) == partition_of(hashes[2])
        assert is_train_row(stream[0], NORMALIZER) == is_train_row(stream[2], NORMALIZER)


def test_e11_build_keeps_or_drops_duplicates_together() -> None:
    evals = _find_rows("eval", 4)
    trains = _find_rows("train", 4)
    rows = [*evals, *trains, *evals, *trains]
    cfg = _config(rows_per_subset=100, subsets=(SUBSETS[0],))
    manifest, meta = build_evalset(cfg, NORMALIZER, ENTRIES, CONNECTION, lambda s: list(rows))
    indices = [m.row_index for m in manifest]
    assert indices == [0, 1, 2, 3, 8, 9, 10, 11]
    assert [m.content_hash for m in manifest[:4]] == [m.content_hash for m in manifest[4:]]
    assert meta["per_subset"][SUBSETS[0]]["extracted"] == 8


# --- E9 cut rule ---------------------------------------------------------------


def _bos() -> Node:
    return Node(0, 0, "", 0, 0, 0, 0)


def _eos(n: int) -> Node:
    return Node(n, n, "", 0, 0, 0, 0)


def _zero_connection(size: int = 4) -> ConnectionMatrix:
    return ConnectionMatrix(np.zeros((size, size), dtype=np.int32))


def test_e9_partial_cut_at_best_gold_boundary() -> None:
    conn = _zero_connection()
    # 記+者 (cost 200) beats 記者 (cost 500): cut after 記 at reading 1, output 1.
    lat = Lattice(
        "きしゃ",
        [
            _bos(),
            Node(0, 1, "記", 1, 1, 100, 0),
            Node(0, 1, "き", 1, 1, 10, 0),
            Node(0, 3, "記者", 1, 1, 500, 0),
            Node(1, 3, "者", 1, 1, 100, 0),
            Node(1, 3, "しゃ", 1, 1, 10, 0),
            _eos(3),
        ],
    )
    gold = gold_paths(lat, "記者")
    assert gold is not None
    for seed in range(5):
        assert choose_cut(lat, gold, conn, random.Random(seed)) == (1, 1)

    # 記者 (cost 50) is the best gold path: no inner boundary, the row stays full.
    lat2 = Lattice("きしゃ", [n if n.surface != "記者" else Node(0, 3, "記者", 1, 1, 50, 0) for n in lat.nodes])
    gold2 = gold_paths(lat2, "記者")
    assert choose_cut(lat2, gold2, conn, random.Random(0)) is None

    # Output positions follow state_edges, not reading positions: 東京|都|に over とうきょうとに.
    lat3 = Lattice(
        "とうきょうとに",
        [
            _bos(),
            Node(0, 5, "東京", 1, 1, 100, 0),
            Node(0, 6, "東京都", 1, 1, 900, 0),
            Node(5, 6, "都", 1, 1, 100, 0),
            Node(6, 7, "に", 1, 1, 100, 0),
            _eos(7),
        ],
    )
    gold3 = gold_paths(lat3, "東京都に")
    states = best_gold_path(lat3, gold3, neural_free_scores(lat3, conn, 1.0, 1.0))
    assert cut_candidates(lat3, states) == [(5, 2), (6, 3)]
    seen = {choose_cut(lat3, gold3, conn, random.Random(seed)) for seed in range(50)}
    assert seen == {(5, 2), (6, 3)}
    # Seeded: the same seed always gives the same cut.
    assert choose_cut(lat3, gold3, conn, random.Random(7)) == choose_cut(lat3, gold3, conn, random.Random(7))


def test_e9_cut_uses_e2_tie_order_and_connection_costs() -> None:
    # Two gold paths with equal score: 記+者 and 記者; the smaller path_order_key wins.
    lat = Lattice(
        "きしゃ",
        [
            _bos(),
            Node(0, 1, "記", 1, 1, 100, 0),
            Node(0, 3, "記者", 1, 1, 200, 0),
            Node(1, 3, "者", 1, 1, 100, 0),
            _eos(3),
        ],
    )
    gold = gold_paths(lat, "記者")
    conn = _zero_connection()
    split, whole = (0, 1, 3, 4), (0, 2, 4)
    expected = None if path_order_key(lat, whole) < path_order_key(lat, split) else (1, 1)
    assert choose_cut(lat, gold, conn, random.Random(0)) == expected
    # A large connection cost between 記 and 者 makes 記者 the best path.
    matrix = np.zeros((4, 4), dtype=np.int32)
    matrix[1, 1] = 1000
    lat2 = Lattice(
        "きしゃ",
        [_bos(), Node(0, 1, "記", 2, 1, 100, 0), Node(0, 3, "記者", 2, 2, 200, 0), Node(1, 3, "者", 1, 2, 100, 0), _eos(3)],
    )
    assert choose_cut(lat2, gold_paths(lat2, "記者"), ConnectionMatrix(matrix), random.Random(0)) is None


# --- synthetic build (E10) -----------------------------------------------------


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
    ("カン", "漢"),  # mostly oov
]


def _synthetic_rows(subset: str, count: int, seed: int) -> list[Row]:
    rng = random.Random(seed)
    rows: list[Row] = []
    for i in range(count):
        picks = [rng.choice(WORDS) for _ in range(rng.randint(1, 7))]
        reading = "".join(p[0] for p in picks)
        output = "".join(p[1] for p in picks)
        if i % 97 == 0:
            reading = "漢字"
        rows.append(Row(subset, reading, output, f"ctx{i % 5}" if i % 3 else None))
    return rows


STREAMS = {s: _synthetic_rows(s, 4000, i) for i, s in enumerate(SUBSETS)}


def _stream(subset: str):
    return iter(STREAMS[subset])


def _config(tmp: Path | None = None, **overrides) -> EvalsetConfig:
    base = Path(tmp) if tmp else Path("/nonexistent")
    values = dict(
        manifest=base / "manifest.tsv",
        meta=base / "meta.json",
        text=base / "eval.jsonl",
        normalization_table=DEFAULT_RULES_PATH,
        filters=Filters(2, 60),
        lattice=LATTICE,
        subsets=SUBSETS,
        rows_per_subset=30,
        partial_fraction=0.5,
        selection_method="buffered_shuffle",
        seed=20261213,
        buffer_size=20,
        stride=3,
    )
    values.update(overrides)
    return EvalsetConfig(**values)


def test_e10_build_is_byte_identical(tmp_path: Path) -> None:
    cfg = _config()
    rows_a, meta_a = build_evalset(cfg, NORMALIZER, ENTRIES, CONNECTION, _stream)
    rows_b, meta_b = build_evalset(cfg, NORMALIZER, ENTRIES, CONNECTION, _stream)
    write_build(tmp_path / "a", rows_a, meta_a)
    write_build(tmp_path / "b", rows_b, meta_b)
    for name in ("manifest.tsv", "meta.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert sorted(p.name for p in (tmp_path / "a").iterdir()) == ["manifest.tsv", "meta.json"]
    meta_text = render_meta(meta_a)
    assert str(tmp_path) not in meta_text and "/home/" not in meta_text
    assert meta_a["normalization_table"] == "configs/normalization.yaml"

    # Shape: 30 rows per subset, sorted by subset then row_index, about half partial.
    assert [m.subset for m in rows_a] == [SUBSETS[0]] * 30 + [SUBSETS[1]] * 30
    for subset in SUBSETS:
        mine = [m for m in rows_a if m.subset == subset]
        assert [m.row_index for m in mine] == sorted(m.row_index for m in mine)
        per = meta_a["per_subset"][subset]
        assert per["covered"] == 30 and per["extracted"] >= 30
        assert per["full"] + per["partial"] == 30
        assert per["partial"] == sum(m.kind == PARTIAL for m in mine)
        assert 0 < per["partial"] <= 15
        # Selection is seeded, not the stream head.
        eval_indices = [
            i
            for i, r in enumerate(STREAMS[subset])
            if partition_of(content_hash(NORMALIZER.normalize(r.input).text, r.output)) == "eval"
        ]
        assert [m.row_index for m in mine] != sorted(eval_indices)[:30]

    # A different seed selects differently.
    rows_c, _ = build_evalset(_config(seed=1), NORMALIZER, ENTRIES, CONNECTION, _stream)
    assert render_manifest(rows_c) != render_manifest(rows_a)


def test_build_rows_are_valid_samples() -> None:
    rows, _ = build_evalset(_config(), NORMALIZER, ENTRIES, CONNECTION, _stream)
    by_key = {(r.source, i): r for s in SUBSETS for i, r in enumerate(STREAMS[s])}
    for m in rows:
        row = by_key[(m.subset, m.row_index)]
        reading = NORMALIZER.normalize(row.input)
        assert content_hash(reading.text, row.output) == m.content_hash
        assert partition_of(m.content_hash) == "eval"
        if m.kind == FULL:
            assert (m.cut_reading, m.cut_output) == (len(reading.text), len(row.output))
            continue
        assert 0 < m.cut_reading < len(reading.text)
        assert 0 < m.cut_output < len(row.output)
        cut_input = row.input[: reading.offsets[m.cut_reading]]
        cut_reading = NORMALIZER.normalize(cut_input)
        assert cut_reading.text == reading.text[: m.cut_reading]
        lat = build_lattice(cut_reading, cut_input, ENTRIES, LATTICE)
        assert gold_paths(lat, row.output[: m.cut_output]) is not None


def test_stride_selection_and_zero_rows() -> None:
    cfg = _config(selection_method="stride", rows_per_subset=10)
    rows, meta = build_evalset(cfg, NORMALIZER, ENTRIES, CONNECTION, _stream)
    assert len(rows) == 20
    rows2, _ = build_evalset(cfg, NORMALIZER, ENTRIES, CONNECTION, _stream)
    assert render_manifest(rows) == render_manifest(rows2)
    empty, meta0 = build_evalset(_config(rows_per_subset=0), NORMALIZER, ENTRIES, CONNECTION, _stream)
    assert empty == [] and render_manifest(empty) == MANIFEST_HEADER + "\n"
    assert meta0["per_subset"][SUBSETS[0]] == {"extracted": 0, "covered": 0, "full": 0, "partial": 0, "streamed": 0}


# --- manifest shape (N3) -------------------------------------------------------


def test_manifest_header_has_no_text_columns() -> None:
    rows, _ = build_evalset(_config(), NORMALIZER, ENTRIES, CONNECTION, _stream)
    text = render_manifest(rows)
    header = text.split("\n")[0]
    assert header == "subset\trow_index\tcontent_hash\tkind\tcut_reading\tcut_output"
    assert not {"input", "output", "left_context"} & set(header.split("\t"))
    assert "\r" not in text and text.endswith("\n")
    assert parse_manifest(text) == rows
    # No dataset text in any manifest cell.
    outputs = {r.output for s in SUBSETS for r in STREAMS[s]}
    cells = {c for line in text.split("\n")[1:] for c in line.split("\t")}
    assert not cells & outputs


def test_committed_manifest_header_has_no_text_columns() -> None:
    committed = load_evalset_config(CONFIG_PATH).manifest
    if not committed.is_file():
        pytest.skip(f"committed manifest absent: {committed}")
    first = committed.read_bytes().split(b"\n", 1)[0].decode("utf-8")
    assert first == MANIFEST_HEADER


# --- regenerate and check (E10, E11) -------------------------------------------


def _built():
    rows, meta = build_evalset(_config(), NORMALIZER, ENTRIES, CONNECTION, _stream)
    return rows, meta


def test_regenerate_is_byte_identical_and_checks_clean() -> None:
    rows, _ = _built()
    a = render_text(regenerate_records(rows, NORMALIZER, _stream))
    b = render_text(regenerate_records(rows, NORMALIZER, _stream))
    assert a == b
    records = [json.loads(line) for line in a.splitlines()]
    assert len(records) == len(rows)
    for m, r in zip(rows, records):
        assert list(r) == sorted(TEXT_KEYS)
        assert (r["subset"], r["row_index"], r["kind"]) == (m.subset, m.row_index, m.kind)
        assert r["output"] == r["full_output"][: m.cut_output]
        assert r["full_input"].startswith(r["input"])
        if m.kind == FULL:
            assert r["input"] == r["full_input"] and r["output"] == r["full_output"]
        else:
            assert NORMALIZER.normalize(r["input"]).text == NORMALIZER.normalize(r["full_input"]).text[: m.cut_reading]
    assert check_records(records, rows, NORMALIZER) == []


def test_regenerate_fails_on_hash_mismatch() -> None:
    rows, _ = _built()
    bad = [ManifestRow(rows[0].subset, rows[0].row_index, "0" * 64, rows[0].kind, rows[0].cut_reading, rows[0].cut_output), *rows[1:]]
    with pytest.raises(Exception, match="content hash"):
        regenerate_records(bad, NORMALIZER, _stream)


def test_check_reports_injected_train_row() -> None:
    rows, _ = _built()
    records = [json.loads(line) for line in render_text(regenerate_records(rows, NORMALIZER, _stream)).splitlines()]
    train = _find_rows("train", 1)[0]
    train_hash = content_hash(NORMALIZER.normalize(train.input).text, train.output)

    # A train row listed consistently in manifest and text is still overlap.
    m0 = rows[0]
    injected_rows = [ManifestRow(m0.subset, m0.row_index, train_hash, FULL, 3, len(train.output)), *rows[1:]]
    injected = [dict(records[0], content_hash=train_hash, full_input=train.input, full_output=train.output), *records[1:]]
    assert check_records(injected, injected_rows, NORMALIZER) == [(m0.subset, m0.row_index)]

    # Train text under an eval manifest hash fails the hash comparison.
    swapped = [dict(records[1], full_input=train.input, full_output=train.output), *records[2:]]
    failing = check_records([records[0], *swapped], rows, NORMALIZER)
    assert failing == [(rows[1].subset, rows[1].row_index)]

    # Missing rows count too.
    assert check_records(records[:-1], rows, NORMALIZER) == [(rows[-1].subset, rows[-1].row_index)]


# --- CLI -----------------------------------------------------------------------


def _write_cli_config(tmp_path: Path, **drop) -> Path:
    text = CONFIG_PATH.read_text(encoding="utf-8")
    text = text.replace("manifest: evalsets/m002/manifest.tsv", f"manifest: {tmp_path / 'manifest.tsv'}")
    text = text.replace("meta: evalsets/m002/meta.json", f"meta: {tmp_path / 'meta.json'}")
    text = text.replace("text: data/evalset/m002/eval.jsonl", f"text: {tmp_path / 'eval.jsonl'}")
    for key in drop:
        text = "\n".join(line for line in text.split("\n") if not line.startswith(f"{key}:"))
    path = tmp_path / "evalset.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_config_loads_and_names_bad_keys(tmp_path: Path) -> None:
    cfg = load_evalset_config(CONFIG_PATH)
    assert cfg.manifest.as_posix().endswith("lattice_scorer/evalsets/m002/manifest.tsv")
    assert cfg.meta.as_posix().endswith("lattice_scorer/evalsets/m002/meta.json")
    assert cfg.text.as_posix().endswith("lattice_scorer/data/evalset/m002/eval.jsonl")
    assert cfg.rows_per_subset == 2500 and cfg.subsets == SUBSETS
    assert cfg.lattice == LatticeConfig(1851, 16, 32, 8, 32767, 32767, 16383)
    assert cfg.filters == Filters(2, 60)
    with pytest.raises(ConfigError, match="rows_per_subset"):
        load_evalset_config(_write_cli_config(tmp_path, rows_per_subset=True))


def test_cli_check_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows, meta = _built()
    write_build(tmp_path, rows, meta)
    records = regenerate_records(rows, NORMALIZER, _stream)
    (tmp_path / "eval.jsonl").write_bytes(render_text(records).encode("utf-8"))
    config = _write_cli_config(tmp_path)

    assert cli.main(["check", "--config", str(config)]) == 0
    assert capsys.readouterr().out == "overlap: 0\n"

    train = _find_rows("train", 1)[0]
    bad = [dict(records[0], full_input=train.input, full_output=train.output), *records[1:]]
    (tmp_path / "bad.jsonl").write_bytes(render_text(bad).encode("utf-8"))
    assert cli.main(["check", "--config", str(config), "--text", str(tmp_path / "bad.jsonl")]) == 1
    out = capsys.readouterr().out
    assert out.splitlines() == ["overlap: 1", f"{rows[0].subset}\t{rows[0].row_index}"]

    assert cli.main(["check", "--config", str(config), "--text", str(tmp_path / "missing.jsonl")]) == 2
    assert capsys.readouterr().err.startswith("error: ")
    assert cli.main(["check", "--config", str(tmp_path / "nope.yaml")]) == 2
    assert cli.main(["check", "--config", str(_write_cli_config(tmp_path, partial_fraction=True))]) == 2
    assert "partial_fraction" in capsys.readouterr().err
