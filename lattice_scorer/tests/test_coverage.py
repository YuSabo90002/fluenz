"""Coverage report: drop-reason classification, counts, and report format.

Offline tests use small fixture dictionaries and synthetic rows (no network,
no Mozc). ``test_real_report`` checks a CLI-produced coverage.json only when
the environment variable LATTICE_COVERAGE_JSON names one.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml

from lattice_scorer.coverage import (
    COVERED,
    METADATA_KEYS,
    REASONS,
    TABLE_HEADER,
    Filters,
    SubsetCounts,
    build_report,
    classify_row,
    count_subset,
    render_json,
    render_markdown,
)
from lattice_scorer.coverage import __main__ as cli
from lattice_scorer.data.stream import SUBSETS, Row
from lattice_scorer.dict.loader import DictEntry
from lattice_scorer.lattice import LatticeConfig
from lattice_scorer.normalize import NormalizedReading, load_normalizer

NORMALIZER = load_normalizer()
CONFIG = LatticeConfig(unk_pos_id=1851)
WIKI = "train_wikipedia.jsonl"
CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "coverage.yaml"


def _entries(*items: tuple[str, str]) -> dict[str, list[DictEntry]]:
    out: dict[str, list[DictEntry]] = {}
    for key, surface in items:
        k = NORMALIZER.normalize_key(key)
        out.setdefault(k, []).append(DictEntry(k, 10, 10, 1000, surface))
    return out


ENTRIES = _entries(("きしゃ", "記者"), ("き", "記"), ("しゃ", "者"), ("とうきょう", "東京"))


def _row(reading: str, output: str) -> Row:
    return Row(WIKI, reading, output, None)


def _classify(row: Row, normalizer=NORMALIZER, entries=ENTRIES) -> str:
    return classify_row(row, normalizer, entries, CONFIG)


def _metadata(**extra) -> dict:
    meta = {k: 0 for k in METADATA_KEYS}
    meta.update(sampling_method="buffered_shuffle", mozc_commit="c", dataset_revision="r")
    meta.update(extra)
    return meta


class _RaisingNormalizer:
    def normalize(self, original: str) -> NormalizedReading:
        raise ValueError("rule table failure")


class _BrokenOffsetsNormalizer:
    def normalize(self, original: str) -> NormalizedReading:
        # Text of length 1 regardless of input, offsets that do not end at len(original).
        return NormalizedReading("あ", (0, 0))


# --- basic classification -------------------------------------------------


def test_covered_dictionary_and_unknown_paths() -> None:
    assert _classify(_row("キシャ", "記者")) == COVERED
    assert _classify(_row("トウキョウ", "東京")) == COVERED
    # Unknown hiragana nodes reproduce a hiragana output.
    assert _classify(_row("ナニモ", "なにも")) == COVERED


def test_no_gold_path_is_oov() -> None:
    assert _classify(_row("キシャ", "汽車")) == "oov_or_reading_error"


def test_normalization_failures_are_normalization_problem() -> None:
    row = _row("キシャ", "記者")
    assert _classify(row, normalizer=_RaisingNormalizer()) == "normalization_problem"
    assert _classify(row, normalizer=_BrokenOffsetsNormalizer()) == "normalization_problem"


# --- E4 -------------------------------------------------------------------


def test_e4_empty_and_all_dropped_subsets(tmp_path: Path) -> None:
    empty = count_subset(WIKI, [], _classify)
    assert empty.extracted == 0 and empty.covered == 0 and empty.coverage == 0.0
    assert empty.reasons == {r: 0 for r in REASONS}

    dropped_rows = [_row("ア", "亜"), _row("キシャ", "汽車"), _row("漢字", "漢字")]
    dropped = count_subset(SUBSETS[1], dropped_rows, _classify)
    assert dropped.extracted == 3 and dropped.covered == 0 and dropped.coverage == 0.0

    report = build_report(_metadata(), [empty, dropped])
    md = render_markdown(report)
    lines = md.splitlines()
    i = lines.index(TABLE_HEADER)
    zeros = " | ".join(["0"] * len(REASONS))
    assert lines[i + 2] == f"| {WIKI} | 0 | 0 | 0.00% | {zeros} |"
    assert lines[i + 3] == f"| {SUBSETS[1]} | 3 | 0 | 0.00% | 1 | 1 | 0 | 0 | 1 | 0 |"
    data = json.loads(render_json(report))
    assert data["subsets"][0]["coverage"] == 0
    assert data["subsets"][0]["reasons"] == {r: 0 for r in REASONS}
    assert data["subsets"][1]["coverage"] == 0

    # Through the CLI runner: one subset streams nothing, the other drops everything.
    rows = {WIKI: [], SUBSETS[1]: dropped_rows}
    _run_cli_offline(tmp_path, rows)
    md = (tmp_path / "out" / "coverage.md").read_text(encoding="utf-8")
    assert f"| {WIKI} | 0 | 0 | 0.00% | {zeros} |" in md
    assert f"| {SUBSETS[1]} | 3 | 0 | 0.00% | 1 | 1 | 0 | 0 | 1 | 0 |" in md


# --- E5 -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("length", "dropped"),
    [(0, True), (1, True), (2, False), (3, False), (59, False), (60, False), (61, True), (100, True)],
)
def test_e5_length_filter_bounds(length: int, dropped: bool) -> None:
    reading = "ア" * length
    output = "あ" * length
    outcome = _classify(_row(reading, output))
    if dropped:
        assert outcome == "length_filter"
    else:
        assert outcome == COVERED


def test_e5_bounds_come_from_filters() -> None:
    row = _row("アアア", "あああ")
    assert classify_row(row, NORMALIZER, ENTRIES, CONFIG, Filters(2, 3)) == COVERED
    assert classify_row(row, NORMALIZER, ENTRIES, CONFIG, Filters(2, 2)) == "length_filter"
    assert classify_row(row, NORMALIZER, ENTRIES, CONFIG, Filters(4, 60)) == "length_filter"


# --- E6 -------------------------------------------------------------------


def test_e6_length_counts_normalized_codepoints() -> None:
    # ー counts as one character each and runs are not collapsed.
    assert _classify(_row("ア" + "ー" * 59, "あ" + "ー" * 59)) == COVERED  # 60
    assert _classify(_row("ア" + "ー" * 60, "あ" + "ー" * 60)) == "length_filter"  # 61
    assert _classify(_row("ーー", "ーー")) == COVERED  # 2
    # Half-width katakana with a separate voiced mark: 2 original code points,
    # 1 normalized code point (ｶﾞ -> が), so the length is 1.
    assert _classify(_row("ｶﾞ", "が")) == "length_filter"
    assert _classify(_row("ｶﾞｶﾞ", "がが")) == COVERED
    # 60 normalized characters from 120 original code points stay.
    assert _classify(_row("ｶﾞ" * 60, "が" * 60)) == COVERED
    assert _classify(_row("ｶﾞ" * 61, "が" * 61)) == "length_filter"
    # Combining dakuten (U+3099) folds the same way.
    assert _classify(_row("ガ", "が")) == "length_filter"
    # Full-width ASCII folds to one half-width character each (length 2).
    assert _classify(_row("ＡＢ", "ＡＢ")) == COVERED


# --- E7 -------------------------------------------------------------------


def test_e7_first_matching_reason_only() -> None:
    # Each row matches every reason from its expected one onwards.
    cases = [
        # 1 char, kanji, output with extra digits and Latin, no gold path.
        (_row("漢", "1A"), "length_filter"),
        # kanji, extra digits, extra Latin, no gold path.
        (_row("漢キ", "12AB"), "reading_has_kanji"),
        # extra digits, extra Latin, no gold path.
        (_row("イチエー", "1A"), "number_read_as_kana"),
        # extra Latin, no gold path.
        (_row("エービー", "AB"), "latin_read_as_kana"),
        # no gold path only.
        (_row("キシャ", "汽車"), "oov_or_reading_error"),
    ]
    for row, expected in cases:
        assert _classify(row) == expected, row
    # A normalization failure is counted only once, as normalization_problem,
    # even for a row that would otherwise match every other reason.
    assert _classify(_row("漢", "1A"), normalizer=_RaisingNormalizer()) == "normalization_problem"

    counts = count_subset(WIKI, [r for r, _ in cases], _classify)
    assert counts.extracted == len(cases)
    assert counts.covered == 0
    assert counts.reasons == {r: (1 if r != "normalization_problem" else 0) for r in REASONS}


def test_e7_digit_and_latin_comparisons_are_relative_to_the_reading() -> None:
    # Digits and Latin letters present in the reading pass through identity nodes.
    assert _classify(_row("1ネン", "1ねん")) == COVERED
    assert _classify(_row("ＡＢ", "ＡＢ")) == COVERED  # full-width letters count
    assert _classify(_row("１２", "１２")) == COVERED  # full-width digits count
    assert _classify(_row("ニ", "２")) == "length_filter"
    assert _classify(_row("ニコ", "２個")) == "number_read_as_kana"
    assert _classify(_row("エーコ", "Ａ個")) == "latin_read_as_kana"


# --- E8 -------------------------------------------------------------------


def test_e8_integer_counts_sum_to_extracted(tmp_path: Path) -> None:
    rows = [
        _row("キシャ", "記者"),
        _row("キシャ", "記者"),
        _row("ナニ", "なに"),
        _row("ア", "亜"),
        _row("漢字", "漢字"),
        _row("イチ", "1"),
        _row("エー", "A"),
        _row("キシャ", "汽車"),
    ]
    counts = count_subset(WIKI, rows, _classify)
    assert counts.extracted == 8 and counts.covered == 3
    assert counts.covered + sum(counts.reasons.values()) == counts.extracted
    assert all(isinstance(v, int) for v in [counts.extracted, counts.covered, *counts.reasons.values()])

    report = build_report(_metadata(), [counts])
    data = json.loads(render_json(report))
    s = data["subsets"][0]
    assert s["covered"] + sum(s["reasons"].values()) == s["extracted"]
    assert all(isinstance(v, int) and not isinstance(v, bool) for v in s["reasons"].values())
    assert s["coverage"] == round(3 / 8, 6)
    md = render_markdown(report)
    assert f"| {WIKI} | 8 | 3 | 37.50% | 1 | 1 | 1 | 1 | 1 | 0 |" in md

    # Percentages come from the counts: 1/3 -> 33.33%, 2/3 -> 66.67%.
    third = SubsetCounts(WIKI)
    for outcome in (COVERED, "length_filter", "length_filter"):
        third.add(outcome)
    assert f"| {WIKI} | 3 | 1 | 33.33% |" in render_markdown(build_report(_metadata(), [third]))
    with pytest.raises(ValueError):
        third.add("not_a_reason")


# --- report format, determinism, N3 -----------------------------------------


def test_markdown_header_and_metadata_keys_exact() -> None:
    counts = count_subset(WIKI, [_row("キシャ", "記者")], _classify)
    md = render_markdown(build_report(_metadata(dataset_id="x", subsets=[WIKI]), [counts]))
    lines = md.splitlines()
    assert TABLE_HEADER == (
        "| subset | extracted | covered | coverage | length_filter | reading_has_kanji | "
        "number_read_as_kana | latin_read_as_kana | oov_or_reading_error | normalization_problem |"
    )
    assert lines.count(TABLE_HEADER) == 1
    bullets = [line for line in lines if line.startswith("- ")]
    assert [b.split(":", 1)[0][2:] for b in bullets] == list(METADATA_KEYS)


def _fixture_mozc(mozc_dir: Path) -> None:
    """A tiny Mozc-format dictionary (3 POS ids, 3x3 connection matrix)."""
    mozc_dir.mkdir()
    (mozc_dir / "id.def").write_text(
        "0 BOS/EOS,*,*,*,*,*,*\n1 名詞,一般,*,*,*,*,*\n2 名詞,サ変接続,*,*,*,*,*\n", encoding="utf-8"
    )
    (mozc_dir / "connection_single_column.txt").write_text("3\n" + "0\n" * 9, encoding="utf-8")
    dict_lines = "きしゃ\t2\t2\t100\t記者\nき\t2\t2\t200\t記\nしゃ\t2\t2\t200\t者\n"
    dict_lines += "きしゃ\t2\t2\t100\t貴社\tSPELLING_CORRECTION\n"
    for i in range(10):
        (mozc_dir / f"dictionary0{i}.txt").write_text(dict_lines if i == 0 else "", encoding="utf-8")


def _write_config(tmp_path: Path, unk_pos_id: int = 1, rows: int = 10) -> Path:
    cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    cfg["rows_per_subset"] = rows
    cfg["sampling"]["buffer_size"] = 4
    cfg["lattice"]["unk_pos_id"] = unk_pos_id
    path = tmp_path / "coverage.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return path


def _run_cli_offline(tmp_path: Path, rows: dict[str, list[Row]], out: str = "out", unk_pos_id: int = 1):
    mozc = tmp_path / "mozc"
    if not mozc.exists():
        _fixture_mozc(mozc)
    cfg = cli.load_config(_write_config(tmp_path, unk_pos_id))
    return cli.run(cfg, tmp_path / out, mozc, stream=lambda s: iter(rows[s]), log=lambda m: None)


SECRET_READING = "ヒミツノヨミカタ"
SECRET_OUTPUT = "秘密の読み方"


def test_cli_runner_is_deterministic_and_aggregate_only(tmp_path: Path) -> None:
    rows = {
        WIKI: [_row("キシャ", "記者"), _row(SECRET_READING, SECRET_OUTPUT), _row("ア", "亜")],
        SUBSETS[1]: [Row(SUBSETS[1], "キシャ", "記者", "左文脈テキスト")],
    }
    report = _run_cli_offline(tmp_path, rows, out="a")
    _run_cli_offline(tmp_path, rows, out="b")
    for name in ("coverage.json", "coverage.md"):
        a = (tmp_path / "a" / name).read_bytes()
        assert a == (tmp_path / "b" / name).read_bytes()
        text = a.decode("utf-8")
        for fragment in (SECRET_READING, SECRET_OUTPUT, "左文脈", "記者", str(tmp_path)):
            assert fragment not in text, (name, fragment)
    assert [s["subset"] for s in report["subsets"]] == list(SUBSETS)
    assert report["metadata"]["skipped_spelling_correction"] == 1
    assert report["metadata"]["unk_pos_id"] == 1
    wiki = report["subsets"][0]
    assert (wiki["extracted"], wiki["covered"]) == (3, 1)


def test_cli_rejects_unk_pos_id_mismatch(tmp_path: Path) -> None:
    with pytest.raises(cli.ConfigError, match="unk_pos_id"):
        _run_cli_offline(tmp_path, {WIKI: [], SUBSETS[1]: []}, unk_pos_id=2)


def test_cli_main_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Missing Mozc files: non-zero, names the missing file.
    empty_mozc = tmp_path / "nomozc"
    empty_mozc.mkdir()
    code = cli.main(["--config", str(_write_config(tmp_path)), "--out-dir", str(tmp_path / "o"),
                     "--mozc-dir", str(empty_mozc)])
    assert code != 0 and "id.def" in capsys.readouterr().err
    # Missing config key: non-zero, names the key.
    bad = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    del bad["sampling"]["seed"]
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(yaml.safe_dump(bad, allow_unicode=True), encoding="utf-8")
    code = cli.main(["--config", str(bad_path), "--out-dir", str(tmp_path / "o")])
    assert code != 0 and "sampling.seed" in capsys.readouterr().err
    # unk_pos_id mismatch against the loaded id.def: non-zero.
    mozc = tmp_path / "mozc"
    _fixture_mozc(mozc)
    code = cli.main(["--config", str(_write_config(tmp_path, unk_pos_id=2)), "--out-dir",
                     str(tmp_path / "o"), "--mozc-dir", str(mozc)])
    assert code != 0 and "unk_pos_id" in capsys.readouterr().err


def test_shipped_config_records_every_knob() -> None:
    cfg = cli.load_config(CONFIG_PATH)
    assert cfg["rows_per_subset"] == 3000
    assert (cfg["min_reading_length"], cfg["max_reading_length"]) == (2, 60)
    assert cfg["subsets"] == list(SUBSETS)
    assert cfg["normalization_table"] == "configs/normalization.yaml"
    assert cfg["unk_pos_id"] == 1851


# --- real report (only with LATTICE_COVERAGE_JSON) --------------------------

REAL_JSON = os.environ.get("LATTICE_COVERAGE_JSON")


@pytest.mark.skipif(not REAL_JSON, reason="set LATTICE_COVERAGE_JSON to a CLI-produced coverage.json")
def test_real_report() -> None:
    path = Path(REAL_JSON)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert [s["subset"] for s in data["subsets"]] == list(SUBSETS)
    for s in data["subsets"]:
        assert s["extracted"] >= 2000, s["subset"]
        assert set(s["reasons"]) == set(REASONS)
        assert s["covered"] + sum(s["reasons"].values()) == s["extracted"], s["subset"]
    meta = data["metadata"]
    for key in METADATA_KEYS:
        assert key in meta, key
    assert meta["mozc_commit"] == "40437a0731f6b358a5478b74f346e8c121c37342"
    assert meta["dataset_revision"] == "7d9c9ea36347b638a627c1d264da48ebc7eb38aa"
    md = (path.parent / "coverage.md").read_text(encoding="utf-8")
    lines = md.splitlines()
    i = lines.index(TABLE_HEADER)
    assert [line.split(" | ")[0][2:] for line in lines[i + 2 : i + 4]] == list(SUBSETS)
    bullets = [line.split(":", 1)[0][2:] for line in lines if line.startswith("- ")]
    assert bullets == list(METADATA_KEYS)
