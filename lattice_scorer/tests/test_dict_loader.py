"""Tests for lattice_scorer.dict.loader: fixture files in tmp_path plus real-data checks via mozc_dir."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from lattice_scorer.dict.loader import (
    DICTIONARY_FILES,
    UNKNOWN_POS_LABEL,
    DictEntry,
    load_connection,
    load_mozc,
)


def _write_connection(path: Path, n: int, values: list[int]) -> None:
    assert len(values) == n * n
    path.write_text("\n".join([str(n), *map(str, values)]) + "\n", encoding="utf-8")


def _write_fixture_dir(tmp_path: Path, dict_lines: list[str]) -> Path:
    d = tmp_path / "mozc"
    d.mkdir()
    (d / "id.def").write_text(
        "0 BOS/EOS,*,*,*,*,*,*\n1 名詞,一般,*,*,*,*,*\n2 助詞,格助詞,一般,*,*,*,が\n", encoding="utf-8"
    )
    _write_connection(d / "connection_single_column.txt", 3, [0, 10, 20, 30, 40, 50, 60, 70, 80])
    for name in DICTIONARY_FILES:
        (d / name).write_text("", encoding="utf-8")
    (d / DICTIONARY_FILES[0]).write_text("".join(line + "\n" for line in dict_lines), encoding="utf-8")
    return d


def test_connection_orientation_known_pair(tmp_path: Path) -> None:
    # Asymmetric N=3 matrix: value index i = rid_prev * N + lid_next.
    values = [0, 11, 12, 21, 22, 999, 31, -5, 33]
    path = tmp_path / "connection_single_column.txt"
    _write_connection(path, 3, values)
    conn = load_connection(path)
    assert conn.size == 3
    assert conn.cost(1, 2) == values[1 * 3 + 2] == 999
    assert conn.cost(2, 1) == values[2 * 3 + 1] == -5
    assert conn.cost(1, 2) != conn.cost(2, 1)
    for rid in range(3):
        for lid in range(3):
            assert conn.cost(rid, lid) == values[rid * 3 + lid]


def test_connection_malformed_line_fails(tmp_path: Path) -> None:
    path = tmp_path / "connection_single_column.txt"
    path.write_text("2\n0\n1\nx\n3\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r":4: malformed"):
        load_connection(path)
    path.write_text("2\n0\n1\n2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected 4"):
        load_connection(path)


def test_spelling_correction_rows_skipped_and_counted(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    d = _write_fixture_dir(
        tmp_path,
        [
            "きしゃ\t1\t1\t5000\t記者",
            "きしゃ\t1\t1\t5100\t汽車",
            "きしや\t1\t1\t7000\t記者\tSPELLING_CORRECTION",
            "が\t2\t2\t100\tが",
        ],
    )
    with caplog.at_level(logging.INFO, logger="lattice_scorer.dict.loader"):
        md = load_mozc(d)
    assert md.skipped_spelling_correction == 1
    assert "きしや" not in md.entries
    assert md.entries["きしゃ"] == [
        DictEntry("きしゃ", 1, 1, 5000, "記者"),
        DictEntry("きしゃ", 1, 1, 5100, "汽車"),
    ]
    e = md.entries["が"][0]
    assert (type(e.lid), type(e.rid), type(e.cost)) == (int, int, int)
    assert "skipped 1 SPELLING_CORRECTION" in caplog.text
    assert md.pos[0] == "BOS/EOS,*,*,*,*,*,*"
    assert md.pos_id(UNKNOWN_POS_LABEL) == 1
    with pytest.raises(KeyError):
        md.pos_id("名詞,一般")
    assert md.connection.cost(1, 2) == 50


def test_key_normalizer_applied_to_keys(tmp_path: Path) -> None:
    d = _write_fixture_dir(tmp_path, ["きしゃ\t1\t1\t5000\t記者"])
    md = load_mozc(d, key_normalizer=lambda s: s.upper() + "!")
    assert list(md.entries) == ["きしゃ!"]
    assert md.entries["きしゃ!"][0].key == "きしゃ!"
    assert md.entries["きしゃ!"][0].surface == "記者"


@pytest.mark.parametrize(
    "bad",
    [
        "きしゃ\t1\t1\t5000",
        "きしゃ\t1\t1\tabc\t記者",
        "きしゃ\t1\t1\t5000\t記者\tOTHER",
        "きしゃ\t1\t1\t5000\t記者\tSPELLING_CORRECTION\textra",
    ],
)
def test_malformed_dictionary_line_fails(tmp_path: Path, bad: str) -> None:
    d = _write_fixture_dir(tmp_path, ["が\t2\t2\t100\tが", bad])
    with pytest.raises(ValueError, match=r"dictionary00\.txt:2"):
        load_mozc(d)


def test_real_mozc_data(mozc_dir: Path) -> None:
    md = load_mozc(mozc_dir)
    assert len(md.pos) == 2672
    assert md.pos[0] == "BOS/EOS,*,*,*,*,*,*"
    assert UNKNOWN_POS_LABEL == "名詞,一般,*,*,*,*,*"
    assert md.connection.size == 2672
    assert md.connection.cost(0, 0) == 0
    assert md.skipped_spelling_correction == 60
    uid = md.pos_id(UNKNOWN_POS_LABEL)
    assert md.pos[uid] == "名詞,一般,*,*,*,*,*"
    total = sum(len(v) for v in md.entries.values())
    assert total == 1_281_974 - 60
