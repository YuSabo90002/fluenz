"""Tests for the simplified Mozc segmenter (spec §8.2, SYNTHESIS "Segmenter")."""

from __future__ import annotations

from pathlib import Path

import pytest

from lattice_scorer.dict.loader import load_id_def
from lattice_scorer.segmenter import load_segmenter, parse_rules, Segmenter

POS = {
    0: "BOS/EOS,*,*,*,*,*,*",
    1: "名詞,数,アラビア数字,*,*,*,*",
    2: "名詞,数,漢数字,*,*,*,*",
    3: "名詞,数,区切り文字,*,*,*,*",
    4: "名詞,接尾,助数詞,*,*,*,*",
    5: "名詞,接尾可能,人名,*,*,*,*",
    6: "助詞,格助詞,一般,*,*,*,が",
    7: "助詞,格助詞,連語,*,*,*,について",
    8: "動詞,自立,*,*,五段・ラ行,基本形,なる",
    9: "連体詞,*,*,*,*,*,この",
}


def _seg(text: str, tmp_path: Path) -> Segmenter:
    path = tmp_path / "segmenter.def"
    path.write_text(text, encoding="utf-8")
    return load_segmenter(path, POS)


def test_alternation(tmp_path: Path) -> None:
    seg = _seg("名詞,数,(アラビア数字|漢数字) 名詞,数,(アラビア数字|漢数字) false\n", tmp_path)
    assert seg.rule_count == 1
    for a in (1, 2):
        for b in (1, 2):
            assert seg.is_boundary(a, b) is False
    assert seg.is_boundary(1, 3) is True
    assert seg.is_boundary(3, 1) is True


def test_short_pattern_prefix_match(tmp_path: Path) -> None:
    seg = _seg("名詞,数 名詞,接尾 false\n", tmp_path)
    assert seg.rules[0].left_ids == {1, 2, 3}
    # String-prefix match as in Mozc's re.match: 名詞,接尾 also covers 名詞,接尾可能.
    assert seg.rules[0].right_ids == {4, 5}
    assert seg.is_boundary(1, 4) is False
    assert seg.is_boundary(3, 5) is False
    assert seg.is_boundary(4, 1) is True


def test_star_field_anchor_and_trailing_comma(tmp_path: Path) -> None:
    seg = _seg(
        "^助詞,*,*,*,*,*,(が|は)$ * false\n"
        "連体詞, ^名詞 false\n",
        tmp_path,
    )
    assert seg.rules[0].left_ids == {6}  # $ excludes について-style continuations
    assert seg.rules[1].left_ids == {9}
    assert seg.is_boundary(6, 8) is False
    assert seg.is_boundary(7, 8) is True
    assert seg.is_boundary(9, 1) is False
    assert seg.is_boundary(9, 6) is True


def test_star_whole_pattern_matches_everything(tmp_path: Path) -> None:
    seg = _seg("* 動詞 false\n", tmp_path)
    assert seg.rules[0].left_ids == frozenset(POS)
    assert all(seg.is_boundary(i, 8) is False for i in range(1, 10))


def test_whitespace_runs_and_comments(tmp_path: Path) -> None:
    seg = _seg(
        "# comment line\n\n名詞,数,区切り文字  名詞,数,漢数字\tfalse\n名詞,数      * FALSE\n",
        tmp_path,
    )
    assert seg.rule_count == 2
    assert seg.rules[0].line == 3
    assert seg.is_boundary(3, 2) is False
    assert seg.is_boundary(1, 8) is False


def test_first_match_precedence(tmp_path: Path) -> None:
    seg = _seg("名詞,数,漢数字 名詞,数 true\n名詞,数 名詞,数 false\n", tmp_path)
    assert seg.is_boundary(2, 1) is True
    assert seg.is_boundary(1, 2) is False
    seg2 = _seg("名詞,数 名詞,数 false\n名詞,数,漢数字 名詞,数 true\n", tmp_path)
    assert seg2.is_boundary(2, 1) is False


def test_default_true(tmp_path: Path) -> None:
    seg = _seg("名詞,数 名詞,数 false\n", tmp_path)
    assert seg.is_boundary(6, 8) is True
    assert seg.is_boundary(8, 6) is True
    empty = _seg("# no rules\n", tmp_path)
    assert empty.rule_count == 0
    assert all(empty.is_boundary(a, b) for a in POS for b in POS)


def test_bos_eos_always_boundary(tmp_path: Path) -> None:
    seg = _seg("* * false\n", tmp_path)
    assert seg.is_boundary(1, 2) is False
    for i in POS:
        assert seg.is_boundary(0, i) is True
        assert seg.is_boundary(i, 0) is True


@pytest.mark.parametrize(
    "line",
    ["名詞,数 false\n", "名詞,数 名詞 maybe\n", "名詞 名詞 名詞 true\n", "(名詞 名詞 true\n"],
)
def test_malformed_line_names_file_and_line(tmp_path: Path, line: str) -> None:
    path = tmp_path / "segmenter.def"
    path.write_text("# header\n" + line, encoding="utf-8")
    with pytest.raises(ValueError, match=rf"{path}:2:"):
        load_segmenter(path, POS)


def test_parse_rules_source_in_error() -> None:
    with pytest.raises(ValueError, match=r"^src:1:"):
        parse_rules("x\n", POS, "src")


def test_real_segmenter_def(mozc_dir: Path) -> None:
    seg_path = mozc_dir / "segmenter.def"
    if not seg_path.is_file():
        pytest.skip(f"Mozc segmenter.def not downloaded: {seg_path} is absent")
    pos = load_id_def(mozc_dir / "id.def")
    seg = load_segmenter(seg_path, pos)
    assert seg.rule_count == 101
    last = seg.rules[-1]
    assert (last.left, last.right, last.value) == ("*", "*", True)
    # A pattern matching no POS would silently fall through to the default;
    # Mozc's generator treats that as fatal. No exceptions at the pinned commit.
    empty = [
        (r.line, side, pat)
        for r in seg.rules[:-1]
        for side, pat, ids in (("left", r.left, r.left_ids), ("right", r.right, r.right_ids))
        if not ids
    ]
    assert empty == []
    # Spot checks against the file's rules.
    p = {s: i for i, s in pos.items()}
    arabic = p["名詞,数,アラビア数字,*,*,*,*"]
    kanji = p["名詞,数,漢数字,*,*,*,*"]
    assert seg.is_boundary(arabic, arabic) is False  # line 34
    assert seg.is_boundary(kanji, arabic) is True  # line 37
    assert seg.is_boundary(kanji, kanji) is False  # line 40
    assert seg.is_boundary(0, arabic) is True
