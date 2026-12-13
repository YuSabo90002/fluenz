"""Reading normalizer: rule table semantics, pitfalls, and offset map."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from lattice_scorer.normalize import (
    DEFAULT_RULES_PATH,
    NormalizedReading,
    Normalizer,
    load_normalizer,
)

RULES = Path(__file__).resolve().parent.parent / "configs" / "normalization.yaml"

INPUTS = [
    "",
    "ヴァイオリンヵ月ヶ所ーー",
    "〜",
    "～",
    "ｶﾞｷﾞ",
    "が",
    "パン",
    "ＡＢＣ１２３",
    "、。・①㍍",
    "（かっこ）",
    "ゕゖ",
    "ﾊﾟﾝﾞ",
    "東京 Tokyo 2024!",
    "ｳﾞｧｲｵﾘﾝ",
]


@pytest.fixture(scope="module")
def norm() -> Normalizer:
    return load_normalizer(RULES)


def check_offsets(original: str, result: NormalizedReading) -> None:
    assert len(result.offsets) == len(result.text) + 1
    assert result.offsets[0] == 0
    assert result.offsets[-1] == len(original)
    assert all(a <= b for a, b in zip(result.offsets, result.offsets[1:]))


def test_default_path_is_config_file() -> None:
    assert DEFAULT_RULES_PATH == RULES
    assert load_normalizer().normalize("ヴ").text == "ゔ"


def test_katakana_small_ka_ke_and_long_vowel_runs(norm: Normalizer) -> None:
    result = norm.normalize("ヴァイオリンヵ月ヶ所ーー")
    assert result.text == "ゔぁいおりんか月け所ーー"
    check_offsets("ヴァイオリンヵ月ヶ所ーー", result)
    assert result.offsets == tuple(range(13))


def test_jaconv_small_ka_ke(norm: Normalizer) -> None:
    assert norm.normalize("ゕゖ").text == "かけ"


def test_wave_dash_matches_fullwidth_tilde(norm: Normalizer) -> None:
    assert norm.normalize("〜").text == norm.normalize("～").text
    # Both meet Mozc's key form after the width fold applied to keys too.
    assert norm.normalize_key("～") == norm.normalize("〜").text == "~"


def test_halfwidth_voiced_kana_offsets(norm: Normalizer) -> None:
    result = norm.normalize("ｶﾞｷﾞ")
    assert result.text == "がぎ"
    assert result.offsets == (0, 2, 4)
    assert "ｶﾞｷﾞ"[result.offsets[1] : result.offsets[2]] == "ｷﾞ"


def test_halfwidth_handakuten_and_vu(norm: Normalizer) -> None:
    result = norm.normalize("ﾊﾟﾝ")
    assert result.text == "ぱん"
    assert result.offsets == (0, 2, 3)
    assert norm.normalize("ｳﾞｧｲｵﾘﾝ").text == "ゔぁいおりん"


def test_combining_mark_folding(norm: Normalizer) -> None:
    result = norm.normalize("が")
    assert result.text == "が"
    assert result.offsets == (0, 2)
    result = norm.normalize("パン")
    assert result.text == "ぱん"
    assert result.offsets == (0, 2, 3)


def test_unpaired_halfwidth_mark_kept_as_spacing_mark(norm: Normalizer) -> None:
    result = norm.normalize("ﾝﾞ")
    assert result.text == "ん゛"
    assert result.offsets == (0, 1, 2)


def test_fullwidth_ascii_folded(norm: Normalizer) -> None:
    assert norm.normalize("ＡＢＣ１２３").text == "ABC123"
    assert norm.normalize("（かっこ）").text == "(かっこ)"
    # The same fold applies to dictionary keys, so （ meets Mozc's ( key.
    assert norm.normalize_key("（") == norm.normalize_key("(") == "("


def test_no_nfkc(norm: Normalizer) -> None:
    for ch in "、。・①㍍":
        assert norm.normalize(ch).text == ch
    assert norm.normalize("、。・①㍍").text == "、。・①㍍"


def test_passthrough_kanji_latin_digits_space(norm: Normalizer) -> None:
    assert norm.normalize("東京 Tokyo 2024!").text == "東京 Tokyo 2024!"


@pytest.mark.parametrize("original", INPUTS)
def test_offset_invariants_and_normalize_key(norm: Normalizer, original: str) -> None:
    result = norm.normalize(original)
    check_offsets(original, result)
    assert norm.normalize_key(original) == result.text
    # Every normalized character maps to a non-empty source span here.
    for i in range(len(result.text)):
        assert original[result.offsets[i] : result.offsets[i + 1]]


def test_normalized_reading_is_frozen(norm: Normalizer) -> None:
    result = norm.normalize("か")
    with pytest.raises(AttributeError):
        result.text = "x"  # type: ignore[misc]


def test_edited_rule_table_changes_behaviour(tmp_path: Path) -> None:
    data = yaml.safe_load(RULES.read_text(encoding="utf-8"))
    steps = {step["name"]: step for step in data["steps"]}
    steps["small_ka_ke"]["mapping"]["ゖ"] = "こ"
    steps["wave_dash"]["mapping"]["〜"] = "ー"
    steps["voiced_mark_folding"]["tables"]["dakuten"]["か"] = "X"
    edited = tmp_path / "normalization.yaml"
    edited.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")

    original = load_normalizer(RULES)
    custom = load_normalizer(edited)
    assert original.normalize("ヶ所").text == "け所"
    assert custom.normalize("ヶ所").text == "こ所"
    assert custom.normalize("〜").text == "ー"
    assert custom.normalize("ｶﾞ").text == "X"
    for text in INPUTS:
        assert custom.normalize_key(text) == custom.normalize(text).text


def test_removing_a_step_disables_it(tmp_path: Path) -> None:
    data = yaml.safe_load(RULES.read_text(encoding="utf-8"))
    data["steps"] = [s for s in data["steps"] if s["name"] != "katakana_to_hiragana"]
    edited = tmp_path / "normalization.yaml"
    edited.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    assert load_normalizer(edited).normalize("カナ").text == "カナ"


def test_invalid_rule_table_rejected(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("steps:\n  - name: x\n    kind: map\n    mapping: {'a': 'bc'}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_normalizer(bad)
    bad.write_text("steps:\n  - name: x\n    kind: nfkc\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_normalizer(bad)
