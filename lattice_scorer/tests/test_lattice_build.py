"""Lattice construction checked against an exhaustive brute-force enumeration.

Small hand-made dictionaries only (no Mozc data). The brute force below
re-derives every segmentation of a reading from the dictionary plus the
unknown/identity rules (spec §5.3, SYNTHESIS identity nodes), with or without
per-span top-k pruning (§5.4), and the set of BOS->EOS paths of the built
lattice must equal it.
"""

from __future__ import annotations

import random
from collections import Counter

import pytest

from lattice_scorer.dict.loader import DictEntry
from lattice_scorer.lattice import Lattice, LatticeConfig, Node, build_lattice
from lattice_scorer.normalize import NormalizedReading, load_normalizer

UNK = 1847
NORMALIZER = load_normalizer()
HUGE = 10**9


def _is_kana(ch: str) -> bool:
    return ch == "ー" or "ぁ" <= ch <= "ゖ"


def _kata(s: str) -> str:
    return "".join(chr(ord(c) + 0x60) if "ぁ" <= c <= "ゖ" else c for c in s)


def _index(entries: list[DictEntry]) -> dict[str, list[DictEntry]]:
    out: dict[str, list[DictEntry]] = {}
    for e in entries:
        out.setdefault(e.key, []).append(e)
    return out


def brute_force_paths(
    reading: NormalizedReading, original: str, entries: list[DictEntry], cfg: LatticeConfig, prune: bool
) -> Counter:
    """Every segmentation as a tuple of node tuples, counted with multiplicity."""
    text = reading.text
    n = len(text)

    def candidates(i: int) -> list[tuple]:
        out = []
        for j in range(i + 1, n + 1):
            span = text[i:j]
            if j - i <= cfg.max_word_len:
                hits = [e for e in entries if e.key == span]
                if prune:
                    hits = sorted(hits, key=lambda e: e.cost)[: cfg.topk_per_span]
                out += [(i, j, e.surface, e.lid, e.rid, e.cost, 0) for e in hits]
            all_kana = all(_is_kana(c) for c in span)
            if j - i == 1 and all_kana:
                out.append((i, j, span, UNK, UNK, cfg.unk_char_cost, 1))
                if _kata(span) != span:
                    out.append((i, j, _kata(span), UNK, UNK, cfg.unk_char_cost, 1))
            if 2 <= j - i <= cfg.unk_max_len and all_kana:
                out.append((i, j, _kata(span), UNK, UNK, cfg.unk_span_cost, 1))
            if j - i == 1 and not all_kana:
                surface = original[reading.offsets[i] : reading.offsets[j]]
                out.append((i, j, surface, UNK, UNK, cfg.identity_cost, 1))
        return out

    result: Counter = Counter()

    def rec(i: int, acc: tuple) -> None:
        if i == n:
            result[acc] += 1
            return
        for node in candidates(i):
            rec(node[1], acc + (node,))

    rec(0, ())
    return result


def lattice_paths(lat: Lattice) -> Counter:
    """Every BOS->EOS path through the lattice, inner nodes as tuples."""
    result: Counter = Counter()
    eos = len(lat.nodes) - 1

    def rec(i: int, acc: tuple) -> None:
        if i == eos:
            result[acc] += 1
            return
        for j in lat.starting_at(lat.nodes[i].end):
            if j == eos:
                rec(j, acc)
            else:
                nd = lat.nodes[j]
                rec(j, acc + ((nd.start, nd.end, nd.surface, nd.lid, nd.rid, nd.cost, nd.is_unk),))

    rec(0, ())
    return result


DICT = [
    DictEntry("き", 10, 10, 3000, "記"),
    DictEntry("き", 11, 11, 2500, "木"),
    DictEntry("しゃ", 12, 12, 4000, "者"),
    DictEntry("きしゃ", 13, 13, 2000, "記者"),
    DictEntry("きしゃ", 14, 14, 2100, "汽車"),
    DictEntry("かっこ", 15, 15, 3500, "括弧"),
    DictEntry("(", 16, 16, 1000, "("),
    DictEntry("が", 17, 17, 100, "が"),
    DictEntry("1", 18, 18, 900, "一"),
    DictEntry("らーめん", 19, 19, 3300, "ラーメン"),
]

CASES = [
    "きしゃ",
    "（かっこ）",
    "ｶﾞ1",
    "ｷｼｬ（",
    "らーめん",
    "ーー",
    "a b",
    "",
    "きしゃがきしゃ",
]


@pytest.mark.parametrize("original", CASES)
def test_paths_equal_brute_force_unpruned(original: str) -> None:
    cfg = LatticeConfig(unk_pos_id=UNK, topk_per_span=HUGE)
    reading = NORMALIZER.normalize(original)
    lat = build_lattice(reading, original, _index(DICT), cfg)
    assert lattice_paths(lat) == brute_force_paths(reading, original, DICT, cfg, prune=False)


@pytest.mark.parametrize("original", CASES)
def test_paths_equal_brute_force_pruned(original: str) -> None:
    cfg = LatticeConfig(unk_pos_id=UNK, topk_per_span=1, unk_max_len=3, max_word_len=3)
    reading = NORMALIZER.normalize(original)
    lat = build_lattice(reading, original, _index(DICT), cfg)
    assert lattice_paths(lat) == brute_force_paths(reading, original, DICT, cfg, prune=True)


def test_random_dictionaries_match_brute_force() -> None:
    rng = random.Random(20261213)
    alphabet = "かきしゃー1("
    for _ in range(150):
        entries = []
        for _ in range(rng.randint(0, 12)):
            key = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 3)))
            entries.append(DictEntry(key, 5, 6, rng.randrange(100000), rng.choice(["X", "Y", key])))
        original = "".join(rng.choice(alphabet + "ｶﾞ（") for _ in range(rng.randint(0, 5)))
        reading = NORMALIZER.normalize(original)
        for prune, cfg in (
            (False, LatticeConfig(unk_pos_id=UNK, topk_per_span=HUGE, unk_max_len=3, max_word_len=2)),
            (True, LatticeConfig(unk_pos_id=UNK, topk_per_span=1, unk_max_len=2, max_word_len=3)),
        ):
            lat = build_lattice(reading, original, _index(entries), cfg)
            assert lattice_paths(lat) == brute_force_paths(reading, original, entries, cfg, prune), (
                original,
                entries,
                cfg,
            )


def test_bos_eos_and_index_methods() -> None:
    original = "きしゃ"
    lat = build_lattice(NORMALIZER.normalize(original), original, _index(DICT), LatticeConfig(unk_pos_id=UNK))
    assert lat.reading == "きしゃ"
    assert lat.nodes[0] == Node(0, 0, "", 0, 0, 0, 0)
    assert lat.nodes[-1] == Node(3, 3, "", 0, 0, 0, 0)
    assert lat.starting_at(3) == [len(lat.nodes) - 1]
    assert lat.ending_at(0) == [0]
    for pos in range(4):
        assert all(lat.nodes[i].start == pos for i in lat.starting_at(pos))
        assert all(lat.nodes[i].end == pos for i in lat.ending_at(pos))


def test_identity_node_keeps_original_fullwidth_paren() -> None:
    original = "（かっこ）"
    reading = NORMALIZER.normalize(original)
    assert reading.text[0] == "("
    lat = build_lattice(reading, original, _index(DICT), LatticeConfig(unk_pos_id=UNK))
    identity = [nd for nd in lat.nodes[1:-1] if nd.start == 0 and nd.is_unk]
    assert identity == [Node(0, 1, "（", UNK, UNK, 32767, 1)]
    closing = [nd for nd in lat.nodes[1:-1] if nd.start == 4 and nd.is_unk]
    assert closing == [Node(4, 5, "）", UNK, UNK, 32767, 1)]
    # The dictionary node for the normalized key is still there.
    assert Node(0, 1, "(", 16, 16, 1000, 0) in lat.nodes


def test_identity_node_after_halfwidth_kana_offset() -> None:
    original = "ｶﾞ（1"
    reading = NORMALIZER.normalize(original)
    assert reading.text == "が(1"
    assert reading.offsets == (0, 2, 3, 4)
    lat = build_lattice(reading, original, {}, LatticeConfig(unk_pos_id=UNK, identity_cost=777))
    unk = sorted((nd.start, nd.end, nd.surface) for nd in lat.nodes[1:-1])
    assert unk == [(0, 1, "が"), (0, 1, "ガ"), (1, 2, "（"), (2, 3, "1")]
    assert all(nd.cost == 777 for nd in lat.nodes[1:-1] if nd.start > 0)


def test_no_unknown_nodes_cross_non_kana() -> None:
    original = "か1き"
    lat = build_lattice(NORMALIZER.normalize(original), original, {}, LatticeConfig(unk_pos_id=UNK))
    assert all(nd.end - nd.start == 1 for nd in lat.nodes[1:-1])


def test_topk_keeps_lowest_cost_dictionary_and_all_unknown() -> None:
    entries = [DictEntry("かき", 20 + i, 20 + i, 5000 - i * 10, f"S{i}") for i in range(40)]
    cfg = LatticeConfig(unk_pos_id=UNK, topk_per_span=32)
    original = "かき"
    lat = build_lattice(NORMALIZER.normalize(original), original, _index(entries), cfg)
    span = [nd for nd in lat.nodes[1:-1] if (nd.start, nd.end) == (0, 2)]
    kept = sorted(nd.cost for nd in span if not nd.is_unk)
    assert kept == sorted(e.cost for e in entries)[:32]
    assert [nd for nd in span if nd.is_unk] == [Node(0, 2, "カキ", UNK, UNK, 32767 // 2, 1)]
    # Single-character unknown nodes are untouched by pruning.
    assert sum(1 for nd in lat.nodes[1:-1] if nd.is_unk and nd.end - nd.start == 1) == 4


def test_unk_max_len_and_max_word_len_bound_spans() -> None:
    entries = [DictEntry("かかかか", 1, 1, 1, "長")]
    original = "かかかか"
    cfg = LatticeConfig(unk_pos_id=UNK, unk_max_len=3, max_word_len=3)
    lat = build_lattice(NORMALIZER.normalize(original), original, _index(entries), cfg)
    assert max(nd.end - nd.start for nd in lat.nodes[1:-1]) == 3
    assert all(nd.is_unk for nd in lat.nodes[1:-1])


def test_empty_reading_has_only_bos_eos() -> None:
    lat = build_lattice(NORMALIZER.normalize(""), "", _index(DICT), LatticeConfig(unk_pos_id=UNK))
    assert lat.nodes == [Node(0, 0, "", 0, 0, 0, 0), Node(0, 0, "", 0, 0, 0, 0)]
    assert lattice_paths(lat) == Counter({(): 1})


def test_config_defaults_follow_mozc() -> None:
    cfg = LatticeConfig(unk_pos_id=UNK)
    assert (cfg.max_word_len, cfg.topk_per_span, cfg.unk_max_len) == (16, 32, 8)
    assert (cfg.unk_char_cost, cfg.identity_cost, cfg.unk_span_cost) == (32767, 32767, 16383)


def test_bad_offsets_rejected() -> None:
    with pytest.raises(ValueError):
        build_lattice(NormalizedReading("か", (0, 2)), "か", {}, LatticeConfig(unk_pos_id=UNK))
