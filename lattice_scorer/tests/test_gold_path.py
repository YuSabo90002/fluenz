"""Gold-path search checked against an exhaustive brute-force enumeration.

The brute force walks every BOS->EOS path of the built lattice by node spans
and keeps the ones whose surfaces concatenate to the output; the gold DAG's
path set must equal it.
"""

from __future__ import annotations

import random

from lattice_scorer.dict.loader import DictEntry
from lattice_scorer.lattice import GoldDag, LatticeConfig, build_lattice, gold_paths
from lattice_scorer.lattice.node import Lattice
from lattice_scorer.normalize import load_normalizer

UNK = 1847
NORMALIZER = load_normalizer()


def _index(entries: list[DictEntry]) -> dict[str, list[DictEntry]]:
    out: dict[str, list[DictEntry]] = {}
    for e in entries:
        out.setdefault(e.key, []).append(e)
    return out


def brute_force_gold(lat: Lattice, output: str) -> set[tuple[int, ...]]:
    nodes = lat.nodes
    eos = len(nodes) - 1
    n = len(lat.reading)
    by_start: dict[int, list[int]] = {}
    for i in range(1, eos):
        by_start.setdefault(nodes[i].start, []).append(i)
    found: set[tuple[int, ...]] = set()

    def rec(pos: int, path: tuple[int, ...]) -> None:
        if pos == n:
            full = path + (eos,)
            if "".join(nodes[i].surface for i in full) == output:
                found.add(full)
            return
        for i in by_start.get(pos, []):
            rec(nodes[i].end, path + (i,))

    rec(0, (0,))
    return found


def _check(lat: Lattice, output: str) -> GoldDag | None:
    expected = brute_force_gold(lat, output)
    dag = gold_paths(lat, output)
    if not expected:
        assert dag is None
        return None
    assert dag is not None
    paths = list(dag.paths())
    assert len(paths) == len(set(paths))
    assert set(paths) == expected
    assert dag.node_ids == {i for p in expected for i in p}
    assert dag.edges == {(p[k], p[k + 1]) for p in expected for k in range(len(p) - 1)}
    return dag


def _lattice(original: str, entries: list[DictEntry], cfg: LatticeConfig | None = None) -> Lattice:
    cfg = cfg or LatticeConfig(unk_pos_id=UNK)
    return build_lattice(NORMALIZER.normalize(original), original, _index(entries), cfg)


DICT = [
    DictEntry("き", 10, 10, 3000, "記"),
    DictEntry("しゃ", 12, 12, 4000, "者"),
    DictEntry("きしゃ", 13, 13, 2000, "記者"),
    DictEntry("きしゃ", 14, 14, 2100, "汽車"),
    DictEntry("かっこ", 15, 15, 3500, "括弧"),
    DictEntry("が", 17, 17, 100, "が"),
]


def test_e10_empty_reading() -> None:
    lat = _lattice("", DICT)
    assert len(lat.nodes) == 2
    dag = _check(lat, "")
    assert dag is not None
    assert list(dag.paths()) == [(0, 1)]
    assert dag.node_ids == {0, 1} and dag.edges == {(0, 1)}
    assert gold_paths(lat, "記") is None
    assert gold_paths(lat, " ") is None


def test_e11_all_equivalent_segmentations_kept() -> None:
    lat = _lattice("きしゃ", DICT)
    dag = _check(lat, "記者")
    assert dag is not None
    surfaces = {tuple(lat.nodes[i].surface for i in p[1:-1]) for p in dag.paths()}
    assert surfaces == {("記者",), ("記", "者")}


def test_gold_with_identity_paren_and_halfwidth_offset() -> None:
    _check(_lattice("（かっこ）", DICT), "（括弧）")
    assert gold_paths(_lattice("（かっこ）", DICT), "(括弧)") is None
    _check(_lattice("ｶﾞ1（きしゃ", DICT), "ガ1（記者")


def test_kana_read_number_has_no_gold_path() -> None:
    lat = _lattice("じゅうご", [DictEntry("じゅう", 1, 1, 10, "十")])
    assert gold_paths(lat, "15") is None
    _check(lat, "十ゴ")


def test_gold_after_topk_pruning() -> None:
    entries = [DictEntry("きしゃ", 1, 1, 100 + i, f"S{i}") for i in range(5)] + [
        DictEntry("きしゃ", 2, 2, 9999, "記者")
    ]
    cfg = LatticeConfig(unk_pos_id=UNK, topk_per_span=5)
    lat = _lattice("きしゃ", entries, cfg)
    dag = _check(lat, "キシャ")
    assert dag is not None
    assert gold_paths(lat, "記者") is None


def test_node_at_two_output_positions_paths_exact() -> None:
    # 'し'->'x' lies on gold paths at output positions 2 and 3; the node-level
    # projection alone would also admit the 3-character path x+x+x.
    entries = [
        DictEntry("か", 1, 1, 1, "x"),
        DictEntry("か", 1, 1, 2, "xx"),
        DictEntry("し", 1, 1, 1, "x"),
        DictEntry("き", 1, 1, 1, "x"),
        DictEntry("き", 1, 1, 2, "xx"),
    ]
    _check(_lattice("かしき", entries), "xxxx")


def test_random_lattices_match_brute_force() -> None:
    rng = random.Random(1213)
    alphabet = "かきし1"
    for _ in range(300):
        entries = []
        for _ in range(rng.randint(0, 10)):
            key = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 3)))
            entries.append(DictEntry(key, 1, 1, rng.randrange(1000), rng.choice(["x", "xx", "y", "カ", key])))
        original = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 5)))
        cfg = LatticeConfig(unk_pos_id=UNK, topk_per_span=rng.randint(1, 3), unk_max_len=rng.randint(1, 3))
        lat = _lattice(original, entries, cfg)
        # Outputs drawn from real lattice paths plus random strings.
        candidates = ["", "x", "xx", "xxx", "xxxx", "カ1", "かき"]
        path = brute_force_any(lat, rng)
        candidates.append(path)
        for output in candidates:
            _check(lat, output)


def brute_force_any(lat: Lattice, rng: random.Random) -> str:
    nodes = lat.nodes
    eos = len(nodes) - 1
    out, cur = [], 0
    while cur != eos:
        nxt = lat.starting_at(nodes[cur].end)
        cur = rng.choice(nxt)
        out.append(nodes[cur].surface)
    return "".join(out)
