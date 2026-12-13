"""Evaluation metric definitions (INTENT E5-E8) on hand-made lattices and strings.

Offline: no Mozc data, no network. A toy boundary predicate stands in for the
segmenter.
"""

from __future__ import annotations

import numpy as np
import pytest

from lattice_scorer.crf.scores import neural_free_scores
from lattice_scorer.data.stream import SUBSETS
from lattice_scorer.dict.loader import ConnectionMatrix
from lattice_scorer.evaluation import (
    COLUMNS,
    DEFAULT_CONFIG,
    METADATA_KEYS,
    ROW_KEYS,
    TABLE_HEADER,
    build_rows,
    load_eval_config,
    predict,
    render_markdown,
    score_prediction,
    top_n_surfaces,
)
from lattice_scorer.evaluation.metrics import (
    NA,
    CellTotals,
    RecordScore,
    distinct_surfaces,
    exact_match,
    format_percent,
    levenshtein,
    score_strings,
)
from lattice_scorer.lattice.gold import gold_paths
from lattice_scorer.lattice.node import Lattice, Node

BOS = Node(0, 0, "", 0, 0, 0, 0)


def _eos(n: int) -> Node:
    return Node(n, n, "", 0, 0, 0, 0)


ZERO_CONN = ConnectionMatrix(np.zeros((3, 3), dtype=np.int32))


def _kisha() -> Lattice:
    """記者 (one node) and 記+者 (two nodes) give the same surface; 汽車 and 帰社 are worse."""
    return Lattice(
        "きしゃ",
        [
            BOS,
            Node(0, 3, "記者", 1, 1, 100, 0),
            Node(0, 1, "記", 1, 1, 50, 0),
            Node(1, 3, "者", 1, 1, 50, 0),
            Node(0, 3, "汽車", 1, 1, 200, 0),
            Node(0, 3, "帰社", 1, 1, 300, 0),
            _eos(3),
        ],
    )


# --- E5 -------------------------------------------------------------------------


def test_e5_top_n_distinct_surfaces() -> None:
    lat = _kisha()
    scores = neural_free_scores(lat, ZERO_CONN, 1.0, 1.0)
    # The two best paths (記者 and 記+者, tied at -100) share one surface.
    assert top_n_surfaces(lat, scores, 1) == ("記者",)
    # N=2 needs a third path: the request grows until two distinct surfaces exist.
    assert top_n_surfaces(lat, scores, 2) == ("記者", "汽車")
    assert top_n_surfaces(lat, scores, 3) == ("記者", "汽車", "帰社")
    # More than the number of distinct surfaces: all of them, no duplicates.
    assert top_n_surfaces(lat, scores, 10) == ("記者", "汽車", "帰社")
    assert distinct_surfaces(["記者", "記者", "汽車", "記者", "帰社"], 2) == ["記者", "汽車"]
    # Top-N correctness is judged on the distinct list: 帰社 is 4th path but 3rd surface.
    pred = predict(lat, scores, 3)
    assert pred.top1_surface == "記者"
    assert score_strings(pred.top1_surface, pred.top_n_surfaces, "帰社", (), ()).top_n is True
    assert score_strings(pred.top1_surface, top_n_surfaces(lat, scores, 2), "帰社", (), ()).top_n is False
    # N is a config value, default 10.
    assert load_eval_config(DEFAULT_CONFIG).top_n == 10


# --- E6 -------------------------------------------------------------------------


def test_e6_exact_match_and_codepoint_cer() -> None:
    assert exact_match("記者", "記者")
    # No normalization: width and kana variants are different strings.
    assert not exact_match("ＡＢＣ", "ABC")
    assert not exact_match("ｷｼｬ", "キシャ")
    # Levenshtein over code points: a non-BMP character is one unit.
    assert levenshtein("𠮷野家", "吉野家") == 1
    assert levenshtein("", "記者") == 2
    assert levenshtein("記者会見", "汽車会見") == 2
    assert levenshtein("abc", "acb") == 2
    s1 = score_strings("𠮷野家", ("𠮷野家",), "吉野家", (), ())
    s2 = score_strings("記者", ("記者",), "記者", (), ())
    assert (s1.top1, s1.edit_distance, s1.gold_chars) == (False, 1, 3)
    assert (s2.top1, s2.edit_distance, s2.gold_chars) == (True, 0, 2)
    totals = CellTotals()
    totals.add(s1)
    totals.add(s2)
    m = totals.metrics()
    # CER = Σ distance / Σ gold characters, not a mean of per-sentence ratios.
    assert m["cer"] == pytest.approx(1 / 5)
    assert m["top1"] == pytest.approx(1 / 2)
    assert format_percent(m["cer"]) == "20.00%"


# --- E7 -------------------------------------------------------------------------


def _aiu(a_cost: int, b_cost: int, pred_cost: int) -> Lattice:
    """Gold paths A = 亜|胃鵜 (ids 1) and B = 亜胃+鵜 (ids 2); 会う is a non-gold single node."""
    return Lattice(
        "あいう",
        [
            BOS,
            Node(0, 1, "亜", 1, 1, 10, 0),
            Node(1, 3, "胃鵜", 1, 1, a_cost, 0),
            Node(0, 2, "亜胃", 2, 2, 10, 0),
            Node(2, 3, "鵜", 2, 2, b_cost, 0),
            Node(0, 3, "会う", 1, 1, pred_cost, 0),
            _eos(3),
        ],
    )


def toy_boundary(rid_prev: int, lid_next: int) -> bool:
    """BOS/EOS always break; id 2 followed by id 2 does not; everything else breaks."""
    if rid_prev == 0 or lid_next == 0:
        return True
    return not (rid_prev == 2 and lid_next == 2)


def _score(lat: Lattice) -> RecordScore:
    scores = neural_free_scores(lat, ZERO_CONN, 1.0, 1.0)
    pred = predict(lat, scores, 3)
    gold = gold_paths(lat, "亜胃鵜")
    assert gold is not None
    return score_prediction(lat, scores, pred, gold, "亜胃鵜", toy_boundary)


def test_e7_boundary_f1_definition() -> None:
    # Gold side = the best-scoring gold path: A (boundary at 1) beats B (no boundary).
    s = _score(_aiu(a_cost=5, b_cost=10, pred_cost=1))
    assert (s.pred_boundaries, s.gold_boundaries, s.matched_boundaries) == (0, 1, 0)
    # B best: the gold side has no boundary even though gold path A has one.
    s_b = _score(_aiu(a_cost=10, b_cost=5, pred_cost=1))
    assert (s_b.pred_boundaries, s_b.gold_boundaries) == (0, 0)
    # Tie between A and B: E2 order picks A (its second node (0, 1, ...) sorts first).
    s_tie = _score(_aiu(a_cost=10, b_cost=10, pred_cost=1))
    assert s_tie.gold_boundaries == 1
    # Prediction = A (会う expensive): boundary 1 on both sides; 0 and n never count.
    s_hit = _score(_aiu(a_cost=5, b_cost=10, pred_cost=100))
    assert (s_hit.pred_boundaries, s_hit.gold_boundaries, s_hit.matched_boundaries) == (1, 1, 1)
    assert s_hit.top1

    # Micro average over sentences; a sentence with no boundary on either side
    # (s_b) adds nothing to the precision or recall denominators.
    totals = CellTotals()
    for score in (s, s_b, s_hit, score_strings("x", ("x",), "x", (2, 5, 7), (5, 7))):
        totals.add(score)
    m = totals.metrics()
    # pred: 0 + 0 + 1 + 3 = 4; gold: 1 + 0 + 1 + 2 = 4; matched: 0 + 0 + 1 + 2 = 3.
    assert m["boundary_precision"] == pytest.approx(3 / 4)
    assert m["boundary_recall"] == pytest.approx(3 / 4)
    assert m["boundary_f1"] == pytest.approx(3 / 4)
    only_none = CellTotals()
    only_none.add(s_b)
    assert only_none.metrics()["boundary_precision"] is None
    assert only_none.metrics()["boundary_recall"] is None
    # Precision and recall differ: F1 is their harmonic mean.
    t = CellTotals()
    t.add(score_strings("x", ("x",), "x", (1, 2, 3, 4), (1,)))
    p, r = 1 / 4, 1 / 1
    assert t.metrics()["boundary_f1"] == pytest.approx(2 * p * r / (p + r))


# --- E8 -------------------------------------------------------------------------


def test_e8_zero_count_cells_report_na() -> None:
    empty = CellTotals().metrics()
    assert set(empty) == {"top1", "topN", "cer", "boundary_precision", "boundary_recall", "boundary_f1"}
    assert all(v is None for v in empty.values())
    assert format_percent(None) == NA == "n/a"
    # Only full rows for the first subset: every other subset x input cell is empty.
    records = [{"subset": SUBSETS[0], "kind": "full"}] * 2
    scores = [score_strings("記者", ("記者",), "記者", (), ()), score_strings("汽車", ("汽車", "記者"), "記者", (), ())]
    meta = {"per_subset": {SUBSETS[0]: {"extracted": 4, "covered": 2}, SUBSETS[1]: {"extracted": 0, "covered": 0}}}
    rows = build_rows(records, scores, meta)
    assert [(r["subset"], r["input"]) for r in rows] == list(ROW_KEYS)
    by_key = {(r["subset"], r["input"]): r for r in rows}
    full = by_key[(SUBSETS[0], "full")]
    assert full["count"] == 2
    assert full["cells"]["top1"] == "50.00%" and full["cells"]["topN"] == "100.00%"
    assert full["cells"]["coverage"] == "50.00%"
    # No boundaries anywhere: count > 0 but the boundary ratios have no denominator.
    assert full["cells"]["boundary_f1"] == "n/a"
    for key in ((SUBSETS[0], "partial"), (SUBSETS[1], "full"), (SUBSETS[1], "partial")):
        row = by_key[key]
        assert row["count"] == 0
        assert all(row["cells"][c] == "n/a" for c in COLUMNS), key
        assert all(row["values"][c] is None for c in COLUMNS), key
    assert by_key[("all", "all")]["count"] == 2
    report = {"rows": rows, "metadata": {k: "x" for k in METADATA_KEYS}}
    md = render_markdown(report).splitlines()
    i = md.index(TABLE_HEADER)
    assert md[i + 2 + 1] == "| train_wikipedia.jsonl | partial | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |"
