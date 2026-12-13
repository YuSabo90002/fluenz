# Review — wave 1, cycle 1

Wave verdict: pass
Cycle: 1
Depth: full
Tasks reviewed: 3

Inspection mode: reconstructed product (verify sidecar at review base `b990a6cc08f6a18d4ed07e0f94a18b87a7c384ba`). Every declared product file of T001, T002, and T003 is new (absent at `3555526`), and its blob at the sidecar HEAD and in the working tree equals the blob in that task's landing commit (`git rev-parse` comparison), so the sidecar holds exactly base plus each task patch for those paths. T001's landing commit `5f1456d` has parent `6b1c823` (T003 landing), not its recorded base `3555526`; the T001 and T003 file sets are disjoint and new, so the T001 patch applied at `3555526` gives the same blobs, and the recorded T001 Verify ran at `3555526` plus the T001 patch (receipt `base`).

## T001 — Add neural-free scores and the Python reference CRF (forward, gold forward, Viterbi, N-best, marginals) checked against brute force: pass

- ✅ T001/AC1 — recorded isolated Verify (receipt `.git/gsd-path/dispatch/gsd-path-M002/T001/manual-2026-12-13T141859+0000/verify.json`, base `3555526`, exit 0): `test_crf_reference.py` 9 passed. `tests/test_crf_reference.py:167-204` `check_against_brute_force` compares `log_partition`, `viterbi`, `nbest` (k = 1, 2, 3, paths+2), node marginals, boundary probabilities, and the first-segment table with an all-paths brute force at `TOL = 1e-9` (line 36); `check_gold` (lines 207-223) compares `gold_log_partition` and `best_gold_path`; hand-made and seeded random lattices (lines 230-263, 391-404).
- ✅ T001/AC2 — E1 held-out `test_e1_empty_and_single_char_reading` (lines 266-285) passed in the recorded run: empty reading gives log Z of the one path, Viterbi `(0, 1)`, N-best one item, node marginals `(1.0, 1.0)`, empty boundary tuple; a one-character lattice matches brute force.
- ✅ T001/AC3 — E2 held-out `test_e2_tie_order_is_lexicographic_and_stable` (lines 288-319) passed: index order deliberately disagrees with key order; zero scores give the `(start, end, surface, lid, rid)` lexicographic order, repeated calls return the same list, score dominates ties, and gold ties use the same key. Implementation ranks by `(-score, path_order_key)` (`crf/reference.py:199-231`).
- ✅ T001/AC4 — E4 held-out `test_e4_nbest_more_than_paths_and_n1` (lines 322-338) passed: N above the path count returns every path once with no duplicates, `nbest(n=1) == [viterbi]`, and `n` of 0 or -1 raises `ValueError`.
- ✅ T001/AC5 — `test_gold_partition_uses_state_edges_not_node_projection` (lines 352-388) passed: on `かしき` → `xxxx` the gold log partition equals the logsumexp over `gold.paths()`, differs by more than 1e-6 from the node-level `gold.edges` projection, and both `gold_log_partition` and `best_gold_path` raise `ValueError` without `state_edges`. Code walks `gold.state_edges` only (`crf/reference.py:271-321`).
- ✅ T001/AC6 — `test_neural_free_scores_values` (lines 407-418) passed: per-node `-beta * cost` and per-edge `-alpha * connection.cost(prev.rid, next.lid)` on a small `ConnectionMatrix`; code at `crf/scores.py:33-43`.
- ✅ T001/AC7 — recorded isolated Verify full suite: 145 passed, 4 skipped, no failures. Focused combined-wave check in this sidecar (`nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run pytest -q -rs'`): 163 passed, 6 skipped (skips are network, coverage JSON, and Mozc-data tests that the T002/T003 recorded Verify runs executed with Mozc fetched).
- ✅ T001/IF1, T001/IF2, T001/IF3 — Path type, `LatticeScores(node, edge)` frozen dataclass, and `neural_free_scores` signature and values match (`crf/scores.py:25-43`; paths built BOS 0 to EOS last via `_lattice_order`, `crf/reference.py:157-162`).
- ✅ T001/IF4 — `path_order_key` returns `(start, end, surface, lid, rid, i)` per node in path order (`crf/reference.py:122-129`).
- ✅ T001/IF5 — `log_partition` and `gold_log_partition` signatures and float64 logsumexp semantics match; `gold_log_partition` raises `ValueError` when `state_edges is None` (`crf/reference.py:190-192, 271-312`).
- ✅ T001/IF6 — `path_score`, `viterbi`, `nbest` signatures match; `nbest` returns the top `min(n, paths)` distinct paths and raises `ValueError` for `n < 1` (`crf/reference.py:132-136, 250-262`); `nbest(1) == [viterbi]` is tested (E4).
- ✅ T001/IF7 — `best_gold_path` returns states from `(0, 0)` to `(eos, len(output))` with `path_order_key` ties and `ValueError` without `state_edges` (`crf/reference.py:315-321`; test lines 220-222, 384-388).
- ✅ T001/IF8 — `path_boundaries` returns ascending positions `0 < p < n` with `is_boundary(rid_prev, lid_next)` (`crf/reference.py:139-150`), checked against brute force (test line 188).
- ✅ T001/IF9 — `GoldDag.state_edges` is consumed as the written interface; `lattice/gold.py` is unchanged by this commit and every gold computation reads `state_edges`.

Warnings (non-blocking):
- `viterbi` raises `ValueError` on a lattice with no BOS→EOS path and `nbest` returns `[]` there; the contract does not define this case. Downstream callers (T004/T005) should handle it.
- The T001 verify.json receipt carries no `commit` field and T001 has no line in `.project/build/verify-ledger.jsonl`; the receipt's `base` and exit code match the task Log.

## T002 — Add the batched fp32 torch lattice forward with the exact state_edges numerator and a real-size timing command: pass

- ✅ T002/AC1 — recorded isolated Verify (`.project/build/verify-ledger.jsonl`, commit `71418027`, base `2d2ad08`, exit 0): `test_crf_batched.py test_crf_reference.py` 15 passed with `-rs` showing no skips (the real-Mozc test ran), and `python -m lattice_scorer.crf.timing --out-dir data/timing` wrote `timing.md` with the exact contract header and rows 10, 20, 40, 60. Tests compare the batched forward and the batched gold forward with `reference.log_partition`/`gold_log_partition` and brute force (`tests/test_crf_batched.py:136-199`).
- ✅ T002/AC2 — E3 held-out `test_e3_fp32_matches_float64_and_masks_without_nan` (lines 257-290) passed: fp32 batched log Z within relative 1e-5 of the float64 brute force for β = α in {1.0, 0.01, 0.0037}, a gapped lattice gives `-inf` with no NaN, and unreachable nodes get zero, finite gradients. Masking via `torch.where` in `_grouped_logsumexp` (`crf/batched.py:301-310`).
- ✅ T002/AC3 — `test_dp_steps_over_positions_mixed_lengths_and_crf_loss_gradients` (lines 293-328) passed: one batch with reading lengths 0, 1, and at least 5; DP step count at most max length + 1, positions ascending; every sample checked; `crf_loss` gradients w.r.t. fp32 node and edge scores are finite and nonzero. `dag_forward` loops over position steps only (`crf/batched.py:322-331`).
- ✅ T002/AC4 — `test_real_mozc_length_60_and_timing_command` (lines 331-372) passed in the recorded run; recorded `timing.md` length-60 row: 2463 nodes, 96175 edges, `max_rel_log_z_diff` 3.916e-15 (at most 1e-5).
- ✅ T002/IF1, T002/IF2, T002/IF3, T002/IF4, T002/IF5, T002/IF6 — these bullets are identical to T001's contract and consumed unchanged: the batched code imports `LatticeScores`, `neural_free_scores`, and `reference` (`crf/batched.py:59-62`, tests), builds the gold numerator from `gold.state_edges` only (`crf/batched.py:204-258`), and `neural_free_batch_scores` equals `neural_free_scores` tensor-for-tensor (`torch.equal` at test line 274).
- ✅ T002/IF7 — timing command: recorded `timing.md` has the exact `TABLE_HEADER`, a separator line, rows 10/20/40/60 in order, and metadata keys `torch_version`, `threads`, `mozc_commit`, `beta`, `alpha` exactly; the test also asserts `timing.json` rows and metadata keys (lines 351-372).

Warnings (non-blocking):
- `batched_forward_ms` excludes packing and score gathering (documented in `crf/timing.py`); the reported speedup (0.643 ms vs 19.404 ms at length 60) is DP-only.

## T003 — Add the simplified segmenter that applies Mozc segmenter.def directly over id.def POS strings: pass

Judged against the recorded Orchestrator answer (A) in the T003 Log: Mozc `gen_segmenter_code.py` semantics at `40437a07…` (`*` → `[^,]+`, `re.match` on the whole POS string), which supersedes the Approach's field-wise wording.

- ✅ T003/AC1 — recorded isolated Verify (ledger commit `6b1c823`, base `3555526`, exit 0): Mozc fetched and sha256-verified, `test_segmenter.py` 14 passed with `-rs` showing no skips, so `test_real_segmenter_def` (lines 124-149) ran: `rule_count == 101`, last rule `* * true`, and no non-default rule has an unmatched left or right pattern (`empty == []`, line 141).
- ✅ T003/AC2 — synthetic tests passed in the recorded run: alternation (lines 32-39), short-pattern prefix match (42-49), `*` field plus `$` anchor and trailing comma (52-63), whole-pattern `*` (66-69), whitespace runs and comments (72-80), first-match precedence (83-88), default true (91-97), id 0 always a boundary (100-105). String-prefix `re.match` satisfies the prefix requirement for patterns shorter than 7 fields under answer (A).
- ✅ T003/AC3 — module docstring (`segmenter.py:1-40`) names `segmenter.def`/`id.def`, Mozc commit `40437a0731f6b358a5478b74f346e8c121c37342`, the generator file, and lists the differences (no `special_pos.def`, no abort on an unmatched pattern, per-id matching instead of id ranges).
- ✅ T003/AC4 — recorded run: `test_segmenter.py` 14 passed with the real-file test executed; full suite 151 passed, 3 skipped (network and coverage-JSON only).
- ✅ T003/IF1 — `load_segmenter(segmenter_def: Path, pos: Mapping[int, str]) -> Segmenter` (`segmenter.py:143-146`); malformed lines and invalid regexes raise `ValueError` naming `file:line` (`segmenter.py:122-129, 74-77`; test lines 112-121).
- ✅ T003/IF2 — `is_boundary` returns True when either id is 0, else first-match value from a precomputed table with default True (`segmenter.py:84-112`); `rule_count` is 101 at the pinned commit (recorded real-file test).

Warnings (non-blocking):
- The Approach text in the task body still describes field-wise matching; the binding semantics live only in the Log answer (A). The plan wording should be tightened if the task is ever re-planned.

## Intent coverage

### SC1 — `uv run pytest` が通り、forward の分配関数・Viterbi 経路・N-best・ノード周辺確率・切れ目確率が、手作りの小さなラティスで全経路を総当たりした結果と一致する。(batch, 終了位置) 単位でバッチ化した torch の forward は Python 参照実装と一致し、その計時結果がマイルストーン報告に載る。: pass
- ✅ Brute-force agreement of the partition function, Viterbi path, N-best, node marginals, and break probabilities on hand-made and seeded random lattices: T001 recorded Verify (9 passed) with `check_against_brute_force` at 1e-9. Held-out E1 (`test_e1_empty_and_single_char_reading`), E2 (`test_e2_tie_order_is_lexicographic_and_stable`), and E4 (`test_e4_nbest_more_than_paths_and_n1`) passed in the T001 recorded run and again in the T002 recorded run (`test_crf_reference.py` included, 15 passed).
- ✅ Batched (batch, end position) torch forward equals the Python reference: T002 recorded Verify, 15 passed; held-out E3 (`test_e3_fp32_matches_float64_and_masks_without_nan`) passed with relative 1e-5 against float64 and no NaN; real-Mozc length 60 `max_rel_log_z_diff` 3.916e-15.
- ✅ `uv run pytest` passes: T001 recorded full suite 145 passed/4 skipped, T003 recorded full suite 151 passed/3 skipped, and the combined wave product in this sidecar 163 passed/6 skipped with no failures.
- ✅ Timing results exist for the report: recorded `timing.md` (lengths 10–60, batched 0.643 ms vs reference 19.404 ms at length 60). Copying them into the milestone report is T006/AC2 (wave 3) per PLAN `## Intent coverage`; that part is judged in wave 3.

## Summary for orchestrator

- blocked findings: none
- repeat offenders: none
- warnings worth a human eye: T001 `viterbi` raises `ValueError` on a pathless lattice (T004/T005 must handle it); T001 receipt has no `commit` field and no ledger line; T002 batched timing excludes packing; T003 Approach text still says field-wise matching while the binding answer (A) is only in the Log.
