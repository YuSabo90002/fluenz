# Final Review — fluenz M002 neural-free-baseline

Reviewed HEAD: e42d728dc8c5aa1997872f4fd3863c50b7828703
Overall verdict: pass

## Success criteria

### SC1 — `uv run pytest` が通り、forward の分配関数・Viterbi 経路・N-best・ノード周辺確率・切れ目確率が、手作りの小さなラティスで全経路を総当たりした結果と一致する。(batch, 終了位置) 単位でバッチ化した torch の forward は Python 参照実装と一致し、その計時結果がマイルストーン報告に載る。

- **Verdict**: met
- **Check**: Project Verify recorded at the reviewed HEAD (`LATTICE_NETWORK_TESTS=1 uv run pytest`, gap 1); held-out tests re-run in the review sidecar: `nix develop -c sh -c 'cd lattice_scorer && uv run pytest -v tests/test_crf_reference.py::test_e1_empty_and_single_char_reading tests/test_crf_reference.py::test_e2_tie_order_is_lexicographic_and_stable tests/test_crf_batched.py::test_e3_fp32_matches_float64_and_masks_without_nan tests/test_crf_reference.py::test_e4_nbest_more_than_paths_and_n1 ...'`; read `lattice_scorer/reports/M002-baseline.md` `## 計時`
- **Observed**: Project Verify pytest: `230 passed, 2 skipped` with `tests/test_crf_reference.py .........` (brute-force comparison of log Z, Viterbi, N-best, node marginals, boundary probabilities) and `tests/test_crf_batched.py ......` all passing. Held-out E1 `test_e1_empty_and_single_char_reading` PASSED, E2 `test_e2_tie_order_is_lexicographic_and_stable` PASSED, E3 `test_e3_fp32_matches_float64_and_masks_without_nan` PASSED, E4 `test_e4_nbest_more_than_paths_and_n1` PASSED. The report `## 計時` table lists reading lengths 10/20/40/60 with batched_forward_ms and reference_forward_ms (0.749 ms vs 18.725 ms at length 60) and max_rel_log_z_diff ≤ 3.916e-15.
- **Reference**: .project/build/verify-ledger.jsonl (last entry, commit e42d728d); .project/review/final-gap-1.md; lattice_scorer/reports/M002-baseline.md `## 計時`; .project/review/wave-1.cycle1.md
- **Finding**: none
- **Fix direction**: none

### SC2 — eval.py CLI をニューラルなしモードで固定評価セットに対して実行すると、文正解率 top-1／top-N、CER、区切り F1、被覆率が、サブセット別かつ途中入力／完全入力別に出力される。

- **Verdict**: met
- **Surface**: eval.py CLI とベースライン評価レポート
- **Check**: Surface contract Walkthrough steps 1–6 in the review sidecar: `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && uv run python -m lattice_scorer.evalset regenerate --config configs/evalset.yaml'`, then `nix develop -c sh -c 'cd lattice_scorer && uv run python eval.py --config configs/eval.yaml --mode neural-free --out-dir data/eval'`; opened `data/eval/eval.md`; compared with `evalsets/m002/meta.json` and `configs/eval.yaml`; reran with `--mode neural` and with `data/evalset/m002/eval.jsonl` moved aside; diffed the `eval.md` table against `reports/M002-baseline.md`. Held-out E5–E9 tests re-run (`test_e5_top_n_distinct_surfaces`, `test_e6_exact_match_and_codepoint_cer`, `test_e7_boundary_f1_definition`, `test_e8_zero_count_cells_report_na`, `test_e9_partial_cut_at_best_gold_boundary`); read `src/lattice_scorer/evaluation/__init__.py` for N2.
- **Observed**: Step 1: setup exit 0, regenerate wrote 5000 rows; Entry exit 0 with loading progress on stderr (`train_wikipedia.jsonl: scoring 2500 records with 16 worker(s) ...`, `wrote eval.json and eval.md to data/eval in 91.91 s`). Step 2: exact header `| subset | input | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 | coverage |`, rows wikipedia full 1272 / partial 1228, llm-jp full 1289 / partial 1211, all 5000 (all: top1 64.16%, topN 84.32%, cer 8.07%, boundary_f1 97.67%, coverage 62.00%). Step 3: 1272+1228 = 1289+1211 = 2500 = meta.json `covered`; coverage 56.12% = 2500/4455, 69.27% = 2500/3609, 62.00% = 5000/8064. Step 4: metadata `mode: neural-free`, `mozc_commit: 40437a0731f6b358a5478b74f346e8c121c37342`, `dataset_revision: 7d9c9ea36347b638a627c1d264da48ebc7eb38aa`, `beta: 0.0009`, `alpha: 0.0009` (= `scale` in configs/eval.yaml), `top_n: 10`, `evalset_manifest_sha256: 6105b451…` (= sha256sum of manifest.tsv), `runtime_seconds: 91.91`. Step 5 (error): `--mode neural` exit 2 `error: unknown --mode 'neural'; M002 accepts only neural-free`; missing eval.jsonl exit 2 `error: eval-set text not found: .../data/evalset/m002/eval.jsonl`; file restored. Step 6: `diff` of the two tables empty (TABLE-MATCH). Empty state: E8 `test_e8_zero_count_cells_report_na` PASSED (0-count cell renders count 0 and `n/a`). Held-out E5, E6, E7, E8, E9 all PASSED. N2 (judgment): `predict(lattice, scores, top_n)` (`__init__.py:264-267`) takes only the full lattice and neural-free `rank_scores(lattice, res.connection)`; the lattice is built from `record["input"]`; `gold` and `output` enter only `score_prediction` (`__init__.py:273-285`), called after prediction (`__init__.py:310-316`), for scoring and the gold side of 区切り F1 — no violation of N2.
- **Reference**: lattice_scorer/data/eval/eval.md (sidecar run); lattice_scorer/evalsets/m002/meta.json; lattice_scorer/configs/eval.yaml:14-19; lattice_scorer/src/lattice_scorer/evaluation/__init__.py:264-316; PLAN.md `## Surface contract`
- **Finding**: none
- **Fix direction**: none

### SC3 — 固定評価セットは、行を特定するマニフェスト（サブセット、行番号、内容ハッシュ、完全入力か途中入力かと切り位置）としてコミットされ、本文は固定リビジョンから同じ内容に再生成される。検査コマンドは、全評価行が内容ハッシュによる評価用の分割に属し、学習用の分割関数が評価行をすべて除外することを確かめ、重なり 0 件を報告する。評価セットの本文はリポジトリに含まれない（判定範囲: HEAD の `git ls-files` とコミットされたマニフェストの列、確認: マニフェストに `input`・`output`・`left_context` の列がなく、`git ls-files` に評価セット本文のファイルがない、不在の結果: どちらも該当なし）。

- **Verdict**: met
- **Check**: Project Verify recorded at the reviewed HEAD (`evalset build --out-dir data/evalset-rebuild && cmp ... evalsets/m002/manifest.tsv && evalset regenerate && evalset check`); in the review sidecar: `head -1 lattice_scorer/evalsets/m002/manifest.tsv`, `git ls-files | grep -E '\.jsonl$'`, `git ls-files lattice_scorer/data`, `git check-ignore -v lattice_scorer/data/evalset/m002/eval.jsonl`
- **Observed**: Project Verify exit 0: rebuild wrote 5000 manifest rows and `cmp` with the committed manifest passed (E10: byte-identical rebuild), regenerate wrote 5000 rows at revision 7d9c9ea3…, `check` printed `overlap: 0` (E11, all rows in eval partition and excluded by the training partition function); `test_evalset.py` 17 passed incl. E10/E11 tests. Manifest header is exactly `subset	row_index	content_hash	kind	cut_reading	cut_output` (5001 lines) — no `input`, `output`, or `left_context` column. HEAD `git ls-files`: the only `.jsonl` files are `.project/build/verify-ledger.jsonl` and `.project/archive/001-dict-lattice-coverage/build/verify-ledger.jsonl` (pipeline ledgers, not eval-set text); 0 tracked files under `lattice_scorer/data`; `.gitignore:5:/lattice_scorer/data/` ignores the regenerated text. Absence result: neither present (N3).
- **Reference**: .project/build/verify-ledger.jsonl (last entry, commit e42d728d); .project/review/final-gap-1.md; lattice_scorer/evalsets/m002/manifest.tsv; .gitignore:5
- **Finding**: none
- **Fix direction**: none

### SC4 — ベースライン結果に Mozc コミット、データセットリビジョン、設定（β・α を含む）が記録され、M002 の結果要約と次の判断点（Mozc 相当の精度か）の報告がある。

- **Verdict**: met
- **Check**: read `lattice_scorer/reports/M002-baseline.md` in the review sidecar and compared its metadata with the sidecar `data/eval/eval.md` and `configs/eval.yaml`; judged N4 against the report text
- **Observed**: `## ベースライン評価` metadata lists `mozc_commit: 40437a0731f6b358a5478b74f346e8c121c37342`, `dataset_revision: 7d9c9ea36347b638a627c1d264da48ebc7eb38aa`, `beta: 0.0009`, `alpha: 0.0009`, `top_n: 10`, manifest sha256 — equal to the sidecar eval.md and configs/eval.yaml. `## 結果の要約` and `## 次の判断点` (8 numbered points) are present; point 1 asks whether the baseline is Mozc-equivalent. N4 (judgment): the report states `Mozc の変換エンジンとは直接比較していない` (結果の要約 and 判断点 1), names the basis (pinned dictionary costs, connection matrix, segmenter.def at commit 40437a07…; scale-invariant top-1 64.16%) and the remaining differences, and recommends calling it a "Mozc のコストモデルによる最小コスト経路ベースライン" rather than "Mozc と同等" — no Mozc-equivalence claim is asserted, so N4 is satisfied.
- **Reference**: lattice_scorer/reports/M002-baseline.md (`## 結果の要約`, `## ベースライン評価`, `## 次の判断点` item 1); .project/review/wave-3.cycle1.md
- **Finding**: none
- **Fix direction**: none
