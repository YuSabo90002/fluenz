# Review — wave 3, cycle 1

Wave verdict: pass
Cycle: 1
Depth: verify-only
Tasks reviewed: 1

## T006 — Write the M002 milestone report with baseline results, timing, eval-set summary, and next decision points: pass

- ✅ T006/AC1 — `lattice_scorer/reports/M002-baseline.md` (landing e31e434ba82d74e47669001c62a0e312435c7588) has `## 結果の要約`, `## ベースライン評価`, `## 評価セット`, `## 計時`, `## 次の判断点`; the baseline table and metadata (mode, mozc_commit, dataset_revision, beta, alpha, top_n, evalset_manifest_sha256, runtime_seconds) are copied from an `eval.py` run at the committed configs (values equal the T005 recorded run: all top1 64.16%, topN 84.32%, CER 8.07%, F1 97.67%, β=α=0.0009); decision points 1–8 are numbered, each with `推奨`, and point 1 addresses Mozc equivalence.
- ✅ T006/AC2 — `## 計時` copies the `timing.md` table for reading lengths 10, 20, 40, 60 with the contract header and the metadata keys torch_version, threads, mozc_commit, beta, alpha.
- ✅ T006/AC3 — the report contains `Mozc の変換エンジンとは直接比較していない` (結果の要約 and 次の判断点 1) and names the basis (pinned dictionary, connection matrix and segmenter.def; scale-invariant top-1 64.16%) and the remaining differences.
- ✅ T006/AC4 — recorded isolated Verify reused from the verify ledger (`build_state.py verify-lookup` → `hit: true`, `reuse: true`, commit e31e434b, base 65168dba, exit 0, `test_m002_report.py ......... 9 passed`); evidence `.git/gsd-path/dispatch/gsd-path-M002/T006/manual-2026-12-13T150517+0000/verify.json`. Orchestrator read of the full report: counts, percentages, settings, a hash rule, and fixed hiragana timing inputs only; no dataset row text (N3).
- ✅ T006/IF1 — evaluation-set table matches `lattice_scorer/evalsets/m002/meta.json` per_subset (4455/2500/1272/1228 and 3609/2500/1289/1211).
- ✅ T006/IF2 — timing table header equals the contract `TABLE_HEADER`, rows ordered 10, 20, 40, 60, metadata keys exactly as contracted.
- ✅ T006/IF3 — the report records the eval command run from `lattice_scorer/` with `--config configs/eval.yaml --mode neural-free --out-dir data/eval`.
- ✅ T006/IF4 — eval table header equals the contract header with the five rows in contract order; counts are integers and cells are two-decimal percentages.
- ✅ T006/IF5 — metadata lines list exactly the eight `METADATA_KEYS` in contract order.
- ✅ T006/IF6 — `scale.beta` = `scale.alpha` = 0.0009 and `top_n` 10 as recorded in `configs/eval.yaml`.
- ✅ Declared-file scope — the landing changes only `lattice_scorer/reports/M002-baseline.md`, `lattice_scorer/tests/test_m002_report.py` (declared) and the task file (orchestrator fields plus append-only Log).

Warnings (non-blocking):
- The report test's no-dataset-text check only rejects dataset field names; the absence of row text rests on this orchestrator read.

Contract violations (blocking):
- none

## Intent coverage

### SC1 — `uv run pytest` が通り、forward の分配関数・Viterbi 経路・N-best・ノード周辺確率・切れ目確率が、手作りの小さなラティスで全経路を総当たりした結果と一致する。(batch, 終了位置) 単位でバッチ化した torch の forward は Python 参照実装と一致し、その計時結果がマイルストーン報告に載る。: pass
- ✅ Report part: `## 計時` in `lattice_scorer/reports/M002-baseline.md` carries the timing table (max_rel_log_z_diff ≤ 3.916e-15, batched 0.749 ms vs reference 18.725 ms at length 60); the brute-force and batched-equality parts passed in wave 1 (`.project/review/wave-1.cycle1.md`).

### SC4 — ベースライン結果に Mozc コミット、データセットリビジョン、設定（β・α を含む）が記録され、M002 の結果要約と次の判断点（Mozc 相当の精度か）の報告がある。: pass
- ✅ `lattice_scorer/reports/M002-baseline.md` metadata records mozc_commit 40437a07…, dataset_revision 7d9c9ea3…, β=α=0.0009, top_n 10, manifest sha256; 結果の要約 and 8 decision points with point 1 on Mozc equivalence; recorded Verify 9 passed at e31e434b.

## Summary for orchestrator

- blocked findings: none
- repeat offenders: none
- warnings worth a human eye: none
