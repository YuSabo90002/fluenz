# Archive — 002-neural-free-baseline

Milestone: neural-free-baseline
Shipped: 2026-12-14
Final verdict: all criteria met; project verify passed
Waves: 3  Tasks: 6 done / 6 total  Review cycles used: 1/1/1
Carried forward: 9 DOCS-AUDIT ruling(s)

## Success criteria at ship

| Criterion | Verdict | Evidence |
|-----------|---------|----------|
| `uv run pytest` が通り、forward の分配関数・Viterbi 経路・N-best・ノード周辺確率・切れ目確率が、手作りの小さなラティスで全経路を総当たりした結果と一致する。(batch, 終了位置) 単位でバッチ化した torch の forward は Python 参照実装と一致し、その計時結果がマイルストーン報告に載る。 | met | .project/build/verify-ledger.jsonl (last entry, commit e42d728d); .project/review/final-gap-1.md; lattice_scorer/reports/M002-baseline.md `## 計時`; .project/review/wave-1.cycle1.md |
| eval.py CLI をニューラルなしモードで固定評価セットに対して実行すると、文正解率 top-1／top-N、CER、区切り F1、被覆率が、サブセット別かつ途中入力／完全入力別に出力される。 | met | lattice_scorer/data/eval/eval.md (sidecar run); lattice_scorer/evalsets/m002/meta.json; lattice_scorer/configs/eval.yaml:14-19; lattice_scorer/src/lattice_scorer/evaluation/__init__.py:264-316; PLAN.md `## Surface contract |
| 固定評価セットは、行を特定するマニフェスト（サブセット、行番号、内容ハッシュ、完全入力か途中入力かと切り位置）としてコミットされ、本文は固定リビジョンから同じ内容に再生成される。検査コマンドは、全評価行が内容ハッシュによる評価用の分割に属し、学習用の分割関数が評価行をすべて除外することを確かめ、重なり 0 件を報告する。評価セットの本文はリポジトリに含まれない（判定範囲: HEAD の `git ls-files` とコミットされたマニフェストの列、確認: マニフェストに `input`・`output`・`left_context` の列がなく、`git ls-files` に評価セット本文のファイルがない、不在の結果: どちらも該当なし）。 | met | .project/build/verify-ledger.jsonl (last entry, commit e42d728d); .project/review/final-gap-1.md; lattice_scorer/evalsets/m002/manifest.tsv; .gitignore:5 |
| ベースライン結果に Mozc コミット、データセットリビジョン、設定（β・α を含む）が記録され、M002 の結果要約と次の判断点（Mozc 相当の精度か）の報告がある。 | met | lattice_scorer/reports/M002-baseline.md (`## 結果の要約`, `## ベースライン評価`, `## 次の判断点` item 1); .project/review/wave-3.cycle1.md |

## Contents

- build/evidence.json
- build/verify-ledger.jsonl
- intent/INTENT.md
- plan/PLAN.md
- research/DOCS-AUDIT.md
- research/SYNTHESIS.md
- research/evidence-codebase.md
- review/FINAL.md
- review/final-gap-1.md
- review/wave-1.cycle1.md
- review/wave-2.cycle1.md
- review/wave-3.cycle1.md
- tasks/T001-crf-reference-inference.md
- tasks/T002-batched-torch-forward-timing.md
- tasks/T003-segmenter.md
- tasks/T004-row-prep-and-fixed-eval-set.md
- tasks/T005-eval-cli-neural-free.md
- tasks/T006-m002-milestone-report.md

## Notes

- none
