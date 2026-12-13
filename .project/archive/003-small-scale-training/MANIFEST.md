# Archive — 003-small-scale-training

Milestone: small-scale-training
Shipped: 2026-12-14
Final verdict: all criteria met; project verify passed
Waves: 3  Tasks: 8 done / 8 total  Review cycles used: 1/1/1
Carried forward: 10 DOCS-AUDIT ruling(s)

## Success criteria at ship

| Criterion | Verdict | Evidence |
|-----------|---------|----------|
| train.py CLI で causal と bidirectional の両モデルが約 10 万文（学習用の分割から、M001 のフィルタを通って正解経路がある文の合計）の学習を設定どおりのステップ数まで完了し、学習ログ（JSONL と設定のコピー）に乱数シード・設定全体・Mozc コミット・データセットリビジョン・学習サブセットと件数・使ったデバイスが記録されている。学習データ作成の検査コマンドは、学習シャードの全行が水増し前の元の行で学習用の分割に属し、M002 評価セットの行と内容ハッシュが重ならないことを確かめ、`overlap: 0` を報告する。 | met | lattice_scorer/reports/m003/causal/log.jsonl, lattice_scorer/reports/m003/bidirectional/log.jsonl, lattice_scorer/reports/m003/trainset-check.txt, lattice_scorer/reports/m003/trainset-meta.json, lattice_scorer/reports/m003/gpu-checks.txt, lattice_scorer/tests/test_trainset.py:154, :281, :350, lattice_scorer/tests/test_train.py:341, :387, :403, .gitignore |
| eval.py の比較モードで、M002 と同じマニフェスト（sha256 6105b451…）、top_n 10、同じ指標定義により、ニューラルなし・causal・bidirectional を同じ表に出す。ニューラルなしの行は M002 報告の数値と一致し、causal と bidirectional の両方が全体の文正解率 top-1 で 64.16% を上回る。 | met | lattice_scorer/reports/m003/compare.md, lattice_scorer/reports/m003/compare.json, lattice_scorer/reports/M002-baseline.md, lattice_scorer/src/lattice_scorer/evaluation/compare.py:185-282, lattice_scorer/src/lattice_scorer/evaluation/__init__.py:280-328, lattice_scorer/tests/test_eval_compare.py:333, :355 |
| 学習を途中で止めて同じコマンドを再実行すると、最新チェックポイント（モデル・optimizer・RNG・step・設定・Mozc SHA・データセットリビジョン・サブセット）から続行し、ログに再開した step が記録される。 | met | lattice_scorer/tests/test_train.py:417, :448, :483, lattice_scorer/src/lattice_scorer/training/checkpoint.py, .project/build/verify-ledger.jsonl (cd8ffbad…) |
| `uv sync --extra cpu` 環境で `uv run pytest` が通り（M001・M002 の報告テストを含む）、CPU のみでも学習データ作成・学習・評価の経路が小さな設定で最後まで動く。 | met | .project/review/final-gap-1.md, .project/build/verify-ledger.jsonl (last entry) |
| M003 報告があり、ゲート判定、ROCm（RX 9070）での学習可否、実 CRF とデータローダ込みの CPU 対 GPU 計測（GPU が使えない場合はその理由と CPU での計測）、結果要約と次の判断点を載せる。 | met | lattice_scorer/reports/M003-training.md:5-136, lattice_scorer/reports/m003/steptime-cpu.json, lattice_scorer/reports/m003/steptime-gpu.json, lattice_scorer/reports/m003/probe.json, lattice_scorer_spec.md:166, :254 |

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
- tasks/T001-rocm-extra-device-helpers.md
- tasks/T002-crf-device-packed-collate.md
- tasks/T003-training-data-shards.md
- tasks/T004-model-package.md
- tasks/T005-train-cli-checkpoint-resume.md
- tasks/T006-eval-compare-mode.md
- tasks/T007-step-time-cpu-gpu.md
- tasks/T008-full-runs-gate-report.md

## Notes

- none
