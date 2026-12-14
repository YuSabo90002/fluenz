# Archive — 004-full-training-eval

Milestone: full-training-eval
Shipped: 2026-12-14
Final verdict: all criteria met; project verify passed
Waves: 3  Tasks: 9 done / 9 total  Review cycles used: 1/1/1
Carried forward: 7 DOCS-AUDIT ruling(s)

## Success criteria at ship

| Criterion | Verdict | Evidence |
|-----------|---------|----------|
| eval.py の全指標モードを固定評価セットに対して実行すると、ニューラルなし・causal・bidirectional について、サブセット別かつ途中入力／完全入力別に次が出力される。出力先は既存の比較表とは別の表とファイルで、M002・M003 の定数と報告テストは変えない。 文正解率 top-1／top-N、CER、区切り F1、被覆率 先頭文節の較正（10 等分の信頼度図の表と ECE） 閾値 θ ごとの切り離し割合と、切り離したうち誤りだった割合 onnxruntime の CPU 単スレッドで計った、読み長 10／20／40 の p50／p95 レイテンシ ニューラルなしの行の top-1／top-N／CER／区切り／被覆率は、M002 報告と一致する。あわせて、左文脈の有無別の内訳（左文脈のある行・ない行、左文脈のある行で左文脈を空にした場合）が出る。 | met | lattice_scorer/reports/m004/full.md; review-final sidecar lattice_scorer/data/eval-full-smoke/full.md; lattice_scorer/reports/M002-baseline.md:21-27; lattice_scorer/src/lattice_scorer/evaluation/full.py:250-357; lattice_scorer/src/lattice_scorer/crf/firstseg.py; /home/yuta/Documents/fluenz/.project/build/verify-ledger.jsonl (last entry, 51af59f, exit 0) |
| 評価セットの JSONL（1 行 1 オブジェクト、UTF-8）が git-ignore された場所に書き出される。各行には `left_context`、データセットのままのカタカナ `input`、正解 `output`、正規化した読み `reading` があり、行数とマニフェストの順序は固定評価セットと一致する。同じコマンドで作り直すとバイト単位で同じになる。JSONL とその本文はリポジトリに含まれない。判定の範囲は HEAD の `git ls-files lattice_scorer` で、`.jsonl` の評価セット本文がなければ不在とする。 | met | lattice_scorer/src/lattice_scorer/sweetime.py; review-final sidecar lattice_scorer/data/sweetime/m002-eval.jsonl and m002-eval.meta.json; .gitignore:5; verify-ledger.jsonl last entry |
| 本学習の学習データとログについて、次がそろう。 学習データ作成は並列化され、中断しても同じコマンドで再開できる。同じ設定とシードなら、出力は止めずに作った場合と同じになる。 作成の記録に、サブセットごとにストリームで数えた行数、採用数、捨てた理由が残る。重なり検査は `overlap: 0` を報告する。 causal と bidirectional の本学習が設定どおりのステップ数まで完了し、学習ログに乱数シード・設定・Mozc コミット・データセットリビジョン・学習サブセットと件数・デバイスが記録されている。 | met | lattice_scorer/reports/m004/runs/*/log.jsonl; lattice_scorer/reports/m004/trainset-{2m,400k}-check.txt; lattice_scorer/reports/m004/subset-counts.json; lattice_scorer/reports/m004/trainset-2m-meta.json; lattice_scorer/reports/m004/trainset-2m-build-log.jsonl; verify-ledger.jsonl last entry |
| M004 報告があり、次を載せる。 結果の要約と全指標の比較 データ量に対する伸び（M003 の 10 万文と M004 の各規模） h_last の試行結果、左文脈の有無別の内訳、区切りの低下の内訳 学習 1 ステップの CPU 側（データ読み込み・特徴量の組み立て）と GPU 側の時間の内訳、全件規模で学習した場合の所要時間の見積もり（時間貸し GPU を検討する材料） 切り離し閾値の候補を含む次の判断点。英字フィルタ（`latin_read_as_kana` がラティスを作る前に判定するため、辞書で被覆できる「エービーシー → ABC」型の行も捨てている）の扱いを判断点に含める 計時の出典（コミットした成果物） | met | lattice_scorer/reports/M004-full-training.md:5,23,398-560; lattice_scorer/reports/m004/steptime-gpu-causal.json; verify-ledger.jsonl last entry |
| `uv sync --extra cpu` 環境で `uv run pytest` が通り（M001〜M003 の報告テストを含む）、CPU のみでも学習データ作成・学習・全指標の評価・JSONL 書き出しの経路が小さな設定で最後まで動く。 | met | /home/yuta/Documents/fluenz/.project/build/verify-ledger.jsonl (last entry); /home/yuta/Documents/fluenz/.project/review/final-gap-1.md |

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
- tasks/T001-first-segment-confidence.md
- tasks/T002-parallel-resumable-trainset.md
- tasks/T003-enlarged-model-hlast-steptime.md
- tasks/T004-training-loader-snapshots.md
- tasks/T005-eval-full-metrics-mode.md
- tasks/T006-timing-onnx-latency.md
- tasks/T007-sweetime-jsonl-export.md
- tasks/T008-main-runs-rocm.md
- tasks/T009-m004-report.md

## Notes

- none
