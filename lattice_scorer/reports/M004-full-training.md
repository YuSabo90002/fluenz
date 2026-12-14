# M004 報告 — 200 万文までの本学習と全指標評価

対象: マイルストーン M004 full-training-eval（仕様書 §9〜§10、§12 M4）。この報告は集計値・設定・ログ・計時だけを載せる。データセットの本文、学習シャード、チェックポイント、ONNX、評価セットの JSONL は含めず、git-ignore された `lattice_scorer/data/` に置いた（INTENT N1）。表とメタデータは各 CLI の出力をそのまま写した。コマンドはすべてリポジトリ直下から `nix develop -c sh -c 'cd lattice_scorer && ...'` で実行した（以下では `cd lattice_scorer && ` より後だけを書く）。GPU の作業は `uv sync --extra rocm` の環境で `ROCR_VISIBLE_DEVICES=0 uv run --extra rocm ...` として実行した。

## 結果の要約

学習用の分割から並列で作った 200 万文（2 サブセット × 100 万文）で causal と bidirectional を、40 万文（2 サブセット × 20 万文）で causal と causal＋h_last を、どれも 62,500 ステップ（バッチ 32）まで RX 9070 で学習した。モデルは d_model 384・6 層で約 14.6M〜15.2M パラメタ（仕様書 §7.1 の目安 10〜20M の範囲。M003 は約 7.07M）。M002 の固定評価セット 5,000 文で全指標を出した。

全体の文正解率 top-1 は次のとおり。

- ニューラルなし: 64.16%
- causal（200 万文）: 69.14%
- bidirectional（200 万文）: 69.46%
- causal-400k（40 万文）: 69.18%
- causal-hlast-400k（40 万文、h_last あり）: 69.12%

M003（10 万文、約 7.07M）の causal 67.94% より約 1.2 ポイント上がった。ただし、**40 万文から 200 万文に増やしても top-1 は上がらなかった**（causal 69.18% → 69.14%）。top-N・CER・区切り F1 も 40 万文のほうがわずかに良い。**h_last も効かなかった**（69.18% → 69.12%。レイテンシは長さ 40 の p50 で 9.438 ms → 11.051 ms）。どの学習も同じステップ数なので、40 万文は約 5 エポック、200 万文は 1 エポックにあたる。

先頭文節の確信度は、ニューラルモデルではよく較正されている。全体の ECE は causal 0.90%、bidirectional 1.73% で、ニューラルなし（16.06%）より大幅に小さい。θ = 0.95 で切り離すと、causal は 66.84% の行を切り離し、そのうち先頭文節を誤ったのは 1.17% だった。計時用 ONNX を onnxruntime の CPU 1 スレッドで動かしたレイテンシは、読み 40 文字（1,421 ノード）で p50 9.438 ms（causal）だった。

学習 1 ステップ（RX 9070、causal、中央値 114.489 ms）のうち、GPU 上の計算は 52.792 ms（約 46%）だった。残りは CPU 側の特徴量の組み立て（6.115 ms）、ホストからデバイスへの転送（10.624 ms）、データローダの待ち（24.144 ms）などである。全件規模（学習用の分割から被覆できる行、推定約 1.22 億文）の見積もりは、作成に約 60 時間、シャードに約 1.4 TB、RX 9070 で 1 エポック約 121 時間（約 5 日）である（計時と全件規模の見積もりを参照）。

基準は M002 の「Mozc のコストモデルによる最小コスト経路ベースライン」（Mozc のノードコストと接続コストだけで採点するニューラルなしモード）である。Mozc の変換エンジン本体とも zenz とも直接比較していない。この結果は、同じラティス上でニューラルモデルがこのベースラインを上回ったことを示すだけである。評価セットはラティスで被覆できる文だけ（被覆率 62.00%）なので、他の変換器との比較には偏りがある（sweet-ime 用 JSONL を参照）。

## 学習データ

実行（2026-12-14、T008）:

- 行数の計数: `uv run --extra rocm python -m lattice_scorer.trainset count --config configs/trainset-m004-2m.yaml --out data/subset-counts.json`
- 40 万文: `uv run --extra rocm python -m lattice_scorer.trainset build --config configs/trainset-m004-400k.yaml && uv run --extra rocm python -m lattice_scorer.trainset check --config configs/trainset-m004-400k.yaml`
- 200 万文: `uv run --extra rocm python -m lattice_scorer.trainset build --config configs/trainset-m004-2m.yaml && uv run --extra rocm python -m lattice_scorer.trainset check --config configs/trainset-m004-2m.yaml`

`meta.json` は、データ由来の文字の一覧のキーだけを除いて `lattice_scorer/reports/m004/trainset-2m-meta.json`・`lattice_scorer/reports/m004/trainset-400k-meta.json` に写した。作成の記録は `lattice_scorer/reports/m004/trainset-2m-build-log.jsonl`・`lattice_scorer/reports/m004/trainset-400k-build-log.jsonl` にある。どちらの作成も中断・再開はなかった。

サブセットの全行数（ストリームで最後まで数えた値。`lattice_scorer/reports/m004/subset-counts.json`、9,060.438 秒）:

| subset | rows | train_partition |
|---|---|---|
| train_wikipedia.jsonl | 17493369 | 16946336 |
| train_llm-jp-corpus-v3.jsonl | 171487973 | 166272412 |

合計 188,981,342 行、うち学習用の分割は 183,218,748 行。

200 万文の作成（`trainset-2m-meta.json` の `per_subset` から写した）:

| subset | streamed | train_partition | prepared | covered | selected | partial | head_to_context | empty_context | no_inner_boundary | latin_read_as_kana | number_read_as_kana | length_filter | oov_or_reading_error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| train_wikipedia.jsonl | 1858786 | 1800988 | 1790988 | 1000000 | 1000000 | 291834 | 179885 | 100189 | 28702 | 60403 | 226652 | 402366 | 90222 |
| train_llm-jp-corpus-v3.jsonl | 1534877 | 1488189 | 1478189 | 1000000 | 1000000 | 290229 | 179011 | 100371 | 31377 | 94617 | 146847 | 161689 | 71040 |

prepared は M001 のフィルタにかけた学習用の分割の行数、covered はそのうちフィルタを通り正解経路があった行数。latin_read_as_kana から oov_or_reading_error までの列は、捨てた理由ごとの件数である（reading_has_kanji は wikipedia 11345、llm-jp 3996、normalization_problem は 0）。水増しの規則（partial 30%、head_to_context 20%、empty_context 10%）、シード 20261214、ctx_max_len 32、num_pos_ids 2672、1 シャード 1,000 文は M003 と同じ。作成は 12 ワーカーで並列に行った。同じ設定なら並列数によらず単一プロセスと同じシャードになる（T002。`lattice_scorer/reports/m004/trainset-throughput.json` の `identical: true`）。学習時は 16 シャードの窓でサンプルをまぜて読む（`train.mix_shards: 16`）。

重なりの検査: 両方の `check` は `overlap: 0` を出力した（`lattice_scorer/reports/m004/trainset-2m-check.txt`、`lattice_scorer/reports/m004/trainset-400k-check.txt`）。

## 学習

実行（2026-12-14、T008、この順に 1 本ずつ）:

- `ROCR_VISIBLE_DEVICES=0 uv run --extra rocm python train.py --config configs/train-m004-400k-causal.yaml --out-dir data/runs/m004-400k-causal`
- `ROCR_VISIBLE_DEVICES=0 uv run --extra rocm python train.py --config configs/train-m004-400k-causal-hlast.yaml --out-dir data/runs/m004-400k-causal-hlast`
- `ROCR_VISIBLE_DEVICES=0 uv run --extra rocm python train.py --config configs/train-m004-2m-causal.yaml --out-dir data/runs/m004-2m-causal`
- `ROCR_VISIBLE_DEVICES=0 uv run --extra rocm python train.py --config configs/train-m004-2m-bidirectional.yaml --out-dir data/runs/m004-2m-bidirectional`

各実行の `log.jsonl` と `config.yaml` を `lattice_scorer/reports/m004/runs/` の下（`2m-causal`、`2m-bidirectional`、`400k-causal`、`400k-causal-hlast`）に写した。

設定（4 本共通）: d_model 384、6 層、6 ヘッド、FFN 1536、dropout 0.1、ctx_max_len 32、cand_hidden 384、pos_dim 64、α 初期値 0.0009。AdamW（lr 3e-4、α だけ 1e-5、weight_decay 0.01）。1,000 ステップの線形ウォームアップの後、cosine で lr×0.1 まで下げる。grad_clip 1.0。62,500 ステップ × バッチ 32（200 万文の 1 エポック分）、seed 20261214。4 本の設定の違いは direction、学習データ、h_last だけ。GPU では encoder と MLP を bf16 autocast で回し、CRF・logsumexp・α 項は fp32。12,500 ステップごとに評価用スナップショットを残した。

| run | train_samples | direction | h_last | parameters | steps | epochs | loss (step 50) | loss (step 62500) | mean of last 10 logged | final alpha | loop seconds | resumed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2m-causal | 2000000 | causal | false | 15233154 | 62500 | 1 | 16.4211 | 1.3134 | 1.638 | 0.001239 | 6632.686 | no |
| 2m-bidirectional | 2000000 | bidirectional | false | 15233154 | 62500 | 1 | 16.5376 | 1.2917 | 1.611 | 0.001217 | 6681.185 | no |
| 400k-causal | 400000 | causal | false | 14639106 | 62500 | 5 | 14.2026 | 1.3070 | 1.163 | 0.001231 | 6983.821 | no |
| 400k-causal-hlast | 400000 | causal | true | 14786562 | 62500 | 5 | 14.0261 | 1.3668 | 1.186 | 0.001219 | 6585.909 + 169.949 | from step 61000 |

loop seconds は `log.jsonl` の最後の step 記録の `seconds`（起動とデータの準備を含まない）。パラメタ数の差は、文字語彙の大きさ（学習データから作る）の差と、h_last の 147,456 による。

- 2m-causal は 1 時間 50 分 36 秒、2m-bidirectional は 1 時間 51 分 25 秒かかった（T008 の Log の実時間）。1 ステップあたり約 106 ms（6632.686 秒 / 62,500）。
- 400k-causal は 1 時間 56 分 27 秒。前半は 200 万文の作成と CPU を取り合っていた。
- 400k-causal-hlast は、約 61,350 ステップで ROCm の GPU メモリアクセス違反（`Memory access fault by GPU node-1 ... Page not present`、hipBLASLt の GEMM カーネル、exit 134）で止まった。他の 3 本の後に同じコマンドを再実行し、ステップ 61,000 のチェックポイントから再開して最後まで学習した。2 つ目の `start` 記録が `resumed_from_step: 61000` である。ステップ 61,050〜61,350 の 7 記録は、再開後に同じステップをもう一度記録したもの。障害はこの 1 回だけで、他の 3 本と再開後の学習では起きなかった。

200 万文の causal のログでは、12,500 ステップごとの平均 loss は 2.447 → 1.624 → 1.607 → 1.508 → 1.540 だった。40 万文（5 エポック）の最後の 10 記録の平均 loss（1.163）は 200 万文（1.638）より低い。推測: 同じ行を繰り返し見たためである。評価の数値には差が出ていない。

## 全指標評価

実行（2026-12-14、T008）: `ROCR_VISIBLE_DEVICES=0 uv run --extra rocm python eval.py --mode full --config configs/eval-full.yaml --out-dir data/eval-full`（評価セットと尺度は `configs/eval.yaml` のまま）。以下は出力 `full.md` の表とメタデータをそのまま写したもの（`lattice_scorer/reports/m004/full.md`・`lattice_scorer/reports/m004/full.json`）。

指標の定義は M002・M003 と同じである。top1 は Viterbi 経路の表記と正解の完全一致、topN は重複を除いた上位 10 件、CER はコードポイント単位。区切りの正解側は「正解経路のうちニューラルなしスコアが最も高い経路」に簡易セグメンタを当てて決め、集計はマイクロ平均。ニューラルなしの行は M002 報告の表と全セル一致する。予測はラティス、モデルのスコア、左文脈と読みだけから計算し、正解は採点にだけ使う（INTENT N2）。

先頭文節の確信度は「予測した先頭文節（終了位置と表記）がそのとおりである確率」で、組み合わせを列挙せずに計算する（E3）。ニューラルなしの確信度は、当てはめた尺度 β = α = 0.0009 で計算する。一方、ニューラルなしの経路の順位（top-1・top-N・CER・区切り）は M002 と同じ尺度 1.0 で計算する（E7）。メタデータの `confidence_scale: 0.0009` と `ranking_scale: 1.0` がこれにあたる。

### 主な指標

| mode | subset | input | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 | coverage | ece |
|---|---|---|---|---|---|---|---|---|---|---|---|
| neural-free | train_wikipedia.jsonl | full | 1272 | 52.67% | 76.81% | 9.29% | 97.73% | 96.64% | 97.18% | 56.12% | 17.02% |
| neural-free | train_wikipedia.jsonl | partial | 1228 | 72.39% | 88.44% | 8.51% | 97.89% | 96.49% | 97.19% | 56.12% | 15.36% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 1289 | 58.26% | 80.14% | 7.04% | 98.73% | 97.76% | 98.24% | 69.27% | 17.41% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 74.15% | 92.49% | 7.22% | 98.56% | 97.52% | 98.04% | 69.27% | 15.13% |
| neural-free | all | all | 5000 | 64.16% | 84.32% | 8.07% | 98.22% | 97.13% | 97.67% | 62.00% | 16.06% |
| causal | train_wikipedia.jsonl | full | 1272 | 59.43% | 84.59% | 7.06% | 97.91% | 96.84% | 97.37% | 56.12% | 1.38% |
| causal | train_wikipedia.jsonl | partial | 1228 | 75.90% | 92.26% | 7.42% | 97.43% | 96.42% | 96.93% | 56.12% | 2.02% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 1289 | 65.09% | 89.45% | 5.88% | 97.25% | 97.59% | 97.42% | 69.27% | 1.43% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 76.80% | 96.12% | 6.26% | 96.58% | 97.56% | 97.07% | 69.27% | 1.89% |
| causal | all | all | 5000 | 69.14% | 90.52% | 6.60% | 97.41% | 97.14% | 97.27% | 62.00% | 0.90% |
| bidirectional | train_wikipedia.jsonl | full | 1272 | 59.75% | 84.36% | 7.00% | 97.46% | 96.99% | 97.22% | 56.12% | 1.46% |
| bidirectional | train_wikipedia.jsonl | partial | 1228 | 77.04% | 92.43% | 6.98% | 97.05% | 96.64% | 96.84% | 56.12% | 2.71% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 1289 | 64.62% | 89.14% | 6.00% | 95.85% | 97.71% | 96.77% | 69.27% | 1.37% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 77.13% | 96.61% | 6.23% | 94.92% | 97.45% | 96.17% | 69.27% | 2.87% |
| bidirectional | all | all | 5000 | 69.46% | 90.54% | 6.54% | 96.46% | 97.24% | 96.85% | 62.00% | 1.73% |
| causal-400k | train_wikipedia.jsonl | full | 1272 | 59.36% | 84.28% | 7.05% | 97.96% | 96.95% | 97.45% | 56.12% | 1.31% |
| causal-400k | train_wikipedia.jsonl | partial | 1228 | 75.81% | 92.75% | 7.18% | 97.68% | 96.49% | 97.08% | 56.12% | 2.14% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 1289 | 65.48% | 89.53% | 5.85% | 97.58% | 97.72% | 97.65% | 69.27% | 1.59% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 76.71% | 96.28% | 6.31% | 96.65% | 97.56% | 97.11% | 69.27% | 2.02% |
| causal-400k | all | all | 5000 | 69.18% | 90.62% | 6.55% | 97.59% | 97.23% | 97.41% | 62.00% | 0.98% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 1272 | 59.91% | 83.81% | 7.01% | 97.80% | 96.89% | 97.34% | 56.12% | 2.07% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 1228 | 76.14% | 92.59% | 7.21% | 97.54% | 96.28% | 96.90% | 56.12% | 1.30% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 1289 | 64.47% | 89.37% | 6.05% | 97.21% | 97.59% | 97.40% | 69.27% | 1.84% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 76.63% | 96.04% | 6.33% | 96.15% | 97.45% | 96.79% | 69.27% | 1.46% |
| causal-hlast-400k | all | all | 5000 | 69.12% | 90.36% | 6.61% | 97.31% | 97.12% | 97.21% | 62.00% | 1.08% |

### 先頭文節の較正（全体のセルだけ）

信頼度図は [0, 0.1), …, [0.9, 1.0] の 10 区間（1.0 は最後の区間に入れる）。ECE は Σ_b (n_b / N)·|正解率_b − 平均確信度_b|。サブセット × 入力の各セルの表は `lattice_scorer/reports/m004/full.md` の Calibration にある。

| mode | subset | input | bin | count | accuracy | confidence |
|---|---|---|---|---|---|---|
| neural-free | all | all | [0.0, 0.1) | 51 | 29.41% | 6.53% |
| neural-free | all | all | [0.1, 0.2) | 188 | 50.00% | 15.63% |
| neural-free | all | all | [0.2, 0.3) | 250 | 60.80% | 25.05% |
| neural-free | all | all | [0.3, 0.4) | 314 | 69.43% | 34.98% |
| neural-free | all | all | [0.4, 0.5) | 349 | 78.80% | 45.24% |
| neural-free | all | all | [0.5, 0.6) | 379 | 86.02% | 55.05% |
| neural-free | all | all | [0.6, 0.7) | 376 | 90.96% | 65.23% |
| neural-free | all | all | [0.7, 0.8) | 484 | 97.52% | 75.17% |
| neural-free | all | all | [0.8, 0.9) | 658 | 98.78% | 85.29% |
| neural-free | all | all | [0.9, 1.0] | 1951 | 97.03% | 97.07% |
| causal | all | all | [0.0, 0.1) | 2 | 0.00% | 7.76% |
| causal | all | all | [0.1, 0.2) | 13 | 15.38% | 16.94% |
| causal | all | all | [0.2, 0.3) | 51 | 29.41% | 26.02% |
| causal | all | all | [0.3, 0.4) | 84 | 40.48% | 35.26% |
| causal | all | all | [0.4, 0.5) | 115 | 42.61% | 45.01% |
| causal | all | all | [0.5, 0.6) | 183 | 57.92% | 54.92% |
| causal | all | all | [0.6, 0.7) | 198 | 64.14% | 65.27% |
| causal | all | all | [0.7, 0.8) | 241 | 74.27% | 75.22% |
| causal | all | all | [0.8, 0.9) | 369 | 83.20% | 85.44% |
| causal | all | all | [0.9, 1.0] | 3744 | 98.00% | 98.47% |
| bidirectional | all | all | [0.0, 0.1) | 2 | 0.00% | 4.74% |
| bidirectional | all | all | [0.1, 0.2) | 12 | 16.67% | 15.98% |
| bidirectional | all | all | [0.2, 0.3) | 55 | 32.73% | 25.16% |
| bidirectional | all | all | [0.3, 0.4) | 88 | 34.09% | 35.37% |
| bidirectional | all | all | [0.4, 0.5) | 127 | 49.61% | 45.13% |
| bidirectional | all | all | [0.5, 0.6) | 175 | 65.14% | 55.80% |
| bidirectional | all | all | [0.6, 0.7) | 201 | 65.17% | 64.86% |
| bidirectional | all | all | [0.7, 0.8) | 217 | 70.51% | 75.33% |
| bidirectional | all | all | [0.8, 0.9) | 350 | 82.86% | 85.77% |
| bidirectional | all | all | [0.9, 1.0] | 3773 | 97.51% | 98.50% |
| causal-400k | all | all | [0.0, 0.1) | 3 | 0.00% | 7.54% |
| causal-400k | all | all | [0.1, 0.2) | 13 | 7.69% | 15.53% |
| causal-400k | all | all | [0.2, 0.3) | 51 | 23.53% | 25.84% |
| causal-400k | all | all | [0.3, 0.4) | 91 | 37.36% | 35.36% |
| causal-400k | all | all | [0.4, 0.5) | 123 | 46.34% | 45.23% |
| causal-400k | all | all | [0.5, 0.6) | 170 | 60.00% | 55.20% |
| causal-400k | all | all | [0.6, 0.7) | 175 | 62.86% | 64.93% |
| causal-400k | all | all | [0.7, 0.8) | 232 | 73.28% | 74.94% |
| causal-400k | all | all | [0.8, 0.9) | 378 | 83.07% | 85.51% |
| causal-400k | all | all | [0.9, 1.0] | 3764 | 98.11% | 98.60% |
| causal-hlast-400k | all | all | [0.0, 0.1) | 3 | 0.00% | 7.99% |
| causal-hlast-400k | all | all | [0.1, 0.2) | 16 | 12.50% | 16.06% |
| causal-hlast-400k | all | all | [0.2, 0.3) | 55 | 29.09% | 25.32% |
| causal-hlast-400k | all | all | [0.3, 0.4) | 82 | 34.15% | 35.50% |
| causal-hlast-400k | all | all | [0.4, 0.5) | 137 | 47.45% | 45.17% |
| causal-hlast-400k | all | all | [0.5, 0.6) | 174 | 54.02% | 54.74% |
| causal-hlast-400k | all | all | [0.6, 0.7) | 189 | 58.73% | 65.03% |
| causal-hlast-400k | all | all | [0.7, 0.8) | 253 | 80.24% | 75.50% |
| causal-hlast-400k | all | all | [0.8, 0.9) | 365 | 84.38% | 85.74% |
| causal-hlast-400k | all | all | [0.9, 1.0] | 3726 | 98.09% | 98.54% |

### θ ごとの切り離し

確信度が θ 以上の行を、切り離した行として数える。detached_rate はセルのうち切り離した行の割合、error_rate は切り離した行のうち先頭文節を誤った行の割合。

| mode | subset | input | theta | detached | detached_rate | error_rate |
|---|---|---|---|---|---|---|
| neural-free | train_wikipedia.jsonl | full | 0.5 | 957 | 75.24% | 4.49% |
| neural-free | train_wikipedia.jsonl | full | 0.6 | 867 | 68.16% | 4.04% |
| neural-free | train_wikipedia.jsonl | full | 0.7 | 769 | 60.46% | 2.86% |
| neural-free | train_wikipedia.jsonl | full | 0.8 | 660 | 51.89% | 3.18% |
| neural-free | train_wikipedia.jsonl | full | 0.9 | 488 | 38.36% | 3.89% |
| neural-free | train_wikipedia.jsonl | full | 0.95 | 319 | 25.08% | 5.64% |
| neural-free | train_wikipedia.jsonl | full | 0.99 | 181 | 14.23% | 9.94% |
| neural-free | train_wikipedia.jsonl | partial | 0.5 | 969 | 78.91% | 3.82% |
| neural-free | train_wikipedia.jsonl | partial | 0.6 | 888 | 72.31% | 2.82% |
| neural-free | train_wikipedia.jsonl | partial | 0.7 | 815 | 66.37% | 1.84% |
| neural-free | train_wikipedia.jsonl | partial | 0.8 | 679 | 55.29% | 1.91% |
| neural-free | train_wikipedia.jsonl | partial | 0.9 | 494 | 40.23% | 2.43% |
| neural-free | train_wikipedia.jsonl | partial | 0.95 | 319 | 25.98% | 3.76% |
| neural-free | train_wikipedia.jsonl | partial | 0.99 | 186 | 15.15% | 6.45% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 0.5 | 978 | 75.87% | 3.89% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 0.6 | 864 | 67.03% | 2.55% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 0.7 | 761 | 59.04% | 2.37% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 0.8 | 633 | 49.11% | 2.53% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 0.9 | 487 | 37.78% | 2.87% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 0.95 | 370 | 28.70% | 3.78% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 0.99 | 255 | 19.78% | 5.10% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 0.5 | 944 | 77.95% | 4.98% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 0.6 | 850 | 70.19% | 3.53% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 0.7 | 748 | 61.77% | 3.07% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 0.8 | 637 | 52.60% | 2.51% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 0.9 | 482 | 39.80% | 2.70% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 0.95 | 363 | 29.98% | 3.58% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 0.99 | 258 | 21.30% | 4.65% |
| neural-free | all | all | 0.5 | 3848 | 76.96% | 4.29% |
| neural-free | all | all | 0.6 | 3469 | 69.38% | 3.23% |
| neural-free | all | all | 0.7 | 3093 | 61.86% | 2.52% |
| neural-free | all | all | 0.8 | 2609 | 52.18% | 2.53% |
| neural-free | all | all | 0.9 | 1951 | 39.02% | 2.97% |
| neural-free | all | all | 0.95 | 1371 | 27.42% | 4.16% |
| neural-free | all | all | 0.99 | 880 | 17.60% | 6.25% |
| causal | train_wikipedia.jsonl | full | 0.5 | 1193 | 93.79% | 7.38% |
| causal | train_wikipedia.jsonl | full | 0.6 | 1148 | 90.25% | 5.92% |
| causal | train_wikipedia.jsonl | full | 0.7 | 1095 | 86.08% | 4.11% |
| causal | train_wikipedia.jsonl | full | 0.8 | 1047 | 82.31% | 3.25% |
| causal | train_wikipedia.jsonl | full | 0.9 | 950 | 74.69% | 1.89% |
| causal | train_wikipedia.jsonl | full | 0.95 | 862 | 67.77% | 1.28% |
| causal | train_wikipedia.jsonl | full | 0.99 | 635 | 49.92% | 0.47% |
| causal | train_wikipedia.jsonl | partial | 0.5 | 1166 | 94.95% | 6.69% |
| causal | train_wikipedia.jsonl | partial | 0.6 | 1127 | 91.78% | 5.86% |
| causal | train_wikipedia.jsonl | partial | 0.7 | 1086 | 88.44% | 4.70% |
| causal | train_wikipedia.jsonl | partial | 0.8 | 1045 | 85.10% | 3.83% |
| causal | train_wikipedia.jsonl | partial | 0.9 | 967 | 78.75% | 2.07% |
| causal | train_wikipedia.jsonl | partial | 0.95 | 864 | 70.36% | 0.93% |
| causal | train_wikipedia.jsonl | partial | 0.99 | 611 | 49.76% | 0.65% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 0.5 | 1226 | 95.11% | 7.26% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 0.6 | 1169 | 90.69% | 5.30% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 0.7 | 1116 | 86.58% | 4.21% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 0.8 | 1035 | 80.29% | 2.42% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 0.9 | 929 | 72.07% | 1.29% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 0.95 | 831 | 64.47% | 0.72% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 0.99 | 577 | 44.76% | 0.52% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 0.5 | 1150 | 94.96% | 8.00% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 0.6 | 1108 | 91.49% | 6.68% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 0.7 | 1057 | 87.28% | 5.30% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 0.8 | 986 | 81.42% | 3.85% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 0.9 | 898 | 74.15% | 2.78% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 0.95 | 785 | 64.82% | 1.78% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 0.99 | 561 | 46.33% | 0.89% |
| causal | all | all | 0.5 | 4735 | 94.70% | 7.33% |
| causal | all | all | 0.6 | 4552 | 91.04% | 5.93% |
| causal | all | all | 0.7 | 4354 | 87.08% | 4.57% |
| causal | all | all | 0.8 | 4113 | 82.26% | 3.33% |
| causal | all | all | 0.9 | 3744 | 74.88% | 2.00% |
| causal | all | all | 0.95 | 3342 | 66.84% | 1.17% |
| causal | all | all | 0.99 | 2384 | 47.68% | 0.63% |
| bidirectional | train_wikipedia.jsonl | full | 0.5 | 1182 | 92.92% | 6.68% |
| bidirectional | train_wikipedia.jsonl | full | 0.6 | 1134 | 89.15% | 5.56% |
| bidirectional | train_wikipedia.jsonl | full | 0.7 | 1088 | 85.53% | 4.14% |
| bidirectional | train_wikipedia.jsonl | full | 0.8 | 1047 | 82.31% | 3.25% |
| bidirectional | train_wikipedia.jsonl | full | 0.9 | 955 | 75.08% | 2.09% |
| bidirectional | train_wikipedia.jsonl | full | 0.95 | 865 | 68.00% | 1.27% |
| bidirectional | train_wikipedia.jsonl | full | 0.99 | 658 | 51.73% | 0.46% |
| bidirectional | train_wikipedia.jsonl | partial | 0.5 | 1163 | 94.71% | 7.14% |
| bidirectional | train_wikipedia.jsonl | partial | 0.6 | 1121 | 91.29% | 6.24% |
| bidirectional | train_wikipedia.jsonl | partial | 0.7 | 1078 | 87.79% | 5.01% |
| bidirectional | train_wikipedia.jsonl | partial | 0.8 | 1042 | 84.85% | 3.84% |
| bidirectional | train_wikipedia.jsonl | partial | 0.9 | 973 | 79.23% | 2.16% |
| bidirectional | train_wikipedia.jsonl | partial | 0.95 | 869 | 70.77% | 1.61% |
| bidirectional | train_wikipedia.jsonl | partial | 0.99 | 620 | 50.49% | 1.29% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 0.5 | 1224 | 94.96% | 7.76% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 0.6 | 1182 | 91.70% | 6.51% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 0.7 | 1121 | 86.97% | 4.91% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 0.8 | 1049 | 81.38% | 3.72% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 0.9 | 945 | 73.31% | 2.43% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 0.95 | 843 | 65.40% | 2.14% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 0.99 | 606 | 47.01% | 1.82% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 0.5 | 1147 | 94.72% | 8.02% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 0.6 | 1104 | 91.16% | 7.07% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 0.7 | 1053 | 86.95% | 6.08% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 0.8 | 985 | 81.34% | 4.16% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 0.9 | 900 | 74.32% | 3.33% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 0.95 | 794 | 65.57% | 3.02% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 0.99 | 579 | 47.81% | 2.25% |
| bidirectional | all | all | 0.5 | 4716 | 94.32% | 7.40% |
| bidirectional | all | all | 0.6 | 4541 | 90.82% | 6.34% |
| bidirectional | all | all | 0.7 | 4340 | 86.80% | 5.02% |
| bidirectional | all | all | 0.8 | 4123 | 82.46% | 3.74% |
| bidirectional | all | all | 0.9 | 3773 | 75.46% | 2.49% |
| bidirectional | all | all | 0.95 | 3371 | 67.42% | 1.99% |
| bidirectional | all | all | 0.99 | 2463 | 49.26% | 1.42% |
| causal-400k | train_wikipedia.jsonl | full | 0.5 | 1178 | 92.61% | 6.88% |
| causal-400k | train_wikipedia.jsonl | full | 0.6 | 1139 | 89.54% | 5.53% |
| causal-400k | train_wikipedia.jsonl | full | 0.7 | 1105 | 86.87% | 4.16% |
| causal-400k | train_wikipedia.jsonl | full | 0.8 | 1044 | 82.08% | 2.78% |
| causal-400k | train_wikipedia.jsonl | full | 0.9 | 956 | 75.16% | 1.78% |
| causal-400k | train_wikipedia.jsonl | full | 0.95 | 871 | 68.47% | 1.38% |
| causal-400k | train_wikipedia.jsonl | full | 0.99 | 672 | 52.83% | 0.30% |
| causal-400k | train_wikipedia.jsonl | partial | 0.5 | 1164 | 94.79% | 6.44% |
| causal-400k | train_wikipedia.jsonl | partial | 0.6 | 1120 | 91.21% | 5.27% |
| causal-400k | train_wikipedia.jsonl | partial | 0.7 | 1083 | 88.19% | 4.43% |
| causal-400k | train_wikipedia.jsonl | partial | 0.8 | 1050 | 85.50% | 3.43% |
| causal-400k | train_wikipedia.jsonl | partial | 0.9 | 975 | 79.40% | 2.15% |
| causal-400k | train_wikipedia.jsonl | partial | 0.95 | 887 | 72.23% | 1.24% |
| causal-400k | train_wikipedia.jsonl | partial | 0.99 | 651 | 53.01% | 0.61% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 0.5 | 1218 | 94.49% | 6.65% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 0.6 | 1170 | 90.77% | 5.30% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 0.7 | 1118 | 86.73% | 3.76% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 0.8 | 1049 | 81.38% | 2.57% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 0.9 | 934 | 72.46% | 1.50% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 0.95 | 849 | 65.87% | 1.06% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | full | 0.99 | 608 | 47.17% | 0.33% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.5 | 1159 | 95.71% | 8.02% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.6 | 1120 | 92.49% | 6.96% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.7 | 1068 | 88.19% | 5.71% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.8 | 999 | 82.49% | 4.30% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.9 | 899 | 74.24% | 2.11% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.95 | 803 | 66.31% | 1.49% |
| causal-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.99 | 601 | 49.63% | 0.83% |
| causal-400k | all | all | 0.5 | 4719 | 94.38% | 6.99% |
| causal-400k | all | all | 0.6 | 4549 | 90.98% | 5.76% |
| causal-400k | all | all | 0.7 | 4374 | 87.48% | 4.50% |
| causal-400k | all | all | 0.8 | 4142 | 82.84% | 3.26% |
| causal-400k | all | all | 0.9 | 3764 | 75.28% | 1.89% |
| causal-400k | all | all | 0.95 | 3410 | 68.20% | 1.29% |
| causal-400k | all | all | 0.99 | 2532 | 50.64% | 0.51% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 0.5 | 1188 | 93.40% | 7.07% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 0.6 | 1146 | 90.09% | 5.41% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 0.7 | 1099 | 86.40% | 3.82% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 0.8 | 1034 | 81.29% | 3.09% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 0.9 | 950 | 74.69% | 1.89% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 0.95 | 853 | 67.06% | 1.17% |
| causal-hlast-400k | train_wikipedia.jsonl | full | 0.99 | 649 | 51.02% | 0.46% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 0.5 | 1155 | 94.06% | 6.49% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 0.6 | 1124 | 91.53% | 5.43% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 0.7 | 1086 | 88.44% | 4.24% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 0.8 | 1044 | 85.02% | 3.35% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 0.9 | 972 | 79.15% | 2.16% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 0.95 | 866 | 70.52% | 1.04% |
| causal-hlast-400k | train_wikipedia.jsonl | partial | 0.99 | 638 | 51.95% | 0.63% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 0.5 | 1218 | 94.49% | 7.06% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 0.6 | 1170 | 90.77% | 5.90% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 0.7 | 1109 | 86.04% | 3.61% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 0.8 | 1040 | 80.68% | 2.60% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 0.9 | 919 | 71.30% | 1.31% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 0.95 | 831 | 64.47% | 0.84% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | full | 0.99 | 590 | 45.77% | 0.17% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.5 | 1146 | 94.63% | 7.94% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.6 | 1093 | 90.26% | 5.86% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.7 | 1050 | 86.71% | 4.76% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.8 | 973 | 80.35% | 3.49% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.9 | 885 | 73.08% | 2.26% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.95 | 785 | 64.82% | 1.53% |
| causal-hlast-400k | train_llm-jp-corpus-v3.jsonl | partial | 0.99 | 578 | 47.73% | 0.69% |
| causal-hlast-400k | all | all | 0.5 | 4707 | 94.14% | 7.14% |
| causal-hlast-400k | all | all | 0.6 | 4533 | 90.66% | 5.65% |
| causal-hlast-400k | all | all | 0.7 | 4344 | 86.88% | 4.10% |
| causal-hlast-400k | all | all | 0.8 | 4091 | 81.82% | 3.13% |
| causal-hlast-400k | all | all | 0.9 | 3726 | 74.52% | 1.91% |
| causal-hlast-400k | all | all | 0.95 | 3335 | 66.70% | 1.14% |
| causal-hlast-400k | all | all | 0.99 | 2455 | 49.10% | 0.49% |

### レイテンシ

計時用 ONNX（読みエンコーダ＋ノード MLP。候補ベクトルは事前計算済みの入力）を onnxruntime の CPU 1 スレッドで動かした時間である。M005 の正式なエクスポート（`cand_encoder.onnx`／`scorer.onnx`）ではない。評価セットのうち読み長が 10／20／40 に最も近い実際のラティスを使い、ウォームアップ 50 回の後に 500 回回して p50／p95 を出した。parity_max_abs_diff は PyTorch の出力との最大差（上限 1e-4）。ニューラルなしにはレイテンシの行がない。

| mode | target_length | reading_length | num_nodes | p50_ms | p95_ms | parity_max_abs_diff | warmup | repeats | intra_op_num_threads |
|---|---|---|---|---|---|---|---|---|---|
| causal | 10 | 10 | 381 | 2.661 | 2.684 | 9.537e-06 | 50 | 500 | 1 |
| causal | 20 | 20 | 730 | 4.961 | 5.110 | 1.335e-05 | 50 | 500 | 1 |
| causal | 40 | 40 | 1421 | 9.438 | 9.623 | 1.335e-05 | 50 | 500 | 1 |
| bidirectional | 10 | 10 | 381 | 2.676 | 2.695 | 9.537e-06 | 50 | 500 | 1 |
| bidirectional | 20 | 20 | 730 | 4.978 | 5.023 | 9.537e-06 | 50 | 500 | 1 |
| bidirectional | 40 | 40 | 1421 | 9.469 | 10.165 | 1.526e-05 | 50 | 500 | 1 |
| causal-400k | 10 | 10 | 381 | 2.657 | 2.680 | 7.629e-06 | 50 | 500 | 1 |
| causal-400k | 20 | 20 | 730 | 4.964 | 4.991 | 1.335e-05 | 50 | 500 | 1 |
| causal-400k | 40 | 40 | 1421 | 9.438 | 9.606 | 1.144e-05 | 50 | 500 | 1 |
| causal-hlast-400k | 10 | 10 | 381 | 3.055 | 3.363 | 1.335e-05 | 50 | 500 | 1 |
| causal-hlast-400k | 20 | 20 | 730 | 5.711 | 5.805 | 1.526e-05 | 50 | 500 | 1 |
| causal-hlast-400k | 40 | 40 | 1421 | 11.051 | 12.352 | 1.335e-05 | 50 | 500 | 1 |

メタデータ:

- mode: full
- mozc_commit: 40437a0731f6b358a5478b74f346e8c121c37342
- dataset_revision: 7d9c9ea36347b638a627c1d264da48ebc7eb38aa
- beta: 0.0009
- alpha: 0.0009
- confidence_scale: 0.0009
- ranking_scale: 1.0
- top_n: 10
- evalset_manifest_sha256: 6105b4513bb35f8ed5ebd460685437fd4e79bf57f126136686824b7124a1af48
- reliability_bins: 10
- thetas: [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
- models: {"causal": {"checkpoint": "data/runs/m004-2m-causal/checkpoint.pt", "step": 62500, "alpha": 0.0012388319009914994, "ctx_max_len": 32, "direction": "causal", "h_last": false, "num_parameters": 15233154}, "bidirectional": {"checkpoint": "data/runs/m004-2m-bidirectional/checkpoint.pt", "step": 62500, "alpha": 0.0012168431421741843, "ctx_max_len": 32, "direction": "bidirectional", "h_last": false, "num_parameters": 15233154}, "causal-400k": {"checkpoint": "data/runs/m004-400k-causal/checkpoint.pt", "step": 62500, "alpha": 0.0012314990162849426, "ctx_max_len": 32, "direction": "causal", "h_last": false, "num_parameters": 14639106}, "causal-hlast-400k": {"checkpoint": "data/runs/m004-400k-causal-hlast/checkpoint.pt", "step": 62500, "alpha": 0.0012188211549073458, "ctx_max_len": 32, "direction": "causal", "h_last": true, "num_parameters": 14786562}}
- device: cuda:0
- onnxruntime_version: 1.32.0
- latency_threads: 1
- runtime_seconds: 693.03

## データ量に対する伸び

全体（all）のセルを並べた。M003 の値は `reports/m003/compare.json`、M004 の値は `reports/m004/full.json` から写した（M003 の行は `lattice_scorer/reports/M003-training.md` の比較評価と同じ）。

| point | source | mode | train_samples | parameters | steps | top1 | topN | cer | boundary_f1 |
|---|---|---|---|---|---|---|---|---|---|
| M003 100k | reports/m003/compare.json | causal | 100000 | 7.07M | 10000 | 67.94% | 89.18% | 7.06% | 97.29% |
| M003 100k | reports/m003/compare.json | bidirectional | 100000 | 7.07M | 10000 | 67.92% | 89.14% | 7.01% | 97.34% |
| M004 400k | reports/m004/full.json | causal-400k | 400000 | 14639106 | 62500 | 69.18% | 90.62% | 6.55% | 97.41% |
| M004 2M | reports/m004/full.json | causal | 2000000 | 15233154 | 62500 | 69.14% | 90.52% | 6.60% | 97.27% |
| M004 2M | reports/m004/full.json | bidirectional | 2000000 | 15233154 | 62500 | 69.46% | 90.54% | 6.54% | 96.85% |

- 事実: 40 万文 → 200 万文で、causal の top-1 は 69.18% → 69.14%（−0.04 ポイント）、top-N は 90.62% → 90.52%、CER は 6.55% → 6.60%、区切り F1 は 97.41% → 97.27% だった。**200 万文にしても伸びなかった。** サブセット × 入力の 4 セルで見ても top-1 の差は ±0.4 ポイント以内で、向きもそろわない（主な指標の表を参照）。
- 事実: M003 の 10 万文（約 7.07M パラメタ、10,000 ステップ）から M004 の 40 万文（約 14.6M、62,500 ステップ）で、top-1 は 67.94% → 69.18%（+1.24 ポイント）になった。ただし、この間にモデルの大きさ（約 2 倍）とステップ数（6.25 倍）も変えたので、データ量だけの伸びとしては読めない（INTENT Risks）。
- 推測: 40 万文と 200 万文はステップ数（計算量）が同じで、40 万文は約 5 エポック、200 万文は 1 エポックだった。この大きさと計算量では、同じ行を 5 回見ても、5 倍の異なる行を 1 回ずつ見ても結果が変わらない。伸びを止めているのはデータ量ではなく、モデルの大きさやステップ数、またはラティスそのものである可能性がある（top-N は約 90.5% で、正解が上位 10 件に入らない行が約 9.5% ある）。どれが効いているかは、この 3 点からは分けられない。

## h_last の試行

`model.h_last: true` は、causal の区間特徴に、読みの最後の位置の隠れ状態を足す。既定は無効で、M003 のチェックポイントはそのまま読める。40 万文で、causal と同じ設定・同じステップ数で 1 本学習した。値は `reports/m004/full.json` から写した。

| mode | h_last | parameters | top1 | topN | cer | boundary_f1 | ece | p50_ms at length 40 |
|---|---|---|---|---|---|---|---|---|
| causal-400k | false | 14639106 | 69.18% | 90.62% | 6.55% | 97.41% | 0.98% | 9.438 |
| causal-hlast-400k | true | 14786562 | 69.12% | 90.36% | 6.61% | 97.21% | 1.08% | 11.051 |

- 事実: h_last は top-1 を上げなかった（−0.06 ポイント）。top-N、CER、区切り F1、ECE もわずかに悪い。レイテンシは長さ 40 の p50 で約 17% 長い。
- 事実: サブセット × 入力の 4 セルでは、wikipedia の完全入力（59.36% → 59.91%）と途中入力（75.81% → 76.14%）で上がり、llm-jp の完全入力（65.48% → 64.47%）と途中入力（76.71% → 76.63%）で下がった。
- 推測: この差は、1 本ずつの学習のばらつきと区別できない（シードを変えた繰り返しはしていない）。なお、この学習は途中で GPU の障害から再開している（学習を参照）。

## 左文脈の内訳

has_context と no_context は、評価行の左文脈が空でないかどうかで分けた。has_context_forced_empty は、has_context の行の左文脈を空にして採点し直したもの（E9）。ニューラルなしは左文脈を使わないので、forced_empty の値は has_context と同じになる。`lattice_scorer/reports/m004/full.md` の Left context をそのまま写した。

| mode | group | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 | ece |
|---|---|---|---|---|---|---|---|---|---|
| neural-free | has_context | 1780 | 70.79% | 89.55% | 7.93% | 98.15% | 96.91% | 97.53% | 15.59% |
| neural-free | no_context | 3220 | 60.50% | 81.43% | 8.12% | 98.24% | 97.20% | 97.72% | 16.66% |
| neural-free | has_context_forced_empty | 1780 | 70.79% | 89.55% | 7.93% | 98.15% | 96.91% | 97.53% | 15.59% |
| causal | has_context | 1780 | 75.34% | 93.82% | 6.62% | 97.50% | 97.18% | 97.34% | 1.55% |
| causal | no_context | 3220 | 65.71% | 88.70% | 6.59% | 97.38% | 97.12% | 97.25% | 1.01% |
| causal | has_context_forced_empty | 1780 | 75.34% | 93.82% | 6.59% | 97.41% | 97.09% | 97.25% | 1.20% |
| bidirectional | has_context | 1780 | 75.84% | 93.71% | 6.38% | 96.10% | 97.23% | 96.66% | 2.16% |
| bidirectional | no_context | 3220 | 65.93% | 88.79% | 6.59% | 96.58% | 97.25% | 96.91% | 1.84% |
| bidirectional | has_context_forced_empty | 1780 | 75.45% | 93.82% | 6.50% | 96.03% | 97.21% | 96.62% | 1.95% |
| causal-400k | has_context | 1780 | 75.06% | 93.88% | 6.52% | 97.66% | 97.25% | 97.46% | 1.51% |
| causal-400k | no_context | 3220 | 65.93% | 88.82% | 6.56% | 97.57% | 97.23% | 97.40% | 0.82% |
| causal-400k | has_context_forced_empty | 1780 | 75.06% | 93.82% | 6.54% | 97.70% | 97.23% | 97.47% | 1.86% |
| causal-hlast-400k | has_context | 1780 | 75.06% | 93.60% | 6.63% | 97.30% | 97.18% | 97.24% | 1.93% |
| causal-hlast-400k | no_context | 3220 | 65.84% | 88.57% | 6.61% | 97.31% | 97.09% | 97.20% | 0.87% |
| causal-hlast-400k | has_context_forced_empty | 1780 | 75.06% | 93.60% | 6.57% | 97.23% | 97.28% | 97.25% | 1.48% |

- 事実: 固定評価セット 5,000 文のうち、左文脈があるのは 1,780 文（35.6%）。
- 事実: causal 系の 3 モデル（causal、causal-400k、causal-hlast-400k）は、左文脈を空にしても top-1 が変わらない（75.34%、75.06%、75.06%）。CER と区切りの差も 0.1 ポイント前後。bidirectional だけが top-1 で 75.84% → 75.45%（−0.39 ポイント）下がった。
- 事実: has_context の行は no_context の行より top-1 が約 10 ポイント高い。ただし、左文脈を使わないニューラルなしでも同じ程度の差がある（70.79% 対 60.50%）。
- 推測: この差は左文脈の効果ではなく、左文脈がある行とない行の構成の違い（文の長さや種類）による。現在のモデルは左文脈をほとんど使っていない。

## 区切りの低下の内訳

single_gold と multi_gold は、評価行の正解経路がラティスに 1 本だけか、複数あるかで分けた。shifted_boundary は、top-1 の表記は正しいが予測の区切りが正解側と違う行の数。`lattice_scorer/reports/m004/full.md` の Boundary drop をそのまま写した。

| mode | group | count | boundary_precision | boundary_recall | boundary_f1 |
|---|---|---|---|---|---|
| neural-free | single_gold | 144 | 100.00% | 100.00% | 100.00% |
| neural-free | multi_gold | 4856 | 98.21% | 97.11% | 97.66% |
| neural-free | shifted_boundary | 0 | n/a | n/a | n/a |
| causal | single_gold | 144 | 100.00% | 100.00% | 100.00% |
| causal | multi_gold | 4856 | 97.39% | 97.12% | 97.26% |
| causal | shifted_boundary | 115 | n/a | n/a | n/a |
| bidirectional | single_gold | 144 | 100.00% | 100.00% | 100.00% |
| bidirectional | multi_gold | 4856 | 96.44% | 97.23% | 96.83% |
| bidirectional | shifted_boundary | 158 | n/a | n/a | n/a |
| causal-400k | single_gold | 144 | 100.00% | 100.00% | 100.00% |
| causal-400k | multi_gold | 4856 | 97.57% | 97.22% | 97.39% |
| causal-400k | shifted_boundary | 110 | n/a | n/a | n/a |
| causal-hlast-400k | single_gold | 144 | 100.00% | 100.00% | 100.00% |
| causal-hlast-400k | multi_gold | 4856 | 97.29% | 97.10% | 97.19% |
| causal-hlast-400k | shifted_boundary | 127 | n/a | n/a | n/a |

- 事実: 区切りの低下は、すべて multi_gold の行で起きている。single_gold の 144 行では、どのモデルも適合率・再現率とも 100.00%。表記が正しいのに区切りがずれた行は、causal 115、bidirectional 158、causal-400k 110、causal-hlast-400k 127 行。ニューラルなしでは 0 行（正解側をニューラルなしスコアで選ぶので、表記が正しければ同じ経路になる）。
- 事実（コード）: 正解経路は「表記をつなげると正解の出力になる BOS→EOS のノード経路」のすべてである（`lattice_scorer/src/lattice_scorer/lattice/gold.py`）。single_gold／multi_gold は、このノード経路の数で分ける（`lattice_scorer/src/lattice_scorer/evaluation/full.py` の `gold_path_count`）。ラティスのノードは、区間と表記に加えて Mozc の左右の品詞 ID とコストを持つ。そのため、同じ区間に同じ表記で品詞だけが違う辞書項目が 2 つあれば、正解経路は 2 本と数える。
- 事実（一度だけの確認）: 評価セット 5,000 行について、正解経路を縮約して数え直した。方法: コミットしていない一時スクリプトで、`lattice_scorer.evaluation` の `load_inputs`・`record_lattice`・`record_gold` から正解経路を作った。その状態を (開始, 終了, 表記, 出力位置) と (開始, 終了, 出力位置) にそれぞれ写し、経路数を 2 で打ち切って数えた。結果は次のとおり。
  - 144 行は、ノード経路も 1 本だった（single_gold と一致）。
  - 764 行は、区間と表記の並びが 1 通りで、品詞などが違うノードだけで経路が複数になっていた。
  - 4,092 行は、区間の分け方そのものが 2 通り以上あった（例: 「記者」1 語と「記」＋「者」）。
- 推測: Mozc 辞書は複合語とその構成要素の両方を持つ。そのため 2〜60 文字の文のほとんどに分け方の別解があり、multi_gold が 97% を占める。したがって、この 2 分割は「正解が曖昧な行」と「曖昧でない行」をほとんど分けていない。区切りの低下の原因（ニューラルモデルが別の分け方を選ぶこと）を調べるには、分け方の数（区間の並びの数）や shifted_boundary の行で分けるほうがよい（次の判断点 6）。

## 計時と全件規模の見積もり

計時の出典は、すべて次のコミットした成果物である。

- 学習 1 ステップ（RX 9070）: `lattice_scorer/reports/m004/steptime-gpu-causal.json`、`lattice_scorer/reports/m004/steptime-gpu-bidirectional.json`。実行（T008）: `ROCR_VISIBLE_DEVICES=0 uv run --extra rocm python -m lattice_scorer.training.steptime --config configs/train-m004-2m-causal.yaml --device cuda --steps 200 --warmup 20 --trainset data/trainset/m004-400k --out-dir data/steptime-gpu-causal`。bidirectional は `--config configs/train-m004-2m-bidirectional.yaml --out-dir data/steptime-gpu-bidirectional` で同じく実行した。200 万文の作成が終わる前に測ったので、同じ規則で作った 40 万文のシャードを使った（JSON の `trainset`）。
- 学習 1 ステップ（CPU のみ）: `lattice_scorer/reports/m004/steptime-cpu.json`。実行（T003）: `uv run python -m lattice_scorer.training.steptime --config configs/train-m004-2m-causal.yaml --device cpu --steps 20 --warmup 3 --trainset data/trainset/smoke --out-dir data/steptime-m004-cpu`。兄弟タスクが同時に動いていた（ロードアベレージ 4.61 → 10.35）ので、上振れした値である。
- 学習データの作成: `lattice_scorer/reports/m004/trainset-2m-build-log.jsonl`、`lattice_scorer/reports/m004/trainset-400k-build-log.jsonl`（実行は学習データの節）。小規模な並列の計測は `lattice_scorer/reports/m004/trainset-throughput.json`（T002、`configs/trainset-throughput.yaml`、2,000 文 × 2 サブセット）。
- サブセットの全行数: `lattice_scorer/reports/m004/subset-counts.json`（9,060.438 秒）。
- 本学習のループ時間: `lattice_scorer/reports/m004/runs/2m-causal/log.jsonl` などの各 `log.jsonl` の `seconds`。
- 全指標評価: `lattice_scorer/reports/m004/full.json`（`runtime_seconds` 693.03、レイテンシの表）。
- 先頭文節の確信度の計算時間: `lattice_scorer/reports/m004/firstseg-timing.json`（T001。5,000 行で p50 8.097 ms、p95 52.702 ms、最大 137.231 ms、上限 2,000 ms）。実行: `uv run python -m lattice_scorer.evaluation.firstseg_timing --config configs/eval.yaml --out-dir data/firstseg`。

### 学習 1 ステップの内訳

GPU の値は 200 ステップ（ウォームアップ 20 の後）、CPU の値は 20 ステップ（ウォームアップ 3 の後）の中央値（ms）。バッチ 32、データローダのワーカー 4、スレッド 8。パラメタ数は GPU が 14,639,106、CPU が 13,182,594（スモーク用の学習データの語彙）。

| device | direction | load_ms_median | step_ms_median | total_ms_median | read_ms_median | featurize_ms_median | to_device_ms_median | device_ms_median | samples_per_second |
|---|---|---|---|---|---|---|---|---|---|
| cuda:0 | causal | 24.144 | 91.05 | 114.489 | 0.033 | 6.115 | 10.624 | 52.792 | 279.502 |
| cuda:0 | bidirectional | 5.386 | 90.292 | 103.063 | 0.034 | 6.288 | 10.708 | 53.174 | 310.491 |
| cpu | causal | 10.536 | 546.353 | 576.846 | 0.13 | 7.549 | 0.156 | 536.774 | 55.474 |

- 学習ループでの計測:
  - load_ms: データローダの次のバッチを待つ時間。4 ワーカーが並行してバッチを組み立てるので、ここに出るのは隠しきれなかった分である。
  - step_ms: 学習 1 ステップ（転送、forward、fp32 CRF、逆伝播、optimizer）。
  - total_ms: load_ms と step_ms の和。
- 内訳の計測（ワーカーなし、主プロセスで順に実行）:
  - CPU 側: read_ms（シャードの読み出し）と featurize_ms（特徴量の組み立て `build_batch`）。
  - to_device_ms: ホストからデバイスへの転送。
  - device_ms: デバイス上の学習 1 ステップ。
- 事実: causal で、CPU 側は 0.033 + 6.115 = 6.148 ms、転送は 10.624 ms、GPU 側は 52.792 ms。GPU 側は total の 46.1%（52.792 / 114.489）、bidirectional では 51.6%（53.174 / 103.063）。
- 事実: 学習ループの step_ms（91.05 ms）は、内訳の to_device_ms と device_ms の和（63.416 ms）より約 28 ms 長い。推測: 学習ループでは 4 つのデータローダのワーカーが同時に CPU を使うので、カーネルの起動などホスト側の処理が遅れる。
- 事実: 本学習の実測（6632.686 秒 / 62,500 ステップ = 106.1 ms）は、計測の total（114.489 ms）と同じ水準だった。

### 全件規模の見積もり

いずれも上の成果物からの算術による推定である。

1. 被覆できる学習用の行数。学習用の分割の行数に、200 万文の作成での covered / prepared をかけた。
   - wikipedia: 16,946,336 × 1,000,000 / 1,790,988 ≈ 946 万
   - llm-jp: 166,272,412 × 1,000,000 / 1,478,189 ≈ 1 億 1,248 万
   - 合計: 約 1 億 2,195 万文（121,945,869）
2. 作成時間。200 万文の作成は 12 ワーカーで 3,558.937 秒、561.966 samples/s だった（build-log の `done`）。121,945,869 / 561.966 ≈ 217,000 秒 ≈ 60.3 時間（約 2.5 日）。なお、小規模な計測からの予測（`trainset-throughput.json`、200 万文で 1.44 時間）より、実測（0.99 時間）のほうが速かった。
3. ディスク。200 万文のシャードはローカルで 23,038,154,470 バイトだった（`du -sb data/trainset/m004-2m`。git-ignore された出力で、コミットした成果物ではない）。1 文あたり約 11.5 KB。121,945,869 × 11,519 バイト ≈ 1.40 TB（1.28 TiB）で、空き（約 1.5 TiB）にぎりぎり収まる。
4. 学習 1 エポック（RX 9070、バッチ 32）。121,945,869 / 32 ≈ 3,810,808 ステップ。
   - causal: × 114.489 ms ≈ 121.2 時間（約 5.0 日）。本学習の実測 106.1 ms なら約 112 時間。
   - bidirectional: × 103.063 ms ≈ 109.1 時間（約 4.5 日）。
   - CPU のみ: × 576.846 ms ≈ 611 時間（約 25 日）。
5. 時間貸し GPU を使った場合の上限（推測）。より速い GPU で短くなるのは、GPU 側の 52.792 ms だけである。仮に GPU 側が 4 倍速くなっても、1 ステップは 114.489 − 52.792 × 0.75 ≈ 74.9 ms（約 1.5 倍速）にとどまる。CPU 側の特徴量の組み立て、転送、ローダの待ちが残るからである。この場合 1 エポックは約 79 時間。データの作成（約 60 時間、CPU）は GPU では短くならない。

## sweet-ime 用 JSONL

実行: `uv run python -m lattice_scorer.sweetime --config configs/evalset.yaml --out data/sweetime/m002-eval.jsonl`（先に `uv run python -m lattice_scorer.evalset regenerate --config configs/evalset.yaml` が必要）。

- M002 の固定評価セット 5,000 行を、マニフェスト順に 1 行 1 オブジェクトで書き出す。
- キーは 4 つ: 左文脈（データセットに値がないときは空文字列）、カタカナの入力（データセットのまま。途中入力は切った位置まで）、正解の出力、正規化後の読み。名前と順序は `lattice_scorer.sweetime.KEYS` で固定している（E10）。
- 同じディレクトリに、行数、マニフェストの sha256、JSONL の sha256、データセットのリビジョン、偏りの説明を書いたメタデータを置く。
- 同じコマンドで作り直すと、バイト単位で同じになる。
- データセットの本文を含むので、出力は git-ignore された `lattice_scorer/data/sweetime/` にだけ置き、コミットしない（INTENT N1）。

偏りの注意: この評価セットは、Mozc 辞書のラティスで被覆できる文だけを含む（被覆率 62.00%。wikipedia 56.12%、llm-jp 69.27%）。数字や英字を読みとして含む行、正解経路がラティスにない行などは入っていない。そのため、この JSONL で zenz と比べると、ラティスで被覆できる文に偏ったベンチになる。この報告では、zenz とも Mozc の変換エンジン本体とも直接比較していない。

## 次の判断点

1. 切り離し閾値 θ の候補。全体（all）のセルで、causal（200 万文）の detached_rate／error_rate は次のとおり。
   - θ = 0.9: 74.88%／2.00%
   - θ = 0.95: 66.84%／1.17%
   - θ = 0.99: 47.68%／0.63%

   bidirectional は θ = 0.9 で 75.46%／2.49%、θ = 0.95 で 67.42%／1.99%。ニューラルなしは θ = 0.9 で 39.02%／2.97%。推奨: causal で θ = 0.95 を初期値にする（3 行に 2 行を切り離し、誤りは約 1%）。切り離しを増やすなら 0.9（誤り 2.00%）、誤りを減らすなら 0.99（切り離し 47.68%）。
2. M005 に進める方向（causal か bidirectional か）。bidirectional は top-1 で +0.32 ポイント（69.46% 対 69.14%）。一方、区切り F1（96.85% 対 97.27%）、ECE（1.73% 対 0.90%）、θ = 0.95 の誤り（1.99% 対 1.17%）は causal のほうが良い。レイテンシはほぼ同じ。推奨: causal を M005 のエクスポートに進める。打鍵ごとの差分計算と KV キャッシュの設計を阻害しないためでもある。
3. h_last を残すか。40 万文で top-1 −0.06 ポイント、レイテンシ +17% だった（h_last の試行を参照）。推奨: オプションは既定の無効のまま残し、M005 の構成には入れない。
4. 全件規模に進むか、時間貸し GPU を使うか。40 万文 → 200 万文で伸びがなかった。全件規模は、作成 約 60 時間、シャード 約 1.4 TB、RX 9070 で 1 エポック約 5 日。時間貸し GPU で短くなるのは、1 ステップのうち GPU 側の約半分だけである（計時と全件規模の見積もりを参照）。推奨: 今は全件規模にも時間貸し GPU にも進まない。先に RX 9070 で、データ以外の要因（ステップ数、モデルの大きさ）を 1 つずつ変える小さな実験をして、伸びを止めている要因を確かめる。代案: 全件の一部（例えば 1,000 万文）で 1 本だけ学習し、データ量の効果を直接確かめる（作成 約 5 時間、RX 9070 で 1 エポック約 9 時間）。
5. 英字フィルタ `latin_read_as_kana` の扱い。このフィルタは、ラティスを作る前に「出力の英字が読みの英字より多い」行を捨てる（`lattice_scorer/src/lattice_scorer/coverage/classify.py`）。そのため、辞書で被覆できる「エービーシー → ABC」型の行も捨てている。200 万文の作成では、フィルタにかけた行のうち wikipedia 3.37%（60,403 / 1,790,988）、llm-jp 6.40%（94,617 / 1,478,189）がこの理由で落ちた。全件規模なら約 1,120 万行になる（推定）。固定評価セットも同じフィルタで作ったので、こうした行は入っていない。INTENT 確認時のユーザーの判断は「zenzではアルファベットを入力されるケースって学習してないんじゃない？」「では問題ない」だった。推奨: M005 まではフィルタを変えない（評価セットと M002〜M004 の比較を保つため）。英字を出す変換を扱う段階で、フィルタをラティスの後に移して正解経路がある行を残す案を検討する。その前に、被覆率の CLI で残せる行数を数える。代案: 今すぐ学習データの側だけフィルタを後ろに移す（評価セットは変えない）。
6. 区切りの指標の分け方。現在の single_gold／multi_gold は 144／4,856 行で、分け方の別解がほぼすべての行にあるため、区別に使えない（区切りの低下の内訳を参照）。推奨: 区切りの正解側の定義は変えない。そのうえで、「分け方（区間の並び）が 1 通りか」と shifted_boundary の行で分ける集計を、評価器の新しい出力として M005 以降に足す。
7. 左文脈の扱い。causal 系のモデルは、左文脈を空にしても top-1 が変わらなかった。推奨: M005 の入力仕様（左文脈 32 文字）は変えない。左文脈を効かせる工夫（水増しの割合、左文脈のある行の比率など）は、後のマイルストーンの判断点として残す。
8. 直接比較。Mozc の変換エンジン本体とも zenz とも直接比較していない。推奨: zenz とのベンチは sweet-ime 側で JSONL を使って行い、被覆率 62% の偏りを結果と一緒に書く（INTENT のとおりチャーター範囲外）。
