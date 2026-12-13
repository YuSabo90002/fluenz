# M003 報告 — 約 10 万文での小規模学習と進行ゲート

対象: マイルストーン M003 small-scale-training（仕様書 §12 M3、チャーター進行ゲート）。この報告は集計値と設定だけを載せる。データセットの本文、学習シャード、チェックポイントは含めず、git-ignore された `lattice_scorer/data/` に置いた（INTENT N4）。表とメタデータは各 CLI の出力をそのまま写した。

## 結果の要約

ゲート判定: **pass**。学習用の分割から作った 100,000 文（2 サブセット × 50,000 文）で causal と bidirectional の両モデルを 10,000 ステップ（バッチ 32、約 3.2 エポック）まで学習し、M002 の固定評価セット（マニフェスト sha256 6105b451…、top_n 10、M002 と同じ指標定義）で比べた。全体の文正解率 top-1 は causal 67.94%、bidirectional 67.92% で、ニューラルなしの 64.16% をどちらも上回った（+3.78 ポイント、+3.76 ポイント）。top-N（N=10）は 84.32% から 89.18%・89.14% に、CER は 8.07% から 7.06%・7.01% に改善した。比較表のニューラルなしの行は M002 報告の表と全セル一致する。

基準にしたのは M002 の「Mozc のコストモデルによる最小コスト経路ベースライン」（Mozc のノードコストと接続コストだけで採点するニューラルなしモード）である。Mozc の変換エンジンそのものとは直接比較していない。したがってこの結果は、同じラティス上でニューラルモデルがこのベースラインを上回ったことを示すだけで、Mozc 本体の変換精度との比較ではない。

学習はローカルの RX 9070（gfx1201、ROCm 7.14、torch 2.15.0+rocm7.14）で行い、1 モデルあたり約 17 分（学習ループ 1,024 秒と 1,012 秒）で終わった。中断・再開はなかった。causal と bidirectional の差は全体で 0.02 ポイントと小さく、この規模では方向による差は見えない。モデル・特徴量の見直しは不要で、初回の設定のまま通った（見直しの記録を参照）。

## 学習データ

実行: リポジトリ直下から `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && uv run python -m lattice_scorer.evalset regenerate --config configs/evalset.yaml && uv run python -m lattice_scorer.trainset build --config configs/trainset.yaml && uv run python -m lattice_scorer.trainset check --config configs/trainset.yaml'`（設定は `lattice_scorer/configs/trainset.yaml` のまま、2026-12-14）。作成は単一プロセスで 463.1 秒（216.0 samples/s）、100 シャード（1,000 文ずつ）。`meta.json` はデータ由来の文字の一覧のキーだけを除いて `lattice_scorer/reports/m003/trainset-meta.json` に写した。

以下は `trainset-meta.json` の `per_subset` をそのまま写した件数。

| subset | streamed | train_partition | prepared | covered | selected | partial | head_to_context | empty_context | no_inner_boundary | cut_rejected |
|---|---|---|---|---|---|---|---|---|---|---|
| train_wikipedia.jsonl | 102871 | 99647 | 89647 | 50000 | 50000 | 14592 | 8939 | 5116 | 1449 | 0 |
| train_llm-jp-corpus-v3.jsonl | 86694 | 84001 | 74001 | 50000 | 50000 | 14511 | 8939 | 5095 | 1527 | 0 |

合計 total: 100000（subsets: train_wikipedia.jsonl 50000、train_llm-jp-corpus-v3.jsonl 50000）。seed 20261214、ctx_max_len 32、num_pos_ids 2672、mozc_commit 40437a0731f6b358a5478b74f346e8c121c37342、dataset_revision 7d9c9ea36347b638a627c1d264da48ebc7eb38aa。

streamed は読んだ行数、train_partition はそのうち水増し前の元の行で学習用の分割（`is_train_row`）に属した行数、prepared は M001 のフィルタを通って正解経路があった行数、selected がシード付きバッファシャッフル（buffer_size 10000）で採用した行数。水増しは行ごとに独立に引き、partial（途中入力、30%）、head_to_context（出力の先頭側を左文脈へ移す、20%）、empty_context（左文脈を空にする、10%）の件数を数えた。no_inner_boundary は途中入力または先頭移動に選ばれたが正解経路の内側にノード境界がなく、そのままの形で残した行数。

重なりの検査: 上のコマンドの最後の段は `lattice_scorer/reports/m003/trainset-check.txt` のとおり `overlap: 0` を出力し、exit 0 だった（100,000 行を M002 評価セットの 4,829 個の内容ハッシュと照合）。全行の元の行が学習用の分割に属し、評価セットと内容ハッシュが重ならない。

## 学習

実行: リポジトリ直下から `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra rocm && ROCR_VISIBLE_DEVICES=0 uv run --extra rocm python train.py --config configs/train-causal.yaml --out-dir data/runs/m003-causal && ROCR_VISIBLE_DEVICES=0 uv run --extra rocm python train.py --config configs/train-bidirectional.yaml --out-dir data/runs/m003-bidirectional'`（2026-12-14）。各実行の `log.jsonl` と `config.yaml` を `lattice_scorer/reports/m003/causal/` と `lattice_scorer/reports/m003/bidirectional/` にそのまま写した。`config.yaml` は `lattice_scorer/configs/train-causal.yaml`・`train-bidirectional.yaml` とバイト単位で同じ。

設定（両モデル共通、direction だけが違う）: d_model 256、6 層、4 ヘッド、FFN 1024、dropout 0.1、ctx_max_len 32、cand_hidden 256、pos_dim 64、attention_backend auto（ROCm では MATH）、α 初期値 0.0009。AdamW（lr 3e-4、α だけ 1e-5、weight_decay 0.01）、500 ステップの線形ウォームアップの後 cosine で lr×0.1 まで、grad_clip 1.0。10,000 ステップ × バッチ 32、seed 20261214。GPU では encoder と MLP を bf16 autocast、CRF・logsumexp・α 項は fp32。intra-op スレッド 8、データローダのワーカー 4。

以下はログの値（step の loss は記録したそのステップのバッチの値で、バッチごとにばらつく）。

| model | device | steps | first logged loss (step 50) | final loss (step 10000) | final alpha | loop seconds | wall clock | resumed |
|---|---|---|---|---|---|---|---|---|
| causal | cuda:0 | 10000 | 9.4712 | 1.8324 | 0.001224 | 1024.4 | 17:07.91 | no |
| bidirectional | cuda:0 | 10000 | 9.5084 | 1.7334 | 0.001203 | 1012.4 | 16:55.01 | no |

両ログとも先頭が `start` 記録（seed、設定全体、mozc_commit、dataset_revision、subsets の 50,000 文ずつ、total_samples 100000、device cuda:0、torch 2.15.0+rocm7.14、threads 8、resumed_from_step null）で、末尾が `{"event": "done", "step": 10000}`。チェックポイントは 500 ステップごとに一時ファイル＋rename で書いた。中断がなかったので再開はしていない。wall clock は `time -v` の値で、起動とデータローダ準備を含む。直近 10 記録（step 9550〜10000）の loss の平均は causal 1.767、bidirectional 1.746。α は 0.0009 から約 0.0012 に上がった（辺スコアの重みがわずかに増えた）。

## 比較評価

実行: リポジトリ直下から `nix develop -c sh -c 'cd lattice_scorer && ROCR_VISIBLE_DEVICES=0 uv run --extra rocm python eval.py --mode compare --config configs/eval-compare.yaml --out-dir data/eval-compare'`（設定は `lattice_scorer/configs/eval-compare.yaml` のまま、評価セットと尺度は `configs/eval.yaml` のまま、2026-12-14）。以下は出力 `compare.md` の表とメタデータをそのまま写したもの（`lattice_scorer/reports/m003/compare.md`・`compare.json`）。

| mode | subset | input | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 | coverage |
|---|---|---|---|---|---|---|---|---|---|---|
| neural-free | train_wikipedia.jsonl | full | 1272 | 52.67% | 76.81% | 9.29% | 97.73% | 96.64% | 97.18% | 56.12% |
| neural-free | train_wikipedia.jsonl | partial | 1228 | 72.39% | 88.44% | 8.51% | 97.89% | 96.49% | 97.19% | 56.12% |
| neural-free | train_llm-jp-corpus-v3.jsonl | full | 1289 | 58.26% | 80.14% | 7.04% | 98.73% | 97.76% | 98.24% | 69.27% |
| neural-free | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 74.15% | 92.49% | 7.22% | 98.56% | 97.52% | 98.04% | 69.27% |
| neural-free | all | all | 5000 | 64.16% | 84.32% | 8.07% | 98.22% | 97.13% | 97.67% | 62.00% |
| causal | train_wikipedia.jsonl | full | 1272 | 57.55% | 83.33% | 7.70% | 97.88% | 96.84% | 97.36% | 56.12% |
| causal | train_wikipedia.jsonl | partial | 1228 | 75.00% | 91.04% | 7.64% | 97.16% | 96.57% | 96.86% | 56.12% |
| causal | train_llm-jp-corpus-v3.jsonl | full | 1289 | 64.08% | 87.35% | 6.36% | 97.44% | 97.52% | 97.48% | 69.27% |
| causal | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 75.81% | 95.38% | 6.61% | 96.65% | 97.56% | 97.11% | 69.27% |
| causal | all | all | 5000 | 67.94% | 89.18% | 7.06% | 97.43% | 97.14% | 97.29% | 62.00% |
| bidirectional | train_wikipedia.jsonl | full | 1272 | 57.70% | 83.18% | 7.60% | 97.97% | 96.88% | 97.42% | 56.12% |
| bidirectional | train_wikipedia.jsonl | partial | 1228 | 75.41% | 91.12% | 7.61% | 97.44% | 96.53% | 96.98% | 56.12% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | full | 1289 | 63.15% | 87.59% | 6.34% | 97.46% | 97.64% | 97.55% | 69.27% |
| bidirectional | train_llm-jp-corpus-v3.jsonl | partial | 1211 | 76.14% | 95.05% | 6.55% | 96.58% | 97.56% | 97.07% | 69.27% |
| bidirectional | all | all | 5000 | 67.92% | 89.14% | 7.01% | 97.51% | 97.18% | 97.34% | 62.00% |

メタデータ:

- mode: compare
- mozc_commit: 40437a0731f6b358a5478b74f346e8c121c37342
- dataset_revision: 7d9c9ea36347b638a627c1d264da48ebc7eb38aa
- beta: 0.0009
- alpha: 0.0009
- top_n: 10
- evalset_manifest_sha256: 6105b4513bb35f8ed5ebd460685437fd4e79bf57f126136686824b7124a1af48
- causal_step: 10000
- causal_alpha: 0.0012240668293088675
- causal_ctx_max_len: 32
- bidirectional_step: 10000
- bidirectional_alpha: 0.001202839775942266
- bidirectional_ctx_max_len: 32
- device: cuda:0
- gate_baseline_top1: 0.6416
- gate: pass
- runtime_seconds: 306.7

指標の定義は M002 と同じ（top1 は Viterbi 経路の表記と正解の完全一致、topN は重複を除いた上位 10 件、CER はコードポイント単位、区切りの正解側はどのモードでも「正解経路のうちニューラルなしスコアが最も高い経路」に簡易セグメンタを当てて決める、集計はマイクロ平均）。ニューラルモードの入力は評価行の左文脈を末尾 32 文字に切ったものと読みで、評価では水増しをしない。予測はラティス、モデルのスコア、左文脈と読みだけから計算し、正解は採点にだけ使う（INTENT N2）。推論は GPU（cuda:0）の fp32。

サブセット × 入力の 4 セル（top-1）:

- train_wikipedia.jsonl 完全入力: ニューラルなし 52.67% → causal 57.55%、bidirectional 57.70%。
- train_wikipedia.jsonl 途中入力: 72.39% → causal 75.00%、bidirectional 75.41%。
- train_llm-jp-corpus-v3.jsonl 完全入力: 58.26% → causal 64.08%、bidirectional 63.15%。
- train_llm-jp-corpus-v3.jsonl 途中入力: 74.15% → causal 75.81%、bidirectional 76.14%。

top-1、top-N、CER は 4 セルすべて両モデルがニューラルなしより良い。改善幅は完全入力（+4.9〜+5.8 ポイント）のほうが途中入力（+1.7〜+3.0 ポイント）より大きい。

ニューラルなしより下がったセルは区切りの列だけにある。boundary_precision は 4 セル中 3 セル（train_wikipedia.jsonl 途中入力、train_llm-jp-corpus-v3.jsonl の完全・途中入力）で両モデルとも下がり（最大で 98.56% → 96.58%、bidirectional の llm-jp 途中入力）、boundary_f1 も同じ 3 セルで両モデルとも下がった（最大で 98.04% → 97.07%、bidirectional の llm-jp 途中入力）。boundary_recall は train_llm-jp-corpus-v3.jsonl 完全入力だけで下がった（97.76% → 97.52%・97.64%）。全体の boundary_f1 は 97.67% から 97.29%・97.34% へ 0.3〜0.4 ポイント下がった。理由: 区切りの正解側は「ニューラルなしスコアが最も高い正解経路」に簡易セグメンタを当てて決めるので、ニューラルなしの予測はこの正解側と同じ尺度で経路を選び、区切りが一致しやすい（評価の設計上の有利さ）。ニューラルモデルは同じ表記でも別のノード分けの経路を選ぶことがあり、その場合は表記が正しくても区切りがずれる（推測。行ごとの内訳はまだ集計していない）。boundary_recall は全体で 97.13% から 97.14%・97.18% とほぼ変わらず、主に適合率側で下がっている（予測側の境界が正解側にない位置に増えたことを意味する）。表記の正解率（top-1、CER）は上がっているので、ゲートの指標には影響しない。M004 で区切りを仕様書 §9 の指標として正式に扱うときに再検討する（次の判断点 4）。coverage は評価セット作成時の値で、モードによらず同じ。

## ROCm と計時

学習は RX 9070 で行った。`lattice_scorer/reports/m003/probe.json`（T007、rocm 環境）は gpu_available true、device_name AMD Radeon RX 9070、gcn_arch gfx1201、torch 2.15.0+rocm7.14、HIP 7.14.60850、ROCR_VISIBLE_DEVICES 0 で、MATH と fused のアテンション、bf16 autocast、学習 3 ステップがすべて ok（reason null）だった。`lattice_scorer/reports/m003/gpu-checks.txt` は GPU を使うテスト（パッキング済み CRF テンソルの GPU 配置、GPU での総当たりとの一致、E5 の GPU bf16 と CPU fp32 の損失差）が rocm 環境で 50 件成功・1 件スキップだったことを記録している（E5 の相対差 1.591e-04、上限 1e-2）。本番の 2 回の学習（各 10,000 ステップ）も GPU でクラッシュせずに終わった。

CPU 対 GPU の計測（T007、実 CRF とデータローダ込み、`configs/train-causal.yaml` の本番サイズのモデル、バッチ 32、スモーク学習セット、5 ステップのウォームアップの後 50 ステップの中央値）。実行: リポジトリ直下から `nix develop -c sh -c 'cd lattice_scorer && uv run python -m lattice_scorer.training.steptime --config configs/train-causal.yaml --device cpu --steps 50 --warmup 5 --trainset data/trainset/smoke --out-dir data/timing/m003-cpu'`（GPU は rocm 環境で `--device cuda`、出力先 `data/timing/m003-gpu`）。値は `lattice_scorer/reports/m003/steptime-cpu.json` と `lattice_scorer/reports/m003/steptime-gpu.json` から写した。

| device | device_name | torch_version | load_ms_median | step_ms_median | total_ms_median | samples_per_second |
|---|---|---|---|---|---|---|
| cpu | AMD Ryzen 7 9800X3D 8-Core Processor | 2.15.0+cpu | 34.278 | 305.113 | 342.744 | 93.364 |
| cuda:0 | AMD Radeon RX 9070 | 2.15.0+rocm7.14 | 30.22 | 91.13 | 126.574 | 252.817 |

load_ms はデータローダの次のバッチを待つ時間（パッキングを含む。パッキングは 4 つのワーカーで学習と並行に走るので、ここに出るのは隠しきれなかった分）、step_ms は学習 1 ステップ（転送、エンコーダ、fp32 CRF の forward 2 回、逆伝播、optimizer）。GPU の学習ステップは CPU の約 3.3 倍速く、1 ステップ全体では約 2.7 倍速い。ステップ全体に占めるローダ待ち（パッキング側）の割合は GPU で約 24%（30.22 / 126.574）、CPU で約 10%（34.278 / 342.744）。M002 で心配したパッキング律速（合成ラティスで CRF の約 17 倍）は、シャードに索引配列を保存し、ワーカーで並行してパッキングすることで、GPU でもステップの 4 分の 1 程度に収まった。本番の学習ループは 10,000 ステップで 1,024 秒（causal）と 1,012 秒（bidirectional）、1 ステップ約 102 ms で、計測の total（126.574 ms）と同じ水準だった。CPU だけで同じ学習をすると計測値から 1 モデル約 57 分の見込み。

## 見直しの記録

ゲート未達時のモデル・特徴量の見直しは行っていない。初回の設定（`lattice_scorer/configs/train-causal.yaml`・`train-bidirectional.yaml`、モデルは T004 の実装のまま）で両モデルともゲートを通った。

| attempt | 変更 | steps | causal all top1 | bidirectional all top1 | gate |
|---|---|---|---|---|---|
| 1 | なし（初回の設定） | 10000 | 67.94% | 67.92% | pass |

評価セット、マニフェスト、top_n、指標の定義、区切りの正解側の決め方、評価器、学習データの規則は M002・T003 から変えていない（INTENT N3）。

## 次の判断点

1. データ量。今回は両サブセット 50,000 文ずつ・約 3.2 エポックで全体 top-1 が 64.16% → 約 67.9% だった。1,000 ステップごとの平均 loss は 6,000 ステップ以降 1.45〜1.87 の範囲で上下しており、頭打ちかどうかはこのログからは判断できない。推奨: M004 の本学習ではデータを増やしたときの伸びを先に小さく測る（例えば 20 万文・40 万文で同じ設定）。データ作成は単一プロセスで約 216 samples/s なので、数十万文を超えるなら並列化を検討する。
2. どちらの方向を残すか。causal と bidirectional の差は全体で 0.02 ポイント、セルごとでも ±1 ポイント以内で、この規模では区別できない。推奨: 打鍵ごとの差分計算と KV キャッシュの設計を阻害しない causal を主に進め、bidirectional は M004 の比較用に同じ設定で続ける。
3. GPU の使用。RX 9070 は学習・推論とも安定して動き、1 モデル約 17 分だった（CPU なら約 57 分の見込み）。推奨: M004 も RX 9070 を主に使い、CPU 経路はテストと小さな確認で動かし続ける。外部 GPU は不要。
4. 区切りの列の低下。ニューラルモデルは boundary_precision が最大 2 ポイント下がる（比較評価の説明を参照）。推奨: 区切りの正解側の定義（ニューラルなしスコアで選ぶ）は固定のまま、M004 で §9 の指標を正式に出すときに、正解経路が複数ある行と区切りがずれた行の内訳を集計して原因を確かめる。
5. モデルの大きさ。現在の設定は約 7.1M パラメタで、仕様書 §7.1 の目安（10〜20M）を下回る。推奨: M004 でデータを増やすのと合わせて d_model や層数を目安の範囲に上げた設定を試す。
6. ベースラインの呼び方。基準は「Mozc のコストモデルによる最小コスト経路ベースライン」で、Mozc の変換エンジンとは直接比較していない。仕様書 §7.5 と §12 M2 の「Mozc 相当」の文言は DOCS-AUDIT #13 の判定どおりこの呼び方に直した。推奨: Mozc 本体との直接比較は M004 の範囲に入れず、必要になったら別の判断点として扱う。
7. 残る DOCS-AUDIT 項目。#1〜#9 の fix-code のうち M003 の該当分（#1・#4・#5 の `model/`、`train.py`、シャード保存）と #12・#13 は M003 で対応した。推奨: 残りの #1〜#9 の該当分（#7 の §9 の全指標、#8 の ONNX と testvectors など）は M004・M005 の計画で取り込む。DOCS-AUDIT の行の task 欄の更新は M003 の出荷処理に任せる。
