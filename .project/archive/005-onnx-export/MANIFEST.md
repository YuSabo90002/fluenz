# Archive — 005-onnx-export

Milestone: onnx-export
Shipped: 2026-12-15
Final verdict: all criteria met; project verify passed
Waves: 3  Tasks: 5 done / 5 total  Review cycles used: 1/1/1
Carried forward: 5 DOCS-AUDIT ruling(s)

## Success criteria at ship

| Criterion | Verdict | Evidence |
|-----------|---------|----------|
| `export.py` CLI に `m004-2m-causal` のチェックポイントと出力先を渡して実行すると、`cand_encoder.onnx` と `scorer.onnx` が git-ignore された出力先に書き出される。 入出力名、要素型、形状は仕様書 §10.2 どおりにする。 `cand_encoder.onnx`：表記の文字 ID（パディング済み）と長さから、候補ベクトルを出す。 `scorer.onnx`：`tokens`、`read_offset`、`node_start`、`node_end`、`cand_vec`、`node_lid`、`node_rid`、`node_cost`、`node_unk` から `node_score` を出す。 保存したモデルの入出力の `dim_param` に、名前付きの動的軸 L と N がある。 `node_cost` には Mozc の生のコストを渡し、正規化はグラフ内で行う。 不正な入力ではエラーを出して終了コード 2 で終わる。対象は、存在しないチェックポイント、h_last 付きのチェックポイント、上書きできない出力先。 | met | lattice_scorer/export.py; lattice_scorer/src/lattice_scorer/export/; lattice_scorer/tests/test_export.py; lattice_scorer/reports/m005/check.json; /home/yuta/Documents/fluenz/.project/build/verify-ledger.jsonl (last entry, cabd8bb); /home/yuta/Documents/fluenz/.project/review/final-gap-1.md |
| 同じ出力先に付属ファイル（JSON）が書き出される。中身は次のとおり。 学習済みの α、文字語彙（ID 対応表）、Mozc コミットハッシュ。 枝刈り設定（`max_word_len`、`topk_per_span`、unk／identity の設定）、データセットリビジョンと学習サブセット。 正規化表の版、identity ノードの規則。 コスト正規化の平均と標準偏差（参考値。グラフ内に焼き込み済み）。 入力の上限（左文脈 32 文字、読み 64 文字、L ≤ 97）と、トークン列の組み立て規則。 BOS／EOS の扱い、辺スコアの式（−α·接続コスト、呼び出し側で計算）。 モデル設定とチェックポイントの識別子（ステップ、ハッシュ）。 | met | lattice_scorer/src/lattice_scorer/export/; lattice_scorer/tests/test_export.py; lattice_scorer/reports/m005/check.json; lattice_scorer/reports/m004/trainset-2m-meta.json |
| 検証コマンドを実行すると、onnxruntime（CPU）と PyTorch（CPU、fp32）の出力の最大絶対誤差が表で出る。 対象は `m004-2m-causal` で、エクスポート時の例とは違う複数の (L, N) で測る。少なくとも N = 1、N = 2、L = 97、N ≥ 1000 を含める。 両グラフとも、すべての組で 1e-4 以内に収まる。 結果は、コミットした成果物（JSON と表）で確かめられる。 | met | lattice_scorer/reports/m005/check.json; lattice_scorer/reports/m005/check.md; lattice_scorer/src/lattice_scorer/export/check.py; lattice_scorer/configs/export-check.yaml; lattice_scorer/tests/test_export_check.py; lattice_scorer/tests/test_m005_artifacts.py |
| コミットした `lattice_scorer/testvectors/*.json.gz` に約 20 例がある。各ファイルはインデントなしの JSON を gzip で圧縮したもの（C1）。 各例には、入力ラティス、ノードスコア、辺スコア、Viterbi 経路、N-best、周辺確率がある。 `uv run pytest` は Mozc データや学習済みチェックポイントがなくても動く。各例の DP の結果が、Python 参照実装を JSON の入力に当てた結果と一致することを確かめる。 各例のノードスコアは、`m004-2m-causal` の PyTorch 出力から作る。 | met | lattice_scorer/testvectors/; lattice_scorer/src/lattice_scorer/testvectors.py; lattice_scorer/configs/testvectors.yaml; lattice_scorer/tests/test_testvectors.py; lattice_scorer/tests/test_m005_artifacts.py; /home/yuta/Documents/fluenz/.project/build/verify-ledger.jsonl |
| M005 報告（プログラムの最終報告を兼ねる）がある。中身は次のとおり。 結果の要約、一致検証の表、付属ファイルの説明。 sweet-ime 側の組み込み手順（入力の組み立て方、DP の再現方法）。 次の判断点：§10.4 の未決事項、モデル配布とライセンス、M004 報告から持ち越した判断点。 両グラフの onnxruntime CPU 単スレッドでの p50／p95 レイテンシ（読み長 10／20／40）。 | met | lattice_scorer/reports/M005-onnx-export.md; lattice_scorer/reports/m005/check.md; lattice_scorer/tests/test_m005_report.py |

## Contents

- build/evidence.json
- build/verify-ledger.jsonl
- intent/INTENT.md
- plan/PLAN.md
- plan/build-recovery-658044ec7211cef33b95b63fc29daf399e1b2a73/review/wave-1.cycle1.md
- plan/build-recovery-658044ec7211cef33b95b63fc29daf399e1b2a73/review/wave-2.cycle1.md
- research/DOCS-AUDIT.md
- research/SYNTHESIS.md
- research/evidence-codebase.md
- review/FINAL.md
- review/final-gap-1.md
- review/wave-1.cycle1.md
- review/wave-2.cycle1.md
- review/wave-3.cycle1.md
- tasks/T001-export-graphs-cli.md
- tasks/T002-parity-latency-check.md
- tasks/T003-testvectors-tool.md
- tasks/T004-real-model-artifacts.md
- tasks/T005-m005-report.md

## Notes

- none
