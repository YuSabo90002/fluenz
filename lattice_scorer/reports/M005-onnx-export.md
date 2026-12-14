# M005 報告 — ONNX エクスポート、付属ファイル、testvectors（プログラム最終報告）

対象: マイルストーン M005 onnx-export（仕様書 §10、§12 M5）。この報告はプログラム（M001〜M005）の最終報告を兼ねる。数値はすべて、コミットした成果物 `lattice_scorer/reports/m005/check.json`・`lattice_scorer/reports/m005/check.md` と `lattice_scorer/testvectors/` の 20 ファイル、および M004 報告から写した。この報告のために測り直した値はない。ONNX、`attachment.json`、チェックポイント、Mozc のファイルは git-ignore された `lattice_scorer/data/` にだけ置き、コミットしていない（INTENT N2）。データセットの本文は載せない。引用する文は testvectors 用に手で書いた文だけである。

コマンドはすべてリポジトリ直下から `nix develop -c sh -c 'cd lattice_scorer && ...'` で、`uv sync --extra cpu` の CPU 環境で実行した（以下では `cd lattice_scorer && ` より後だけを書く）。チェックポイントは主チェックアウトの `/home/yuta/Documents/fluenz/lattice_scorer/data/runs/m004-2m-causal/checkpoint.pt`（以下 CK）、Mozc は `/home/yuta/Documents/fluenz/lattice_scorer/data/mozc`（以下 MOZC、`uv run python -m lattice_scorer.dict.fetch` で取得）である。

## 結果の要約

M004 で学習した causal モデル `m004-2m-causal`（ステップ 62,500、h_last なし、15,233,154 パラメタ、チェックポイント sha256 `f40b558610998b2e0d2bc8af9efb117bbbc638a91d81a528d3d5028e74d37aa3`）を、仕様書 §10.2 の 2 グラフ `cand_encoder.onnx` と `scorer.onnx` に分けて書き出した。動的軸は名前付きの `L`、`N`（`cand_encoder.onnx` は `N` と表記の長さ `S`）で、固定値には焼き込まれていない。同じ出力先に付属ファイル `attachment.json` を書き出した。

- 一致検証: onnxruntime（CPU）と PyTorch（CPU、fp32）の最大絶対誤差は、36 行すべてで許容誤差 1e-4 以内だった。最大は 1.717e-05（`scorer` と `chain` の `n1200-dense`、N = 1,202）。N = 1、N = 2、L = 97、N ≥ 1000 の組を含み、どの組もエクスポート時の例（cand_encoder は N = 40・S = 4、scorer は L = 24・N = 40）とは違う形である。scorer には Mozc の生のコストを渡した。
- レイテンシ（onnxruntime CPU、1 スレッド）: 読み 40 文字（1,655 ノード）で `cand_encoder.onnx` が p50 4.329 ms／p95 4.400 ms、`scorer.onnx` が p50 10.882 ms／p95 11.114 ms。
- testvectors: 手書きの 20 文から `lattice_scorer/testvectors/01.json.gz` 〜 `lattice_scorer/testvectors/20.json.gz` の 20 ファイル（合計 2,052,181 バイト、インデントなしの JSON を gzip で圧縮、INTENT C1）を作った。`testvectors check` は 20/20 で通り、各例の DP を JSON だけから 1e-9 以内で再計算できる。

プログラム全体では、仕様書 §12 の M1〜M5 を順に出荷した。M001 で辞書ラティスの正解経路被覆率をサブセット別に出し、M002 でニューラルなしのベースラインと固定評価セット 5,000 文を作った。M003 で causal と bidirectional がベースラインを上回ることを確かめ、M004 で 200 万文までの本学習と全指標の評価をした（全体の文正解率 top-1 はニューラルなし 64.16%、causal 69.14%。M004 報告より）。M005 で sweet-ime に渡すインターフェースと検証材料（ONNX の書き出しコマンド、付属ファイル、testvectors、一致検証の表）がそろった。

基準は M002 の「Mozc のコストモデルによる最小コスト経路ベースライン」である。Mozc の変換エンジン本体とも zenz とも直接比較していない。仕様書 §10.4 は未決で、sweet-ime 側での一致は未確認である。sweet-ime 側のラティス構築が §5 と一致するか、sweet-ime の score と周辺確率をどう比べるかは、ベンチのときに詰める（次の判断点を参照）。sweet-ime への組み込みはこのプログラムでは行っていない。

## エクスポート

実行（2026-12-14、T001・T004）:

```
uv run python export.py --checkpoint /home/yuta/Documents/fluenz/lattice_scorer/data/runs/m004-2m-causal/checkpoint.pt \
    --trainset-meta reports/m004/trainset-2m-meta.json --out-dir data/export/m004-2m-causal
```

終了コード 0。出力先 `data/export/m004-2m-causal/` に `cand_encoder.onnx`（14,279,826 バイト、sha256 `a96b4420ef0c9a5da453b256ccb84b5dc60b00b23fffb47c6c0cc939bdb95e46`）、`scorer.onnx`（60,251,831 バイト、sha256 `94067f3ee32b7aa61ece771dd4550df450aadb47b327e7176df9e273d866a374`）、`attachment.json`（sha256 `50ecd49e6ee90f0a350e93fe255861f223bb262fbd736ade13d1163dab3ce8ac`）を書いた。どれもコミットしていない。ハッシュは `reports/m005/check.md` のメタデータと同じである。`torch.onnx.export(dynamo=True)` で書き出し、保存後に `dim_param` を読んで軸の名前を確かめた。

入出力（名前、型、形状）。形状の軸は `check.json` の `metadata.dim_params` から写した。

| graph | 向き | name | dtype | shape |
|---|---|---|---|---|
| cand_encoder.onnx | 入力 | `surface_ids` | int64 | `[N, S]` |
| cand_encoder.onnx | 入力 | `surface_len` | int64 | `[N]` |
| cand_encoder.onnx | 出力 | `cand_vec` | float32 | `[N, 384]` |
| scorer.onnx | 入力 | `tokens` | int64 | `[L]` |
| scorer.onnx | 入力 | `read_offset` | int64 | `[]` |
| scorer.onnx | 入力 | `node_start` | int64 | `[N]` |
| scorer.onnx | 入力 | `node_end` | int64 | `[N]` |
| scorer.onnx | 入力 | `cand_vec` | float32 | `[N, 384]` |
| scorer.onnx | 入力 | `node_lid` | int64 | `[N]` |
| scorer.onnx | 入力 | `node_rid` | int64 | `[N]` |
| scorer.onnx | 入力 | `node_cost` | float32 | `[N]` |
| scorer.onnx | 入力 | `node_unk` | float32 | `[N]` |
| scorer.onnx | 出力 | `node_score` | float32 | `[N]` |

- グラフの分け方: `cand_encoder.onnx` は候補エンコーダのうち表記の部分（共有の文字埋め込みをマスク付きで平均し、MLP に通したもの）だけで、`cand_vec` の幅は D = 384（`cand_hidden`）。文脈に依存しないので、辞書の項目ごとに事前計算して渡してもよい（仕様書 §10.2）。lid／rid の埋め込み、コスト、unk の結合は `scorer.onnx` の中にある。
- `scorer.onnx` はバッチ軸もマスクもない 1 サンプルのグラフである。`node_start`／`node_end` は読みの中の位置（読みの先頭が 0）で、グラフは `read_offset + start` と `read_offset + end − 1` の位置の隠れ状態を使う。
- コストの正規化はグラフ内で行う。`node_cost` には Mozc の生のコストを渡す。グラフがチェックポイントの平均 7526.238698985087 と標準偏差 7628.673827492459 で (node_cost − mean) / std に直す。正規化済みの値を渡すと、エラーにならずにスコアだけが狂うので注意する。
- BOS／EOS（start = end の行）も `node_start`／`node_end` に含めて渡す。そのスコアはグラフ内で 0 になる。
- 入力の上限は L ≤ 97（左文脈 32 文字＋SEP＋読み 64 文字）。これを超える L は位置表の範囲外で、対応しない。
- 対象は causal で h_last なしのチェックポイントだけである。h_last 付きのチェックポイント、存在しないチェックポイント、`data/` の外の出力先では、終了コード 2 で終わり、ファイルを残さない。

## 付属ファイル

`attachment.json` は UTF-8 の JSON（`ensure_ascii=False`）で、トップレベルのキーは次の順に並ぶ。エクスポートの終わりに、α・語彙・コストの統計・チェックポイントのハッシュとステップを、読み込んだチェックポイントと突き合わせている（INTENT N5）。

- `format`: 形式の版（1）。
- `checkpoint`: 元のチェックポイントのファイル名、ファイルのバイト列の sha256、ステップ（62,500）。呼び出し側は、手元の ONNX と testvectors（`model.checkpoint_sha256`）が同じチェックポイントから作られたことをこれで確かめる。
- `model`: モデル設定（direction causal、h_last false、d_model、層数、ヘッド数、FFN 幅、`ctx_max_len` 32、`max_reading_len` 64、`cand_hidden` 384、品詞 ID 数、語彙数 8,516、パラメタ数）。呼び出し側は入力の上限と `cand_vec` の幅をここから読む。
- `alpha`: 学習済みの α（0.0012388319009914994）。辺スコアの式 −α·conn_cost[prev.rid][next.lid] に使う。
- `vocab`: 文字語彙。ID 0 が PAD、1 が UNK、2 が SEP で、3 以降が文字（`chars` の i 番目の文字の ID が 3 + i）。語彙にない文字は UNK（1）にする。`tokens` と `surface_ids` はこの対応で作る。
- `mozc_commit`: 使った Mozc 辞書のコミットハッシュ（`40437a0731f6b358a5478b74f346e8c121c37342`）。呼び出し側は同じコミットの辞書・接続コスト・id.def・segmenter.def を使う。
- `pruning`: 枝刈り設定（学習データのメタの `lattice` ブロック。`max_word_len` 16、`topk_per_span` 32、`unk_max_len` 8、`unk_pos_id` 1851、`unk_char_cost` 32767、`identity_cost` 32767、`unk_span_cost` 16383）。呼び出し側は §5 のラティスをこの設定で作る。
- `dataset`: 学習データの識別（データセット ID、リビジョン `7d9c9ea36347b638a627c1d264da48ebc7eb38aa`、学習に使ったサブセットと件数）。配布とライセンスの判断のときに参照する。
- `normalization`: 正規化表（`configs/normalization.yaml`）の版と sha256。呼び出し側の正規化がこの表と同じであることを確かめるのに使う。
- `identity_nodes`: identity ノード（かな以外の文字を 1 文字ずつそのまま通すノード）の規則と設定（コスト、品詞 ID、is_unk = 1）。呼び出し側はこの規則どおりにノードを足す。
- `unknown_nodes`: 未知語ノード（かなの区間に作るひらがな・カタカナのノード）と辞書ノードの枝刈りの規則と設定。呼び出し側はこの規則どおりにノードを足す。
- `cost_normalization`: コスト正規化の平均と標準偏差、`in_graph: true`、式 (node_cost − mean) / std。グラフ内に焼き込み済みなので参考値であり、呼び出し側は正規化しないで生のコストを渡す。
- `input_limits`: 入力の上限（左文脈 32 文字、読み 64 文字、`max_tokens` 97）と、左文脈の切り方（最後の 32 文字だけを使う）、トークン列の組み立て規則、上限を超えたときの扱い（読みが 64 文字を超えたらエラーで、切り詰めない）。
- `bos_eos`: BOS／EOS の扱い。`Lattice.nodes` の順で BOS が先頭、EOS が末尾。どちらも start = end、表記は空（長さ 0）、lid = rid = 0、コスト 0、unk 0 で渡し、スコアは 0.0 になる。
- `edge_score`: 辺スコアの式 `-alpha * conn_cost[prev.rid][next.lid]`。呼び出し側が計算する（`computed_by: caller`）。接続コストは `mozc_commit` の `connection_single_column.txt` から読む。
- `graphs`: 2 つのグラフのファイル名と、入出力ごとの名前・型・形状（軸は名前付きの文字列か整数）。上のエクスポートの表と同じ内容である。

## 一致検証

実行（2026-12-14、T004）:

```
uv run python -m lattice_scorer.export.check --checkpoint /home/yuta/Documents/fluenz/lattice_scorer/data/runs/m004-2m-causal/checkpoint.pt \
    --onnx-dir data/export/m004-2m-causal --mozc-dir /home/yuta/Documents/fluenz/lattice_scorer/data/mozc \
    --testvectors testvectors --out-dir data/export-check/m004-2m-causal
```

終了コード 0。出力の `check.json` と `check.md` をそのまま `lattice_scorer/reports/m005/check.json` と `lattice_scorer/reports/m005/check.md` にコピーしてコミットした。以下のメタデータと表は `check.md` から写した。

- checkpoint: `data/runs/m004-2m-causal/checkpoint.pt`
- checkpoint_sha256: `f40b558610998b2e0d2bc8af9efb117bbbc638a91d81a528d3d5028e74d37aa3`
- step: `62500`
- direction: `causal`
- alpha: `0.0012388319009914994`
- vocab_size: `8516`
- cand_hidden: `384`
- cost_mean: `7526.238698985087`
- cost_std: `7628.673827492459`
- onnx_dir: `data/export/m004-2m-causal`
- cand_encoder_sha256: `a96b4420ef0c9a5da453b256ccb84b5dc60b00b23fffb47c6c0cc939bdb95e46`
- scorer_sha256: `94067f3ee32b7aa61ece771dd4550df450aadb47b327e7176df9e273d866a374`
- attachment_sha256: `50ecd49e6ee90f0a350e93fe255861f223bb262fbd736ade13d1163dab3ce8ac`
- dim_params: `{"cand_encoder": {"surface_ids": ["N", "S"], "surface_len": ["N"], "cand_vec": ["N", 384]}, "scorer": {"tokens": ["L"], "read_offset": [], "node_start": ["N"], "node_end": ["N"], "cand_vec": ["N", 384], "node_lid": ["N"], "node_rid": ["N"], "node_cost": ["N"], "node_unk": ["N"], "node_score": ["N"]}}`
- export_example: `{"cand_encoder": {"N": 40, "S": 4}, "scorer": {"L": 24, "N": 40}}`
- config: `configs/export-check.yaml`
- config_sha256: `18e45d0663d27d84110b4bc9d09c493ec36e939cfc129352ac04f854edc04df2`
- seed: `20261214`
- testvectors: `testvectors`
- latency_skipped: `no`
- tolerance: `0.0001`
- reference: `pytorch-cpu-fp32`
- torch_version: `2.15.0+cpu`
- onnxruntime_version: `1.32.0`
- intra_op_num_threads: `1`

| graph | case | L | N | S | raw cost | reference | max abs diff | pass |
|---|---|---|---|---|---|---|---|---|
| cand_encoder | n1-s1 | - | 1 | 1 | - | graph-eager | 3.576e-07 | yes |
| cand_encoder | n7-s3 | - | 7 | 3 | - | build_batch | 9.537e-07 | yes |
| cand_encoder | n32-s16 | - | 32 | 16 | - | build_batch | 5.960e-07 | yes |
| cand_encoder | n1002-s8 | - | 1002 | 8 | - | build_batch | 1.907e-06 | yes |
| scorer | n1-one-node | 6 | 1 | 8 | yes | graph-eager | 2.861e-06 | yes |
| scorer | n2-bos-eos | 6 | 2 | 1 | yes | build_batch | 0.000e+00 | yes |
| scorer | l97-max-tokens | 97 | 302 | 16 | yes | build_batch | 1.144e-05 | yes |
| scorer | n1200-dense | 85 | 1202 | 16 | yes | build_batch | 1.717e-05 | yes |
| scorer | no-context | 13 | 32 | 16 | yes | build_batch | 1.144e-05 | yes |
| scorer | small | 8 | 7 | 15 | yes | build_batch | 3.815e-06 | yes |
| chain | n1-one-node | 6 | 1 | 8 | yes | graph-eager | 2.861e-06 | yes |
| chain | n2-bos-eos | 6 | 2 | 1 | yes | build_batch | 0.000e+00 | yes |
| chain | l97-max-tokens | 97 | 302 | 16 | yes | build_batch | 1.144e-05 | yes |
| chain | n1200-dense | 85 | 1202 | 16 | yes | build_batch | 1.717e-05 | yes |
| chain | no-context | 13 | 32 | 16 | yes | build_batch | 7.629e-06 | yes |
| chain | small | 8 | 7 | 15 | yes | build_batch | 3.815e-06 | yes |
| testvector | 01 | 4 | 101 | 3 | yes | testvector | 7.629e-06 | yes |
| testvector | 02 | 5 | 110 | 4 | yes | testvector | 8.583e-06 | yes |
| testvector | 03 | 6 | 221 | 5 | yes | testvector | 5.722e-06 | yes |
| testvector | 04 | 3 | 36 | 2 | yes | testvector | 3.815e-06 | yes |
| testvector | 05 | 10 | 399 | 8 | yes | testvector | 9.537e-06 | yes |
| testvector | 06 | 11 | 332 | 8 | yes | testvector | 9.537e-06 | yes |
| testvector | 07 | 16 | 419 | 8 | yes | testvector | 9.537e-06 | yes |
| testvector | 08 | 17 | 342 | 8 | yes | testvector | 1.144e-05 | yes |
| testvector | 09 | 21 | 346 | 8 | yes | testvector | 1.144e-05 | yes |
| testvector | 10 | 21 | 614 | 8 | yes | testvector | 1.144e-05 | yes |
| testvector | 11 | 24 | 469 | 8 | yes | testvector | 9.537e-06 | yes |
| testvector | 12 | 45 | 409 | 8 | yes | testvector | 1.335e-05 | yes |
| testvector | 13 | 12 | 394 | 8 | yes | testvector | 1.144e-05 | yes |
| testvector | 14 | 16 | 287 | 6 | yes | testvector | 1.335e-05 | yes |
| testvector | 15 | 21 | 455 | 8 | yes | testvector | 1.335e-05 | yes |
| testvector | 16 | 22 | 658 | 8 | yes | testvector | 1.144e-05 | yes |
| testvector | 17 | 23 | 445 | 8 | yes | testvector | 1.335e-05 | yes |
| testvector | 18 | 19 | 879 | 8 | yes | testvector | 1.144e-05 | yes |
| testvector | 19 | 22 | 610 | 8 | yes | testvector | 1.335e-05 | yes |
| testvector | 20 | 24 | 953 | 8 | yes | testvector | 1.526e-05 | yes |

References (the `reference` column of each row):

- `build_batch`: the model's own path, `LatticeScorer.forward(build_batch(...))` / `candidate_vectors` on CPU fp32, which standardizes the raw Mozc costs that the ONNX side receives
- `graph-eager`: the PyTorch graph modules that were exported, run eagerly on CPU fp32; used for the N = 1 case, which has no BOS/EOS and so no `Lattice` for `build_batch`
- `testvector`: the testvector's committed `node_scores` (PyTorch CPU fp32 output of the generating checkpoint)

**Result: pass** — all 36 parity rows within 0.0001.

グラフごとの最大絶対誤差は次のとおり。どれも許容誤差 1e-4 の 1/5 以下である。

- `cand_encoder`: 1.907e-06（n1002-s8）
- `scorer`: 1.717e-05（n1200-dense）
- `chain`（cand_encoder.onnx の出力をそのまま scorer.onnx に入れたもの）: 1.717e-05（n1200-dense）
- `testvector`（各 testvector の `onnx_inputs` を chain に入れ、コミットした `node_scores` と比べたもの）: 1.526e-05（20）

基準は CPU の fp32 の PyTorch で、学習時の bf16 autocast は使っていない（INTENT E10）。ONNX の scorer には Mozc の生のコストを渡し、基準側はモデル自身の経路 `LatticeScorer.forward(build_batch(...))` で、特徴量を作るときにコストを正規化する。したがってこの表は、グラフ内のコスト正規化が学習時の正規化と一致することも確かめている（INTENT E5、N3）。ただし N = 1 の行（`n1-s1`、`n1-one-node`）は BOS／EOS のないノード 1 つだけの入力で、`build_batch` に渡す `Lattice` を作れないため、エクスポートした PyTorch のグラフモジュールをそのまま動かした結果（`graph-eager`）と比べている。合成の組は設定ファイルの乱数シードから作ったラティスで、N = 1、N = 2（BOS と EOS だけ）、L = 97（左文脈 32＋SEP＋読み 64）、N ≥ 1000（1,002 と 1,202）を含む。どの組もエクスポート時の例の形（`export_example`）とは違う。

## レイテンシ

上と同じ実行で測った（`--skip-latency` なし）。表は `check.md` から写した。

| graph | target length | reading length | nodes | L | p50 (ms) | p95 (ms) | warmup | repeats | threads |
|---|---|---|---|---|---|---|---|---|---|
| cand_encoder | 10 | 10 | 444 | 11 | 1.137 | 1.158 | 20 | 200 | 1 |
| cand_encoder | 20 | 20 | 736 | 21 | 1.890 | 1.921 | 20 | 200 | 1 |
| cand_encoder | 40 | 40 | 1655 | 41 | 4.329 | 4.400 | 20 | 200 | 1 |
| scorer | 10 | 10 | 444 | 11 | 3.030 | 3.287 | 20 | 200 | 1 |
| scorer | 20 | 20 | 736 | 21 | 5.143 | 5.419 | 20 | 200 | 1 |
| scorer | 40 | 40 | 1655 | 41 | 10.882 | 11.114 | 20 | 200 | 1 |

onnxruntime の CPU 実行で、スレッドは 1 本（intra-op 1、inter-op 1、逐次実行）。各グラフを別々に測り、ウォームアップ 20 回のあと 200 回の `session.run` だけを計時した（p50／p95 は最近傍順位）。ラティスの構築、入力の組み立て、DP は計時に入っていない。読みは設定ファイル `configs/export-check.yaml` の手書きの読み（10／20／40 文字、左文脈なし）で、Mozc のラティスを作って使った。

`cand_vec` を辞書の項目ごとに事前計算すれば、1 回の変換で動かすのは `scorer.onnx` だけになる（読み 40 文字で p50 10.882 ms）。事前計算しないなら、2 つのグラフの和（読み 40 文字で p50 約 15.2 ms）になる。参考として、M004 の計時用 ONNX（バッチ・マスク付きの 1 グラフ、§10.2 とは入出力が違う）は、M004 の値として読み 40 文字（1,421 ノード）で causal の p50 9.438 ms だった（`lattice_scorer/reports/m004/full.md`）。グラフの形もラティスのノード数も違うので、M005 の値とは直接比べない。

## テストベクタ

実行（2026-12-14、T004）:

```
uv run python -m lattice_scorer.testvectors generate --checkpoint /home/yuta/Documents/fluenz/lattice_scorer/data/runs/m004-2m-causal/checkpoint.pt \
    --mozc-dir /home/yuta/Documents/fluenz/lattice_scorer/data/mozc --out-dir testvectors
uv run python -m lattice_scorer.testvectors check --dir testvectors
```

`generate` は終了コード 0。別の出力先にもう一度作ると、バイト単位で同じファイルになった。`check` は「20/20 testvectors pass」、終了コード 0。`check` は Mozc のデータもチェックポイントも使わず、オフラインで動く。

- ファイル: `lattice_scorer/testvectors/` に `01.json.gz` 〜 `20.json.gz` の 20 ファイル（`NN.json.gz`、NN は 2 桁の `id`）。合計 2,052,181 バイト。中身はインデントなしの JSON（UTF-8、`separators=(",", ":")`、キーの順序固定、整数は整数、float は `repr`）を gzip で圧縮したもの。gzip の時刻は 0 で、ファイル名は入れない。圧縮レベルも固定なので、作り直すと同じバイト列になる（INTENT C1、E6）。仕様書 §10.3 は `testvectors/*.json` と書いているが、違うのは拡張子だけで、中身は同じ JSON である。読むときは gunzip してから UTF-8 の JSON として読む（例: `gunzip -c testvectors/05.json.gz`、Python なら `lattice_scorer.testvectors.read_vector`、Rust なら `flate2` の `GzDecoder` のあと `serde_json`）。
- 各ファイルのキー（この順）:
  - `format`: 形式の版（1）。
  - `id`: 例の番号（1〜20）。
  - `model`: 元のチェックポイントの sha256、ステップ、α。付属ファイルの `checkpoint.sha256` と同じであることを確かめる。
  - `left_context`: 左文脈（手書き、空もある）。
  - `reading`: 正規化した読み。
  - `output`: 手で書いた期待される変換結果。記録用で、採点には使わない。
  - `onnx_inputs`: §10.2 の入力をそのまま JSON の配列にしたもの（`tokens`、`read_offset`、`node_start`、`node_end`、`node_lid`、`node_rid`、`node_cost`、`node_unk`、`surface_ids`、`surface_len`）。文字 ID も入っている。
  - `nodes`: ラティスのノード（`start`、`end`、`surface`、`lid`、`rid`、`cost`、`is_unk`）を `Lattice.nodes` の順に並べたもの。BOS が先頭、EOS が末尾。
  - `node_scores`: 各ノードのスコア。`m004-2m-causal` の PyTorch の CPU fp32 の出力で、BOS／EOS は 0.0。
  - `edges`: ラティスのすべての辺（`from`、`to`、`conn_cost`、`edge_score`、`is_boundary`）を (from, to) の順に並べたもの。`edge_score` は float64 で計算した −α·conn_cost、`is_boundary` は Mozc のセグメンタによる文節境界の判定（INTENT E8）。
  - `viterbi`: 最良の経路（ノードの添字の列）とそのスコア。
  - `nbest`: 経路の N-best の上位 5 件（経路、スコア、表記）。同点は `path_order_key` で順を決める。評価で使う「異なり表記の N-best」ではない（INTENT E7）。
  - `marginals`: `log_z`、ノードの周辺確率、位置ごとの文節の切れ目の確率、先頭文節の候補一覧（(end, surface) の順に並べた `end`、`surface`、`p`）。
- DP の数値（辺スコア、Viterbi、N-best、周辺確率）は CPU の float64 の Python 参照実装 `lattice_scorer/src/lattice_scorer/crf/reference.py` で作った。`check` は JSON の `nodes`、`node_scores`、`edges`（境界判定を含む）だけから DP を再計算し、1e-9 以内で一致することを確かめる（INTENT E9）。
- 文は `configs/testvectors.yaml` に手で書いた 20 文で、データセットからは取っていない（INTENT N1）。読みは 2〜23 文字、ノード数は 36〜953、左文脈のある例（一つは 32 文字を超え、最後の 32 文字だけが使われる）、数字や英字を含む例（identity ノード）、文節が 1 つの例を含む。`check` は各例の (読み, 期待出力) と (読み, N-best の表記) のハッシュを固定評価セットのマニフェスト `evalsets/m002/manifest.tsv` と照合し、一致がないことを確かめる。
- 参考: 20 例中 17 例で、`nbest` の 1 位の表記が手書きの期待出力と一致した。一致しなかったのは 10（「机の上においてあります」）、15（「午後から雪がフルらしい」）、17（「ダンボールをたくさん集めた」）である。例が少なく手で選んだ文なので、精度の指標ではない。

## sweet-ime 側の組み込み手順

Rust 側で、ラティスの構築と DP を再現し、テンソルからノードスコアへの変換だけを ONNX に任せる（仕様書 §10.1）。手順は次のとおり。ここに書いた手順は Python 側での確認までで、sweet-ime 側での一致は未確認である。

1. 付属ファイル `attachment.json` を読み、`checkpoint.sha256` が使う ONNX と testvectors（`model.checkpoint_sha256`）と同じことを確かめる。`mozc_commit` と同じコミットの Mozc 辞書（`dictionary00.txt`〜`dictionary09.txt`）、`connection_single_column.txt`、`id.def`、`segmenter.def` を用意する。
2. 入力を `normalization`（`configs/normalization.yaml`）の表で正規化して読みを作る。読みが 64 文字（`input_limits.max_reading_len`）を超えたらエラーにする（切り詰めない）。
3. 仕様書 §5 どおりにラティスを作る。辞書ノードは各開始位置から長さ `max_word_len`（16）まで、区間ごとにコストの低い `topk_per_span`（32）件だけ残す。かな以外の位置には `identity_nodes` の規則で 1 文字の identity ノードを、かなの区間には `unknown_nodes` の規則で未知語ノードを足す（設定値は `pruning`）。ノードは `Lattice.nodes` の順（BOS が先頭、EOS が末尾）に並べる。この順はスコアには影響しないが、N-best の同点の順（`path_order_key` の最後の要素が添字）を testvectors と合わせるのに要る。
4. `tokens` を組み立てる。左文脈は最後の 32 文字（`ctx_max_len`）だけを使い（短ければ全部、空でもよい）、その文字 ID の後に SEP（2）、その後に読みの文字 ID を並べる。語彙にない文字は UNK（1）。`read_offset` = len(tokens) − len(読み) で、読みの先頭のトークン位置（SEP の次）。L = len(tokens) は 97 以下になる。
5. ノードの配列を `Lattice.nodes` の順に作る。`node_start`／`node_end` は読みの中の位置、`node_lid`／`node_rid` は Mozc の品詞 ID、`node_cost` は Mozc の生のコスト（float32、正規化しない。正規化はグラフ内で行う）、`node_unk` は未知語・identity ノードで 1、それ以外で 0。BOS／EOS も start = end、表記は空、lid = rid = 0、コスト 0、unk 0 として配列に含める。
6. `cand_encoder.onnx` に `surface_ids`（[N, S]、表記の文字 ID、S は最長の表記の長さ、余りは PAD 0）と `surface_len`（[N]、BOS／EOS は 0）を入れて `cand_vec`（[N, 384]）を得る。辞書の項目ごとに事前計算した `cand_vec` を使ってもよい。
7. `scorer.onnx` に `tokens`、`read_offset`、`node_start`、`node_end`、`cand_vec`、`node_lid`、`node_rid`、`node_cost`、`node_unk` を入れて `node_score`（[N]）を得る。BOS／EOS の行は 0 になる。
8. 辺スコアは呼び出し側で計算する。ノード a から、a の終わりの位置で始まるすべてのノード b へ辺があり、そのスコアは −α·conn_cost[a.rid][b.lid]（`-alpha * conn_cost[prev.rid][next.lid]`、α は `alpha`、接続コストは `connection_single_column.txt`）。testvectors と同じ値にするには float64 で計算する。
9. 経路のスコアはノードスコアと辺スコアの和である。DP は `lattice_scorer/src/lattice_scorer/crf/reference.py` と同じように組む。Viterbi、経路の N-best（スコアの降順、同点は `path_order_key` の順）、対数空間の forward／backward による周辺確率（`log_z`、ノードの周辺確率、位置ごとの切れ目の確率、先頭文節の候補一覧）。文節の境界はセグメンタの規則で決める。`segmenter.def` の規則を、左ノードの rid の品詞と右ノードの lid の品詞に上から当てはめ、最初に合った規則の結果を使う。合う規則がなければ境界、BOS／EOS（ID 0）は常に境界とする（`lattice_scorer/src/lattice_scorer/segmenter.py`）。
10. `lattice_scorer/testvectors/` で確かめる。各ファイルの `onnx_inputs` を ONNX に入れた出力が `node_scores` と 1e-4 以内で一致すること（M005 の Python 側では最大 1.526e-05）。JSON の `node_scores` と `edges` の `edge_score`・`is_boundary` を自前の DP に入れた結果が、`viterbi`、`nbest`、`marginals` と 1e-9 以内で一致すること。自前のラティスが `nodes` と `edges` に一致するかも、同じファイルで比べられる（§10.4 の 1 つ目の未決事項）。

## 次の判断点

1. sweet-ime 側のラティス構築が §5 と一致するか（仕様書 §10.4、未決）。sweet-ime 側での一致は未確認で、ベンチのときに詰める。推奨: まず sweet-ime のラティスを 20 例の testvectors の `nodes`・`edges` と比べる。食い違ったときは、モデルが §5 のラティス（`pruning` の設定、identity・未知語ノードの規則）で学習されているので、sweet-ime 側を §5 に寄せる案を先に検討する。代案: Python 側を sweet-ime に寄せ、学習データと評価セットを作り直す（再学習が要る）。
2. sweet-ime の score（現在の切り離し判断）と、このモデルの周辺確率の比べ方（仕様書 §10.4、未決）。推奨: ベンチのときに、M004 の sweet-ime 用 JSONL（固定評価セット）で、先頭文節の確率（`marginals.first_segment`）に閾値 θ を当てた切り離しと、sweet-ime の score による切り離しを、同じ行で切り離し率と誤り率の組として並べる。
3. 学習済みモデルの配布とデータセットのライセンス（チャーター範囲外の NEEDS-USER）。ONNX とチェックポイントはコミットしておらず、配布もしていない。`attachment.json` の `dataset` に学習データの ID・リビジョン・サブセットを書いてある。配布するときに、zenz-v2.5-dataset と各サブセットのライセンス表記を確かめて判断する。どちらがよいかを決める証拠はこのプログラムでは集めていないので、推奨はない。
4. 辞書全体の `cand_vec` の事前計算と配布（§10.2 の任意項目、M005 の範囲外）。読み 40 文字で `cand_encoder.onnx` は p50 4.329 ms、`scorer.onnx` は p50 10.882 ms だった。推奨: ベンチでレイテンシが問題になったときに、事前計算した表と打鍵ごとの実行を比べて決める。
5. 切り離し閾値 θ の初期値（M004 判断点 1 の持ち越し）。M004 では causal（200 万文）の全体で、θ = 0.95 のとき 66.84% の行を切り離し、誤りは 1.17% だった。推奨: M004 の推奨どおり、sweet-ime 側の初期値を θ = 0.95 にする。
6. 方向と h_last（M004 判断点 2・3 の持ち越し）。M005 は causal で h_last なしのモデルだけを書き出した。h_last 付きのチェックポイントは `export.py` が終了コード 2 で拒む。推奨: h_last は既定の無効のまま残し、エクスポートの構成に入れない（M004 で top-1 −0.06 ポイント、レイテンシ +17%）。bidirectional のエクスポートも、打鍵ごとの差分計算を考えて今は行わない。
7. 全件規模の学習と時間貸し GPU（M004 判断点 4 の持ち越し）。推奨: M004 のとおり、今は進まない。先に RX 9070 で、データ以外の要因（ステップ数、モデルの大きさ）を 1 つずつ変える小さな実験をする。
8. 英字フィルタ `latin_read_as_kana`（M004 判断点 5 の持ち越し）。推奨: M004 のとおり、評価セットと M002〜M004 の比較を保つためにフィルタは変えない。英字を出す変換を扱う段階で、フィルタをラティスの後に移す案を検討する。
9. 区切りの指標の分け方（M004 判断点 6 の持ち越し）。推奨: M004 のとおり、区切りの正解の定義は変えずに、分け方が 1 通りかどうかと shifted_boundary の行で分ける集計を、評価器の出力に足す。
10. 左文脈の使い方（M004 判断点 7 の持ち越し）。causal 系のモデルは左文脈を空にしても top-1 が変わらなかった（M004）。M005 の入力仕様（左文脈 32 文字）はそのままにした。推奨: 左文脈を効かせる工夫は、後のマイルストーンの判断点として残す。
11. 直接比較（M004 判断点 8 の持ち越し）。Mozc の変換エンジン本体とも zenz とも直接比較していない。推奨: zenz とのベンチは sweet-ime 側で JSONL を使って行い、評価セットがラティスで被覆できる行だけ（被覆率 62.00%）であることによる偏りを結果と一緒に書く。
