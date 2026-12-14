# Intent — fluenz M005 onnx-export

Lane: milestone

Review panel: off

Finding skeptics: off

Surfaces: export.py CLI, 出力される ONNX と付属ファイル, testvectors JSON

## Summary

M004 で学習した causal モデル（`m004-2m-causal`、h_last なし）を、仕様書 §10.2 の 2 グラフ `cand_encoder.onnx` と `scorer.onnx` に分けて書き出す。入出力名と形状は §10.2 どおりで、動的軸は L と N にする。あわせて付属ファイルを書き出す：α、文字語彙、Mozc コミットハッシュ、枝刈り設定、データセットリビジョン、正規化と identity ノードの規則、入力の上限と左文脈の切り方。Python 参照実装から約 20 例の testvectors を作り、onnxruntime の CPU 出力が PyTorch と許容誤差 1e-4 で一致することを示す（仕様書 §12 M5）。sweet-ime への組み込みはしない。インターフェースと検証材料をそろえるところまでで、プログラムの最終報告を兼ねる。出典: `.project/ROADMAP.md` M005、`.project/CHARTER.md`、`lattice_scorer_spec.md` §10、M004 報告 `lattice_scorer/reports/M004-full-training.md`（判断点 2・3）、`.project/research/evidence-codebase.md`。

## Problem

sweet-ime（Rust）からモデルを使うには、テンソルからノードスコアへの変換だけを ONNX で受け取り、ラティス構築と DP を呼び出し側で再現する必要がある（仕様書 §10.1）。しかし今のリポジトリには次がない。

- `export.py`
- 仕様どおりの形の ONNX
- 付属ファイル
- testvectors

M004 の計時用 ONNX は、入出力が §10.2 と違う：バッチとマスクがあり、スパンの位置は絶対位置で、候補ベクトルに lid／rid／cost／unk を含む（evidence-codebase.md）。

モデルはコストを学習データの平均と標準偏差で正規化して使う。これを呼び出し側が知らずに生のコストを渡すと、すべての一致テストが通ったままスコアだけが黙って狂う（evidence-codebase.md）。

## Users

- プロジェクトオーナー（1 名、ML・IME 開発に精通）。
- sweet-ime 側の実装者（同一人物）。付属ファイルと testvectors だけを見て、Rust 側のラティス入力と DP を組めることが要件になる。

## Success criteria

1. `export.py` CLI に `m004-2m-causal` のチェックポイントと出力先を渡して実行すると、`cand_encoder.onnx` と `scorer.onnx` が git-ignore された出力先に書き出される。
   - 入出力名、要素型、形状は仕様書 §10.2 どおりにする。
     - `cand_encoder.onnx`：表記の文字 ID（パディング済み）と長さから、候補ベクトルを出す。
     - `scorer.onnx`：`tokens`、`read_offset`、`node_start`、`node_end`、`cand_vec`、`node_lid`、`node_rid`、`node_cost`、`node_unk` から `node_score` を出す。
   - 保存したモデルの入出力の `dim_param` に、名前付きの動的軸 L と N がある。
   - `node_cost` には Mozc の生のコストを渡し、正規化はグラフ内で行う。
   - 不正な入力ではエラーを出して終了コード 2 で終わる。対象は、存在しないチェックポイント、h_last 付きのチェックポイント、上書きできない出力先。
2. 同じ出力先に付属ファイル（JSON）が書き出される。中身は次のとおり。
   - 学習済みの α、文字語彙（ID 対応表）、Mozc コミットハッシュ。
   - 枝刈り設定（`max_word_len`、`topk_per_span`、unk／identity の設定）、データセットリビジョンと学習サブセット。
   - 正規化表の版、identity ノードの規則。
   - コスト正規化の平均と標準偏差（参考値。グラフ内に焼き込み済み）。
   - 入力の上限（左文脈 32 文字、読み 64 文字、L ≤ 97）と、トークン列の組み立て規則。
   - BOS／EOS の扱い、辺スコアの式（−α·接続コスト、呼び出し側で計算）。
   - モデル設定とチェックポイントの識別子（ステップ、ハッシュ）。
3. 検証コマンドを実行すると、onnxruntime（CPU）と PyTorch（CPU、fp32）の出力の最大絶対誤差が表で出る。
   - 対象は `m004-2m-causal` で、エクスポート時の例とは違う複数の (L, N) で測る。少なくとも N = 1、N = 2、L = 97、N ≥ 1000 を含める。
   - 両グラフとも、すべての組で 1e-4 以内に収まる。
   - 結果は、コミットした成果物（JSON と表）で確かめられる。
4. コミットした `lattice_scorer/testvectors/*.json.gz` に約 20 例がある。各ファイルはインデントなしの JSON を gzip で圧縮したもの（C1）。
   - 各例には、入力ラティス、ノードスコア、辺スコア、Viterbi 経路、N-best、周辺確率がある。
   - `uv run pytest` は Mozc データや学習済みチェックポイントがなくても動く。各例の DP の結果が、Python 参照実装を JSON の入力に当てた結果と一致することを確かめる。
   - 各例のノードスコアは、`m004-2m-causal` の PyTorch 出力から作る。
5. M005 報告（プログラムの最終報告を兼ねる）がある。中身は次のとおり。
   - 結果の要約、一致検証の表、付属ファイルの説明。
   - sweet-ime 側の組み込み手順（入力の組み立て方、DP の再現方法）。
   - 次の判断点：§10.4 の未決事項、モデル配布とライセンス、M004 報告から持ち越した判断点。
   - 両グラフの onnxruntime CPU 単スレッドでの p50／p95 レイテンシ（読み長 10／20／40）。

## Edge coverage

| Edge | Criterion | Category | Disposition | Detail |
|------|-----------|----------|-------------|--------|
| E1 | SC1 | boundary | held-out | 動的軸は保存した ONNX の `dim_param` を読んで確かめる。`L`、`N`（`cand_encoder.onnx` は `N` と表記の長さ）が名前付きの記号で、`s0` などの自動名や固定値に焼き込まれていない |
| E2 | SC3 | boundary | held-out | N = 1（BOS／EOS のみ、またはノード 1 つ）、N = 2、L = 97（左文脈 32＋SEP＋読み 64）、N ≥ 1000 で、onnxruntime が実行でき、PyTorch と 1e-4 以内で一致する |
| E3 | SC2 | boundary | held-out | L が 97 を超える入力は ONNX の範囲外とし、付属ファイルに上限を書く。Python 側の参照入力の組み立てで、上限を超えたら左文脈を最後の 32 文字に切る。読みが 64 文字を超える入力はエラーにする（M004 までと同じ規則） |
| E4 | SC1 | adjacency | held-out | BOS／EOS（start = end）のノードも `node_start`／`node_end` に含めて渡し、グラフ内でスコアを 0 にする。ノードの順序は `Lattice.nodes` の順（BOS が先頭、EOS が末尾） |
| E5 | SC1 | precision | held-out | `node_cost` は Mozc の生のコストを受け取り、グラフ内で (cost − mean) / std に正規化する。生のコストを渡した ONNX の出力が、PyTorch の `build_batch` 経由の出力と 1e-4 以内で一致する |
| E6 | SC4 | encoding | held-out | testvectors の文字は UTF-8 の JSON 文字列で書き、文字 ID も併記する。キーの順序と数値の書式（float は JSON の数値、整数は整数）は固定する。インデントなしで書き、gzip の時刻とファイル名を固定して圧縮するので、作り直すと `.json.gz` がバイト単位で同じになる（C1） |
| E7 | SC4 | ordering | held-out | N-best は経路の N-best（`reference.nbest`、上位 5、同点は `path_order_key` で決める）。評価で使う異なり表記の N-best ではない |
| E8 | SC4 | empty | held-out | 周辺確率と文節化に使う境界判定（Mozc セグメンタの結果）は、各例の JSON に埋め込む。テストは `data/mozc` がなくても動き、スキップしない |
| E9 | SC4 | precision | held-out | testvectors の数値（ノードスコア、辺スコア、Viterbi のスコア、周辺確率）は CPU の float64 参照実装で作る。テストでの比較は 1e-9 以内（DP の再計算）で行う |
| E10 | SC3 | precision | held-out | 一致の基準は CPU の fp32 の PyTorch。学習時の bf16 autocast は推論に使わない。ONNX も fp32 |
| E11 | SC1 | empty | held-out | 存在しないチェックポイント、h_last 付きのチェックポイント（このエクスポートの範囲外）、上書きできない出力先では、エラーを出して終了コード 2 で終わり、壊れたファイルを残さない |
| E12 | SC5 | none | dismissed | 人が読む要約報告で、数値は各 CLI の出力とコミットした成果物から写す |

## Prohibitions

| Prohibition | Criterion | Must not | Disposition | Detail |
|-------------|-----------|----------|-------------|--------|
| N1 | SC4 | testvectors にデータセットの本文（zenz-v2.5-dataset の文）を含める | criterion SC4 | testvectors の左文脈と読みは手書きの文で作る。データセットから取らない。`git ls-files lattice_scorer/testvectors` の各ファイルを評価セットのハッシュと照合し、一致がないことを確かめる |
| N2 | SC1 | 学習済みの重み（ONNX、チェックポイント）をリポジトリにコミットする | criterion SC1 | 出力先は git-ignore された `lattice_scorer/data/` の下。HEAD の `git ls-files lattice_scorer` に `.onnx`／`.pt` がなければ不在とする |
| N5 | SC2 | 付属ファイルの値（α、語彙、コストの平均と標準偏差など）が、同じ出力先のグラフの元になったチェックポイントと食い違う | criterion SC2 | 付属ファイルにチェックポイントのハッシュとステップを書く。エクスポートの終わりに、付属ファイルの α・語彙・コストの統計を、読み込んだチェックポイントと突き合わせる |
| N3 | SC3 | 一致検証を、正規化済みのコストを入れた経路や、エクスポート時と同じ入力の形だけで済ませて、通ったように見せる | judgment | SC3 の表に、生のコストを入れた組と、エクスポート時と違う形の組があることを確かめる |
| N4 | SC5 | 直接比較していないのに「Mozc と同等」「zenz より上」と書く。sweet-ime での一致が確認済みであるように書く | judgment | §10.4 は未決で、sweet-ime 側の一致はベンチのときに詰める。そのことを報告に書く |

## Scope: in

- **`export.py` CLI**
  - `--checkpoint` と出力先を受け取り、§10.2 の 2 グラフを `torch.onnx.export(dynamo=True)` で書き出す。
  - 動的軸は `Dim` で宣言し、保存後に名前を確かめる。
  - 既存のモジュールとパラメータから組み、再学習はしない。
  - `CandidateEncoder` を分ける。`cand_vec` は表記の部分（D = 384）だけにする。lid／rid の埋め込み、cost、unk の結合は `scorer.onnx` 側に移す（evidence-codebase.md）。
  - コストの正規化と、BOS／EOS のスコアを 0 にする処理はグラフ内で行う。
- **付属ファイル（JSON）**：チェックポイント、学習データのメタ（コミット済みの `reports/m004/trainset-2m-meta.json`）、設定から組み立てる（SC2）。
- **一致検証コマンド**
  - onnxruntime の CPU と PyTorch の CPU fp32 を、複数の (L, N) で比べる（SC3、E2）。
  - 結果の JSON と表をコミットする。
- **testvectors**
  - 手書きの文で約 20 例を作る。読みの長さ、左文脈の有無、unk／identity ノードを含む例、文節が 1 つの例を散らす。
  - ノードスコアは `m004-2m-causal` から作る。辺スコア、Viterbi、経路の N-best、周辺確率、境界判定は Python 参照実装から作る。
  - 生成コマンドと、オフラインの一致テストをそろえる。
- **レイテンシ**：両グラフの onnxruntime CPU 単スレッドで、読み長 10／20／40 の p50／p95 を測る（M004 の計時の仕組みを再利用する）。
- **M005 報告**（プログラム最終報告）。
- **DOCS-AUDIT**：#1・#8・#19（`export.py`、`testvectors/`、ONNX、付属ファイル、1e-4 一致）。

## Scope: out (vetoes)

- sweet-ime への組み込み。インターフェースの定義までにとどめる — チャーター veto。
- sweet-ime 側のラティス構築との一致方法と、score と周辺確率の比較方法（仕様書 §10.4） — チャーター範囲外の NEEDS-USER。ベンチのときに詰める。
- 学習済みモデルの配布とデータセットライセンスの扱い — チャーター範囲外の NEEDS-USER。配布のときに判断する。ONNX とチェックポイントはコミットしない（N2）。
- 辞書全体の候補ベクトルの事前計算と、その配布 — §10.2 の任意項目。今回は `cand_encoder.onnx` のグラフまで。
- bidirectional と h_last のモデルのエクスポート — M004 判断点 2・3。
- 再学習、モデル構造の変更、全件規模の学習 — M004 判断点 4。
- 打鍵ごとの差分計算、KV キャッシュ、LLM 蒸留、Lattice Transformer 系の変種、辺をニューラルで採点すること — チャーター veto、仕様書 v0。
- ホストの NixOS 設定の変更。
- M004 の計時用 ONNX と `eval.py` の既存モード（neural-free、compare、full）の出力、M001〜M004 の報告とそのテスト、固定評価セットは変えない。

## Constraints

- チャーター Constraints をすべて継承する。主なものは次のとおり。
  - Python 3.11+（開発は 3.12）、uv、PyTorch、onnxruntime。
  - `lattice_scorer/` に置く。Mozc は固定コミットをダウンロードし、同梱しない。
  - インターフェースとエクスポート形式は仕様書 §10 に従う。
- エクスポートと一致検証は CPU extra（`uv sync --extra cpu`）で行う。ROCm ビルドでは注意機構の実装の選び方が変わるため（evidence-codebase.md）。
- 学習済みのチェックポイントと Mozc データは、主チェックアウトの git-ignore された `lattice_scorer/data/` にだけある。
  - 実モデルを使う手順（エクスポート、一致検証、testvectors の生成）は、`--checkpoint` などで絶対パスを受け取り、M004 の T008 と同じくコミットした成果物で結果を残す。
  - タスクの Verify とプロジェクトの Verify は、チェックポイントがなくても動く範囲（小さな乱数重みのモデル、コミットした JSON）で組む。
- NixOS では、Verify とプロジェクトコマンドをリポジトリ直下から `nix develop -c` を前置して実行する。
- 評価セットの本文、データセットの本文、Mozc のファイル、チェックポイント、ONNX はコミットしない。
- リポジトリ：GitHub `YuSabo90002/fluenz`（public）、default branch `main`、作業ブランチ `gsd-path/M005`、統合方式 direct。

## Current state (brownfield only)

- **What exists**：M001〜M004 で出荷済みの `lattice_scorer/`。
  - モデル：`LatticeScorer` = 共有文字埋め込み＋`ReadingEncoder`（Transformer）＋`CandidateEncoder`＋`node_mlp`＋学習される α。
  - 学習済みチェックポイントは M004 の 4 本。`m004-2m-causal` は 15,233,154 パラメタ、語彙 8,516、α 0.0012388、コスト平均 7526.24、標準偏差 7628.67。fp32 で保存されている。
  - Python 参照実装の DP：float64 の `viterbi`、`nbest`、`marginals`。周辺確率には Mozc セグメンタが要る。
  - M004 の計時用 ONNX（`evaluation/latency.py`）がある。入出力は §10.2 と違う。
  - `onnx`／`onnxscript` は既定の依存グループに入っている。
  - `export.py` と `testvectors/` はない。
  - inspect のプローブで、§10.2 の形に分けた 2 グラフを実チェックポイントから書き出せた。onnxruntime と PyTorch の誤差は 9.5e-6 以下で、動的な L と N も保たれていた。
  - テストはオフラインで 438 件成功、15 件スキップ。
- **Must not break**：
  - M001 の被覆率 CLI。
  - M002〜M004 の `eval.py` の各モードと計時用 ONNX の出力。
  - M001〜M004 の報告テストと成果物テスト。
  - 固定評価セット。
  - `uv sync --extra cpu` での既存テスト。
  - GSD Path の導入ファイル（`.claude/`、`.gsd-path/`、`AGENTS.md`、`WORKFLOW.md`）は変更しない。
- **Doc-vs-code rulings**：
  - #1・#8 → fix-code（既存の判定、プログラムの範囲）。M005 で行う。
  - #19（仕様書 §12 M5「ONNX、付属ファイル、テストベクタ。onnxruntime での出力が PyTorch と一致すること（許容誤差 1e-4）」が未実装）→ fix-code、M005。
  - #15・#16・#17 → accept-drift（既存の判定）。
  - #18（M004 報告の 200 万文シャードのサイズ 23,038,154,470 バイトと「空き約 1.5 TiB」が、コミットした成果物にない）→ accept-drift。ユーザー回答「そのまま受け入れる (推奨)」。
- **Ground truth**：`.project/research/evidence-codebase.md`、`.project/research/DOCS-AUDIT.md`

## Risks

- `scorer.onnx` で、動的な N が固定値に焼き込まれる（ROADMAP M005）。inspect のプローブでは起きなかったが、`dim_param` の確認で検出する（E1）。
- bf16 学習の重みで 1e-4 の一致が崩れる（ROADMAP M005）。重みは fp32 で保存され、推論も fp32 なので、文言どおりのリスクは当てはまらない（evidence-codebase.md）。基準は CPU fp32（E10）。
- `CandidateEncoder` を分ける境界を誤る。lid／rid／cost／unk を二重に入れるか、入れ忘れる（evidence-codebase.md）。
- 周辺確率の先頭文節の表が、長い読みで大きくなる。testvectors の読みの長さを選ぶときに考える（evidence-codebase.md）。

## Open questions

- None

## User rulings (M005 define)

- チェックポイント：「2m-causal (推奨)」
- コストの正規化：「グラフ内で行う (推奨)」
- 置き場所：「ONNX はコミットしない (推奨)」（ONNX と付属ファイルは git-ignore された data/、testvectors JSON だけをコミットする）
- DOCS-AUDIT #18：「そのまま受け入れる (推奨)」
- INTENT 確認（BOS／EOS の扱い、経路の N-best、境界判定の埋め込み、手書きの testvectors、L の上限、h_last 付きのチェックポイントを拒否、レイテンシの報告、#19 → fix-code）：「承認 (推奨)」

## Corrections

- C1 2026-12-14: testvectors の容量（実モデルでインデント付き JSON 20 件が合計 42.7 MB）についての質問に、ユーザー回答「gzip 圧縮する (推奨)」。SC4 と E6 を、インデントなしの JSON を gzip で圧縮した `testvectors/*.json.gz`（合計約 2 MB、中身は同じ）に改めた。仕様書 §10.3 の「testvectors/*.json」からは拡張子だけが変わる。
