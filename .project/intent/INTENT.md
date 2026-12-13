# Intent — fluenz M002 neural-free-baseline

Lane: milestone

Review panel: off

Finding skeptics: off

Surfaces: eval.py CLI とベースライン評価レポート

## Summary

ニューラルなしモード（Mozc のノードコストと接続コストだけ）で、ラティス CRF の forward、Viterbi、N-best、周辺確率、簡易セグメンタ、評価を一通り動かす。学習と重ならない約 5,000 文の固定評価セットに対して、eval.py から Mozc 相当のベースライン結果を出す（仕様書 §12 M2）。M003 のニューラルモデルが超えるべき基準値と、その比較に使う評価セットをここで固定する。出典: `.project/ROADMAP.md` M002、`.project/CHARTER.md`、`lattice_scorer_spec.md` §7.4〜§9、M001 報告 `lattice_scorer/reports/M001-coverage.md`。

## Problem

M001 でラティスと正解経路は作れるようになったが、経路を採点して選ぶ仕組み（CRF、Viterbi、N-best、周辺確率）と、結果を測る評価器がない。M003 の進行ゲート（ニューラルモデルがニューラルなしベースラインを top-1 で上回る）には、変わらない評価セットと、同じ評価器で測ったベースライン値が先に必要になる。評価セットの定義（学習との分離、途中入力の切り方、複数正解のどれを基準にするか）は、あとから変えると M003 との比較が無効になる。

## Users

プロジェクトオーナー（1名、ML・IME 開発に精通）。M003 以降の比較の基準として、ベースライン値と評価セットを使う。

## Success criteria

1. `uv run pytest` が通り、forward の分配関数・Viterbi 経路・N-best・ノード周辺確率・切れ目確率が、手作りの小さなラティスで全経路を総当たりした結果と一致する。(batch, 終了位置) 単位でバッチ化した torch の forward は Python 参照実装と一致し、その計時結果がマイルストーン報告に載る。
2. eval.py CLI をニューラルなしモードで固定評価セットに対して実行すると、文正解率 top-1／top-N、CER、区切り F1、被覆率が、サブセット別かつ途中入力／完全入力別に出力される。
3. 固定評価セットは、行を特定するマニフェスト（サブセット、行番号、内容ハッシュ、完全入力か途中入力かと切り位置）としてコミットされ、本文は固定リビジョンから同じ内容に再生成される。検査コマンドは、全評価行が内容ハッシュによる評価用の分割に属し、学習用の分割関数が評価行をすべて除外することを確かめ、重なり 0 件を報告する。評価セットの本文はリポジトリに含まれない（判定範囲: HEAD の `git ls-files` とコミットされたマニフェストの列、確認: マニフェストに `input`・`output`・`left_context` の列がなく、`git ls-files` に評価セット本文のファイルがない、不在の結果: どちらも該当なし）。
4. ベースライン結果に Mozc コミット、データセットリビジョン、設定（β・α を含む）が記録され、M002 の結果要約と次の判断点（Mozc 相当の精度か）の報告がある。

## Edge coverage

| Edge | Criterion | Category | Disposition | Detail |
|------|-----------|----------|-------------|--------|
| E1 | SC1 | empty | held-out | 空の読みのラティス（BOS→EOS の 1 経路）で、分配関数はその 1 経路のスコア、Viterbi はその経路、N-best は 1 件、周辺確率は BOS・EOS が 1、切れ目確率は空。1 文字の読みでも総当たりと一致する |
| E2 | SC1 | ordering | held-out | スコアが同じ経路は、ノードの (start, end, 表記, lid, rid) を順に比べた辞書順で先のものを上位にする。Viterbi と N-best は同じ入力で毎回同じ順序を返す |
| E3 | SC1 | precision | held-out | fp32 のバッチ化 forward と float64 の総当たりの差は、分配関数の対数で相対 1e-5 以内。到達できない位置は -inf でマスクし、NaN を出さない |
| E4 | SC1 | boundary | held-out | N が経路数より大きいときは全経路を返し、重複を含めない。N=1 の N-best は Viterbi と同じ経路になる |
| E5 | SC2 | adjacency | held-out | top-N は表記の文字列で重複を除いた上位 N 件で判定する（記者 と 記＋者 は同じ表記なので 1 件）。N は設定値で既定 10 |
| E6 | SC2 | encoding | held-out | 文正解は予測表記と正解の `output` の完全一致（元の文字のまま、正規化しない）。CER は Unicode コードポイント単位のレーベンシュタイン距離の総和を正解の文字数の総和で割る |
| E7 | SC2 | boundary | held-out | 区切り F1 の境界は正規化後の読みの位置で数え、先頭と末尾は含めない。正解の境界は、正解経路のうちニューラルなしスコアが最も高い経路（同点は E2 の順）にセグメンタを適用して決める。集計はマイクロ平均。予測・正解とも境界がない文は、適合率・再現率の分母に足さない |
| E8 | SC2 | empty | held-out | 件数 0 の集計セル（例: あるサブセットの途中入力が 0 件）でも異常終了せず、件数 0 と各指標を n/a として出力する |
| E9 | SC2 | boundary | held-out | 途中入力サンプルは、E7 と同じ正解経路のノード境界（先頭と末尾を除く）のうち、シード付きで選んだ 1 か所で読みを切り、出力も `state_edges` が示す対応位置で切る。切れる境界がない文は完全入力のまま扱う |
| E10 | SC3 | idempotency | criterion SC3 | 同じ設定とシードで評価セットを作り直すと、マニフェストも再生成した本文もバイト単位で同じになる（SC3 の「同じ内容に再生成」） |
| E11 | SC3 | adjacency | criterion SC3 | 内容が同じ行（正規化後の読みと `output` が同じ）は、行番号が違っても内容ハッシュが同じなので必ず同じ分割に入る。検査コマンドが重なり 0 件を報告する（SC3） |
| E12 | SC4 | none | dismissed | 人が読む要約報告で、データ形状を持たない。数値は eval.py の出力をそのまま写す |

## Prohibitions

| Prohibition | Criterion | Must not | Disposition | Detail |
|-------------|-----------|----------|-------------|--------|
| N1 | SC1 | none | dismissed | 手作りラティスの単体テストで、人や第三者のデータに触れない |
| N2 | SC2 | 予測（Viterbi・N-best・周辺確率）の計算に、正解経路や正解表記の情報を使う | judgment | 予測は全ノードのラティスとニューラルなしスコアだけから計算する。正解の情報は採点と区切り F1 の正解側にだけ使う |
| N3 | SC3 | データセットの本文（CC BY-SA 4.0／ODC-BY の文）を、出典・ライセンス表示なしに公開リポジトリへコミットする | criterion SC3 | SC3 の不在条件（マニフェストの列と git ls-files の検査）で確認する。本文は git-ignore された `lattice_scorer/data/` に再生成する |
| N4 | SC4 | Mozc 本体と直接比べていないのに「Mozc と同等」と断定する | judgment | 報告では、Mozc の変換エンジンとは直接比較していないこと、何と比べて「Mozc 相当」と判断したか（数値と根拠）を書く |

## Scope: in

- ニューラルなしモードの経路スコア: `node_score = -β * mozc_cost`、`edge_score = -α * conn_cost[prev.rid][next.lid]`。β と α は共通の 1 値として設定で持ち、その値は評価セットと重ならない小さな開発用セット（学習用の分割から取る）で、正解経路の対数尤度が最大になるように 1 次元の格子探索で当てはめ、設定と報告に記録する。
- ラティス CRF の forward: 対数空間、(batch, 終了位置) 単位のバッチ化、-inf マスク、fp32、torch（CPU）。分子は `GoldDag.state_edges`（ノードと出力位置の組の状態グラフ）の上で計算し、`state_edges` を正式なインターフェースとして扱う（SYNTHESIS Settled: CRF loss、M001 報告 次の判断点 4）。
- Python 参照実装の viterbi・nbest・marginals（ノード周辺確率、位置ごとの切れ目確率、先頭文節候補の一覧）。
- segmenter.def を直接適用する簡易セグメンタ。id.def の POS で先勝ち規則、BOS/EOS は常に境界、既定は true、special_pos.def は再現しない。規則は空白の連続で区切り、`(a|b)` の選択と、7 欄より短いパターンの前方一致に対応する（evidence-codebase.md）。全 101 規則がパースでき、規則が黙って既定に落ちないことをテストする。出典と Mozc との差分はコードコメントに残す。
- 評価セットの作成と固定: 正規化後の読みと `output` の内容ハッシュで評価用と学習用に分割する関数、両サブセットから M001 と同じフィルタを通って正解経路がある行を 2,500 文ずつ（計約 5,000 文）、それぞれの半数をシード付きで途中入力にする。マニフェストをコミットし、本文は git-ignore された場所に再生成する。重なりの検査コマンドも作る。
- M001 の `classify_row` を、フィルタ・ラティス・正解 DAG を返す再利用できる処理に整理する。被覆率 CLI の出力は変えない。
- eval.py の中核指標: 文正解率 top-1／top-N、CER、区切り F1、被覆率（評価セットを作るときに抽出した行のうち正解経路があった割合）を、サブセット別かつ途中入力／完全入力別に出す。設定は `configs/*.yaml`。
- forward・Viterbi・N-best・周辺確率・切れ目確率を手作りラティスの全経路総当たりと照合するテスト。バッチ化 forward の計時確認。
- マイルストーン報告。
- DOCS-AUDIT 5・6・7 の該当分（CRF 損失、viterbi・nbest・marginals、eval.py の中核指標）。

## Scope: out (vetoes)

- ニューラルエンコーダと学習、左文脈の切り詰め・水増し、学習用の途中入力サンプル、シャード保存 — M003。
- 先頭文節の較正・ECE、閾値ごとの切り離し性能、レイテンシ、sweet-ime 用 JSONL — M004（ROADMAP.md M002 Scope: out）。
- ONNX エクスポート — M004（計時用）、M005（正式）。
- 数字変換・接尾辞展開などの特殊候補生成、ローマ字・英字ノード、単語の途中で切る途中入力 — チャーター veto。
- MeCab 式の仮想ノードで正解経路を補う処理 — SYNTHESIS Settled（落として数える）。
- IME 本体、fcitx5 連携、UI、sweet-ime への組み込み、ローマ字打鍵入力・タイプミス補正、打鍵ごとの差分計算 — チャーター veto。
- ホストの NixOS 設定変更 — SYNTHESIS User rulings 2026-12-13。
- 被覆率 CLI の出力を変えない: 同じ設定で M001 と同じ件数を出す（M001 報告の数値を保つ）。

## Constraints

- チャーター Constraints をすべて継承（Python 3.11+／開発は 3.12、uv、PyTorch、onnxruntime、datasets、GPL 可、`lattice_scorer/` 配置、Mozc は固定コミットをダウンロードし同梱しない、データは一括ダウンロード前提にしない、サブセットをメタデータに残す）。
- M002 は CPU のみ（SYNTHESIS: Training compute per milestone）。torch は `uv sync --extra cpu`。
- NixOS では各タスクの Verify とプロジェクトコマンドを、リポジトリ直下から `nix develop -c` を前置して実行する。
- CRF の forward・logsumexp は fp32（SYNTHESIS: Training numerics）。
- 評価セットの定義（分割関数、抽出、途中入力の切り方、正解境界の選び方）は M002 で固定し、M003 以降の比較で同じものを使う。
- ネットワーク: GitHub raw と Hugging Face へのアクセスが必要。
- リポジトリ: GitHub `YuSabo90002/fluenz`（public）、default branch `main`、作業ブランチ `gsd-path/M002`、統合方式 direct。

## Current state (brownfield only)

- **What exists**: M001 で出荷済みの uv パッケージ `lattice_scorer/`（CPython 3.12、torch 2.15.0+cpu、buildFHSEnv devShell）。CLI は `lattice_scorer.dict.fetch`（Mozc 13 ファイル取得と sha256 検証）と `lattice_scorer.coverage`（被覆率レポート）の 2 つ。処理は純 Python の行単位: ストリーミング → 抽出 → 正規化 → ラティス構築 → 正解 DAG → 捨てた理由の分類。ラティスは辺リストを持たず、位置の隣接で辺が決まる。接続行列は int32 の numpy 配列（2672×2672）。ノードのコストは Mozc の整数のままで、β・α はまだない。`GoldDag` は書面の契約を超える `state_edges` を持ち、正確な正解経路はこれでしか得られない。segmenter.def は取得されるが未パースで、`(a|b)` の選択と短いパターンを含む。データ行に安定した ID はなく、データセットに評価用の分割もない。テストはオフラインで 136 件成功、4 件スキップ（ネットワーク、実 Mozc データ、CLI 出力が必要なもの）。
- **Must not break**: 被覆率 CLI の出力（同じ設定で M001 と同じ件数）と既存の 140 件のテスト。GSD Path の導入ファイル（`.claude/`、`.gsd-path/`、`AGENTS.md`、`WORKFLOW.md`）は変更しない。
- **Doc-vs-code rulings**: DOCS-AUDIT 1〜9 → fix-code（プログラム範囲。M002 は 5・6・7 の該当分）。DOCS-AUDIT 10・11 → fix-doc（M001 で修正済み）。DOCS-AUDIT 12（§6.3・§6.4 の水増しと途中入力サンプル、未実装）→ fix-code、M003 の範囲（ユーザー: "承認"、2026-12-13、確認項目 10）。
- **Ground truth**: `.project/research/evidence-codebase.md`、`.project/research/DOCS-AUDIT.md`

## Risks

- Python ループでの DP がバッチを直列化し、M003 の学習速度を潰す（バッチ化の証拠は信頼度 low）。
- 簡易セグメンタが Mozc と乖離し、区切り F1 と先頭文節の定義が後で揺れる。
- 固定評価セットの定義（途中入力の切り方）を後から変えると M003 のゲート比較が無効になる。
- 長い読み（最大 60 文字）ではノードと辺が数千になり、5,000 文の N-best・周辺確率の評価に時間がかかる可能性がある（evidence-codebase.md、未計測）。
- 内容ハッシュによる分割は、データセット内の重複率（未計測）が高いと評価用の候補が偏る可能性がある。

## Open questions

- None

## Corrections

- None

## User rulings

- 2026-12-13: "承認" — 確認時に提示した推奨案 1〜10 をすべて採用（β=α の共通値を開発用セットで当てはめ、内容ハッシュ分割、サブセットごと 2,500 文で半数を途中入力、本文を含まないマニフェスト、最高スコアの正解経路を区切り・切り位置の基準、`state_edges` の正式化、torch CPU のバッチ化 forward と Python 参照実装、segmenter の選択と前方一致、E1〜E11 と N2・N4 の判定、DOCS-AUDIT #12 は fix-code で M003）。長さ外の内訳集計の追加提案は採らず、そのまま承認。
