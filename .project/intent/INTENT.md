# Intent — fluenz M003 small-scale-training

Lane: milestone

Review panel: off

Finding skeptics: off

Surfaces: train.py CLI と学習ログ, eval.py によるベースライン対ニューラル比較レポート

## Summary

約 10 万文で causal と bidirectional の両モデル（文字単位の読みエンコーダ、独立した候補エンコーダ、区間ノードスコア MLP、学習可能 α の辺スコア）をラティス CRF 損失で学習する。M002 で固定した評価セットと評価器で、両モデルが文正解率 top-1 でニューラルなしベースライン（64.16%）を上回ることを確かめる。上回るまで M003 の中でモデル・特徴量を見直す（仕様書 §12 M3、チャーター進行ゲート）。出典: `.project/ROADMAP.md` M003、`.project/CHARTER.md`、`.project/SYNTHESIS.md`、`lattice_scorer_spec.md` §6.3〜§8、M002 報告 `lattice_scorer/reports/M002-baseline.md`（次の判断点 1〜8）。

## Problem

M002 でラティス CRF・推論・評価器と固定評価セットはそろったが、ニューラルモデルも学習ループもない。M002 の CRF は CPU 上でしか動かず、学習 1 ステップの時間はバッチの準備（パッキング）が CRF 本体の約 17 倍を占める（evidence-codebase.md）。辺のコストは定数で返るため α を学習できない。評価器はニューラルなしの採点に固定され、そのままモデルの採点に替えると区切り F1 の正解側まで黙って変わる。ROCm 版 torch はまだ入っておらず、RX 9070 で学習できるかは未確認。

## Users

プロジェクトオーナー（1名、ML・IME 開発に精通）。M003 の比較レポートで進行ゲートを判定し、M004 の本学習に進むかを決める。

## Success criteria

1. train.py CLI で causal と bidirectional の両モデルが約 10 万文（学習用の分割から、M001 のフィルタを通って正解経路がある文の合計）の学習を設定どおりのステップ数まで完了し、学習ログ（JSONL と設定のコピー）に乱数シード・設定全体・Mozc コミット・データセットリビジョン・学習サブセットと件数・使ったデバイスが記録されている。学習データ作成の検査コマンドは、学習シャードの全行が水増し前の元の行で学習用の分割に属し、M002 評価セットの行と内容ハッシュが重ならないことを確かめ、`overlap: 0` を報告する。
2. eval.py の比較モードで、M002 と同じマニフェスト（sha256 6105b451…）、top_n 10、同じ指標定義により、ニューラルなし・causal・bidirectional を同じ表に出す。ニューラルなしの行は M002 報告の数値と一致し、causal と bidirectional の両方が全体の文正解率 top-1 で 64.16% を上回る。
3. 学習を途中で止めて同じコマンドを再実行すると、最新チェックポイント（モデル・optimizer・RNG・step・設定・Mozc SHA・データセットリビジョン・サブセット）から続行し、ログに再開した step が記録される。
4. `uv sync --extra cpu` 環境で `uv run pytest` が通り（M001・M002 の報告テストを含む）、CPU のみでも学習データ作成・学習・評価の経路が小さな設定で最後まで動く。
5. M003 報告があり、ゲート判定、ROCm（RX 9070）での学習可否、実 CRF とデータローダ込みの CPU 対 GPU 計測（GPU が使えない場合はその理由と CPU での計測）、結果要約と次の判断点を載せる。

## Edge coverage

| Edge | Criterion | Category | Disposition | Detail |
|------|-----------|----------|-------------|--------|
| E1 | SC1 | idempotency | held-out | 同じ設定とシードで学習データを作り直すと、シャードの内容（行の並び、ラティス、正解、水増しの選択）がバイト単位で同じになる |
| E2 | SC1 | boundary | held-out | 水増し（出力の先頭側を左文脈へ移す 20%、途中入力 30%）の分割位置は正解経路の内側のノード境界から選び、切った入力は元の読みの前方部分、出力は `state_edges` の対応位置で切る。内側の境界がない行は水増しせずに残し、件数を数える |
| E3 | SC1 | empty | held-out | 左文脈が空の行（データ由来と、水増しで空にする 10%）でも入力は `[SEP] [読み]` になり学習できる。左文脈は末尾側を残して `ctx_max_len`（既定 32 文字）で切る |
| E4 | SC1 | encoding | held-out | 文字語彙は学習データの読み・左文脈・ノード表記（identity ノードの数字・英字・記号を含む）から作り、語彙にない文字は UNK に写して異常終了しない。語彙はチェックポイントと一緒に保存し、評価で同じものを使う |
| E5 | SC1 | precision | held-out | GPU では encoder と MLP を bf16 autocast、CRF・logsumexp・α 項は fp32。損失は有限で、同じバッチの CPU fp32 と GPU の損失の差は相対 1e-2 以内（GPU が使えるとき） |
| E6 | SC2 | adjacency | held-out | 区切り F1 の正解側は、どのモードでも M002 と同じく「正解経路のうちニューラルなしスコアが最も高い経路」で決める。モデルのスコアは予測側にだけ使う |
| E7 | SC2 | idempotency | criterion SC2 | 比較モードのニューラルなしの行は、M002 報告の表の値（top1 64.16% など全セル）と一致する（SC2） |
| E8 | SC2 | encoding | held-out | ニューラルモードの評価入力は、評価行の左文脈を `ctx_max_len` で切ったものと読み。評価では水増しをしない |
| E9 | SC3 | idempotency | held-out | CPU の小さな設定で、k step で止めて再開した学習と止めずに回した学習の、最終パラメタの差が 1e-6 以内（step・optimizer・RNG・データの位置が戻る） |
| E10 | SC3 | concurrency | held-out | チェックポイントは一時ファイルへ書いてから rename し、書き込み途中で止まっても直前の最新チェックポイントが読める |
| E11 | SC3 | boundary | held-out | チェックポイントがなければ最初から始め、設定のステップ数まで終わっていれば追加の学習をせずに終了する。設定・Mozc SHA・データセットリビジョンがチェックポイントと違うときは再開せずに exit 2 でその項目を示す |
| E12 | SC4 | none | dismissed | テストが通ることの確認で、独自のデータ形状を持たない |
| E13 | SC5 | none | dismissed | 人が読む要約報告で、数値は各 CLI の出力をそのまま写す |

## Prohibitions

| Prohibition | Criterion | Must not | Disposition | Detail |
|-------------|-----------|----------|-------------|--------|
| N1 | SC1 | 評価用の分割の行（または水増し後にだけ学習用に見える行）が学習データに入る | criterion SC1 | 分割判定は水増し前の元の行で行う。検査コマンドの `overlap: 0`（SC1）で確認する |
| N2 | SC2 | 予測（Viterbi・N-best）の計算に正解経路や正解表記の情報を使う | judgment | 予測はラティス、モデルのスコア（とニューラルなしのコスト特徴量）、左文脈と読みだけから計算する。正解は採点と区切り F1 の正解側にだけ使う |
| N3 | SC2 | マニフェスト・top_n・指標定義・正解境界の選び方を M002 から変えてゲートを判定する | criterion SC2 | SC2 のマニフェスト sha256、top_n、ニューラルなし行の一致で確認する |
| N4 | SC1 | データセットの本文、学習シャード、チェックポイントをリポジトリにコミットする | judgment | 生成物は git-ignore された `lattice_scorer/data/` に置く。HEAD の `git ls-files` に本文・シャード・チェックポイントがないことをレビューで確認する |
| N5 | SC3 | 再開のつもりで黙って最初から学習し直す | criterion SC3 | SC3 のログに記録される再開 step と E9〜E11 で確認する |
| N6 | SC4 | none | dismissed | テストの実行確認で、人や第三者のデータに触れない |
| N7 | SC5 | Mozc 本体と直接比べていないのに「Mozc と同等」と書く | judgment | M002 報告の判断点 1 と同じく「Mozc のコストモデルによる最小コスト経路ベースライン」と呼び、直接比較していないことを書く |

## Scope: in

- モデル（仕様書 §7）: 文字単位の読みエンコーダ（入力 `[左文脈] [SEP] [読み]`、Transformer、causal／bidirectional を設定で切替、初期値 d_model 256・6 層・4 ヘッド・FFN 1024）、文字埋め込みを共有し事前計算できる独立モジュールとしての候補エンコーダ（平均プーリング＋2 層 MLP、lid・rid 埋め込み、標準化した Mozc コスト、is_unk）、区間ノードスコア MLP（`concat(h_s, h_e, h_e - h_s)` と候補ベクトル）、学習可能 α の辺スコア `-α * conn_cost`。α の初期値は 0.0009（M002 判断点 4）。ニューラルモードではノードスコアを MLP の出力とし、Mozc コストは候補エンコーダの特徴量としてだけ使う（`-β * cost` 項は足さない）。BOS・EOS のノードスコアは 0。
- 設定で選ぶ共通アテンションヘルパー（auto／math／fused、ROCm では auto が MATH）、iGPU を隠す `ROCR_VISIBLE_DEVICES=0`。
- rocm extra: M001 T001 で lock できた形（ROCm SDK パッケージを extra の直接依存として rocm7.14 インデックスへ割り当て、デバイスパックは gfx1201 だけ）。解決できなければ rocm extra だけ全デバイスパックを許す（SYNTHESIS）。`flake.nix` の FHS 環境に `libdrm`（`amdgpu.ids`）を足してよい。devShell 内で RX 9070 の認識と学習 1 ステップを確かめる。CPU 経路は終始動かす。
- CRF のデバイス対応: `crf/batched.py` のパッキング済みテンソルと内部の確保を指定デバイスに置けるようにし、総当たりとの一致テストを CPU で通す（GPU があれば GPU でも）。辺ごとの接続コストを返す API を足し、学習可能 α に使う。
- 学習データパイプライン（仕様書 §6.3〜§6.5）: 学習用の分割（水増し前の元の行で `is_train_row`）から、両サブセット 5 万文ずつ計約 10 万文を、M002 評価セットと同じ方式（シード付きバッファシャッフル）で選ぶ。左文脈の切り詰め（32 文字）、出力の先頭側を左文脈へ移す水増し（20%）、左文脈を空にする水増し（10%）、途中入力（30%、正解経路のノード境界で切る、評価セットの切り方を再利用）。ラティス・正解の状態辺・パッキングに使う索引配列・辺ごとの接続コストをシャードに保存し、学習時にラティスを作り直さない。出典ラベル（サブセット）を各行に保つ。重なりの検査コマンド。
- train.py: GPU では encoder・MLP を bf16 autocast、CRF・logsumexp・α 項は fp32、CPU は fp32、intra-op スレッド数は設定（既定 8）。チェックポイント（モデル・optimizer・RNG・step・設定・Mozc SHA・データセットリビジョン・サブセット・語彙）を一時ファイル＋rename で保存し、同じコマンドで最新から再開。学習ログに乱数シード・設定・辞書バージョン・学習サブセットを記録（仕様書 §13）。
- eval.py の比較モード: ニューラルなし・causal・bidirectional を同じ固定評価セットと同じ指標で 1 つの表に出す。モデルの採点を差し替えられるようにし、区切り F1 の正解側はニューラルなしスコアのまま。M002 の定数（`METADATA_KEYS`、`TABLE_HEADER`）と `configs/eval.yaml` は変えず、比較用に新しい定数と設定を足す。
- 実 CRF とデータローダ込みの CPU 対 GPU 再計測（パッキングを含む学習 1 ステップの時間、M002 判断点 3）。
- ゲート未達時の M003 内でのモデル・特徴量の見直し。
- マイルストーン報告。
- DOCS-AUDIT: #12（§6.3・§6.4 の水増し）、#4・#5 の M003 該当分（シャード保存、モデル本体、学習ループ）、#1 の該当分（`model/`、`train.py`）、#13（仕様書の「Mozc 相当」の文言、下記の判定による）。

## Scope: out (vetoes)

- 全データでの本学習と §9 全指標（較正・ECE、閾値ごとの切り離し性能、レイテンシ）— M004。
- ONNX エクスポートと testvectors — M004（計時用）、M005（正式）。
- 打鍵ごとの差分計算、KV キャッシュ、LLM 蒸留、Lattice Transformer 系変種 — チャーター veto（設計で阻害しない）。
- 数字変換・接尾辞展開などの特殊候補生成、ローマ字・英字ノード、単語の途中で切る途中入力 — チャーター veto。
- IME 本体、fcitx5 連携、UI、sweet-ime への組み込み — チャーター veto。
- ホストの NixOS 設定変更 — SYNTHESIS User rulings 2026-12-13（リポジトリの `flake.nix` の変更は可）。
- M002 の固定評価セット（マニフェスト、`configs/evalset.yaml`、分割関数）と評価セットの定義を変えない。
- M001 の被覆率 CLI、M002 の eval.py ニューラルなしモードの出力、M001・M002 の報告とそのテストを変えない。
- 外部 GPU の利用 — ローカル ROCm が使えないときも M003 は CPU で進め、外部 GPU は別の判断点として報告に書く。

## Constraints

- チャーター Constraints をすべて継承（Python 3.11+／開発は 3.12、uv、PyTorch、onnxruntime、datasets、GPL 可、`lattice_scorer/` 配置、Mozc は固定コミットをダウンロードし同梱しない、データは一括ダウンロード前提にしない、学習サブセットをメタデータに残す、進行ゲート）。
- 計算資源（SYNTHESIS: Training compute per milestone）: M003 はローカルの RX 9070（gfx1201）で ROCm PyTorch を使い、CPU 経路も最後まで動かす。GPU は加速装置で、依存にしない。テストは CPU で走る。
- 数値（SYNTHESIS: Training numerics）: GPU では encoder と MLP が bf16 autocast、CRF の forward／backward・logsumexp・α 項は fp32。CPU は fp32。intra-op スレッド数は設定で既定 8。
- 依存: torch は `uv sync --extra cpu`（既定）と `--extra rocm`（同じ torch 2.15.0、explicit インデックス）。素の torch を PyPI から解決させない。
- NixOS では各タスクの Verify とプロジェクトコマンドを、リポジトリ直下から `nix develop -c` を前置して実行する。ROCm 環境は数 GB になるため、タスクの Verify は CPU extra で走らせ、ROCm の確認は専用のタスクに限る。`test_env.py` の CPU ビルド検査は ROCm 環境ではスキップできるようにする。
- 評価の並列化はモデルの推論を親プロセスでまとめて行うか、ワーカーを `spawn` にする（torch のスレッドや GPU の状態を持ったまま fork しない）。
- ネットワーク: GitHub raw と Hugging Face、PyTorch の wheel インデックスへのアクセスが必要。
- リポジトリ: GitHub `YuSabo90002/fluenz`（public）、default branch `main`、作業ブランチ `gsd-path/M003`、統合方式 direct。

## Current state (brownfield only)

- **What exists**: M001・M002 で出荷済みの uv パッケージ `lattice_scorer/`（CPython 3.12.13、torch 2.15.0+cpu、buildFHSEnv devShell）。行の処理は ストリーミング → 正規化 → `prepare_row`（フィルタ・ラティス・正解 DAG）。ニューラルなしの CRF（Python 参照の forward・Viterbi・N-best・周辺確率と、torch のバッチ化 forward と `crf_loss`）、簡易セグメンタ、M002 固定評価セット（本文なしのマニフェスト、内容ハッシュ分割 `is_train_row`）、eval.py（ニューラルなし専用）、β=α=0.0009。ニューラルのもの（モデル、語彙、学習ループ、チェックポイント、シャード、水増し、デバイス処理）は何もない。バッチ化 CRF はテンソルを CPU に作るので GPU では動かず、CPU ではパッキングが CRF の約 17 倍の時間を使う（合成ラティス、信頼度 medium）。辺コストは定数のテンソルで返る。評価器の区切り F1 の正解側は予測と同じスコアで決まる。devShell の中から `/dev/kfd` と RX 9070（KFD node 1）・iGPU（node 2）が見え、`/opt/rocm` と `amdgpu.ids` はない。テストはオフラインで 225 件成功、7 件スキップ。
- **Must not break**: M001 被覆率 CLI の出力、M002 の eval.py ニューラルなし出力と固定評価セット、M001・M002 の報告テスト（`evaluation.METADATA_KEYS`・`TABLE_HEADER`・`configs/eval.yaml` に結び付いている）、`uv sync --extra cpu` での既存テスト。GSD Path の導入ファイル（`.claude/`、`.gsd-path/`、`AGENTS.md`、`WORKFLOW.md`）は変更しない。
- **Doc-vs-code rulings**: DOCS-AUDIT 1〜9 → fix-code（プログラム範囲。M003 は #1・#4・#5 の該当分）。#6 は M002 T001 で実装済み。#10・#11 → fix-doc（M001 で修正済み）。#12 → fix-code、M003 の範囲（2026-12-13 承認済み）。#13（仕様書 §7.5「これが Mozc 相当のベースラインになる」と §12 M2「Mozc 相当の精度が出ることを確認する」が、Mozc 本体と直接比較していない M002 報告と食い違う）→ fix-doc、M003 の範囲（ユーザー: "fix-doc を M003 で (推奨)"、2026-12-14）。
- **Ground truth**: `.project/research/evidence-codebase.md`、`.project/research/DOCS-AUDIT.md`

## Risks

- ニューラルモデルがベースラインを上回らず、M003 が長期化する（ゲートにより M004 へ進めない）。
- pip 版 ROCm wheel が `/opt/rocm` 不在や buildFHSEnv サンドボックス内で動かない、または RDNA4 で学習中にクラッシュする。その場合は CPU で続ける（約 10 万文は CPU でも 1 エポック数十分の見込み、SYNTHESIS）。
- fused SDPA が gfx1201 で hipErrorNotSupported。
- bf16 が logsumexp の精度と後の 1e-4 一致を損なう。
- パッキングが学習の律速になり、シャードに索引配列を保存しても 1 ステップが遅い（evidence-codebase.md、合成ラティスでの計測）。
- rocm extra の gfx1201 だけの指定が lock できない（M001 で仕様どおりの書き方は失敗、LESSONS 001）。
- 学習データの作成（約 16〜18 万行のストリーミング、ラティスと正解 DP）に時間がかかる。

## Open questions

- None

## Corrections

- None

## User rulings

- 2026-12-14: "承認 (推奨)" — 確認時に提示した推奨案 (1)〜(8)（区切り F1 の正解側はニューラルなしスコア、M002 と同じマニフェスト・top_n・指標でニューラルなし行の一致を確かめたうえで top-1 64.16% 超え、学習可能 α 初期値 0.0009 で Mozc コストは候補特徴量のみ、両サブセット 5 万文ずつ計 10 万文、rocm extra は M001 で lock できた形で gfx1201 のみと flake.nix への libdrm 追加、M002 評価器の定数と eval.yaml の凍結、チェックポイントの一時ファイル＋rename と再開一致 1e-6、ROCm 不可時は CPU で継続し外部 GPU は使わない）と、E1〜E13・N1〜N7 の判定をすべて採用。
- 2026-12-14: DOCS-AUDIT #13 → "fix-doc を M003 で (推奨)"（仕様書の「Mozc 相当」の文言を「Mozc のコストモデルによる最小コスト経路ベースライン」に直す）。
