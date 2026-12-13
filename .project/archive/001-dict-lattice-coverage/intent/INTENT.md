# Intent — fluenz M001 dict-lattice-coverage

Lane: milestone

Review panel: off

Finding skeptics: off

Surfaces: `nix develop -c uv sync --extra cpu` 環境構築, Mozc 辞書ダウンロードスクリプト, 被覆率レポート CLI と出力レポート

## Summary

固定コミットの Mozc 辞書を取得・読み込み、zenz-v2.5-dataset の両サブセット数千件ずつについてラティス構築と正解経路探索を行い、サブセット別の被覆率と捨てた理由の内訳を報告する（仕様書 §12 M1、プログラムの走るスケルトン）。あわせて buildFHSEnv devShell と uv パッケージ骨格で再現可能な開発環境を作り、仕様書の事実誤り（DOCS-AUDIT 10・11）を直す。出典: `.project/ROADMAP.md` M001、`.project/CHARTER.md`、`lattice_scorer_spec.md`。

## Problem

ラティス採点モデルは「正解経路がラティス上に存在する」ことが前提だが、Mozc 辞書と zenz-v2.5-dataset の組み合わせでどれだけの文に正解経路が作れるか、捨てる文がどんな理由で出るかが分かっていない。また NixOS ホストでは uv 管理の Python と manylinux wheel がそのままでは動かず、開発環境の再現手段がない。

## Users

プロジェクトオーナー（1名、ML・IME 開発に精通）と、将来リポジトリを使う開発者。NixOS 利用者は `nix develop`、それ以外は素の `uv` を使う。

## Success criteria

1. NixOS 上でリポジトリ直下から `nix develop -c` を前置して `lattice_scorer/` で `uv sync --extra cpu` が成功し、`uv run python -c "import torch, onnxruntime, datasets"` が終了コード 0 で終わる。失敗時はスキップせず非 0 で終わる。
2. Mozc 辞書ダウンロードスクリプトを実行すると固定コミット `40437a0731f6b358a5478b74f346e8c121c37342` の 13 ファイルが取得され、全ファイルの sha256 がマニフェストと一致する。既存ファイルが 1 つでも改変されていると非 0 で失敗する。リポジトリに辞書ファイルは含まれない（判定範囲: HEAD の `git ls-files`、確認: `git ls-files | grep -E 'dictionary0[0-9]\.txt|connection_single_column\.txt|(^|/)id\.def|(^|/)segmenter\.def'`、不在の結果: 出力が空）。
3. 被覆率レポート CLI を `uv run` で実行すると、両サブセットそれぞれ数千件について、正解経路の被覆率と捨てた理由の件数内訳がサブセット別に出力され、抽出方法・シード・Mozc コミット・データセットリビジョン・枝刈り設定がレポートに記録される。同じ設定とシードで再実行すると同じ件数になる。
4. `uv run pytest` が通り、ラティス構築と正解経路探索のテストは小さな手作りラティスの全経路総当たりと一致する。
5. `lattice_scorer_spec.md` の §6.1・§3・§8.2 が DOCS-AUDIT 10・11 の確認結果どおりに直っている。
6. M001 の結果要約と次の判断点の短い報告がある。

## Edge coverage

| Edge | Criterion | Category | Disposition | Detail |
|------|-----------|----------|-------------|--------|
| E1 | SC1 | concurrency | dismissed | 単一開発者がローカルで手動実行する環境構築コマンドで、並行実行は想定しない |
| E2 | SC2 | idempotency | held-out | 再実行時、既存ファイルの sha256 が一致すれば再ダウンロードせず終了コード 0。不一致の既存ファイルは黙って上書きせず、ファイル名を示して非 0 で失敗する |
| E3 | SC2 | concurrency | held-out | 中断時に途中までのファイルが完成品として残らない（一時ファイルに書いて sha256 一致後に rename）。中断後の再実行で完全な状態に戻る |
| E4 | SC3 | empty | held-out | 抽出件数 0、または全件が捨てられたサブセットでも異常終了せず、被覆率 0 と件数内訳（0 を含む）を出力する |
| E5 | SC3 | boundary | held-out | 読み長フィルタは正規化後の読みで 2 以上 60 以下（両端を含む）。1 文字と 61 文字は length_filter で捨て、2 文字と 60 文字は残す |
| E6 | SC3 | encoding | held-out | 読みの長さは正規化後（ひらがな化・幅寄せ後）の Unicode コードポイント数で数える。ー は 1 文字として数え、連続を圧縮しない |
| E7 | SC3 | ordering | held-out | 複数の捨てる理由に当てはまる行は、固定順 length_filter → reading_has_kanji → number_read_as_kana → latin_read_as_kana → oov_or_reading_error → normalization_problem の最初の 1 件だけに数える |
| E8 | SC3 | precision | held-out | 件数は整数で出し、サブセットごとに「被覆件数 + 各理由の捨てた件数の合計 = 抽出件数」が成り立つ。割合は件数から計算して表示する |
| E9 | SC3 | idempotency | criterion SC3 | 同じ設定とシードでの再実行は同じ抽出・同じ件数になる（SC3 に記載） |
| E10 | SC4 | empty | held-out | 空の読みに対するラティスは BOS→EOS の 1 経路だけ。正解経路探索は表記が空のときだけ成功し、それ以外は正解なしとして扱う |
| E11 | SC4 | adjacency | held-out | 同じ表記になる複数の区切り（例: 記者 と 記＋者）はすべて正解経路として DAG に残し、1 つに絞らない |
| E12 | SC5 | none | dismissed | 文書の修正で、データ形状を持たない。DOCS-AUDIT のクレーム再確認で判定する |
| E13 | SC6 | none | dismissed | 人が読む要約報告で、データ形状を持たない |

## Prohibitions

| Prohibition | Criterion | Must not | Disposition | Detail |
|-------------|-----------|----------|-------------|--------|
| N1 | SC1 | none | dismissed | ローカル開発環境の構築で、利用者以外の人に影響しない |
| N2 | SC2 | Mozc 辞書ファイルを公開リポジトリにコミットする | criterion SC2 | SC2 の不在条件（git ls-files の検査）で確認する |
| N3 | SC3 | データセットの本文（CC BY-SA 4.0／ODC-BY の文）を出典・ライセンス表示なしに公開リポジトリへコミットする | judgment | コミットされる被覆率レポートは集計値のみ。行の例を出す場合は git-ignore された出力先に置くか、出典ファイル名とライセンスを併記する |
| N4 | SC4 | none | dismissed | 手作りラティスの単体テストで、人や第三者のデータに触れない |
| N5 | SC5 | none | dismissed | 仕様書の事実修正で、確認結果どおりに直すだけ。新しい主張を足さない |
| N6 | SC6 | none | dismissed | オーナー向けの要約報告で、第三者に影響しない |

## Scope: in

- リポジトリ直下 `lattice_scorer/` の uv 管理パッケージ骨格（pyproject.toml、configs/ の yaml、src/lattice_scorer の dict・lattice・data サブパッケージ、tests/）。cpu・rocm の uv extra を conflicting として宣言し、torch は explicit インデックスからのみ解決（CPU を既定）。DOCS-AUDIT 1・2・3・4・9 の該当分。
- リポジトリ直下 `flake.nix`／`flake.lock` による buildFHSEnv devShell（nixpkgs 固定、ホスト設定変更なし、/nix/store パスの直書きなし）。その中で uv 管理 CPython 3.12 と torch・onnxruntime・datasets の wheel が import できること。
- Mozc `40437a0731f6b358a5478b74f346e8c121c37342` から dictionary00〜09.txt、connection_single_column.txt、id.def、src/data/rules/segmenter.def を raw.githubusercontent.com で個別取得し、ファイルごと sha256 マニフェストで検証して git-ignore 済みディレクトリへ置くスクリプト（同梱しない）。
- 辞書ローダ: 5／6 列 TSV、SPELLING_CORRECTION 行のスキップと件数ログ、接続コスト行列（rid_prev × N + lid_next）、id.def。未知語 POS（名詞,一般）の id と kMaxCost を固定ファイルから確定して設定に記録。
- 読み正規化関数（設定のルール表、Mozc NormalizeReading 相当、〜／～、ヵ／ヶ、NFKC なし、ー連続の圧縮なし、正規化後→元のオフセット対応表）を辞書キーとデータ読みの両方に同一適用。
- ラティス構築: ノード（start/end/surface/lid/rid/cost/is_unk、BOS/EOS）、§5.3 未知語ノード、非ひらがな文字の1文字 identity 通過ノード、Mozc 準拠の未知語コスト既定値、区間ごと top-k 枝刈り。主要値は設定ファイル。
- データ: 固定リビジョン `7d9c9ea36347b638a627c1d264da48ebc7eb38aa` の train_wikipedia.jsonl と train_llm-jp-corpus-v3.jsonl をファイル別にストリーミング読み込み（一括ダウンロードなし）、出典ラベル、シード付きバッファシャッフルまたはストライドでの抽出（方法をレポートに明記）、正規化、フィルタ、正解経路 DP（複数正解を DAG で保持）、読み付与処理の差し替え口。
- 捨てた理由の分類（length_filter、reading_has_kanji、number_read_as_kana、latin_read_as_kana、oov_or_reading_error、normalization_problem、先勝ち1件）とサブセット別の被覆率・内訳レポート。
- ラティス構築と正解経路探索を小さな手作りラティスの全経路総当たりと照合するテスト、接続行列の向きの既知ペアテスト。
- 仕様書の事実確認 fix-doc（DOCS-AUDIT 10・11）: `lattice_scorer_spec.md` §6.1 のファイル別ライセンス・ファイル名・フィールド・入力文字種・読み付与ツールの記述、§3・§8.2 の segmenter.def の場所と第6列の注記。DOCS-AUDIT の planned 欄を更新。
- マイルストーン報告: 結果の要約と次に判断が必要な点。

## Scope: out (vetoes)

- CRF、Viterbi、周辺確率、セグメンタ、eval.py — M002 の範囲（ROADMAP.md M001 Scope: out）。
- ニューラルモデルと学習、左文脈の切り詰め・水増し、途中入力サンプル、シャード保存 — M003 の範囲（ROADMAP.md M001 Scope: out）。
- 数字変換・接尾辞展開などの特殊候補生成、ローマ字・英字ノード — チャーター veto。
- MeCab 式の仮想ノードで正解経路を補う処理 — SYNTHESIS Settled（落として数える）。
- IME 本体、fcitx5 連携、UI、sweet-ime への組み込み、ローマ字打鍵入力・タイプミス補正、打鍵ごとの差分計算 — チャーター veto（仕様書 §2「やらないこと」）。
- ホストの NixOS 設定変更（nix-ld 有効化など） — SYNTHESIS User rulings 2026-12-13（buildFHSEnv devShell を選択）。

## Constraints

- チャーター Constraints をすべて継承（Python 3.11+／開発は 3.12、uv、PyTorch、onnxruntime、datasets、GPL 可、`lattice_scorer/` 配置、Mozc は固定コミットをダウンロードし同梱しない、データは一括ダウンロード前提にしない、サブセットをメタデータに残す）。
- NixOS では各タスクの Verify とプロジェクトコマンドをリポジトリ直下から `nix develop -c` を前置して実行する。`flake.nix`／`flake.lock` は git 追跡する（SYNTHESIS: Python interpreter source on NixOS）。
- M001 は CPU のみ（SYNTHESIS: Training compute per milestone）。
- ネットワーク: GitHub raw と Hugging Face へのアクセスが必要（取得と検証はローカルから到達可能）。
- リポジトリ: GitHub `YuSabo90002/fluenz`（public）、default branch `main`、作業ブランチ `gsd-path/M001`、統合方式 direct。

## Current state (brownfield only)

- **What exists**: 実装コードはゼロ。リポジトリには仕様書 `lattice_scorer_spec.md` と GSD Path 1.7.1 の導入ファイル、`.gitignore` のみ。ホストは NixOS（システム Python 3.14、uv 0.13.10、AMD RX 9070 系 GPU、16 CPU、30 GiB RAM）で、nix-ld は無効。
- **Must not break**: なし（既存の動作なし）。GSD Path の導入ファイル（`.claude/`、`.gsd-path/`、`AGENTS.md`、`WORKFLOW.md`）は変更しない。
- **Doc-vs-code rulings**: DOCS-AUDIT 1〜9 → fix-code（プログラム範囲、M001 は 1・2・3・4・9 の該当分）。DOCS-AUDIT 10・11 → fix-doc（M001 で仕様書を修正）。
- **Ground truth**: `.project/research/evidence-codebase.md`、`.project/research/DOCS-AUDIT.md`

## Risks

- buildFHSEnv devShell 内で uv の CPython と manylinux wheel が動くことは未検証（SYNTHESIS 信頼度 medium）。動かなければ以降すべてが止まる。
- 正規化規則と identity ノードの判断は先頭サンプル由来（medium）。被覆率が低すぎる場合、規則の見直しが M002 以降の評価セット定義に波及する。
- データセットファイルは順序付き。先頭抽出の偏りで被覆率が歪む。
- raw.githubusercontent.com の取得失敗や内容変化。

## Open questions

- None

## Corrections

- C1 2026-12-13: "1" — INTENT.md Surfaces の1つ目を ROADMAP.md M001 の表記 `` `nix develop -c uv sync --extra cpu` 環境構築 `` にそろえる（define 時の転記誤りの訂正。範囲の変更なし）。
