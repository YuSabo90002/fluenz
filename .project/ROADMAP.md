# Roadmap — fluenz（ラティス採点型かな漢字変換モデル）

<!-- Written and owned by /gsd-path-roadmap. Rolling-wave: milestone-granularity
     scope for EVERY milestone; waves and tasks are planned only for the active
     milestone. Never edit a shipped entry except its Status, Archive, and
     Integrated fields; never edit an abandoned entry at all. Lives at
     .project/ top
     level and persists across milestones; it never archives. -->

<!-- Slicing basis: spec §12 M1–M5 (CHARTER.md Corrections 2026-12-13 "1a";
     SYNTHESIS.md Settled "Program shape"). Charter Full scope: in mapping:
     パッケージ基盤 → M001 (extended by every later milestone);
     辞書とラティス構築 → M001; Mozc 辞書の取得 → M001;
     学習データパイプライン → M001 (stream/normalize/filter/lattice/gold DAG/drop reasons/source label),
       M003 (left-context truncation+augmentation, partial-input samples, shards), M004 (scale-up);
     モデル → M002 (neural-free mode), M003 (encoders, node MLP, α edge score);
     損失と推論 → M002; 評価 → M002 (core metrics, fixed eval set), M003 (neural comparison), M004 (all §9 metrics, JSONL);
     エクスポート → M004 (latency-only ONNX path), M005 (formal export, metadata, test vectors, parity);
     テストと再現性 → M001, M002, M003, M005; マイルストーン報告 → every milestone;
     仕様書の事実確認 (DOCS-AUDIT #10, #11 fix-doc) → M001.
     No Full scope: in item is cut. -->

## Milestones

### M001 — dict-lattice-coverage

Goal: 固定コミットの Mozc 辞書を取得・読み込み、zenz-v2.5-dataset の両サブセット数千件ずつについてラティス構築と正解経路探索を行い、サブセット別の被覆率と捨てた理由の内訳を報告する（仕様書 §12 M1、走るスケルトン）。
Depends on: []
Surfaces: `nix develop -c uv sync --extra cpu` 環境構築, Mozc 辞書ダウンロードスクリプト, 被覆率レポート CLI と出力レポート
Status: shipped
Archive: .project/archive/001-dict-lattice-coverage
Integrated: d35ae54170080b4f21506b24db5382e46cb0bea0

Scope: in
- リポジトリ直下 `lattice_scorer/` の uv 管理パッケージ骨格（pyproject.toml、configs/ の yaml、src/lattice_scorer の dict・lattice・data サブパッケージ、tests/）。cpu・rocm の uv extra を conflicting として宣言し、torch は explicit インデックスからのみ解決（CPU を既定）。DOCS-AUDIT 1・2・3・4・9 の該当分。
- リポジトリ直下 `flake.nix`／`flake.lock` による buildFHSEnv devShell（nixpkgs 固定、ホスト設定変更なし、/nix/store パスの直書きなし）。その中で uv 管理 CPython 3.12 と torch・onnxruntime・datasets の wheel が import できること（SYNTHESIS: Python interpreter source on NixOS、Python version、Torch installation and indexes）。
- Mozc `40437a0731f6b358a5478b74f346e8c121c37342` から dictionary00〜09.txt、connection_single_column.txt、id.def、src/data/rules/segmenter.def を raw.githubusercontent.com で個別取得し、ファイルごと sha256 マニフェストで検証して git-ignore 済みディレクトリへ置くスクリプト（同梱しない）。
- 辞書ローダ: 5／6 列 TSV、SPELLING_CORRECTION 行のスキップと件数ログ、接続コスト行列（rid_prev × N + lid_next）、id.def。未知語 POS（名詞,一般）の id と kMaxCost を固定ファイルから確定して設定に記録。
- 読み正規化関数（設定のルール表、Mozc NormalizeReading 相当、〜／～、ヵ／ヶ、NFKC なし、ー連続の圧縮なし、正規化後→元のオフセット対応表）を辞書キーとデータ読みの両方に同一適用。
- ラティス構築: ノード（start/end/surface/lid/rid/cost/is_unk、BOS/EOS）、§5.3 未知語ノード、非ひらがな文字の1文字 identity 通過ノード、Mozc 準拠の未知語コスト既定値、区間ごと top-k 枝刈り。主要値は設定ファイル。
- データ: 固定リビジョン `7d9c9ea36347b638a627c1d264da48ebc7eb38aa` の train_wikipedia.jsonl と train_llm-jp-corpus-v3.jsonl をファイル別にストリーミング読み込み（一括ダウンロードなし）、出典ラベル、シード付きバッファシャッフルまたはストライドでの抽出（方法をレポートに明記）、正規化、フィルタ、正解経路 DP（複数正解を DAG で保持）、読み付与処理の差し替え口。
- 捨てた理由の分類（length_filter、reading_has_kanji、number_read_as_kana、latin_read_as_kana、oov_or_reading_error、normalization_problem、先勝ち1件）とサブセット別の被覆率・内訳レポート。
- ラティス構築と正解経路探索を小さな手作りラティスの全経路総当たりと照合するテスト、接続行列の向きの既知ペアテスト。
- 仕様書の事実確認 fix-doc（DOCS-AUDIT 10・11）: `lattice_scorer_spec.md` §6.1 のファイル別ライセンス・ファイル名・フィールド・入力文字種・読み付与ツールの記述、§3・§8.2 の segmenter.def の場所と第6列の注記。DOCS-AUDIT の planned 欄を更新。
- マイルストーン報告: 結果の要約と次に判断が必要な点。

Scope: out
- CRF、Viterbi、周辺確率、セグメンタ、eval.py — M002。
- ニューラルモデルと学習、左文脈の切り詰め・水増し、途中入力サンプル、シャード保存 — M003。
- 数字変換・接尾辞展開などの特殊候補生成、ローマ字・英字ノード — チャーター veto。
- MeCab 式の仮想ノードで正解経路を補う処理 — SYNTHESIS Settled（落として数える）。

Success criteria
1. NixOS 上でリポジトリ直下から `nix develop -c` を前置して `lattice_scorer/` で `uv sync --extra cpu` が成功し、`uv run python -c "import torch, onnxruntime, datasets"` が終了コード 0 で終わる。失敗時はスキップせず非 0 で終わる。
2. Mozc 辞書ダウンロードスクリプトを実行すると固定コミットの 13 ファイルが取得され、全ファイルの sha256 がマニフェストと一致する。1 ファイルでも改変すると非 0 で失敗する。リポジトリに辞書ファイルは含まれない。
3. 被覆率レポート CLI を `uv run` で実行すると、両サブセットそれぞれ数千件について、正解経路の被覆率と捨てた理由の件数内訳がサブセット別に出力され、抽出方法・シード・Mozc コミット・データセットリビジョン・枝刈り設定がレポートに記録される。
4. `uv run pytest` が通り、ラティス構築と正解経路探索のテストは小さな手作りラティスの全経路総当たりと一致する。
5. `lattice_scorer_spec.md` の §6.1・§3・§8.2 が DOCS-AUDIT 10・11 の確認結果どおりに直っている。
6. M001 の結果要約と次の判断点の短い報告がある。

Risks
- buildFHSEnv devShell 内で uv の CPython と manylinux wheel が動くことは未検証（SYNTHESIS 信頼度 medium）。動かなければ以降すべてが止まる。
- 正規化規則と identity ノードの判断は先頭サンプル由来（medium）。被覆率が低すぎる場合、規則の見直しが M002 以降の評価セット定義に波及する。
- データセットファイルは順序付き。先頭抽出の偏りで被覆率が歪む。
- raw.githubusercontent.com の取得失敗や内容変化。

Open questions
- None

### M002 — neural-free-baseline

Goal: ニューラルなしモード（Mozc コストのみ）でラティス CRF・Viterbi・N-best・周辺確率・評価を通し、固定評価セットで Mozc 相当のベースライン結果を eval.py から出す（仕様書 §12 M2）。
Depends on: [M001]
Surfaces: eval.py CLI とベースライン評価レポート
Status: shipped
Archive: .project/archive/002-neural-free-baseline
Integrated: 7443f4ca47ddc250670c9a23cf791ec8c568e6a2

Scope: in
- ラティス CRF 損失: 対数空間 forward、(batch, 終端位置) 単位のバッチ化、-inf マスク、正解ノード制限ラティスでの分子、fp32（SYNTHESIS: Settled CRF loss）。
- Python 参照実装の viterbi・nbest・marginals（ノード周辺確率、位置ごとの切れ目確率、先頭文節候補一覧）。
- segmenter.def を直接適用する簡易セグメンタ（id.def の POS で先勝ち規則、BOS/EOS は常に境界、既定 true、special_pos.def は再現しない）。出典と差分をコードコメントに残す。
- ニューラルなしモード（Mozc ノードコスト＋接続コスト）による経路スコア。
- 学習と重ならない約 5,000 文の固定評価セット（途中入力サンプルと完全入力サンプル、両サブセット）の作成と固定。
- eval.py の中核指標: 文正解率 top-1／top-N、CER、区切り F1、被覆率をサブセット別・途中／完全入力別に出力。
- forward／Viterbi／周辺確率を小さな手作りラティスの全経路総当たりと照合するテスト、バッチ化 forward の計時確認。
- マイルストーン報告。

Scope: out
- ニューラルエンコーダと学習 — M003。
- 先頭文節の較正・ECE、閾値ごとの切り離し性能、レイテンシ、sweet-ime 用 JSONL — M004。
- ONNX エクスポート — M004（計時用）、M005（正式）。

Success criteria
1. `uv run pytest` が通り、forward の分配関数・Viterbi 経路・N-best・ノード周辺確率・切れ目確率が手作りラティスの全経路総当たりと一致する。
2. eval.py CLI をニューラルなしモードで固定評価セットに対して実行すると、文正解率 top-1／top-N、CER、区切り F1、被覆率がサブセット別・途中／完全入力別に出力される。
3. 固定評価セットはファイルとして固定され、学習用サンプルと重ならないことが eval.py または検査コマンドで確認できる。
4. ベースライン結果に Mozc コミット、データセットリビジョン、設定が記録され、M002 の結果要約と次の判断点（Mozc 相当の精度か）の報告がある。

Risks
- Python ループでの DP がバッチを直列化し、M003 の学習速度を潰す（バッチ化の証拠は信頼度 low）。
- 簡易セグメンタが Mozc と乖離し、区切り F1 と先頭文節の定義が後で揺れる。
- 固定評価セットの定義（途中入力の切り方）を後から変えると M003 のゲート比較が無効になる。

Open questions
- None

### M003 — small-scale-training

Goal: 約 10 万文で causal と bidirectional の両モデルを学習し、固定評価セットの文正解率 top-1 でニューラルなしベースラインを上回ることを確認する。上回るまで M003 内でモデル・特徴量を見直す（仕様書 §12 M3、チャーター進行ゲート）。
Depends on: [M002]
Surfaces: train.py CLI と学習ログ, eval.py によるベースライン対ニューラル比較レポート
Status: shipped
Archive: .project/archive/003-small-scale-training
Integrated: bbb6ed88a15065b1f130b0769e855a9d2c690e75

Scope: in
- 文字単位の読みエンコーダ（causal／bidirectional 切替）、事前計算可能な独立モジュールとしての候補エンコーダ、区間ノードスコア MLP、学習可能 α による辺スコア（仕様書 §7）。
- 設定で選ぶ共通アテンションヘルパー（auto／math／fused、ROCm では auto が MATH）、iGPU を隠す ROCR_VISIBLE_DEVICES=0。
- rocm extra（rocm7.14 インデックス、torch 2.15.0、gfx1201 デバイスパック限定の uv override、解決できなければ rocm extra のみ全パック許容）と devShell 内での RX 9070 認識の確認。CPU 経路は終始動作させる。
- データパイプラインの学習向け拡張: 左文脈の切り詰めと水増し、途中入力サンプル、シャード保存、出典ラベル保持（仕様書 §6.3〜§6.5）。
- train.py: GPU では encoder・MLP を bf16 autocast、CRF・logsumexp・α 項は fp32、CPU は fp32、intra-op スレッド数は設定（既定 8）。チェックポイント（モデル・optimizer・RNG・step・設定・Mozc SHA・データセットリビジョン・サブセット）と最新からの再開。
- 学習ログに乱数シード・設定・辞書バージョン・学習サブセットを記録（仕様書 §13）。
- eval.py でニューラルなし・causal・bidirectional を同じ固定評価セットで比較。
- 実 CRF とデータローダ込みの CPU 対 GPU 再計測。
- ゲート未達時の M003 内でのモデル・特徴量見直し。
- マイルストーン報告。

Scope: out
- 全データでの本学習と §9 全指標 — M004。
- ONNX エクスポート — M004（計時用）、M005（正式）。
- 打鍵ごとの差分計算、KV キャッシュ、LLM 蒸留、Lattice Transformer 系変種 — チャーター veto（設計で阻害しない）。

Success criteria
1. train.py CLI で causal と bidirectional の両モデルが約 10 万文の学習を完了し、学習ログに乱数シード・設定・Mozc コミット・データセットリビジョン・学習サブセットが記録されている。
2. eval.py の比較レポートで、causal と bidirectional の両方が固定評価セットの文正解率 top-1 でニューラルなしベースラインを上回っている。
3. 学習を途中で止めて同じコマンドで再開すると、最新チェックポイントから続行する。
4. `uv sync --extra cpu` 環境の `uv run pytest` が通り、CPU のみでも学習・評価の経路が動く。
5. M003 の結果要約（ゲート判定、CPU 対 GPU 計測を含む）と次の判断点の報告がある。

Risks
- ニューラルモデルがベースラインを上回らず、M003 が長期化する（ゲートにより M004 へ進めない）。
- pip 版 ROCm wheel が /opt/rocm 不在や buildFHSEnv サンドボックス内のデバイス可視性で動かない、または RDNA4 で学習中にクラッシュする。その場合は CPU 継続か外部 GPU（SYNTHESIS のフォールバック）。
- fused SDPA が gfx1201 で hipErrorNotSupported。
- bf16 が logsumexp 精度と後の 1e-4 一致を損なう。

Open questions
- None

### M004 — full-training-eval

Goal: 学習データを全体規模へ増やして本学習を行い、eval.py で仕様書 §9 の全指標をニューラルなし・causal・bidirectional についてサブセット別・途中／完全入力別に出し、評価セットを sweet-ime 用 JSONL で書き出す（仕様書 §12 M4）。
Depends on: [M003]
Surfaces: train.py 本学習, eval.py 全指標レポート, sweet-ime 用評価セット JSONL
Status: shipped
Archive: .project/archive/004-full-training-eval
Integrated: 3297a02102bb267f099be0d53cf4fa846b169c48

Scope: in
- データパイプラインの全体規模化（両サブセットのストリーミング、シャード、捨てた理由の記録を維持。件数はストリームで数えた値）。
- causal と bidirectional の本学習（ROCm GPU、チェックポイント再開、ログ記録）。
- eval.py に先頭文節の較正（信頼度図、ECE）、閾値 θ ごとの切り離し割合と誤り割合を追加。
- onnxruntime CPU 単スレッド（intra_op_num_threads=1）での読み長 10／20／40 の p50／p95 レイテンシ計測。そのための計時用 ONNX 化（dynamo）を含む。
- §9 全指標の比較表（ニューラルなし・causal・bidirectional、サブセット別、途中／完全入力別）。
- 評価セットの JSONL 書き出し: left_context、データセットそのままのカタカナ input、正解 output、任意で正規化読み。
- マイルストーン報告。

Scope: out
- 正式な cand_encoder.onnx／scorer.onnx、付属ファイル、testvectors、1e-4 一致検証 — M005。
- zenz（sweet-ime 経由）との実ベンチ、sweet-ime 側ラティス構築との一致方法 — チャーター範囲外（NEEDS-USER、ベンチ時）。
- 学習済みモデルの配布とそのライセンス判断 — チャーター範囲外（NEEDS-USER、配布時）。

Success criteria
1. eval.py CLI を実行すると、文正解率 top-1／top-N、CER、区切り F1、先頭文節の較正（信頼度図と ECE）、閾値ごとの切り離し性能、被覆率、レイテンシ p50／p95（読み長 10／20／40）が、ニューラルなし・causal・bidirectional についてサブセット別・途中／完全入力別に出力される。
2. 評価セットの JSONL が書き出され、各行に左文脈・カタカナ読み・正解表記があり、行数が固定評価セットと一致する。
3. 本学習の学習ログに乱数シード・設定・Mozc コミット・データセットリビジョン・学習サブセットが記録されている。
4. M004 の結果要約と次の判断点（切り離し閾値の候補を含む）の報告がある。

Risks
- 全体規模（約 1.3 億〜1.9 億件の見積り差）の学習時間が現実的でない。データ量の上限はストリーム計数で決める。
- 長時間の ROCm 学習での不安定化。
- 計時用 ONNX 化で動的軸が壊れる（M005 の主要リスクを前倒しで踏む）。

Open questions
- None

### M005 — onnx-export

Goal: cand_encoder.onnx と scorer.onnx を仕様書 §10.2 の入出力・動的軸 L, N でエクスポートし、付属ファイルと testvectors を揃え、onnxruntime の出力が PyTorch と許容誤差 1e-4 で一致することを示す（仕様書 §12 M5）。
Depends on: [M004]
Surfaces: export.py CLI, 出力される ONNX と付属ファイル, testvectors JSON
Status: shipped
Archive: .project/archive/005-onnx-export
Integrated: null

Scope: in
- torch.onnx.export（dynamo=True、dynamic_shapes で L と N を Dim 宣言）による cand_encoder.onnx と scorer.onnx。onnx・onnxscript を export 依存グループに追加。
- 付属ファイル: α、文字語彙、Mozc コミットハッシュ、枝刈り設定、データセットリビジョン、正規化関数と identity ノードの規則（sweet-ime 側一致のため）。
- testvectors/*.json（約 20 例: 入力ラティス、ノードスコア、Viterbi 経路、N-best、周辺確率）を Python 参照実装から生成。
- onnxruntime CPU と PyTorch の出力一致検証（複数の L, N で許容誤差 1e-4）と、testvectors と参照実装の一致テスト。
- マイルストーン報告（プログラム最終報告を兼ねる）。

Scope: out
- sweet-ime への組み込み（インターフェース定義まで） — チャーター veto。
- sweet-ime 側ラティス構築との一致方法と score・周辺確率の比較方法（仕様書 §10.4） — チャーター範囲外の NEEDS-USER、ベンチ時に詰める。
- 学習済みモデルの配布とデータセットライセンスの扱い — チャーター範囲外の NEEDS-USER、配布時に判断。

Success criteria
1. export.py CLI を実行すると cand_encoder.onnx と scorer.onnx が出力され、仕様書 §10.2 の入出力名・形状と動的軸 L, N を持つ。
2. 付属ファイルに α、文字語彙、Mozc コミットハッシュ、枝刈り設定が含まれる。
3. 複数の L, N の入力で onnxruntime の出力が PyTorch と許容誤差 1e-4 で一致することが検証コマンドで示される。
4. testvectors に約 20 例（入力ラティス、ノードスコア、Viterbi 経路、N-best、周辺確率）があり、`uv run pytest` で Python 参照実装の結果と一致する。
5. M005 の結果要約と次の判断点（sweet-ime 側で詰める項目）の報告がある。

Risks
- 実モデルの scorer.onnx で動的 N が固定値に焼き込まれる（エンコーダ単体・乱数重みでしか検証されていない）。
- bf16 学習済み重みの fp32 推論で 1e-4 一致が崩れる。

Open questions
- None
