# Charter — fluenz（ラティス採点型かな漢字変換モデル）

<!-- Written by /gsd-path-define program mode. Enduring program intent:
     vetoes and constraints here override every milestone. Amended only by an
     explicit user ruling recorded under Corrections. Lives at .project/
     top level and persists across milestones; it never archives. -->

Review panel: off

## Vision

zenz のような自己回帰生成をやめ、Mozc 辞書で作ったラティス上の経路をニューラルモデルで採点する判別型のかな漢字変換モデル（学習・評価・エクスポート）を作る。1打鍵あたり順伝播1回の一定レイテンシ、出力 softmax の語彙サイズ制約の解消、文節ごとの周辺確率による preedit 切り離し判断を狙う。最終的に ONNX とテストベクタを sweet-ime（Rust）側に渡し、zenz と同じ評価セットでベンチマークできる状態にする。

出典: /home/yuta/Documents/fluenz/lattice_scorer_spec.md（v0 実装指示書、§1・§2）。

## Full scope: in

- パッケージ基盤: リポジトリ直下 `lattice_scorer/` に uv 管理の Python パッケージ（pyproject.toml、configs/ の yaml 設定、src/lattice_scorer/{dict,lattice,data,model,crf}/、train.py・eval.py・export.py、tests/、testvectors/）。仕様書 §3・§4。DOCS-AUDIT #1・#2。
- 辞書とラティス構築: Mozc dictionary_oss ローダ（読み→エントリ、接続コスト行列）、ノード（start/end/surface/lid/rid/cost/is_unk、BOS/EOS）、未知語ノード、区間ごと top-k 枝刈り。主要値は設定ファイルに出す。仕様書 §5。DOCS-AUDIT #3。
- Mozc 辞書の取得: 特定コミットに固定したダウンロードスクリプト（リポジトリには同梱しない）。使用コミットハッシュを記録する。仕様書 §3・§10.3。
- 学習データパイプライン: zenz-v2.5-dataset のストリーミング読み込み、正規化、フィルタ、ラティス構築、正解経路 DP（複数正解を DAG で保持）、捨てた件数と理由のサブセット別記録、左文脈の切り詰めと水増し、途中入力サンプル、シャード保存、出典ラベル。読み付与処理は差し替え可能にする。仕様書 §6。DOCS-AUDIT #4。
- モデル: 文字単位の読みエンコーダ（causal / bidirectional 切り替え、両方学習）、事前計算可能な独立モジュールとしての候補エンコーダ、区間ノードスコア MLP、学習可能 α による辺スコア、ニューラルなしモード（Mozc 相当ベースライン）。仕様書 §7。DOCS-AUDIT #5。
- 損失と推論: ラティス CRF 損失（対数空間 forward、バッチ化）、Python 参照実装の viterbi / nbest / marginals（ノード周辺確率、位置ごとの切れ目確率、先頭文節候補一覧）、簡易 segmenter（出典と差分をコメントに残す）。仕様書 §8。DOCS-AUDIT #5・#6。
- 評価: eval.py による文正解率 top-1/top-N、CER、区切り F1、先頭文節の較正（信頼度図・ECE）、閾値ごとの切り離し性能、被覆率、onnxruntime CPU 単スレッドのレイテンシ（読み長 10/20/40 の p50/p95）。比較対象（ニューラルなし、causal、bidirectional）、固定 5,000 文評価セット、サブセット別・途中/完全入力別集計、sweet-ime 用 JSONL 書き出し。仕様書 §9。DOCS-AUDIT #7。
- エクスポート: cand_encoder.onnx と scorer.onnx（動的軸 L, N）、α のメタデータ、文字語彙、Mozc コミットハッシュと枝刈り設定、testvectors/*.json（約20例）。onnxruntime と PyTorch の出力一致（許容誤差 1e-4）。仕様書 §10.1〜§10.3。DOCS-AUDIT #8。
- テストと再現性: ラティス構築・正解経路探索・forward/Viterbi/周辺確率を小さな手作りラティスの全経路総当たりと照合するテスト。乱数シード・設定・辞書バージョンを学習ログに残す。仕様書 §13。DOCS-AUDIT #9。
- マイルストーン報告: 各マイルストーンの終わりに結果の要約と次に判断が必要な点を短く報告する。仕様書 §12。
- 仕様書の事実確認: zenz-v2.5-dataset の構成・ライセンス、Mozc dictionary_oss のファイル名・形式を確認し、違っていれば仕様書を直す。DOCS-AUDIT #10・#11（fix-doc）。

## Full scope: out (vetoes)

- IME 本体、fcitx5 連携、UI — 仕様書 §2「やらないこと」。
- sweet-ime への組み込み（インターフェース定義まで） — 仕様書 §2「やらないこと」。
- ローマ字打鍵入力・タイプミス補正（フェーズ2） — 仕様書 §2「やらないこと」、§11。
- 打鍵ごとの差分計算（v0 は毎回全体を再計算。ただし設計上は阻害しないこと） — 仕様書 §2「やらないこと」。
- §11 のフェーズ2以降の項目（英字ノード、単語途中の途中入力、KV キャッシュ差分計算、LLM 蒸留、Lattice Transformer 系変種）は実装しない。ただし設計で邪魔しないこと — 仕様書 §11。
- 数字変換・接尾辞展開など Mozc の特殊な候補生成 — 仕様書 §5.5「v0 では扱わない」。

## Constraints

- 言語・ツール: Python 3.11+、パッケージ管理は uv。PyTorch（学習）、onnxruntime（エクスポート検証・レイテンシ計測）、Hugging Face datasets。仕様書 §3。ホストのシステム Python は 3.14 のため、uv 管理の 3.11/3.12 を使う想定（evidence-codebase.md）。
- 配置: パッケージはリポジトリ直下の `lattice_scorer/` に置く（ユーザー回答 2a）。
- 辞書: Mozc の `src/data/dictionary_oss/` を特定コミットに固定してスクリプトでダウンロードし、リポジトリには同梱しない（ユーザー回答 4a）。
- データ: `Miwa-Keita/zenz-v2.5-dataset`。一括ダウンロード前提にしない。どのサブセットで学習したかをメタデータに必ず残す。M1〜M3 は一部（例: Wikipedia サブセット10万件）、本学習で全体へ。仕様書 §6.1。
- ライセンス: GPL でも可。仕様書 §3。
- インターフェース: 推論インターフェースとエクスポート形式は仕様書 §10 に従う（ONNX はテンソル→ノードスコア、ラティス構築・DP・文節化は呼び出し側）。
- ハードウェア: AMD Radeon RX 9070 系（RDNA4）GPU、NVIDIA なし、16 CPU、30 GiB RAM、NixOS（evidence-codebase.md）。学習の計算資源は未定（ユーザー回答 3d、Open questions 参照）。
- 進行ゲート: M3 でニューラルモデルがニューラルなしベースラインを上回らない場合、M3 内でモデル・特徴量を見直し、上回るまで M4 に進まない（ユーザー回答 1a）。
- 期限・予算: 指定なし。
- リポジトリ: GitHub `YuSabo90002/fluenz`（public）、default branch `main`、統合方式 direct。
- 文書監査の判定（DOCS-AUDIT.md User rulings）: #1〜#9 fix-code（本プログラムの範囲）、#10〜#11 fix-doc（ユーザー回答 3a）。

## Program success criteria

1. `lattice_scorer/` で uv によりパッケージがインストールでき、テストスイートが通る。ラティス構築・正解経路探索・forward/Viterbi/周辺確率のテストは小さな手作りラティスの全経路総当たり結果と一致する。
2. zenz-v2.5-dataset の両サブセットのサンプルについて、正解経路の被覆率と捨てた理由の内訳がサブセット別に報告されている（M1）。
3. ニューラルなしモードで CRF・Viterbi・評価が通り、そのベースライン結果が eval.py で出力されている（M2）。
4. causal と bidirectional の両モデルが学習でき、固定評価セットの文正解率 top-1 でニューラルなしベースラインを上回る（M3）。
5. eval.py が仕様書 §9 の全指標（文正解率 top-1/top-N、CER、区切り F1、先頭文節の較正と ECE、閾値ごとの切り離し性能、被覆率、レイテンシ p50/p95）を、ニューラルなし・causal・bidirectional について、サブセット別・途中/完全入力別に出力する。評価セットは sweet-ime 用 JSONL（左文脈・読み・正解表記）として書き出される（M4）。
6. cand_encoder.onnx と scorer.onnx が仕様書 §10.2 の入出力・動的軸でエクスポートされ、onnxruntime の出力が PyTorch と許容誤差 1e-4 で一致する。付属ファイル（α、文字語彙、Mozc コミットハッシュと枝刈り設定）と testvectors/*.json（約20例: 入力ラティス、ノードスコア、Viterbi 経路、N-best、周辺確率）が揃い、Python 参照実装の結果と一致する（M5）。
7. 学習ログに乱数シード・設定・辞書バージョン・学習に使ったサブセットが記録されている。
8. 各マイルストーン終了時に、結果の要約と次に判断が必要な点の短い報告がある。

## Open questions

- [RESEARCH] 学習の計算資源: NixOS 上で RDNA4（RX 9070 系）に ROCm 版 PyTorch が使えるか、CPU のみで M3/M4 が現実的な時間で終わるか、外部 GPU が必要か（ユーザー回答 3d）。
- [RESEARCH] 固定する Mozc のコミットと、dictionary_oss のファイル名・形式（dictionary0*.txt、connection_single_column.txt、id.def、segmenter.def）の確認。DOCS-AUDIT #11。
- [RESEARCH] zenz-v2.5-dataset の実際のサブセット構成・フィールド・ライセンス表記の確認。DOCS-AUDIT #10。
- [RESEARCH] Python 3.11/3.12 と PyTorch・onnxruntime の wheel 対応、NixOS で manylinux wheel が動くか。
- [RESEARCH] 正規化規則（長音記号・記号・英数字）の決め方。仕様書 §6.2。
- [NEEDS-USER] 学習済みモデルを配布する前のデータセットライセンスの扱い（仕様書 §6.1）。本プログラムでは配布を行わないため、配布時に判断する。
- [NEEDS-USER] sweet-ime 側のラティス構築との一致方法、sweet-ime の score と周辺確率の比較方法（仕様書 §10.4）。ベンチ時に詰める項目で、本プログラムの範囲外。

## Corrections

- 2026-12-13: "1a 2a 3d 4a" — 進め方は program モード（仕様書 §12 の M1〜M5 をロードマップ化）、パッケージは `lattice_scorer/` に置く、学習の計算資源は未定のまま research に回す、Mozc 辞書は特定コミットに固定してスクリプトでダウンロード（同梱しない）。
- 2026-12-13: "1a 2a 3a 4なし 5a" — M3 でベースラインを上回らなければ M3 内で見直し上回るまで M4 に進まない、成功条件は仕様書どおりの定性条件、文書監査は #1〜#9 fix-code・#10〜#11 fix-doc、追加の禁止事項なし、review panel は off。
