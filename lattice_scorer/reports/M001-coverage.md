# M001 報告 — 辞書ラティスの正解経路被覆率

対象: マイルストーン M001 dict-lattice-coverage（仕様書 §12 M1）。この報告は集計値と設定だけを載せる。データセットの本文や行の例は含めない（INTENT N3）。

## 結果の要約

固定コミットの Mozc 辞書と固定リビジョンの zenz-v2.5-dataset について、両サブセットから 3,000 行ずつ（シード付きバッファシャッフル、seed 20261213）を抽出し、ラティス構築と正解経路探索を行った。正解経路がラティス上に作れた割合は train_wikipedia.jsonl で 56.77%（1,703／3,000）、train_llm-jp-corpus-v3.jsonl で 67.40%（2,022／3,000）だった。同じ設定での再実行は同じ件数になる（T006 の再実行比較と今回の実行で件数が一致）。

捨てた理由（先勝ち 1 件）の最大は length_filter（正規化後の読みが 2〜60 文字の外）で、wikipedia 651 件（21.70%）、llm-jp 337 件（11.23%）。次が number_read_as_kana で wikipedia 376 件（12.53%）、llm-jp 293 件（9.77%）。latin_read_as_kana は wikipedia 91 件（3.03%）、llm-jp 196 件（6.53%）。数字・英字を含む行の合計は wikipedia 467 件（15.57%）、llm-jp 489 件（16.30%）で、数字変換と英字ノードを veto している限り、この 2 割弱は設計上落ちる。

辞書・正規化側の問題を示す oov_or_reading_error は wikipedia 163 件（5.43%）、llm-jp 142 件（4.73%）、読みに漢字が残る reading_has_kanji は 16 件（0.53%）と 10 件（0.33%）、normalization_problem は両方 0 件だった。SYNTHESIS「Still unknown」の ASCII・数字・漢字混入率はこの数字で測定済みになる。medium 信頼度だった正規化規則と identity ノード規則は、長さと数字・英字で落ちる行を除けば大半の行で正解経路を作れており、現時点で見直しを迫る水準ではない。

## 被覆率

実行: リポジトリ直下から `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && uv run python -m lattice_scorer.coverage --config configs/coverage.yaml --out-dir data/coverage'`（設定は `lattice_scorer/configs/coverage.yaml` のまま、2026-12-13）。以下は出力 `coverage.md` の表とメタデータをそのまま写したもの。

| subset | extracted | covered | coverage | length_filter | reading_has_kanji | number_read_as_kana | latin_read_as_kana | oov_or_reading_error | normalization_problem |
|---|---|---|---|---|---|---|---|---|---|
| train_wikipedia.jsonl | 3000 | 1703 | 56.77% | 651 | 16 | 376 | 91 | 163 | 0 |
| train_llm-jp-corpus-v3.jsonl | 3000 | 2022 | 67.40% | 337 | 10 | 293 | 196 | 142 | 0 |

メタデータ:

- sampling_method: buffered_shuffle
- seed: 20261213
- rows_per_subset: 3000
- buffer_size: 20000
- stride: 50
- mozc_commit: 40437a0731f6b358a5478b74f346e8c121c37342
- dataset_revision: 7d9c9ea36347b638a627c1d264da48ebc7eb38aa
- max_word_len: 16
- topk_per_span: 32
- unk_max_len: 8
- unk_pos_id: 1851
- unk_char_cost: 32767
- identity_cost: 32767
- unk_span_cost: 16383
- skipped_spelling_correction: 60

補足: 正規化表は `configs/normalization.yaml`、読み長の範囲は 2 以上 60 以下（両端を含む、正規化後のコードポイント数）。

## 次の判断点

1. length_filter の内訳（短すぎる／長すぎる）。最大の捨て理由で、wikipedia では 2 割を超える。M001 の集計は両者を区別しない。推奨: M002 の固定評価セット作成の前に、短い側と長い側を分けて数える集計を足して確かめる。長い側が大半なら、上限 60 を変えずに文分割で救うか、そのまま落とすかを M002 計画時に決める。
2. 数字・英字を含む行（約 16%）の扱い。数字変換・英字ノードはチャーター veto のため、これらの行は今後も落ちる。推奨: veto を維持し、M002 の固定評価セットとその被覆率はこれらを除いた母集団で定義し、除外率を評価レポートに併記する。
3. 被覆率のサブセット差（56.77% と 67.40%）。M002 の評価指標はサブセット別に出す前提だが、母集団の偏りが異なる。推奨: 評価セットは両サブセットから被覆された行を同数ずつ取り、サブセット別の指標を主に見る（合算値は参考扱い）。
4. `GoldDag.state_edges`（T005 で書面の Interface を超えて追加された任意フィールド）。推奨: M002 の CRF 分子計算で使うなら M002 のタスク契約に明記して採用し、使わないなら依存しない（wave-2 レビューの指摘）。
5. rocm extra。ユーザー裁定で M003 に先送り済み。推奨: 先送りを維持し、M003 の wave-1 スパイク（gfx1201 上の fused SDPA、`/opt/rocm` なしでの動作）で決める。
6. T002 AC4 の文言（`pos[0] == "BOS/EOS"`）と実装の 7 フィールド POS 文字列の不一致。推奨: 実装（id.def の文字列そのまま）を正とし、同じ契約を再利用するときに文言を直す。
7. 結合した全テスト（`uv run pytest`）は ship の project Verify で初めて通しで走る。推奨: ship で失敗した場合は patch wave で直し、M002 以降は wave レビューごとに全テストを走らせる運用を検討する。
