# Archive — 001-dict-lattice-coverage

Milestone: dict-lattice-coverage
Shipped: 2026-12-13
Final verdict: all criteria met; project verify passed
Waves: 3  Tasks: 8 done / 8 total  Review cycles used: 1/1/1
Carried forward: 9 DOCS-AUDIT ruling(s)

## Success criteria at ship

| Criterion | Verdict | Evidence |
|-----------|---------|----------|
| NixOS 上でリポジトリ直下から `nix develop -c` を前置して `lattice_scorer/` で `uv sync --extra cpu` が成功し、`uv run python -c "import torch, onnxruntime, datasets"` が終了コード 0 で終わる。失敗時はスキップせず非 0 で終わる。 | met | flake.nix, lattice_scorer/pyproject.toml, lattice_scorer/uv.lock |
| Mozc 辞書ダウンロードスクリプトを実行すると固定コミット `40437a0731f6b358a5478b74f346e8c121c37342` の 13 ファイルが取得され、全ファイルの sha256 がマニフェストと一致する。既存ファイルが 1 つでも改変されていると非 0 で失敗する。リポジトリに辞書ファイルは含まれない（判定範囲: HEAD の `git ls-files`、確認: `git ls-files \| grep -E 'dictionary0[0-9]\.txt\|connection_single_column\.txt\|(^\|/)id\.def\|(^\|/)segmenter\.def'`、不在の結果: 出力が空）。 | met | lattice_scorer/src/lattice_scorer/dict/fetch.py, lattice_scorer/src/lattice_scorer/dict/mozc_manifest.json, lattice_scorer/tests/test_fetch.py, .project/build/verify-ledger.jsonl (last entry) |
| 被覆率レポート CLI を `uv run` で実行すると、両サブセットそれぞれ数千件について、正解経路の被覆率と捨てた理由の件数内訳がサブセット別に出力され、抽出方法・シード・Mozc コミット・データセットリビジョン・枝刈り設定がレポートに記録される。同じ設定とシードで再実行すると同じ件数になる。 | met | lattice_scorer/src/lattice_scorer/coverage/, lattice_scorer/configs/coverage.yaml, lattice_scorer/tests/test_coverage.py, lattice_scorer/reports/M001-coverage.md, .gitignore:5 |
| `uv run pytest` が通り、ラティス構築と正解経路探索のテストは小さな手作りラティスの全経路総当たりと一致する。 | met | lattice_scorer/tests/test_lattice_build.py, lattice_scorer/tests/test_gold_path.py, .project/review/final-gap-1.md, .project/build/verify-ledger.jsonl (last entry) |
| `lattice_scorer_spec.md` の §6.1・§3・§8.2 が DOCS-AUDIT 10・11 の確認結果どおりに直っている。 | met | lattice_scorer_spec.md §3, §6.1, §8.2; .project/research/DOCS-AUDIT.md rows 10, 11; .project/tasks/T007-spec-fix-doc.md |
| M001 の結果要約と次の判断点の短い報告がある。 | met | lattice_scorer/reports/M001-coverage.md |

## Contents

- build/evidence.json
- build/verify-ledger.jsonl
- intent/INTENT.md
- plan/PLAN.md
- research/DOCS-AUDIT.md
- research/RESEARCH.md
- research/SYNTHESIS.md
- research/evidence-codebase.md
- research/evidence-domain.md
- research/evidence-pitfalls.md
- research/evidence-similar.md
- research/evidence-stack.md
- review/FINAL.md
- review/final-gap-1.md
- review/wave-1.cycle1.md
- review/wave-2.cycle1.md
- review/wave-3.cycle1.md
- tasks/T001-nix-devshell-uv-package.md
- tasks/T002-mozc-fetch-and-loader.md
- tasks/T003-dataset-streaming-sampling.md
- tasks/T004-reading-normalization.md
- tasks/T005-lattice-and-gold-path.md
- tasks/T006-coverage-report-cli.md
- tasks/T007-spec-fix-doc.md
- tasks/T008-milestone-report.md

## Notes

- none
