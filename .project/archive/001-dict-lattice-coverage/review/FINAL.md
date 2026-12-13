# Final Review — fluenz M001 dict-lattice-coverage

Reviewed HEAD: ab2aad0ab084c4c4f44e50598d39059a042cfdf1
Overall verdict: pass

## Success criteria

### SC1 — NixOS 上でリポジトリ直下から `nix develop -c` を前置して `lattice_scorer/` で `uv sync --extra cpu` が成功し、`uv run python -c "import torch, onnxruntime, datasets"` が終了コード 0 で終わる。失敗時はスキップせず非 0 で終わる。

- **Verdict**: met
- **Surface**: `nix develop -c uv sync --extra cpu` 環境構築
- **Check**: Surface Walkthrough 1–4 in the verify sidecar (fresh checkout, no `lattice_scorer/.venv`): `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -c "import torch, onnxruntime, datasets"'`; then `uv run python -c "import sys, torch; print(sys.version_info[:2], torch.__version__)"`; then `uv run python -c "import nonexistent_module_xyz"`, each under `nix develop -c` from the repo root
- **Observed**: empty: `lattice_scorer/.venv` absent before step 1. loading: uv printed resolution/install lines (`+ torch…`, `+ tqdm==4.70.1`, …). success: Entry exit 0 and `lattice_scorer/.venv` created; step 3 printed `(3, 12) 2.15.0+cpu`, exit 0. error: step 4 printed `ModuleNotFoundError: No module named 'nonexistent_module_xyz'`, exit 1 (non-zero, no skip).
- **Reference**: flake.nix, lattice_scorer/pyproject.toml, lattice_scorer/uv.lock
- **Finding**: none
- **Fix direction**: none

### SC2 — Mozc 辞書ダウンロードスクリプトを実行すると固定コミット `40437a0731f6b358a5478b74f346e8c121c37342` の 13 ファイルが取得され、全ファイルの sha256 がマニフェストと一致する。既存ファイルが 1 つでも改変されていると非 0 で失敗する。リポジトリに辞書ファイルは含まれない（判定範囲: HEAD の `git ls-files`、確認: `git ls-files | grep -E 'dictionary0[0-9]\.txt|connection_single_column\.txt|(^|/)id\.def|(^|/)segmenter\.def'`、不在の結果: 出力が空）。

- **Verdict**: met
- **Surface**: Mozc 辞書ダウンロードスクリプト
- **Check**: Surface Walkthrough 1–4: `nix develop -c sh -c 'cd lattice_scorer && uv run python -m lattice_scorer.dict.fetch'` on a fresh checkout, re-run, re-run after appending one byte to `lattice_scorer/data/mozc/id.def`, then `git status --porcelain --untracked-files=all lattice_scorer/data` and the SC2 `git ls-files | grep -E …` absence check; held-out tests E2 and E3 run with `uv run pytest -v tests/test_fetch.py`
- **Observed**: empty→success: 13 lines `downloaded <file>` (dictionary00–09.txt, connection_single_column.txt, id.def, segmenter.def), `all files present and sha256-verified`, exit 0, 13 files in data/mozc. Re-run: 13 lines `verified <file>`, no download, exit 0. error: after tampering, `error: id.def: existing file … has sha256 0b60ec…, manifest expects 07a05a…; refusing to overwrite`, `error: 1 file(s) failed: id.def`, exit 1. `git status` on lattice_scorer/data: empty (git-ignored via `.gitignore:5:/lattice_scorer/data/`); `git ls-files | grep` absence check: empty output (grep exit 1), so N2 holds. Manifest pins commit `40437a0731f6b358a5478b74f346e8c121c37342` (mozc_manifest.json:2, fetch.py:30). Held-out E2 `test_e2_idempotent_rerun_and_mismatch` PASSED; held-out E3 `test_e3_interrupted_download_leaves_no_final_file[exc0]` and `[exc1]` PASSED; same tests passed within the recorded project Verify (139 passed, 1 skipped — the skip is test_coverage.py::test_real_report, not a held-out test).
- **Reference**: lattice_scorer/src/lattice_scorer/dict/fetch.py, lattice_scorer/src/lattice_scorer/dict/mozc_manifest.json, lattice_scorer/tests/test_fetch.py, .project/build/verify-ledger.jsonl (last entry)
- **Finding**: none
- **Fix direction**: none

### SC3 — 被覆率レポート CLI を `uv run` で実行すると、両サブセットそれぞれ数千件について、正解経路の被覆率と捨てた理由の件数内訳がサブセット別に出力され、抽出方法・シード・Mozc コミット・データセットリビジョン・枝刈り設定がレポートに記録される。同じ設定とシードで再実行すると同じ件数になる。

- **Verdict**: met
- **Surface**: 被覆率レポート CLI と出力レポート
- **Check**: Surface Walkthrough 1–5: after the Mozc fetch, `nix develop -c sh -c 'cd lattice_scorer && uv run python -m lattice_scorer.coverage --config configs/coverage.yaml --out-dir data/coverage'`, opened `data/coverage/coverage.md`, summed counts, read metadata, re-ran with `--out-dir data/coverage-rerun` and `cmp` on both files; held-out tests E4, E5, E6, E7, E8 run with `uv run pytest -v tests/test_coverage.py`; N3 judged by inspecting committed files (`git ls-files`, lattice_scorer/reports/M001-coverage.md, test fixtures) and coverage.json keys
- **Observed**: loading: per-subset progress lines (`train_llm-jp-corpus-v3.jsonl: 2500/3000 rows classified` …). success: exit 0; coverage.md rows `train_wikipedia.jsonl | 3000 | 1703 | 56.77% | 651 | 16 | 376 | 91 | 163 | 0` and `train_llm-jp-corpus-v3.jsonl | 3000 | 2022 | 67.40% | 337 | 10 | 293 | 196 | 142 | 0`; sums 1703+651+16+376+91+163+0=3000 and 2022+337+10+293+196+142+0=3000. Metadata: sampling_method buffered_shuffle, seed 20261213, rows_per_subset 3000, mozc_commit 40437a0731f6b358a5478b74f346e8c121c37342, dataset_revision 7d9c9ea36347b638a627c1d264da48ebc7eb38aa, pruning max_word_len 16 / topk_per_span 32 / unk_max_len 8. Re-run exit 0; `cmp` reported coverage.md and coverage.json identical (E9 / criterion SC3 idempotency). Held-out: E4 `test_e4_empty_and_all_dropped_subsets` PASSED (empty/all-dropped state); E5 `test_e5_length_filter_bounds` [0,1,2,3,59,60,61,100] all PASSED; E6 `test_e6_length_counts_normalized_codepoints` PASSED; E7 `test_e7_first_matching_reason_only` PASSED; E8 `test_e8_integer_counts_sum_to_extracted` PASSED. N3 (judgment): output is git-ignored (`.gitignore:5:/lattice_scorer/data/`, `git status` empty after runs); coverage.json holds only `metadata`, `reasons`, `subsets` with integer aggregates; the committed report lattice_scorer/reports/M001-coverage.md contains only aggregates and settings and states it omits dataset text; test fixtures use synthetic rows (e.g. `ヨミ{i}`/`表記{i}`, `記者2人`). No dataset body text is committed, satisfying N3's Detail.
- **Reference**: lattice_scorer/src/lattice_scorer/coverage/, lattice_scorer/configs/coverage.yaml, lattice_scorer/tests/test_coverage.py, lattice_scorer/reports/M001-coverage.md, .gitignore:5
- **Finding**: none
- **Fix direction**: none

### SC4 — `uv run pytest` が通り、ラティス構築と正解経路探索のテストは小さな手作りラティスの全経路総当たりと一致する。

- **Verdict**: met
- **Check**: Recorded project Verify output (`LATTICE_NETWORK_TESTS=1 uv run pytest`, not re-run); in the sidecar `nix develop -c sh -c 'cd lattice_scorer && uv run pytest -v -rs tests/test_fetch.py tests/test_coverage.py tests/test_gold_path.py tests/test_lattice_build.py'` for held-out E10 and E11 and the brute-force tests
- **Observed**: Project Verify: `collected 140 items`, `139 passed, 1 skipped in 8.49s`, exit 0 (skip: test_coverage.py::test_real_report needs LATTICE_COVERAGE_JSON). Sidecar run: `test_paths_equal_brute_force_unpruned[*]` (9 cases), `test_paths_equal_brute_force_pruned[*]` (9 cases), `test_random_dictionaries_match_brute_force`, `test_random_lattices_match_brute_force` PASSED; held-out E10 `test_e10_empty_reading` PASSED; held-out E11 `test_e11_all_equivalent_segmentations_kept` PASSED; 65 passed, 2 skipped (network/real-report gated).
- **Reference**: lattice_scorer/tests/test_lattice_build.py, lattice_scorer/tests/test_gold_path.py, .project/review/final-gap-1.md, .project/build/verify-ledger.jsonl (last entry)
- **Finding**: none
- **Fix direction**: none

### SC5 — `lattice_scorer_spec.md` の §6.1・§3・§8.2 が DOCS-AUDIT 10・11 の確認結果どおりに直っている。

- **Verdict**: met
- **Check**: Read §3, §6.1, §8.2 of lattice_scorer_spec.md at the reviewed HEAD against DOCS-AUDIT rows 10/11 and the confirmed facts in T007 Context; `grep -c "大部分は CC BY-SA 4.0"`; `git log --stat -- lattice_scorer_spec.md`
- **Observed**: `大部分は CC BY-SA 4.0` count 0. §6.1 names fields `input`/`output`/`left_context`（null のことがある）, files `train_wikipedia.jsonl` (CC BY-SA 4.0) and `train_llm-jp-corpus-v3.jsonl` (ODC-BY と Common Crawl の利用規約), 約89% byte share, input contains 記号・数字・空白, reading tools attributed to データセットカードの謝辞 (MeCab、ipadic-NEologd、jaconv). §3 lists `src/data/rules/segmenter.def` separately (not in dictionary_oss/) and notes optional 6th column `SPELLING_CORRECTION`. §8.2 references `src/data/rules/segmenter.def`. Only commit after initial is 8ad6d15 (T007), 7 insertions / 5 deletions.
- **Reference**: lattice_scorer_spec.md §3, §6.1, §8.2; .project/research/DOCS-AUDIT.md rows 10, 11; .project/tasks/T007-spec-fix-doc.md
- **Finding**: none
- **Fix direction**: none

### SC6 — M001 の結果要約と次の判断点の短い報告がある。

- **Verdict**: met
- **Check**: Read lattice_scorer/reports/M001-coverage.md at the reviewed HEAD and compared its table to the coverage.md produced in the SC3 walkthrough
- **Observed**: Report has `## 結果の要約` (coverage 56.77% / 67.40%, drop-reason breakdown), `## 被覆率` table and metadata identical in numbers to the sidecar run, and `## 次の判断点` with 7 numbered decision points each with a recommendation.
- **Reference**: lattice_scorer/reports/M001-coverage.md
- **Finding**: none
- **Fix direction**: none
