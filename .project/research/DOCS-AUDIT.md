# Docs Audit

<!-- Written by the docs auditor (/gsd-path-docs-audit or /gsd-path-inspect).
     Every verdict carries evidence; a verdict without evidence is a defect. -->

Repo root: /home/yuta/Documents/fluenz
Audited: 2026-12-13
Audited HEAD: d35ae54170080b4f21506b24db5382e46cb0bea0
Alignment mode: no

## Summary

| Verdict | Count |
|---------|-------|
| verified | 22 |
| stale | 0 |
| aspirational | 8 |
| unverifiable | 0 |
| descriptive docs (no testable claims) | 0 |

Worst drift: lattice_scorer_spec.md §4 still lists `model/`, `crf/`, `train.py`, `eval.py`, `export.py`, and `testvectors/`, none of which exist after M001; only the dictionary, lattice, data, and coverage parts of the spec are built (expected forward scope for M002+, already ruled fix-code).

## Doc: .claude/CLAUDE.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "@../AGENTS.md" | structure | verified | unchanged: .claude/CLAUDE.md:1; relative to `.claude/` resolves to repo-root AGENTS.md, present in `git ls-files` at d30c23e |
| "@../WORKFLOW.md" | structure | verified | unchanged: .claude/CLAUDE.md:2; relative to `.claude/` resolves to repo-root WORKFLOW.md, present in `git ls-files` at d30c23e |

## Doc: AGENTS.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "with `-B .gsd-path/status_runtime.py --repo <absolute-root>`" | config | verified | unchanged: AGENTS.md:86; `.gsd-path/status_runtime.py` tracked at d30c23e (`git ls-files`), header docstring "Launch the project status runtime across an atomic refresh handoff." |

## Doc: WORKFLOW.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "Project installs record the selected runtime in `.gsd-path/runtime.json` and keep a stable launcher at `.gsd-path/status_runtime.py`" | config | verified | unchanged: WORKFLOW.md:103-104; `.gsd-path/runtime.json` tracked with `"schema": "gsd-path/runtime/v1"`, `"version": "1.7.1"`; `.gsd-path/status_runtime.py` tracked at d30c23e |

## Doc: lattice_scorer/reports/M001-coverage.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "`nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && uv run python -m lattice_scorer.coverage --config configs/coverage.yaml --out-dir data/coverage'`" | command | verified | M001-coverage.md:15; ran in verify sidecar at d35ae54 → exit 0 in 28.5s, fetch printed "all files present and sha256-verified", CLI printed "train_llm-jp-corpus-v3.jsonl: covered 2022/3000" |
| Coverage table: wikipedia 3000/1703/56.77%, llm-jp 3000/2022/67.40%, with per-reason drop counts | feature | verified | M001-coverage.md:17-20; sidecar rerun `data/coverage/coverage.md` is byte-identical (`diff` → no output) to the primary's recorded `lattice_scorer/data/coverage/coverage.md`; `uv run pytest` test_milestone_report.py::test_subset_counts_consistent passed (sum invariant and percentages) |
| Metadata list (sampling_method … skipped_spelling_correction: 60, mozc_commit 40437a07…, dataset_revision 7d9c9ea3…) | config | verified | M001-coverage.md:24-38; same byte-identical rerun output; configs/coverage.yaml:8-49; dict/fetch.py:30 MOZC_COMMIT; data/stream.py:15 DATASET_REVISION; test_metadata_pins passed |
| "同じ設定での再実行は同じ件数になる" | feature | verified | M001-coverage.md:7; independent sidecar rerun at d35ae54 reproduced identical counts (diff of coverage.md empty) |
| Derived percentages and totals (length_filter 21.70%/11.23%, number 12.53%/9.77%, latin 3.03%/6.53%, digit+latin 467 (15.57%)/489 (16.30%), oov 5.43%/4.73%, kanji 0.53%/0.33%) | feature | verified | M001-coverage.md:9-11; arithmetic over table rows /3000: 651,376,91,467=376+91,163,16 and 337,293,196,489=293+196,142,10 all match to 2 decimals |
| "読み長の範囲は 2 以上 60 以下（両端を含む、正規化後のコードポイント数）", "正規化表は `configs/normalization.yaml`" | config | verified | M001-coverage.md:40; configs/coverage.yaml:27,31-33 (`normalization_table: configs/normalization.yaml`, min 2, max 60); coverage/classify.py:10-11 (inclusive, code points) |
| "`GoldDag.state_edges`（T005 で書面の Interface を超えて追加された任意フィールド）" and "rocm extra … M003 に先送り済み" | structure | verified | M001-coverage.md:47-48; lattice/gold.py:34 `state_edges: ... \| None = field(default=None ...)`; pyproject.toml `[project.optional-dependencies]` has only `cpu`, no rocm extra |

## Doc: lattice_scorer_spec.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "lattice_scorer/ pyproject.toml configs/ src/lattice_scorer/{dict,lattice,data,model,crf}/ train.py eval.py export.py tests/ testvectors/" | structure | aspirational | lattice_scorer_spec.md:45-60; `git ls-files` at d35ae54 has lattice_scorer/pyproject.toml, configs/, src/lattice_scorer/{dict,lattice,data,coverage}/, tests/; no model/, crf/, train.py, eval.py, export.py, testvectors/ |
| "Python 3.11+、パッケージ管理は uv" | config | verified | lattice_scorer_spec.md:35; lattice_scorer/pyproject.toml `requires-python = ">=3.11"`; lattice_scorer/uv.lock tracked; .python-version `3.12`; `uv sync --extra cpu` + `uv run pytest` in sidecar → 136 passed, 4 skipped |
| "Mozc 辞書からラティスを作る構築器（Python、学習・評価用）" (§5 dictionary loader, nodes, unknown-word nodes, top-k pruning) | feature | verified | lattice_scorer_spec.md:19,62-94; dict/loader.py:85-169 (dictionary, connection matrix, id.def); lattice/node.py:9-21 (start,end,surface,lid,rid,cost,is_unk; BOS/EOS id 0); lattice/build.py:89-128 (prefix lookup ≤max_word_len, top-k per span, 1-char hira/kata + whole-span katakana unk nodes ≤unk_max_len, never pruned); tests/test_lattice_build.py passed |
| "学習データ生成パイプライン（テキスト → 読み → ラティス → 正解経路）" (§6 streaming load, normalization, filter, gold-path DP, shard storage) | feature | aspirational | lattice_scorer_spec.md:20,107-126; streaming (data/stream.py:34-61 `streaming=True`), normalization (normalize.py, configs/normalization.yaml), filter + drop reasons (coverage/classify.py:1-23), gold-path DAG (lattice/gold.py:71-116) exist; §6.5 shard storage absent: `grep -rln "msgpack\|parquet\|shard" src tests` → no match |
| "モデル本体（PyTorch）" + "学習ループ（ラティスCRFの損失）" (§7, §8.1) | feature | aspirational | lattice_scorer_spec.md:21-22,128-178; no model/ or crf/ package, no train.py under src/lattice_scorer at d35ae54 (`ls src/lattice_scorer` → coverage data dict lattice normalize.py) |
| "`viterbi(lattice, scores) -> path`", "`nbest(lattice, scores, n) -> [path]`", "`marginals(lattice, scores)`" | feature | aspirational | lattice_scorer_spec.md:181-187; `grep -rn "def viterbi\|def nbest\|def marginals" src` → no match at d35ae54 |
| "`eval.py` で次を出す" (sentence accuracy, CER, boundary F1, calibration/ECE, threshold detach, coverage, latency) | feature | aspirational | lattice_scorer_spec.md:191-207; no eval.py at d35ae54; only the coverage metric exists (coverage/__main__.py) |
| "`cand_encoder.onnx`", "`scorer.onnx`", "`testvectors/*.json`" | feature | aspirational | lattice_scorer_spec.md:220-237; no export code, ONNX files, or testvectors/ tracked at d35ae54 |
| "小さな手作りラティスで全経路を総当たりした結果と一致するかをテストする" | feature | aspirational | lattice_scorer_spec.md:263; brute-force tests exist for lattice construction (tests/test_lattice_build.py:1-41) and gold path (tests/test_gold_path.py:1-28,135), but forward / Viterbi / marginals have neither code nor tests |
| "フィールドは `input`（読み）、`output`（表記）、`left_context`（左文脈、null のことがある）… `train_wikipedia.jsonl` と … `train_llm-jp-corpus-v3.jsonl` の2ファイル（2サブセット）" | integration | verified | lattice_scorer_spec.md:100; dataset card README.md at revision 7d9c9ea3 lines 34-36 (`input: str`, `output: str`, `left_context: Optional[str]` nullable); HF tree API at 7d9c9ea3 lists exactly train_llm-jp-corpus-v3.jsonl and train_wikipedia.jsonl; data/stream.py:16,43-49 |
| "`input` はカタカナだけでなく、記号・数字・空白も含む" | integration | verified | lattice_scorer_spec.md:101; card README.md:34 "入力のカタカナ文字列（記号、数字、空白などが含まれることがあります）" |
| "データセットは MeCab、ipadic-NEologd、jaconv を使って作られている" | integration | verified | lattice_scorer_spec.md:102; card README.md:62-68 acknowledgements list MeCab, ipadic-NEologd, jaconv |
| "`train_wikipedia.jsonl` は CC BY-SA 4.0、`train_llm-jp-corpus-v3.jsonl` は ODC-BY と Common Crawl の利用規約。バイト数では … 約89%" | integration | verified | lattice_scorer_spec.md:103; card README.md:44 (wikipedia CC BY-SA 4.0, 2024年2月), :48-49 (CC-MAIN-2023-40, ODC-BY + Common Crawl terms); HF tree sizes 32384375603 / (32384375603+4131415181) = 88.7% |
| "全体で数十 GB あるため、一括ダウンロード前提にしない" | integration | verified | lattice_scorer_spec.md:108; HF tree at 7d9c9ea3 → 36.5 GB total; data/stream.py:1-6,48 streaming only |
| "Mozc の `src/data/dictionary_oss/`（`dictionary0*.txt`、`connection_single_column.txt`、`id.def`）。`dictionary0*.txt` には省略可能な第6列 `SPELLING_CORRECTION` を持つ行がある" | integration | verified | lattice_scorer_spec.md:39; dict/mozc_manifest.json paths `src/data/dictionary_oss/{dictionary00..09.txt,connection_single_column.txt,id.def}` at commit 40437a07, fetched and sha256-verified in sidecar; `awk -F'\t' 'NF==6{print $6}'` over fetched dictionary0*.txt → 60 × SPELLING_CORRECTION only |
| "文節区切りルール：Mozc の `src/data/rules/segmenter.def`" | integration | verified | lattice_scorer_spec.md:40,187; dict/mozc_manifest.json entry `src/data/rules/segmenter.def` (sha256 faf14ec9…) downloaded and verified by `python -m lattice_scorer.dict.fetch` in sidecar |
| "最大長 `max_word_len`（既定 16）", "`unk_max_len`（既定 8）", "`topk_per_span`（既定 32）" | config | verified | lattice_scorer_spec.md:66,85,90; lattice/build.py:49-52 defaults 16/32/8; configs/coverage.yaml lattice block 16/32/8 |
| "一定割合（既定 20%）で、出力の先頭側を左文脈に移し…", "一定割合（既定 10%）で左文脈を空にする", "一定割合（既定 30%）で、読みの末尾を…切り詰め" (§6.3, §6.4 augmentation) | feature | aspirational | lattice_scorer_spec.md:116-123; no left-context truncation or augmentation code: `grep -rn "ctx_max_len\|left_context" src` hits only data/stream.py (Row field) and coverage reading pass-through |
| "M1 辞書とラティス：… zenz-v2.5-dataset の両サブセットから数千件ずつ取り、被覆率と、捨てた理由の内訳を報告する" | status | verified | lattice_scorer_spec.md:253; lattice_scorer/reports/M001-coverage.md tracked with 3000 rows per subset and per-reason counts; command reproduced in sidecar (see report section) |

## Descriptive docs

<!-- Every inventoried doc with no testable claims, one path per line.
     The union of this list and the Doc section paths must equal the frozen
     inventory exactly. -->

AGENTS.md and WORKFLOW.md are GSD Path's installed operating rules and SOP; their pipeline-internal and source-distribution claims (e.g. AGENTS.md "Distribution layout", `plugin.json`, `skills/`, `scripts/`) describe an excluded dependency and are out of scope. Only their application-install configuration claims were audited above.

## User rulings

<!-- Appended after the ruling walk (standalone runs). Verbatim, append-only.
     accept-drift rulings suppress the item in future audits.
     `planned: no` rows are the alignment queue: /gsd-path and /gsd-path-plan offer
     to absorb them until drained. When a ruling becomes a task, set
     planned to the task id — never delete the row. -->

| Queue # | Ruling | User's words | Planned |
|---------|--------|--------------|---------|
| 1 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 2 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 3 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 4 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 5 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 6 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | T001 |
| 7 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 8 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 9 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 10 | fix-doc | "3a" (2026-12-13: #10〜#11 は fix-doc、research で事実確認し違えば仕様書を直す) | T007 |
| 11 | fix-doc | "3a" (2026-12-13: #10〜#11 は fix-doc、research で事実確認し違えば仕様書を直す) | T007 |
| 12 | fix-code | "承認" (2026-12-13: M002 INTENT 確認の項目 10「DOCS-AUDIT #12 は fix-code、M003 の範囲」を承認) | no |

## Remediation queue

<!-- Every non-verified claim, classified. The user rules on this queue;
     the auditor never fixes anything.
     Numbers are unique and strictly increasing, not necessarily contiguous.
     A persisting row keeps its number; a new row takes a number above every
     prior queue number and every User rulings Queue #. Never reuse a retired
     number: a ruling stays bound to the item it was made for. -->

| # | Doc | Claim | Verdict | Class | Suggested action |
|---|-----|-------|---------|-------|------------------|
| 1 | lattice_scorer_spec.md | "lattice_scorer/ pyproject.toml configs/ src/lattice_scorer/{dict,lattice,data,model,crf}/ train.py eval.py export.py tests/ testvectors/" | aspirational | fix-code | Scaffold the package layout as part of the first milestone (spec is the build instruction) |
| 4 | lattice_scorer_spec.md | "学習データ生成パイプライン（テキスト → 読み → ラティス → 正解経路）" (§6 streaming load, normalization, filter, gold-path DP, shard storage) | aspirational | fix-code | Implement in spec milestones M1/M3 |
| 5 | lattice_scorer_spec.md | "モデル本体（PyTorch）" + "学習ループ（ラティスCRFの損失）" (§7, §8.1) | aspirational | fix-code | Implement in spec milestones M2/M3 |
| 6 | lattice_scorer_spec.md | "`viterbi(lattice, scores) -> path`", "`nbest(lattice, scores, n) -> [path]`", "`marginals(lattice, scores)`" | aspirational | fix-code | Implement in spec milestone M2 |
| 7 | lattice_scorer_spec.md | "`eval.py` で次を出す" (sentence accuracy, CER, boundary F1, calibration/ECE, threshold detach, coverage, latency) | aspirational | fix-code | Implement in spec milestones M2/M4 |
| 8 | lattice_scorer_spec.md | "`cand_encoder.onnx`", "`scorer.onnx`", "`testvectors/*.json`" | aspirational | fix-code | Implement in spec milestone M5 |
| 9 | lattice_scorer_spec.md | "小さな手作りラティスで全経路を総当たりした結果と一致するかをテストする" | aspirational | fix-code | Add brute-force comparison tests alongside lattice/CRF code |
| 12 | lattice_scorer_spec.md | "一定割合（既定 20%）で、出力の先頭側を左文脈に移し…", "一定割合（既定 10%）で左文脈を空にする", "一定割合（既定 30%）で、読みの末尾を…切り詰め" (§6.3, §6.4 augmentation) | aspirational | fix-code | Implement left-context truncation and augmentation with the training-data pipeline (spec M3) |
