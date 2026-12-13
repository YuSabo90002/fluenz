# Docs Audit

<!-- Written by the docs auditor (/gsd-path-docs-audit or /gsd-path-inspect).
     Every verdict carries evidence; a verdict without evidence is a defect. -->

Repo root: /home/yuta/Documents/fluenz
Audited: 2026-12-14
Audited HEAD: 7443f4ca47ddc250670c9a23cf791ec8c568e6a2
Alignment mode: no

## Summary

| Verdict | Count |
|---------|-------|
| verified | 43 |
| stale | 0 |
| aspirational | 6 |
| unverifiable | 1 |
| descriptive docs (no testable claims) | 0 |

Worst drift: lattice_scorer_spec.md says the neural-free mode "これが Mozc 相当のベースラインになる" and that M2 confirms "Mozc 相当の精度", but no comparison against the Mozc conversion engine exists and lattice_scorer/reports/M002-baseline.md explicitly recommends not calling the baseline Mozc-equivalent; model/, train.py, export.py, testvectors/ and §9 calibration/threshold/latency metrics remain unbuilt (forward scope, already ruled fix-code).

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
| "`nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && uv run python -m lattice_scorer.coverage --config configs/coverage.yaml --out-dir data/coverage'`" | command | verified | M001-coverage.md:15; ran in verify sidecar at 7443f4c → exit 0 in 24s, fetch printed "all files present and sha256-verified", CLI printed "train_llm-jp-corpus-v3.jsonl: covered 2022/3000" |
| Coverage table: wikipedia 3000/1703/56.77%, llm-jp 3000/2022/67.40%, with per-reason drop counts | feature | verified | M001-coverage.md:17-20; sidecar rerun at 7443f4c `data/coverage/coverage.md` is byte-identical (`diff` → no output) to the primary's recorded `lattice_scorer/data/coverage/coverage.md`; report lines 19-20 occur verbatim in it; `uv run pytest` (incl. test_milestone_report.py) → 228 passed, 4 skipped |
| Metadata list (sampling_method … skipped_spelling_correction: 60, mozc_commit 40437a07…, dataset_revision 7d9c9ea3…) | config | verified | M001-coverage.md:24-38; same byte-identical rerun output at 7443f4c; configs/coverage.yaml:8-49; dict/fetch.py:30 MOZC_COMMIT; data/stream.py:15 DATASET_REVISION |
| "同じ設定での再実行は同じ件数になる" | feature | verified | M001-coverage.md:7; independent sidecar rerun at 7443f4c (after classify.py refactor to `prepare_row`) reproduced identical counts (diff of coverage.md empty) |
| Derived percentages and totals (length_filter 21.70%/11.23%, number 12.53%/9.77%, latin 3.03%/6.53%, digit+latin 467 (15.57%)/489 (16.30%), oov 5.43%/4.73%, kanji 0.53%/0.33%) | feature | verified | unchanged: M001-coverage.md:9-11; arithmetic over table rows /3000: 651,376,91,467=376+91,163,16 and 337,293,196,489=293+196,142,10 all match to 2 decimals |
| "読み長の範囲は 2 以上 60 以下（両端を含む、正規化後のコードポイント数）", "正規化表は `configs/normalization.yaml`" | config | verified | M001-coverage.md:40; configs/coverage.yaml:27,31-33 (`normalization_table: configs/normalization.yaml`, min 2, max 60); coverage/classify.py:10-11 docstring (inclusive, code points) and `prepare_row` check `filters.min_len <= len(text) <= filters.max_len` at 7443f4c |
| "`GoldDag.state_edges`（T005 で書面の Interface を超えて追加された任意フィールド）" and "rocm extra … M003 に先送り済み" | structure | verified | unchanged: M001-coverage.md:47-48; lattice/gold.py:34 `state_edges: ... \| None = field(default=None ...)`; pyproject.toml `[project.optional-dependencies]` has only `cpu`, no rocm extra |

## Doc: lattice_scorer/reports/M002-baseline.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "`nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && uv run python -m lattice_scorer.evalset regenerate --config configs/evalset.yaml && uv run python eval.py --config configs/eval.yaml --mode neural-free --out-dir data/eval && uv run python -m lattice_scorer.crf.timing --out-dir data/timing'`" | command | verified | M002-baseline.md:19; ran in verify sidecar at 7443f4c → exit 0 in 145s; "wrote 5000 rows to …/data/evalset/m002/eval.jsonl", "wrote eval.json and eval.md to data/eval in 100.98 s", timing printed lengths 10/20/40/60 |
| Baseline eval table (5 rows: wikipedia full/partial, llm-jp full/partial, all 5000 64.16%/84.32%/8.07%/97.67%/62.00%) | feature | verified | M002-baseline.md:21-27; `diff` of report lines 21-27 against sidecar `data/eval/eval.md` lines 3-9 → identical |
| Eval metadata (mode neural-free, mozc_commit 40437a07…, dataset_revision 7d9c9ea3…, beta/alpha 0.0009, top_n 10, evalset_manifest_sha256 6105b451…, runtime_seconds 94.43) | config | verified | M002-baseline.md:31-38; sidecar eval.md metadata identical except runtime_seconds 100.98 (report line 80 states runtime_seconds is a worker-dependent timing record, not a metric); `sha256sum evalsets/m002/manifest.tsv` → 6105b4513bb3…a1af48 |
| Summary figures: top-1 64.16%, top-N 84.32%, CER 8.07%, boundary F1 97.67%; per-cell top-1 52.67/58.26/72.39/74.15%; CER 7.04–9.29%; F1 97.18–98.24% | feature | verified | M002-baseline.md:7-9,86; all match sidecar data/eval/eval.md rows |
| "`uv run python -m lattice_scorer.evaluation.fit_scale --config configs/eval.yaml --out-dir data/fit`（`--check` で設定値との一致を確認）… 0.0009 で最大（-3092.5665、隣の 0.0008 は -3152.2549、0.001 は -3133.8575）" | command | verified | M002-baseline.md:42; ran with `--check` in sidecar → "chosen: 0.0009 (scale.beta = 0.0009, scale.alpha = 0.0009)", exit 0; data/fit/fit.md:8-10 shows -3152.2549 / -3092.5665 (chosen) / -3133.8575; configs/eval.yaml scale.beta/alpha 0.0009, fit grid of 12 points, 200 rows/subset, seed 20261213, buffer_size 1000 |
| Committed eval set is only `evalsets/m002/manifest.tsv` and `meta.json`; text regenerated into git-ignored `data/evalset/m002/eval.jsonl` | structure | verified | M002-baseline.md:46; `git ls-files lattice_scorer/evalsets` → exactly manifest.tsv, meta.json; .gitignore:5 `/lattice_scorer/data/`; regenerate wrote 5000 rows to that path in sidecar |
| Eval-set table: wikipedia extracted 4455 / covered 2500 / full 1272 / partial 1228; llm-jp 3609 / 2500 / 1289 / 1211 | feature | verified | M002-baseline.md:48-51; evalsets/m002/meta.json per_subset entries identical; full counts match eval.md full/partial rows |
| Partition rule: sha256 of normalized_reading + "\x00" + output, first 8 hex digits mod 32 == 0 → eval; buffered shuffle buffer_size 5000 seed 20261213, 2,500 rows per subset | config | verified | M002-baseline.md:55-57; evalsets/m002/meta.json `partition.rule`, `eval_modulus: 32`, `selection` {buffered_shuffle, 5000, 20261213}, `rows_per_subset: 2500`; configs/evalset.yaml selection block |
| "`uv run python -m lattice_scorer.evalset check --config configs/evalset.yaml` … `overlap: 0` を出力した" | command | verified | M002-baseline.md:59; ran in sidecar after regenerate → "overlap: 0", exit 0 |
| Timing table (nodes 444/832/1649/2463, edges 17384/30389/62958/96175, batch 8, max_rel_log_z_diff ≤ 3.916e-15, batched forward < 1 ms at length 60; torch 2.15.0+cpu, threads 8) | feature | verified | M002-baseline.md:63-74,78; sidecar data/timing/timing.md: identical nodes/edges/batch_size/max_rel_log_z_diff/metadata; ms columns are per-run medians and differ within host noise (len 60 batched 0.622 vs 0.749, reference forward 18.387 vs 18.725) |
| "バッチ化 forward は参照実装の forward より約 21〜27 倍速く" / "約 25 倍速い" | feature | verified | M002-baseline.md:11,78; claim describes the recorded run; sidecar rerun ratios 21.2× (len 10) to 29.6× (len 60), same order; batched.py:64 `DTYPE = torch.float32` vs reference float64 (timing.py:23) |
| Judgment point 7: segmenter pattern `*` → `[^,]+`, `re.match` prefix over the whole POS string | feature | verified | M002-baseline.md:89; segmenter.py:12-24 docstring and implementation; tests/test_segmenter.py passed (228 passed) |
| Judgment point 8: reference `viterbi` raises `ValueError` on a lattice with no BOS→EOS path, `nbest` returns empty | feature | verified | M002-baseline.md:90; crf/reference.py:207-219 (`raise ValueError("lattice has no BOS->EOS path")`; `nbest` returns `_lattice_kbest` result unchecked) |
| Judgment point 6: boundary metrics are `n/a` only when the denominator is 0 | feature | verified | M002-baseline.md:88; evaluation/metrics.py:15-16 ("a ratio whose denominator is 0 is also `n/a`"), :148 |

## Doc: lattice_scorer_spec.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "lattice_scorer/ pyproject.toml configs/ src/lattice_scorer/{dict,lattice,data,model,crf}/ train.py eval.py export.py tests/ testvectors/" | structure | aspirational | lattice_scorer_spec.md:45-60; `git ls-files lattice_scorer` at 7443f4c has pyproject.toml, configs/, src/lattice_scorer/{dict,lattice,data,crf,coverage,evalset,evaluation}/, tests/, and eval.py at lattice_scorer/eval.py (not under src/lattice_scorer/); no model/, train.py, export.py, testvectors/ |
| "Python 3.11+、パッケージ管理は uv" | config | verified | lattice_scorer_spec.md:35; lattice_scorer/pyproject.toml `requires-python = ">=3.11"`; lattice_scorer/uv.lock tracked; .python-version `3.12`; `uv sync --extra cpu` + `uv run pytest -q` in sidecar at 7443f4c → 228 passed, 4 skipped (CPython 3.12.13) |
| "Mozc 辞書からラティスを作る構築器（Python、学習・評価用）" (§5 dictionary loader, nodes, unknown-word nodes, top-k pruning) | feature | verified | unchanged: lattice_scorer_spec.md:19,62-94; dict/loader.py:85-169 (dictionary, connection matrix, id.def); lattice/node.py:9-21 (start,end,surface,lid,rid,cost,is_unk; BOS/EOS id 0); lattice/build.py:89-128 (prefix lookup ≤max_word_len, top-k per span, 1-char hira/kata + whole-span katakana unk nodes ≤unk_max_len, never pruned); tests/test_lattice_build.py passed |
| "学習データ生成パイプライン（テキスト → 読み → ラティス → 正解経路）" (§6 streaming load, normalization, filter, gold-path DP, shard storage) | feature | aspirational | lattice_scorer_spec.md:20,107-126; streaming (data/stream.py:34-61), normalization (normalize.py), filter + drop reasons and reusable `prepare_row` (coverage/classify.py:1-27,127-166 at 7443f4c), gold-path DAG (lattice/gold.py) exist; §6.5 shard storage absent: `grep -rln "msgpack\|parquet\|shard" src tests eval.py` → no match |
| "モデル本体（PyTorch）" + "学習ループ（ラティスCRFの損失）" (§7, §8.1) | feature | aspirational | lattice_scorer_spec.md:21-22,128-178; CRF loss exists (crf/batched.py:348 `crf_loss`) but no model/ package (encoder, candidate encoder, scorer) and no train.py at 7443f4c (`git ls-files` above) |
| "`viterbi(lattice, scores) -> path`", "`nbest(lattice, scores, n) -> [path]`", "`marginals(lattice, scores)`" (node marginals, boundary probability, first-bunsetsu candidate list) | feature | verified | lattice_scorer_spec.md:180-186; crf/reference.py:207 `viterbi`, :215 `nbest`, :285 `marginals(lattice, scores, is_boundary)` returning `Marginals` with `node`, `boundary`, `first_segment[(end, surface)]` (reference.py:50-64); tests/test_crf_reference.py passed |
| "バッチ化：ノードを平坦化し、(バッチ, 位置) でまとめて処理する" + forward DP for numerator and denominator in log space | feature | verified | lattice_scorer_spec.md:175-178; crf/batched.py:36,157 `pack_lattices`, :204 `pack_gold`, :334 `batched_log_partition`, :340 `batched_gold_log_partition`, :348 `crf_loss`; tests/test_crf_batched.py passed; timing max_rel_log_z_diff ≤ 3.916e-15 vs float64 reference |
| "アブレーション用に「ニューラルなし」のモードを用意する（`node_score = -β * mozc_cost` だけ）" | feature | verified | lattice_scorer_spec.md:166; crf/scores.py:33 `neural_free_scores(lattice, connection, beta, alpha)`; eval.py `--mode neural-free` ran in sidecar |
| "これが Mozc 相当のベースラインになる" / "M2 … （Mozc 相当の精度が出ることを確認する）" | status | unverifiable | lattice_scorer_spec.md:166,254; no comparison against the Mozc conversion engine exists in the repo; lattice_scorer/reports/M002-baseline.md:13,84 states Mozc itself was not built or compared and recommends not writing "Mozc と同等" — doc-vs-doc contradiction; would need a run of Mozc's converter on the fixed eval set |
| "文節化 … v0 では簡易実装でもよいが、その場合はルールの出典と差分をコメントに残すこと" | feature | verified | lattice_scorer_spec.md:187; segmenter.py:1-30 names source (segmenter.def/id.def at Mozc 40437a07, gen_segmenter_code.py) and lists "Differences from Mozc's segmenter" |
| "`eval.py` で次を出す" (sentence accuracy, CER, boundary F1, calibration/ECE, threshold detach, coverage, latency) | feature | aspirational | lattice_scorer_spec.md:191-203; lattice_scorer/eval.py exists and sidecar eval.md outputs top1, topN, CER, boundary P/R/F1, coverage; no calibration/ECE, threshold-detach, or onnxruntime latency output (`grep -rn "ece\b\|reliab\|threshold\|latency" src/lattice_scorer/evaluation eval.py` → no match) |
| "評価セットは学習と重ならない文から 5,000 文程度を固定する。途中入力サンプルと完全入力サンプル、Wikipedia 由来と Common Crawl 由来を分けて集計する" | feature | verified | lattice_scorer_spec.md:206; evalsets/m002/manifest.tsv + meta.json (2×2500 rows); `evalset check` → overlap: 0; eval.md has subset × full/partial cells |
| "評価セットは sweet-ime 側のベンチでも同じものを使えるよう JSONL（左文脈・読み・正解表記）で書き出す" | feature | verified | lattice_scorer_spec.md:207; evalset/build.py:418-420,429 writes JSONL records with `input`, `output`, `left_context`; `evalset regenerate` wrote 5000 rows to data/evalset/m002/eval.jsonl in sidecar |
| "`cand_encoder.onnx`", "`scorer.onnx`", "`testvectors/*.json`" | feature | aspirational | lattice_scorer_spec.md:220-237; no export code, ONNX files, or testvectors/ tracked at 7443f4c (`git ls-files` above; `grep -rln onnx src` → no match) |
| "小さな手作りラティスで全経路を総当たりした結果と一致するかをテストする" | feature | verified | lattice_scorer_spec.md:263; brute-force tests for lattice build (tests/test_lattice_build.py), gold path (tests/test_gold_path.py:28,135), forward/Viterbi/marginals (tests/test_crf_reference.py:167,230,249,256), batched forward (tests/test_crf_batched.py:155,171); all passed in sidecar |
| "フィールドは `input`（読み）、`output`（表記）、`left_context`（左文脈、null のことがある）… `train_wikipedia.jsonl` と … `train_llm-jp-corpus-v3.jsonl` の2ファイル（2サブセット）" | integration | verified | unchanged: lattice_scorer_spec.md:100; dataset card README.md at revision 7d9c9ea3 lines 34-36 (`input: str`, `output: str`, `left_context: Optional[str]` nullable); HF tree API at 7d9c9ea3 lists exactly train_llm-jp-corpus-v3.jsonl and train_wikipedia.jsonl; data/stream.py:16,43-49 |
| "`input` はカタカナだけでなく、記号・数字・空白も含む" | integration | verified | unchanged: lattice_scorer_spec.md:101; card README.md:34 "入力のカタカナ文字列（記号、数字、空白などが含まれることがあります）" |
| "データセットは MeCab、ipadic-NEologd、jaconv を使って作られている" | integration | verified | unchanged: lattice_scorer_spec.md:102; card README.md:62-68 acknowledgements list MeCab, ipadic-NEologd, jaconv |
| "`train_wikipedia.jsonl` は CC BY-SA 4.0、`train_llm-jp-corpus-v3.jsonl` は ODC-BY と Common Crawl の利用規約。バイト数では … 約89%" | integration | verified | unchanged: lattice_scorer_spec.md:103; card README.md:44 (wikipedia CC BY-SA 4.0, 2024年2月), :48-49 (CC-MAIN-2023-40, ODC-BY + Common Crawl terms); HF tree sizes 32384375603 / (32384375603+4131415181) = 88.7% |
| "全体で数十 GB あるため、一括ダウンロード前提にしない" | integration | verified | unchanged: lattice_scorer_spec.md:108; HF tree at 7d9c9ea3 → 36.5 GB total; data/stream.py:1-6,48 streaming only |
| "Mozc の `src/data/dictionary_oss/`（`dictionary0*.txt`、`connection_single_column.txt`、`id.def`）。`dictionary0*.txt` には省略可能な第6列 `SPELLING_CORRECTION` を持つ行がある" | integration | verified | unchanged: lattice_scorer_spec.md:39; dict/mozc_manifest.json paths `src/data/dictionary_oss/{dictionary00..09.txt,connection_single_column.txt,id.def}` at commit 40437a07, fetched and sha256-verified in sidecar; `awk -F'\t' 'NF==6{print $6}'` over fetched dictionary0*.txt → 60 × SPELLING_CORRECTION only |
| "文節区切りルール：Mozc の `src/data/rules/segmenter.def`" | integration | verified | unchanged: lattice_scorer_spec.md:40,187; dict/mozc_manifest.json entry `src/data/rules/segmenter.def` (sha256 faf14ec9…) downloaded and verified by `python -m lattice_scorer.dict.fetch` in sidecar |
| "最大長 `max_word_len`（既定 16）", "`unk_max_len`（既定 8）", "`topk_per_span`（既定 32）" | config | verified | unchanged: lattice_scorer_spec.md:66,85,90; lattice/build.py:49-52 defaults 16/32/8; configs/coverage.yaml lattice block 16/32/8 |
| "一定割合（既定 20%）で、出力の先頭側を左文脈に移し…", "一定割合（既定 10%）で左文脈を空にする", "一定割合（既定 30%）で、読みの末尾を…切り詰め" (§6.3, §6.4 augmentation) | feature | aspirational | lattice_scorer_spec.md:116-123; no left-context truncation or augmentation code at 7443f4c: `grep -rn "ctx_max_len\|left_context" src` hits only data/stream.py (Row field) and evalset/build.py:64,420,467 (pass-through into eval JSONL); M002 partial-input cut in evalset/build.py is eval-set construction, not training augmentation |
| "M1 辞書とラティス：… zenz-v2.5-dataset の両サブセットから数千件ずつ取り、被覆率と、捨てた理由の内訳を報告する" | status | verified | lattice_scorer_spec.md:253; lattice_scorer/reports/M001-coverage.md tracked at 7443f4c with 3000 rows per subset and per-reason counts; its command rerun in sidecar at 7443f4c → exit 0, coverage.md byte-identical to the recorded one |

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
| 13 | fix-doc | "fix-doc を M003 で (推奨)" (2026-12-14: M003 INTENT 確認) | no |

## Remediation queue

<!-- Every non-verified claim, classified. The user rules on this queue;
     the auditor never fixes anything.
     Numbers are unique and strictly increasing, not necessarily contiguous.
     A persisting row keeps its number; a new row takes a number above every
     prior queue number and every User rulings Queue #. Never reuse a retired
     number: a ruling stays bound to the item it was made for. -->

| # | Doc | Claim | Verdict | Class | Suggested action |
|---|-----|-------|---------|-------|------------------|
| 1 | lattice_scorer_spec.md | "lattice_scorer/ pyproject.toml configs/ src/lattice_scorer/{dict,lattice,data,model,crf}/ train.py eval.py export.py tests/ testvectors/" | aspirational | fix-code | Add model/, train.py (M003), export.py and testvectors/ (M5); crf/ and eval.py now exist (eval.py at lattice_scorer/ root, spec §4 is a 目安) |
| 4 | lattice_scorer_spec.md | "学習データ生成パイプライン（テキスト → 読み → ラティス → 正解経路）" (§6 streaming load, normalization, filter, gold-path DP, shard storage) | aspirational | fix-code | Add §6.5 shard storage with the M003 training-data pipeline (reuse `prepare_row`) |
| 5 | lattice_scorer_spec.md | "モデル本体（PyTorch）" + "学習ループ（ラティスCRFの損失）" (§7, §8.1) | aspirational | fix-code | Implement model/ and train.py in spec milestone M3 (crf_loss already exists) |
| 7 | lattice_scorer_spec.md | "`eval.py` で次を出す" (sentence accuracy, CER, boundary F1, calibration/ECE, threshold detach, coverage, latency) | aspirational | fix-code | Add calibration/ECE, threshold-detach, and latency outputs in spec milestones M4/M5 |
| 8 | lattice_scorer_spec.md | "`cand_encoder.onnx`", "`scorer.onnx`", "`testvectors/*.json`" | aspirational | fix-code | Implement in spec milestone M5 |
| 12 | lattice_scorer_spec.md | "一定割合（既定 20%）で、出力の先頭側を左文脈に移し…", "一定割合（既定 10%）で左文脈を空にする", "一定割合（既定 30%）で、読みの末尾を…切り詰め" (§6.3, §6.4 augmentation) | aspirational | fix-code | Implement left-context truncation and augmentation with the training-data pipeline (spec M3) |
| 13 | lattice_scorer_spec.md | "これが Mozc 相当のベースラインになる" / "M2 … （Mozc 相当の精度が出ることを確認する）" | unverifiable | NEEDS-USER | Decide: reword spec to "Mozc のコストモデルによる最小コスト経路ベースライン" (per M002 report judgment point 1) or schedule a direct Mozc-engine comparison |
