# Docs Audit

<!-- Written by the docs auditor (/gsd-path-docs-audit or /gsd-path-inspect).
     Every verdict carries evidence; a verdict without evidence is a defect. -->

Repo root: /home/yuta/Documents/fluenz
Audited: 2026-12-13
Audited HEAD: d30c23e75012080d20d891ae542d5bc6ac67fb54
Alignment mode: no

## Summary

| Verdict | Count |
|---------|-------|
| verified | 4 |
| stale | 0 |
| aspirational | 9 |
| unverifiable | 2 |
| descriptive docs (no testable claims) | 0 |

Worst drift: lattice_scorer_spec.md describes a full `lattice_scorer/` Python package (dictionary loader, lattice builder, CRF model, train/eval/export, tests, testvectors) but the repository at HEAD contains no product code at all; the spec is a forward instruction document, not a description of existing software.

## Doc: .claude/CLAUDE.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "@../AGENTS.md" | structure | verified | .claude/CLAUDE.md:1; relative to `.claude/` resolves to repo-root AGENTS.md, present in `git ls-files` at d30c23e |
| "@../WORKFLOW.md" | structure | verified | .claude/CLAUDE.md:2; relative to `.claude/` resolves to repo-root WORKFLOW.md, present in `git ls-files` at d30c23e |

## Doc: AGENTS.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "with `-B .gsd-path/status_runtime.py --repo <absolute-root>`" | config | verified | AGENTS.md:86; `.gsd-path/status_runtime.py` tracked at d30c23e (`git ls-files`), header docstring "Launch the project status runtime across an atomic refresh handoff." |

## Doc: WORKFLOW.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "Project installs record the selected runtime in `.gsd-path/runtime.json` and keep a stable launcher at `.gsd-path/status_runtime.py`" | config | verified | WORKFLOW.md:103-104; `.gsd-path/runtime.json` tracked with `"schema": "gsd-path/runtime/v1"`, `"version": "1.7.1"`; `.gsd-path/status_runtime.py` tracked at d30c23e |

## Doc: lattice_scorer_spec.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "lattice_scorer/ pyproject.toml configs/ src/lattice_scorer/{dict,lattice,data,model,crf}/ train.py eval.py export.py tests/ testvectors/" | structure | aspirational | lattice_scorer_spec.md:44-59; `git ls-files` at d30c23e lists only .claude/, .gitignore, .gsd-path/, AGENTS.md, WORKFLOW.md, lattice_scorer_spec.md outside installed skills; no `lattice_scorer/`, `pyproject.toml`, `tests/`, `testvectors/` |
| "Python 3.11+、パッケージ管理は uv" | config | aspirational | lattice_scorer_spec.md:35; no pyproject.toml or uv.lock tracked; only `.gitignore` lists `.venv/`, `__pycache__/` |
| "Mozc 辞書からラティスを作る構築器（Python、学習・評価用）" (§5 dictionary loader, nodes, unknown-word nodes, top-k pruning) | feature | aspirational | lattice_scorer_spec.md:19,61-93; `git ls-files \| grep '\.py$'` outside .claude/skills returns only .gsd-path/status_runtime.py |
| "学習データ生成パイプライン（テキスト → 読み → ラティス → 正解経路）" (§6 streaming load, normalization, filter, gold-path DP, shard storage) | feature | aspirational | lattice_scorer_spec.md:20,104-124; no product source tracked at d30c23e |
| "モデル本体（PyTorch）" + "学習ループ（ラティスCRFの損失）" (§7, §8.1) | feature | aspirational | lattice_scorer_spec.md:21-22,126-176; no product source tracked at d30c23e |
| "`viterbi(lattice, scores) -> path`", "`nbest(lattice, scores, n) -> [path]`", "`marginals(lattice, scores)`" | feature | aspirational | lattice_scorer_spec.md:179-184; no product source tracked at d30c23e |
| "`eval.py` で次を出す" (sentence accuracy, CER, boundary F1, calibration/ECE, threshold detach, coverage, latency) | feature | aspirational | lattice_scorer_spec.md:189-205; no eval.py tracked at d30c23e |
| "`cand_encoder.onnx`", "`scorer.onnx`", "`testvectors/*.json`" | feature | aspirational | lattice_scorer_spec.md:218-235; no export code, ONNX files, or testvectors/ tracked at d30c23e |
| "小さな手作りラティスで全経路を総当たりした結果と一致するかをテストする" | feature | aspirational | lattice_scorer_spec.md:261; no tests/ directory tracked at d30c23e |
| "`Miwa-Keita/zenz-v2.5-dataset`... Wikipedia（2024年2月アーカイブ）由来と、llm-jp-corpus-v3 の Common Crawl 由来（CC-MAIN-2023-40）の2サブセット... 大部分は CC BY-SA 4.0、llm-jp-corpus-v3 由来部分は ODC-BY" | integration | unverifiable | lattice_scorer_spec.md:37,98-101; external Hugging Face dataset card, not in repo; needs the dataset card / network fetch (research phase) |
| "Mozc の `src/data/dictionary_oss/`（`dictionary0*.txt`、`connection_single_column.txt`、`id.def`）" | integration | unverifiable | lattice_scorer_spec.md:39 (also `segmenter.def` at :185); no Mozc checkout in repo; needs a Mozc source tree at a pinned commit |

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
| 6 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 7 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 8 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 9 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 10 | fix-doc | "3a" (2026-12-13: #10〜#11 は fix-doc、research で事実確認し違えば仕様書を直す) || T007 |
| 11 | fix-doc | "3a" (2026-12-13: #10〜#11 は fix-doc、research で事実確認し違えば仕様書を直す) || T007 |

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
| 2 | lattice_scorer_spec.md | "Python 3.11+、パッケージ管理は uv" | aspirational | fix-code | Add pyproject.toml managed by uv with Python >=3.11 |
| 3 | lattice_scorer_spec.md | "Mozc 辞書からラティスを作る構築器（Python、学習・評価用）" (§5 dictionary loader, nodes, unknown-word nodes, top-k pruning) | aspirational | fix-code | Implement in spec milestone M1 |
| 4 | lattice_scorer_spec.md | "学習データ生成パイプライン（テキスト → 読み → ラティス → 正解経路）" (§6 streaming load, normalization, filter, gold-path DP, shard storage) | aspirational | fix-code | Implement in spec milestones M1/M3 |
| 5 | lattice_scorer_spec.md | "モデル本体（PyTorch）" + "学習ループ（ラティスCRFの損失）" (§7, §8.1) | aspirational | fix-code | Implement in spec milestones M2/M3 |
| 6 | lattice_scorer_spec.md | "`viterbi(lattice, scores) -> path`", "`nbest(lattice, scores, n) -> [path]`", "`marginals(lattice, scores)`" | aspirational | fix-code | Implement in spec milestone M2 |
| 7 | lattice_scorer_spec.md | "`eval.py` で次を出す" (sentence accuracy, CER, boundary F1, calibration/ECE, threshold detach, coverage, latency) | aspirational | fix-code | Implement in spec milestones M2/M4 |
| 8 | lattice_scorer_spec.md | "`cand_encoder.onnx`", "`scorer.onnx`", "`testvectors/*.json`" | aspirational | fix-code | Implement in spec milestone M5 |
| 9 | lattice_scorer_spec.md | "小さな手作りラティスで全経路を総当たりした結果と一致するかをテストする" | aspirational | fix-code | Add brute-force comparison tests alongside lattice/CRF code |
| 10 | lattice_scorer_spec.md | "`Miwa-Keita/zenz-v2.5-dataset`... Wikipedia（2024年2月アーカイブ）由来と、llm-jp-corpus-v3 の Common Crawl 由来（CC-MAIN-2023-40）の2サブセット... 大部分は CC BY-SA 4.0、llm-jp-corpus-v3 由来部分は ODC-BY" | unverifiable | NEEDS-USER | Confirm dataset structure, fields, and licenses against the Hugging Face dataset card during research |
| 11 | lattice_scorer_spec.md | "Mozc の `src/data/dictionary_oss/`（`dictionary0*.txt`、`connection_single_column.txt`、`id.def`）" | unverifiable | NEEDS-USER | Confirm file names/formats against a pinned Mozc commit during research; decide how the dictionary is obtained |
