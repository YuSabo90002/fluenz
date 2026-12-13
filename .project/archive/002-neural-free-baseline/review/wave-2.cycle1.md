# Review — wave 2, cycle 1

Wave verdict: pass
Cycle: 1
Depth: full
Tasks reviewed: 2

Inspection mode: reconstructed product (verify sidecar at review base `b7a97f9c0a308d3f0d72b81729cbef716456f433`). Landing commit parents equal the recorded bases: `41ea3a2^` = `4d0070f` (T004 base), `a265f68^` = `acad11d` (T005 base). `git diff 41ea3a2 HEAD` and `git diff a265f68 HEAD` over each task's declared product files are empty in the sidecar, so the sidecar holds exactly each task patch for those paths. Both commits change only declared files plus the assigned task file; task-file hunks touch only `status`, `agent`, `base`, and append-only Log entries. No changes to `coverage/__main__.py`, `coverage/report.py`, `tests/test_coverage.py`, `.claude/`, `.gsd-path/`, `AGENTS.md`, or `WORKFLOW.md` between `4d0070f` and `a265f68`.

Evidence sources: recorded isolated Verify receipts `.git/gsd-path/dispatch/gsd-path-M002/T004/manual-2026-12-13T143952+0000/verify.json` (base `4d0070f`, exit 0) and `.git/gsd-path/dispatch/gsd-path-M002/T005/manual-2026-12-13T145437+0000/verify.json` (base `acad11d`, exit 0), the matching `.project/build/verify-ledger.jsonl` lines, and one focused surface walkthrough in this sidecar (the recorded T005 run did not print `eval.md` and its sidecar is gone): `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && uv run python -m lattice_scorer.evalset regenerate --config configs/evalset.yaml && uv run python eval.py --config configs/eval.yaml --mode neural-free --out-dir data/eval'` plus the error-state and coverage-CLI steps listed below.

## T004 — Refactor classify_row into a reusable row-preparation step and build, commit, regenerate, and check the fixed hash-partitioned eval set: pass

- ✅ T004/AC1 — recorded Verify (exit 0): `build --out-dir data/evalset-rebuild` then `diff -r data/evalset-rebuild evalsets/m002` passed (manifest.tsv and meta.json byte-identical, E10); `regenerate` twice then `cmp regen-a regen-b` passed (E10); `check --text regen-a` printed `overlap: 0`; `check_records` (`evalset/build.py:439-470`) recomputes the hash from `full_input`/`full_output`, requires manifest equality, `partition_of == "eval"`, and `is_train_row` False (E11). N3: manifest header is exactly `subset	row_index	content_hash	kind	cut_reading	cut_output` (no `input`/`output`/`left_context`); sidecar HEAD `git ls-files` lists no `.jsonl` under `lattice_scorer` and nothing under `lattice_scorer/data` (`.gitignore:5` ignores `/lattice_scorer/data/`).
- ✅ T004/AC2 — manifest tally: wikipedia 1272 full + 1228 partial, llm-jp 1289 full + 1211 partial (2,500 each, about half partial); `evalsets/m002/meta.json` `per_subset` records `extracted` 4455/3609, `covered` 2500/2500, `full`, `partial`.
- ✅ T004/AC3 — E9 held-out `test_e9_partial_cut_at_best_gold_boundary` (`tests/test_evalset.py:149-192`) passed in the recorded run (`test_evalset.py` 17 passed): cut at the best gold path's inner boundary, output cut from `state_edges` position (`東京|都|に` gives `(5, 2)`/`(6, 3)`), no inner boundary stays full, seeded choice. Code: `choose_cut`/`cut_candidates` (`evalset/build.py:144-163`), `_assert_cut` fails loudly naming subset/row_index (`build.py:246-271`).
- ✅ T004/AC4 — recorded Verify: `test_prepare_row.py` 23 passed (reason equality with `classify_row` for every reason), `test_coverage.py` passed unchanged (file untouched), and `cmp data/m001-rows data/m002-rows` passed. Re-observed in this sidecar: coverage CLI rows `3000 | 1703 | 56.77%` and `3000 | 2022 | 67.40%` with every reason column identical to `reports/M001-coverage.md`.
- ✅ T004/AC5 — `test_e11_duplicates_land_in_the_same_partition` and `test_e11_build_keeps_or_drops_duplicates_together` (`tests/test_evalset.py:111-146`) passed in the recorded run.
- ✅ T004/IF1, T004/IF2, T004/IF3, T004/IF4, T004/IF5, T004/IF6 — consumed unchanged from T001 (wave 1): `choose_cut` calls `best_gold_path(lattice, gold, neural_free_scores(lattice, connection, 1.0, 1.0))` and reads `(node, output position)` states (`build.py:159`); no CRF or gold module is modified.
- ✅ T004/IF7 — `PreparedRow` frozen dataclass with `(reason, original, reading, lattice, gold)` and the stated None rules; `prepare_row` keeps the M001 filter order verbatim and `classify_row` keeps its signature and returns `.reason` (diff of `coverage/classify.py`).
- ✅ T004/IF8 — `content_hash`, `EVAL_MODULUS = 32`, `partition_of`, `is_train_row` match the contract exactly (`evalset/partition.py:18-49`).
- ✅ T004/IF9 — `configs/evalset.yaml` sets manifest, meta, text, normalization table, filters, lattice; `test_config_loads_and_names_bad_keys` passed in the recorded run.
- ✅ T004/IF10 — manifest UTF-8, `\n` endings, exact header, sorted by `SUBSETS` order then `row_index` (`build.py:329-341`); full rows carry reading length and `len(output)`.
- ✅ T004/IF11 — meta.json holds `dataset_revision`, `mozc_commit`, `per_subset` with integer `extracted`, `covered`, `full`, `partial` (plus `streamed`).
- ✅ T004/IF12 — regenerated record keys are exactly the 11 `TEXT_KEYS` (`build.py:55-67, 410-424`); `input` is cut at `reading.offsets[cut_reading]`, `output` at `cut_output`.
- ✅ T004/IF13 — `build`/`regenerate`/`check` commands ran as specified in the recorded Verify; `test_cli_check_and_errors` (exit 2 with `error:`) passed.

Warnings (non-blocking):
- The T004 Verify clause was repaired by the orchestrator in checkpoint `4d0070f` (scoped `git ls-files lattice_scorer`); the SC3 search space (HEAD `git ls-files`) is still satisfied: the only tracked `.jsonl` files are the pipeline ledgers under `.project/`, which are not eval-set text.
- meta.json `extracted` counts eval-partition rows examined after the buffered shuffle (4455/3609), not rows streamed (`streamed` 303521/282403); this matches the contract wording "examined during selection".

## T005 — Add eval.py with neural-free scoring, the β=α scale fit, and core metrics per subset and full/partial input: pass

- ✅ T005/AC1 — recorded Verify (exit 0) ran `eval.py --mode neural-free --out-dir data/eval` and the real-output test (`LATTICE_EVAL_JSON`, `test_eval_cli.py` 10 passed, no skip). Re-observed in this sidecar: exit 0, `eval.md` has the exact `TABLE_HEADER`, five rows in contract order (wiki full 1272, wiki partial 1228, llm-jp full 1289, llm-jp partial 1211, all 5000) with two-decimal percentages, and metadata `mode: neural-free`, `mozc_commit`, `dataset_revision`, `beta: 0.0009`, `alpha: 0.0009`, `top_n: 10`, `evalset_manifest_sha256`, `runtime_seconds: 90.91`. Values equal the T005 Log (all: top1 64.16%, topN 84.32%, CER 8.07%, F1 97.67%).
- ✅ T005/AC2 — E5 held-out `test_e5_top_n_distinct_surfaces` (`tests/test_eval_metrics.py:70-89`) passed in the recorded run: 記者 and 記+者 count once, N grows until distinct surfaces found, default `top_n` 10.
- ✅ T005/AC3 — E6 held-out `test_e6_exact_match_and_codepoint_cer` passed in the recorded run: no normalization (`ＡＢＣ` ≠ `ABC`), code-point Levenshtein (`𠮷野家` vs `吉野家` = 1); CER = Σ distance / Σ gold chars in `CellTotals.metrics` (`evaluation/metrics.py:155`).
- ✅ T005/AC4 — E7 held-out `test_e7_boundary_f1_definition` passed in the recorded run; gold side uses `best_gold_path` boundaries via `path_boundaries` (`evaluation/__init__.py:282-284`), micro totals (`metrics.py:156-158`), no-boundary sentences add 0 to denominators.
- ✅ T005/AC5 — E8 held-out `test_e8_zero_count_cells_report_na` (`tests/test_eval_metrics.py:190-217`) passed in the recorded run: empty cells render `| train_wikipedia.jsonl | partial | 0 | n/a | ... |`.
- ✅ T005/AC6 — recorded Verify: `fit_scale --out-dir data/fit --check` printed `chosen: 0.0009 (scale.beta = 0.0009, scale.alpha = 0.0009)` and exited 0; dev rows come only from `is_train_row` rows (`fit_scale.py:59`); `test_fit_uses_training_rows_only_and_writes_grid` passed.
- ✅ T005/AC7 — re-observed in this sidecar: `--mode neural` exits 2 with `error: unknown --mode 'neural'; M002 accepts only neural-free`; with `eval.jsonl` moved aside, exit 2 with `error: eval-set text not found: .../data/evalset/m002/eval.jsonl`; recorded `test_cli_missing_mozc_and_bad_config_exit_2` passed; real-output test passed in the recorded run.
- ✅ T005/AC8 — `predict(lattice, scores, top_n)` takes only the lattice and scores (`evaluation/__init__.py:264-267`); `gold`, `output`, and `best_gold_path` appear only in `score_prediction` (`__init__.py:273-285`), called after prediction in `evaluate_record` (`__init__.py:310-316`).
- ✅ T005/IF1, T005/IF2, T005/IF3, T005/IF4, T005/IF5, T005/IF6, T005/IF7, T005/IF8, T005/IF9 — consumed unchanged from T001 (`nbest`, `best_gold_path`, `path_boundaries`, `neural_free_scores`; `log_partition`/`gold_log_partition` in `fit_scale.py:34,81`); a pathless lattice (wave-1 warning) cannot reach prediction because a record without a gold path exits 1 first (`__init__.py:311-313`), and `_distinct_nbest` raises on an empty N-best (`__init__.py:245-246`).
- ✅ T005/IF10, T005/IF11 — `load_segmenter(mozc_dir / "segmenter.def", mozc.pos)` and `segmenter.is_boundary` used for 区切り (`__init__.py:471-472`).
- ✅ T005/IF12, T005/IF13, T005/IF14, T005/IF15, T005/IF16, T005/IF17, T005/IF18 — consumed from T004: `load_evalset_config`, `read_manifest`, `parse_text`, `TEXT_KEYS`, meta.json `per_subset`; `load_inputs` checks record/manifest identity and pinned revision/commit (`__init__.py:360-392`); coverage column equals `covered / extracted` (2500/4455 = 56.12%, 2500/3609 = 69.27%, 5000/8064 = 62.00%, observed).
- ✅ T005/IF19 — eval command arguments `--config`, `--mode` (default and only `neural-free`), `--out-dir`, `--mozc-dir`; error exits observed above.
- ✅ T005/IF20 — `TABLE_HEADER` exact (`__init__.py:83-85`), separator line, five rows in order; coverage `all` row sums subsets.
- ✅ T005/IF21 — `METADATA_KEYS` exact order (`__init__.py:95-104`); `eval.md` lists them as `- key: value` (observed); `eval.json` holds rows and metadata (`render_json`).
- ✅ T005/IF22 — `configs/eval.yaml` holds `scale.beta = scale.alpha = 0.0009` and `top_n: 10`.

Warnings (non-blocking):
- `workers` (eval.yaml, `0` = all CPUs, forked pool) is beyond the written contract but does not violate it: the IF22 bullet says the file "holds" `scale` and `top_n` without excluding other keys, the Approach already allows fit settings there, results are order-stable (`imap`, `__init__.py:345`), and `test_cli_workers_do_not_change_results` passed. It is a required key, so a config without it exits 2.
- When `count > 0` but a cell has no boundaries, boundary ratios print `n/a` (division by zero); IF20 names `n/a` only for `count` 0. Not observed in the real run (all cells have boundaries); tighten wording if reused.
- `runtime_seconds` depends on worker count (16 CPUs here); it is a timing note, not a metric.

## Intent coverage

### SC2 — eval.py CLI をニューラルなしモードで固定評価セットに対して実行すると、文正解率 top-1／top-N、CER、区切り F1、被覆率が、サブセット別かつ途中入力／完全入力別に出力される。: pass
- ✅ Surface `eval.py CLI とベースライン評価レポート` walkthrough steps 1–5 in this sidecar: regenerate then `eval.py --mode neural-free` exit 0; `eval.md` header and five rows; per-subset full + partial = 2500 = meta.json `covered`; coverage = `covered / extracted`; metadata mode, Mozc commit `40437a07…`, dataset revision `7d9c9ea3…`, β = α = 0.0009 equal to `configs/eval.yaml`, `top_n: 10`, manifest sha256, runtime; `--mode neural` and missing `eval.jsonl` exit 2 with `error:`. Step 6 (M002 report) belongs to T006 in wave 3.
- ✅ Held-out E5 `test_e5_top_n_distinct_surfaces`, E6 `test_e6_exact_match_and_codepoint_cer`, E7 `test_e7_boundary_f1_definition`, E8 `test_e8_zero_count_cells_report_na`: passed in the T005 recorded Verify (`test_eval_metrics.py` 4 passed). E9 `test_e9_partial_cut_at_best_gold_boundary`: passed in the T004 recorded Verify.
- ✅ N2 (judgment): prediction uses only the full lattice and neural-free scores (`predict`, `__init__.py:264-267`); gold data enters only `score_prediction` for scoring and the gold side of 区切り F1 — no violation observed.

### SC3 — 固定評価セットは、行を特定するマニフェスト（サブセット、行番号、内容ハッシュ、完全入力か途中入力かと切り位置）としてコミットされ、本文は固定リビジョンから同じ内容に再生成される。検査コマンドは、全評価行が内容ハッシュによる評価用の分割に属し、学習用の分割関数が評価行をすべて除外することを確かめ、重なり 0 件を報告する。評価セットの本文はリポジトリに含まれない（判定範囲: HEAD の `git ls-files` とコミットされたマニフェストの列、確認: マニフェストに `input`・`output`・`left_context` の列がなく、`git ls-files` に評価セット本文のファイルがない、不在の結果: どちらも該当なし）。: pass
- ✅ Manifest committed with columns subset, row_index, content_hash, kind, cut_reading, cut_output; T004 recorded Verify: rebuild byte-identical (`diff -r`), regenerate twice byte-identical (`cmp`), `check` printed `overlap: 0` after verifying eval partition and `is_train_row` exclusion for all 5000 rows.
- ✅ Absence check over the stated search space: manifest header has no `input`, `output`, or `left_context` column; HEAD `git ls-files` (sidecar `b7a97f9`) contains no eval-set text file — the only `.jsonl` paths are `.project/build/verify-ledger.jsonl` and the M001 archive ledger (pipeline ledgers), and nothing under `lattice_scorer/data/`. Result: neither present (N3, criterion SC3).
- ✅ E10 (criterion SC3): byte-identical rebuild and regeneration in the recorded Verify; `test_e10_build_is_byte_identical` passed. E11 (criterion SC3): equal-content rows share hash and partition (`test_e11_*` passed; `check` overlap 0).

## Summary for orchestrator

- blocked findings: none
- repeat offenders: none
- warnings worth a human eye: T005 `workers` config key is an unlisted but compatible extension (results tested equal across worker counts; key is required); boundary columns show `n/a` for a nonzero-count cell with no boundaries, which the IF20 wording does not mention; T004 Verify scope repair at `4d0070f` still satisfies the SC3 absence search space.
