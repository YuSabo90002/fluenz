# Review — wave 2, cycle 1

Wave verdict: pass
Cycle: 1
Depth: full
Tasks reviewed: 4

Inspection mode: reconstructed product — verify sidecar at review base 6682a521c290dab42a02f4f744673505d1165329. For every product file each landing commit touches (T004 8f264de, T005 3b6ca15, T006 6898c57, T007 8ad6d15), `git rev-parse <commit>:<path>` equals `git rev-parse HEAD:<path>` in the sidecar, and the four tasks touch disjoint files, so each task's product equals its recorded base plus only its own patch for its declared files. T004's landing parent (7d6d00e) differs from its recorded base (a9f4531) only by T007's `lattice_scorer_spec.md` and `.project/` files, disjoint from T004's files. Verify evidence: orchestrator isolated receipts `.git/gsd-path/dispatch/gsd-path-M001/<task>/manual-*/verify.json` (exit_code 0, base matching each task file) and the task Log entries. Task Verify commands and project Verify were not re-run.

## T004 — Implement the config-driven reading normalizer with a normalized-to-original offset map: pass

- ✅ T004/AC1 — `tests/test_normalize.py:54-59` asserts `ゔぁいおりんか月け所ーー` with identity offsets; `:65-69` asserts `normalize("〜").text == normalize("～").text` (both `~` after the width fold, same function for keys via `normalize_key`); receipt T004 `29 passed`.
- ✅ T004/AC2 — `tests/test_normalize.py:71-76` `ｶﾞｷﾞ` → `がぎ`, offsets `(0, 2, 4)`; `:85-91` combining U+3099 after か → `が`, offsets `(0, 2)`; receipt `29 passed`.
- ✅ T004/AC3 — `tests/test_normalize.py:100-111` `ＡＢＣ１２３` → `ABC123`, `、。・①㍍` unchanged; no NFKC call in `normalize.py` (rules only from `configs/normalization.yaml`); receipt `29 passed`.
- ✅ T004/AC4 — `tests/test_normalize.py:133-157` edits a `tmp_path` copy of the yaml (mapping and removed step) and observes changed output; `:117-124` asserts `normalize_key(k) == normalize(k).text` for every `INPUTS` entry; receipt `29 passed`.
- ✅ T004/IF1, T004/IF2 — consumed unchanged from T001: receipt runs `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu ...'`, installs editable `lattice-scorer==0.1.0` with `torch==2.15.0+cpu`; T004 diff adds no dependency (no `pyproject.toml`/`uv.lock` change).
- ✅ T004/IF3 — `normalize.py:30-40` frozen dataclass `NormalizedReading(text, offsets)`; offsets built in `normalize.py:159-164` with `len == len(text)+1`, `[0]==0`, `[-1]==len(original)`; invariants checked by `check_offsets` in the parametrized test.
- ✅ T004/IF4 — `normalize.py:150-175`: `load_normalizer(path=DEFAULT_RULES_PATH) -> Normalizer`, `Normalizer.normalize(original) -> NormalizedReading`, `normalize_key(key) == normalize(key).text`; `DEFAULT_RULES_PATH` is `lattice_scorer/configs/normalization.yaml` (`test_default_path_is_config_file`). The optional default argument keeps the contract's call shape.

Warnings (non-blocking):
- none

## T005 — Build reading lattices with unknown and identity nodes and top-k pruning, and find the gold-path DAG, checked against brute force: pass

- ✅ T005/AC1 — receipt T005: `test_lattice_build.py 28 passed`, `test_gold_path.py 7 passed`, then full `uv run pytest` `109 passed, 3 skipped` (skips are network/Mozc-data gated). `test_lattice_build.py:129-160` compares lattice path multisets to an in-file brute-force segmentation (unpruned, pruned, seeded random dictionaries); `test_gold_path.py:28-61,140-158` compares `GoldDag.paths()`, `node_ids`, `edges` to an exhaustive brute-force path walk over 300 random lattices.
- ✅ T005/AC2 — `test_e10_empty_reading` (`test_gold_path.py:76-84`): empty reading gives 2 nodes, single path `(0, 1)`; `gold_paths` is `None` for `記` and ` `; `gold.py` rejects EOS unless `q == m`. Recorded passing in receipt T005.
- ✅ T005/AC3 — `test_e11_all_equivalent_segmentations_kept` (`test_gold_path.py:87-92`): gold surfaces equal `{("記者",), ("記", "者")}`; recorded passing.
- ✅ T005/AC4 — `build.py:117-119` emits exactly one identity node per non-kana start with surface `original[offsets[start]:offsets[start+1]]`, `is_unk=1`, `lid=rid=unk_pos_id`; `test_identity_node_keeps_original_fullwidth_paren` and `test_identity_node_after_halfwidth_kana_offset` recorded passing.
- ✅ T005/AC5 — `build.py:103-106` keeps `sorted(found, key=cost)[:topk_per_span]` per span; unknown nodes appended unpruned (`build.py:108-116`); `test_topk_keeps_lowest_cost_dictionary_and_all_unknown` and `test_gold_after_topk_pruning` recorded passing.
- ✅ T005/IF1 — `DictEntry` consumed unchanged from T002 (`lattice_scorer/dict/loader.py`), not modified by this diff.
- ✅ T005/IF2 — `NormalizedReading` consumed unchanged from T004; `build.py:_check_reading` enforces its invariants.
- ✅ T005/IF3 — `node.py:8-21` frozen `Node(start, end, surface, lid, rid, cost, is_unk)`; `Lattice.reading`, `Lattice.nodes` with BOS `Node(0,0,"",0,0,0,0)` and EOS `Node(n,n,"",0,0,0,0)` validated in `node.py:39-44`; `starting_at`/`ending_at` return index lists (`node.py:65-69`); `test_bos_eos_and_index_methods` recorded passing.
- ✅ T005/IF4 — `build.py:44-52` `LatticeConfig(unk_pos_id, max_word_len=16, topk_per_span=32, unk_max_len=8, unk_char_cost=32767, identity_cost=32767, unk_span_cost=32767 // 2)` with `MOZC_K_MAX_COST = 32767` cited to Mozc `src/converter/immutable_converter.cc:87`; `build_lattice(reading, original, entries, config) -> Lattice` (`build.py:86-91`); `test_config_defaults_follow_mozc` recorded passing.
- ✅ T005/IF5 — `gold.py:22-36` frozen `GoldDag(node_ids: frozenset[int], edges: frozenset[tuple[int, int]])` with `paths()` and `gold_paths(lattice, output) -> GoldDag | None` (`gold.py:76-116`). The extra trailing field `state_edges` (default `None`, `compare=False`, `repr=False`) leaves positional construction with the two contract fields, equality, and the contract's attributes intact; `paths()` stays exact (`test_node_at_two_output_positions_paths_exact`). Judged an additive extension, not a contract violation; T006 only tests `is None`.

Warnings (non-blocking):
- `GoldDag.state_edges` is an optional field beyond the written Interface contract; M002 consumers should not rely on it unless the contract is updated.

## T006 — Add the coverage report CLI with ordered drop-reason classification and per-subset reports: pass

- ✅ T006/AC1 — receipt T006 (isolated sidecar, exit 0): fetch downloaded and verified 13 files; the CLI ran twice (`data/coverage-a`, `data/coverage-b`) with progress `train_wikipedia.jsonl: covered 1703/3000` and `train_llm-jp-corpus-v3.jsonl: covered 2022/3000`; `diff -r data/coverage-a data/coverage-b` exited 0 (byte-identical); `test_real_report` then passed on the produced `coverage.json` (`23 passed`), proving both subsets with `extracted >= 2000`, the sum invariant, all `METADATA_KEYS` incl. `sampling_method`, `seed`, `mozc_commit` 40437a07…, `dataset_revision` 7d9c9ea3…, pruning settings, and the md table/bullet order.
- ✅ T006/AC2 — `test_e4_empty_and_all_dropped_subsets` (`test_coverage.py:102-127`): empty subset row `| … | 0 | 0 | 0.00% | 0 …0 |`, all-dropped subset coverage 0 through `count_subset` and the CLI runner; recorded passing.
- ✅ T006/AC3 — `test_e5_length_filter_bounds` parametrized lengths 0,1,61,100 → `length_filter`; 2,3,59,60 → covered (`test_coverage.py:133-145`); `classify.py:118` uses inclusive `min_len <= len(text) <= max_len` with config 2/60; recorded passing.
- ✅ T006/AC4 — `test_e6_length_counts_normalized_codepoints` (`test_coverage.py:158-176`): ー runs counted per code point (60 kept, 61 dropped), `ｶﾞ` counted as 1 after normalization, full-width ASCII folded; length taken on `reading.text` (`classify.py:117-119`); recorded passing.
- ✅ T006/AC5 — `test_e7_first_matching_reason_only` (`test_coverage.py:179-202`): each row matching every later reason counts only its first; checks in `classify.py:118-128` follow the fixed order; a normalizer failure is counted only as `normalization_problem` (no earlier check is evaluable, as the task Approach directs); recorded passing.
- ✅ T006/AC6 — `test_e8_integer_counts_sum_to_extracted` (`test_coverage.py:218-249`): integer counts, `covered + sum(reasons) == extracted`, percentages computed from counts (`37.50%`, `33.33%`); `report.py:42-57,96-101`; recorded passing.
- ✅ T006/AC7 — `report.py:36` header equals the contract line exactly (`test_markdown_header_and_metadata_keys_exact`); `METADATA_KEYS` (`report.py:19-35`) are the 15 contract keys in order; `test_cli_runner_is_deterministic_and_aggregate_only` asserts no reading, output, left_context, or absolute path text in either file; report builder emits only counts and settings.
- ✅ T006/IF1 — fetch command consumed unchanged from T002; receipt shows `uv run python -m lattice_scorer.dict.fetch` exit 0 listing the 13 flat names.
- ✅ T006/IF2, T006/IF3, T006/IF4 — `MOZC_COMMIT`, `DictEntry`, `load_mozc`/`MozcDict.pos_id`/`UNKNOWN_POS_LABEL` consumed unchanged (`__main__.py:32-39,128-134`); `unk_pos_id` 1851 checked against `pos_id(UNKNOWN_POS_LABEL)` at run time and passed on real data (receipt exit 0); mismatch path covered by `test_cli_rejects_unk_pos_id_mismatch`.
- ✅ T006/IF5, T006/IF6, T006/IF7, T006/IF8 — `DATASET_ID`/`DATASET_REVISION`/`SUBSETS`, `Row`, `stream_subset`, `sample_rows(..., method, buffer_size, stride)`, and `DatasetReading` consumed unchanged (`__main__.py:30-31,141-152`, `classify.py:111`).
- ✅ T006/IF9, T006/IF10 — `NormalizedReading`/`load_normalizer`/`normalize_key` consumed as specified; Mozc keys loaded with `key_normalizer=normalizer.normalize_key` (`__main__.py:128`) so keys and readings share one function.
- ✅ T006/IF11, T006/IF12, T006/IF13 — `Node`/`Lattice`, `LatticeConfig(**lattice keys)`, `build_lattice`, `gold_paths` used with the T005 shapes (`__main__.py:138`, `classify.py:126-128`); shapes identical across T005/T006.
- ✅ T006/IF14 — `__main__.py:187-218`: `--config` default `configs/coverage.yaml`, required `--out-dir`, `--mozc-dir` default `data/mozc` (both relative to `lattice_scorer`), writes `coverage.json` and `coverage.md`, returns 0 on success including empty/all-dropped subsets (E4 runner test); non-zero naming the missing Mozc file or config key (`test_cli_main_exit_codes`).
- ✅ T006/IF15 — exact header line and rows in `SUBSETS` order with integer counts and `NN.NN%` (`report.py:113-119`; `test_real_report` checks row order on real output).
- ✅ T006/IF16 — `- key: value` bullets for exactly the 15 keys in order (`report.py:120-122`); `test_real_report` asserts bullet list equals `METADATA_KEYS` on real output.

Warnings (non-blocking):
- `coverage.json` metadata also carries extra keys (`dataset_id`, `subsets`, `normalization_table`, reading-length bounds); the md bullet list stays exactly the contract keys. Not a violation.

## T007 — Correct lattice_scorer_spec.md §6.1, §3, and §8.2 per DOCS-AUDIT 10 and 11: pass

- ✅ T007/AC1 — `git show 8ad6d15 -- lattice_scorer_spec.md`: `大部分は CC BY-SA 4.0` removed; §6.1 names `train_wikipedia.jsonl` (CC BY-SA 4.0) and `train_llm-jp-corpus-v3.jsonl` (ODC-BY と Common Crawl の利用規約), states `約89%` by bytes, names `input`/`output`/`left_context` (null 可), mentions 記号・数字・空白 in `input`, and attributes MeCab/ipadic-NEologd/jaconv to the `データセットカード` acknowledgments; §3 adds `src/data/rules/segmenter.def` and the optional 6th column `SPELLING_CORRECTION`; §8.2 names `src/data/rules/segmenter.def`. Receipt T007 exit 0 for the section-scoped grep Verify.
- ✅ T007/AC2 — the diff has exactly three hunks, at §3 (line 36), §6.1 (line 96), and §8.2 (line 182); no other section changed.
- ✅ T007/IF1 — receipt shows the Verify executed under `nix develop -c sh -c ...` (devShell from T001's `flake.nix`/`flake.lock`).

Warnings (non-blocking):
- none

## Intent coverage

### SC3 — 被覆率レポート CLI を `uv run` で実行すると、両サブセットそれぞれ数千件について、正解経路の被覆率と捨てた理由の件数内訳がサブセット別に出力され、抽出方法・シード・Mozc コミット・データセットリビジョン・枝刈り設定がレポートに記録される。同じ設定とシードで再実行すると同じ件数になる。: pass
- ✅ Surface 被覆率レポート CLI と出力レポート walkthrough from receipt T006: Mozc fetch then the CLI exit 0 twice; 3000 extracted per subset (wikipedia 1703 covered, llm-jp 2022 covered); `test_real_report` passed on the real `coverage.json`/`coverage.md` (both subset rows in order, six reasons, sum invariant, metadata with sampling method, seed, rows per subset, Mozc commit, dataset revision, pruning settings); rerun `diff -r` identical (E9, criterion SC3). Held-out E4 `test_e4_empty_and_all_dropped_subsets`, E5 `test_e5_length_filter_bounds`, E6 `test_e6_length_counts_normalized_codepoints`, E7 `test_e7_first_matching_reason_only`, E8 `test_e8_integer_counts_sum_to_extracted` all recorded passing in receipt T006 (`test_coverage.py` 22 passed + real-report run 23 passed). N3 (judgment): outputs carry aggregate counts and settings only (`report.py` builds from `SubsetCounts` and metadata; `test_cli_runner_is_deterministic_and_aggregate_only` rejects row text); no per-row example file is written; output goes under git-ignored `/lattice_scorer/data/` (`.gitignore:5`); wave diffs commit no dataset text.

### SC4 — `uv run pytest` が通り、ラティス構築と正解経路探索のテストは小さな手作りラティスの全経路総当たりと一致する。: pass
- ✅ Receipt T005: full `uv run pytest` `109 passed, 3 skipped` (network/Mozc-gated); `test_lattice_build.py` and `test_gold_path.py` compare built lattices and gold DAGs with in-file exhaustive brute-force enumerators on hand-made dictionaries. Held-out E10 `test_e10_empty_reading` and E11 `test_e11_all_equivalent_segmentations_kept` recorded passing.

### SC5 — `lattice_scorer_spec.md` の §6.1・§3・§8.2 が DOCS-AUDIT 10・11 の確認結果どおりに直っている。: pass
- ✅ `git show 8ad6d15` diff matches the DOCS-AUDIT 10/11 facts restated in T007 Context (per-file licenses, ~89% byte share, fields, input character types, dataset-card attribution, `src/data/rules/segmenter.def`, `SPELLING_CORRECTION`); receipt T007 exit 0; DOCS-AUDIT rows 10 and 11 record `T007` in Planned (`.project/research/DOCS-AUDIT.md:85-86`).

## Summary for orchestrator

- blocked findings: none
- repeat offenders: none
- warnings worth a human eye: T005 `GoldDag.state_edges` is an additive optional field beyond the written contract; full-suite `uv run pytest` was recorded at T005's product, while T006's receipt ran only `test_coverage.py` (project Verify at ship covers the combined suite).
