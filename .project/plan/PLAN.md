# Plan — fluenz M001 dict-lattice-coverage

<!-- Written by the planner role. Executed wave-by-wave by /gsd-path-build. -->

Project verify: `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -c "import torch, onnxruntime, datasets" && uv run python -m lattice_scorer.dict.fetch && LATTICE_NETWORK_TESTS=1 uv run pytest && uv run python -m lattice_scorer.coverage --config configs/coverage.yaml --out-dir data/coverage'`
<!-- Runs from the repo root in a fresh sidecar worktree with nothing
     installed: the devShell provisions uv and the FHS loader, uv provisions
     CPython 3.12 and every package, the fetch script downloads the pinned
     Mozc files, the full test suite runs including network-gated tests, and
     the coverage CLI produces the per-subset report. -->

## Config

- max_review_cycles: 3
- wave_budget: none
- review_panel: off
- finding_skeptics: off

## Wave 1 — risk burn-down

Goal: Prove the plan-invalidating assumptions. (1) A repo-root `flake.nix`
buildFHSEnv devShell runs uv-managed CPython 3.12 and imports CPU torch,
onnxruntime, and datasets on this NixOS host via `nix develop -c`. (2) The
pinned Mozc commit's 13 files download individually from
raw.githubusercontent.com, verify against a sha256 manifest, and load
(5/6-column TSV, 2672x2672 connection matrix in `rid_prev * N + lid_next`
order, id.def). (3) Both dataset files stream per file at the pinned revision
without bulk download, with deterministic seeded sampling. If (1) fails, the
interpreter-source ruling must be revisited with the user before anything
else runs; if (2) or (3) fails, the fetch method or dataset-loading decision
in SYNTHESIS is reopened.
Review depth: full

## Wave 2 — walking skeleton

Goal: The end-to-end M1 chain runs: one normalization function applied to
dictionary keys and dataset readings, lattice construction (dictionary,
§5.3 unknown, identity pass-through nodes, top-k pruning), gold-path DAG
search, ordered drop-reason classification, and a per-subset coverage report
CLI over a few thousand sampled rows of each subset, all driven by
`lattice_scorer/configs/*.yaml`. The spec fix-doc edits for DOCS-AUDIT 10 and
11 land here as an independent task.
Review depth: full

## Wave 3 — milestone report

Goal: Commit the M001 results summary (aggregate coverage and drop-reason
counts from the wave-2 CLI at the default config) and the decision points for
the next milestone.
Review depth: verify-only

## Surface contract

### `nix develop -c uv sync --extra cpu` 環境構築 — T001

Criteria: SC1
Entry: from the repo root, `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -c "import torch, onnxruntime, datasets"'`
States: empty — a fresh clone with no `.venv`: `uv sync` provisions CPython 3.12 and the locked packages; loading — nix builds the FHS env and uv prints resolution/download progress; error — any build, sync, or import failure ends with a non-zero exit code and the failing step's message, never a skip; success — exit code 0 with no import error.
Walkthrough:
1. In a fresh checkout of the reviewed commit, run the Entry command from the repo root.
2. Confirm the exit code is 0 and `lattice_scorer/.venv` now exists.
3. Run `nix develop -c sh -c 'cd lattice_scorer && uv run python -c "import sys, torch; print(sys.version_info[:2], torch.__version__)"'` and confirm `(3, 12)` and a `2.15.0+cpu` torch version.
4. Run `nix develop -c sh -c 'cd lattice_scorer && uv run python -c "import nonexistent_module_xyz"'` and confirm a non-zero exit code.

### Mozc 辞書ダウンロードスクリプト — T002

Criteria: SC2
Entry: from the repo root, `nix develop -c sh -c 'cd lattice_scorer && uv run python -m lattice_scorer.dict.fetch'`
States: empty — no `lattice_scorer/data/mozc/`: all 13 files download; loading — one progress line per file naming it; error — a network failure, a sha256 mismatch on a download, or a modified existing file ends non-zero with the file name in the message, and no partially written file is left under its final name; success — exit 0 with all 13 files present and verified, and on re-run exit 0 with no re-download.
Walkthrough:
1. In a fresh checkout, run the Entry command; confirm exit 0 and 13 files in `lattice_scorer/data/mozc/`.
2. Run it again; confirm exit 0 and that the output reports the files as already verified (no download).
3. Append one byte to `lattice_scorer/data/mozc/id.def` and run it again; confirm a non-zero exit and that the message names `id.def`.
4. Run `git status --porcelain --untracked-files=all lattice_scorer/data` and confirm empty output; run `git ls-files | grep -E 'dictionary0[0-9]\.txt|connection_single_column\.txt|(^|/)id\.def|(^|/)segmenter\.def'` and confirm empty output.

### 被覆率レポート CLI と出力レポート — T006

Criteria: SC3
Entry: from the repo root, `nix develop -c sh -c 'cd lattice_scorer && uv run python -m lattice_scorer.coverage --config configs/coverage.yaml --out-dir data/coverage'` (after the Mozc fetch)
States: empty — a subset with 0 sampled rows or with every row dropped still writes its table row with coverage 0 and every reason count (0 included); loading — per-subset progress lines while streaming and building lattices; error — missing Mozc files or an invalid config exits non-zero naming the missing file or key; success — exit 0 and `data/coverage/coverage.json` plus `data/coverage/coverage.md` with one row per subset and the metadata block.
Walkthrough:
1. Run the Mozc fetch, then the Entry command; confirm exit 0.
2. Open `lattice_scorer/data/coverage/coverage.md`; confirm one table row each for `train_wikipedia.jsonl` and `train_llm-jp-corpus-v3.jsonl`, each with thousands of extracted rows, a coverage percentage, and all six reason counts.
3. Confirm for each row that covered plus the six reason counts equals extracted.
4. Confirm the metadata block lists sampling method, seed, rows per subset, Mozc commit `40437a0731f6b358a5478b74f346e8c121c37342`, dataset revision `7d9c9ea36347b638a627c1d264da48ebc7eb38aa`, and the pruning settings.
5. Re-run the Entry command with `--out-dir data/coverage-rerun` and confirm `cmp` reports both output files identical.

## Intent coverage

| Criterion | Task | Acceptance |
|-----------|------|------------|
| SC1 | T001 | AC1 |
| SC2 | T002 | AC1 |
| SC3 | T006 | AC1 |
| SC4 | T005 | AC1 |
| SC5 | T007 | AC1 |
| SC6 | T008 | AC1 |

## Held-out checks

| Edge | Task | Test |
|------|------|------|
| E2 | T002 | lattice_scorer/tests/test_fetch.py::test_e2_idempotent_rerun_and_mismatch |
| E3 | T002 | lattice_scorer/tests/test_fetch.py::test_e3_interrupted_download_leaves_no_final_file |
| E4 | T006 | lattice_scorer/tests/test_coverage.py::test_e4_empty_and_all_dropped_subsets |
| E5 | T006 | lattice_scorer/tests/test_coverage.py::test_e5_length_filter_bounds |
| E6 | T006 | lattice_scorer/tests/test_coverage.py::test_e6_length_counts_normalized_codepoints |
| E7 | T006 | lattice_scorer/tests/test_coverage.py::test_e7_first_matching_reason_only |
| E8 | T006 | lattice_scorer/tests/test_coverage.py::test_e8_integer_counts_sum_to_extracted |
| E10 | T005 | lattice_scorer/tests/test_gold_path.py::test_e10_empty_reading |
| E11 | T005 | lattice_scorer/tests/test_gold_path.py::test_e11_all_equivalent_segmentations_kept |

## Docs audit queue

- DOCS-AUDIT rows 10 and 11 (fix-doc) are absorbed by T007; their Planned
  field becomes `T007` when this plan is approved.
- DOCS-AUDIT rows 1–9 (fix-code) remain queued (`planned: no`). M001
  implements only part of rows 1, 2, 3, 4, and 9 (package skeleton, uv
  pyproject, dictionary/lattice builder, the M1 slice of the data pipeline,
  brute-force lattice and gold-path tests); rows 5–8 and the remaining parts
  belong to later milestones.

## Dependency notes

- T002, T003 → T001: T001 provides `flake.nix`/`flake.lock` (the devShell every
  Verify runs in), `lattice_scorer/pyproject.toml`/`uv.lock` (datasets, numpy,
  pyyaml, pytest), the `lattice_scorer` package root, and
  `lattice_scorer/tests/conftest.py` (the `mozc_dir` fixture and the `network`
  marker). A reviewer sees T002/T003 Verify invoke `nix develop -c` and import
  `lattice_scorer`.
- T007 → T001: landed effect only — T007's Verify runs under `nix develop -c`,
  which needs T001's `flake.nix`/`flake.lock` on the base.
- T004 → T001: consumes `pyproject.toml` (pyyaml) and the package root.
- T005 → T002, T004: consumes `DictEntry` from `lattice_scorer.dict.loader` and
  `NormalizedReading` from `lattice_scorer.normalize` (Interface contracts).
- T006 → T002, T003, T004, T005: consumes `load_mozc`/`MOZC_COMMIT`,
  `stream_subset`/`sample_rows`/`Row`/`DATASET_REVISION`/`SUBSETS`,
  `load_normalizer`, and `build_lattice`/`gold_paths`/`LatticeConfig`.
- T008 → T006: consumes the `coverage.md` table and metadata format and the
  numbers the CLI produces at `configs/coverage.yaml`; also imports
  `MOZC_COMMIT` (T002) and `DATASET_REVISION` (T003), both in earlier waves.
