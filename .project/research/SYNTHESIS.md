# Synthesis — M001 dict-lattice-coverage

<!-- Milestone-mode synthesis: Settled lines only, citing the program
     .project/SYNTHESIS.md, CHARTER.md, and ROADMAP.md M001. -->

## Settled

- Milestone scope — ROADMAP.md M001 dict-lattice-coverage: env, Mozc fetch, loader, normalization, lattice, dataset sampling, gold-path DAG, coverage report, brute-force tests, spec fix-doc (ROADMAP.md M001; INTENT.md approved 2026-12-13)
- Package location and tooling — `lattice_scorer/` at repo root, uv, PyTorch, onnxruntime, datasets (CHARTER.md Constraints; program SYNTHESIS.md Settled "Package location", "Package manager")
- Python version — `requires-python >=3.11`, develop and lock on 3.12 (program SYNTHESIS.md Decisions "Python version")
- NixOS environment — repo-root `flake.nix`/`flake.lock` devShell built with `buildFHSEnv`; uv manages CPython and packages inside it; commands run prefixed with `nix develop -c`; no host change, no `/nix/store` paths in the repo (program SYNTHESIS.md Decisions "Python interpreter source on NixOS"; User rulings 2026-12-13)
- Torch installation — uv extras `cpu` and `rocm` declared conflicting, torch only from explicit indexes `whl/cpu` and `whl/rocm7.14`, torch 2.15.0, CPU default; M001 uses only the cpu extra (program SYNTHESIS.md Decisions "Torch installation and indexes")
- Compute — M001 is CPU-only (program SYNTHESIS.md Decisions "Training compute per milestone")
- Mozc pin and fetch — commit `40437a0731f6b358a5478b74f346e8c121c37342`, per-file raw download with sha256 manifest, `segmenter.def` from `src/data/rules/`, git-ignored destination, never vendored (program SYNTHESIS.md Decisions "Mozc commit pin", "Mozc fetch method and file list")
- Dictionary formats and SPELLING_CORRECTION rows — 5/6-column TSV, skip and count the 6th-column rows; connection matrix indexed `rid_prev * N + lid_next` (program SYNTHESIS.md Settled "Dictionary file formats"; Decisions "SPELLING_CORRECTION dictionary rows")
- Reading normalization — Mozc NormalizeReading-equivalent rule table, 〜/～ unified, ヵ→か, ヶ→け, no NFKC, no ー-run collapse, offset map, same function on dictionary keys and dataset readings (program SYNTHESIS.md Decisions "Reading normalization rules")
- Pass-through nodes — 1-character identity nodes for digits, symbols, ASCII, spaces; no number/kansuji candidates (program SYNTHESIS.md Decisions "Digit, symbol, ASCII, and space characters in readings"; CHARTER.md vetoes)
- Unknown-node costs and POS — configurable, Mozc defaults, 名詞,一般 from id.def (program SYNTHESIS.md Decisions "Unknown-node costs")
- Drop reasons — ordered first-match taxonomy length_filter, reading_has_kanji, number_read_as_kana, latin_read_as_kana, oov_or_reading_error, normalization_problem (program SYNTHESIS.md Decisions "Drop-reason taxonomy for coverage reports"; INTENT.md E7)
- Dataset loading — per-file streaming via `hf://` at revision `7d9c9ea36347b638a627c1d264da48ebc7eb38aa`, file name as source label, seeded buffered shuffle or stride sampling stated in the report (program SYNTHESIS.md Decisions "Dataset loading and provenance")
- Rows without a gold path — dropped and counted, no virtual nodes (program SYNTHESIS.md Settled "Rows without a gold path")
- Spec fix-doc — DOCS-AUDIT #10 (per-file licenses, byte share) and #11 (`segmenter.def` path, 6th column) edits to `lattice_scorer_spec.md` (program SYNTHESIS.md Decisions "Spec fix-doc edits (DOCS-AUDIT #10, #11)")
- Success criteria and edges — INTENT.md SC1–SC6, held-out edges E2–E8, E10, E11, judgment prohibition N3 (INTENT.md)

## For the planner

- **Wave-1 blockers**: the buildFHSEnv devShell running uv CPython 3.12 and importing torch, onnxruntime, datasets on CPU (SC1); pinned Mozc fetch with sha256 manifest; streamed per-file dataset access at the pinned revision.
- **Walking skeleton**: fetch the pinned Mozc files, load the dictionary, normalize one dataset reading, build its lattice (dictionary, §5.3 unknown, identity nodes, top-k pruning), find the gold-path DAG against the output, and write a per-subset coverage and drop-reason report for a few thousand rows of each subset, all driven by `configs/*.yaml`.
- **Pitfalls → tasks**: see program `.project/SYNTHESIS.md` § For the planner "Pitfalls → tasks" entries tagged M1 (loader failure → env task; CUDA wheels → pyproject task; raw-file integrity → fetch task; segmenter.def path → fetch task; 6th-column rows and connection orientation → loader task; ヵ/ヶ/〜/ー traps and offset map → normalization task; coverage distortion → lattice and coverage tasks; stream-head bias → sampling task; spec fact errors → fix-doc task).
