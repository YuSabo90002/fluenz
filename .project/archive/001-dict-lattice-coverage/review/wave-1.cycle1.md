# Review — wave 1, cycle 1

Wave verdict: pass
Cycle: 1
Depth: full
Tasks reviewed: 3

Inspection mode: reconstructed product — verify sidecar at review base 5d53b55a7d13edc0454f856d0ff0770c48538370. For every product file each landing commit touches, the blob at the sidecar HEAD equals the landing commit blob (`git rev-parse <commit>:<path>` == `git rev-parse HEAD:<path>`, no differences), and T002 and T003 touch disjoint files, so each task's product equals its recorded base plus only its own patch for the declared files. Verify evidence: orchestrator isolated receipts `.git/gsd-path/dispatch/gsd-path-M001/<task>/manual-*/verify.json` (exit_code 0, base matching the task file). Task Verify commands were not re-run.

## T001 — Add the buildFHSEnv flake devShell and the uv-managed lattice_scorer package skeleton with CPU torch: pass

- ✅ T001/AC1 — receipt T001/manual-2026-12-13T125213+0000 (base a2e373a, fresh sidecar `task-t001-verify`, exit 0): `uv sync --extra cpu` created the env and installed 39 packages including `torch==2.15.0+cpu`, the `import torch, onnxruntime, datasets` step passed, and the guarded `import nonexistent_module_xyz` raised `ModuleNotFoundError` (stderr) so a failing import exits non-zero inside the same command form; no skip path exists in the command.
- ✅ T001/AC2 — same receipt: `test_env.py ..... 5 passed` on `Python 3.12.13`; `lattice_scorer/tests/test_env.py:9-28` asserts CPython, `(3, 12)`, `torch.__version__.startswith("2.15.0")`, `torch.version.cuda is None`, `torch.version.hip is None`, `CPUExecutionProvider`, datasets import; no `importorskip`/skip in the file.
- ✅ T001/AC3 — `flake.nix` and `flake.lock` exist at repo root (nixpkgs pinned rev a349d4b3ce421fa2a68b233bf13609665ebf0884); `grep -c /nix/store` returns 0 for flake.nix, flake.lock, pyproject.toml, uv.lock, conftest.py, test_env.py.
- ✅ T001/AC4 — `lattice_scorer/pyproject.toml`: `requires-python = ">=3.11"`, `cpu = ["torch==2.15.0"]`, `[tool.uv.sources] torch = [{ index = "pytorch-cpu", extra = "cpu" }]`, index `https://download.pytorch.org/whl/cpu` with `explicit = true`, no `rocm` extra; `uv.lock` committed (torch only from `download.pytorch.org/whl/cpu`, no rocm entries); `.python-version` = `3.12`.
- ✅ T001/AC5 — `lattice_scorer/tests/conftest.py:16-35`: marker `network` registered; marked items get a skip unless `LATTICE_NETWORK_TESTS == "1"`; function-scope fixture `mozc_dir` returns `Path(__file__).resolve().parent.parent / "data" / "mozc"` and calls `pytest.skip` when `id.def` is absent.
- ✅ T001/IF1 — `flake.nix:37-50`: devShell is `mkShell` whose `uv` is a `buildFHSEnv` wrapper (`runScript = "uv"`), so uv and every Python it spawns run in the FHS env; proven by the receipt's `nix develop -c sh -c 'cd lattice_scorer && uv ...'` run.
- ✅ T001/IF2 — receipt installs editable `lattice-scorer==0.1.0 (from file://...)` with torch 2.15.0+cpu, onnxruntime 1.32.0, datasets 5.2.0, numpy, pyyaml, pytest; `test_package_imports` passed.
- ✅ T001/IF3 — same evidence as T001/AC5.

Warnings (non-blocking):
- none

Contract violations (blocking):
- none — changed paths are exactly the 8 declared files plus the task file; the task-file diff changes only `status`, `agent`, `base` and appends Log entries.

## T002 — Fetch the pinned Mozc files with a sha256 manifest and load dictionary, connection matrix, and id.def: pass

- ✅ T002/AC1 — receipt T002/manual-2026-12-13T125729+0000 (base 7452377, exit 0): first fetch printed `downloaded` for all 13 files from `raw.githubusercontent.com/google/mozc/40437a0731f6b358a5478b74f346e8c121c37342/` and `all files present and sha256-verified`; the manifest (`mozc_manifest.json`, 13 entries, commit 40437a0…) therefore matches the real files at the pinned commit. The Verify then appended one byte to `id.def`, required the fetch to exit non-zero and `grep -q id.def` the log (overall exit 0 proves both). `git status --porcelain --untracked-files=all data` was empty, and the `git ls-files | grep -E ...` absence check was empty (re-checked in sidecar: grep exit 1, no output). `.gitignore:5` `/lattice_scorer/data/` ignores `lattice_scorer/data/mozc/id.def` and does not ignore `lattice_scorer/src/lattice_scorer/data/stream.py` (`git check-ignore`).
- ✅ T002/AC2 — held-out E2 `test_e2_idempotent_rerun_and_mismatch` passed in the receipt (`test_fetch.py ........s`, only the network test skipped); test patches `urlopen` to fail on any download and requires exit 0 on rerun, then requires non-zero, `beta.def` named on stderr and the tampered bytes kept (`tests/test_fetch.py:101-121`; `fetch.py:108-117` refuses to overwrite). The real rerun in the receipt printed `verified` for all 13 files without downloading.
- ✅ T002/AC3 — held-out E3 `test_e3_interrupted_download_leaves_no_final_file` (both parametrizations) passed; `fetch.py:119-144` writes `.NAME.part`, verifies sha256, then `os.replace`, and removes the temp file in `finally`; the test also proves a stale `.part` from a hard kill is recovered on rerun (`tests/test_fetch.py:145-176`).
- ✅ T002/AC4 — `test_real_mozc_data` ran on the fetched files (not skipped: `test_dict_loader.py .........`) and asserts 2672 POS ids, `pos[0] == "BOS/EOS,*,*,*,*,*,*"`, `connection.size == 2672`, `cost(0, 0) == 0`, `skipped_spelling_correction == 60`, unique `pos_id(UNKNOWN_POS_LABEL)`; `test_connection_orientation_known_pair` proves index `rid_prev * N + lid_next` on an asymmetric N=3 file (`tests/test_dict_loader.py:37-49,113-124`).
- ✅ T002/AC5 — `test_spelling_correction_rows_skipped_and_counted` passed: the `SPELLING_CORRECTION` row is excluded and counted, 5-column rows load with `int` lid/rid/cost (`loader.py:138-155`).
- ✅ T002/IF1, T002/IF2, T002/IF3 — consumed unchanged from T001 (receipt runs under `nix develop -c`, editable package env, `mozc_dir` fixture used by `test_real_mozc_data`).
- ✅ T002/IF4 — `fetch.py:171-194`: `python -m lattice_scorer.dict.fetch [--dest DIR]`, default `DEFAULT_DEST` = `lattice_scorer/data/mozc`, exit 0 when all verified, exit 1 with `error: <name>: ...` on stderr on any failure; flat names per manifest `name`.
- ✅ T002/IF5 — `fetch.py:30` `MOZC_COMMIT: str = "40437a0731f6b358a5478b74f346e8c121c37342"`.
- ✅ T002/IF6 — `loader.py:35-41` frozen dataclass `DictEntry(key, lid, rid, cost, surface)`; key normalized at load when a normalizer is supplied (`loader.py:153-155`, `test_key_normalizer_applied_to_keys`).
- ✅ T002/IF7 — `loader.py:44-73,159-169`: `load_mozc(mozc_dir, key_normalizer=None) -> MozcDict` with `entries`, `connection` (`size`, `cost(rid_prev, lid_next)`), `pos`, `skipped_spelling_correction`, `pos_id` raising `KeyError` unless exactly one match; `UNKNOWN_POS_LABEL = "名詞,一般,*,*,*,*,*"` (`loader.py:32`), resolved and asserted on real data.

Warnings (non-blocking):
- T002/AC4 literally writes `pos[0] == "BOS/EOS"`; the product stores the exact 7-field id.def string `BOS/EOS,*,*,*,*,*,*`, per the orchestrator answer in the T002 Log grounded in evidence-domain.md and the Interface contract's "exact id.def POS string". This is a reasonable satisfied reading; the criterion text should be tightened.
- `fetch.py:40-59` adds a system CA-bundle fallback for HTTPS (inside declared files); not a contract issue.

Contract violations (blocking):
- none — changed paths are exactly the 7 declared files plus the task file; the task-file diff changes only `status`, `agent`, `base` and appends Log entries.

## T003 — Stream both zenz-v2.5-dataset files at the pinned revision with source labels and deterministic seeded sampling: pass

- ✅ T003/AC1 — receipt T003/manual-2026-12-13T125430+0000 (base 7452377, exit 0, `LATTICE_NETWORK_TESTS=1`): `test_dataset_stream.py ...` all 3 passed, including network-marked `test_streams_both_subsets_with_labels`, which streams 5 rows of each subset via `hf://datasets/Miwa-Keita/zenz-v2.5-dataset@7d9c9ea36347b638a627c1d264da48ebc7eb38aa/<file>` with `streaming=True`, asserts `Row.source` equals the file name, `input`/`output` are `str`, and the bytes under `tmp_path` (HF_HOME and HF_DATASETS_CACHE redirected there) are below 100 MB (`tests/test_dataset_stream.py:33-53`).
- ✅ T003/AC2 — same receipt: `test_sampling.py` 22 passed; tests cover identical lists for identical arguments, different selections for seeds 1 vs 2 on 1,000 rows (both methods), never more than `n`, all rows when input is shorter, empty input, and `ValueError` for method `head` (`tests/test_sampling.py`; `sample.py:104-137`).
- ✅ T003/AC3 — `test_dataset_reading_returns_input` passed; `reading.py:20-24` returns `row.input`.
- ✅ T003/IF1, T003/IF2, T003/IF3 — consumed unchanged from T001 (receipt runs under `nix develop -c`, editable package, `network` marker gating honoured).
- ✅ T003/IF4 — `stream.py:6-8` `DATASET_ID`, `DATASET_REVISION`, `SUBSETS` exactly as contracted; `test_subset_url_pins_revision` passed.
- ✅ T003/IF5 — `stream.py:11-46`: frozen `Row(source, input, output, left_context)`; `stream_subset(subset, revision=DATASET_REVISION) -> Iterator[Row]` uses `load_dataset(..., streaming=True)` only.
- ✅ T003/IF6 — `sample.py:104-111` signature `sample_rows(rows, n, seed, method, buffer_size=10000, stride=1) -> list[Row]`; methods `buffered_shuffle`/`stride`, otherwise `ValueError`; deterministic `random.Random(seed)`; shorter input returns fewer rows.
- ✅ T003/IF7 — `reading.py:13-24` `ReadingAnnotator` Protocol with `annotate(row) -> str`; `DatasetReading.annotate` returns `row.input`.

Warnings (non-blocking):
- With `method="stride"` and `stride=1` the seed has no effect (offset `seed % 1 == 0`); the contract only requires seed sensitivity on the tested inputs, which pass with `stride=7`.

Contract violations (blocking):
- none — changed paths are exactly the 6 declared files plus the task file; the task-file diff changes only `status`, `agent`, `base` and appends Log entries.

## Intent coverage

### SC1 — NixOS 上でリポジトリ直下から `nix develop -c` を前置して `lattice_scorer/` で `uv sync --extra cpu` が成功し、`uv run python -c "import torch, onnxruntime, datasets"` が終了コード 0 で終わる。失敗時はスキップせず非 0 で終わる。: pass
- ✅ T001 receipt (fresh sidecar at a2e373a + T001 patch, exit 0): `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -c "import torch, onnxruntime, datasets" ...'` succeeded with torch 2.15.0+cpu on CPython 3.12.13; the same command form with `import nonexistent_module_xyz` raised `ModuleNotFoundError` and exited non-zero (guarded `if ...; then exit 1; fi`). E1 and N1 are `dismissed` in INTENT; no held-out edge or judgment prohibition applies.

### SC2 — Mozc 辞書ダウンロードスクリプトを実行すると固定コミット `40437a0731f6b358a5478b74f346e8c121c37342` の 13 ファイルが取得され、全ファイルの sha256 がマニフェストと一致する。既存ファイルが 1 つでも改変されていると非 0 で失敗する。リポジトリに辞書ファイルは含まれない（判定範囲: HEAD の `git ls-files`、確認: `git ls-files | grep -E 'dictionary0[0-9]\.txt|connection_single_column\.txt|(^|/)id\.def|(^|/)segmenter\.def'`、不在の結果: 出力が空）。: pass
- ✅ T002 receipt (base 7452377 + T002 patch, exit 0): 13 files downloaded from the pinned commit and sha256-verified against `mozc_manifest.json`; rerun reported all 13 `verified`; one appended byte in `id.def` made the fetch exit non-zero naming `id.def`; the `git ls-files | grep -E ...` absence check printed nothing (re-checked at sidecar HEAD 5d53b55: empty). Held-out E2: `test_e2_idempotent_rerun_and_mismatch` passed in the receipt. Held-out E3: `test_e3_interrupted_download_leaves_no_final_file` (ConnectionResetError and KeyboardInterrupt cases) passed in the receipt. N2 (criterion SC2) is covered by the same absence check and the `/lattice_scorer/data/` ignore rule.

## Summary for orchestrator

- blocked findings: none
- repeat offenders: none
- warnings worth a human eye: T002/AC4 text says `pos[0] == "BOS/EOS"` while the accepted reading is the full 7-field id.def string; tighten the wording if the contract is reused.
