---
id: T002
title: Fetch the pinned Mozc files with a sha256 manifest and load dictionary, connection matrix, and id.def
wave: 1
deps: [T001]
status: pending
agent: null
base: null
worktree: null
task_branch: null
files:
  - .gitignore
  - lattice_scorer/src/lattice_scorer/dict/__init__.py
  - lattice_scorer/src/lattice_scorer/dict/fetch.py
  - lattice_scorer/src/lattice_scorer/dict/mozc_manifest.json
  - lattice_scorer/src/lattice_scorer/dict/loader.py
  - lattice_scorer/tests/test_fetch.py
  - lattice_scorer/tests/test_dict_loader.py
---

# T002 — Fetch the pinned Mozc files with a sha256 manifest and load dictionary, connection matrix, and id.def

## Context

Mozc data is downloaded by script at a pinned commit and never vendored
(CHARTER, SYNTHESIS "Mozc commit pin", "Mozc fetch method and file list").
Commit `40437a0731f6b358a5478b74f346e8c121c37342`. Fetch 13 files one by one
from `https://raw.githubusercontent.com/google/mozc/40437a0731f6b358a5478b74f346e8c121c37342/`:
src/data/dictionary_oss/dictionary00.txt … `dictionary09.txt` (5.3–7.4 MB
each), src/data/dictionary_oss/connection_single_column.txt (36,432,016
bytes), src/data/dictionary_oss/id.def (151,747 bytes), and
src/data/rules/segmenter.def (10,128 bytes; not in `dictionary_oss`). Raw
URLs carry no integrity guarantee, so a checked-in manifest holds each file's
sha256. Formats (evidence-domain.md): `dictionary0*.txt` is TSV
`key lid rid cost value` with an optional 6th column whose only value is
`SPELLING_CORRECTION` (60 of 1,281,974 lines) — skip and count those rows
(SYNTHESIS "SPELLING_CORRECTION dictionary rows"); Mozc applies
NormalizeVoicedSoundMark to key and value. `connection_single_column.txt` is a
first line `2672` then 2672² integers; value index i maps to
`rid = i // N`, `lid = i % N`, i.e. `matrix[rid_prev][lid_next]`, and
cost(0,0)=0. `id.def` is `id POS-string`, 2672 lines, id 0 = `BOS/EOS`.

## Approach

- Destination `lattice_scorer/data/mozc/` (flat file names). Add an anchored
  `/lattice_scorer/data/` entry to the root `.gitignore`; it must not ignore
  the package directory `lattice_scorer/src/lattice_scorer/data/`. All
  downloaded and generated data in this milestone lives under
  `lattice_scorer/data/`.
- Compute the manifest sha256 values from the real files at the pinned commit
  and check them in; a download whose hash mismatches the manifest fails
  loudly naming the file.
- Idempotency (E2) and interruption safety (E3): see Acceptance criteria.
  Write each download to a temporary file in the destination directory,
  verify its sha256, then atomically rename. Never overwrite a mismatching
  existing file.
- The fetch base URL must be overridable (argument or environment) so tests
  can serve fixture files locally (e.g. `file://` or a local HTTP server)
  without the network; tests build their fixture files and a matching
  manifest in `tmp_path` at runtime. Do not commit fixture files named
  `dictionary0N.txt`, `connection_single_column.txt`, `id.def`, or
  `segmenter.def` anywhere in the repo — SC2's absence check greps
  `git ls-files` for those names.
- Loader: accept 5 or 6 columns; skip and count `SPELLING_CORRECTION` rows and
  log the count; apply the caller-supplied key normalizer to keys at load time
  (T004's normalizer is wired in by T006; the loader must not import it).
  Load the connection matrix into a numpy integer array (≈28 MB as int32).
  Fail with a clear message on a malformed line rather than skipping silently.
- Add a known-pair orientation test: a hand-made asymmetric N=3 connection
  file in `tmp_path` where `cost(rid_prev=1, lid_next=2) != cost(2, 1)`, read
  back through `ConnectionMatrix.cost`. Real-data checks (N=2672, cost(0,0)=0,
  `pos[0] == "BOS/EOS"`, 60 skipped rows, `UNKNOWN_POS_LABEL` resolves to
  exactly one id) use the `mozc_dir` fixture.

## Interface contract

- Devshell command form: from the repo root, nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run ...' runs uv and every Python process it starts inside the buildFHSEnv environment defined by flake.nix (pinned by flake.lock).
- Package environment: after uv sync --extra cpu in lattice_scorer, package `lattice_scorer` (src layout, editable install) imports, with torch==2.15.0 (CPU build), onnxruntime, datasets, numpy, pyyaml, and pytest installed; later tasks add no dependencies.
- Test infrastructure in lattice_scorer/tests/conftest.py: pytest marker `network` — marked tests are skipped unless environment variable LATTICE_NETWORK_TESTS equals 1; fixture `mozc_dir` (function scope) returns the pathlib.Path of the directory lattice_scorer/data/mozc, resolved from the conftest file location, and calls pytest.skip when id.def is absent in that directory.
- Fetch command, run from lattice_scorer: `uv run python -m lattice_scorer.dict.fetch [--dest DIR]`; DIR defaults to data/mozc (relative to lattice_scorer); exit 0 when all 13 files are present and sha256-verified; non-zero with the offending file name on stderr on any download failure or mismatch; the destination holds dictionary00.txt … dictionary09.txt, connection_single_column.txt, id.def, segmenter.def (flat names).
- `lattice_scorer.dict.fetch.MOZC_COMMIT: str = "40437a0731f6b358a5478b74f346e8c121c37342"`.
- `lattice_scorer.dict.loader.DictEntry`: frozen dataclass `(key: str, lid: int, rid: int, cost: int, surface: str)`; `key` is the normalized key when a normalizer was supplied to `load_mozc`.
- `lattice_scorer.dict.loader.load_mozc(mozc_dir: pathlib.Path, key_normalizer: Callable[[str], str] | None = None) -> MozcDict`; `MozcDict` attributes `entries: dict[str, list[DictEntry]]` (keyed by `DictEntry.key`), `connection: ConnectionMatrix` (attribute `size: int`, method `cost(rid_prev: int, lid_next: int) -> int`), `pos: dict[int, str]` (from id.def), `skipped_spelling_correction: int`; method `pos_id(label: str) -> int` returns the unique id whose POS string equals `label` and raises `KeyError` otherwise; constant `lattice_scorer.dict.loader.UNKNOWN_POS_LABEL: str` is the exact id.def POS string for 名詞,一般 at the pinned commit.

## Intent coverage

- SC2

## Acceptance criteria

1. SC2: running the fetch command downloads the 13 files of commit `40437a0731f6b358a5478b74f346e8c121c37342` and every sha256 matches `mozc_manifest.json`; if any existing file is modified, the command exits non-zero; `git ls-files | grep -E 'dictionary0[0-9]\.txt|connection_single_column\.txt|(^|/)id\.def|(^|/)segmenter\.def'` prints nothing, and `lattice_scorer/data/` is git-ignored.
2. E2 (held-out, `test_e2_idempotent_rerun_and_mismatch`): 再実行時、既存ファイルの sha256 が一致すれば再ダウンロードせず終了コード 0。不一致の既存ファイルは黙って上書きせず、ファイル名を示して非 0 で失敗する。
3. E3 (held-out, `test_e3_interrupted_download_leaves_no_final_file`): 中断時に途中までのファイルが完成品として残らない（一時ファイルに書いて sha256 一致後に rename）。中断後の再実行で完全な状態に戻る。
4. `load_mozc` on the real files returns 2672 POS ids with `pos[0] == "BOS/EOS"`, `connection.size == 2672`, `connection.cost(0, 0) == 0`, `skipped_spelling_correction == 60`, and `pos_id(UNKNOWN_POS_LABEL)` returns one id; the fixture orientation test proves `cost(rid_prev, lid_next)` reads index `rid_prev * N + lid_next`.
5. A 6-column row with `SPELLING_CORRECTION` is excluded from `entries` and counted; 5-column rows load with integer lid/rid/cost.

## Verify

```bash
test -s lattice_scorer/tests/test_fetch.py && test -s lattice_scorer/tests/test_dict_loader.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && uv run python -m lattice_scorer.dict.fetch && cd tests && uv run pytest test_fetch.py test_dict_loader.py && cd .. && test -z "$(git status --porcelain --untracked-files=all data)" && cd data/mozc && printf x >> id.def && cd ../.. && if uv run python -m lattice_scorer.dict.fetch > data/tamper-log 2>&1; then exit 1; fi && grep -q id.def data/tamper-log' && test -z "$(git ls-files | grep -E 'dictionary0[0-9]\.txt|connection_single_column\.txt|(^|/)id\.def|(^|/)segmenter\.def')"
```

Heavy: no

## Log

- 2026-12-13 — created by planner
