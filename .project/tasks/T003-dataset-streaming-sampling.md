---
id: T003
title: Stream both zenz-v2.5-dataset files at the pinned revision with source labels and deterministic seeded sampling
wave: 1
deps: [T001]
status: done
agent: build_T003
base: 7452377a5f2f0107816db3802e4d38616728e11e
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/data/__init__.py
  - lattice_scorer/src/lattice_scorer/data/stream.py
  - lattice_scorer/src/lattice_scorer/data/sample.py
  - lattice_scorer/src/lattice_scorer/data/reading.py
  - lattice_scorer/tests/test_dataset_stream.py
  - lattice_scorer/tests/test_sampling.py
---

# T003 — Stream both zenz-v2.5-dataset files at the pinned revision with source labels and deterministic seeded sampling

## Context

Miwa-Keita/zenz-v2.5-dataset at revision
`7d9c9ea36347b638a627c1d264da48ebc7eb38aa` holds two JSONL files:
`train_wikipedia.jsonl` (4.1 GB) and `train_llm-jp-corpus-v3.jsonl` (32.4 GB),
fields `input` (katakana reading that may contain symbols, digits, spaces),
`output`, `left_context` (nullable). The HF `default` config merges both files
with no source column, so each file is loaded separately with streaming and
the file name is the source label (SYNTHESIS "Dataset loading and
provenance"). Never bulk-download. The files are ordered, so taking the head
biases coverage; sampling must be a seeded buffered shuffle or a stride, and
the method is stated in the report (SYNTHESIS pitfalls: stream-head bias).
Spec §3 also asks for a swappable reading-annotation hook (MeCab/Sudachi
later); M001 uses the dataset's own reading.

## Approach

- Use `datasets.load_dataset("json", data_files=..., split="train",
  streaming=True)` with an `hf://datasets/Miwa-Keita/zenz-v2.5-dataset@7d9c9ea36347b638a627c1d264da48ebc7eb38aa/` followed by the file name
  path per file (pin the revision in the path; confirm the form works with the
  installed `datasets`).
- Sampling must be deterministic for a given (rows, n, seed, method,
  buffer_size or stride) so the coverage CLI is reproducible (SC3). Implement
  the sampler over a plain iterator so tests need no network; when the input
  is shorter than `n`, return all available rows rather than failing (E4
  needs empty subsets to work downstream).
- `reading.py` holds the reading-annotation hook: a Protocol plus the default
  implementation that returns the row's dataset `input` unchanged. No MeCab
  or Sudachi dependency in M001.
- The network test streams a few rows from each file at the pinned revision
  with `HF_HOME` and `HF_DATASETS_CACHE` pointed at `tmp_path`, asserts the
  fields and source labels, and asserts the bytes written under `tmp_path`
  stay below 100 MB (proof of no bulk download). Mark it `network`.

## Interface contract

- Devshell command form: from the repo root, nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run ...' runs uv and every Python process it starts inside the buildFHSEnv environment defined by flake.nix (pinned by flake.lock).
- Package environment: after uv sync --extra cpu in lattice_scorer, package `lattice_scorer` (src layout, editable install) imports, with torch==2.15.0 (CPU build), onnxruntime, datasets, numpy, pyyaml, and pytest installed; later tasks add no dependencies.
- Test infrastructure in lattice_scorer/tests/conftest.py: pytest marker `network` — marked tests are skipped unless environment variable LATTICE_NETWORK_TESTS equals 1; fixture `mozc_dir` (function scope) returns the pathlib.Path of the directory lattice_scorer/data/mozc, resolved from the conftest file location, and calls pytest.skip when id.def is absent in that directory.
- `lattice_scorer.data.stream` constants: `DATASET_ID: str = "Miwa-Keita/zenz-v2.5-dataset"`, `DATASET_REVISION: str = "7d9c9ea36347b638a627c1d264da48ebc7eb38aa"`, `SUBSETS: tuple[str, str] = ("train_wikipedia.jsonl", "train_llm-jp-corpus-v3.jsonl")`.
- `lattice_scorer.data.stream.Row`: frozen dataclass `(source: str, input: str, output: str, left_context: str | None)` where `source` is the subset file name; `lattice_scorer.data.stream.stream_subset(subset: str, revision: str = DATASET_REVISION) -> Iterator[Row]` streams only (no bulk download).
- `lattice_scorer.data.sample.sample_rows(rows: Iterable[Row], n: int, seed: int, method: str, buffer_size: int = 10000, stride: int = 1) -> list[Row]`; `method` is `"buffered_shuffle"` or `"stride"` (otherwise `ValueError`); deterministic for equal arguments and input order; returns fewer than `n` rows when the input is shorter.
- `lattice_scorer.data.reading.ReadingAnnotator`: Protocol with `annotate(row: Row) -> str`; `lattice_scorer.data.reading.DatasetReading` implements it and returns `row.input`.

## Intent coverage

- None

## Acceptance criteria

1. With `LATTICE_NETWORK_TESTS=1`, `tests/test_dataset_stream.py` streams rows from both files at revision `7d9c9ea36347b638a627c1d264da48ebc7eb38aa`, each `Row.source` equals its file name, `input` and `output` are strings, and fewer than 100 MB land in the test cache directory.
2. `sample_rows` returns identical lists for identical arguments, different selections for different seeds on a synthetic input of 1,000 rows, never returns more than `n`, returns all rows when the input is shorter than `n`, and rejects an unknown method with `ValueError`.
3. `DatasetReading().annotate(row) == row.input`.

## Verify

```bash
test -s lattice_scorer/tests/test_dataset_stream.py && test -s lattice_scorer/tests/test_sampling.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && cd tests && LATTICE_NETWORK_TESTS=1 uv run pytest test_dataset_stream.py test_sampling.py'
```

Heavy: no

## Log

- 2026-12-13 — created by planner
- 2026-12-13 — build_T003: implemented data/stream.py (pinned constants, frozen Row, stream_subset via datasets.load_dataset("json", data_files="hf://datasets/Miwa-Keita/zenz-v2.5-dataset@7d9c9ea…/<file>", split="train", streaming=True) with explicit string features; form confirmed with datasets 5.2.0), data/sample.py (buffered_shuffle reservoir with random.Random(seed); stride every k-th row from offset seed % stride; stops at n, returns all rows when input is shorter, ValueError on unknown method), data/reading.py (ReadingAnnotator Protocol, DatasetReading returns row.input), tests test_dataset_stream.py (network-marked, HF caches in tmp_path, <100 MB check) and test_sampling.py. Verify via dispatch_driver: pass, 25 passed (network test ran with LATTICE_NETWORK_TESTS=1).
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t003-verify): pass, exit 0; output tail:
  ```
   + networkx==3.7
   + numpy==2.5.5
   + onnxruntime==1.32.0
   + packaging==26.4
   + pandas==3.1.2
   + pluggy==1.7.0
   + protobuf==7.37.0
   + pyarrow==26.0.1
   + pygments==2.21.0
   + pytest==9.2.0
   + python-dateutil==4.0.0
   + pyyaml==6.0.4
   + setuptools==84.2.1
   + sympy==1.14.0
   + torch==2.15.0+cpu
   + tqdm==4.70.1
   + truststore==0.10.5
   + typing-extensions==4.16.0
   + tzdata==2026.6
   + xxhash==4.1.0
  ```
