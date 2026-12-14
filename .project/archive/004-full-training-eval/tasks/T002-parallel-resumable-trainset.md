---
id: T002
title: Make the training-set build parallel, resumable, worker-count independent, and able to stream subsets to the end and count their rows
wave: 1
deps: []
status: done
agent: build_T002
base: bd7f629083174f66f186ea0ab77920c9443557b6
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/trainset/__init__.py
  - lattice_scorer/src/lattice_scorer/trainset/__main__.py
  - lattice_scorer/src/lattice_scorer/trainset/build.py
  - lattice_scorer/src/lattice_scorer/trainset/parallel.py
  - lattice_scorer/src/lattice_scorer/trainset/config.py
  - lattice_scorer/src/lattice_scorer/trainset/shards.py
  - lattice_scorer/configs/trainset-smoke-parallel.yaml
  - lattice_scorer/configs/trainset-throughput.yaml
  - lattice_scorer/configs/trainset-m004-2m.yaml
  - lattice_scorer/configs/trainset-m004-400k.yaml
  - lattice_scorer/tests/test_trainset.py
  - lattice_scorer/tests/test_trainset_parallel.py
  - lattice_scorer/reports/m004/trainset-throughput.json
---

# T002 — Make the training-set build parallel, resumable, worker-count independent, and able to stream subsets to the end and count their rows

## Context

M004 trains on 2,000,000 covered training sentences (1,000,000 per subset)
plus a 400,000 point (200,000 per subset), and the pipeline must still be
able to process a subset to its end (SYNTHESIS Settled "Data budget",
"Trainset build"; INTENT SC3, E1, E2, N4). Today `lattice_scorer/src/lattice_scorer/trainset/build.py` runs in
one process at about 216 samples/s (2M ≈ 2.6 h), requires an integer
`rows_per_subset`, cannot resume, and `ShardWriter` deletes existing shards
before writing (evidence-codebase.md "The trainset builder cannot express
full dataset"). Per-subset total row counts exist nowhere; ROADMAP M004 asks
for counts obtained by streaming. The selection order (seeded buffered
shuffle over training-partition rows in stream order) is sequential, but the
expensive per-row work (`prepare_row`, augmentation, `pack_sample`) depends
only on the row and `derived_rng(seed, kind, subset, row_index)`, so it can
run in workers while the parent keeps the order. Shards stay as M003 wrote
them (format, meta keys) so the M003 loader and check keep working.

## Approach

- Keep the M003 selection exactly: `is_train_row` on the original full row,
  `_buffered_shuffle` with `derived_rng(seed, "select", subset)`, then
  `prepare_row`, COVERED rows kept in candidate order, `augment_row`,
  `pack_sample`. Parallelism must not change which rows are selected or their
  order: the parent produces candidates in order and assigns indices; spawn
  workers (`lattice_scorer/src/lattice_scorer/trainset/parallel.py`; each
  loads the normalizer and Mozc once in its initializer) process chunks and
  results are consumed in candidate order. Bound in-flight chunks so memory
  stays bounded; never hold a subset in memory. Use the `spawn` start method.
- `workers` config key (int ≥ 1, optional, default 1 so the M003 configs
  `lattice_scorer/configs/trainset.yaml` and `lattice_scorer/configs/trainset-smoke.yaml` load and build as
  before) plus a `--workers N` CLI override. Neither the worker count nor any
  timing may appear in `meta.json` or shards: the same config and seed give
  byte-identical `meta.json` and `shard-*.npz` for every worker count and
  across interruptions (E1, E2). Write timings, worker count, resume events,
  and throughput (samples/s) to `build-log.jsonl` in the out dir (append-only,
  one JSON object per line: `start`, `resume`, `progress`, `stopped`, `done`).
- Resume: write each shard to a temporary name and rename it into place only
  when complete (fsync before rename); keep an atomically replaced progress
  record of completed shards and whatever selection state is needed to
  continue (for example the candidate count consumed and the running
  counters). Rerunning the same command after a crash or `--stop-after-shards K`
  continues from the last complete shard without duplicates or gaps and ends
  identical to an uninterrupted build; a temporary or partial shard file is
  ignored and replaced. `meta.json` is written last, atomically; a directory
  with a complete build of the same config is a no-op (exit 0, `already
  complete` on stderr); a directory holding a different config's build, or
  unknown files, exits 2 naming the mismatch — never delete another build.
  `open_trainset` must refuse a directory without `meta.json` (as today).
- Stream-to-end mode: `rows_per_subset` accepts an integer ≥ 0 or the
  string `all` (no cap; the subset is processed to the end of its stream).
  `meta.json` `per_subset.<subset>.streamed` then equals the subset's total
  row count; `subsets`/`total` hold the selected counts as today.
- Count subcommand: `uv run python -m lattice_scorer.trainset count --config CONFIG --out FILE`
  streams every configured subset to its end and writes JSON with
  `dataset_revision`, `subsets: {<name>: {"rows": int, "train_partition": int}}`,
  and `seconds`; progress on stderr. No text in the output.
- Configs (strict keys, same rules and seeds as M003 `lattice_scorer/configs/trainset.yaml`):
  `lattice_scorer/configs/trainset-m004-2m.yaml` (rows_per_subset 1000000, out_dir
  `data/trainset/m004-2m`, shard_size 1000, workers sized for the host),
  `lattice_scorer/configs/trainset-m004-400k.yaml` (200000, `data/trainset/m004-400k`),
  `lattice_scorer/configs/trainset-smoke-parallel.yaml` (100 per subset, shard_size 32,
  workers 2, buffer 1000, out_dir `data/trainset/smoke-parallel`), and
  `lattice_scorer/configs/trainset-throughput.yaml` (about 2000 per subset, out_dir
  `data/trainset/throughput`). Do not edit `lattice_scorer/configs/trainset.yaml`,
  `lattice_scorer/configs/trainset-smoke.yaml`, `lattice_scorer/configs/evalset.yaml`, or anything under
  `lattice_scorer/src/lattice_scorer/evalset/`.
- Throughput: build `lattice_scorer/configs/trainset-throughput.yaml` with `--workers 1` and
  with `--workers <cpu count or the configured value>` into two directories,
  confirm they are identical, and commit
  `lattice_scorer/reports/m004/trainset-throughput.json`: `config`,
  `rows_per_subset`, `cpu_count`, `runs` (list of `{workers, samples,
  seconds, samples_per_second}`), `identical: true`, and the projected
  wall-clock hours for the 2M and 400k configs at the measured parallel rate.
- N4 is criterion-checked (`overlap: 0`); keep `check_trainset` semantics
  unchanged (original row partition, M002 manifest hashes).
- Tests: `lattice_scorer/tests/test_trainset_parallel.py`, offline, with an
  injected in-memory stream and fixture Mozc (as `lattice_scorer/tests/test_trainset.py`
  does); the E1/E2 tests below; `rows_per_subset: all`; the count function;
  an already-complete rerun is a no-op; a different-config directory exits 2;
  `build-log.jsonl` records the worker count. Keep every existing test in
  `lattice_scorer/tests/test_trainset.py` passing; adjust only a test whose
  premise was "a rebuild overwrites the directory", and say so in the Log.

## Interface contract

- Trainset commands, run from `lattice_scorer/`: `uv run python -m lattice_scorer.trainset build --config CONFIG [--out-dir DIR] [--mozc-dir data/mozc] [--workers N] [--stop-after-shards K]` (rerunning the same command resumes; a complete build is a no-op with exit 0); `uv run python -m lattice_scorer.trainset check --config CONFIG [--shards DIR]` (unchanged: prints `overlap: 0`, exit 0); `uv run python -m lattice_scorer.trainset count --config CONFIG --out FILE`. Bad config or missing input exits 2 with `error: ...`.
- Trainset directory: `meta.json` + `shard-NNNNN.npz` exactly as M003 (`open_trainset`, `Trainset.read_shard`, `Trainset.shard_sizes`, `Trainset.meta` unchanged) plus `build-log.jsonl` (JSON lines, each with an `event` key in `start`/`resume`/`progress`/`stopped`/`done`, the `done` record carrying `workers`, `samples`, `seconds`, `samples_per_second`). `meta.json` and the shards do not depend on the worker count or on interruptions.
- Config files and output dirs: `lattice_scorer/configs/trainset-m004-2m.yaml` → `data/trainset/m004-2m` (1,000,000 per subset); `lattice_scorer/configs/trainset-m004-400k.yaml` → `data/trainset/m004-400k` (200,000 per subset); `lattice_scorer/configs/trainset-smoke-parallel.yaml` → `data/trainset/smoke-parallel`.
- Count output JSON: `{"dataset_revision": str, "subsets": {<subset file name>: {"rows": int, "train_partition": int}}, "seconds": float}`.

## Intent coverage

- SC3

## Acceptance criteria

1. SC3: the build runs with N spawn workers and resumes by rerunning the same command; the smoke Verify builds `configs/trainset-smoke-parallel.yaml` with 1 worker, and with 3 workers stopped after one shard then resumed, and `diff -r -x build-log.jsonl` finds them identical; `meta.json` `per_subset` records each subset's streamed rows, train-partition rows, covered and selected counts, augmentation counts, and drop reasons; `check` on the resumed build prints `overlap: 0`; the count subcommand writes per-subset streamed row counts.
2. E1 (held-out, `test_e1_parallel_equals_single_process`): 並列で作った学習データは、同じ設定とシードで並列数を変えても、単一プロセスで作った場合と同じサンプル集合・順序・シャードの中身になる. The test builds the same synthetic config with 1, 2, and 3 workers and asserts byte-identical `meta.json` and shards.
3. E2 (held-out, `test_e2_resume_equals_uninterrupted`): 作成を途中で止めて同じコマンドで再開すると、重複も欠落もなく、止めずに作った場合と同じ結果になる。書きかけのシャードは使われない. The test stops a build after K shards, plants a truncated temporary/partial shard file, resumes, and asserts the result equals the uninterrupted build byte for byte; it also kills a worker-backed build mid-shard (or simulates the crash point) and resumes.
4. `rows_per_subset: all` processes a subset to the end of its (injected) stream and `streamed` equals the stream length; M003 configs without `workers` still load and build.
5. `lattice_scorer/reports/m004/trainset-throughput.json` records the 1-worker and N-worker throughput of `configs/trainset-throughput.yaml`, `identical: true`, and projected hours for the 2M and 400k configs.
6. `lattice_scorer/tests/test_evalset.py` passes unchanged and no file under `lattice_scorer/src/lattice_scorer/evalset/` or `lattice_scorer/configs/trainset*.yaml` of M003 changes.

## Verify

```bash
test -s lattice_scorer/tests/test_trainset_parallel.py && test -s lattice_scorer/reports/m004/trainset-throughput.json && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && cd tests && uv run pytest -rs test_trainset_parallel.py test_trainset.py test_evalset.py && cd .. && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml --out-dir data/trainset/sp-serial --workers 1 && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml --out-dir data/trainset/sp-par --workers 3 --stop-after-shards 1 && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke-parallel.yaml --out-dir data/trainset/sp-par --workers 3 && diff -r -x build-log.jsonl data/trainset/sp-serial data/trainset/sp-par && uv run python -m lattice_scorer.trainset check --config=configs/trainset-smoke-parallel.yaml --shards data/trainset/sp-par | grep -x "overlap: 0"'
```

Heavy: yes

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T002 (coder): implemented. `trainset/parallel.py` adds `OrderedPool` (spawn ProcessPoolExecutor, in-order results, at most 4×workers chunks in flight; in-process for 1 worker). `trainset/build.py`: per-row work moved to `process_candidate` (workers load normalizer+Mozc once via `MozcResources`; tests pass fixtures by value via `InlineResources`); parent draws candidates in M003 selection order and records the stream counters at each draw, so `streamed`/`train_partition` equal the serial values even though workers run ahead. Resume: `.build-progress.json` (static meta, shard sizes, subset index, candidates consumed, counters, aggregates) replaced atomically (fsync+rename) after each shard; rerun replays the selection to that point, removes `.tmp`/unrecorded shard files, and continues; meta.json is written last and the progress file then removed. Complete same-config dir → no-op (`already complete`); other config / unknown files / shards without progress → `TrainsetDirError` (CLI exit 2, nested key named, nothing deleted). `rows_per_subset: all` (config `None`, meta `"all"`); `workers` config key (default 1, not in meta) and `--workers`/`--stop-after-shards`; `count` subcommand (`count_subsets`). `build-log.jsonl` (CLI only) gets start/resume/progress/stopped/done with workers and timings. `shards.py`: shard and meta writes fsync before rename; `ShardWriter(resume_sizes=, on_shard=)`, default behaviour (used by `write_trainset`) unchanged. With workers>1 the CLI parent loads only id.def. Serial output checked byte-identical (meta + 109 shards) to the base bd7f629 builder on the test fixture.
- 2026-12-14 — build_T002: adjusted one existing test in `tests/test_trainset.py` (`test_e1_rebuild_is_byte_identical`), whose premise was "a rebuild with another config overwrites the directory": it now asserts the rebuild is refused (`TrainsetDirError`), the same-config rerun is a no-op, and the 10-row build goes to a fresh directory with only its own two shards. No other existing test changed.
- 2026-12-14 — build_T002: throughput (`configs/trainset-throughput.yaml`, 2000/subset, shard_size 250, 16 CPUs): 1 worker 161 samples/s end-to-end (183 steady), 12 workers 131 end-to-end (387 steady; ~17 s worker start-up dominates this small run); outputs identical (diff -r -x build-log.jsonl). Projection at the 12-worker steady rate: 2M ≈ 1.44 h (single process 3.04 h), 400k ≈ 0.29 h. Each worker holds ~1 GB (Mozc); m004 configs use workers 12. Recorded in `lattice_scorer/reports/m004/trainset-throughput.json`.
- 2026-12-14 — build_T002: Verify (dispatch_driver verify --task-id T002): pass — 38 passed (test_trainset_parallel 11, test_trainset 10, test_evalset 17), sp-serial vs stopped+resumed 3-worker sp-par identical, check `overlap: 0`.
- 2026-12-14 — orchestrator Verify (sidecar gsd-path-verify/task-t002-verify): pass, exit 0; output tail:
  ```
   + tzdata==2026.6
   + xxhash==4.1.0
  loading Mozc dictionary from mozc/ ...
  train_wikipedia.jsonl: streaming and selecting up to 100 covered training rows ...
  train_wikipedia.jsonl: selected 100 of 193 prepared (1230 streamed, 1193 train-partition); partial 25, head_to_context 12, empty_context 10, no_inner_boundary 2, cut_rejected 0
  train_llm-jp-corpus-v3.jsonl: streaming and selecting up to 100 covered training rows ...
  train_llm-jp-corpus-v3.jsonl: selected 100 of 150 prepared (1189 streamed, 1150 train-partition); partial 23, head_to_context 22, empty_context 5, no_inner_boundary 0, cut_rejected 0
  wrote 200 samples in 7 shards to data/trainset/sp-serial in 5.5 s (36.2 samples/s)
  loading Mozc id.def from mozc/ (each of 3 workers loads the dictionary) ...
  train_wikipedia.jsonl: streaming and selecting up to 100 covered training rows ...
  stopped after 1 shards written by this run; rerun the same command to resume
  loading Mozc id.def from mozc/ (each of 3 workers loads the dictionary) ...
  resuming after 1 complete shards (32 samples)
  train_wikipedia.jsonl: streaming and selecting up to 100 covered training rows ...
  train_wikipedia.jsonl: replaying the selection over 67 recorded candidates ...
  train_wikipedia.jsonl: selected 100 of 193 prepared (1230 streamed, 1193 train-partition); partial 25, head_to_context 12, empty_context 10, no_inner_boundary 2, cut_rejected 0
  train_llm-jp-corpus-v3.jsonl: streaming and selecting up to 100 covered training rows ...
  train_llm-jp-corpus-v3.jsonl: selected 100 of 150 prepared (1189 streamed, 1150 train-partition); partial 23, head_to_context 22, empty_context 5, no_inner_boundary 0, cut_rejected 0
  wrote 200 samples in 7 shards to data/trainset/sp-par in 21.0 s (9.5 samples/s)
  checked 200 rows against 4829 eval-set hashes
  ```
