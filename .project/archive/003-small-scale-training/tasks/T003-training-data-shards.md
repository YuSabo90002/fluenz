---
id: T003
title: Build the augmented training set from the training partition into deterministic shards, with the overlap check
wave: 2
deps: [T002]
status: done
agent: build_T003
base: 356ee025b441c559cb09f6d45ba6037f9ac46bd7
worktree: null
task_branch: null
files:
  - lattice_scorer/src/lattice_scorer/trainset/__init__.py
  - lattice_scorer/src/lattice_scorer/trainset/__main__.py
  - lattice_scorer/src/lattice_scorer/trainset/config.py
  - lattice_scorer/src/lattice_scorer/trainset/augment.py
  - lattice_scorer/src/lattice_scorer/trainset/build.py
  - lattice_scorer/src/lattice_scorer/trainset/shards.py
  - lattice_scorer/configs/trainset.yaml
  - lattice_scorer/configs/trainset-smoke.yaml
  - lattice_scorer/tests/test_trainset.py
---

# T003 — Build the augmented training set from the training partition into deterministic shards, with the overlap check

## Context

Spec §6.3–§6.5 and SYNTHESIS Settled "Training data": training rows come
from the training partition only — `is_train_row` evaluated on the original
full row before any augmentation, because hashing a cut or shifted row gives
a different content hash and could admit eval content (evidence-codebase.md
"The train/eval partition hashes the full row"). 50,000 covered sentences per
subset (100,000 total) are selected from `train_wikipedia.jsonl` and
`train_llm-jp-corpus-v3.jsonl` at revision
7d9c9ea36347b638a627c1d264da48ebc7eb38aa by the same seeded buffered shuffle
as the M002 eval set; covered rows run at about 60% of streamed rows, so
expect roughly 170k streamed training rows and one lattice + gold DP each.
Left context is truncated to the last 32 characters (`ctx_max_len`); 20% of
rows move the head of the output into the left context, 10% get an empty
context, 30% are cut to partial input, all cuts at inner gold-path node
boundaries reusing the eval-set cut rule. Shards store the T002
`PackedLattice` arrays (lattice, gold state edges, packing arrays, per-edge
connection costs) so training never rebuilds lattices, plus the subset label
per row. A check command proves `overlap: 0` against the M002 eval set
(INTENT SC1, E1–E3, N1; DOCS-AUDIT #12, #4).

## Approach

- Reuse, do not modify, M001/M002 code: `lattice_scorer.data.stream.stream_subset`,
  `lattice_scorer.evalset.partition.is_train_row` / `content_hash` /
  `partition_of`, `lattice_scorer.coverage.classify.prepare_row` with the
  `lattice_scorer/configs/evalset.yaml` filters and lattice settings, and
  from `lattice_scorer.evalset.build` `derived_rng`, the buffered shuffle,
  `cut_candidates`, and `choose_cut` (import the private helper rather than
  editing the frozen evalset module). Load Mozc with
  `key_normalizer=normalizer.normalize_key`, as the coverage and eval CLIs do.
- Selection: per subset, stream rows in file order, keep rows with
  `is_train_row(row, normalizer)` true, select through the seeded buffered
  shuffle (seed and buffer size from the config), `prepare_row`, keep COVERED
  rows until `rows_per_subset` are kept. Rows without a gold path are dropped
  and counted (M002 decision point 8). Each selected row yields exactly one
  training sample (augmentation transforms it in place), so the total equals
  2 × `rows_per_subset`.
- Augmentation per selected row, each by an independent draw from
  `derived_rng(seed, <kind>, subset, row_index)` so the result does not
  depend on processing order: partial input (30%), head-to-context (20%),
  empty context (10%). Cuts use `choose_cut` on the row's lattice and gold
  (best gold path under neural-free β = α = 1.0); a cut `(reading_pos,
  output_pos)` maps to the original string through the normalized reading's
  offsets. Partial: input = original prefix up to the cut, output =
  `output[:output_pos]`. Head-to-context: left context = original context +
  `output[:output_pos]`, input = original suffix from the cut, output =
  `output[output_pos:]`. Re-normalize the transformed input, check it equals
  the matching slice of the original reading, rebuild its lattice and gold
  (`gold_paths`), and do not reapply the length filter; a row with no inner
  boundary, or whose transformed sample fails these checks, keeps its
  untransformed form and is counted (`no_inner_boundary`, or a separate
  counter). Then truncate the left context to its last `ctx_max_len`
  characters; a missing (`None`) or empty context stays the empty string.
- Shards: `write_trainset`/`open_trainset` as in the Interface contract.
  Output must be byte-identical across rebuilds with the same config and seed
  (E1): fixed row order, deterministic serialization (no zip timestamps or
  other wall-clock data in files; a fixed `ZipInfo` date or an uncompressed
  fixed layout), JSON with sorted keys. Read lazily: `read_shard` loads one
  shard; nothing loads the whole set into memory (100k lattices with stored
  edges are many GB; see T002's packtime bytes per sample, and use
  compression).
- `meta.json` holds aggregates and settings: counts, `charset` (sorted
  unique characters of readings, left contexts, and node surfaces including
  identity-node digits, Latin letters, and symbols — E4's vocabulary source),
  `cost_stats` over non-BOS/EOS node costs (for the candidate encoder's
  standardized cost), `num_pos_ids` (the Mozc id.def size), and the config.
  The source rows' text is stored only inside shards under the git-ignored
  `lattice_scorer/data/` tree.
- N4 (judgment prohibition) — Must not: データセットの本文、学習シャード、チェックポイントをリポジトリにコミットする。
  Detail: 生成物は git-ignore された `lattice_scorer/data/` に置く。HEAD の `git ls-files` に本文・シャード・チェックポイントがないことをレビューで確認する。
  Both configs put `out_dir` under data/trainset; nothing this task writes
  at run time goes elsewhere.
- Check command: for every shard row recompute the original row's content
  hash from the stored original input/output (keep them in the shard row for
  this), require `partition_of == "train"`, and require the hash to be absent
  from the content hashes of `lattice_scorer/evalsets/m002/manifest.tsv`;
  print `overlap: 0` and exit 0, else the count and the failing rows'
  subset/source_row_index (no text) and exit 1 (N1).
- CLI conventions as `lattice_scorer.evalset.__main__`: strict config
  validation naming the key, `error: ...` with exit 2 for config or missing
  inputs, progress on stderr, relative paths resolved against
  `lattice_scorer/`.
- Configs: `lattice_scorer/configs/trainset.yaml` (rows_per_subset 50000,
  ctx_max_len 32, fractions 0.2 / 0.1 / 0.3, seed, buffer size, shard size,
  out_dir data/trainset/m003, evalset config path) and
  `lattice_scorer/configs/trainset-smoke.yaml` (same rules, rows_per_subset
  around 100, out_dir data/trainset/smoke) — the smoke set feeds T005–T007
  and the project Verify, so keep it small enough to build in a few minutes.
- Tests (`lattice_scorer/tests/test_trainset.py`, offline): fixture Mozc
  and in-memory rows injected through a stream function argument; E1–E3 as
  named in Acceptance criteria; a row whose cut/shifted text would hash into
  the eval partition is still accepted or rejected by its original row only
  (N1); the check reports a planted eval-manifest hash; config errors exit 2;
  the charset includes identity-node characters.

## Interface contract

- `lattice_scorer.crf.packed.PackedLattice`: frozen dataclass of NumPy arrays for one lattice in `Lattice.nodes` order (BOS at index 0, EOS last) with at least `reading_length: int`, `node_start`, `node_end`, `node_lid`, `node_rid`, `node_cost` (int32 `[N]`), `node_is_unk` (int8 `[N]`), `surface_codepoints` (int32, the concatenated Unicode code points of the node surfaces) and `surface_offsets` (int32 `[N+1]`, node `i`'s surface is `surface_codepoints[surface_offsets[i]:surface_offsets[i+1]]`), `edge_conn_cost` (float32 `[E]`, `connection.cost(rid[src], lid[dst])` per local edge in `pack_lattices` edge order), `has_gold: bool`, plus edge and gold index arrays whose names and layout T002 chooses.
- `lattice_scorer.crf.packed.pack_sample(lattice: Lattice, connection: ConnectionMatrix, gold: GoldDag | None = None) -> PackedLattice`; with `gold` it raises `ValueError` when `gold.state_edges is None`; without `gold`, `has_gold` is False and no gold information is stored.
- `PackedLattice.to_arrays() -> dict[str, numpy.ndarray]` and `PackedLattice.from_arrays(arrays: Mapping[str, numpy.ndarray]) -> PackedLattice` round-trip every field with equal values and dtypes; the dict keys are plain identifiers and every value is a NumPy array (scalars as 0-d arrays).
- `lattice_scorer.trainset.TrainSample`: frozen dataclass `(subset: str, source_row_index: int, source_content_hash: str, left_context: str, reading: str, packed: PackedLattice, augment: tuple[str, ...])`; `reading` is the normalized reading of the sample's (possibly cut) input and `packed` its lattice from `pack_sample(lattice, connection, gold)` with `packed.has_gold` True; `left_context` is already truncated to the last `ctx_max_len` characters (empty string when the row has none); `augment` lists the applied transforms in the order (`partial`, `head_to_context`, `empty_context`), each at most once.
- `lattice_scorer.trainset.write_trainset(out_dir: pathlib.Path, samples: Iterable[TrainSample], meta: Mapping[str, Any], shard_size: int) -> None` writes `meta.json` and shard files `shard-00000.npz`, `shard-00001.npz`, … (`shard_size` samples each, last one shorter) deterministically; `meta` is written as given plus `shard_sizes`.
- `lattice_scorer.trainset.open_trainset(path: pathlib.Path) -> Trainset`; `Trainset.meta: dict` (the parsed `meta.json`), `len(trainset)` (total samples), `Trainset.shard_sizes: tuple[int, ...]`, `Trainset.read_shard(index: int) -> list[TrainSample]` (loads only that shard, samples in stored order); a missing directory or `meta.json` raises `FileNotFoundError` naming the path.
- Trainset `meta.json` keys (at least): `dataset_revision` (str), `mozc_commit` (str), `seed` (int), `ctx_max_len` (int), `subsets` (object: subset file name → selected sample count), `total` (int), `per_subset` (object: subset → integers `streamed`, `train_partition`, `covered`, `selected`, `partial`, `head_to_context`, `empty_context`, `no_inner_boundary`), `charset` (str: sorted unique characters of every reading, left context, and node surface), `cost_stats` (object `{"mean": float, "std": float}` over non-BOS/EOS node costs), `num_pos_ids` (int), `config` (object, the build config), `shard_sizes` (list of int).
- Trainset commands, run from `lattice_scorer/`: `uv run python -m lattice_scorer.trainset build --config CONFIG [--out-dir DIR] [--mozc-dir data/mozc]` (DIR defaults to the config's `out_dir`); `uv run python -m lattice_scorer.trainset check --config CONFIG [--shards DIR]` prints `overlap: 0` and exits 0 when every row's original belongs to the training partition and no row's content hash is in the M002 manifest, otherwise prints `overlap: <n>` plus one `subset row_index` line per failing row and exits 1; a bad config or missing input exits 2 with `error: ...`.
- Trainset config files: `lattice_scorer/configs/trainset.yaml` (50,000 rows per subset, out_dir data/trainset/m003) and `lattice_scorer/configs/trainset-smoke.yaml` (small, out_dir data/trainset/smoke).

## Intent coverage

- SC1

## Acceptance criteria

1. SC1: `uv run python -m lattice_scorer.trainset check --config configs/trainset-smoke.yaml` on a freshly built smoke set prints `overlap: 0` and exits 0: every shard row's original row belongs to the training partition (hash recomputed from the stored original) and no content hash appears in `lattice_scorer/evalsets/m002/manifest.tsv`; a planted eval-partition row makes it print a non-zero overlap and exit 1.
2. E1 (held-out, `test_e1_rebuild_is_byte_identical`): 同じ設定とシードで学習データを作り直すと、シャードの内容（行の並び、ラティス、正解、水増しの選択）がバイト単位で同じになる。The Verify also rebuilds the smoke set twice and compares the directories byte for byte.
3. E2 (held-out, `test_e2_augmentation_cuts_at_inner_gold_boundaries`): 水増し（出力の先頭側を左文脈へ移す 20%、途中入力 30%）の分割位置は正解経路の内側のノード境界から選び、切った入力は元の読みの前方部分、出力は `state_edges` の対応位置で切る。内側の境界がない行は水増しせずに残し、件数を数える。
4. E3 (held-out, `test_e3_empty_and_truncated_left_context`): 左文脈が空の行（データ由来と、水増しで空にする 10%）でも入力は `[SEP] [読み]` になり学習できる。左文脈は末尾側を残して `ctx_max_len`（既定 32 文字）で切る. (This task stores the empty or truncated context; T004's `build_batch` produces the `[SEP] [読み]` tokens.)
5. `meta.json` carries the per-subset counts (streamed, train_partition, covered, selected, each augmentation, no_inner_boundary), `charset` including identity-node characters, `cost_stats`, `num_pos_ids`, the Mozc commit, and the dataset revision; `lattice_scorer/configs/trainset.yaml` selects 50,000 rows per subset with the 0.2 / 0.1 / 0.3 fractions and ctx_max_len 32.
6. The M002 eval set and its code are untouched: `lattice_scorer/tests/test_evalset.py` passes unchanged and no file under `lattice_scorer/src/lattice_scorer/evalset/` changes.

## Verify

```bash
test -s lattice_scorer/tests/test_trainset.py && test -s lattice_scorer/configs/trainset-smoke.yaml && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && cd tests && uv run pytest -rs test_trainset.py test_evalset.py test_prepare_row.py && cd .. && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke.yaml --out-dir data/trainset/smoke-a && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke.yaml --out-dir data/trainset/smoke-b && diff -r data/trainset/smoke-a data/trainset/smoke-b && uv run python -m lattice_scorer.trainset check --config=configs/trainset-smoke.yaml --shards data/trainset/smoke-a | grep -x "overlap: 0"'
```

Heavy: yes

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T003 (coder): implemented.
  - `trainset/config.py`: strict `load_trainset_config` (missing, wrong-type, out-of-range, and unknown keys raise `ConfigError` naming the key). The filters, lattice settings, normalization table, and M002 manifest come from the frozen `configs/evalset.yaml` through `evalset_config`. That file is read and never changed.
  - `trainset/build.py`: each subset streams in file order. `is_train_row` runs on the original full row, then the M002 `_buffered_shuffle` with `derived_rng(seed, "select", subset)` selects, then `prepare_row`. COVERED rows are kept until `rows_per_subset`; other rows are counted per drop reason under `per_subset.<subset>.dropped`. Samples are written in selection order, subset by subset, without holding lattices in memory. The meta keys are all the contract keys plus `prepared`, `cut_rejected`, `dropped`, `shard_format`, `partition`, `cut_rule`, `evalset_manifest(_sha256)`, `normalization_table(_sha256)`, `reading_length`, and `lattice`. `check_trainset` recomputes each row's hash from the stored original. A row fails when the hash differs from the stored hash, is not `train`, fails `is_train_row`, or is in the manifest.
  - `trainset/augment.py`: independent draws from `derived_rng(seed, kind, subset, row_index)` in the order partial, head_to_context, empty_context. Cuts use `choose_cut`. A cut transform re-normalizes and checks the slice, then rebuilds the lattice and `gold_paths` without the length filter. A failure leaves the sample unchanged and counts it (`no_inner_boundary` / `cut_rejected`). partial+head_to_context takes the second cut on the partial sample's lattice. The context is then truncated to its last `ctx_max_len` characters.
  - `trainset/shards.py`: a standard `.npz` per shard. Members are in sorted order, with a fixed ZipInfo date of 1980-01-01, a fixed mode, and deflate. Each PackedLattice field is stored concatenated with `len__<field>`, plus `reading_length`, `has_gold`, and `rows_json`. The writer is `ShardWriter`, and `write_trainset` wraps it. `open_trainset`/`Trainset.read_shard` loads one shard, and `read_sources` reads text rows only, for the check.
  - Interface note: `TrainSample` has the 7 contract fields in contract order, plus two trailing defaulted fields `source_input`/`source_output` (default `""`). The Approach requires the original text in the shard row for the check, and `write_trainset` receives only `TrainSample`s. Constructing a TrainSample from the 7 contract fields still works.
  - Configs: `trainset.yaml` has 50000/subset, ctx 32, fractions 0.3/0.2/0.1, seed 20261214, buffer 10000, shard 1000, out_dir data/trainset/m003. `trainset-smoke.yaml` has the same rules with 100/subset, buffer 1000, shard 64, out_dir data/trainset/smoke.
  - Tests: `test_trainset.py` has 10 offline tests: E1, E2, E3, N1, selection, meta/charset (full-width identity digit), configs, check with planted manifest hash and planted eval-partition row, and CLI exit 2 cases.
  - Verify (dispatch_driver verify, not evidence): pass, exit 0. 50 passed (trainset 10, evalset 17, prepare_row 23). The two smoke builds are byte-identical (`diff -r` clean), and the check printed `overlap: 0` over 200 rows against 4829 eval-set hashes. Full suite in this worktree: 280 passed, 7 skipped.
  - Smoke build (real data): wikipedia streamed 1230, train_partition 1193, prepared 193, selected 100; partial 25, head_to_context 12, empty_context 10, no_inner_boundary 2, cut_rejected 0. llm-jp streamed 1189, train_partition 1150, prepared 150, selected 100; partial 23, head_to_context 22, empty_context 5, no_inner_boundary 0, cut_rejected 0. Output 2.5 MB over 4 shards, about 12.6 KB/sample compressed.
  - Throughput: 30–44 samples/s after the Mozc load (single process: streaming, prepare_row, augmentation, pack, compression). The projected 100k build is about 40–55 min plus about 10 s of Mozc load, and about 1.3 GB on disk at the smoke bytes/sample.
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t003-verify): pass, exit 0; output tail:
  ```
   + sympy==1.14.0
   + torch==2.15.0+cpu
   + tqdm==4.70.1
   + truststore==0.10.5
   + typing-extensions==4.16.0
   + tzdata==2026.6
   + xxhash==4.1.0
  loading Mozc dictionary from mozc/ ...
  train_wikipedia.jsonl: streaming and selecting up to 100 covered training rows ...
  train_wikipedia.jsonl: selected 100 of 193 prepared (1230 streamed, 1193 train-partition); partial 25, head_to_context 12, empty_context 10, no_inner_boundary 2, cut_rejected 0
  train_llm-jp-corpus-v3.jsonl: streaming and selecting up to 100 covered training rows ...
  train_llm-jp-corpus-v3.jsonl: selected 100 of 150 prepared (1189 streamed, 1150 train-partition); partial 23, head_to_context 22, empty_context 5, no_inner_boundary 0, cut_rejected 0
  wrote 200 samples in 4 shards to data/trainset/smoke-a in 5.4 s (37.2 samples/s)
  loading Mozc dictionary from mozc/ ...
  train_wikipedia.jsonl: streaming and selecting up to 100 covered training rows ...
  train_wikipedia.jsonl: selected 100 of 193 prepared (1230 streamed, 1193 train-partition); partial 25, head_to_context 12, empty_context 10, no_inner_boundary 2, cut_rejected 0
  train_llm-jp-corpus-v3.jsonl: streaming and selecting up to 100 covered training rows ...
  train_llm-jp-corpus-v3.jsonl: selected 100 of 150 prepared (1189 streamed, 1150 train-partition); partial 23, head_to_context 22, empty_context 5, no_inner_boundary 0, cut_rejected 0
  wrote 200 samples in 4 shards to data/trainset/smoke-b in 4.5 s (44.1 samples/s)
  checked 200 rows against 4829 eval-set hashes
  ```
