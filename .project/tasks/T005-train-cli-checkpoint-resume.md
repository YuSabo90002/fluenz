---
id: T005
title: Add train.py — shard loader, fp32/bf16 training loop, JSONL log, atomic checkpoints, and exact resume
wave: 2
deps: [T001, T002, T003, T004]
status: pending
agent: null
base: null
worktree: null
task_branch: null
files:
  - lattice_scorer/train.py
  - lattice_scorer/src/lattice_scorer/training/__init__.py
  - lattice_scorer/src/lattice_scorer/training/__main__.py
  - lattice_scorer/src/lattice_scorer/training/config.py
  - lattice_scorer/src/lattice_scorer/training/loop.py
  - lattice_scorer/src/lattice_scorer/training/checkpoint.py
  - lattice_scorer/configs/train-causal.yaml
  - lattice_scorer/configs/train-bidirectional.yaml
  - lattice_scorer/configs/train-smoke-causal.yaml
  - lattice_scorer/configs/train-smoke-bidirectional.yaml
  - lattice_scorer/tests/test_train.py
---

# T005 — Add train.py — shard loader, fp32/bf16 training loop, JSONL log, atomic checkpoints, and exact resume

## Context

This task delivers the surface `train.py CLI と学習ログ` (INTENT Surfaces).
train.py trains a `LatticeScorer` (T004) from the T003 shards with the
existing `crf_loss` (T002 made it device-agnostic). Numerics (SYNTHESIS
"Training numerics", INTENT E5): on GPU the encoders and MLPs run under bf16
autocast while the CRF forward/backward, logsumexp, and the α term stay fp32;
CPU is fp32; the intra-op thread count comes from config (default 8) — the
inspect timing showed thread oversubscription collapses the scatter-based DP.
Checkpoints (SYNTHESIS "Checkpoint and resume", INTENT SC3, E9–E11) hold the
model, optimizer, RNG states, step, config, Mozc SHA, dataset revision,
subsets, and vocabulary; they are written to a temp file and renamed; the
same command resumes from the latest; a config/Mozc SHA/dataset revision
mismatch exits 2 naming the item; an interrupted-then-resumed CPU run
matches an uninterrupted one within 1e-6. The log (spec §13, INTENT SC1)
records the seed, the whole config, the Mozc commit, the dataset revision,
the training subsets and counts, and the device used. A ROCm crash mid-run
is handled by resuming, possibly on CPU, so the device is not part of the
resume identity.

## Approach

- `lattice_scorer/train.py` is a thin wrapper over
  `lattice_scorer.training.main`, like `lattice_scorer/eval.py`;
  `python -m lattice_scorer.training` behaves the same. CLI conventions as
  the eval CLI: strict config validation naming the key, `error: ...` exit 2
  for config, missing trainset, or checkpoint mismatch, exit 1 for run
  errors, progress on stderr, relative paths in configs resolved against
  `lattice_scorer/`.
- Call `configure_rocm_env()` before any GPU call, then `resolve_device` with
  `--device` or `runtime.device`; `torch.set_num_threads(runtime.threads)`.
  Autocast (`torch.autocast("cuda", dtype=torch.bfloat16)`) wraps only the
  model forward on a GPU device; the model already returns fp32 and
  `crf_loss` runs outside autocast. Loss = mean per-sample `crf_loss`;
  non-finite loss is a run error (exit 1) that names the step, never a
  silent skip.
- Vocabulary from `meta.json` `charset` via `Vocab.build`, cost statistics
  from `cost_stats`, `num_pos_ids` from meta; require
  `model.ctx_max_len == meta ctx_max_len` (else exit 2 naming it). Save the
  vocabulary in the checkpoint and reuse that saved one on resume and in
  `load_checkpoint_model` (E4: evaluation uses the same vocabulary).
- Data order: a pure function of (seed, epoch) — a seeded permutation of
  shard order and of samples within each shard, so each shard is read once
  per epoch — with batches cut from that order; the position to resume from
  is derived from the step alone. DataLoader workers (count from
  `runtime.num_workers`) run `build_batch` (packing included) and return CPU
  tensors; the main process moves them to the device. Results must not
  depend on `num_workers` (no worker-side randomness).
- Checkpoint `checkpoint.pt` in the out dir, written as
  `checkpoint.pt.tmp` then `os.replace` (atomic on the same filesystem),
  every `runtime.checkpoint_every` steps, on `--stop-after-steps`, and at the
  end. It stores model and optimizer state dicts, torch CPU (and CUDA when
  used) RNG states plus Python/NumPy RNG state, step, the config dict, the
  trainset meta identity (`mozc_commit`, `dataset_revision`, `subsets`), the
  vocabulary dict, and cost stats. On start: no checkpoint → fresh; a
  checkpoint whose step ≥ `train.steps` → `already_complete`, exit 0, no
  training; a mismatch of any non-`runtime` config key, `mozc_commit`,
  `dataset_revision`, or `subsets` → exit 2 `error: checkpoint mismatch:
  <item>`; otherwise resume. A stale `checkpoint.pt.tmp` is ignored and
  replaced.
- `--stop-after-steps K` stops after step K (checkpoint, `stopped` record,
  exit 0); it simulates an interruption so that rerunning the same command
  resumes (walkthrough and project Verify). It is not part of the config.
- Log `log.jsonl` (append across invocations) and `config.yaml` (verbatim
  copy of the config file) in the out dir, records as in the Interface
  contract. Records carry settings and numbers only — never dataset text.
- N4 (judgment prohibition) — Must not: データセットの本文、学習シャード、チェックポイントをリポジトリにコミットする。
  Detail: 生成物は git-ignore された `lattice_scorer/data/` に置く。HEAD の `git ls-files` に本文・シャード・チェックポイントがないことをレビューで確認する。
  Out dirs in every documented command live under data/runs; tests write
  only to `tmp_path`.
- Configs: `lattice_scorer/configs/train-causal.yaml` and
  `lattice_scorer/configs/train-bidirectional.yaml` (trainset
  data/trainset/m003, the spec §7.1 model defaults, `direction` differing,
  alpha_init 0.0009, ctx_max_len 32, steps and batch size sized for about
  100k samples — T008 may tune them; runtime device auto, threads 8);
  `lattice_scorer/configs/train-smoke-causal.yaml` and
  `lattice_scorer/configs/train-smoke-bidirectional.yaml` (trainset
  data/trainset/smoke, a tiny model, a handful of steps, CPU, so the smoke
  chain finishes in minutes).
- Tests (`lattice_scorer/tests/test_train.py`, CPU, offline): synthetic
  trainsets written with `write_trainset` from hand-made lattices (include
  identity-node surfaces with digits/Latin/symbols and an empty context);
  E4, E5, E9, E10, E11 as named in Acceptance criteria; the log fields of
  SC1; `train.py` wraps `main`; and a real-output test that runs only when
  `LATTICE_TRAIN_LOG` names a `log.jsonl` produced by the stop-then-resume
  smoke run: it checks a `stopped` record at step 2, a later `start` with
  `resumed_from_step: 2`, a final `done` at the config's `train.steps`, and
  the SC1 metadata (`mozc_commit` equal to `lattice_scorer.dict.fetch.MOZC_COMMIT`,
  `dataset_revision` equal to `lattice_scorer.data.stream.DATASET_REVISION`).
  For E10, interrupt the write (e.g. monkeypatch the serializer to raise
  mid-write, or kill a subprocess while writing) and show the previous
  checkpoint still loads and resume continues from it.

## Interface contract

- `lattice_scorer.device.configure_rocm_env() -> None` sets `ROCR_VISIBLE_DEVICES` to `"0"` when it is unset (leaves an existing value); CLIs call it before the first GPU call.
- `lattice_scorer.device.resolve_device(name: str) -> torch.device`: `"cpu"` → `torch.device("cpu")`; `"cuda"` → `torch.device("cuda", 0)`, raising `RuntimeError` when `torch.cuda.is_available()` is False; `"auto"` → `cuda:0` when available, else `cpu`; any other name raises `ValueError`. ROCm torch exposes the HIP GPU as `cuda`.
- `lattice_scorer.crf.batched.batched_log_partition`, `batched_gold_log_partition`, and `crf_loss` keep their signatures and fp32 requirement and run on the device of the score tensors when the batch tensors are on that same device; `LatticeBatch.to(device)` and `DagBatch.to(device)` exist.
- `lattice_scorer.trainset.TrainSample`: frozen dataclass `(subset: str, source_row_index: int, source_content_hash: str, left_context: str, reading: str, packed: PackedLattice, augment: tuple[str, ...])`; `reading` is the normalized reading of the sample's (possibly cut) input and `packed` its lattice from `pack_sample(lattice, connection, gold)` with `packed.has_gold` True; `left_context` is already truncated to the last `ctx_max_len` characters (empty string when the row has none); `augment` lists the applied transforms in the order (`partial`, `head_to_context`, `empty_context`), each at most once.
- `lattice_scorer.trainset.write_trainset(out_dir: pathlib.Path, samples: Iterable[TrainSample], meta: Mapping[str, Any], shard_size: int) -> None` writes `meta.json` and shard files `shard-00000.npz`, `shard-00001.npz`, … (`shard_size` samples each, last one shorter) deterministically; `meta` is written as given plus `shard_sizes`.
- `lattice_scorer.trainset.open_trainset(path: pathlib.Path) -> Trainset`; `Trainset.meta: dict` (the parsed `meta.json`), `len(trainset)` (total samples), `Trainset.shard_sizes: tuple[int, ...]`, `Trainset.read_shard(index: int) -> list[TrainSample]` (loads only that shard, samples in stored order); a missing directory or `meta.json` raises `FileNotFoundError` naming the path.
- Trainset `meta.json` keys (at least): `dataset_revision` (str), `mozc_commit` (str), `seed` (int), `ctx_max_len` (int), `subsets` (object: subset file name → selected sample count), `total` (int), `per_subset` (object: subset → integers `streamed`, `train_partition`, `covered`, `selected`, `partial`, `head_to_context`, `empty_context`, `no_inner_boundary`), `charset` (str: sorted unique characters of every reading, left context, and node surface), `cost_stats` (object `{"mean": float, "std": float}` over non-BOS/EOS node costs), `num_pos_ids` (int), `config` (object, the build config), `shard_sizes` (list of int).
- Trainset commands, run from `lattice_scorer/`: `uv run python -m lattice_scorer.trainset build --config CONFIG [--out-dir DIR] [--mozc-dir data/mozc]` (DIR defaults to the config's `out_dir`); `uv run python -m lattice_scorer.trainset check --config CONFIG [--shards DIR]` prints `overlap: 0` and exits 0 when every row's original belongs to the training partition and no row's content hash is in the M002 manifest, otherwise prints `overlap: <n>` plus one `subset row_index` line per failing row and exits 1; a bad config or missing input exits 2 with `error: ...`.
- Trainset config files: `lattice_scorer/configs/trainset.yaml` (50,000 rows per subset, out_dir data/trainset/m003) and `lattice_scorer/configs/trainset-smoke.yaml` (small, out_dir data/trainset/smoke).
- `lattice_scorer.model.Vocab`: special ids `Vocab.PAD == 0`, `Vocab.UNK == 1`, `Vocab.SEP == 2`; `Vocab.build(charset: str) -> Vocab` assigns ids 3.. to the distinct characters of `charset` in sorted order; `Vocab.encode(text: str) -> list[int]` maps a character outside the vocabulary to `UNK`; `len(vocab)` is the embedding size; `Vocab.to_dict() -> dict` and `Vocab.from_dict(d: Mapping[str, Any]) -> Vocab` round-trip exactly (JSON-serializable).
- `lattice_scorer.model.CostStats`: frozen dataclass `(mean: float, std: float)`; standardized cost = `(cost - mean) / std`.
- `lattice_scorer.model.ModelItem`: frozen dataclass `(left_context: str, reading: str, packed: PackedLattice)`; `reading` is the normalized reading whose positions the lattice nodes' `start`/`end` index.
- `lattice_scorer.model.build_batch(items: Sequence[ModelItem], vocab: Vocab, cost_stats: CostStats, ctx_max_len: int) -> ModelBatch` returns CPU tensors; tokens per item are `vocab.encode(left_context[-ctx_max_len:]) + [Vocab.SEP] + vocab.encode(reading)` (just `[Vocab.SEP] + vocab.encode(reading)` when the context is empty), padded with `Vocab.PAD`; `ModelBatch.packed` is `lattice_scorer.crf.packed.collate([item.packed for item in items])`; `ModelBatch.to(device) -> ModelBatch` moves every tensor including `packed`.
- `lattice_scorer.model.ModelConfig.from_dict(d: Mapping[str, Any]) -> ModelConfig` with keys `direction` (`"causal"` or `"bidirectional"`), `d_model`, `layers`, `heads`, `ffn`, `dropout`, `ctx_max_len`, `max_reading_len`, `cand_hidden`, `pos_dim`, `attention_backend` (one of `lattice_scorer.device.ATTENTION_BACKENDS`), `alpha_init`; a missing or unknown key or a bad value raises `lattice_scorer.model.ModelConfigError` (a `ValueError`) whose message names the key; `ModelConfig.to_dict() -> dict` round-trips.
- `lattice_scorer.model.LatticeScorer(config: ModelConfig, vocab_size: int, num_pos_ids: int)` is a `torch.nn.Module`; `forward(batch: ModelBatch) -> tuple[torch.Tensor, torch.Tensor]` returns fp32 `node_scores` of shape `[batch.packed.num_nodes]` (exactly 0 at BOS/EOS) and fp32 `edge_scores` of shape `[batch.packed.num_edges]` equal to `-alpha * batch.packed.edge_conn_cost`, both in the global packed order that `lattice_scorer.crf.batched.crf_loss(batch.packed.lattice, batch.packed.gold, node_scores, edge_scores)` expects; `LatticeScorer.alpha` is a scalar `nn.Parameter` initialised to `config.alpha_init`; `LatticeScorer.candidate_encoder` is a submodule whose output depends only on node surface, lid, rid, standardized cost, and is_unk.
- Training command, run from `lattice_scorer/`: `uv run python train.py --config CONFIG --out-dir DIR [--device auto|cpu|cuda] [--stop-after-steps K]` (same as `uv run python -m lattice_scorer.training ...`; `lattice_scorer.training.main(argv: list[str] | None = None) -> int`). DIR receives `config.yaml` (verbatim copy of CONFIG), `log.jsonl`, and `checkpoint.pt` (latest, written as `checkpoint.pt.tmp` then `os.replace`). Exit 0 on completion, after `--stop-after-steps`, and when already complete; exit 2 with `error: ...` for a bad config key, a missing trainset, or `error: checkpoint mismatch: <item>` where item is `config.<dotted key>`, `mozc_commit`, `dataset_revision`, or `subsets`; exit 1 for run errors.
- `log.jsonl`: one JSON object per line, appended across invocations. Every invocation first writes `{"event": "start", "seed", "config", "mozc_commit", "dataset_revision", "subsets", "total_samples", "device", "torch_version", "threads", "resumed_from_step"}` (`config` is the whole config dict, `subsets` the trainset's subset → count object, `device` the resolved device string, `resumed_from_step` null on a fresh start, else the checkpoint step); then `{"event": "step", "step", "loss", "alpha", "lr", "seconds"}` every `runtime.log_every` steps and at the last step; `{"event": "checkpoint", "step"}` per checkpoint write; and one terminal record: `{"event": "done", "step"}`, `{"event": "stopped", "step"}`, or `{"event": "already_complete", "step"}`.
- Train config keys: `seed` (int), `trainset` (path), `model` (a `ModelConfig` dict), `optim` (object), `train` (object with at least `steps` and `batch_size`), `runtime` (object with `device`, `threads` default 8, `num_workers`, `log_every`, `checkpoint_every`). The checkpoint mismatch check compares every key except those under `runtime`.
- Train config files: `lattice_scorer/configs/train-causal.yaml`, `lattice_scorer/configs/train-bidirectional.yaml` (trainset data/trainset/m003), `lattice_scorer/configs/train-smoke-causal.yaml`, `lattice_scorer/configs/train-smoke-bidirectional.yaml` (trainset data/trainset/smoke).
- `lattice_scorer.training.load_checkpoint_model(path: pathlib.Path, device: torch.device) -> LoadedModel`; `LoadedModel` is a frozen dataclass with `model` (`LatticeScorer` in eval mode on `device`), `vocab: Vocab`, `model_config: ModelConfig`, `cost_stats: CostStats`, `step: int`, and `meta: dict` with keys `seed`, `config`, `mozc_commit`, `dataset_revision`, `subsets`; a missing file raises `FileNotFoundError` naming the path.
- `lattice_scorer.training.load_train_config(path: pathlib.Path) -> TrainConfig` (raises `lattice_scorer.training.TrainConfigError`, a `ValueError` naming the key); `lattice_scorer.training.Trainer(cfg: TrainConfig, device: torch.device)` builds the trainset reader, vocabulary, model, and optimizer from `cfg` starting at step 0; `Trainer.batches() -> Iterator[ModelBatch]` yields CPU batches in training order; `Trainer.train_step(batch: ModelBatch) -> float` moves the batch to the device, runs forward (bf16 autocast on GPU), fp32 `crf_loss`, backward, and the optimizer step, increments the step, and returns the mean loss; `TrainConfig.trainset` (path) and `TrainConfig.train_batch_size` (int) are readable.

## Intent coverage

- SC1
- SC3

## Acceptance criteria

1. SC1: train.py runs a config to its configured step count and writes `config.yaml` (equal to the config file) and `log.jsonl` whose `start` record carries the seed, the whole config, the Mozc commit, the dataset revision, the training subsets with their counts, the total sample count, and the device used, ending with `done` at `train.steps`; the smoke configs complete on CPU for both directions.
2. SC3: rerunning the same command after a stop resumes from `checkpoint.pt` (model, optimizer, RNG, step, config, Mozc SHA, dataset revision, subsets, vocabulary) and the new `start` record carries `resumed_from_step`; the `LATTICE_TRAIN_LOG` real-output test passes on the Verify's stop-at-2-then-resume smoke run.
3. E4 (held-out, `test_e4_vocab_from_training_chars_saved_with_checkpoint`): 文字語彙は学習データの読み・左文脈・ノード表記（identity ノードの数字・英字・記号を含む）から作り、語彙にない文字は UNK に写して異常終了しない。語彙はチェックポイントと一緒に保存し、評価で同じものを使う。
4. E5 (held-out, `test_e5_bf16_autocast_loss_matches_fp32`): GPU では encoder と MLP を bf16 autocast、CRF・logsumexp・α 項は fp32。損失は有限で、同じバッチの CPU fp32 と GPU の損失の差は相対 1e-2 以内（GPU が使えるとき）. The test always checks that CRF inputs are fp32 and the loss is finite, compares CPU fp32 with CPU bf16 autocast of the same batch within relative 1e-2 as a proxy, and compares CPU fp32 with the GPU when `torch.cuda.is_available()` (skipped otherwise; T007 runs it on the GPU).
5. E9 (held-out, `test_e9_resume_matches_uninterrupted`): CPU の小さな設定で、k step で止めて再開した学習と止めずに回した学習の、最終パラメタの差が 1e-6 以内（step・optimizer・RNG・データの位置が戻る）.
6. E10 (held-out, `test_e10_checkpoint_write_is_atomic`): チェックポイントは一時ファイルへ書いてから rename し、書き込み途中で止まっても直前の最新チェックポイントが読める.
7. E11 (held-out, `test_e11_fresh_complete_and_mismatch`): チェックポイントがなければ最初から始め、設定のステップ数まで終わっていれば追加の学習をせずに終了する。設定・Mozc SHA・データセットリビジョンがチェックポイントと違うときは再開せずに exit 2 でその項目を示す.
8. `load_checkpoint_model`, `load_train_config`, and `Trainer` behave as in the Interface contract; a non-finite loss exits 1 naming the step.

## Verify

```bash
test -s lattice_scorer/tests/test_train.py && test -s lattice_scorer/train.py && test -s lattice_scorer/configs/train-smoke-causal.yaml && test -s lattice_scorer/configs/train-smoke-bidirectional.yaml && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && cd tests && uv run pytest -rs test_train.py test_model.py && cd .. && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke.yaml && rm -rf data/runs/verify-causal data/runs/verify-bidirectional && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/verify-causal --stop-after-steps 2 && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/verify-causal && uv run python train.py --config=configs/train-smoke-bidirectional.yaml --out-dir data/runs/verify-bidirectional && cd tests && LATTICE_TRAIN_LOG=$OLDPWD/data/runs/verify-causal/log.jsonl uv run pytest -rs test_train.py'
```

Heavy: yes

## Log

- 2026-12-14 — created by planner
