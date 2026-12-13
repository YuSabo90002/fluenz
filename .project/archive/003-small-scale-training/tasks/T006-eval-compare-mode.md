---
id: T006
title: Add eval.py compare mode — neural-free, causal, and bidirectional in one table on the frozen M002 eval set — and prove the CPU smoke chain end to end
wave: 2
deps: [T001, T002, T003, T004, T005]
status: done
agent: build_T006
base: 602d2aaefe5337c646b354cec9d4b290e04a7ef3
worktree: null
task_branch: null
files:
  - lattice_scorer/eval.py
  - lattice_scorer/src/lattice_scorer/evaluation/__init__.py
  - lattice_scorer/src/lattice_scorer/evaluation/compare.py
  - lattice_scorer/configs/eval-compare.yaml
  - lattice_scorer/configs/eval-compare-smoke.yaml
  - lattice_scorer/tests/test_eval_compare.py
---

# T006 — Add eval.py compare mode — neural-free, causal, and bidirectional in one table on the frozen M002 eval set — and prove the CPU smoke chain end to end

## Context

This task delivers the surface `eval.py によるベースライン対ニューラル比較レポート`
(INTENT Surfaces). The M003 gate (charter, spec §12 M3) is that both neural
models beat the neural-free baseline's overall sentence accuracy top-1 of
64.16%, measured with the same manifest (sha256
6105b4513bb35f8ed5ebd460685437fd4e79bf57f126136686824b7124a1af48), top_n 10,
and the same metric definitions as M002 (SYNTHESIS Settled "Comparison
eval"; INTENT SC2, E6–E8, N2, N3). Today the evaluator is hard-wired to
neural-free scoring (`MODES = ("neural-free",)`, `rank_scores`), and the 区切り
F1 gold side comes from the same scores as the prediction (`score_prediction`
→ `best_gold_path(lattice, gold, scores)`), so passing model scores through
it would silently change the gold reference per model; the gold side must
stay the highest neural-free-scoring gold path. M002's report tests bind
`evaluation.METADATA_KEYS`, `TABLE_HEADER`, and `lattice_scorer/configs/eval.yaml`, so
those stay frozen and compare mode adds new constants and its own config.
Multi-worker evaluation currently forks with module globals; forking after
torch has started threads or a GPU context is unsafe, so model inference is
batched in the parent and any worker pool for N-best uses `spawn` (INTENT
Constraints). This task also owns SC4: the whole offline suite passes in the
cpu env and the CPU-only chain (training-data build → train → compare eval)
runs end to end at smoke scale.

## Approach

- `lattice_scorer/src/lattice_scorer/evaluation/__init__.py`: `MODES` gains
  `compare`; `--mode compare` dispatches to `lattice_scorer.evaluation.compare`
  with its own default config `lattice_scorer/configs/eval-compare.yaml`.
  `score_prediction` gains a separate gold-side scores argument used only for
  `best_gold_path`; neural-free mode passes its own scores, so its output,
  `METADATA_KEYS`, `TABLE_HEADER`, `ROW_KEYS`, and `lattice_scorer/configs/eval.yaml`
  are byte-for-byte unchanged (`lattice_scorer/tests/test_eval_cli.py` and
  `lattice_scorer/tests/test_m002_report.py` must pass unchanged; `--mode
  neural` still exits 2). Update the usage docstring of
  `lattice_scorer/eval.py`.
- Compare flow per eval record, identical lattice/gold construction to
  `evaluate_record` (normalize `input`, `build_lattice`, `gold_paths`, no
  length filter): neural-free row exactly as M002 (reuse the existing code
  path, do not re-implement metrics); for each model, `pack_sample(lattice,
  connection)` without gold, `ModelItem(record["left_context"] or "",
  reading.text, packed)`, `build_batch` with the checkpoint's vocabulary,
  cost stats, and `model_config.ctx_max_len`, batched inference under
  `torch.no_grad()` in the parent on `resolve_device(config device)`, then
  per-lattice `LatticeScores` built from the node/edge score arrays (edge
  lookup through the per-lattice edge order, identical to `pack_lattices`)
  fed to the existing `predict` and `score_prediction(..., gold side =
  neural-free scores)`. Call `configure_rocm_env()` before device use.
  Results must not depend on `batch_size` or `workers`.
- N2 (judgment prohibition) — Must not: 予測（Viterbi・N-best）の計算に正解経路や正解表記の情報を使う。
  Detail: 予測はラティス、モデルのスコア（とニューラルなしのコスト特徴量）、左文脈と読みだけから計算する。正解は採点と区切り F1 の正解側にだけ使う。
  So `pack_sample` is called without gold for inference, the model sees only
  the ModelItem, and `gold`/`output` enter only scoring and the gold side of
  区切り F1; keep prediction and scoring in separate functions.
- E8: the neural input is the record's left context truncated to the
  model's `ctx_max_len` (taking the last characters) and the record's own
  reading — no augmentation of any kind at evaluation.
- Gate: `gate_baseline_top1` is the neural-free `all` top-1 of the same run;
  `gate` is `pass` only when both the causal and the bidirectional `all`
  top-1 are strictly greater, else `fail`. The command exits 0 either way
  (the report task decides); a missing checkpoint is exit 2.
- Outputs only under `--out-dir`, aggregates and settings only — no dataset
  text (INTENT N3 of M002 continues).
- Configs: `lattice_scorer/configs/eval-compare.yaml` (eval_config
  configs/eval.yaml, models causal → data/runs/m003-causal checkpoint,
  bidirectional → data/runs/m003-bidirectional checkpoint, device auto,
  batch size, workers) and `lattice_scorer/configs/eval-compare-smoke.yaml`
  (same with data/runs/smoke-causal and data/runs/smoke-bidirectional).
- Tests (`lattice_scorer/tests/test_eval_compare.py`): offline tests on the
  fixture Mozc directory and a tiny synthetic eval set (reuse the setup
  pattern of `lattice_scorer/tests/test_eval_cli.py`) with tiny checkpoints
  created by running `lattice_scorer.training.main` for a step or two on a
  synthetic trainset written with `write_trainset`: compare output format
  (header, 15 rows in order, metadata keys), neural-free rows equal the
  neural-free mode's rows, results independent of `batch_size`/`workers`,
  missing checkpoint → exit 2, E6 and E8 as named in Acceptance criteria;
  plus a real-output test that runs only when `LATTICE_COMPARE_JSON` names
  a CLI-produced `compare.json`: 15 rows, the neural-free rows equal cell for
  cell the `## ベースライン評価` table of `lattice_scorer/reports/M002-baseline.md`,
  `evalset_manifest_sha256` equals the sha256 of
  `lattice_scorer/evalsets/m002/manifest.tsv`, `top_n` 10, `gate` in
  {pass, fail}.

## Interface contract

- `lattice_scorer.device.configure_rocm_env() -> None` sets `ROCR_VISIBLE_DEVICES` to `"0"` when it is unset (leaves an existing value); CLIs call it before the first GPU call.
- `lattice_scorer.device.resolve_device(name: str) -> torch.device`: `"cpu"` → `torch.device("cpu")`; `"cuda"` → `torch.device("cuda", 0)`, raising `RuntimeError` when `torch.cuda.is_available()` is False; `"auto"` → `cuda:0` when available, else `cpu`; any other name raises `ValueError`. ROCm torch exposes the HIP GPU as `cuda`.
- `lattice_scorer.crf.packed.pack_sample(lattice: Lattice, connection: ConnectionMatrix, gold: GoldDag | None = None) -> PackedLattice`; with `gold` it raises `ValueError` when `gold.state_edges is None`; without `gold`, `has_gold` is False and no gold information is stored.
- Global node order is sample by sample, each in `Lattice.nodes` order; global edge order is identical to `pack_lattices` of the same lattices; therefore `crf_loss(packed.lattice, packed.gold, node_scores, edge_scores)` equals `crf_loss(pack_lattices(lats), pack_gold(pack_lattices(lats), golds), node_scores, edge_scores)` for the same fp32 scores.
- `lattice_scorer.trainset.write_trainset(out_dir: pathlib.Path, samples: Iterable[TrainSample], meta: Mapping[str, Any], shard_size: int) -> None` writes `meta.json` and shard files `shard-00000.npz`, `shard-00001.npz`, … (`shard_size` samples each, last one shorter) deterministically; `meta` is written as given plus `shard_sizes`.
- Trainset commands, run from `lattice_scorer/`: `uv run python -m lattice_scorer.trainset build --config CONFIG [--out-dir DIR] [--mozc-dir data/mozc]` (DIR defaults to the config's `out_dir`); `uv run python -m lattice_scorer.trainset check --config CONFIG [--shards DIR]` prints `overlap: 0` and exits 0 when every row's original belongs to the training partition and no row's content hash is in the M002 manifest, otherwise prints `overlap: <n>` plus one `subset row_index` line per failing row and exits 1; a bad config or missing input exits 2 with `error: ...`.
- Trainset config files: `lattice_scorer/configs/trainset.yaml` (50,000 rows per subset, out_dir data/trainset/m003) and `lattice_scorer/configs/trainset-smoke.yaml` (small, out_dir data/trainset/smoke).
- `lattice_scorer.model.CostStats`: frozen dataclass `(mean: float, std: float)`; standardized cost = `(cost - mean) / std`.
- `lattice_scorer.model.ModelItem`: frozen dataclass `(left_context: str, reading: str, packed: PackedLattice)`; `reading` is the normalized reading whose positions the lattice nodes' `start`/`end` index.
- `lattice_scorer.model.build_batch(items: Sequence[ModelItem], vocab: Vocab, cost_stats: CostStats, ctx_max_len: int) -> ModelBatch` returns CPU tensors; tokens per item are `vocab.encode(left_context[-ctx_max_len:]) + [Vocab.SEP] + vocab.encode(reading)` (just `[Vocab.SEP] + vocab.encode(reading)` when the context is empty), padded with `Vocab.PAD`; `ModelBatch.packed` is `lattice_scorer.crf.packed.collate([item.packed for item in items])`; `ModelBatch.to(device) -> ModelBatch` moves every tensor including `packed`.
- `lattice_scorer.model.LatticeScorer(config: ModelConfig, vocab_size: int, num_pos_ids: int)` is a `torch.nn.Module`; `forward(batch: ModelBatch) -> tuple[torch.Tensor, torch.Tensor]` returns fp32 `node_scores` of shape `[batch.packed.num_nodes]` (exactly 0 at BOS/EOS) and fp32 `edge_scores` of shape `[batch.packed.num_edges]` equal to `-alpha * batch.packed.edge_conn_cost`, both in the global packed order that `lattice_scorer.crf.batched.crf_loss(batch.packed.lattice, batch.packed.gold, node_scores, edge_scores)` expects; `LatticeScorer.alpha` is a scalar `nn.Parameter` initialised to `config.alpha_init`; `LatticeScorer.candidate_encoder` is a submodule whose output depends only on node surface, lid, rid, standardized cost, and is_unk.
- Training command, run from `lattice_scorer/`: `uv run python train.py --config CONFIG --out-dir DIR [--device auto|cpu|cuda] [--stop-after-steps K]` (same as `uv run python -m lattice_scorer.training ...`; `lattice_scorer.training.main(argv: list[str] | None = None) -> int`). DIR receives `config.yaml` (verbatim copy of CONFIG), `log.jsonl`, and `checkpoint.pt` (latest, written as `checkpoint.pt.tmp` then `os.replace`). Exit 0 on completion, after `--stop-after-steps`, and when already complete; exit 2 with `error: ...` for a bad config key, a missing trainset, or `error: checkpoint mismatch: <item>` where item is `config.<dotted key>`, `mozc_commit`, `dataset_revision`, or `subsets`; exit 1 for run errors.
- Train config files: `lattice_scorer/configs/train-causal.yaml`, `lattice_scorer/configs/train-bidirectional.yaml` (trainset data/trainset/m003), `lattice_scorer/configs/train-smoke-causal.yaml`, `lattice_scorer/configs/train-smoke-bidirectional.yaml` (trainset data/trainset/smoke).
- `lattice_scorer.training.load_checkpoint_model(path: pathlib.Path, device: torch.device) -> LoadedModel`; `LoadedModel` is a frozen dataclass with `model` (`LatticeScorer` in eval mode on `device`), `vocab: Vocab`, `model_config: ModelConfig`, `cost_stats: CostStats`, `step: int`, and `meta: dict` with keys `seed`, `config`, `mozc_commit`, `dataset_revision`, `subsets`; a missing file raises `FileNotFoundError` naming the path.
- Compare command, run from `lattice_scorer/`: `uv run python eval.py --mode compare [--config CONFIG] --out-dir DIR [--mozc-dir data/mozc]` (CONFIG defaults to configs/eval-compare.yaml in compare mode) writes `compare.json` and `compare.md` into DIR; a missing checkpoint, a missing regenerated eval-set text file, missing Mozc files, or a bad config key exits 2 with `error: ...` naming it; `--mode neural-free` and its outputs are unchanged from M002.
- Compare config keys: `eval_config` (path to configs/eval.yaml: eval set, β/α, top_n), `models` (object with exactly `causal` and `bidirectional`, each a checkpoint path written by train.py), `device` (`auto` | `cpu` | `cuda`), `batch_size` (int), `workers` (int, 0 = all CPUs). Files: `lattice_scorer/configs/eval-compare.yaml` (checkpoints under data/runs/m003-causal and data/runs/m003-bidirectional) and `lattice_scorer/configs/eval-compare-smoke.yaml` (data/runs/smoke-causal and data/runs/smoke-bidirectional).
- `lattice_scorer.evaluation.compare.COMPARE_MODES == ("neural-free", "causal", "bidirectional")`; `lattice_scorer.evaluation.compare.COMPARE_TABLE_HEADER` is exactly `| mode | subset | input | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 | coverage |`; `compare.md` holds that header, a separator line, and 15 rows: for each mode in `COMPARE_MODES` order, the five M002 row keys in `lattice_scorer.evaluation.ROW_KEYS` order, with the M002 cell formats (integer count, two-decimal percentages with `%`, `n/a` for zero-count cells).
- `lattice_scorer.evaluation.compare.COMPARE_METADATA_KEYS` is exactly (`mode`, `mozc_commit`, `dataset_revision`, `beta`, `alpha`, `top_n`, `evalset_manifest_sha256`, `causal_step`, `causal_alpha`, `causal_ctx_max_len`, `bidirectional_step`, `bidirectional_alpha`, `bidirectional_ctx_max_len`, `device`, `gate_baseline_top1`, `gate`, `runtime_seconds`); `mode` is `compare`; `gate` is `pass` when the causal and the bidirectional `all` top1 are both strictly greater than `gate_baseline_top1` (the neural-free `all` top1 of the same run), else `fail`; `compare.md` lists them after the table as `- key: value` lines in that order; `compare.json` is an object with `rows` (list of objects with `mode`, `subset`, `input`, `count`, and every column of `lattice_scorer.evaluation.COLUMNS`) and `metadata` (object with exactly those keys).

## Intent coverage

- SC2
- SC4

## Acceptance criteria

1. SC2: `uv run python eval.py --mode compare --config configs/eval-compare-smoke.yaml --out-dir data/eval-compare-smoke` on the regenerated M002 eval set (same manifest, top_n 10, same metric definitions) exits 0 and writes the 15-row `compare.md`/`compare.json` of the Interface contract; its five neural-free rows equal, cell for cell, the M002 report's `## ベースライン評価` table (64.16% overall top-1, E7); `gate` is computed against the neural-free `all` top-1; the `LATTICE_COMPARE_JSON` real-output test passes on that run.
2. SC4: in the `uv sync --extra cpu` environment `uv run pytest` passes (including the M001 and M002 report tests), and the CPU-only chain — smoke training-set build and check, causal and bidirectional smoke training, compare eval — runs to completion in this task's Verify.
3. E6 (held-out, `test_e6_gold_boundaries_use_neural_free_scores`): 区切り F1 の正解側は、どのモードでも M002 と同じく「正解経路のうちニューラルなしスコアが最も高い経路」で決める。モデルのスコアは予測側にだけ使う.
4. E8 (held-out, `test_e8_neural_input_truncates_left_context_without_augmentation`): ニューラルモードの評価入力は、評価行の左文脈を `ctx_max_len` で切ったものと読み。評価では水増しをしない.
5. `--mode neural-free` output, `METADATA_KEYS`, `TABLE_HEADER`, and `lattice_scorer/configs/eval.yaml` are unchanged (`lattice_scorer/tests/test_eval_cli.py` and `lattice_scorer/tests/test_m002_report.py` pass unchanged); compare results do not depend on `batch_size` or `workers`; worker pools in compare mode use the `spawn` start method; a missing checkpoint exits 2 naming it.
6. N2 is visible in the code: inference packs lattices without gold and builds model inputs only from the left context, the reading, and the lattice; gold data enters only scoring and the gold side of 区切り F1.

## Verify

```bash
test -s lattice_scorer/tests/test_eval_compare.py && test -s lattice_scorer/configs/eval-compare-smoke.yaml && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && uv run pytest -rs && uv run python -m lattice_scorer.evalset regenerate && uv run python -m lattice_scorer.trainset build --config=configs/trainset-smoke.yaml && uv run python -m lattice_scorer.trainset check --config=configs/trainset-smoke.yaml && rm -rf data/runs/smoke-causal data/runs/smoke-bidirectional && uv run python train.py --config=configs/train-smoke-causal.yaml --out-dir data/runs/smoke-causal && uv run python train.py --config=configs/train-smoke-bidirectional.yaml --out-dir data/runs/smoke-bidirectional && uv run python eval.py --mode compare --config=configs/eval-compare-smoke.yaml --out-dir data/eval-compare-smoke && cd tests && LATTICE_COMPARE_JSON=$OLDPWD/data/eval-compare-smoke/compare.json uv run pytest -rs test_eval_compare.py'
```

Heavy: yes

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T006 (coder): implemented. `evaluation/__init__.py`: `MODES` = (neural-free, compare); `--mode compare` dispatches to `evaluation.compare.main_compare` (default config `configs/eval-compare.yaml`); `score_prediction` gains keyword-only `gold_scores` (default = `scores`, so neural-free output unchanged); `evaluate_record` split into `record_lattice` (input only, N2) / `record_gold` / `score_neural_free` (the M002 path, reused by compare); Mozc/segmenter setup moved into `load_resources`. `METADATA_KEYS`, `TABLE_HEADER`, `ROW_KEYS`, `configs/eval.yaml` untouched. New `evaluation/compare.py`: config loader (exact keys), `pack_record` (lattice packed without gold), `model_item` (row left_context[-ctx_max_len:] + whole normalized reading, no augmentation, rejects gold-packed input), parent-side batched fp32 inference under `torch.no_grad()` after `configure_rocm_env()`/`resolve_device`, `scores_from_arrays` (edge lookup in `pack_lattices` order), `score_modes` (model predictions scored with `gold_scores` = neural-free scores, E6), `spawn` pool (`START_METHOD`) for packing and N-best scoring with lazily loaded per-worker resources, 15-row `compare.md`/`compare.json`, strict gate; exit 2 for missing checkpoint/eval text/Mozc/bad key. Configs `eval-compare.yaml` (m003 runs, device auto) and `eval-compare-smoke.yaml` (smoke runs, device cpu). Tests `tests/test_eval_compare.py` (11, incl. E6/E8 held-out names, real-output test via LATTICE_COMPARE_JSON). Inference runs in fp32 also on GPU (no bf16 autocast at eval).
- 2026-12-14 — build_T006 Verify (dispatch_driver verify, not evidence): pass, exit 0, 13m37s wall. pytest 322 passed / 10 skipped; trainset check `overlap: 0`; both smoke trainings done at step 8; compare exit 0 in 722 s (gate fail, expected at smoke scale); LATTICE_COMPARE_JSON test passed. Local rerun in primary worktree: neural-free rows equal the M002 report cell for cell (all/all 5000, top1 64.16%); causal all top1 10.16%, bidirectional 10.16%; manifest sha 6105b451…, top_n 10. Note: compare N-best over untrained-model scores dominates runtime (~12 min on 16 CPUs vs 94 s for M002 neural-free).
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t006-verify): pass, exit 0; output tail:
  ```
  packed: 3500/5000 records
  packed: 4000/5000 records
  packed: 4500/5000 records
  packed: 5000/5000 records
  causal: inference on cpu (batch 32) ...
  causal: inference done in 1.4 s
  bidirectional: inference on cpu (batch 32) ...
  bidirectional: inference done in 1.4 s
  scoring 5000 records x 3 modes with 16 worker(s) ...
  scored: 500/5000 records
  scored: 1000/5000 records
  scored: 1500/5000 records
  scored: 2000/5000 records
  scored: 2500/5000 records
  scored: 3000/5000 records
  scored: 3500/5000 records
  scored: 4000/5000 records
  scored: 4500/5000 records
  scored: 5000/5000 records
  wrote compare.json and compare.md to data/eval-compare-smoke in 725.11 s (gate fail)
  ```
