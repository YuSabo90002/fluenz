---
id: T008
title: Build the 100k training set, train causal and bidirectional, pass the gate against the neural-free baseline, and write the M003 report
wave: 3
deps: [T003, T004, T005, T006, T007]
status: done
agent: build_T008
base: 1ff70b9067503dd97135bfee82fdb48b080ce9cc
worktree: null
task_branch: null
files:
  - lattice_scorer/reports/M003-training.md
  - lattice_scorer/reports/m003/trainset-meta.json
  - lattice_scorer/reports/m003/trainset-check.txt
  - lattice_scorer/reports/m003/causal/log.jsonl
  - lattice_scorer/reports/m003/causal/config.yaml
  - lattice_scorer/reports/m003/bidirectional/log.jsonl
  - lattice_scorer/reports/m003/bidirectional/config.yaml
  - lattice_scorer/reports/m003/compare.md
  - lattice_scorer/reports/m003/compare.json
  - lattice_scorer/tests/test_m003_report.py
  - lattice_scorer_spec.md
  - lattice_scorer/configs/train-causal.yaml
  - lattice_scorer/configs/train-bidirectional.yaml
  - lattice_scorer/src/lattice_scorer/model/__init__.py
  - lattice_scorer/src/lattice_scorer/model/config.py
  - lattice_scorer/src/lattice_scorer/model/vocab.py
  - lattice_scorer/src/lattice_scorer/model/features.py
  - lattice_scorer/src/lattice_scorer/model/encoder.py
  - lattice_scorer/src/lattice_scorer/model/candidate.py
  - lattice_scorer/src/lattice_scorer/model/scorer.py
  - lattice_scorer/tests/test_model.py
---

# T008 — Build the 100k training set, train causal and bidirectional, pass the gate against the neural-free baseline, and write the M003 report

## Context

This is the milestone's proof (spec §12 M3; charter progression gate):
build about 100,000 training sentences (50,000 covered rows per subset from
the training partition, T003), train the causal and the bidirectional model
to their configured step counts with train.py (T005) on the device T007
showed usable (CPU otherwise; no rented GPU, INTENT Scope: out), compare
them with the neural-free baseline on the frozen M002 eval set with eval.py
compare mode (T006), and require both neural models to exceed the overall
top-1 of 64.16%. If they do not, the model and features are revised inside
M003 until they do (INTENT Scope: in "ゲート未達時の M003 内でのモデル・特徴量の見直し"; SYNTHESIS
For the planner "Gate failure → revision loop inside M003 before the
report"). The full runs are long and host-dependent, so the coder runs them
in this task's worktree and commits only their outputs — logs, config
copies, trainset aggregates, the check output, and the comparison — never
dataset text, shards, or checkpoints (INTENT N4); the Verify and the project
Verify check those committed artifacts. The report (SC5) also carries the
ROCm result and the CPU vs GPU step measurement from T007, and this task
fixes DOCS-AUDIT #13 in the spec (user ruling 2026-12-14: "fix-doc を M003 で (推奨)").

## Approach

- Runs (from `lattice_scorer/`, in the cpu env or, for training on the GPU,
  the rocm env per T007's Log): `uv run python -m lattice_scorer.dict.fetch`;
  `uv run python -m lattice_scorer.evalset regenerate --config configs/evalset.yaml`;
  `uv run python -m lattice_scorer.trainset build --config configs/trainset.yaml`;
  `uv run python -m lattice_scorer.trainset check --config configs/trainset.yaml`;
  `uv run python train.py --config configs/train-causal.yaml --out-dir data/runs/m003-causal`;
  `uv run python train.py --config configs/train-bidirectional.yaml --out-dir data/runs/m003-bidirectional`;
  `uv run python eval.py --mode compare --config configs/eval-compare.yaml --out-dir data/eval-compare`.
  A crash or interruption is resumed by rerunning the same train command
  (possibly with `--device cpu`); the log then shows the resume, which the
  report mentions.
- Commit copies: `meta.json` of the trainset → `lattice_scorer/reports/m003/trainset-meta.json`
  with the `charset` key removed (characters drawn from the dataset text) and
  everything else kept; the check's stdout →
  `lattice_scorer/reports/m003/trainset-check.txt`; each run's `log.jsonl`
  and `config.yaml` → `lattice_scorer/reports/m003/causal/` and
  `lattice_scorer/reports/m003/bidirectional/`; `compare.md`/`compare.json` →
  `lattice_scorer/reports/m003/`. Copy files byte for byte (no hand edits).
- Gate revision loop: when `compare.md` shows `gate: fail`, revise inside
  this task's files only — model architecture or features in
  `lattice_scorer/src/lattice_scorer/model/` and hyperparameters or steps in
  `lattice_scorer/configs/train-causal.yaml` / `lattice_scorer/configs/train-bidirectional.yaml`
  — then retrain (fresh out dirs, since a changed config is a checkpoint
  mismatch) and re-evaluate. Never change the eval set, its manifest,
  top_n, the metric definitions, the 区切り gold-side rule, the evaluator, or
  the trainset rules to pass the gate (INTENT N3; Scope: out); never add
  vetoed scope (LLM distillation, Lattice Transformer variants, special
  candidate generation, full-data training, rented GPU). Keep `lattice_scorer/tests/test_model.py`
  passing and extend it for any new model behavior. Record every attempt
  (what changed, steps, both `all` top-1 values) in the report's
  見直しの記録 section. If the gate still fails after the revisions you can
  justify, stop and append `NEEDS-ORCHESTRATOR: gate not met after <n>
  revisions — readings: <options>` to the Log (the charter gate escalates
  to the user); do not commit a report that claims a pass.
- Report `lattice_scorer/reports/M003-training.md`, in Japanese like
  `lattice_scorer/reports/M002-baseline.md`, sections in this order:
  `結果の要約`, `学習データ`, `学習`, `比較評価`, `ROCm と計時`, `見直しの記録`,
  `次の判断点`. Tables and metadata are copied verbatim from the committed
  artifacts (compare table, trainset per-subset counts, steptime values);
  each section names the exact reproducing command. `比較評価` lists the
  four subset × input cells for each mode and explains any cell where a
  neural model is below the neural-free value (M002 decision point 2).
  `ROCm と計時` states whether training ran on the RX 9070 (from
  `lattice_scorer/reports/m003/probe.json` and
  `lattice_scorer/reports/m003/gpu-checks.txt`), the CPU vs GPU step times
  from `lattice_scorer/reports/m003/steptime-cpu.json` and
  `lattice_scorer/reports/m003/steptime-gpu.json` (or the reason the GPU was
  unusable and the CPU measurement), and the packing share of a step.
  `次の判断点` is a numbered list for M004 (e.g. data size, which direction
  to carry forward, GPU use, remaining DOCS-AUDIT items).
- N7 (judgment prohibition) — Must not: Mozc 本体と直接比べていないのに「Mozc と同等」と書く。
  Detail: M002 報告の判断点 1 と同じく「Mozc のコストモデルによる最小コスト経路ベースライン」と呼び、直接比較していないことを書く。
  The report calls the baseline 「Mozc のコストモデルによる最小コスト経路ベースライン」
  and says it was not compared with the Mozc engine itself.
- N4 (judgment prohibition) — Must not: データセットの本文、学習シャード、チェックポイントをリポジトリにコミットする。
  Detail: 生成物は git-ignore された `lattice_scorer/data/` に置く。HEAD の `git ls-files` に本文・シャード・チェックポイントがないことをレビューで確認する。
  Shards, checkpoints, and regenerated text stay in the git-ignored data
  tree; the committed copies above carry settings and aggregates only; the
  Verify rejects tracked `.pt`/`.npz` files, anything under the data tree,
  and dataset-named `.jsonl` files.
- Spec fix (DOCS-AUDIT #13): in `lattice_scorer_spec.md` §7.5 replace
  「これが Mozc 相当のベースラインになる」 and in §12 M2 replace
  「Mozc 相当の精度が出ることを確認する」 with wording that names the
  「Mozc のコストモデルによる最小コスト経路ベースライン」; no other spec
  change.
- `lattice_scorer/tests/test_m003_report.py` (offline, committed files
  only, like `lattice_scorer/tests/test_m002_report.py`): section order;
  the report's compare table equals `lattice_scorer/reports/m003/compare.md`;
  the neural-free rows equal the M002 report's `## ベースライン評価` rows; the
  compare metadata has `evalset_manifest_sha256` equal to the sha256 of
  `lattice_scorer/evalsets/m002/manifest.tsv`, `top_n` 10, `gate: pass`, and
  both neural `all` top-1 values above 64.16%; each committed log's first
  `start` record has seed, config, `mozc_commit` = `MOZC_COMMIT`,
  `dataset_revision` = `DATASET_REVISION`, `subsets` with 50,000 per
  subset, and device, its last record is `done` at the copied config's
  `train.steps`, and the copied `config.yaml` equals the matching file
  under `lattice_scorer/configs/`; the trainset meta copy has 50,000
  selected per subset, no `charset` key, and the check file reads
  `overlap: 0`; the T007 artifacts are cited; the spec no longer contains
  「Mozc 相当」; the report contains 「Mozc のコストモデルによる最小コスト経路ベースライン」 and does
  not contain 「Mozc と同等」.

## Interface contract

- Trainset `meta.json` keys (at least): `dataset_revision` (str), `mozc_commit` (str), `seed` (int), `ctx_max_len` (int), `subsets` (object: subset file name → selected sample count), `total` (int), `per_subset` (object: subset → integers `streamed`, `train_partition`, `covered`, `selected`, `partial`, `head_to_context`, `empty_context`, `no_inner_boundary`), `charset` (str: sorted unique characters of every reading, left context, and node surface), `cost_stats` (object `{"mean": float, "std": float}` over non-BOS/EOS node costs), `num_pos_ids` (int), `config` (object, the build config), `shard_sizes` (list of int).
- Trainset commands, run from `lattice_scorer/`: `uv run python -m lattice_scorer.trainset build --config CONFIG [--out-dir DIR] [--mozc-dir data/mozc]` (DIR defaults to the config's `out_dir`); `uv run python -m lattice_scorer.trainset check --config CONFIG [--shards DIR]` prints `overlap: 0` and exits 0 when every row's original belongs to the training partition and no row's content hash is in the M002 manifest, otherwise prints `overlap: <n>` plus one `subset row_index` line per failing row and exits 1; a bad config or missing input exits 2 with `error: ...`.
- Trainset config files: `lattice_scorer/configs/trainset.yaml` (50,000 rows per subset, out_dir data/trainset/m003) and `lattice_scorer/configs/trainset-smoke.yaml` (small, out_dir data/trainset/smoke).
- `lattice_scorer.model.ModelConfig.from_dict(d: Mapping[str, Any]) -> ModelConfig` with keys `direction` (`"causal"` or `"bidirectional"`), `d_model`, `layers`, `heads`, `ffn`, `dropout`, `ctx_max_len`, `max_reading_len`, `cand_hidden`, `pos_dim`, `attention_backend` (one of `lattice_scorer.device.ATTENTION_BACKENDS`), `alpha_init`; a missing or unknown key or a bad value raises `lattice_scorer.model.ModelConfigError` (a `ValueError`) whose message names the key; `ModelConfig.to_dict() -> dict` round-trips.
- `lattice_scorer.model.LatticeScorer(config: ModelConfig, vocab_size: int, num_pos_ids: int)` is a `torch.nn.Module`; `forward(batch: ModelBatch) -> tuple[torch.Tensor, torch.Tensor]` returns fp32 `node_scores` of shape `[batch.packed.num_nodes]` (exactly 0 at BOS/EOS) and fp32 `edge_scores` of shape `[batch.packed.num_edges]` equal to `-alpha * batch.packed.edge_conn_cost`, both in the global packed order that `lattice_scorer.crf.batched.crf_loss(batch.packed.lattice, batch.packed.gold, node_scores, edge_scores)` expects; `LatticeScorer.alpha` is a scalar `nn.Parameter` initialised to `config.alpha_init`; `LatticeScorer.candidate_encoder` is a submodule whose output depends only on node surface, lid, rid, standardized cost, and is_unk.
- Training command, run from `lattice_scorer/`: `uv run python train.py --config CONFIG --out-dir DIR [--device auto|cpu|cuda] [--stop-after-steps K]` (same as `uv run python -m lattice_scorer.training ...`; `lattice_scorer.training.main(argv: list[str] | None = None) -> int`). DIR receives `config.yaml` (verbatim copy of CONFIG), `log.jsonl`, and `checkpoint.pt` (latest, written as `checkpoint.pt.tmp` then `os.replace`). Exit 0 on completion, after `--stop-after-steps`, and when already complete; exit 2 with `error: ...` for a bad config key, a missing trainset, or `error: checkpoint mismatch: <item>` where item is `config.<dotted key>`, `mozc_commit`, `dataset_revision`, or `subsets`; exit 1 for run errors.
- `log.jsonl`: one JSON object per line, appended across invocations. Every invocation first writes `{"event": "start", "seed", "config", "mozc_commit", "dataset_revision", "subsets", "total_samples", "device", "torch_version", "threads", "resumed_from_step"}` (`config` is the whole config dict, `subsets` the trainset's subset → count object, `device` the resolved device string, `resumed_from_step` null on a fresh start, else the checkpoint step); then `{"event": "step", "step", "loss", "alpha", "lr", "seconds"}` every `runtime.log_every` steps and at the last step; `{"event": "checkpoint", "step"}` per checkpoint write; and one terminal record: `{"event": "done", "step"}`, `{"event": "stopped", "step"}`, or `{"event": "already_complete", "step"}`.
- Train config keys: `seed` (int), `trainset` (path), `model` (a `ModelConfig` dict), `optim` (object), `train` (object with at least `steps` and `batch_size`), `runtime` (object with `device`, `threads` default 8, `num_workers`, `log_every`, `checkpoint_every`). The checkpoint mismatch check compares every key except those under `runtime`.
- Train config files: `lattice_scorer/configs/train-causal.yaml`, `lattice_scorer/configs/train-bidirectional.yaml` (trainset data/trainset/m003), `lattice_scorer/configs/train-smoke-causal.yaml`, `lattice_scorer/configs/train-smoke-bidirectional.yaml` (trainset data/trainset/smoke).
- Compare command, run from `lattice_scorer/`: `uv run python eval.py --mode compare [--config CONFIG] --out-dir DIR [--mozc-dir data/mozc]` (CONFIG defaults to configs/eval-compare.yaml in compare mode) writes `compare.json` and `compare.md` into DIR; a missing checkpoint, a missing regenerated eval-set text file, missing Mozc files, or a bad config key exits 2 with `error: ...` naming it; `--mode neural-free` and its outputs are unchanged from M002.
- Compare config keys: `eval_config` (path to configs/eval.yaml: eval set, β/α, top_n), `models` (object with exactly `causal` and `bidirectional`, each a checkpoint path written by train.py), `device` (`auto` | `cpu` | `cuda`), `batch_size` (int), `workers` (int, 0 = all CPUs). Files: `lattice_scorer/configs/eval-compare.yaml` (checkpoints under data/runs/m003-causal and data/runs/m003-bidirectional) and `lattice_scorer/configs/eval-compare-smoke.yaml` (data/runs/smoke-causal and data/runs/smoke-bidirectional).
- `lattice_scorer.evaluation.compare.COMPARE_MODES == ("neural-free", "causal", "bidirectional")`; `lattice_scorer.evaluation.compare.COMPARE_TABLE_HEADER` is exactly `| mode | subset | input | count | top1 | topN | cer | boundary_precision | boundary_recall | boundary_f1 | coverage |`; `compare.md` holds that header, a separator line, and 15 rows: for each mode in `COMPARE_MODES` order, the five M002 row keys in `lattice_scorer.evaluation.ROW_KEYS` order, with the M002 cell formats (integer count, two-decimal percentages with `%`, `n/a` for zero-count cells).
- `lattice_scorer.evaluation.compare.COMPARE_METADATA_KEYS` is exactly (`mode`, `mozc_commit`, `dataset_revision`, `beta`, `alpha`, `top_n`, `evalset_manifest_sha256`, `causal_step`, `causal_alpha`, `causal_ctx_max_len`, `bidirectional_step`, `bidirectional_alpha`, `bidirectional_ctx_max_len`, `device`, `gate_baseline_top1`, `gate`, `runtime_seconds`); `mode` is `compare`; `gate` is `pass` when the causal and the bidirectional `all` top1 are both strictly greater than `gate_baseline_top1` (the neural-free `all` top1 of the same run), else `fail`; `compare.md` lists them after the table as `- key: value` lines in that order; `compare.json` is an object with `rows` (list of objects with `mode`, `subset`, `input`, `count`, and every column of `lattice_scorer.evaluation.COLUMNS`) and `metadata` (object with exactly those keys).
- Step-time command, run from `lattice_scorer/`: `uv run python -m lattice_scorer.training.steptime --config CONFIG --device cpu|cuda --steps N [--warmup W] [--trainset DIR] --out-dir DIR` writes `steptime.json` and `steptime.md` into DIR. `steptime.json` keys: `device`, `device_name`, `torch_version`, `hip_version`, `threads`, `num_workers`, `batch_size`, `direction`, `steps`, `warmup`, `load_ms_median`, `step_ms_median`, `total_ms_median`, `samples_per_second`, `config`, `trainset`.
- Committed T007 artifacts: `lattice_scorer/reports/m003/steptime-cpu.json` (always), `lattice_scorer/reports/m003/steptime-gpu.json` (only when the GPU was usable), `lattice_scorer/reports/m003/probe.json` (the probe keys, from the rocm env), `lattice_scorer/reports/m003/gpu-checks.txt` (pytest summary of the GPU-gated tests in the rocm env, or the error that prevented them).

## Intent coverage

- SC1
- SC2
- SC5

## Acceptance criteria

1. SC1: the committed `lattice_scorer/reports/m003/causal/log.jsonl` and `lattice_scorer/reports/m003/bidirectional/log.jsonl` come from train.py runs on the ~100,000-sentence training set (50,000 per subset in the `start` record's `subsets`) that reached `done` at the configured `train.steps`, each with seed, the whole config, Mozc commit, dataset revision, subsets and counts, and the device; the copied `config.yaml` files equal the committed train configs; `lattice_scorer/reports/m003/trainset-check.txt` is the check command's output `overlap: 0` for that training set.
2. SC2: the committed `lattice_scorer/reports/m003/compare.md`/`compare.json`, produced by `eval.py --mode compare` with `lattice_scorer/configs/eval-compare.yaml` on the M002 manifest (sha256 6105b451…) with top_n 10, have neural-free rows equal to the M002 report and causal and bidirectional overall top-1 both above 64.16% (`gate: pass`).
3. SC5: `lattice_scorer/reports/M003-training.md` has the sections 結果の要約, 学習データ, 学習, 比較評価, ROCm と計時, 見直しの記録, 次の判断点, with the gate verdict, whether training ran on the RX 9070 (or why not), the CPU vs GPU step measurement with the real CRF and data loader (or the reason and the CPU measurement), every revision attempt, the result summary, and numbered next decision points; its tables equal the committed artifacts; it calls the baseline 「Mozc のコストモデルによる最小コスト経路ベースライン」 and never 「Mozc と同等」 (N7).
4. DOCS-AUDIT #13: `lattice_scorer_spec.md` §7.5 and §12 M2 no longer say 「Mozc 相当」 and name the cost-model minimum-cost-path baseline instead; nothing else in the spec changes.
5. Any model or config revision keeps `lattice_scorer/tests/test_model.py` and the T005/T006 tests passing and is recorded in 見直しの記録; the eval set, evaluator, metric definitions, and trainset rules are unchanged.
6. N4: no tracked file under the data tree, no tracked `.pt` or `.npz` file, and no tracked dataset-named or regenerated-text `.jsonl` file in `lattice_scorer`; `lattice_scorer/reports/m003/trainset-meta.json` has no `charset` key; `lattice_scorer/tests/test_m003_report.py` passes.

## Verify

```bash
test -z "$(git ls-files lattice_scorer | grep -E '^lattice_scorer/data/|[.](pt|npz)$|(train_wikipedia|train_llm-jp-corpus-v3|eval)[.]jsonl$')" && test -s lattice_scorer/reports/M003-training.md && test -s lattice_scorer/reports/m003/compare.md && test -s lattice_scorer/tests/test_m003_report.py && nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && cd tests && uv run pytest -rs test_m003_report.py test_m002_report.py test_model.py test_steptime.py'
```

Heavy: no

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T008 (coder): full runs done, gate pass on attempt 1 (no model/config revision).
  - Trainset (cpu env): `dict.fetch` verified; `evalset regenerate` wrote 5000 rows (15 s); `trainset build --config configs/trainset.yaml` → 100,000 samples in 100 shards, 463.1 s (216.0 samples/s, single process); wikipedia selected 50000 of 89647 prepared (102871 streamed, 99647 train-partition; partial 14592, head_to_context 8939, empty_context 5116, no_inner_boundary 1449); llm-jp selected 50000 of 74001 prepared (86694 streamed, 84001 train-partition; partial 14511, head_to_context 8939, empty_context 5095, no_inner_boundary 1527); cut_rejected 0. `trainset check` stdout `overlap: 0`, exit 0 (stderr: checked 100000 rows against 4829 eval-set hashes). meta.json copied with only the `charset` key removed (diff = that one line).
  - Training (rocm env, `uv sync --extra rocm`, `ROCR_VISIBLE_DEVICES=0`, device cuda:0 RX 9070, configs unchanged): causal 10000 steps, loss step50 9.4712 → step10000 1.8324, alpha 0.001224, loop 1024.4 s, wall 17:07.91; bidirectional 10000 steps, 9.5084 → 1.7334, alpha 0.001203, loop 1012.4 s, wall 16:55.01. No crash, no resume (resumed_from_step null, last record done 10000). log.jsonl/config.yaml copied byte for byte (cmp equal to configs/train-*.yaml).
  - Compare (rocm env, `eval.py --mode compare --config configs/eval-compare.yaml --out-dir data/eval-compare`, device cuda:0, 306.7 s): all top1 neural-free 64.16%, causal 67.94%, bidirectional 67.92% → `gate: pass`. Cells top1 (wiki full/partial, llm full/partial): causal 57.55/75.00/64.08/75.81, bidirectional 57.70/75.41/63.15/76.14 (neural-free 52.67/72.39/58.26/74.15). Below neural-free only in boundary columns (precision and F1 in 3 cells, recall in llm-jp full); explained in 比較評価. Neural-free rows equal M002. compare.md/json copied byte for byte.
  - Spec #13: §7.5 and §12 M2 reworded to 「Mozc のコストモデルによる最小コスト経路ベースライン」; no other change. Report written (7 sections, attempt table with 1 row); test_m003_report.py added (10 tests).
  - Primary env restored with `uv sync --extra cpu` (torch 2.15.0+cpu). Coder Verify (dispatch_driver verify, not evidence): pass, exit 0, 42 passed.
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t008-verify): pass, exit 0; output tail:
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
- 2026-12-13 — orchestrator regression Verify of T004 (sidecar gsd-path-verify/task-t008-verify): pass, exit 0; output tail:
  ```
  ============================= test session starts ==============================
  platform linux -- Python 3.12.13, pytest-9.2.0, pluggy-1.7.0
  rootdir: /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t008-verify/lattice_scorer
  configfile: pyproject.toml
  plugins: anyio-4.16.0
  collected 56 items
  
  test_model.py ...................                                        [ 33%]
  test_crf_packed.py ........s                                             [ 50%]
  test_device.py ............................                              [100%]
  
  =========================== short test summary info ============================
  SKIPPED [1] test_crf_packed.py:256: no GPU: torch.cuda.is_available() is False
  ======================== 55 passed, 1 skipped in 3.35s =========================
  warning: Git tree '/home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t008-verify' is dirty
  Resolved 50 packages in 1ms
  Checked 39 packages in 0.24ms
  ```
- 2026-12-13 — orchestrator regression Verify of T005 (sidecar gsd-path-verify/task-t008-verify): pass, exit 0; output tail:
  ```
  loading Mozc dictionary from mozc/ ...
  train_wikipedia.jsonl: streaming and selecting up to 100 covered training rows ...
  train_wikipedia.jsonl: selected 100 of 193 prepared (1230 streamed, 1193 train-partition); partial 25, head_to_context 12, empty_context 10, no_inner_boundary 2, cut_rejected 0
  train_llm-jp-corpus-v3.jsonl: streaming and selecting up to 100 covered training rows ...
  train_llm-jp-corpus-v3.jsonl: selected 100 of 150 prepared (1189 streamed, 1150 train-partition); partial 23, head_to_context 22, empty_context 5, no_inner_boundary 0, cut_rejected 0
  wrote 200 samples in 4 shards to /home/yuta/.gsd-path/projects/47e860fc685033c44c29b177593efed94875ffd9995f5c9a2e484a526f310bc1/c395d299345ab059d72bf80415261124e6f4fb6b5be16d2c35e82d427e207e10/verify/task-t008-verify/lattice_scorer/data/trainset/smoke in 7.3 s (27.5 samples/s)
  starting step 0 of 8 on cpu (200 samples, batch 8, threads 8)
  step 2/8 loss 22.2554 alpha 0.000915 (0.7 s)
  stopped at step 2; rerun the same command to resume
  resuming at step 2 of 8 on cpu (200 samples, batch 8, threads 8)
  step 4/8 loss 17.2433 alpha 0.000934 (0.7 s)
  step 6/8 loss 13.7292 alpha 0.000948 (0.7 s)
  step 8/8 loss 15.7636 alpha 0.000952 (0.8 s)
  done at step 8
  starting step 0 of 8 on cpu (200 samples, batch 8, threads 8)
  step 2/8 loss 22.2523 alpha 0.000915 (0.7 s)
  step 4/8 loss 17.2618 alpha 0.000934 (0.8 s)
  step 6/8 loss 13.7511 alpha 0.000948 (0.8 s)
  step 8/8 loss 15.7634 alpha 0.000952 (0.9 s)
  done at step 8
  ```
