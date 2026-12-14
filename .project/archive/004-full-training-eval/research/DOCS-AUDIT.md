# Docs Audit

<!-- Written by the docs auditor (/gsd-path-docs-audit or /gsd-path-inspect).
     Every verdict carries evidence; a verdict without evidence is a defect. -->

Repo root: /home/yuta/Documents/fluenz
Audited: 2026-12-14
Audited HEAD: bbb6ed88a15065b1f130b0769e855a9d2c690e75
Alignment mode: no

## Summary

| Verdict | Count |
|---------|-------|
| verified | 89 |
| stale | 1 |
| aspirational | 5 |
| unverifiable | 1 |
| descriptive docs (no testable claims) | 0 |

Worst drift: lattice_scorer_spec.md §7.1 presents d_model=256/6 層/4 ヘッド/FFN=1024 as the initial setting for a "全体で 10〜20M パラメタ程度" model, but that exact configuration (configs/train-causal.yaml) builds only about 7.1M parameters, as M003-training.md decision point 5 itself reports; the remaining unbuilt spec scope (export.py, testvectors/, ONNX, §9 calibration/threshold/latency metrics) is forward work already ruled fix-code.

## Doc: .claude/CLAUDE.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "@../AGENTS.md" | structure | verified | unchanged: .claude/CLAUDE.md:1; relative to `.claude/` resolves to repo-root AGENTS.md, present in `git ls-files` at d30c23e |
| "@../WORKFLOW.md" | structure | verified | unchanged: .claude/CLAUDE.md:2; relative to `.claude/` resolves to repo-root WORKFLOW.md, present in `git ls-files` at d30c23e |

## Doc: AGENTS.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "with `-B .gsd-path/status_runtime.py --repo <absolute-root>`" | config | verified | unchanged: AGENTS.md:86; `.gsd-path/status_runtime.py` tracked at d30c23e (`git ls-files`), header docstring "Launch the project status runtime across an atomic refresh handoff." |

## Doc: WORKFLOW.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "Project installs record the selected runtime in `.gsd-path/runtime.json` and keep a stable launcher at `.gsd-path/status_runtime.py`" | config | verified | unchanged: WORKFLOW.md:103-104; `.gsd-path/runtime.json` tracked with `"schema": "gsd-path/runtime/v1"`, `"version": "1.7.1"`; `.gsd-path/status_runtime.py` tracked at d30c23e |

## Doc: lattice_scorer/reports/M001-coverage.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "`nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && uv run python -m lattice_scorer.coverage --config configs/coverage.yaml --out-dir data/coverage'`" | command | verified | M001-coverage.md:15; ran in verify sidecar at bbb6ed8 → exit 0 in 29s, fetch printed "all files present and sha256-verified", CLI printed "train_llm-jp-corpus-v3.jsonl: covered 2022/3000" |
| Coverage table: wikipedia 3000/1703/56.77%, llm-jp 3000/2022/67.40%, with per-reason drop counts | feature | verified | M001-coverage.md:17-20; sidecar rerun at bbb6ed8 `data/coverage/coverage.md` is byte-identical (`diff` → no output) to the primary's recorded `lattice_scorer/data/coverage/coverage.md`; report lines 17-20 each occur verbatim in it (`grep -F`); `uv run pytest -q` → 333 passed, 13 skipped |
| Metadata list (sampling_method … skipped_spelling_correction: 60, mozc_commit 40437a07…, dataset_revision 7d9c9ea3…) | config | verified | M001-coverage.md:24-38; same byte-identical rerun output at bbb6ed8; dict/fetch.py MOZC_COMMIT and data/stream.py DATASET_REVISION unchanged since 7443f4c |
| "同じ設定での再実行は同じ件数になる" | feature | verified | M001-coverage.md:7; independent sidecar rerun at bbb6ed8 reproduced identical counts (diff of coverage.md empty) |
| Derived percentages and totals (length_filter 21.70%/11.23%, number 12.53%/9.77%, latin 3.03%/6.53%, digit+latin 467 (15.57%)/489 (16.30%), oov 5.43%/4.73%, kanji 0.53%/0.33%) | feature | verified | unchanged: M001-coverage.md:9-11; arithmetic over table rows /3000: 651,376,91,467=376+91,163,16 and 337,293,196,489=293+196,142,10 all match to 2 decimals |
| "読み長の範囲は 2 以上 60 以下（両端を含む、正規化後のコードポイント数）", "正規化表は `configs/normalization.yaml`" | config | verified | unchanged: M001-coverage.md:40; configs/coverage.yaml:27,31-33 (`normalization_table: configs/normalization.yaml`, min 2, max 60); coverage/classify.py:10-11 docstring (inclusive, code points) and `prepare_row` check `filters.min_len <= len(text) <= filters.max_len` at 7443f4c |
| "`GoldDag.state_edges`（T005 で書面の Interface を超えて追加された任意フィールド）" and "rocm extra … M003 に先送り済み" | structure | verified | M001-coverage.md:47-48; lattice/gold.py:34 `state_edges: ... \| None = field(default=None ...)` (file unchanged); the deferral was honored: lattice_scorer/pyproject.toml:15 "rocm extra (M003 T001)" and :27-34 `rocm = [...]` extra added in M003, not M001 |

## Doc: lattice_scorer/reports/M002-baseline.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "`nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && uv run python -m lattice_scorer.evalset regenerate --config configs/evalset.yaml && uv run python eval.py --config configs/eval.yaml --mode neural-free --out-dir data/eval && uv run python -m lattice_scorer.crf.timing --out-dir data/timing'`" | command | verified | M002-baseline.md:19; ran in verify sidecar at bbb6ed8 → exit 0 in 123s; "wrote 5000 rows to …/data/evalset/m002/eval.jsonl", "wrote eval.json and eval.md to data/eval in 94.8 s", timing printed lengths 10/20/40/60 |
| Baseline eval table (5 rows: wikipedia full/partial, llm-jp full/partial, all 5000 64.16%/84.32%/8.07%/97.67%/62.00%) | feature | verified | M002-baseline.md:21-27; `diff` of report lines 21-27 against sidecar `data/eval/eval.md` lines 3-9 at bbb6ed8 → identical (eval.py changed in M003 adds `--mode compare`; neural-free output unchanged) |
| Eval metadata (mode neural-free, mozc_commit 40437a07…, dataset_revision 7d9c9ea3…, beta/alpha 0.0009, top_n 10, evalset_manifest_sha256 6105b451…, runtime_seconds 94.43) | config | verified | M002-baseline.md:31-38; sidecar eval.md metadata at bbb6ed8 identical except runtime_seconds 94.8 (report line 80 states runtime_seconds is a worker-dependent timing record, not a metric) |
| Summary figures: top-1 64.16%, top-N 84.32%, CER 8.07%, boundary F1 97.67%; per-cell top-1 52.67/58.26/72.39/74.15%; CER 7.04–9.29%; F1 97.18–98.24% | feature | verified | M002-baseline.md:7-9,86; all match sidecar data/eval/eval.md rows at bbb6ed8 |
| "`uv run python -m lattice_scorer.evaluation.fit_scale --config configs/eval.yaml --out-dir data/fit`（`--check` で設定値との一致を確認）… 0.0009 で最大（-3092.5665、隣の 0.0008 は -3152.2549、0.001 は -3133.8575）" | command | verified | M002-baseline.md:42; ran with `--check` in sidecar at bbb6ed8 → "chosen: 0.0009 (scale.beta = 0.0009, scale.alpha = 0.0009)", exit 0; data/fit/fit.md shows -3152.2549 / -3092.5665 (chosen) / -3133.8575 over 12 grid points on 400 dev rows |
| Committed eval set is only `evalsets/m002/manifest.tsv` and `meta.json`; text regenerated into git-ignored `data/evalset/m002/eval.jsonl` | structure | verified | M002-baseline.md:46; `git ls-files lattice_scorer/evalsets` at bbb6ed8 → exactly manifest.tsv, meta.json; .gitignore:5 `/lattice_scorer/data/`; regenerate wrote 5000 rows to that path in sidecar |
| Eval-set table: wikipedia extracted 4455 / covered 2500 / full 1272 / partial 1228; llm-jp 3609 / 2500 / 1289 / 1211 | feature | verified | unchanged: M002-baseline.md:48-51; evalsets/m002/meta.json per_subset entries identical; full counts match eval.md full/partial rows |
| Partition rule: sha256 of normalized_reading + "\x00" + output, first 8 hex digits mod 32 == 0 → eval; buffered shuffle buffer_size 5000 seed 20261213, 2,500 rows per subset | config | verified | unchanged: M002-baseline.md:55-57; evalsets/m002/meta.json `partition.rule`, `eval_modulus: 32`, `selection` {buffered_shuffle, 5000, 20261213}, `rows_per_subset: 2500`; configs/evalset.yaml selection block |
| "`uv run python -m lattice_scorer.evalset check --config configs/evalset.yaml` … `overlap: 0` を出力した" | command | verified | M002-baseline.md:59; ran in sidecar at bbb6ed8 after regenerate → "overlap: 0", exit 0 |
| Timing table (nodes 444/832/1649/2463, edges 17384/30389/62958/96175, batch 8, max_rel_log_z_diff ≤ 3.916e-15, batched forward < 1 ms at length 60; torch 2.15.0+cpu, threads 8) | feature | verified | M002-baseline.md:63-74; sidecar data/timing/timing.md at bbb6ed8: identical nodes/edges/batch_size/max_rel_log_z_diff/metadata; ms columns are per-run medians within host noise (len 60 batched 0.842 vs 0.749, reference forward 18.469 vs 18.725) |
| "バッチ化 forward は参照実装の forward より約 21〜27 倍速く" / "約 25 倍速い" | feature | verified | M002-baseline.md:11,78; claim describes the recorded run (3.264/0.156=20.9, 18.725/0.749=25.0); sidecar rerun at bbb6ed8 ratios 21.2× to 21.9×, same order; crf/batched.py:69 `DTYPE = torch.float32` vs reference float64 (timing.py:23) |
| Judgment point 7: segmenter pattern `*` → `[^,]+`, `re.match` prefix over the whole POS string | feature | verified | unchanged: M002-baseline.md:89; segmenter.py:12-24 docstring and implementation; tests/test_segmenter.py passed (228 passed) |
| Judgment point 8: reference `viterbi` raises `ValueError` on a lattice with no BOS→EOS path, `nbest` returns empty | feature | verified | unchanged: M002-baseline.md:90; crf/reference.py:207-219 (`raise ValueError("lattice has no BOS->EOS path")`; `nbest` returns `_lattice_kbest` result unchecked) |
| Judgment point 6: boundary metrics are `n/a` only when the denominator is 0 | feature | verified | unchanged: M002-baseline.md:88; evaluation/metrics.py:15-16 ("a ratio whose denominator is 0 is also `n/a`"), :148 |

## Doc: lattice_scorer/reports/M003-training.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "この報告は集計値と設定だけを載せる。データセットの本文、学習シャード、チェックポイントは含めず、git-ignore された `lattice_scorer/data/` に置いた" | structure | verified | M003-training.md:3; .gitignore:5 `/lattice_scorer/data/`; `git ls-files` at bbb6ed8 has no `*.npz`/`*.pt`; only tracked `.jsonl` under lattice_scorer/ are reports/m003/{causal,bidirectional}/log.jsonl (step logs, no text rows) |
| "`nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -m lattice_scorer.dict.fetch && uv run python -m lattice_scorer.evalset regenerate --config configs/evalset.yaml && uv run python -m lattice_scorer.trainset build --config configs/trainset.yaml && uv run python -m lattice_scorer.trainset check --config configs/trainset.yaml'`" | command | verified | M003-training.md:15; 100k build not re-run (brief). Prefix (sync, fetch, regenerate) ran in sidecar at bbb6ed8 → exit 0; same `trainset build`/`trainset check` subcommands with configs/trainset-smoke.yaml (same rules, 100 rows/subset) → "wrote 200 samples in 4 shards … (42.7 samples/s)" and "overlap: 0" (smoke chain exit 0 in 786s); full-run outputs recorded in reports/m003/trainset-meta.json (total 100000, 100 shard_sizes of 1000) and trainset-check.txt (`overlap: 0`) |
| per_subset table (wikipedia 102871/99647/89647/50000/50000/14592/8939/5116/1449/0; llm-jp 86694/84001/74001/50000/50000/14511/8939/5095/1527/0) | feature | verified | M003-training.md:19-22; every cell equals reports/m003/trainset-meta.json `per_subset` fields (python json load) |
| "合計 total: 100000 … seed 20261214、ctx_max_len 32、num_pos_ids 2672、mozc_commit 40437a07…、dataset_revision 7d9c9ea3…"; "100 シャード（1,000 文ずつ）"; selection buffer_size 10000; augment 30/20/10% | config | verified | M003-training.md:15,24,26; trainset-meta.json `total` 100000, `subsets` 50000/50000, `seed`, `ctx_max_len`, `num_pos_ids`, `mozc_commit`, `dataset_revision`, `shard_sizes` (100 × 1000), `config.selection.buffer_size` 10000, `config.augment` 0.3/0.2/0.1; configs/trainset.yaml identical values |
| "`meta.json` はデータ由来の文字の一覧のキーだけを除いて … 写した" | structure | verified | M003-training.md:15; trainset/build.py:209 writes `"charset"`; trainset-meta.json keys lack `charset` and otherwise carry config, per_subset, partition, lattice, shard_sizes, etc. |
| "重なりの検査 … `overlap: 0` を出力し … 100,000 行を M002 評価セットの 4,829 個の内容ハッシュと照合" | feature | verified | M003-training.md:28; reports/m003/trainset-check.txt → `overlap: 0`; `awk -F'\t' 'NR>1{print $3}' evalsets/m002/manifest.tsv \| sort -u \| wc -l` → 4829 distinct content hashes |
| "作成は単一プロセスで 463.1 秒（216.0 samples/s）" and wall clock "17:07.91" / "16:55.01" | feature | unverifiable | M003-training.md:15,40-41; figures appear in no committed product artifact (meta.json and log.jsonl carry no build time or `time -v` wall clock); only source is the archived coder log .project/archive/003-small-scale-training/tasks/T008-full-runs-gate-report.md:186-187, and wave-3.cycle1.md:45 notes they are "not in any committed artifact"; would need the recorded `time -v`/build output committed |
| "`nix develop -c sh -c 'cd lattice_scorer && uv sync --extra rocm && ROCR_VISIBLE_DEVICES=0 uv run --extra rocm python train.py --config configs/train-causal.yaml --out-dir data/runs/m003-causal && … train.py --config configs/train-bidirectional.yaml --out-dir data/runs/m003-bidirectional'`" | command | verified | M003-training.md:32; full GPU runs not re-run (brief; cpu extra only). pyproject.toml:27-34 defines the `rocm` extra; train.py:1-16 accepts `--config/--out-dir`; same CLI with configs/train-smoke-{causal,bidirectional}.yaml on CPU in sidecar at bbb6ed8 → "starting step 0 of 8 on cpu (200 samples, batch 8, threads 8)" … "done at step 8" for both directions; recorded runs: reports/m003/{causal,bidirectional}/log.jsonl end `{"event": "done", "step": 10000}` with device cuda:0, torch 2.15.0+rocm7.14 |
| "`config.yaml` は `lattice_scorer/configs/train-causal.yaml`・`train-bidirectional.yaml` とバイト単位で同じ" | config | verified | M003-training.md:32; `cmp reports/m003/causal/config.yaml configs/train-causal.yaml` and bidirectional pair → identical |
| Settings: d_model 256、6 層、4 ヘッド、FFN 1024、dropout 0.1、ctx_max_len 32、cand_hidden 256、pos_dim 64、attention_backend auto（ROCm では MATH）、α 0.0009; AdamW lr 3e-4 / α 1e-5 / wd 0.01, 500-step warmup then cosine to lr×0.1, grad_clip 1.0; 10,000 × 32, seed 20261214; GPU bf16 autocast with fp32 CRF/α; threads 8, workers 4 | config | verified | M003-training.md:34; configs/train-causal.yaml and log.jsonl `start.config` carry every listed value (warmup_steps 500, schedule cosine, min_lr_ratio 0.1, threads 8, num_workers 4); final logged lr 3.0e-05 = 0.1 × 3e-4; device.py:90-106 `auto` backend → MATH on ROCm; training/loop.py:14-16,152 bf16 autocast on cuda only, crf_loss fp32; model/scorer.py:203-204 α term fp32 outside autocast |
| Training table: causal 10000 / 9.4712 / 1.8324 / 0.001224 / 1024.4 / no; bidirectional 10000 / 9.5084 / 1.7334 / 0.001203 / 1012.4 / no | feature | verified | M003-training.md:38-41; log.jsonl step 50 loss 9.471208…/9.508365…, step 10000 loss 1.832391…/1.733437…, alpha 0.0012240668…/0.0012028397…, seconds 1024.438/1012.396; one `start` record each with `resumed_from_step: null` |
| Log structure: `start` record (seed, config, mozc_commit, dataset_revision, subsets 50,000 each, total_samples 100000, device cuda:0, torch 2.15.0+rocm7.14, threads 8, resumed_from_step null) … `{"event": "done", "step": 10000}`; checkpoint every 500 steps via temp file + rename; last-10 loss mean 1.767 / 1.746 | feature | verified | M003-training.md:43; both log.jsonl first/last lines as stated; 21 `checkpoint` events each (every 500 to 10000 plus final); training/checkpoint.py:9,57 `os.replace(tmp, path)`; mean of steps 9550-10000 → 1.767 / 1.746 |
| "`nix develop -c sh -c 'cd lattice_scorer && ROCR_VISIBLE_DEVICES=0 uv run --extra rocm python eval.py --mode compare --config configs/eval-compare.yaml --out-dir data/eval-compare'`" | command | verified | M003-training.md:47; full GPU compare not re-run (brief). eval.py:6-9 documents `--mode compare`; same CLI with configs/eval-compare-smoke.yaml on CPU in sidecar at bbb6ed8 → wrote data/eval-compare-smoke/compare.json and compare.md with neural-free/causal/bidirectional rows and `gate_baseline_top1: 0.6416` (smoke gate `fail` expected for the 8-step tiny models); recorded output reports/m003/compare.json/compare.md |
| Comparison table (15 rows) and metadata (mode compare … gate pass, runtime_seconds 306.7) "出力 `compare.md` の表とメタデータをそのまま写した" | feature | verified | M003-training.md:49-85; each row rendered from reports/m003/compare.json `rows` and each `- key: value` from `metadata` occurs verbatim in both M003-training.md and reports/m003/compare.md (python check → all 15 rows, all metadata lines present) |
| Summary: top-1 causal 67.94% / bidirectional 67.92% vs 64.16% (+3.78 / +3.76); top-N 84.32% → 89.18%/89.14%; CER 8.07% → 7.06%/7.01%; "比較表のニューラルなしの行は M002 報告の表と全セル一致" | feature | verified | M003-training.md:7; compare.json `values` deltas top1 +3.78/+3.76, topN +4.86/+4.82, cer -1.00/-1.06 points; `diff` of M002-baseline.md:23-27 against compare.md neural-free rows (mode column stripped) → identical |
| "10,000 ステップ（バッチ 32、約 3.2 エポック）" | feature | verified | M003-training.md:7; 10000 × 32 / 100000 = 3.2 |
| Cell analysis: top-1/top-N/CER better in all 4 cells; full-input gain +4.9〜+5.8, partial +1.7〜+3.0; boundary_precision and boundary_f1 drop in 3 cells (max 98.56%→96.58%, 98.04%→97.07%); boundary_recall drops only in llm-jp full; overall boundary_f1 97.67% → 97.29%/97.34% | feature | verified | M003-training.md:89-98; python over compare.json `values`: full gains 4.87/5.03/5.82/4.89, partial 2.61/3.01/1.65/1.98; precision/F1 lower in wikipedia partial and both llm-jp cells for both models; recall lower only in llm-jp full |
| probe.json: gpu_available true, RX 9070, gfx1201, torch 2.15.0+rocm7.14, HIP 7.14.60850, ROCR_VISIBLE_DEVICES 0; MATH, fused, bf16 autocast, 3 training steps all ok, reason null | feature | verified | M003-training.md:102; reports/m003/probe.json fields as stated (`attention_math.ok`, `attention_fused.ok` all 5 cases, `bf16_autocast.ok`, `train_step` steps 3 ok, `reason` null) |
| gpu-checks.txt: GPU tests 50 passed / 1 skipped in rocm env; E5 rel diff 1.591e-04 (bound 1e-2) | feature | verified | M003-training.md:102; reports/m003/gpu-checks.txt:10 "rel_diff=1.591e-04 (bound 1e-2)" and final line "50 passed, 1 skipped in 33.13s" |
| "`nix develop -c sh -c 'cd lattice_scorer && uv run python -m lattice_scorer.training.steptime --config configs/train-causal.yaml --device cpu --steps 50 --warmup 5 --trainset data/trainset/smoke --out-dir data/timing/m003-cpu'`" | command | verified | M003-training.md:104; same command with `--steps 5 --warmup 1` (shortened) ran in sidecar at bbb6ed8 on the smoke trainset → wrote data/timing/m003-cpu/steptime.json and steptime.md (median total 356.624 ms, 89.73 samples/s, same order as the recorded cpu row) |
| Steptime table (cpu 34.278/305.113/342.744/93.364; cuda:0 30.22/91.13/126.574/252.817) | feature | verified | M003-training.md:106-109; reports/m003/steptime-cpu.json and steptime-gpu.json fields `load_ms_median`, `step_ms_median`, `total_ms_median`, `samples_per_second`, device_name, torch_version identical |
| Ratios: GPU step ~3.3×, whole step ~2.7×; loader share ~24% GPU / ~10% CPU; 1,024 s / 10,000 ≈ 102 ms; CPU-only ≈ 57 min per model | feature | verified | M003-training.md:111; 305.113/91.13=3.35, 342.744/126.574=2.71, 30.22/126.574=23.9%, 34.278/342.744=10.0%, 1024.4/10000=102 ms, 342.744 ms × 10000 = 57.1 min |
| Revision table: attempt 1, no change, 10000 steps, 67.94% / 67.92%, pass | status | verified | M003-training.md:117-119; compare.json metadata `gate: pass`, `gate_baseline_top1: 0.6416`; reports/m003/*/config.yaml byte-identical to configs/train-*.yaml |
| Decision 1: "1,000 ステップごとの平均 loss は 6,000 ステップ以降 1.45〜1.87 の範囲" | feature | verified | M003-training.md:125; per-1000-step means over log.jsonl steps 6001-10000: causal 1.871/1.572/1.450/1.725, bidirectional 1.847/1.573/1.478/1.721 |
| Decision 2: causal vs bidirectional "全体で 0.02 ポイント、セルごとでも ±1 ポイント以内" | feature | verified | M003-training.md:126; compare.json top1 all 67.94 vs 67.92; per-cell differences 0.15/0.41/0.93/0.33 |
| Decision 5: "現在の設定は約 7.1M パラメタで、仕様書 §7.1 の目安（10〜20M）を下回る" | feature | verified | M003-training.md:129; in sidecar `LatticeScorer(ModelConfig(configs/train-causal.yaml model), vocab, 2672)` → 5,534,466 + 256 per vocab char (6000 → 7,069,442; 8000 → 7,581,442), so ~7.1M at the trainset's ~6k charset; tests/test_model.py:178-186 |
| Decision 6: "仕様書 §7.5 と §12 M2 の「Mozc 相当」の文言は DOCS-AUDIT #13 の判定どおりこの呼び方に直した" | status | verified | M003-training.md:130; `git diff 7443f4c bbb6ed8 -- lattice_scorer_spec.md` replaces both phrases with "Mozc のコストモデルによる最小コスト経路ベースライン" (lattice_scorer_spec.md:166,254) |
| Decision 7: "DOCS-AUDIT の行の task 欄の更新は M003 の出荷処理に任せる" | status | stale | M003-training.md:131; M003 shipped (3c21f6e) but the carried DOCS-AUDIT `## User rulings` rows 12 and 13 still read Planned `no` although M003 T003 (augmentation) and T008 (spec wording) implemented them |

## Doc: lattice_scorer/reports/m003/compare.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| Comparison table (neural-free, causal, bidirectional × 4 cells + all) | feature | verified | compare.md:3-19; every row equals the rendering of reports/m003/compare.json `rows` (mode/subset/input/count and formatted metrics; python check → 15/15 rows present); neural-free rows identical to M002-baseline.md:23-27 |
| Metadata (mode compare, mozc_commit, dataset_revision, beta/alpha 0.0009, top_n 10, evalset_manifest_sha256 6105b451…, causal/bidirectional step 10000 and alpha, ctx_max_len 32, device cuda:0, gate_baseline_top1 0.6416, gate pass, runtime_seconds 306.7) | config | verified | compare.md:21-37; each line equals compare.json `metadata`; alphas equal the last log.jsonl alpha of each run; `sha256sum evalsets/m002/manifest.tsv` → 6105b4513bb3…a1af48 |
| "gate: pass" against "gate_baseline_top1: 0.6416" | status | verified | compare.md:35-36; compare.json causal all top1 0.6794 and bidirectional 0.6792 both exceed 0.6416 |

## Doc: lattice_scorer_spec.md

| Claim | Type | Verdict | Evidence |
|-------|------|---------|----------|
| "lattice_scorer/ pyproject.toml configs/ src/lattice_scorer/{dict,lattice,data,model,crf}/ train.py eval.py export.py tests/ testvectors/" | structure | aspirational | lattice_scorer_spec.md:45-60; `git ls-files lattice_scorer` at bbb6ed8 has pyproject.toml, configs/, src/lattice_scorer/{dict,lattice,data,model,crf,…}/, tests/, and train.py/eval.py at lattice_scorer/ root (not under src/lattice_scorer/); no export.py, no testvectors/ |
| "Python 3.11+、パッケージ管理は uv" | config | verified | lattice_scorer_spec.md:35; lattice_scorer/pyproject.toml `requires-python = ">=3.11"`; uv.lock tracked; `uv sync --extra cpu` + `uv run pytest -q` in sidecar at bbb6ed8 → 333 passed, 13 skipped |
| "学習データ：Hugging Face の `Miwa-Keita/zenz-v2.5-dataset`（§6 参照）。datasets ライブラリで読む" | integration | verified | lattice_scorer_spec.md:37; data/stream.py:48 `datasets.load_dataset(`; pyproject.toml:8 `"datasets"`; regenerate/coverage streamed rows in sidecar |
| "Mozc 辞書からラティスを作る構築器（Python、学習・評価用）" (§5 dictionary loader, nodes, unknown-word nodes, top-k pruning) | feature | verified | lattice_scorer_spec.md:19,62-94; dict/loader.py:85-169, lattice/node.py:9-21, lattice/build.py:89-128 (all unchanged since 7443f4c); tests/test_lattice_build.py passed in sidecar at bbb6ed8 |
| "最大長 `max_word_len`（既定 16）", "`unk_max_len`（既定 8）", "`topk_per_span`（既定 32）" | config | verified | lattice_scorer_spec.md:66,85,90; lattice/build.py:49-52 defaults 16/32/8; configs/coverage.yaml lattice block 16/32/8; trainset-meta.json `lattice` max_word_len 16, topk_per_span 32, unk_max_len 8 |
| "学習データ生成パイプライン（テキスト → 読み → ラティス → 正解経路）" (§6 streaming load, normalization, filter, gold-path DP, shard storage) | feature | verified | lattice_scorer_spec.md:20,107-126; streaming (data/stream.py:48), normalization (normalize.py), filter + drop reasons (coverage/classify.py `prepare_row`), gold DAG (lattice/gold.py), and §6.5 shards (trainset/shards.py:1-27 deterministic `shard-NNNNN.npz` with packed lattice and gold arrays, `read_shard` per shard); `trainset build` on configs/trainset-smoke.yaml in sidecar → "wrote 200 samples in 4 shards … (42.7 samples/s)" and "overlap: 0" (smoke chain exit 0 in 786s) |
| "読みの長さ（既定 2〜60 文字）" | config | verified | lattice_scorer_spec.md:110; configs/coverage.yaml min 2 max 60; trainset-meta.json `reading_length` {min 2, max 60} |
| "サブセットごとに評価できるよう、サンプルに出典ラベルを付けて保持する" | feature | verified | lattice_scorer_spec.md:105; trainset/shards.py:48 `_ROW_KEYS` starts with `"subset"`; evalsets/m002/manifest.tsv column `subset`; compare/eval tables per subset |
| "最大 `ctx_max_len`（既定 32 文字）で末尾側を残して切る"; "一定割合（既定 20%）で、出力の先頭側を左文脈に移し…", "一定割合（既定 10%）で左文脈を空にする", "一定割合（既定 30%）で、読みの末尾を…切り詰め" (§6.3, §6.4 augmentation) | feature | verified | lattice_scorer_spec.md:116-123; trainset/augment.py:4-27 (partial, head_to_context, empty_context at gold-path node boundaries), :73-77 `truncate_context` keeps last `ctx_max_len`; configs/trainset.yaml ctx_max_len 32, augment 0.3/0.2/0.1; trainset-meta.json per-kind counts (14592/8939/5116 of 50000 wikipedia); tests/test_trainset.py passed |
| "トークン埋め込み＋位置埋め込み → Transformer エンコーダ", input "`[左文脈の文字列] [SEP] [読み]`" character tokens, attention direction switch `causal`/`bidirectional`, "両方で学習し、比較できるようにすること" | feature | verified | lattice_scorer_spec.md:131-136; model/encoder.py:1-12,59-83 (char + learned position embeddings, pre-LN Transformer, `is_causal` by `direction`); model/vocab.py:1-9 (PAD/UNK/SEP + chars); both trained and compared (reports/m003/compare.json); tests/test_model.py direction tests passed |
| "初期設定：d_model=256、層数=6、ヘッド数=4、FFN=1024" | config | verified | lattice_scorer_spec.md:137; configs/train-causal.yaml and train-bidirectional.yaml model block d_model 256, layers 6, heads 4, ffn 1024 |
| "（全体で 10〜20M パラメタ程度を目安とする）" | feature | aspirational | lattice_scorer_spec.md:137; the §7.1 initial setting builds 5,534,466 + 256 × vocab parameters (sidecar count; ~7.1M at the ~6k-char trainset vocab, 10M only at ~17.5k chars); M003-training.md:129 reports ~7.1M, below the target |
| "表記の文字列を、文字埋め込み（読みエンコーダと共有）→ 平均プーリング＋2層 MLP"; "lid 埋め込み、rid 埋め込み、Mozc cost（標準化したスカラー）、is_unk"; "独立したモジュールとして切り出すこと" | feature | verified | lattice_scorer_spec.md:140-142; model/candidate.py:21-58 (shared `char_embedding`, masked mean pool, 2-layer MLP, lid/rid embeddings, cost, is_unk; no reading-encoder input); model/scorer.py:174-176 one `nn.Embedding` shared; tests/test_model.py::test_candidate_encoder_independent_and_shared_embedding passed |
| "設定で 1D CNN にも切り替えられるとよい" | feature | aspirational | lattice_scorer_spec.md:140; `grep -rni "cnn\|conv" src/lattice_scorer/model` → no switch (only a docstring hit in config.py:3 "convention"); candidate.py is mean-pool + MLP only |
| "span = concat(h_s, h_e, h_e - h_s)", "node_score = MLP(concat(span, cand_vec))" | feature | verified | lattice_scorer_spec.md:147-152; model/scorer.py:195-202 (`h_s = hidden[sample, span_start]`, `h_e` at `span_end` = e-1 per docstring :144-146, `node_mlp(cat([h_s, h_e, h_e - h_s, cand]))`) |
| "edge_score(prev, next) = -α * conn_cost[prev.rid][next.lid]"; "α は学習可能なスカラー（初期値は Mozc のコストスケールに合わせる）" | feature | verified | lattice_scorer_spec.md:155-161; model/scorer.py:184 `nn.Parameter(alpha_init)`, :203-204 `-self.alpha * edge_conn_cost`; alpha_init 0.0009 = M002 fitted scale; logs show α moving 0.0009 → 0.00122 |
| "アブレーション用に「ニューラルなし」のモードを用意する（`node_score = -β * mozc_cost` だけ）" | feature | verified | lattice_scorer_spec.md:166; crf/scores.py:33 `neural_free_scores(lattice, connection, beta, alpha)`; eval.py `--mode neural-free` ran in sidecar at bbb6ed8 |
| "これが「Mozc のコストモデルによる最小コスト経路ベースライン」になる（Mozc の変換エンジンそのものとは直接比較しない）" | status | verified | lattice_scorer_spec.md:166; neural-free mode scores only Mozc word and connection costs (crf/scores.py:33); no Mozc converter build or comparison in the repo; consistent with M002-baseline.md:13,84 and M003-training.md:9 |
| "M2 ベースライン：… 「Mozc のコストモデルによる最小コスト経路ベースライン」の精度を測り、M3 の比較の基準にする" | status | verified | lattice_scorer_spec.md:254; M002-baseline.md records the baseline (top-1 64.16%, rerun identical in sidecar); compare.json metadata `gate_baseline_top1: 0.6416` uses it as the M3 gate |
| "モデル本体（PyTorch）" + "学習ループ（ラティスCRFの損失）" (§7, §8.1) | feature | verified | lattice_scorer_spec.md:21-22,128-178; model/ package (encoder.py, candidate.py, scorer.py), training/loop.py:146-152 `batch_loss` → `crf_loss`, train.py; smoke `train.py` runs on CPU in sidecar → "starting step 0 of 8 on cpu (200 samples, batch 8, threads 8)" … "done at step 8" for both directions; full runs logged in reports/m003/*/log.jsonl |
| "分母・分子とも、ラティス上の forward アルゴリズム…で計算する"; "バッチ化：ノードを平坦化し、(バッチ, 位置) でまとめて処理する" | feature | verified | lattice_scorer_spec.md:175-178; crf/batched.py:200 `pack_lattices`, :247 `pack_gold`, :377 `batched_log_partition`, :383 `batched_gold_log_partition`, :391 `crf_loss`; crf/packed.py adds precomputed index arrays; tests/test_crf_batched.py and test_crf_packed.py passed; timing max_rel_log_z_diff ≤ 3.916e-15 in sidecar |
| "`viterbi(lattice, scores) -> path`", "`nbest(lattice, scores, n) -> [path]`", "`marginals(lattice, scores)`" (node marginals, boundary probability, first-bunsetsu candidate list) | feature | verified | lattice_scorer_spec.md:180-186; crf/reference.py:207 `viterbi`, :215 `nbest`, :285 `marginals(lattice, scores, is_boundary)` returning `Marginals` (reference.py:50-64); tests/test_crf_reference.py passed |
| "文節化 … v0 では簡易実装でもよいが、その場合はルールの出典と差分をコメントに残すこと" | feature | verified | lattice_scorer_spec.md:187; segmenter.py:1-30 (unchanged) names source (segmenter.def/id.def at Mozc 40437a07, gen_segmenter_code.py) and lists "Differences from Mozc's segmenter" |
| "`eval.py` で次を出す" (sentence accuracy, CER, boundary F1, calibration/ECE, threshold detach, coverage, latency) | feature | aspirational | lattice_scorer_spec.md:191-203; eval.py outputs top1, topN, CER, boundary P/R/F1, coverage (neural-free and compare modes, sidecar run); `grep -rlni "ece\b\|reliab\|calibrat\|latency\|onnx" src eval.py train.py` → no match: no calibration/ECE, threshold-detach, or onnxruntime latency |
| "比較対象：ニューラルなし（Mozc コストのみ）、causal と bidirectional" | feature | verified | lattice_scorer_spec.md:203-205; eval.py `--mode compare` (evaluation/compare.py) emits all three modes; reports/m003/compare.md |
| "評価セットは学習と重ならない文から 5,000 文程度を固定する。途中入力サンプルと完全入力サンプル、Wikipedia 由来と Common Crawl 由来を分けて集計する" | feature | verified | lattice_scorer_spec.md:206; evalsets/m002/manifest.tsv + meta.json (2×2500 rows); `evalset check` → overlap: 0 in sidecar; trainset-check.txt overlap: 0; eval.md has subset × full/partial cells |
| "評価セットは sweet-ime 側のベンチでも同じものを使えるよう JSONL（左文脈・読み・正解表記）で書き出す" | feature | verified | lattice_scorer_spec.md:207; evalset/build.py:418-420,429 (unchanged) writes `input`, `output`, `left_context`; `evalset regenerate` wrote 5000 rows to data/evalset/m002/eval.jsonl in sidecar at bbb6ed8 |
| "`cand_encoder.onnx`", "`scorer.onnx`", "`testvectors/*.json`" | feature | aspirational | lattice_scorer_spec.md:220-237; no export code, ONNX files, or testvectors/ tracked at bbb6ed8 (`git ls-files`; `grep -rli onnx src` → no match) |
| "M1 辞書とラティス：… zenz-v2.5-dataset の両サブセットから数千件ずつ取り、被覆率と、捨てた理由の内訳を報告する" | status | verified | lattice_scorer_spec.md:253; lattice_scorer/reports/M001-coverage.md tracked with 3000 rows per subset and per-reason counts; its command rerun in sidecar at bbb6ed8 → exit 0, coverage.md byte-identical |
| "M3 モデル学習：小さなデータ（10万文）で causal / bidirectional を学習し、ベースラインを上回ることを確認する" | status | verified | lattice_scorer_spec.md:255; reports/M003-training.md + trainset-meta.json total 100000; log.jsonl for both directions; compare.json top1 0.6794 / 0.6792 > 0.6416, gate pass |
| "小さな手作りラティスで全経路を総当たりした結果と一致するかをテストする" | feature | verified | lattice_scorer_spec.md:263; brute-force tests in tests/test_lattice_build.py, test_gold_path.py, test_crf_reference.py, test_crf_batched.py, test_crf_packed.py; all passed in sidecar (333 passed, 13 skipped) |
| "再現性：乱数シード、設定、辞書バージョンを学習ログに残す" | feature | verified | lattice_scorer_spec.md:264; log.jsonl `start` record holds `seed`, full `config`, `mozc_commit`, `dataset_revision`, `subsets` |
| "主要な値（max_word_len、topk_per_span、unk_max_len、モデルサイズなど）は設定ファイルに出す" | config | verified | lattice_scorer_spec.md:265; configs/coverage.yaml lattice block; configs/train-*.yaml `model` block (d_model, layers, heads, ffn, …); model/config.py `ModelConfig.from_dict` |
| "フィールドは `input`（読み）、`output`（表記）、`left_context`（左文脈、null のことがある）… `train_wikipedia.jsonl` と … `train_llm-jp-corpus-v3.jsonl` の2ファイル（2サブセット）" | integration | verified | lattice_scorer_spec.md:100; dataset card README.md at revision 7d9c9ea3 (fetched 2026-12-14) lines 34-36 (`input: str`, `output: str`, `left_context: Optional[str]` nullable); HF tree API at 7d9c9ea3 lists exactly .gitattributes, README.md, train_llm-jp-corpus-v3.jsonl, train_wikipedia.jsonl; data/stream.py |
| "`input` はカタカナだけでなく、記号・数字・空白も含む" | integration | verified | lattice_scorer_spec.md:101; card README.md:34 "入力のカタカナ文字列（記号、数字、空白などが含まれることがあります）" (fetched 2026-12-14) |
| "データセットは MeCab、ipadic-NEologd、jaconv を使って作られている" | integration | verified | lattice_scorer_spec.md:102; card README.md:66-68 acknowledgements list MeCab, ipadic-NEologd, jaconv (fetched 2026-12-14) |
| "`train_wikipedia.jsonl` は CC BY-SA 4.0、`train_llm-jp-corpus-v3.jsonl` は ODC-BY と Common Crawl の利用規約。バイト数では … 約89%"; "Wikipedia（2024年2月アーカイブ）", "CC-MAIN-2023-40" | integration | verified | lattice_scorer_spec.md:100,103; card README.md:44 (wikipedia 2024年2月, CC BY-SA 4.0), :48-49 (CC-MAIN-2023-40, ODC-BY + Common Crawl terms); HF tree sizes 32384375603 / (32384375603+4131415181) = 88.7% |
| "全体で数十 GB あるため、一括ダウンロード前提にしない" | integration | verified | lattice_scorer_spec.md:108; HF tree at 7d9c9ea3 → 36.5 GB of jsonl; data/stream.py:48 streaming `load_dataset` |
| "Mozc の `src/data/dictionary_oss/`（`dictionary0*.txt`、`connection_single_column.txt`、`id.def`）。`dictionary0*.txt` には省略可能な第6列 `SPELLING_CORRECTION` を持つ行がある" | integration | verified | lattice_scorer_spec.md:39; dict/mozc_manifest.json paths at commit 40437a07, fetched and sha256-verified in sidecar at bbb6ed8; `awk -F'\t' 'NF==6{print $6}'` over fetched dictionary0*.txt → 60 × SPELLING_CORRECTION only |
| "文節区切りルール：Mozc の `src/data/rules/segmenter.def`" | integration | verified | lattice_scorer_spec.md:40,187; dict/mozc_manifest.json entry `src/data/rules/segmenter.def` downloaded and verified by `python -m lattice_scorer.dict.fetch` in sidecar at bbb6ed8 |

## Descriptive docs

<!-- Every inventoried doc with no testable claims, one path per line.
     The union of this list and the Doc section paths must equal the frozen
     inventory exactly. -->

AGENTS.md and WORKFLOW.md are GSD Path's installed operating rules and SOP; their pipeline-internal and source-distribution claims (e.g. AGENTS.md "Distribution layout", `plugin.json`, `skills/`, `scripts/`) describe an excluded dependency and are out of scope. Only their application-install configuration claims were audited above.

## User rulings

<!-- Appended after the ruling walk (standalone runs). Verbatim, append-only.
     accept-drift rulings suppress the item in future audits.
     `planned: no` rows are the alignment queue: /gsd-path and /gsd-path-plan offer
     to absorb them until drained. When a ruling becomes a task, set
     planned to the task id — never delete the row. -->

| Queue # | Ruling | User's words | Planned |
|---------|--------|--------------|---------|
| 1 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 2 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 3 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 4 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 5 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 6 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | T001 |
| 7 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | T005 |
| 8 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 9 | fix-code | "3a" (2026-12-13: #1〜#9 は fix-code でプログラム範囲に入れる) | no |
| 10 | fix-doc | "3a" (2026-12-13: #10〜#11 は fix-doc、research で事実確認し違えば仕様書を直す) | T007 |
| 11 | fix-doc | "3a" (2026-12-13: #10〜#11 は fix-doc、research で事実確認し違えば仕様書を直す) | T007 |
| 12 | fix-code | "承認" (2026-12-13: M002 INTENT 確認の項目 10「DOCS-AUDIT #12 は fix-code、M003 の範囲」を承認) | T003 |
| 13 | fix-doc | "fix-doc を M003 で (推奨)" (2026-12-14: M003 INTENT 確認) | T008 |
| 14 | fix-code | "では問題ない。承認" (2026-12-14: M004 INTENT 確認の推奨 (2)「モデルを 10〜20M に上げる、#14 → fix-code」を承認) | T003 |
| 15 | accept-drift | "では問題ない。承認" (2026-12-14: M004 INTENT 確認の推奨 (7)「#15 は accept-drift」を承認) | n/a (accept-drift) |
| 16 | accept-drift | "では問題ない。承認" (2026-12-14: M004 INTENT 確認の推奨 (7)「#16 は accept-drift、M004 以降は計時をコミット」を承認) | n/a (accept-drift) |
| 17 | accept-drift | "では問題ない。承認" (2026-12-14: M004 INTENT 確認の推奨 (7)「#17 は #12→T003、#13→T008 に記録を直す」を承認) | n/a (accept-drift) |

## Remediation queue

<!-- Every non-verified claim, classified. The user rules on this queue;
     the auditor never fixes anything.
     Numbers are unique and strictly increasing, not necessarily contiguous.
     A persisting row keeps its number; a new row takes a number above every
     prior queue number and every User rulings Queue #. Never reuse a retired
     number: a ruling stays bound to the item it was made for. -->

| # | Doc | Claim | Verdict | Class | Suggested action |
|---|-----|-------|---------|-------|------------------|
| 1 | lattice_scorer_spec.md | "lattice_scorer/ pyproject.toml configs/ src/lattice_scorer/{dict,lattice,data,model,crf}/ train.py eval.py export.py tests/ testvectors/" | aspirational | fix-code | Add export.py and testvectors/ (spec M5); model/, crf/, train.py, eval.py now exist (train.py/eval.py at lattice_scorer/ root; spec §4 is a 目安) |
| 7 | lattice_scorer_spec.md | "`eval.py` で次を出す" (sentence accuracy, CER, boundary F1, calibration/ECE, threshold detach, coverage, latency) | aspirational | fix-code | Add calibration/ECE and threshold-detach outputs (spec M4) and onnxruntime latency (spec M5) |
| 8 | lattice_scorer_spec.md | "`cand_encoder.onnx`", "`scorer.onnx`", "`testvectors/*.json`" | aspirational | fix-code | Implement in spec milestone M5 |
| 14 | lattice_scorer_spec.md | "（全体で 10〜20M パラメタ程度を目安とする）" | aspirational | NEEDS-USER | Decide: enlarge the M004 model into 10-20M (M003 decision point 5) or reword §7.1 so the initial setting is not presented as 10-20M |
| 15 | lattice_scorer_spec.md | "設定で 1D CNN にも切り替えられるとよい" | aspirational | NEEDS-USER | Decide whether the optional 1D-CNN candidate encoder is in program scope or drop the sentence |
| 16 | lattice_scorer/reports/M003-training.md | "作成は単一プロセスで 463.1 秒（216.0 samples/s）" and wall clock "17:07.91" / "16:55.01" | unverifiable | fix-doc | Mark these as coder-run timings not backed by a committed artifact, or commit the recorded `time -v`/build output beside reports/m003/ |
| 17 | lattice_scorer/reports/M003-training.md | Decision 7: "DOCS-AUDIT の行の task 欄の更新は M003 の出荷処理に任せる" | stale | NEEDS-USER | Have the pipeline owner set User rulings #12 → T003 and #13 → T008 (implemented in M003), or reword the report's decision point 7 |
