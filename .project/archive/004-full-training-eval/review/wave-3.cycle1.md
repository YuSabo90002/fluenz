# Review — wave 3, cycle 1

Wave verdict: pass
Cycle: 1
Depth: full
Tasks reviewed: 2

Inspection mode: reconstructed product. The verify sidecar `gsd-path-verify/wave-3-cycle-1` is at reviewed HEAD 457ff7cbab18da5dbbd9a4dd9a10ee3a6e8f5371 (clean). Wave diff `6e2b2b7..457ff7c`. T008 landing commit 11da178, `11da178^` = 6e2b2b7c988de43a66837de33af3749f6624d9d7 = T008 `base`. T009 landing commit a50ecfe, `a50ecfe^` = d02e235a85e936dd445782cf2dc5ae23ef77383f = T009 `base`. The only other commits are the ledger commits d02e235 and 457ff7c, which change only `.project/build/verify-ledger.jsonl`. Verify evidence comes from the orchestrator's isolated reruns: `.git/gsd-path/dispatch/gsd-path-M004/T008/manual-2026-12-14T100419+0000/verify.json` (exit_code 0, base 6e2b2b7, sidecar task-t008-verify) and `.git/gsd-path/dispatch/gsd-path-M004/T009/attempt-1/verify.json` (exit_code 0, base d02e235, sidecar task-t009-verify). The ledger's last two entries record commits 11da178 and a50ecfe. Task Verify commands were not re-run.

## T008 — On the RX 9070, measure step time, count subsets, build the 2M and 400k training sets, train the four main runs, run the full-metrics evaluation, and commit the aggregates: pass

- ✅ T008/AC1 — Recorded Verify: `test_m004_artifacts.py ................` 16 passed, 73 passed / 2 skipped overall, exit 0. Static re-reads of the committed artifacts confirm each part of the criterion:
  - Build logs: `trainset-2m-build-log.jsonl` ends with done `workers: 12, samples: 2000000, seconds: 3558.937`, and the 400k log ends with `workers: 12, samples: 400000`. Neither log has a resume record, which agrees with the Log ("no interruption/resume").
  - Meta copies: `trainset-{2m,400k}-meta.json` have no `charset`. Their `per_subset` blocks carry `streamed` (2m: wikipedia 1858786, llm-jp 1534877), `selected` (1000000 / 200000), and `dropped` with every reason.
  - Checks: both `trainset-*-check.txt` contain `overlap: 0`.
  - Subset counts: `subset-counts.json` gives rows 17493369 / 171487973, each at least the 2M meta's `streamed`.
  - Run logs: the four `runs/*/log.jsonl` start with seed 20261214, the config, mozc_commit 40437a0731…, dataset_revision 7d9c9ea363…, subsets 1,000,000 or 200,000 per subset, device `cuda:0`, and num_parameters 15233154 / 15233154 / 14639106 / 14786562. Each ends with `{"event": "done", "step": 62500}`.
- ✅ T008/AC1 (crash and resume) — `runs/400k-causal-hlast/log.jsonl` has 2 `start` records. The second, at record index 1354, has `resumed_from_step: 61000`, device `cuda:0`, and a `config` equal to the first. The last step before it is 61350, and the first step after it is 61050, so 7 step records are replayed. The log ends with done at step 62500 and a step-62500 record (`seconds` 169.949). The Approach step 5 says "A crash or interruption is resumed by rerunning the same command", and the Log records that the same command was rerun on cuda (no CPU fallback). This meets the contract. The test also asserts that every `start` record has a `cuda` device.
- ✅ T008/AC2 — All four configs set `train.steps: 62500`, `optim.warmup_steps: 1000`, and `runtime.snapshot_every: 12500` (diff 6e2b2b7..11da178 on `lattice_scorer/configs/train-m004-*.yaml`). The test checks that the configs share steps and differ only in direction, trainset, and h_last. The Log and the config comment record the projection (3 × 114.489 + 103.063) ms × 62,500 × 1.1. Re-computed: 31,042,688 ms = 8.62 h ≤ 16 h, which is above the 30k floor. The inputs match `steptime-gpu-{causal,bidirectional}.json` `total_ms_median`.
- ✅ T008/AC3 — `full.json` metadata has device `cuda:0`, onnxruntime 1.32.0, latency_threads 1, and runtime_seconds 693.03. Its models are causal, bidirectional, causal-400k, and causal-hlast-400k, each pointing at `data/runs/m004-*/checkpoint.pt` at step 62500. Each model's alpha equals the final logged alpha of its run (for example, 2m-causal 0.0012388319). The file has rows, calibration, θ, context, boundary, and latency rows at 10, 20, and 40 for every model, with max parity 1.526e-05 ≤ 1e-4. Recorded Verify passes `test_full_neural_free_rows_equal_m002_report`, `test_full_latency_per_model`, and `test_full_md_renders_full_json`.
- ✅ T008/AC4 — At HEAD, `git ls-files lattice_scorer | grep -E '(^lattice_scorer/data/|\.npz$|\.pt$|\.onnx$)'` returns nothing. Filtering `.jsonl` to drop `reports/.*log.jsonl` also returns nothing. The recorded Verify's absence checks passed (exit 0). No Mozc dictionary files, shards, checkpoints, ONNX, or eval JSONL are tracked. The only Mozc-named tracked file is the pre-existing `lattice_scorer/src/lattice_scorer/dict/mozc_manifest.json` (M001 hash manifest, not touched in this wave).
- ✅ T008/IF13 — The committed artifact paths and shapes match: four `runs/<run>/{log.jsonl,config.yaml}`, `steptime-gpu-{causal,bidirectional}.json`, `subset-counts.json`, `trainset-{2m,400k}-{meta.json,check.txt,build-log.jsonl}`, `full.json`/`full.md` are all present; each `runs/<run>/config.yaml` is byte-identical to `configs/train-m004-<run>.yaml` (`cmp` on all four).
- ✅ T008/IF2, T008/IF4 — The build logs' records use only `start`/`progress`/`done` events, and `done` carries `workers`, `samples`, `seconds`, and `samples_per_second`. `subset-counts.json` has `dataset_revision`, `subsets.<file>.{rows,train_partition}`, and `seconds` (re-read; also `test_trainset_meta_check_and_build_log` and `test_subset_counts` in the recorded Verify).
- ✅ T008/IF5 — Both steptime JSONs carry `read_ms_median`, `featurize_ms_median`, `to_device_ms_median`, `device_ms_median`, and `num_parameters` plus the `STEPTIME_KEYS` (re-read; `test_steptime_gpu` passed).
- ✅ T008/IF3, T008/IF6, T008/IF9 — The 2m configs set trainset `data/trainset/m004-2m` and the 400k configs set `data/trainset/m004-400k`; `model.h_last: true` appears only in `train-m004-400k-causal-hlast.yaml` (`test_run_configs_share_steps_and_differ_only_in_direction_trainset_hlast` passed). The Log records the main-run commands with `--out-dir data/runs/m004-<run>`, and `full.json` model checkpoints point at those dirs.
- ✅ T008/IF7, T008/IF8 — The configs carry `train.mix_shards: 16` and `runtime.snapshot_every: 12500`. Each run log's first `start` record has the M003 keys followed by `num_parameters`, its last record is `done` at `train.steps`, and each run logs 5 `snapshot` records (re-read).
- ✅ T008/IF10, T008/IF11, T008/IF12 — `full.json` metadata keys follow `FULL_METADATA_KEYS` order, and its models, rows, calibration, θ, context, boundary, and latency entries have the contracted shapes; `full.md` renders them with the header constants (`test_full_json_metadata_and_modes`, `test_full_md_renders_full_json` passed). The Log records `eval.py --mode full --config configs/eval-full.yaml --out-dir data/eval-full`, exit 0. This task changed no code, so the CLI and constants are those landed in wave 2.
- ✅ T008/IF1 — The trainset `build`/`check`/`count` commands were run as contracted (Log: build exit 0, `check` → `overlap: 0`, count exit 0); the committed check files contain `overlap: 0`.

Warnings (non-blocking):
- The GPU step-time measurement used `--trainset data/trainset/m004-400k` instead of the 2M set. The Log and the JSON `trainset` field record this deviation, and `num_parameters` in the steptime JSONs is 14,639,106, while the 2M runs have 15,233,154 (the vocab comes from the trainset). The budget projection (8.62 h against 16 h) has a wide margin, so the choice of `train.steps` is unaffected.
- The orchestrator Verify tail that T008's Log records shows only `uv sync` package lines (stderr). The pytest result is in the verify.json `stdout` (73 passed, 2 skipped).

## T009 — Write the M004 report with the full-metric comparison, scaling curve, h_last result, breakdowns, step-time split, full-scale estimate, and decision points: pass

- ✅ T009/AC1 — `lattice_scorer/reports/M004-full-training.md` has the 11 sections in the Approach order (lines 5, 25, 55, 83, 398, 414, 427, 454, 484, 534, and 546). The recorded Verify runs `test_m004_report.py ............` (12 passed), which covers:
  - section order;
  - the main, θ, and latency tables equal to `full.md`;
  - the calibration `all` cells;
  - the metadata lines;
  - the neural-free rows equal to M002;
  - the scaling table against `m003/compare.json` and `m004/full.json`;
  - the h_last table;
  - the steptime values and sources in the timing section;
  - the existence of each cited m004 file;
  - numbered decision points that mention θ and `latin_read_as_kana`;
  - the baseline and comparison wording;
  - the absence of dataset-text markers.

  Re-checked statically against `full.json`:
  - top-1 values are 64.16 / 69.14 / 69.46 / 69.18 / 69.12%.
  - For causal on all rows, θ detached/error is 0.9 → 74.88% / 2.003%, 0.95 → 66.84% / 1.167%, and 0.99 → 47.68% / 0.629%. Bidirectional is 0.9 → 75.46% / 2.49% and 0.95 → 67.42% / 1.99%. Neural-free at 0.9 is 39.02% / 2.97%.
  - ECE is 0.90% for causal and 1.73% for bidirectional.
  - Left-context forced-empty top-1 is 75.34% for causal, 75.06% for causal-400k, and 75.06% for causal-hlast-400k. Bidirectional goes from 75.84% to 75.45%.
  - shifted_boundary counts are 115, 158, 110, and 127.
  - The h_last latency increase is 11.051 / 9.438 = +17.1%.
- ✅ T009/AC1 (step-time split, timing sources, full-scale estimate) — Re-computed from the committed files:
  - GPU share 52.792 / 114.489 = 46.1% and 53.174 / 103.063 = 51.6%.
  - to_device + device = 63.416 ms.
  - Measured step time 6632.686 / 62500 = 106.1 ms.
  - Covered rows 16,946,336 × 1e6 / 1,790,988 + 166,272,412 × 1e6 / 1,478,189 = 121,945,869.
  - Build time 121,945,869 / 561.966 = 60.3 h.
  - Epoch 3,810,808 steps: × 114.489 ms = 121.2 h, × 103.063 ms = 109.1 h, × 576.846 ms = 610.6 h.
  - With a 4× faster GPU side, 74.9 ms per step and 79.3 h per epoch.
  - Every timing cites a committed `lattice_scorer/reports/m004/` file (steptime-gpu-*, steptime-cpu, build logs, trainset-throughput, subset-counts, run logs, full.json, firstseg-timing). The firstseg values 8.097 / 52.702 / 137.231 / 2000 ms match `firstseg-timing.json`, and the throughput projection of 1.44 h matches `trainset-throughput.json`.
- ✅ T009/AC1 (decision points, `latin_read_as_kana`, N5 wording) — Decision points 1–8 are numbered. Point 1 gives θ candidates with their detached and error shares. Point 5 covers the `latin_read_as_kana` filter, and its percentages re-compute as 60,403 / 1,790,988 = 3.37% and 94,617 / 1,478,189 = 6.40%. The full-scale estimate is 11.21M rows, matching the report's 約 1,120 万. Line 23 names 「Mozc のコストモデルによる最小コスト経路ベースライン」. Lines 23, 544, and 560 say neither the Mozc engine nor zenz was compared directly, and line 544 states the 62.00% coverage bias in the JSONL section. 「Mozc と同等」 and 「zenz より上」 do not appear (grep count 0).
- ✅ T009/AC2 — The recorded isolated Verify (attempt-1 verify.json, exit_code 0) passed every stage:
  - `uv sync --extra cpu`, `uv lock --check`, and `dict.fetch` (all sha256-verified).
  - The full `LATTICE_NETWORK_TESTS=1 uv run pytest`: 443 passed, 10 skipped. The run includes `test_m002_report.py`, `test_m003_report.py`, `test_m004_artifacts.py`, `test_m004_report.py`, and `test_milestone_report.py`.
  - The CPU smoke chain: `overlap: 0` printed 3 times, then the parallel build with stop-after-shards and resume, the serial diff, smoke training including causal-hlast, compare, `eval.py --mode full` ("wrote full.json and full.md to data/eval-full-smoke"), and the sweetime export ("wrote 5000 rows").
  - The env-gated pytest: 79 passed, 1 skipped (GPU).

  An earlier exit-1 attempt is logged in the task file. Its output tail shows the chain reaching the sweetime export. The final recorded isolated rerun is exit 0, and this review uses it as the evidence.
- ✅ T009/IF1, T009/IF2, T009/IF3 — T009 only consumes the `lattice_scorer.evaluation.full` constants, the `full.json` shape, and the T008 artifact paths. `test_m004_report.py` imports the header constants and reads the committed paths listed in the contract. No code changed in a50ecfe (only the report, its test, and the task file).

Warnings (non-blocking):
- Two figures in `区切りの低下の内訳` and the full-scale estimate cannot be traced to a committed artifact:
  - Report line 478 gives the POS-variant versus segmentation split (144 / 764 / 4,092). It comes from an uncommitted one-off script.
  - Line 527 gives the disk figure (23,038,154,470 B from local `du -sb`).

  The report labels both as uncommitted, and neither is a timing (the AC requires committed sources for timings). The required boundary-drop breakdown itself (single_gold, multi_gold, and shifted_boundary) is copied from the committed `full.md`. Committing the split script or a small aggregate JSON would make the 764/4,092 claim reproducible.
- Decision point 4, alternative (report line 556): 「1 エポック約 9 時間」 for 10M rows. At the committed median of 114.489 ms the figure is 9.94 h. At the measured 106.1 ms it is 9.2 h. The figure is understated or ambiguous but not wrong by an order of magnitude.
- The wall-clock run durations (lines 77–78) and the crash message come from the committed T008 task Log (`.project/tasks/T008-main-runs-rocm.md`), not from a `reports/m004/` artifact. They are traceable, and the loop seconds in the run logs are the cited timing source.

## Intent coverage

Wave 3 owns SC1 through T008 AC3, SC3 through T008 AC1, SC4 through T009 AC1, and SC5 through T009 AC2 (PLAN.md Intent coverage). Earlier waves delivered and reviewed the code-level parts of SC1 and SC3 (T001, T002, T004, T005, T006). This wave supplies the main-run evidence for them.

### SC1 — eval.py の全指標モードを固定評価セットに対して実行すると、ニューラルなし・causal・bidirectional について、サブセット別かつ途中入力／完全入力別に次が出力される。出力先は既存の比較表とは別の表とファイルで、M002・M003 の定数と報告テストは変えない。 文正解率 top-1／top-N、CER、区切り F1、被覆率 先頭文節の較正（10 等分の信頼度図の表と ECE） 閾値 θ ごとの切り離し割合と、切り離したうち誤りだった割合 onnxruntime の CPU 単スレッドで計った、読み長 10／20／40 の p50／p95 レイテンシ ニューラルなしの行の top-1／top-N／CER／区切り／被覆率は、M002 報告と一致する。あわせて、左文脈の有無別の内訳（左文脈のある行・ない行、左文脈のある行で左文脈を空にした場合）が出る。: pass
- ✅ Output files and table contents:
  - `lattice_scorer/reports/m004/full.json` and `full.md` are separate from the compare outputs. They hold rows per subset × full/partial for neural-free, causal (2M), bidirectional (2M), causal-400k, and causal-hlast-400k, with top1, topN, cer, boundary P/R/F1, and coverage. They also contain the 10-bin calibration and ECE, θ detached_rate and error_rate at 0.5–0.99, latency p50/p95 at 10/20/40 with `latency_threads: 1`, and context groups has_context, no_context, and has_context_forced_empty.
  - Neural-free rows equal the M002 report (`test_full_neural_free_rows_equal_m002_report` passed in the T008 Verify, and `test_neural_free_rows_equal_m002_report` passed in the T009 Verify).
  - No M002 or M003 constants, reports, or tests changed in this wave (`git diff --name-only 6e2b2b7 457ff7c` touches no `src/`, M002, or M003 path). The full suite in the T009 Verify passes `test_m002_report.py` and `test_m003_report.py`.
- ✅ Held-out edges, all in the T009 isolated full-suite run (443 passed, 10 skipped):
  - E3 and E4: `test_firstseg.py ...` (3 passed).
  - E5, E6, E7, and E9: `test_eval_full.py` passed. The env-gated rerun shows 22 passed and 0 skipped.
  - E8: `test_latency.py .........` (9 passed).
  - E7 on real data: `full.json` metadata has `confidence_scale` 0.0009 and `ranking_scale` 1.0.
  - E8 on real data: every latency row has parity ≤ 1.526e-05.
- ✅ N2 (judgment): this wave changed no prediction or confidence code (no `src/` path in the wave diff). Prediction uses the code reviewed in waves 1–2, and the report (line 87) restates that gold is used only for scoring. N3 (criterion SC1): neural-free rows match M002 (tests above).

### SC3 — 本学習の学習データとログについて、次がそろう。 学習データ作成は並列化され、中断しても同じコマンドで再開できる。同じ設定とシードなら、出力は止めずに作った場合と同じになる。 作成の記録に、サブセットごとにストリームで数えた行数、採用数、捨てた理由が残る。重なり検査は `overlap: 0` を報告する。 causal と bidirectional の本学習が設定どおりのステップ数まで完了し、学習ログに乱数シード・設定・Mozc コミット・データセットリビジョン・学習サブセットと件数・デバイスが記録されている。: pass
- ✅ Builds, records, and run logs:
  - Both main builds used 12 workers (build-log `done`).
  - The meta copies record per-subset `streamed`, `selected`, and `dropped` reasons, and both checks print `overlap: 0`.
  - The 2M causal and bidirectional runs, plus the 400k causal and causal+h_last runs, reached `done` at the configured 62500 steps. Their first `start` records carry seed, config, mozc_commit, dataset_revision, subsets with counts, and a cuda device.
  - The hlast run resumed from checkpoint 61000 with the same config after a GPU fault and finished at 62500.
  - The recorded T008 Verify passed `test_m004_artifacts.py` (16 passed).
- ✅ Held-out edges E1 and E2: `test_trainset_parallel.py ...........` (11 passed) in the T009 isolated full-suite run. The smoke chain's `diff -r -x build-log.jsonl` of the parallel and serial builds passed. Recorded resume evidence: `trainset-throughput.json` `identical: true`.
- ✅ N4 (criterion SC3): `overlap: 0` in both committed check files.

### SC4 — M004 報告があり、次を載せる。 結果の要約と全指標の比較 データ量に対する伸び（M003 の 10 万文と M004 の各規模） h_last の試行結果、左文脈の有無別の内訳、区切りの低下の内訳 学習 1 ステップの CPU 側（データ読み込み・特徴量の組み立て）と GPU 側の時間の内訳、全件規模で学習した場合の所要時間の見積もり（時間貸し GPU を検討する材料） 切り離し閾値の候補を含む次の判断点。英字フィルタ（`latin_read_as_kana` がラティスを作る前に判定するため、辞書で被覆できる「エービーシー → ABC」型の行も捨てている）の扱いを判断点に含める 計時の出典（コミットした成果物）: pass
- ✅ `lattice_scorer/reports/M004-full-training.md` contains:
  - the summary (line 5) and the full-metric tables copied from `full.md` (line 83 onward);
  - the scaling table for M003 100k, M004 400k, and 2M (line 402), with M003 values matching `m003/compare.json`;
  - the h_last section (line 414), the left-context breakdown (line 427), and the boundary-drop breakdown (line 454);
  - the step-time split for CPU, transfer, and GPU (line 500) and the full-scale estimate with arithmetic (line 518), re-computed by this review;
  - decision points 1–8, with θ candidates (1) and the `latin_read_as_kana` filter (5);
  - the timing sources, which all cite committed `reports/m004/` files (line 486).

  `test_m004_report.py` passed (12 tests) in the T009 isolated Verify.
- ✅ N5 (judgment): the observed wording says Mozc and zenz were not compared directly (lines 23, 544, and 560) and states the 62% coverage bias (lines 23 and 544). 「Mozc と同等」 and 「zenz より上」 are absent.

### SC5 — `uv sync --extra cpu` 環境で `uv run pytest` が通り（M001〜M003 の報告テストを含む）、CPU のみでも学習データ作成・学習・全指標の評価・JSONL 書き出しの経路が小さな設定で最後まで動く。: pass
- ✅ The T009 isolated Verify (exit 0) ran `uv sync --extra cpu`, then `uv run pytest`: 443 passed, 10 skipped, including `test_milestone_report.py`, `test_m002_report.py`, and `test_m003_report.py`. The CPU smoke chain then completed: trainset builds and checks (`overlap: 0`), smoke training for causal, bidirectional, and causal-hlast, `eval.py --mode full` (wrote `data/eval-full-smoke/full.json`), and the JSONL export ("wrote 5000 rows to data/sweetime/m002-eval.jsonl"). The env-gated tests then ran: 79 passed, 1 skipped (GPU not available).

## Summary for orchestrator

- blocked findings: none
- repeat offenders: none
- warnings worth a human eye:
  - In T009's report, the POS-variant split (144 / 764 / 4,092) comes from an uncommitted script, and the 23.0 GB disk figure comes from a local `du`. The report discloses both, and neither is a timing.
  - Decision point 4's 「1 エポック約 9 時間」 for 10M rows is 9.94 h at the committed 114.489 ms median.
  - T008's GPU step time was measured on the 400k shards (disclosed). The budget margin is large.
