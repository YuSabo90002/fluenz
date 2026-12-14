# Review — wave 3, cycle 1

Wave verdict: pass
Cycle: 1
Depth: full
Tasks reviewed: 2

Inspection mode: immutable patch. The checkout is the verify worktree `gsd-path-verify/wave-3-cycle-1` at reviewed HEAD `18485b116f1fff038e3bb68e6b7f0342e909d52b`, and it is clean. Identity checks: `2f9231f^` = `59f52ba35202aba2589158d7bb5b7d6f8b3fa40a`, which is the T004 `base`. `4d61073^` = `0c2942bfac4d11d711dda0fc5b0988a0b04e8675`, which is the T005 `base`. `git diff 2f9231f HEAD` is empty for every T004 product file, and `git diff 4d61073 HEAD -- lattice_scorer` is empty. So the blobs at HEAD equal the landing blobs. Verify evidence comes from the orchestrator's isolated reruns: `.git/gsd-path/dispatch/gsd-path-M005/658044ec…/T004/attempt-1/verify.json` and `…/T005/attempt-1/verify.json`, both `exit_code 0`. Both are recorded in `.project/build/verify-ledger.jsonl` (commits 0c2942b and 18485b1).

## T004 — Switch testvectors to gzip-compressed compact JSON (.json.gz), then export m004-2m-causal, generate the 20 testvectors, run the parity and latency check on the real model, and commit the testvectors and check table with an offline artifact test: pass

- ✅ T004/AC1 — Recorded Verify (verify.json, sidecar task-t004-verify at base 59f52ba plus the patch): `test_m005_artifacts.py` 13 passed, 85 passed and 3 skipped overall. The 3 skips are the pre-existing env-gated tests at test_export_check.py:471 and test_export.py:538, plus the Mozc-absent skip at test_segmenter.py:124. None of them is a T004 artifact test. I re-read `reports/m005/check.json` with these results:
  - `pass: true`. There are 36 parity rows and all are ≤ 1e-4. The maximum is 1.7166e-05 (scorer and chain `n1200-dense`).
  - The scorer and chain rows include N = 1 (`n1-one-node`), N = 2 (`n2-bos-eos`), L = 97 (`l97-max-tokens`, N = 302), and N = 1202. All have `raw_cost: true`.
  - `export_example` is cand_encoder N = 40, S = 4 and scorer L = 24, N = 40. No row has either shape.
  - There are 4 cand_encoder (N, S) rows and 20 `testvector` rows, `01`–`20`, all with raw cost.
  - `check.md` equals `render_markdown(check.json)` (`test_check_md_is_rendered_from_check_json`).
  - Each row names its `reference`. `check.md` lines 72-76 carry a "References" legend, so the wave-2 warning is resolved. The N = 1 rows are `graph-eager`, the other synthetic rows are `build_batch`, and the testvector rows are `testvector`. `test_parity_rows_all_within_tolerance` asserts this mapping.
- ✅ T004/AC2 — 20 committed `lattice_scorer/testvectors/NN.json.gz` (`git ls-files`, no other file). My stdlib probe:
  - Every file has gzip FLG 0 (no FNAME) and mtime 0.
  - Every payload is one line with no `": "`, and it equals `json.dumps(…, ensure_ascii=False, separators=(",", ":"))+"\n"`.
  - There are 13 keys in `TESTVECTOR_KEYS` order, and every edge has a boolean `is_boundary`.
  - Every `model.checkpoint_sha256` is f40b5586…7aa3.
  - The total size is 2,052,181 B.

  Recorded pytest results for the held-out tests:
  - E8 (`test_e8_committed_vectors_check_without_mozc`): passed. It monkeypatches `load_segmenter` and `load_mozc` to raise. It has no skip marker, and the sidecar had no `data/mozc` (see the test_segmenter skip reason).
  - E9 (`test_e9_dp_recomputed_within_1e9`): passed. It recomputes Viterbi, N-best, `log_z`, the node and boundary marginals, and `first_segment` with `crf.reference` at `DP_TOLERANCE` 1e-9.
  - E6 (`test_testvectors.py::test_e6_regeneration_is_byte_identical`, lines 182-214): passed. It asserts byte-identical `.json.gz` on regeneration, mtime 0, a clear FNAME flag, `compress_vector(raw) == compressed`, no indentation, UTF-8 characters with char ids, and fixed key and number format.
  - N1 (`test_n1_no_evalset_collisions`): passed. The sentences are in `configs/testvectors.yaml`, which says they are hand-written. The readings and outputs are short everyday sentences, such as きょう→今日 and あめ→雨.
  - `testvectors check --dir=testvectors` → "20/20 testvectors pass" (verify.json stderr tail).
- ✅ T004/AC3 — `check.json` metadata has these values:
  - `dim_params`: scorer `tokens ["L"]`, `node_*`/`node_score ["N"]`, `cand_vec ["N",384]`, `read_offset []`; cand_encoder `surface_ids ["N","S"]`, `surface_len ["N"]`, `cand_vec ["N",384]`.
  - Three distinct sha256s: cand_encoder a96b4420…, scorer 94067f3e…, attachment 50ecd49e….
  - `checkpoint_sha256` f40b5586…, `alpha` 0.0012388319…, `vocab_size` 8516, `cost_mean` 7526.2387, `cost_std` 7628.6738, step 62500.

  Every testvector has the same `model.checkpoint_sha256`, `alpha`, and `step` (probe, and `test_model_identity_matches_check_json`).
- ✅ T004/AC4 — The task Log records the regeneration and the read path:
  - Step 2: regeneration into `data/testvectors-regen`, then `diff -r` was empty with exit 0.
  - `check_dir`, the CLI empty-dir check, and `load_testvectors` all glob `*.json.gz` and gunzip (diff of `testvectors.py` and `export/check.py` in 2f9231f). `check.py` imports both `gzip` and `zlib` (lines 44 and 52).

  The orchestrator Verify (pytest summary in verify.json) passed `test_testvectors.py` (11), `test_export_check.py` (20 plus 1 env-gated skip), `test_export.py` (10 plus 1 env-gated skip), `test_latency.py` (9), `test_crf_reference.py` (9), and `test_segmenter.py` (13 plus 1 Mozc-absent skip). The T002 and T003 regression Verifies are also exit 0.
- ✅ T004/AC5 — `git ls-files lattice_scorer | grep -E '(^lattice_scorer/data/|\.onnx$|\.pt$|\.npz$)'` at HEAD has no output (rc 1).
- ✅ T004/IF1, T004/IF2, T004/IF3, T004/IF4 — The interface matches the landed code:
  - `TESTVECTOR_SUFFIX = ".json.gz"`.
  - `dump_vector` uses `separators=(",", ":")`.
  - `compress_vector` = `gzip.compress(…, compresslevel=9, mtime=0)`.
  - `read_vector`, and a `check_dir` that flags non-gunzip files, non-canonical payloads, non-zero mtime, and FNAME (`test_check_dir_names_files_and_canonical_bytes` covers each, test_testvectors.py:413-438).
  - The `export.check` row and metadata keys match `PARITY_KEYS`, `CHECK_LATENCY_KEYS`, and `CHECK_METADATA_KEYS` (artifact test).
  - The committed artifact set is exactly the declared files.

  The export CLI (IF1) is unchanged in this wave. Its real run is in the Log step 1, with exit 0, and `dim_params` are recorded in `check.json`.

Warnings (non-blocking):
- The orchestrator Verify tail in the task Log shows only `uv sync` lines and "20/20 testvectors pass". The pytest summary (85 passed, 3 skipped) is only in verify.json.
- E6 byte identity of the `.json.gz` depends on the zlib build, as the contract states. Regeneration was proven in one environment. Committed files are checked for canonical payload and gzip header fields.

Contract violations (blocking):
- none. 2f9231f changes only the 28 declared `files` and its task file. The task-file diff is limited to `status`, `agent`, `base`, and append-only Log entries.

## T005 — Write the M005 report as the program final report with summary, parity table, attachment description, sweet-ime integration steps, latency, and next decision points, checked by a report test: pass

- ✅ T005/AC1 — Recorded Verify (verify.json, sidecar task-t005-verify at base 0c2942b plus the patch): 38 passed, which is `test_m005_report.py` 13, `test_m005_artifacts.py` 13, and `test_m004_report.py` 12. I re-read `reports/M005-onnx-export.md`:
  - The sections are in order: 結果の要約, エクスポート, 付属ファイル, 一致検証, レイテンシ, テストベクタ, sweet-ime 側の組み込み手順, 次の判断点.
  - The parity table (lines 114-151), the metadata lines (88-112), the References legend, and the Result line match `reports/m005/check.md`. The latency table (174-181) matches check.md. The latency covers both graphs at 10/20/40 with 1 thread.
  - Every `ATTACHMENT_KEYS` key has a bullet in order (59-74), and every `TESTVECTOR_KEYS` key is described (201-213). `.json.gz` and C1 are explained, including how to gunzip.
  - The integration steps are numbered 1-10 and cover `read_offset`, raw `node_cost`, BOS/EOS, and `-alpha * conn_cost[prev.rid][next.lid]`.
  - The decision points are numbered 1-11 and cover §10.4 (two items), 配布/ライセンス (no recommendation, with the reason), θ, h_last, and `latin_read_as_kana`.

  The numbers trace to committed artifacts:
  - `mozc_commit`, `dataset_revision`, and `pruning` equal `reports/m004/trainset-2m-meta.json`.
  - 64.16, 69.14, 66.84, 1.17, 62.00, 9.438, and 1,421 appear in `reports/M004-full-training.md` and/or `reports/m004/full.md`.
  - 15,233,154 parameters is in the M004 report table at line 70.
- ✅ T005/AC2 — Line 17 says 「Mozc の変換エンジン本体とも zenz とも直接比較していない。仕様書 §10.4 は未決で、sweet-ime 側での一致は未確認である」 and that it will be settled 「ベンチのときに詰める」. Lines 220, 235, and 245 repeat this. `grep 'Mozc と同等\|zenz より上'` has no match (rc 1). `test_m005_report.py` enforces both and passed.
- ✅ T005/AC3 — `test_m004_report.py` (12) and `test_m005_artifacts.py` (13) passed in the recorded Verify. `git diff 59f52ba 18485b1` has no change under `reports/M00[1-4]*`, `reports/m00[1-4]`, `tests/test_m00[1-4]*`, or `evalsets/`.
- ✅ T005/IF1, T005/IF2, T005/IF3, T005/IF4 — The report describes `attachment.json` in `ATTACHMENT_KEYS` order, the `export.check` CLI and tables, the `testvectors` CLI and `NN.json.gz` format, and the committed T004 artifacts. Every cited `reports/m005/` and `testvectors/` path exists (report test). T005 changed no code.

Warnings (non-blocking):
- The reproduction commands contain absolute local paths (`/home/yuta/Documents/fluenz/lattice_scorer/data/...`). The T005 contract requires "the absolute checkpoint path under the primary checkout's `data/`", so this matches the contract. Other machines need to substitute their own path.

Contract violations (blocking):
- none. 4d61073 changes only `lattice_scorer/reports/M005-onnx-export.md`, `lattice_scorer/tests/test_m005_report.py`, and its task file. The task-file diff is limited to `status`, `agent`, `base`, and append-only Log entries.

## Intent coverage

### SC3 — 検証コマンドを実行すると、onnxruntime（CPU）と PyTorch（CPU、fp32）の出力の最大絶対誤差が表で出る。 対象は `m004-2m-causal` で、エクスポート時の例とは違う複数の (L, N) で測る。少なくとも N = 1、N = 2、L = 97、N ≥ 1000 を含める。 両グラフとも、すべての組で 1e-4 以内に収まる。 結果は、コミットした成果物（JSON と表）で確かめられる。: pass
- ✅ Committed `reports/m005/check.json`/`check.md` come from the `m004-2m-causal` run (checkpoint sha256 f40b5586…, step 62500). The table has 36 rows, all ≤ 1e-4, with a maximum of 1.717e-05. It includes N = 1, N = 2, L = 97, and N = 1202 for scorer and chain, and N up to 1002 for cand_encoder. No shape equals `export_example`. `metadata.reference` is `pytorch-cpu-fp32` (E10).
- E2: the real-model rows cover each required boundary. `test_m005_artifacts.py::test_e2_n3_required_shapes_raw_costs_not_export_example` passed in the T004 recorded Verify. The E2 held-out test `test_export_check.py::test_e2_boundary_cases_run_and_match` (T002) passed in the same run.
- N3 (judgment): every scorer, chain, and testvector row has `raw_cost: true`. All rows differ from the export-example shapes. `build_batch` standardizes the raw costs on the reference side. N3 is not violated.
- E10: `metadata.reference` is `"pytorch-cpu-fp32"` and torch is `2.15.0+cpu`. `test_e10_cpu_fp32_reference` passed in the T004 recorded run (test_export_check 20 passed).

### SC4 — コミットした `lattice_scorer/testvectors/*.json.gz` に約 20 例がある。各ファイルはインデントなしの JSON を gzip で圧縮したもの（C1）。 各例には、入力ラティス、ノードスコア、辺スコア、Viterbi 経路、N-best、周辺確率がある。 `uv run pytest` は Mozc データや学習済みチェックポイントがなくても動く。各例の DP の結果が、Python 参照実装を JSON の入力に当てた結果と一致することを確かめる。 各例のノードスコアは、`m004-2m-causal` の PyTorch 出力から作る。: pass
- ✅ There are 20 committed `NN.json.gz` files. Each is compact JSON (probe: one line, compact separators) gzip-compressed with mtime 0 and no file name. Each has `nodes`, `node_scores`, `edges`, `viterbi`, `nbest`, and `marginals`, and its `model.checkpoint_sha256` equals the m004-2m-causal sha256.
- The testvector parity rows compare ONNX with the committed `node_scores` and are ≤ 1.526e-05. This shows the node scores are the model's output.
- E6 (`test_testvectors.py::test_e6_regeneration_is_byte_identical`) passed in the recorded run. `test_e6_committed_set_is_canonical` also passed.
- E7 (`test_e7_path_nbest_top5`, T003) passed in the recorded run.
- E8 (`test_m005_artifacts.py::test_e8_committed_vectors_check_without_mozc`) passed with the Mozc loaders monkeypatched to raise and no `data/mozc` in the sidecar.
- E9 (`test_m005_artifacts.py::test_e9_dp_recomputed_within_1e9`) passed.
- N1 (criterion SC4): `test_n1_no_evalset_collisions` passed against `evalsets/m002/manifest.tsv`. The `testvectors check` evalset-collision check is clean (20/20 pass), and the sentences are hand-written (`configs/testvectors.yaml`).

### SC5 — M005 報告（プログラムの最終報告を兼ねる）がある。中身は次のとおり。 結果の要約、一致検証の表、付属ファイルの説明。 sweet-ime 側の組み込み手順（入力の組み立て方、DP の再現方法）。 次の判断点：§10.4 の未決事項、モデル配布とライセンス、M004 報告から持ち越した判断点。 両グラフの onnxruntime CPU 単スレッドでの p50／p95 レイテンシ（読み長 10／20／40）。: pass
- ✅ `lattice_scorer/reports/M005-onnx-export.md` contains:
  - the summary (lines 7-17);
  - the parity table copied from check.md (114-151);
  - the attachment key descriptions (55-74);
  - the sweet-ime steps 1-10, covering input assembly and DP reproduction (218-231);
  - the decision points 1-11, covering §10.4, distribution and license, and the carried M004 points (233-245);
  - the single-thread p50/p95 for both graphs at 10/20/40 (174-183).

  `test_m005_report.py` (13 tests) passed in the recorded Verify.
- N4 (judgment): the report says 「直接比較していない」 and 「sweet-ime 側での一致は未確認」, and it says §10.4 is open and will be settled at benchmark time. Neither 「Mozc と同等」 nor 「zenz より上」 appears. N4 is not violated.

## Summary for orchestrator

- blocked findings: none
- repeat offenders: none
- warnings worth a human eye: the report's reproduction commands use absolute local paths, as the T005 contract requires. The T004 Log Verify tail omits the pytest summary, which is only in verify.json. E6 byte identity of the `.json.gz` holds within one zlib build, as the contract states. The wave-2 warnings are resolved: the `.json.gz` switch landed in T003's tool and T002's loader, and every parity row is labeled with its reference.
