# Review — wave 2, cycle 1

Wave verdict: pass
Cycle: 1
Depth: full
Tasks reviewed: 2

Context: re-review after build recovery (INTENT correction C1 and PLAN repair). Reviewed HEAD 8106347be4908bdd5b5d91f03a8d91534294e2bc in verify checkout `gsd-path-verify/wave-2-cycle-2`. The prior passing review at `.project/plan/build-recovery-658044ec7211cef33b95b63fc29daf399e1b2a73/review/wave-2.cycle1.md` is used only as a lead; its probe numbers are not re-run here and are not used as evidence for any verdict.
Inspection mode: immutable patch — combined checkout at reviewed HEAD (report-write only). Identity proofs: both task files record `base: 8f6ab814d4358edf9e342d2790fbf6d8faf5fdb6`. T003 landing e39df18978c18e4a61e1ab7d7bae8d6928ca7358: `commit^` = 8f6ab81 = base. T002 landing f4e9fb7b2b59bb5e24d2cfbe90bc123debc3ed98: `commit^` = 346bbc1, and `git diff --name-only 8f6ab81 346bbc1` lists only the T003 files plus `.project/build/verify-ledger.jsonl`, which do not overlap the T002 declared files, so the T002 patch on base yields the same blobs. Every declared file's blob at HEAD equals its landing blob (`git rev-parse <commit>:<path>` = `git hash-object <path>`): export-check.yaml 7b60d9b, check.py 962723b, test_export_check.py 60e2a84 (f4e9fb7); testvectors.yaml 8dab685, testvectors.py 5e2f917, test_testvectors.py 7f47846 (e39df18). `git diff --stat f4e9fb7 HEAD -- . ':!.project'` is empty, so recovery changed no product file. The diffs of both task files are also empty, so the T002/T003 contracts are unchanged.
Verify evidence (not re-run): `/home/yuta/Documents/fluenz/.git/gsd-path/dispatch/gsd-path-M005/T002/attempt-1/verify.json` shows exit 0, base 8f6ab81, sidecar `gsd-path-verify/task-t002-verify`, `38 passed, 2 skipped` (env-gated `LATTICE_EXPORT_CHECK_JSON` and `LATTICE_EXPORT_DIR` skips), no regressions. `/home/yuta/Documents/fluenz/.git/gsd-path/dispatch/gsd-path-M005/T003/attempt-1/verify.json` shows exit 0, base 8f6ab81, sidecar `gsd-path-verify/task-t003-verify`, `33 passed, 1 skipped` (the existing skip when Mozc `id.def` is absent), no regressions. `.project/build/verify-ledger.jsonl` records both landing commits with their task Verify commands.

## T002 — Add the export check command that tabulates onnxruntime vs PyTorch CPU fp32 parity of both graphs over boundary (L, N) cases with raw costs and measures single-thread latency: pass

- ✅ T002/AC1 — Recorded Verify exit 0, including `test_e2_boundary_cases_run_and_match` (`test_export_check.py:171`), `test_raw_costs_reach_the_scorer` (`:199`) and `test_e10_cpu_fp32_reference` (`:225`). The case grid in `configs/export-check.yaml` includes N 1, N 2, L 97 and N 1202, and `check.py` rejects a case equal to `EXPORT_EXAMPLE` or a missing required case (exit 2). `Sessions.scores` asserts that the raw float32 `node_cost` reaches `scorer.onnx` (`check.py:464-469`). The code was re-read at HEAD and is unchanged since the prior review.
- ✅ T002/AC2 — `load_testvectors` reads `model.checkpoint_sha256`, `onnx_inputs` and `node_scores`. A testvector or attachment sha256 mismatch exits 2 (`test_testvector_sha_mismatch_exit_2` and `test_attachment_sha_mismatch_exit_2` pass in the recorded Verify). The loader reads `*.json` under its own unchanged contract. Switching it to `.json.gz` is T004's job (PLAN deps row "T004 → T001, T002, T003", INTENT C1), so this is not a wave-2 defect.
- ✅ T002/AC3 — `measure_latency` uses the imported `evaluation.latency.ort_session` (single intra-op thread) with p50/p95 at 10/20/40 hand-written readings. `git diff 8f6ab81..f4e9fb7 -- lattice_scorer/src/lattice_scorer/evaluation` is empty. `test_latency_rows` (`test_export_check.py:424`) passes in the recorded Verify.
- ✅ T002/AC4 — `test_export.py` and `test_latency.py` are part of the same recorded Verify run (38 passed, with only the env-gated skips).
- ✅ T002/IF1, T002/IF2, T002/IF3, T002/IF4, T002/IF5, T002/IF6 — The code is unchanged since the prior review (blob identity above), and the interface contract is unchanged (empty task-file diff). It still imports and uses the T001 constants and `dim_params`, `build_graphs` (`graph-eager` reference), `spec_inputs`/`SpecInputs` feeds, `ATTACHMENT_FILE` sha check, the T003 testvector field shapes, and the CLI/constants/`render_markdown` contract. `test_check_md_is_rendered_from_check_json` and `test_bad_inputs_exit_2` pass in the recorded Verify.

Warnings (non-blocking):
- The N = 1 parity row uses the `graph-eager` reference, as the plan allows. T004/T005 should label which reference each row uses.
- The task Log output tail shows only `uv sync` lines. The pytest summary is in verify.json only.

Contract violations (blocking):
- none. f4e9fb7 changes exactly the three declared files plus the T002 task file, and the task-file changes are limited to `status`, `agent`, `base` and append-only Log entries.

## T003 — Build the testvectors tool that turns ~20 hand-written sentences into deterministic JSON vectors with lattice, ONNX inputs, node and edge scores, Viterbi, path N-best, and embedded-boundary marginals, and re-checks them offline: pass

- ✅ T003/AC1 — `generate` writes one `NN.json` per sentence with lattice, `onnx_inputs`, PyTorch node scores, float64 edge scores, Viterbi, path N-best and marginals. `check_vector` recomputes the DP from the JSON at `DP_TOLERANCE` 1e-9. Judged against the task's unchanged contract, `dump_vector` (`testvectors.py:125-132`) is `ensure_ascii=False, indent=2` plus newline in contract key order, as the T003 interface contract specifies. `test_e6_regeneration_is_byte_identical` (`test_testvectors.py:174`) and `test_e7_path_nbest_top5` (`:273`) pass in the recorded Verify. The C1 compact gzip `.json.gz` serialization and the reworded E6 are now owned by T004 (PLAN Held-out checks row E6 → T004; PLAN Wave 3 goal), so they are not judged here.
- ✅ T003/AC2 — `configs/testvectors.yaml` (blob 8dab685) holds 20 hand-written entries. `test_sentence_file_spread`, `test_n1_evalset_collisions` and `test_n1_committed_sentences_do_not_hit_the_evalset` pass in the recorded Verify (the T003 suite reports 11 passes).
- ✅ T003/AC3 — Each edge carries `is_boundary`. `check` imports neither Mozc nor the segmenter nor torch. `test_e8_check_needs_no_mozc_or_checkpoint` (`:412`, with the loaders monkeypatched to raise) and `test_check_vector_detects_tampering` (`:312`) pass in the recorded Verify.
- ✅ T003/AC4 — `test_crf_reference.py` and `test_segmenter.py` are in the same recorded Verify run (33 passed, 1 existing skip because Mozc is absent).
- ✅ T003/IF1, T003/IF2 — `spec_inputs` is used unchanged for `onnx_inputs`. The CLI flags and exit codes and the module API (`TESTVECTOR_FORMAT`, `TESTVECTOR_KEYS`, `NBEST_K`, `DP_TOLERANCE`, `dump_vector`, `check_vector`, `evalset_collisions`, `check_dir` over sorted `*.json`) match the unchanged T003 interface contract. The blobs are identical to the reviewed landing.

Warnings (non-blocking):
- The T003 interface contract still specifies `indent=2` `NN.json` files and `check_dir` over `*.json`. These now conflict with INTENT C1, and PLAN assigns the gzip switch to T004 (files `testvectors.py`, `test_testvectors.py`, `check.py`). The T004 review must confirm that the switch landed and that E6 pins byte-identical `.json.gz` output.
- T003/AC3 "fails naming the field" for a tampered node score is met through the derived fields it changes, not through `node_scores` itself. This reading is reasonable, but the criterion needs tightening.

Contract violations (blocking):
- none. e39df18 changes exactly the three declared files plus the T003 task file (orchestrator fields and append-only Log).

## Intent coverage

### SC3 — 検証コマンドを実行すると、onnxruntime（CPU）と PyTorch（CPU、fp32）の出力の最大絶対誤差が表で出る。 対象は `m004-2m-causal` で、エクスポート時の例とは違う複数の (L, N) で測る。少なくとも N = 1、N = 2、L = 97、N ≥ 1000 を含める。 両グラフとも、すべての組で 1e-4 以内に収まる。 結果は、コミットした成果物（JSON と表）で確かめられる。: pass
- ✅ The wave-2 share of SC3 is the T002/AC1 check command, which writes `check.json` and the `check.md` max-abs-diff table for cand_encoder, scorer and chain over N 1, N 2, L 97 and N 1202, with no case equal to `EXPORT_EXAMPLE`. E2 (held-out, owned by T002): `test_e2_boundary_cases_run_and_match` passes in the recorded Verify `/home/yuta/Documents/fluenz/.git/gsd-path/dispatch/gsd-path-M005/T002/attempt-1/verify.json`. E10 (held-out, owned by T002): `test_e10_cpu_fp32_reference` passes in the same recorded Verify. N3 (judgment): the scorer feed is asserted to carry raw costs (`check.py:464-469`), parity rows set `raw_cost`, and case shapes differ from the export example. The run on the real `m004-2m-causal` checkpoint and the committed JSON/table are owned by T004/AC1 (PLAN Intent coverage row SC3/T004) and are not judged in this wave.

### SC4 — コミットした `lattice_scorer/testvectors/*.json.gz` に約 20 例がある。各ファイルはインデントなしの JSON を gzip で圧縮したもの（C1）。 各例には、入力ラティス、ノードスコア、辺スコア、Viterbi 経路、N-best、周辺確率がある。 `uv run pytest` は Mozc データや学習済みチェックポイントがなくても動く。各例の DP の結果が、Python 参照実装を JSON の入力に当てた結果と一致することを確かめる。 各例のノードスコアは、`m004-2m-causal` の PyTorch 出力から作る。: pass
- ✅ The wave-2 share of SC4 is the T003/AC1 tool. It generates per-sentence vectors holding lattice, node scores, edge scores, Viterbi, path N-best and marginals. Its `check_vector` needs neither Mozc nor a checkpoint and recomputes the DP from the JSON at 1e-9 (`test_e8_check_needs_no_mozc_or_checkpoint` and `test_check_vector_detects_tampering` pass in the recorded Verify `/home/yuta/Documents/fluenz/.git/gsd-path/dispatch/gsd-path-M005/T003/attempt-1/verify.json`). E7 (held-out, owned by T003): `test_e7_path_nbest_top5` passes in that recorded Verify. The current PLAN assigns the rest of SC4 to T004 (PLAN Intent coverage row SC4/T004/AC2, Held-out rows E6/E8/E9 → T004), so it is not judged in this wave. That covers the committed `*.json.gz` files, the compact gzip format of C1, E6 (byte-identical `.json.gz` regeneration), E8, E9, real `m004-2m-causal` node scores and the N1 committed-file evalset check.

## Summary for orchestrator

- blocked findings: none
- repeat offenders: none
- warnings worth a human eye: the T003 interface contract (`indent=2` `NN.json`, `check_dir` over `*.json`) and the T002 `*.json` testvector loader now diverge from INTENT C1. PLAN assigns the gzip switch and the E6 `.json.gz` held-out test to T004, and the wave-3 review must verify them. The N = 1 parity row uses the `graph-eager` reference, and the T004/T005 report should label it.
