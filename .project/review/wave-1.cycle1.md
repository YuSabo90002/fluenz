# Review — wave 1, cycle 1

Wave verdict: pass
Cycle: 1
Depth: full
Tasks reviewed: 1

Context: re-review after build recovery (INTENT correction C1: testvectors as gzip-compressed compact JSON `*.json.gz`; SC4 and E6 reworded). C1 touches only SC4/E6 (owned by T003/T004); SC1, SC2, E1, E3, E4, E5, E11, N2, N5 and the T001 task contract are unchanged (`git diff c2b936b..8106347 -- .project/intent/INTENT.md` changes only SC4, E6, `## Corrections`; the same range leaves `.project/tasks/T001-export-graphs-cli.md` unchanged). Prior passing review `.project/plan/build-recovery-658044ec7211cef33b95b63fc29daf399e1b2a73/review/wave-1.cycle1.md` used as a lead only; verdicts below re-judged.

Inspection mode: immutable patch — combined verify checkout `gsd-path-verify/wave-1-cycle-2` at reviewed HEAD 8106347be4908bdd5b5d91f03a8d91534294e2bc. Identity proofs: (a) landing commit 0fb5e98566dcfb39b7c8d3c443cf7a3678deba1f has parent 293a390f91107c90f160bef88dbbc71045fb0efa (`git log --format=%P -1 0fb5e98`), equal to the task file `base`; (b) `git diff --quiet 0fb5e98 HEAD --` over all seven T001 `files` exits 0, so every judged file blob at HEAD equals the landing blob. `git diff --name-only 293a390 0fb5e98` = the seven `files` plus the T001 task file.
Verify evidence: orchestrator isolated Verify `/home/yuta/Documents/fluenz/.git/gsd-path/dispatch/gsd-path-M005/T001/attempt-1/verify.json` and `.project/build/verify-ledger.jsonl` row 1 (commit 0fb5e98, base 293a390, sidecar `gsd-path-verify/task-t001-verify`, exit 0, result pass, stdout `test_export.py ..........s`, `test_latency.py .........`, `test_model.py` 32 dots, `test_eval_full.py .....................s`, `72 passed, 2 skipped` — skips are the env-gated `LATTICE_EXPORT_DIR` / `LATTICE_FULL_JSON` tests; the trailing `git ls-files` absence check is part of the same `&&` chain). Not re-run.
Reviewer probe (read-only, CPU, `onnx.load(load_external_data=False)` and `json.load` through the devShell's `uv run --no-sync --frozen` from a scratch dir): real-model export `/home/yuta/Documents/fluenz/lattice_scorer/data/export/m004-2m-causal/` (git-ignored; `cand_encoder.onnx` 14,279,826 B, `scorer.onnx` 60,251,831 B, `attachment.json` 116,131 B) and `sha256sum` of `/home/yuta/Documents/fluenz/lattice_scorer/data/runs/m004-2m-causal/checkpoint.pt`; cited below as "probe".

## T001 — Export the trained causal model as spec §10.2 cand_encoder.onnx and scorer.onnx with named dynamic axes, in-graph raw-cost standardization, and a cross-checked attachment JSON through export.py: pass

- ✅ T001/AC1 — recorded Verify passed `test_export.py` incl. `test_e1_named_dynamic_axes`, `test_e4_bos_eos_rows_score_zero`, `test_e5_raw_cost_matches_build_batch`, `test_e11_bad_inputs_exit_2_without_files`. Probe on real saved files: cand_encoder `surface_ids` int64 `('N','S')`, `surface_len` int64 `('N',)`, `cand_vec` float `('N',384)`; scorer `tokens` int64 `('L',)`, `read_offset` int64 `()`, `node_start`/`node_end`/`node_lid`/`node_rid` int64 `('N',)`, `cand_vec` float `('N',384)`, `node_cost`/`node_unk` float `('N',)`, `node_score` float `('N',)` — named axes, no auto names or fixed node/token axis; input order matches SC1. In-graph standardization: attachment `cost_normalization.formula` `(node_cost - mean) / std`, `in_graph: true`; `graphs.py` `ScorerGraph` holds checkpoint cost stats as buffers (blob unchanged since landing).
- ✅ T001/AC2 — recorded Verify passed `test_attachment_keys_and_values`, `test_e3_input_limits`, `test_n5_tampered_attachment_exit_1_outputs_removed`. Probe: top-level keys exactly `format, checkpoint, model, alpha, vocab, mozc_commit, pruning, dataset, normalization, identity_nodes, unknown_nodes, cost_normalization, input_limits, bos_eos, edge_score, graphs` in order; `checkpoint.sha256` f40b5586…7aa3 equals `sha256sum` of the real checkpoint, step 62500; `alpha` 0.0012388319009914994; vocab 8,513 chars; mozc_commit 40437a07…7342; pruning `max_word_len` 16 / `topk_per_span` 32 / unk and identity costs; dataset revision 7d9c9ea3… with two 1,000,000-row subsets; normalization version 1 + sha256; identity rule; cost mean 7526.238698985087 / std 7628.673827492459; input_limits 32/64/97 with context rule and token assembly; BOS/EOS order and rule; edge formula `-alpha * conn_cost[prev.rid][next.lid]`, `computed_by: caller`.
- ✅ T001/AC3 — `git ls-files lattice_scorer | grep -E '(^lattice_scorer/data/|\.onnx$|\.pt$)'` at 8106347: no output (grep exit 1); `git check-ignore -v` → `.gitignore:5:/lattice_scorer/data/`. Recorded Verify's absence check also passed at 0fb5e98.
- ✅ T001/AC4 — recorded Verify: `test_latency.py` 9 passed, `test_model.py` 32 passed, `test_eval_full.py` 21 passed + env-gated skip; `git diff --name-only 0fb5e98 8106347` over those three tests, `model/`, `evaluation/`, `eval.py` is empty and the T001 patch touches none of them.
- ✅ T001/IF1 — CLI contract: `export/__init__.py` `main` maps input errors to exit 2 and exporter/check failures to exit 1 with one `error: ...` line; `lattice_scorer/export.py` wrapper and `__main__.py` present; covered by recorded `test_e11…`, `test_meta_mismatch_exit_2`, `test_cli_wrapper_help` passes. Real export wrote exactly the three files (probe directory listing).
- ✅ T001/IF2 — constants and §10.2 I/O names, element types and axes: probe listing above equals the contract tuples; `check_saved` enforces them on every export (recorded E1 test).
- ✅ T001/IF3 — `graphs.CandEncoderGraph`, `ScorerGraph`, `build_graphs`, `export_graphs`, `dim_params` present and exercised by recorded `test_export.py` (incl. `test_cand_vec_is_surface_part_of_candidate_encoder`, h_last rejection in E11); `cand_vec` D = 384 on the real model (probe) = cand_hidden surface part only.
- ✅ T001/IF4 — `inputs.py` limits 32/64/97, `InputError(ValueError)`, `SpecInputs`, `spec_inputs`; recorded `test_e3_input_limits` (40-char context cut to last 32, L = 97 parity, 65-char reading `InputError`).
- ✅ T001/IF5 — `attachment.ATTACHMENT_KEYS` order equals the probe key list of the real `attachment.json`; recorded `test_attachment_keys_and_values` passed.

Warnings (non-blocking):
- `attachment.check_meta` adds an exit-2 case not enumerated in IF1 (trainset meta `normalization_table_sha256` must equal the sha256 of `configs/normalization.yaml`); consistent with the contract's intent and the real meta passes it.
- Exporter emits "The axis name: N will not be used…" UserWarning; harmless because saved `dim_param`s are read back and enforced (E1), but a future torch upgrade could change axis naming — `check_saved` would then fail the export with exit 1.
- The real-model export directory was regenerated on 2026-12-14 23:21 (by T004's real-model run); the probe confirms it still matches the contract and the current checkpoint hash.

Contract violations (blocking):
- none — T001 landing changed exactly its seven `files` plus its task file (orchestrator `status`/`agent`/`base` and append-only Log).

## Intent coverage

### SC1 — `export.py` CLI に `m004-2m-causal` のチェックポイントと出力先を渡して実行すると、`cand_encoder.onnx` と `scorer.onnx` が git-ignore された出力先に書き出される。 入出力名、要素型、形状は仕様書 §10.2 どおりにする。 `cand_encoder.onnx`：表記の文字 ID（パディング済み）と長さから、候補ベクトルを出す。 `scorer.onnx`：`tokens`、`read_offset`、`node_start`、`node_end`、`cand_vec`、`node_lid`、`node_rid`、`node_cost`、`node_unk` から `node_score` を出す。 保存したモデルの入出力の `dim_param` に、名前付きの動的軸 L と N がある。 `node_cost` には Mozc の生のコストを渡し、正規化はグラフ内で行う。 不正な入力ではエラーを出して終了コード 2 で終わる。対象は、存在しないチェックポイント、h_last 付きのチェックポイント、上書きできない出力先。: pass
- ✅ Real `m004-2m-causal` export present under git-ignored `lattice_scorer/data/export/m004-2m-causal/`; probe: §10.2 names, int64/float element types, named `L`/`N` (and `N`/`S`) `dim_param`s read from the saved files; raw-cost in-graph standardization recorded in the attachment and enforced by E5. Tiny-model CLI path covered by recorded Verify.
- ✅ E1 (held-out) — `test_e1_named_dynamic_axes` passed in recorded Verify; probe confirms named axes on the real files.
- ✅ E4 (held-out) — `test_e4_bos_eos_rows_score_zero` passed in recorded Verify; attachment `bos_eos` states BOS first / EOS last, score 0 in-graph.
- ✅ E5 (held-out) — `test_e5_raw_cost_matches_build_batch` passed in recorded Verify (raw costs within 1e-4 of `build_batch`).
- ✅ E11 (held-out) — `test_e11_bad_inputs_exit_2_without_files` passed in recorded Verify (missing / h_last checkpoint, unwritable or out-of-`data/` destination → exit 2, no files left).
- ✅ N2 (criterion SC1) — `git ls-files lattice_scorer` at 8106347 lists no `data/`, `.onnx`, or `.pt` path.

### SC2 — 同じ出力先に付属ファイル（JSON）が書き出される。中身は次のとおり。 学習済みの α、文字語彙（ID 対応表）、Mozc コミットハッシュ。 枝刈り設定（`max_word_len`、`topk_per_span`、unk／identity の設定）、データセットリビジョンと学習サブセット。 正規化表の版、identity ノードの規則。 コスト正規化の平均と標準偏差（参考値。グラフ内に焼き込み済み）。 入力の上限（左文脈 32 文字、読み 64 文字、L ≤ 97）と、トークン列の組み立て規則。 BOS／EOS の扱い、辺スコアの式（−α·接続コスト、呼び出し側で計算）。 モデル設定とチェックポイントの識別子（ステップ、ハッシュ）。: pass
- ✅ Probe on the real `attachment.json` (same out dir as the two graphs): α, 8,513-char vocab, Mozc commit, pruning (`max_word_len`, `topk_per_span`, unk/identity settings), dataset revision and subsets, normalization version, identity rule, cost mean/std with `in_graph: true`, input limits 32/64/97 with token assembly, BOS/EOS handling, edge formula computed by caller, model config, checkpoint step 62500 and sha256 equal to the checkpoint file.
- ✅ E3 (held-out) — `test_e3_input_limits` passed in recorded Verify; real attachment `input_limits` states 32/64/97, the last-32-characters context rule and token assembly.
- ✅ N5 (criterion SC2) — `test_n5_tampered_attachment_exit_1_outputs_removed` passed in recorded Verify (export-end cross-check, exit 1, outputs removed); probe: real attachment checkpoint sha256 equals the checkpoint file hash.

## Summary for orchestrator

- blocked findings: none
- repeat offenders: none
- warnings worth a human eye: extra exit-2 rule on `normalization_table_sha256` mismatch (consistent with contract); C1 does not touch any wave-1 criterion.
