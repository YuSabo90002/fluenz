# Evidence — codebase

<!-- Written by the codebase mapper during /gsd-path-inspect. Read by define
     (brownfield mode), researchers (fifth standard dimension), the planner
     (conventions are binding), and reviewers. -->

Repo root: /home/yuta/Documents/fluenz
Scanned: 2026-12-14 (HEAD 3297a02102bb267f099be0d53cf4fa846b169c48, milestone M005 onnx-export; scan in disposable verify sidecar `gsd-path-verify/inspect-codebase`)
Checks run:
- `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu'` → ok; imports report torch 2.15.0+cpu, onnx 1.23.2, onnxscript 0.7.2, onnxruntime 1.32.0.
- `nix develop -c sh -c 'cd lattice_scorer && uv run pytest -q'` → 438 passed, 15 skipped, 22 warnings in 37.9 s. Skips: Mozc data absent in sidecar (3), no GPU / CPU build (4), network (2), CLI-artifact env vars unset (6). Warnings include the dynamo exporter's "The axis name: T will not be used … / N will not be used" from test_latency/test_eval_full.
- Read-only probe (scratch script outside the repo, run in the sidecar env, checkpoint read from the primary checkout): spec §10.2-shaped split export of `/home/yuta/Documents/fluenz/lattice_scorer/data/runs/m004-2m-causal/checkpoint.pt` with `torch.onnx.export(dynamo=True)` → both graphs export; ONNX I/O dims are named `L`/`N` (and `N`,`S` for the candidate graph); onnxruntime vs PyTorch max |diff| for scorer at (L,N) = (5,3) 5.7e-6, (12,50) 5.7e-6, (40,300) 7.6e-6, (97,1500) 9.5e-6, (60,2) 4.8e-7; candidate graph at (N,S) = (3,2) 4.8e-7, (500,12) 1.1e-6, (10,30) 6.0e-7. N=1 and N=0 run in onnxruntime; L=98 fails (Add broadcast 97 vs 98, position table).
- `ls -la /home/yuta/Documents/fluenz/lattice_scorer/data/runs/*` (read-only) → all four M004 checkpoints and their snapshots present.

## Map

- **Stack**: Python 3.12 (`lattice_scorer/.python-version`; `requires-python >=3.11`), uv-managed package `lattice_scorer` built with hatchling. Runtime deps `onnxruntime, datasets, numpy, pyyaml`; torch 2.15.0 via mutually exclusive extras `cpu` (pytorch-cpu index) and `rocm` (rocm7.14 index, gfx1201 only). Dependency groups `dev = [pytest]` and `onnx = [onnx, onnxscript]`, both in `[tool.uv] default-groups` (pyproject.toml). Lock: onnx 1.23.2, onnxscript 0.7.2, onnx-ir 1.2.0, onnxruntime 1.32.0, torch 2.15.0(+cpu/+rocm7.14), numpy 2.4.6/2.5.5, datasets 5.2.0, pytest 9.2.0 (uv.lock). Repo-root `flake.nix`/`flake.lock` provide a buildFHSEnv devShell; every command runs as `nix develop -c sh -c 'cd lattice_scorer && uv run ...'`.
- **Entry points**: `lattice_scorer/train.py` and `lattice_scorer/eval.py` are thin wrappers (16/24 lines) over `lattice_scorer.training.main` / `lattice_scorer.evaluation.main` (eval modes: neural-free, compare, full). Module CLIs: `python -m lattice_scorer.{coverage,evalset,trainset,training,evaluation,device,dict.fetch}`, `crf.timing`, `crf.packtime`, `sweetime`. **No `export.py` and no `testvectors/` directory exist yet.**
- **Architecture**: `dict/` (pinned Mozc fetch + loader, connection matrix) → `normalize.py` (rule table `configs/normalization.yaml`) → `lattice/` (`build_lattice`: dictionary nodes top-k per span, unknown kana nodes, identity pass-through nodes; `gold_paths`) → `crf/packed.py` (`pack_sample`/`collate` into flat node/edge arrays) → `model/` (`build_batch` featurization; `LatticeScorer` = shared char embedding + `ReadingEncoder` Transformer + `CandidateEncoder` + `node_mlp` + learnable scalar α) → `crf/batched.py` (`crf_loss`) for training and `crf/reference.py` (float64 Viterbi, k-best, marginals) + `segmenter.py` for evaluation. Inference in eval batches many samples, pads tokens, and gathers spans with `node_sample`; the M004 timing ONNX (`evaluation/latency.py`) is a single-sample wrapper.
- **Conventions**: Module docstrings cite spec sections, SYNTHESIS settled decisions, and INTENT ids; frozen dataclasses; config loaders reject missing/unknown keys with a `*ConfigError(ValueError)` naming the key (`model/config.py:216-309`); CLI errors are typed exceptions mapped to exit codes; outputs for big artifacts go under git-ignored `lattice_scorer/data/` (`.gitignore`: `/lattice_scorer/data/`), while aggregates/reports are committed under `lattice_scorer/reports/`. Tests are pytest, offline, CPU, tiny random-weight models and hand-made lattices (`tests/test_latency.py:1-5`); data-dependent tests skip via fixtures (`tests/conftest.py` `mozc_dir`) or env vars (`LATTICE_*_JSON`, `LATTICE_NETWORK_TESTS`); artifact tests (`test_m00N_report.py`, `test_m004_artifacts.py`) check committed reports. Commit subjects: `T00N: <sentence>` for tasks and `build:/plan:/ship:/integrate:` for pipeline commits.
- **Maturity**: Full train → eval pipeline runs; M004 trained four ~14.6–15.2M-parameter models on an RX 9070 and produced every §9 metric. 438 tests pass offline. Export exists only as the M004 timing graph (reading encoder + node MLP), not the §10.2 split; no attachment writer, no test vectors.
- **Recent activity**: 87 commits, all dated 2026-12-13/14. Last 30 are M004 (T001–T009: first-segment confidence, parallel trainset, model enlargement + h_last, loader/snapshots, full-metrics eval, timing ONNX, sweet-ime JSONL, main GPU runs, report), then ship/integrate `3297a02`.

## Finding: The code's CandidateEncoder output already contains lid/rid/cost/unk, but spec §10.2 splits them across the two graphs

- **Claim**: `CandidateEncoder.forward` returns `concat(mlp(mean-pooled surface emb) [cand_hidden], lid_emb [pos_dim], rid_emb [pos_dim], cost [1], is_unk [1])` (`output_dim = cand_hidden + 2*pos_dim + 2`), whereas spec §10.2 has `cand_encoder.onnx` take only surface ids + length and `scorer.onnx` take `cand_vec` plus separate `node_lid/node_rid/node_cost/node_unk`. The §10.2 split therefore cuts *inside* `CandidateEncoder`: `cand_vec` = the `mlp(pooled)` part only (D = cand_hidden = 384 for M004 models), and the lid/rid embeddings + concat must move into `scorer.onnx`. No retraining is needed; the probe built exactly this split from the existing modules and parameters.
- **Source**: `lattice_scorer/src/lattice_scorer/model/candidate.py:22-58`; spec `lattice_scorer_spec.md` §10.2; probe I/O listing (`cand_vec ['N', 384]`).
- **Confidence**: high
- **Why it matters here**: A planner reading "cand_vec = output of 1" would export the whole CandidateEncoder and then double-feed lid/rid/cost/unk, or omit them from scorer.onnx. The split boundary must be stated in the task contract.

## Finding: node_cost entering the graph is standardized with per-checkpoint CostStats, which the roadmap attachment list omits

- **Claim**: `build_batch` feeds `CostStats.standardize(cost) = (cost - mean)/std` to the model; mean/std are computed per training set and stored in the checkpoint (`m004-2m-causal`: mean 7526.2387, std 7628.6738). Spec/roadmap attachments list α, vocab, Mozc commit, pruning config, dataset revision, normalization/identity rules, but not cost mean/std. Either `scorer.onnx` takes raw Mozc cost and standardizes inside, or the attachment must carry `cost_stats`.
- **Source**: `model/features.py:29-37,150`; `training/checkpoint.py:164-170`; probe output; `.project/ROADMAP.md` M005 Scope: in.
- **Confidence**: high
- **Why it matters here**: Without it a Rust caller feeding raw costs gets silently wrong scores while every parity test (which feeds already-standardized tensors) still passes.

## Finding: Spec-shaped scorer.onnx with dynamic L and N already works on the real M004 causal checkpoint at ~1e-5 parity

- **Claim**: A wrapper over the existing modules taking `tokens [L]`, scalar `read_offset`, `node_start/node_end [N]`, `cand_vec [N,384]`, `node_lid/node_rid/node_cost/node_unk [N]` exports with dynamo; the saved ONNX keeps symbolic `L`/`N` dims and onnxruntime matches PyTorch within ≤9.5e-6 at five (L,N) pairs including N=2 and N=1500 different from the export example (40,300). The candidate graph keeps `N`,`S` dynamic at ≤1.1e-6. The M004 timing ONNX already showed 7.6e-6–1.5e-5 parity on all four real checkpoints at L10/20/40 (`reports/m004/full.json` latency rows).
- **Source**: probe commands above; `lattice_scorer/reports/m004/full.json` `latency`; `reports/M004-full-training.md:362-378`.
- **Confidence**: high (CPU, fp32, one checkpoint for the split probe; four for the timing graph)
- **Why it matters here**: The roadmap's top risk ("dynamic N baked into a constant in the real scorer") is largely retired on this torch/onnxscript version; wave 1 can confirm rather than discover. Margin to 1e-4 is ~10x.

## Finding: The "bf16 weights" risk does not apply as worded — weights are fp32 and inference is fp32

- **Claim**: Training uses bf16 *autocast* on GPU only (`training/loop.py:196-203`), so parameters are stored fp32 (probe: checkpoint state dtypes `{torch.float32}`). Evaluation inference (`evaluation/compare.py` `infer`) runs under `no_grad` without autocast, i.e. fp32; no other module uses autocast. The timing graph and the probe compare fp32 ONNX to fp32 PyTorch.
- **Source**: `grep -rn autocast src/` (only loop.py, scorer.py fp32-guard, device.py probe); `model/scorer.py:1-16,90`; probe output.
- **Confidence**: high
- **Why it matters here**: The parity reference should be the fp32 CPU PyTorch model. Note M004 eval scores were computed on `device: cuda:0` (fp32, MATH attention), so test vectors regenerated on CPU may differ from M004 eval scores in the ~1e-6 range — irrelevant for parity, but test vectors must be generated from one fixed device (CPU).

## Finding: The existing timing ONNX proves export/latency only, and its I/O differs from spec §10.2

- **Claim**: `evaluation/latency.py` exports `TimingGraph` with inputs `tokens [1,T]`, `token_mask [1,T]`, `span_start/span_end [N]` (absolute token indices), `cand [N,C]` (full CandidateEncoder output incl. lid/rid/cost/unk), optional `reading_last [1]`, output `node_scores` (raw, no BOS/EOS zeroing). It writes only under `data/` (git-ignored), is exported from `inputs[0]` and checked at the 3 latency cases. Spec needs `tokens [L]` (no batch, no mask), `read_offset`, reading-relative `node_start/node_end`, separate lid/rid/cost/unk, output `node_score`. Reusable pieces: `ort_session` (1-thread CPU options), `check_parity`, `export_onnx` pattern, `PARITY_TOLERANCE = 1e-4`.
- **Source**: `lattice_scorer/src/lattice_scorer/evaluation/latency.py:1-27,94-203`.
- **Confidence**: high
- **Why it matters here**: M005 is new code (export module + CLI), not a rename of the timing graph; the latency measurement can keep its own graph or be pointed at the formal scorer.onnx (a planner decision).

## Finding: BOS/EOS and span-index semantics are caller-visible decisions not fixed by the spec

- **Claim**: In the model, BOS/EOS (`start == end`) get span index 0 and their score is forced to exactly 0 via `is_span` *outside* `score_nodes`; span nodes use `h` at `reading_start + s` and `reading_start + e - 1`. Spec §10.2 does not say whether `node_start/node_end [N]` include BOS/EOS or whether the zeroing happens in the graph. The probe implemented `where(end > start, raw, 0)` in-graph.
- **Source**: `model/features.py:115-120`; `model/scorer.py:79-92`; spec §10.2.
- **Confidence**: high
- **Why it matters here**: Test vectors and the Rust caller must agree on node ordering (`Lattice.nodes` order, BOS first, EOS last) and whether BOS/EOS rows are passed; otherwise Viterbi totals shift.

## Finding: L is capped at 97 tokens by the learned position table; longer inputs fail inside onnxruntime

- **Claim**: `num_positions = ctx_max_len + 1 + max_reading_len = 32 + 1 + 64 = 97`. PyTorch raises a `ValueError` above that; the exported graph has no such check and onnxruntime fails with a broadcast error at L=98. Context is already cut to the last 32 chars by featurization, so the reading itself must be ≤64 characters.
- **Source**: `model/encoder.py:72-80`; `model/config.py:272-275`; probe (`98 4 ERR … 97 by 98`).
- **Confidence**: high
- **Why it matters here**: The attachment/metadata should state `ctx_max_len=32`, `max_reading_len=64`, and the context-truncation rule (last 32 characters of left context, then SEP id 2, then reading) so the caller never exceeds L=97.

## Finding: torch.export Dim min=2 and auto-renamed axes need explicit handling for the "dynamic axes L, N" check

- **Claim**: The timing export declares `Dim("T", min=2, max=num_positions)` and `Dim("N", min=2)`; the exporter warns "The axis name: T/N will not be used, since it shares the same shape constraints with another axis". In the probe, the saved ONNX still showed `dim_param` `L`/`N`, and onnxruntime ran N=1 and N=0 despite min=2. SC1 ("has the §10.2 dynamic axes L, N") should be checked by reading `dim_param` from the saved model, not assumed.
- **Source**: pytest warnings (test_latency, test_eval_full); `evaluation/latency.py:176-177`; probe I/O listing and N=1/N=0 runs.
- **Confidence**: medium (axis naming observed on this torch 2.15.0 / onnxscript 0.7.2 only)
- **Why it matters here**: A verify that only checks parity would not catch a graph whose axis names are `s0`/`s1`.

## Finding: The recommended M005 model is "causal, h_last off", but which causal checkpoint (2M or 400k) is not settled

- **Claim**: M004 report decision point 2 recommends exporting causal; point 3 recommends h_last off. Two causal h_last-off checkpoints exist: `m004-2m-causal` (top-1 69.14%, 15,233,154 params, vocab 8,516, α 0.0012388) and `m004-400k-causal` (top-1 69.18%, 14,639,106 params, α 0.0012315). The report's `models.causal` entry and headline comparison use 2m-causal. STATE.md and the archive record no user ruling choosing one.
- **Source**: `lattice_scorer/reports/M004-full-training.md:15-17,392,554-555`; `ls -la /home/yuta/Documents/fluenz/lattice_scorer/data/runs/` (checkpoint.pt 183,028,163 B for 2m-causal, 175,879,491 B for 400k-causal, plus snapshot-{12500..62500}.pt each); `.project/STATE.md` (grep for ruling: none).
- **Confidence**: high
- **Why it matters here**: Vocab size, cost_stats and α differ per checkpoint, so every attachment and test vector is tied to this choice.

## Finding: Checkpoints exist only in the primary checkout's git-ignored data tree, not in worktrees/sidecars

- **Claim**: `lattice_scorer/data/` is git-ignored and absent from the sidecar; the M004 checkpoints, Mozc files (`data/mozc/` incl. `segmenter.def`, `id.def`), trainset shards (27 GB) and eval artifacts live only at `/home/yuta/Documents/fluenz/lattice_scorer/data/`. Checkpoint format: `torch.load(weights_only=True)` dict, `format: 1`, keys incl. `model`, `config` (with `model` sub-dict), `vocab` (`{format:1, chars}`), `cost_stats`, `num_pos_ids`, `step`, `mozc_commit`, `dataset_revision`, `subsets`; loader `training.checkpoint.load_checkpoint_model`.
- **Source**: `.gitignore`; `training/checkpoint.py:1-18,154-189`; `ls` of sidecar (`lattice_scorer/data` absent).
- **Confidence**: high
- **Why it matters here**: Task Verify in isolated worktrees cannot reach the real checkpoint or Mozc data; real-model export/parity must take an explicit `--checkpoint` path (as M004 T008 did with absolute paths) or run where `data/` exists, while committed tests must work from tiny random models and committed JSON.

## Finding: Pruning/normalization metadata lives in the trainset meta and configs, not in the checkpoint

- **Claim**: The checkpoint carries `mozc_commit`, `dataset_revision`, `subsets`, vocab, cost_stats, num_pos_ids, config — but not the lattice/pruning settings or normalization table. Those are in `configs/coverage.yaml` / the evalset config (`lattice: max_word_len 16, topk_per_span 32, unk_max_len 8, unk_pos_id 1851, unk_char_cost 32767, identity_cost 32767, unk_span_cost 16383`), the committed `reports/m004/trainset-2m-meta.json` (same `lattice` block, `normalization_table: configs/normalization.yaml`, `cost_stats`), and `configs/normalization.yaml` (rule table, `version: 1`). Identity-node rules are code in `lattice/build.py` docstring/`build_lattice`. Mozc file sha256s are in `dict/mozc_manifest.json`.
- **Source**: `lattice_scorer/configs/coverage.yaml`; `lattice_scorer/reports/m004/trainset-2m-meta.json`; `lattice_scorer/configs/normalization.yaml:1-30`; `lattice/build.py:1-60`; `dict/mozc_manifest.json`.
- **Confidence**: high
- **Why it matters here**: The attachment writer must join checkpoint + trainset meta + configs; the trainset meta path is recorded in the run config (`trainset: data/trainset/m004-2m`) but that directory is git-ignored.

## Finding: Python reference DP is complete, but marginals need the Mozc segmenter, and two first-segment implementations exist

- **Claim**: `crf/reference.py` provides float64 `viterbi`, `nbest` (exact k-best with `path_order_key` tie-break), `log_partition`, and `marginals(lattice, scores, is_boundary)` returning node marginals, per-position boundary probabilities, and the full first-bunsetsu table keyed by `(end, surface)`. `is_boundary` comes from `segmenter.load_segmenter(data/mozc/segmenter.def, id.def POS)`. `crf/firstseg.py` (M004 T001) computes one first-segment probability without enumerating prefixes because the reference table "explodes on long boundary-free lattices". Evaluation's top-N is *distinct-surface* N-best (`evaluation/__init__.py:_distinct_nbest`), while `reference.nbest` returns paths.
- **Source**: `crf/reference.py:1-30,285-341`; `crf/firstseg.py:1-19`; `segmenter.py:1-30`; `evaluation/__init__.py:244-272,491-503`.
- **Confidence**: high
- **Why it matters here**: Test vectors' "marginals" need either an embedded boundary decision per (rid, lid) pair used or the segmenter data, or `uv run pytest` will skip/fail where `data/mozc` is absent (as in this sidecar, where 3 Mozc-dependent tests skipped). Long readings may make the full first-segment table very large. The planner must pick path N-best vs distinct-surface N-best for vectors.

## Finding: Edge scores are not in either ONNX graph — α is a scalar applied by the caller

- **Claim**: `edge_score = -α * conn_cost[prev.rid][next.lid]` computed in fp32 outside the networks; α is `model.alpha` (learned; 0.0012388319 for 2m-causal). The connection matrix (2672×2672 from Mozc `connection_single_column.txt`) is a Mozc data file, not a model artifact.
- **Source**: `model/scorer.py:46,88-92`; `crf/scores.py`; probe output.
- **Confidence**: high
- **Why it matters here**: Test vectors must include edge scores or enough (rid, lid, conn_cost) data for a Rust caller to reproduce the DP; α goes to the attachment JSON (spec §10.2).

## Finding: The causal attention mask is folded into a boolean mask at trace time; export path is the generic SDPA

- **Claim**: `device.attention` turns `is_causal` + key mask into `attn_mask & ones(lq,lk).tril()` and, on CPU torch (no HIP), calls `F.scaled_dot_product_attention` directly (`backend auto → default`). This exported cleanly with dynamic L in both the timing graph and the probe. A single-sample spec graph needs no key-padding mask, but the encoder API requires `token_mask`.
- **Source**: `device.py:76-108`; `model/encoder.py:56-83`.
- **Confidence**: high
- **Why it matters here**: Explains why dynamic L survives; if export ran under a ROCm build `auto` would select the MATH `sdpa_kernel` context — exports should run on the CPU extra.

## Apparent intent

- M005 closes the program by turning the trained causal model into two ONNX graphs plus JSON metadata and test vectors that a Rust caller (sweet-ime) can reproduce bit-for-bit at 1e-4 — based on CHARTER.md success criterion 6, ROADMAP M005, and the `CandidateEncoder` docstring explicitly reserving "precomputed over the whole dictionary (M005 export)".
- The causal direction is kept for future incremental/KV-cache computation (spec §11) — based on M004 report decision point 2.

## Open questions for define

- Which checkpoint is exported: `m004-2m-causal` (the report's "causal" row, 69.14%) or `m004-400k-causal` (69.18%)? Both are causal, h_last off.
- Does `scorer.onnx` take raw Mozc `node_cost` and standardize in-graph (mean/std baked as constants), or take the standardized value with mean/std in the attachment?
- Do `node_start/node_end` include BOS/EOS rows (scored 0 in-graph) or only span nodes?
- Should test vectors embed segmenter boundary decisions so `uv run pytest` passes without the Mozc data, and should N-best in vectors be path N-best or distinct-surface N-best (as eval uses)?
- Should the spec-optional "precomputed cand_vec over the whole dictionary" be produced as an artifact in M005, or only the cand_encoder.onnx graph?
- Where do generated ONNX/attachments live: committed (`lattice_scorer/testvectors/` per CHARTER layout) vs git-ignored `data/` (model weights ~60 MB fp32; model distribution is a charter-level NEEDS-USER out of scope)?
- Should the M004 timing-latency path be re-pointed at the formal scorer.onnx, or left unchanged?

## Blocked areas

- Mozc-dependent tests (`test_crf_batched.py:377`, `test_dict_loader.py:113`, `test_segmenter.py:124`) skipped in the sidecar because `lattice_scorer/data/mozc` is git-ignored and absent there; GPU tests skipped (CPU sidecar). Not re-run against the primary data tree to keep the source worktree untouched.
- Split-export probe used one checkpoint (`m004-2m-causal`) and synthetic token/node inputs, not real eval lattices; h_last and bidirectional variants of the split were not probed.
