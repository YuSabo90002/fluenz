# Evidence — codebase

Repo root: /home/yuta/Documents/fluenz
Scanned: 2026-12-14 (revision 7443f4ca47ddc250670c9a23cf791ec8c568e6a2, M003 small-scale-training inspect)
Checks run (all in the verify sidecar at 7443f4c, never in the primary worktree):
- `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu --frozen && uv run pytest -q'` → 225 passed, 7 skipped, 2 warnings, 4.41 s. Skips (`-rs`): 3 need `data/mozc` (absent in sidecar: test_crf_batched.py:331, test_dict_loader.py:113, test_segmenter.py:124), 2 network (test_dataset_stream.py:33, test_fetch.py:179), 2 need env JSON (test_coverage.py:364 `LATTICE_COVERAGE_JSON`, test_eval_cli.py:271 `LATTICE_EVAL_JSON`). Warnings: fork() in a multi-threaded process (test_eval_cli.py::test_cli_workers_do_not_change_results).
- `uv run python -c "import torch; print(torch.__version__, torch.get_num_threads())"` → `2.15.0+cpu 8`.
- GPU probe, read-only: `ls -l /dev/kfd /dev/dri` (host) and an `os.path.exists` probe inside `uv run` (FHS sandbox) → `/dev/kfd`, `/dev/dri/renderD128`, `renderD129`, `/sys/class/kfd/kfd/topology/nodes` visible inside the sandbox; `/usr/share/libdrm/amdgpu.ids` absent; `/opt/rocm` absent. KFD topology: node 1 `gfx_target_version 120001` (device_id 30032 = 0x7550, RX 9070, PCI 03:00.0, renderD128), node 2 `100306` (gfx1036 iGPU, 0x13C0, PCI 76:00.0, renderD129). No ROCm torch installed; no rocm extra touched.
- Synthetic packing/CRF timing script (scratchpad `packtime.py`, run via `uv run python -B` in the sidecar; synthetic lattices, no dataset/Mozc data): see Finding "Packing, not the DP, dominates a training step on CPU". Host load average was 15–18 from concurrent processes during the run.

## Map

- **Stack**: Python, uv-managed CPython 3.12.13 (`lattice_scorer/.python-version` = 3.12; `requires-python >=3.11`). Deps: `onnxruntime`, `datasets`, `numpy`, `pyyaml`; extra `cpu = ["torch==2.15.0"]` from explicit index `https://download.pytorch.org/whl/cpu`; dev group `pytest`; hatchling build (`lattice_scorer/pyproject.toml`). `uv.lock` committed (cpu only). Nix: repo-root `flake.nix` devShell whose `uv` is a `buildFHSEnv` wrapper (fhsLibs: uv, libstdc++, zlib, zstd, bzip2, xz, libffi, openssl, expat, ncurses, readline, sqlite, util-linux, cacert — no libdrm), `UV_PYTHON_PREFERENCE=only-managed`. **No `rocm` extra, no rocm index, no `[tool.uv] conflicts`.**
- **Entry points**: `lattice_scorer/eval.py` (thin wrapper → `lattice_scorer.evaluation.main`, only `--mode neural-free`); `python -m lattice_scorer.dict.fetch` (pinned Mozc download, sha256 manifest), `-m lattice_scorer.coverage` (M001 report), `-m lattice_scorer.evalset {build,regenerate,check}`, `-m lattice_scorer.evaluation[.fit_scale]`, `-m lattice_scorer.crf.timing`. No `train.py`, no `export.py`, no `src/lattice_scorer/model/` package (spec §4 lists all three).
- **Architecture**: Row pipeline: `data.stream.stream_subset` (HF `datasets` streaming, per file, pinned revision, `Row(source,input,output,left_context)`) → `data.reading.DatasetReading` (swappable annotator) → `normalize.Normalizer` (yaml rule table, offset map) → `coverage.classify.prepare_row` (ordered filters, `lattice.build.build_lattice`, `lattice.gold.gold_paths`) → `PreparedRow(reason, original, reading, lattice, gold)`. Scoring: `crf.scores` (neural-free per-lattice closures), `crf.reference` (float64 Python forward/gold forward/Viterbi/N-best/marginals/best_gold_path), `crf.batched` (fp32 torch packed forward + `crf_loss`). Eval: `evalset` builds/regenerates the fixed 5,000-row set from a committed manifest; `evaluation` predicts with reference N-best over neural-free scores and scores with `evaluation.metrics`; `segmenter` supplies the 区切り predicate.
- **Conventions**: one yaml per CLI under `lattice_scorer/configs/`, validated by a loader that raises `ConfigError` naming the bad key; relative paths resolved against `lattice_scorer/` (`evalset/config.py:21 PROJECT_DIR`); CLIs exit 2 on config/missing-input errors and 1 on run errors, write `<name>.json` + `<name>.md` into `--out-dir` under git-ignored `data/`, and print progress to stderr; reports carry only aggregates and settings (no dataset text, INTENT N3); module docstrings cite spec § and SYNTHESIS/INTENT ids; frozen dataclasses for data, Protocols for injectable normalizers/annotators. Tests: plain pytest functions, offline by default with hand-made/seeded-random lattices checked against brute force, `@pytest.mark.network` gated by `LATTICE_NETWORK_TESTS=1`, `mozc_dir` fixture skips when `data/mozc/id.def` is absent (`tests/conftest.py`). Commits: `T00N: <imperative sentence>` for task lands, `build:/plan:/ship:/integrate:` for pipeline commits.
- **Maturity**: M001 (dictionary, lattice, normalization, coverage) and M002 (neural-free CRF, reference inference, batched forward, segmenter, fixed eval set, eval CLI, β=α fit, report) are complete and tested; 225 offline tests pass in 4.4 s. Nothing neural exists: no model, vocabulary, tokenizer, training loop, checkpointing, shard storage, augmentation, or device handling.
- **Recent activity**: 43 commits since 2026-12-13; the latest product commits are M002 T001–T006 (CRF reference, batched forward, segmenter, eval set, eval CLI, report), then `ship: M002` (6d8fbb2) and `integrate: M002` (7443f4c, HEAD). Working tree in the primary has only `.project/ROADMAP.md` and `.project/STATE.md` modified.

## Finding: The batched CRF is CPU-only by construction; it will fail on a GPU device

- **Claim**: `crf/batched.py` creates every work tensor without a `device` argument (`torch.full((size,), NEG_INF, ...)` and `torch.zeros(size, ...)` in `_grouped_logsumexp`, lines 303 and 307; `torch.full((graph.num_vertices,), ...)` in `dag_forward`, line 325), and all packed index tensors (`edge_src`, `DagStep.src/edge/targets/inverse`, `vertex_node`, `sources`, `sinks`) are `torch.from_numpy` CPU tensors with no `.to(device)` helper. Passing CUDA/HIP `node_scores` will raise a device-mismatch error.
- **Source**: lattice_scorer/src/lattice_scorer/crf/batched.py:140-153, 198-200, 303-310, 324-331
- **Confidence**: high
- **Why it matters here**: M003 SYNTHESIS puts the CRF in fp32 on the GPU ("Training numerics"). A task must add device placement for `LatticeBatch`/`DagBatch` and the internal allocations, and re-run the brute-force parity tests on both devices; otherwise the "CPU vs GPU with real CRF" re-measurement cannot run.

## Finding: Packing, not the DP, dominates a training step on CPU

- **Claim**: On synthetic lattices sized like the real ones (n=60: 1,968 nodes, 63,240 edges per lattice; batch 32) with `torch.set_num_threads(1)`: `pack_lattices` 630 ms + `pack_gold` 516 ms versus `crf_loss` forward (both DPs) 27.6 ms + backward 37.3 ms. At n=20 batch 32: packing 282 ms vs forward+backward 16.7 ms. `pack_gold` builds a Python dict over every lattice edge of the batch (`edge_index`, line 209-211) and loops over state edges in Python. The same script at the default 8 intra-op threads on the loaded host (load average ~17) took 1–4.7 s for the forward alone, i.e. thread oversubscription collapses the scatter-based DP.
- **Source**: scratchpad packtime.py run in the sidecar (outputs quoted above); lattice_scorer/src/lattice_scorer/crf/batched.py:157-258; `uptime` → load average 17.74/15.70 during the runs
- **Confidence**: medium (absolute times contaminated by host load; the ~17× packing/DP ratio at one thread is large enough to survive that)
- **Why it matters here**: M002 report decision point 3 left packing time unmeasured; this says it is the bottleneck. Spec §6.5 shard storage should store packed index arrays (or gold state-edge → edge-id maps), not just lattices, and the data loader should pack in workers. The M002 timing (`crf/timing.py:123-142`) measures only the no-grad forward with packing excluded, so it cannot answer the gate's throughput question. Thread count (SYNTHESIS default 8) must be set explicitly and measured with DataLoader workers present.

## Finding: The α edge term has no learnable path in the existing API

- **Claim**: `neural_free_batch_scores` gathers `connection.matrix[rid[src], lid[dst]]` in NumPy and returns `-alpha * conn` as a constant fp32 tensor; there is no function that returns the raw per-edge connection cost tensor for multiplication by a learnable `nn.Parameter`. `crf.scores.LatticeScores.edge` is a Python closure (reference path only).
- **Source**: lattice_scorer/src/lattice_scorer/crf/batched.py:265-277; lattice_scorer/src/lattice_scorer/crf/scores.py:30-43
- **Confidence**: high
- **Why it matters here**: Spec §7.4 learnable α (init per M002 decision point 4: 0.0009) needs `edge_scores = -alpha_param * conn_cost_tensor`; the planner should expect a small API addition (per-edge cost tensor, cacheable in shards) rather than reuse as-is.

## Finding: `crf_loss` strictly requires fp32 and exact shapes

- **Claim**: `_check_scores` raises `TypeError` unless both score tensors are `torch.float32`, and `ValueError` unless shapes are `[num_nodes]` / `[num_edges]` in global packed order (BOS..EOS per lattice, `Lattice.nodes` order).
- **Source**: lattice_scorer/src/lattice_scorer/crf/batched.py:313-320, 21-24
- **Confidence**: high
- **Why it matters here**: Under bf16 autocast the MLP output must be cast to fp32 before the CRF (this enforces SYNTHESIS "Training numerics" for free). Node-score MLP output must be emitted per lattice node in `Lattice.nodes` order including BOS/EOS (which need a defined score, e.g. 0).

## Finding: Evaluation is hard-wired to neural-free scoring and to the Python reference N-best

- **Claim**: `MODES = ("neural-free",)`; `evaluate_record` always calls `rank_scores(lattice, connection)` = `neural_free_scores(..., 1.0, 1.0)`; prediction uses `crf.reference.nbest` (Python, ~105 ms per n=60 lattice per M002 timing). There is no hook for a model, no use of `record["left_context"]` (present in regenerated records, build.py:420), and multi-worker evaluation uses `multiprocessing.get_context("fork")` with module-global state, which already triggers a fork-in-multithreaded-process DeprecationWarning under pytest.
- **Source**: lattice_scorer/src/lattice_scorer/evaluation/__init__.py:79, 217-223, 301-316, 326-353; tests run output (warnings summary)
- **Confidence**: high
- **Why it matters here**: M003's comparison needs a scorer abstraction (neural-free / causal / bidirectional) that produces per-node scores from a checkpoint, then reuses the existing ranking and metrics. Forking after torch has started threads (or after a GPU context exists) is unsafe; model inference for 5,000 rows is better batched in the parent with only N-best/metrics in workers, or workers must use `spawn`.

## Finding: The 区切り F1 gold side is computed from the same scores as the prediction

- **Claim**: `score_prediction` takes the gold boundaries from `best_gold_path(lattice, gold, scores)` using the prediction's `scores`. The M002 report defines the gold side as "the gold path with the highest neural-free score".
- **Source**: lattice_scorer/src/lattice_scorer/evaluation/__init__.py:273-289; lattice_scorer/reports/M002-baseline.md (指標の定義)
- **Confidence**: high
- **Why it matters here**: Passing neural scores through the same function would silently change the gold reference per model and make 区切り F1 incomparable with the baseline. M003 must keep gold-side selection on neural-free scores (separate argument).

## Finding: M002 report tests bind the evaluation module's constants

- **Claim**: `tests/test_m002_report.py` imports `METADATA_KEYS` and `TABLE_HEADER` from `lattice_scorer.evaluation` and asserts the committed M002 report's metadata list equals `METADATA_KEYS` exactly, `mode == "neural-free"`, and that report β/α equal `configs/eval.yaml` `scale.beta/alpha`. `tests/test_milestone_report.py` does the same for the coverage module and the M001 report.
- **Source**: lattice_scorer/tests/test_m002_report.py:20-24, 150-161
- **Confidence**: high
- **Why it matters here**: Adding metadata keys (model, checkpoint, encoder direction), changing the table header, or editing `configs/eval.yaml` scale in M003 breaks M002's report tests unless M003 introduces new constants/configs and leaves the M002 ones frozen. SC4 (`uv run pytest` passes) depends on this.

## Finding: `test_env.py` asserts a CPU-only torch build

- **Claim**: `test_torch_is_pinned_cpu_build` asserts `torch.version.hip is None` and `torch.version.cuda is None`.
- **Source**: lattice_scorer/tests/test_env.py:14-19
- **Confidence**: high
- **Why it matters here**: Running the suite in a `uv sync --extra rocm` environment fails this test by design. M003 SC4 names only the cpu extra, but any rocm-environment Verify must exclude or parametrize it.

## Finding: The rocm extra was proven unlockable as originally specified

- **Claim**: In M001 T001, `uv lock` with `rocm = ["torch==2.15.0"]` from an explicit extra-scoped rocm7.14 index failed: torch 2.15.0+rocm7.14 requires `rocm[device-all,libraries]==7.14.*` and `triton-rocm~=3.9.0`, which exist only on that index, and uv extra-scoped sources apply only to direct deps of the extra. Tested alternative (a) — list `rocm`, `rocm-sdk-core`, `rocm-sdk-libraries`, `triton-rocm`, and every `rocm-sdk-device-<gfx>` as direct rocm-extra deps each mapped to the rocm index — locked 74 packages with the CPU path passing. Dropping `explicit = true` was rejected by the user (the rocm index mirrors numpy/jinja2/requests; PyPI-first resolves `rocm` to an unrelated PyPI 0.1.0).
- **Source**: .project/archive/001-dict-lattice-coverage/tasks/T001-nix-devshell-uv-package.md:36, 65-68, 106-108; .project/LESSONS.md (001 line); commit a2e373a
- **Confidence**: high (from the recorded attempt; not re-run here)
- **Why it matters here**: The SYNTHESIS plan "gfx1201-only via uv overrides" has never been shown to lock. Reading (a) with only `rocm-sdk-device-gfx1201` listed (plus an override excluding the rest of `device-all`) is the likely shape; LESSONS says to prove it with a real `uv lock` before planning. Also: a rocm env in a task worktree is multi-GB.

## Finding: The GPU is visible inside the FHS sandbox; libdrm ids file is not

- **Claim**: Inside `nix develop` → `uv run python`, `/dev/kfd`, both render nodes, and `/sys/class/kfd/kfd/topology/nodes/{0,1,2}` exist; `/usr/share/libdrm/amdgpu.ids` and `/opt/rocm` do not. KFD node 1 is gfx1201 (RX 9070), node 2 gfx1036 (iGPU); `/dev/kfd` is world-rw (`crw-rw-rw- root render`).
- **Source**: commands listed under Checks run
- **Confidence**: high for visibility; GPU compute itself unverified (no ROCm torch installed)
- **Why it matters here**: Removes the bubblewrap device-visibility risk from SYNTHESIS for the device nodes. Expect `amdgpu.ids` warnings unless `libdrm` is added to `fhsLibs` in `flake.nix`. The dGPU is the first GPU agent, consistent with `ROCR_VISIBLE_DEVICES=0`.

## Finding: The train/eval partition hashes the full row, not left_context

- **Claim**: `content_hash = sha256(normalized_reading + "\x00" + output)`; `is_train_row(row, normalizer)` normalizes `row.input` and returns False on normalization failure. `left_context` is not part of the hash.
- **Source**: lattice_scorer/src/lattice_scorer/evalset/partition.py:27-49
- **Confidence**: high
- **Why it matters here**: Training-side augmentation (left-context truncation/shift per spec §6.3, partial-input cuts per §6.4) must call `is_train_row` on the original full row before any transform; hashing a cut or shifted row gives a different hash and could admit content from an eval row. The evalset check (`python -m lattice_scorer.evalset check`) only verifies the eval side.

## Finding: Reusable pieces exist for partial-input cuts and seeded selection

- **Claim**: `evalset/build.py` has `cut_candidates(lattice, states)` (inner node boundaries of a gold state path as `(reading_pos, output_pos)`), `choose_cut`, `derived_rng(seed, *labels)`, and a private `_buffered_shuffle`; `_assert_cut` re-normalizes `original[:reading.offsets[cut]]` and re-checks a gold path for the cut. `data/sample.py` has `sample_rows` (buffered_shuffle/stride). `fit_scale.select_dev_rows` already streams training-partition `PreparedRow`s with `is_train_row` + `prepare_row`.
- **Source**: lattice_scorer/src/lattice_scorer/evalset/build.py:115-166, 246-272; lattice_scorer/src/lattice_scorer/data/sample.py:43-76; lattice_scorer/src/lattice_scorer/evaluation/fit_scale.py:54-73
- **Confidence**: high
- **Why it matters here**: The spec §6.3/§6.4 augmentation ("split at a gold-path node boundary") can reuse the eval cut rule rather than reinvent it. Note `choose_cut` ranks gold paths by neural-free scores at β=α=1.0; the cut needs the offset map so the cut input is a prefix of the original string, which `_assert_cut` shows how to verify.

## Finding: Node data already carries every candidate-encoder feature; vocabulary/tokenizer do not exist

- **Claim**: `Node(start, end, surface, lid, rid, cost, is_unk)` frozen slots dataclass; BOS/EOS are `Node(0,0,"",0,0,0,0)`/`Node(n,n,"",0,0,0,0)`; unknown and identity nodes have `lid == rid == unk_pos_id (1851)`, `is_unk=1`, cost 32767 or 16383. There is no character vocabulary, SEP token, or tokenization code anywhere in `src/`.
- **Source**: lattice_scorer/src/lattice_scorer/lattice/node.py:8-21; lattice/build.py:1-23; configs/evalset.yaml lattice block; `grep -rn vocab src` (no hits)
- **Confidence**: high
- **Why it matters here**: The candidate encoder (§7.2) can read surface/lid/rid/cost/is_unk directly; cost standardization statistics and the shared char vocabulary (needed later in M005 export metadata) are new work. Identity-node surfaces are original characters (digits, ASCII, symbols), so the vocabulary must cover them.

## Finding: Training-data yield is about 60% of streamed rows, minus 1/32 for eval

- **Claim**: M001 coverage: 56.77% (wikipedia) and 67.40% (llm-jp) of sampled rows have a gold path; largest drops are length_filter (21.70% / 11.23%) and number_read_as_kana (12.53% / 9.77%). The eval partition is `int(hash[:8],16) % 32 == 0` (~3.1%). Building the 5,000-row eval set streamed 303,521 and 282,403 rows.
- **Source**: lattice_scorer/reports/M001-coverage.md (coverage table); lattice_scorer/evalsets/m002/meta.json (`per_subset.*.streamed`); evalset/partition.py:18
- **Confidence**: high
- **Why it matters here**: ~100k covered training sentences need roughly 160–180k streamed training rows, plus lattice + gold DP per row; this argues for one preprocessing pass into shards (spec §6.5). The two files are ordered, so a seeded buffered shuffle is needed for the training sample as for eval.

## Finding: Reference inference raises on lattices without a path

- **Claim**: `crf.reference.viterbi` raises `ValueError` when no BOS→EOS path exists and `nbest` returns `[]`; `batched_log_partition` returns `-inf` for such lattices, so `crf_loss` would be `-inf - x` or NaN-prone if gold is also `-inf`. `pack_gold` raises `ValueError` when a `GoldDag` lacks `state_edges`.
- **Source**: lattice_scorer/src/lattice_scorer/crf/batched.py:43-47, 204-222; M002-baseline.md decision point 8
- **Confidence**: high
- **Why it matters here**: Training must drop rows without a gold path (and count them) before batching, per M002 decision point 8; `prepare_row`'s COVERED status guarantees both.

## Apparent intent

- The package is being grown milestone by milestone toward spec §4's layout: M003 adds `src/lattice_scorer/model/`, `train.py`, a training data pipeline and shard format alongside the existing `eval.py` — based on the spec §4 list vs. the files present and the ROADMAP M003 scope.
- `crf.batched` is explicitly meant as the training loss ("The API is internal to M002 and is what M003 training consumes", batched.py:5-6) — inference stays on the Python reference implementation.
- The project treats M002 artifacts (eval set, `configs/evalset.yaml`, partition rule, M002 report and its tests) as frozen comparison anchors — based on evalset.yaml header comment "frozen from M002 on" and partition.py docstring.

## Open questions for define

- Should 区切り F1 for neural models keep the M002 gold-side rule (best gold path under neural-free scores), so boundary metrics stay comparable to the baseline? (Inference: yes; current code would switch it.)
- Does the M003 gate compare against the frozen M002 numbers (64.16% top-1) or against a neural-free re-run through the new scorer abstraction in the same report? (M002 decision point 2 recommends the same manifest/top_n/evaluator.)
- Is learnable α initialized from 0.0009 and is β (node cost term) kept as a fixed input feature, a learnable term, or dropped in neural modes? (M002 decision point 4 defers to M003 planning.)
- How many training sentences per subset (charter: "約 10 万文"; is that total or per subset, and the wikipedia/llm-jp mix)?
- May the rocm extra take reading (a) from M001 T001 (direct rocm-index deps, gfx1201 device pack only) if a uv override alone cannot restrict device packs, and may `flake.nix` gain `libdrm` for `amdgpu.ids`?
- Should the M002 report tests stay bound to `lattice_scorer.evaluation.METADATA_KEYS`, or be repointed to frozen M002 constants so M003 can extend eval metadata?

## Blocked areas

- ROCm GPU compute — no ROCm torch is installed and the brief forbids adding the rocm extra; only device visibility was probed.
- Real-lattice packing/forward timing — `lattice_scorer/data/mozc` is git-ignored and absent in the sidecar; the timing used synthetic lattices of similar size, on a host with load average ~17 from concurrent processes, so absolute times are low confidence.
- Real-data streaming throughput and lattice-build time per row — not measured (network streaming not run).
