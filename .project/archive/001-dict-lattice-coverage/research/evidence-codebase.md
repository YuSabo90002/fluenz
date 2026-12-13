# Evidence — codebase

<!-- Written by the codebase mapper during /gsd-path-inspect. Read by define
     (brownfield mode), researchers (fifth standard dimension), the planner
     (conventions are binding), and reviewers. -->

Repo root: /home/yuta/Documents/fluenz
Scanned: 2026-12-13
Checks run: `git log --oneline` → 1 commit (d30c23e); `git ls-files` → 557 tracked files, 550 under `.claude/skills/` (installed GSD Path bundles, excluded), 7 others; `python3 --version` → Python 3.14.10; `uv --version` → uv 0.13.10; `ls ~/.local/share/uv/python` → uv-managed CPython 3.11.15, 3.12.13, 3.14.4 present; `lspci | grep -i vga` → AMD Radeon RX 9070-class (Navi 48) + iGPU, `/dev/kfd` present, no `/dev/nvidia*`; `nproc` → 16; `free -g` → 30 GiB RAM. No build/test/lint command exists to run (no manifest, no tests).

## Map

- **Stack**: None implemented. No manifest (`pyproject.toml`, `package.json`, `Cargo.toml`), no lockfile, no source file outside the installed GSD Path skill bundles. The only product artifact is `lattice_scorer_spec.md`, which prescribes Python 3.11+ with uv, PyTorch, onnxruntime, Hugging Face `datasets`, and Mozc `dictionary_oss` data (lattice_scorer_spec.md:33-40).
- **Entry points**: None exist. The spec plans `src/lattice_scorer/train.py`, `eval.py`, `export.py` under a `lattice_scorer/` subdirectory (lattice_scorer_spec.md:44-59).
- **Architecture**: Not built. Spec design: Mozc dictionary → lattice builder (with unknown-word nodes, top-k pruning) → gold-path DP over zenz-v2.5-dataset samples → character-level Transformer reading encoder (causal or bidirectional) + context-free candidate encoder → per-node span MLP score + Mozc connection-cost edge score scaled by learnable α → lattice-CRF loss; Python reference Viterbi/N-best/marginals; ONNX export split into `cand_encoder.onnx` and `scorer.onnx` with DP left to the Rust caller (sweet-ime) (lattice_scorer_spec.md:61-235).
- **Conventions**: No code conventions observable. Commit style from the single commit: imperative summary + `Co-Authored-By`/`Claude-Session` trailers (`git show HEAD`). `.gitignore` already anticipates Python (`__pycache__/`, `*.pyc`, `.venv/`) and ignores `.claude/settings.local.json`. Spec-imposed conventions: all key hyperparameters in config files (yaml), brute-force-enumeration tests on small hand-built lattices, seed/config/dictionary version logged (lattice_scorer_spec.md:259-263). The spec is written in Japanese.
- **Maturity**: Greenfield in substance — zero lines of product code, zero tests. Repository contents are a spec document plus the GSD Path 1.7.1 install (`.claude/skills/`, `.gsd-path/runtime.json`, `.gsd-path/status_runtime.py`, `AGENTS.md`, `WORKFLOW.md`, `.claude/CLAUDE.md`).
- **Recent activity**: Single commit d30c23e "Initial commit: lattice scorer spec and gsd-path 1.7.1 install" (2026-12-13). Branches: `main`, `gsd-path/M001` (current in primary), `origin/main` on GitHub (`YuSabo90002/fluenz`).

## Finding: Repository contains no product code, only a spec

- **Claim**: Apart from GSD Path install files, the only tracked file is `lattice_scorer_spec.md` (263 lines); no Python package, manifest, config, test, or data file exists.
- **Source**: `git ls-files | grep -v '^\.claude/skills/'` → `.claude/CLAUDE.md`, `.gitignore`, `.gsd-path/runtime.json`, `.gsd-path/status_runtime.py`, `AGENTS.md`, `WORKFLOW.md`, `lattice_scorer_spec.md`
- **Confidence**: high
- **Why it matters here**: Although routed as brownfield (a Git repo with files), this is effectively greenfield. `## Current state` in INTENT.md should say "no implementation"; the spec is a user-supplied design doc to be presented as settled coverage, not ground truth about code.

## Finding: Spec defines a 5-milestone program (M1–M5)

- **Claim**: The spec lays out M1 dictionary+lattice, M2 no-neural baseline, M3 small-scale model training, M4 full training+evaluation, M5 ONNX export+test vectors, each ending with a summary report and open decisions.
- **Source**: lattice_scorer_spec.md:249-257
- **Confidence**: high
- **Why it matters here**: The work shape matches GSD Path program flow (CHARTER + ROADMAP) more than a single milestone. Define should decide program vs single-milestone mode.

## Finding: Project directory name differs from spec package layout

- **Claim**: The spec places code under a `lattice_scorer/` subdirectory with its own `pyproject.toml`; the repo root is `fluenz` and has no such subdirectory.
- **Source**: lattice_scorer_spec.md:44-46; repo root listing
- **Confidence**: high
- **Why it matters here**: Planner must know whether the package lives at repo root or in `lattice_scorer/` (affects every task `files` list and Verify path).

## Finding: Host Python is 3.14; spec requires 3.11+ via uv

- **Claim**: System `python3` is 3.14.10 (NixOS); uv 0.13.10 is installed with managed CPython 3.11.15 and 3.12.13 available.
- **Source**: `python3 --version`; `uv --version`; `ls ~/.local/share/uv/python`
- **Confidence**: high
- **Why it matters here**: PyTorch / onnxruntime wheel availability for 3.14 may lag; pinning `requires-python` and a uv-managed 3.11/3.12 interpreter avoids a likely install failure. NixOS can also break manylinux wheels that need system libraries (inference; not tested).

## Finding: GPU is AMD (ROCm-class), not NVIDIA

- **Claim**: The machine has an AMD Radeon RX 9070-class GPU (Navi 48, RDNA4) and `/dev/kfd`; no NVIDIA device. 16 CPUs, 30 GiB RAM.
- **Source**: `lspci | grep -iE 'vga|3d|display'`; `ls /dev/nvidia* /dev/kfd`; `nproc`; `free -g`
- **Confidence**: high (hardware); low (whether ROCm PyTorch works on this host was not tested)
- **Why it matters here**: Training (M3/M4, 10–20M params) needs either a working ROCm PyTorch build on NixOS for RDNA4, CPU-only training, or remote compute. Default CUDA wheels will not use this GPU. This is a research/stack question the spec does not address.

## Finding: External data dependencies are absent locally

- **Claim**: No Mozc dictionary files (`dictionary0*.txt`, `connection_single_column.txt`, `id.def`, `segmenter.def`) and no Hugging Face cache exist; the dataset `Miwa-Keita/zenz-v2.5-dataset` is described as tens of GB and must be streamed.
- **Source**: `git ls-files`; `ls ~/.cache/huggingface` → not found; lattice_scorer_spec.md:39, 106
- **Confidence**: high
- **Why it matters here**: M1 tasks need a fetch/pin strategy for Mozc (commit hash must be recorded per spec §10.3) and network access for dataset streaming; tests should not depend on the full dataset.

## Finding: Spec records its own unresolved items

- **Claim**: The spec explicitly leaves open: lattice-construction parity with sweet-ime, how to compare sweet-ime's score with model marginals, dataset licensing before model distribution, and normalization rules for long-vowel marks/symbols/alphanumerics; segmenter may be simplified in v0 with documented deviation.
- **Source**: lattice_scorer_spec.md:92, 101, 107, 185, 237-239
- **Confidence**: high
- **Why it matters here**: These should carry into INTENT.md as `NEEDS-USER`/`RESEARCH` items rather than be silently decided by a planner.

## Apparent intent

- Build a discriminative lattice-scoring kana-kanji conversion model (an alternative to zenz autoregressive generation) to be benchmarked inside the user's sweet-ime IME via ONNX + a Rust-side DP — based on lattice_scorer_spec.md:8-14, 207-213 (inference).
- "fluenz" (repo name) appears to be the project/product name wrapping this model work; the spec never uses it — based on remote URL and spec text (inference).

## Open questions for define

- Run as a program (M1–M5 roadmap per spec §12) or as one milestone at a time?
- Should the Python package live at repo root or under `lattice_scorer/` as the spec layout shows?
- Training compute: local AMD GPU via ROCm, CPU-only, or remote GPU? Is there a budget/time target for M3/M4?
- Which Mozc revision to pin, and is vendoring/downloading Mozc dictionary data into the repo acceptable (size, GPL)?
- Is network access to Hugging Face available for streaming, and what sample sizes are acceptable for M1 coverage reports?
- Is sweet-ime source available locally for lattice-parity checks, or out of scope until benchmarking?
- Is "fluenz" the intended project name, and does the spec v0 fully represent current scope?

## Blocked areas

- GPU/ROCm usability — not tested; no project environment exists to run PyTorch.
- Network reachability of Hugging Face / Mozc GitHub — not tested (read-only inspection).
