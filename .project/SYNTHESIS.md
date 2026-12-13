# Synthesis

<!-- Written by the decider role. The planner treats Decisions as settled. -->

Scope: program (CHARTER.md). Inputs: `.project/CHARTER.md`, `.project/research/RESEARCH.md`, evidence-domain.md, evidence-stack.md, evidence-pitfalls.md, evidence-similar.md, evidence-codebase.md, DOCS-AUDIT.md, `lattice_scorer_spec.md`.

## Settled

- Program shape — five milestones following spec §12 (M1 dictionary+lattice, M2 neural-free baseline, M3 small-scale training, M4 full training+eval, M5 ONNX export) (CHARTER.md Corrections 2026-12-13 "1a"; spec §12)
- Package location — `lattice_scorer/` at repo root with its own `pyproject.toml`, layout per spec §4 (CHARTER.md Constraints, user answer 2a)
- Package manager — uv; PyTorch, onnxruntime, Hugging Face `datasets` (CHARTER.md Constraints; spec §3)
- Mozc data handling — downloaded by script at a pinned commit, never vendored; commit hash recorded in logs and export metadata (CHARTER.md Constraints, user answer 4a; spec §10.3)
- Dataset — `Miwa-Keita/zenz-v2.5-dataset`, streamed, never bulk-downloaded; subset recorded in metadata; M1–M3 on a partial subset (CHARTER.md Constraints; spec §6.1)
- Rows without a gold path — dropped and counted by reason per subset, not recovered with MeCab-style virtual nodes; this keeps training and inference lattices identical (spec §6.2 step 5, §5.5; the conflicting precedent in evidence-similar.md § MeCab adds virtual nodes for unreachable gold morphemes during training is recorded and not adopted)
- Number conversion, suffix expansion, romaji/English-word nodes, mid-word partial input, incremental KV caching — not built (CHARTER.md Full scope: out (vetoes); spec §5.5, §11)
- CRF loss — log-space lattice forward, batched by (batch, end position), with -inf masking; numerator on the gold-node-restricted lattice (spec §8.1)
- Inference split — ONNX maps tensors to node scores; lattice, DP, and segmentation live in the caller (CHARTER.md Constraints; spec §10.1)
- M3 gate — neural models must beat the neural-free baseline on top-1 before M4 starts; revise inside M3 until they do (CHARTER.md Constraints, user answer 1a)
- Dictionary file formats — `dictionary0*.txt` is TSV `key lid rid cost value`; `connection_single_column.txt` is a header N then N×N costs indexed `rid_prev * N + lid_next`; `id.def` is `id POS` with id 0 = BOS/EOS (evidence-domain.md § dictionary0*.txt is TSV key lid rid cost value with an optional 6th column; § connection_single_column.txt is a header N then N×N costs; § id.def is id POS-string)
- Docs audit rulings — #1–#9 fix-code inside this program; #10–#11 fix-doc (DOCS-AUDIT.md User rulings; CHARTER.md Constraints)
- Review panel — off (CHARTER.md)

## Decisions

### Mozc commit pin

- **Decision**: Pin google/mozc `40437a0731f6b358a5478b74f346e8c121c37342` (2026-11-26, "Update Mozc OSS dictionary to 20260816 (Q3 2026)"). Record the full SHA in config, training logs, and export metadata.
- **Runner-up**: Release tag `3.35.6354` = `0136c35782536cb43d710575c311cd4185982738`. It lost because it carries an older dictionary, and all file formats and counts in the evidence were verified at 40437a0. Mozc publishes no GitHub Releases, so a tag gives no extra stability guarantee.
- **Evidence**: evidence-domain.md § Latest commit touching dictionary_oss is 40437a0731f6 (OSS dictionary 20260816), a pinnable candidate; § dictionary0*.txt is TSV `key lid rid cost value` with an optional 6th column; § connection_single_column.txt is a header N then N×N costs
- **Confidence**: high

### Mozc fetch method and file list

- **Decision**: The download script fetches individual files by SHA from `raw.githubusercontent.com/google/mozc/40437a0.../`: `src/data/dictionary_oss/dictionary00.txt`–`dictionary09.txt`, `src/data/dictionary_oss/connection_single_column.txt`, `src/data/dictionary_oss/id.def`, and `src/data/rules/segmenter.def`. It verifies a sha256 per file against a checked-in manifest and fails loudly on mismatch. Downloaded files go to a git-ignored data directory.
- **Runner-up**: Full-tree codeload tarball at the SHA. It lost because it downloads the whole Mozc tree for about 96 MB of needed files and still needs its own checksum.
- **Evidence**: evidence-domain.md § Exact files are fetchable by commit SHA via raw.githubusercontent.com or a codeload tarball; § id.def is `id POS-string`, and segmenter.def is NOT in dictionary_oss but in src/data/rules/
- **Confidence**: high

### SPELLING_CORRECTION dictionary rows

- **Decision**: The loader accepts 5 or 6 columns and skips the 60 rows whose 6th column is `SPELLING_CORRECTION`, logging the count. They are spelling-correction candidates, a special candidate source outside v0.
- **Runner-up**: Load them as ordinary entries. It lost because they inject misspelling candidates into gold-path search and resemble the special candidate generation the charter vetoes.
- **Evidence**: evidence-domain.md § dictionary0*.txt is TSV `key lid rid cost value` with an optional 6th column
- **Confidence**: medium

### Python version

- **Decision**: `requires-python = ">=3.11"` in `lattice_scorer/pyproject.toml`; develop and lock on CPython 3.12.
- **Runner-up**: 3.11. Wheels exist for both. 3.12 won because both uv-managed (3.12.13) and nixpkgs (python312 3.12.16, cached) interpreters exist for it, so it works under either option of the interpreter-source ruling below. Python 3.13+ (where nixpkgs ships a cached ROCm torch) lost because it would push package management from uv to Nix, against the charter's uv constraint.
- **Evidence**: evidence-stack.md § Wheel availability for Python 3.11/3.12 is complete for every required package; § nixpkgs has ROCm 7.2.4 with gfx1201 and a cached torchWithRocm only for Python 3.13/3.14; evidence-pitfalls.md § onnxruntime CPU wheels cover Python 3.11–3.14 but need the same nix-ld fix
- **Confidence**: high

### Python interpreter source on NixOS

- **Decision**: A repo-root `flake.nix` (with committed `flake.lock` pinning nixpkgs) exposes a `devShell` built with `pkgs.buildFHSEnv`. The FHS environment provides the standard loader `/lib64/ld-linux-x86-64.so.2` plus `stdenv.cc.cc.lib` (libstdc++), `zlib`, and other libraries the manylinux wheels need, so uv-managed CPython 3.12 and the torch/onnxruntime/pyarrow wheels run unchanged inside it. uv still manages the interpreter and all Python packages, so the charter's "uv 管理の 3.11/3.12" constraint holds without a correction. No host configuration change (no nix-ld, no global `LD_LIBRARY_PATH`). On NixOS, every task Verify and project command runs prefixed with `nix develop -c` from the repo root; non-NixOS users ignore the flake and run `uv` directly. `flake.nix`/`flake.lock` must be git-tracked (flakes only see tracked files). Never hard-code a `/nix/store` path in the repo. Per user ruling (see User rulings).
- **Runner-up**: Enable nix-ld on the host (`programs.nix-ld.enable` with `stdenv.cc.cc.lib` and `zlib`). It lost because it depends on each user's host NixOS configuration and is not reproducible from the repository; the FHS devShell gives the same loader environment pinned by `flake.lock`. A plain devShell with nixpkgs `python312` plus shell-scoped `LD_LIBRARY_PATH` also lost: it needs a charter correction and NixOS guidance warns against `LD_LIBRARY_PATH`.
- **Evidence**: evidence-pitfalls.md § uv-managed CPython cannot start on this host today (nix-ld is not enabled); § The NixOS fix for manylinux wheels is nix-ld with the C++ runtime and zlib, without a global LD_LIBRARY_PATH; evidence-stack.md § uv-managed CPython does not run on this host (no nix-ld); § manylinux wheels (torch, onnxruntime, pyarrow) import on NixOS only with libstdc++ on the loader path. The buildFHSEnv mechanism itself was not probed by research (user ruling); its behaviour is a wave-1 check.
- **Confidence**: medium — the loader/libstdc++ facts are high; that the FHS env runs uv Python and the wheels, and (for M3) passes `/dev/kfd`, `/dev/dri`, `/sys` and libdrm's `amdgpu.ids` through bubblewrap to ROCm, is unprobed and must be proven in M1 wave 1 (CPU) and M3 wave 1 (ROCm)

### Training compute per milestone

- **Decision**: M1 and M2 run CPU-only; they need no neural training. M3 and M4 train on the local RX 9070 (gfx1201) through ROCm PyTorch, and the CPU path must keep working end to end, with the GPU treated as an accelerator rather than a dependency. Tests run on CPU. A rented GPU (RunPod class) is a fallback only if local ROCm proves unstable in M3/M4.
- **Runner-up**: CPU-only for every milestone. It lost because CPU is about 4–14x slower; that suits M3's 100k sentences (about 11 min/epoch for the network alone) but is slow for M4's multi-million-sentence runs. Remote GPU lost because local ROCm works on current evidence and remote adds a CUDA variant and data transfer.
- **Evidence**: evidence-stack.md § ROCm PyTorch from pip works on this RX 9070 under NixOS without any system ROCm; § Spec-sized model trains ~10–14x faster on the RX 9070 than on the 16-thread CPU; § Remote GPU is available but not needed on current evidence; evidence-pitfalls.md § The ROCm stack runs natively on gfx1201 on this host, with no HSA_OVERRIDE_GFX_VERSION needed; § CPU training is about 4.4x slower than the GPU, and 16 threads on 8 SMT cores is slower than 8; § AMD's official RX 9070 Linux support matrix does not include NixOS
- **Confidence**: medium — benchmarks omit CRF DP and data loading; re-measure in M3 wave 1

### Torch installation and indexes

- **Decision**: One `lattice_scorer/pyproject.toml` with uv extras `cpu` and `rocm`, declared as conflicting, each mapping `torch` through `[tool.uv.sources]` to an `explicit = true` index: `https://download.pytorch.org/whl/cpu` and `https://download.pytorch.org/whl/rocm7.14`. Pin the same torch version (2.15.0) in both. Default development, tests, and CI use `uv sync --extra cpu`. Never let plain `torch` resolve from PyPI (that pulls CUDA wheels). For the ROCm extra, restrict the device packs to gfx1201 (`rocm-sdk-device-gfx1201`) via uv overrides. If M3 wave 1 cannot make that override resolve, accept the full device-pack download for the ROCm extra only.
- **Runner-up**: The `rocm7.2` index (torch 2.14.1, a single 6.2 GB wheel). It lost because it lags the PyPI torch version, is larger, and was not tested on this host, while rocm7.14 with the gfx1201 pack was probed working on the RX 9070.
- **Evidence**: evidence-stack.md § uv supports per-extra CPU vs ROCm torch indexes in pyproject; § ROCm 7.14 torch wheel pulls every GPU device pack unless overridden; § ROCm PyTorch from pip works on this RX 9070 under NixOS without any system ROCm; evidence-pitfalls.md § The official ROCm torch wheel is about 6.2 GB, is not on PyPI, and its versions lag PyPI
- **Confidence**: medium — the uv override for device packs is untested; prove it in M3 wave 1

### Attention backend on ROCm

- **Decision**: The model's attention goes through one shared helper selected by config (`attention_backend: auto | math | fused`). `auto` forces `sdpa_kernel(SDPBackend.MATH)` when running on a ROCm device and uses the default kernels on CPU. Hide the iGPU by setting `ROCR_VISIBLE_DEVICES=0` (or `HIP_VISIBLE_DEVICES=0`) in the training launcher or config.
- **Runner-up**: Trust fused SDPA kernels in the rocm7.14 pip wheel. It lost because the only host test (nixpkgs torch 2.15.0, HIP 7.2) failed with `hipErrorNotSupported` for fused and efficient SDPA and in `nn.TransformerEncoderLayer`. The pip wheel's AOTriton kernels are untested, so M3 wave 1 re-checks this and may relax `auto`.
- **Evidence**: evidence-pitfalls.md § Fused SDPA attention fails on gfx1201; only the MATH backend works; § The iGPU (gfx1036) is exposed as a second HIP device and must be hidden
- **Confidence**: medium

### Training numerics

- **Decision**: On GPU, run the encoders and MLPs under bf16 autocast, and keep the lattice-CRF forward/backward, logsumexp, and the α edge term in fp32. CPU runs stay fp32. Set the torch intra-op thread count from config, defaulting to 8 (physical cores) on this host.
- **Runner-up**: Full fp32 everywhere. It lost on speed: measured fp32 matmul is about 9.7 TFLOPs against about 62 TFLOPs for bf16. Keeping CRF in fp32 protects logsumexp precision and the 1e-4 ONNX parity.
- **Evidence**: evidence-pitfalls.md § FP32 matmul throughput on the RX 9070 is low; bf16/fp16 is about 6x faster; § CPU training is about 4.4x slower than the GPU, and 16 threads on 8 SMT cores is slower than 8
- **Confidence**: medium

### ONNX exporter

- **Decision**: Export with `torch.onnx.export(..., dynamo=True, dynamic_shapes=...)` declaring `L` and `N` as `torch.export.Dim`. Add `onnx` and `onnxscript` to the export dependency group. Verify parity with onnxruntime CPU at 1e-4 and measure latency with `intra_op_num_threads=1`.
- **Runner-up**: The legacy TorchScript exporter (`dynamo=False`, `dynamic_axes`). It lost because on this host it baked a fixed sequence length into a Reshape and failed in onnxruntime at another length.
- **Evidence**: evidence-stack.md § Dynamo ONNX exporter preserves dynamic sequence length; legacy exporter broke it; evidence-pitfalls.md § onnxruntime CPU wheels cover Python 3.11–3.14 but need the same nix-ld fix
- **Confidence**: medium — tested on the encoder only with random weights; M5 wave 1 must export the real `scorer.onnx` with dynamic N early

### Reading normalization rules

- **Decision**: One normalization function, defined by a rule table in config and applied identically to dataset readings and to Mozc dictionary keys at load time. It applies, in order, Mozc `NormalizeReading`: full-width ASCII to half-width ASCII; half-width katakana to full-width katakana; katakana to hiragana by code point (ヴ becomes ゔ, ー kept literally); voiced-sound-mark folding (combining U+3099/U+309A to precomposed). Explicit extra rules: `〜` (U+301C) maps to the same character as `～` (U+FF5E); ヵ becomes か and ヶ becomes け (the dictionary has no ゕ/ゖ keys). No NFKC. No collapsing of ー runs, since keys contain `ーー`. No long-vowel expansion. The function returns a normalized-to-original offset map, because half-width voiced kana fold 2 characters into 1. Spans, truncation points, and test vectors use normalized coordinates, and exports keep the original text.
- **Runner-up**: Plain NFKC plus katakana-to-hiragana on the dataset side only. It lost because NFKC changes 9–12% of inputs in ways Mozc keys do not mirror, and normalizing only one side breaks lookups like `（` against Mozc's `(` key.
- **Evidence**: evidence-similar.md § Mozc's reading-normalization recipe is width fold, kana fold, then voiced-mark fold; § Mozc dictionary readings are hiragana that keep ー and use ゔ; § Sudachi normalizes input with an offset map and collapses prolonged-mark runs; evidence-domain.md § Mozc's own KatakanaToHiragana maps ヴ→ゔ and keeps ー; NormalizeVoicedSoundMark folds combining marks; § Mozc dictionary keys are hiragana with ー, ゔ, and almost no symbols, digits, or number readings
- **Confidence**: medium — measured on head samples; M1 coverage reports validate it

### Digit, symbol, ASCII, and space characters in readings

- **Decision**: Extend spec §5.3 unknown-word nodes. At every start position whose character is not hiragana after normalization (ASCII letters, digits, symbols, full-width punctuation, space), add one 1-character identity pass-through node. Its key is the normalized character and its surface is the original character at that offset, so gold outputs that keep `（` or a space verbatim still match. These nodes have `is_unk=1`, the same fixed lid/rid as other unknown nodes, and a configurable cost defaulting to Mozc's unknown-character cost. No digit runs, kansuji, or kana-to-digit candidates are generated, so the number-conversion veto holds. Rows whose output needs a kana-read number (`ジュウゴ` to `15`) or kana-read Latin (`ケーアールワイ` to `KRY`) that the dictionary lacks get no gold path and are dropped under named reasons. Rows whose reading contains kanji are dropped as a reading/normalization problem.
- **Runner-up**: Filter out every row containing non-kana characters. It lost because 14–34% of head-sample rows contain a character with no Mozc reading, so coverage (SC2) would measure mechanical gaps rather than the model. Both Mozc (`AddCharacterTypeBasedNodes`) and azooKey (`getWiseDicdata`) keep lattices total with identity nodes.
- **Evidence**: evidence-similar.md § Several input symbols have no Mozc reading at all; § Mozc always adds character-type nodes for any character; § azooKey/Zenzai keeps katakana for the model and adds pass-through nodes in its lattice; § Output digits and Latin letters are often read out as kana in the input; § Dataset inputs are not pure katakana; evidence-domain.md § Dataset inputs carry raw ASCII, symbols, half-width kana, kanji leakage, and kana-read numbers whose outputs are digits
- **Confidence**: medium

### Unknown-node costs

- **Decision**: Unknown and identity-node costs are config values. Defaults follow Mozc: 1-character unknown/identity nodes cost 32767 (Mozc's unknown cost), and the §5.3 whole-span katakana node costs Mozc's `kMaxCost/2`. The unknown lid/rid is the `id.def` id for 名詞,一般, recorded in config.
- **Runner-up**: Cost 0 or a hand-tuned constant. It lost because the M2 neural-free baseline must be Mozc-equivalent (spec §7.5, §12 M2), so its unknown penalty should match Mozc's constants.
- **Evidence**: evidence-similar.md § Mozc always adds character-type nodes for any character
- **Confidence**: medium

### Drop-reason taxonomy for coverage reports

- **Decision**: Each dropped row gets exactly one reason, per subset: `length_filter`, `reading_has_kanji`, `number_read_as_kana` (output has more digits than input), `latin_read_as_kana` (output has more Latin letters than input), `oov_or_reading_error` (no gold path otherwise), `normalization_problem` (reserved for any rule-table failure). Checks run in that order; the first match wins.
- **Runner-up**: The spec's three example reasons only (dictionary OOV, reading error, normalization). It lost because number- and Latin-read rows are a predictable 9–19% bucket under the number-conversion veto and would otherwise inflate "OOV".
- **Evidence**: evidence-similar.md § Output digits and Latin letters are often read out as kana in the input; § The prior discriminative kana-kanji work used clean data and names unknown words and numbers as residual failures; evidence-domain.md § Dataset inputs carry raw ASCII, symbols, half-width kana, kanji leakage, and kana-read numbers whose outputs are digits
- **Confidence**: medium

### Dataset loading and provenance

- **Decision**: Load each subset separately with `load_dataset("json", data_files="hf://datasets/Miwa-Keita/zenz-v2.5-dataset/train_wikipedia.jsonl", streaming=True)` (and likewise `train_llm-jp-corpus-v3.jsonl`), pinned to dataset revision `7d9c9ea36347b638a627c1d264da48ebc7eb38aa`. The source label is the file name. Record the dataset revision next to the Mozc SHA in logs and metadata.
- **Runner-up**: The HF `default` config. It lost because it merges both files into one split with no source column, so per-subset reporting would be impossible.
- **Evidence**: evidence-domain.md § zenz-v2.5-dataset is two JSONL files with fields input/output/left_context, single HF config; evidence-similar.md § zenz-v2.5-dataset has exactly two JSONL subsets and three fields; § License wording matches the spec; the card has no machine-readable license field
- **Confidence**: high

### Segmenter

- **Decision**: Implement a simplified segmenter that applies `src/data/rules/segmenter.def` directly: first-match rules over the left node's rid POS and the right node's lid POS from `id.def` (`*` matches one comma field), BOS/EOS always a boundary, default boundary `true`. Do not reproduce the `special_pos.def` id-space extension. Unknown and identity nodes use the fixed unknown POS. Record the source path and these differences in a code comment, as spec §8.2 requires.
- **Runner-up**: A hand-written heuristic (for example, a boundary before every content word). It lost because the 101-rule file is small, pinned, and directly applicable, which keeps the reference closer to what the Rust side can copy.
- **Evidence**: evidence-domain.md § id.def is `id POS-string`, and segmenter.def is NOT in dictionary_oss but in src/data/rules/
- **Confidence**: medium

### sweet-ime JSONL reading form

- **Decision**: The eval JSONL export (spec §9) writes `left_context`, the original katakana `input` exactly as in the dataset, and the gold `output`. It may also write the normalized hiragana reading in a separate field. Normalization stays inside the pipeline.
- **Runner-up**: Export only the normalized hiragana reading. It lost because zenz/AJIMEE-Bench consume katakana input, and benchmark parity needs the same raw input zenz sees.
- **Evidence**: evidence-similar.md § AJIMEE-Bench uses katakana input and multiple acceptable outputs; § azooKey/Zenzai keeps katakana for the model and adds pass-through nodes in its lattice
- **Confidence**: medium

### Spec fix-doc edits (DOCS-AUDIT #10, #11)

- **Decision**: One M1 task edits `lattice_scorer_spec.md`. For #10, §6.1: replace "大部分は CC BY-SA 4.0" with the per-file licenses (`train_wikipedia.jsonl` CC BY-SA 4.0; `train_llm-jp-corpus-v3.jsonl` ODC-BY plus Common Crawl terms, about 89% of bytes); name the two files and the fields `input`/`output`/`left_context` (nullable); state that the input contains symbols, digits, and spaces; and reword the reading-tool sentence to "built using MeCab, ipadic-NEologd and jaconv (per the dataset card acknowledgments)". For #11, §3 and §8.2: state that `segmenter.def` lives at `src/data/rules/segmenter.def`, not in `dictionary_oss`, and note the optional 6th `SPELLING_CORRECTION` column. Set the DOCS-AUDIT rows' planned field to the task id when planned.
- **Runner-up**: Leave the license sentence as is, per evidence-similar.md (which calls the wording correct). It lost because evidence-domain.md quantifies that the ODC-BY file is about 89% of bytes, so "大部分は CC BY-SA 4.0" is wrong by volume. The two files conflict; the measured source wins.
- **Evidence**: evidence-domain.md § License per card — Wikipedia file CC BY-SA 4.0; llm-jp file ODC-BY + Common Crawl ToU; the latter is ~89% of bytes; § id.def is `id POS-string`, and segmenter.def is NOT in dictionary_oss but in src/data/rules/; evidence-similar.md § License wording matches the spec; the card has no machine-readable license field; § The spec's "MeCab + ipadic-NEologd + jaconv" reading claim is only implied by the card
- **Confidence**: high

### Checkpoint and resume

- **Decision**: `train.py` saves checkpoints (model, optimizer, RNG states, step, config, Mozc SHA, dataset revision, subsets) at a configurable interval and resumes from the latest one. This is required from M3 on.
- **Runner-up**: Checkpoint only at the end of a run. It lost because there are open gfx1201 instability reports (intermittent failures, memory access faults) on an AMD-unsupported distro, and spec §13 already requires seed/config/dictionary logging.
- **Evidence**: evidence-pitfalls.md § Known RDNA4 instability reports exist for ROCm PyTorch; § AMD's official RX 9070 Linux support matrix does not include NixOS
- **Confidence**: medium

## For the planner

- **Wave-1 blockers**: Program/M1 wave 1: (1) An environment task: add `flake.nix`/`flake.lock` with a `buildFHSEnv` devShell, then `nix develop -c uv sync --extra cpu` in `lattice_scorer/` and `nix develop -c uv run python -c "import torch, onnxruntime, datasets"`. It must fail loudly, never pass by skipping. (2) The pinned Mozc fetch with per-file sha256, plus a loader that parses all 10 dictionary files (5/6 columns), the 2672×2672 connection matrix (`rid_prev * N + lid_next`, cost(0,0)=0), and `id.def`. (3) Per-file streaming access to both dataset subsets at the pinned revision. (4) Normalization plus identity nodes measured on a few thousand rows per subset, with the drop taxonomy; the normalization and pass-through decisions are medium-confidence and M1 coverage is their test. M2 wave 1: a batched log-space forward/Viterbi/marginals checked against brute force on hand-made lattices, including a timing check of the batched forward (the per-sample-loop evidence is low confidence). M3 wave 1: `uv sync --extra rocm` with the gfx1201-only override, `torch.cuda.is_available()` on the RX 9070 with the iGPU hidden, and the attention helper re-checked (MATH vs fused) on the pip wheel. Then re-benchmark CPU vs GPU with the real CRF and data loader. M5 wave 1: dynamo export of the real `scorer.onnx` with dynamic L and N, checked for 1e-4 parity at several L and N.
- **Walking skeleton**: M1: fetch the pinned Mozc files, load the dictionary, normalize one dataset reading, build its lattice (dictionary nodes, §5.3 unknown nodes, identity nodes, top-k pruning), find the gold-path DAG against the output, and write a per-subset coverage and drop-reason report for a few thousand rows of each subset, all driven by `configs/*.yaml`. Each later milestone extends this chain: M2 adds neural-free scores, CRF, Viterbi, and eval; M3 adds encoders and training; M4 scales data and completes §9 metrics; M5 adds export and test vectors.
- **Pitfalls → tasks**: nix-ld/libstdc++ loader failure → M1 environment task (buildFHSEnv devShell per user ruling; never hard-code a `/nix/store` path in the repo). Plain `torch` pulling CUDA wheels, or the ROCm wheel bloating every task worktree by GB → M1 pyproject task (explicit indexes, CPU extra by default; ROCm extra opt-in, added and proven in M3 wave 1). Mozc raw files carrying no integrity guarantee → M1 fetch-script task (sha256 manifest). `segmenter.def` at the wrong path → M1 fetch-script task and M2 segmenter task. 6th-column dictionary rows → M1 loader task. Connection index orientation (row = rid_prev) → M1 loader task, plus a brute-force test against known pairs. ヵ/ヶ/〜/ー-run normalization traps and the offset map → M1 normalization task. A coverage report distorted by symbols and number-read rows → M1 lattice (identity nodes) and coverage (taxonomy) tasks. Stream-head sampling bias (dataset files are ordered) → M1 sampling task: use a seeded buffered shuffle or a stride, and state the method in the report. A per-sample Python DP loop serializing GPU batches → M2 CRF task (batched by end position, fp32). iGPU enumerated as device 1 → M3 training launcher/config. Fused SDPA `hipErrorNotSupported` → M3 model task (attention helper). Thread oversubscription (16 SMT threads slower than 8) → M3 training config, and the M4 latency eval (`intra_op_num_threads=1`). bf16 hurting logsumexp → M3 training loop (CRF in fp32). ROCm crashes mid-run → M3 `train.py` checkpoint/resume. `/opt/rocm` absent or `amdgpu.ids` warnings with the pip ROCm wheel, and `/dev/kfd`/`/dev/dri`/`/sys` visibility inside the buildFHSEnv sandbox → M3 wave-1 ROCm smoke task (run inside `nix develop`; add `libdrm` to the FHS env if needed). Legacy exporter breaking dynamic shapes → M5 export task (dynamo). Spec fact errors → M1 fix-doc task for DOCS-AUDIT #10/#11.

## User rulings

- 2026-12-13 Python interpreter source on NixOS: user proposed "devshellを構成しbuildFHSEnvで環境を組成する方がレポジトリを利用する他の人の再現性上良い気がするがどうだろうか" and then ruled "1" (flake devShell built with buildFHSEnv, nixpkgs pinned by flake.lock, uv manages Python and packages inside it, no host change, no charter correction). Decision "Python interpreter source on NixOS" revised accordingly.

## Still unknown

- Dataset license handling before distributing trained models (spec §6.1) — NEEDS-USER, deferred by the charter until distribution, which is outside this program; carry forward unchanged.
- Lattice-construction parity with sweet-ime, and comparing sweet-ime's score to model marginals (spec §10.4) — NEEDS-USER, deferred by the charter to benchmarking, outside this program. Identity pass-through nodes and the normalization function added here widen the parity surface; record both in export metadata.
- Real-scale throughput with the lattice-CRF and data pipeline included (benchmarks covered the network only) — wave-1 spike in M2 (CPU) and M3 (GPU).
- Whether the rocm7.14 pip wheel's fused SDPA works on gfx1201, and whether a uv override can restrict device packs — wave-1 spike in M3.
- Behaviour of the pip ROCm wheel without `/opt/rocm` and `amdgpu.ids` on NixOS — wave-1 spike in M3.
- True subset-wide rates of ASCII, digit, and kanji-leak rows (evidence came from file heads only) — measured by the M1 coverage report.
- The dataset card claims about 190M pairs while datasets-server estimates about 128.7M — accept risk; M4 sizing uses streamed counts.
- Exact `id.def` id for the unknown-node POS (名詞,一般) and Mozc's `kMaxCost` value at the pinned SHA — resolve during the M1 loader task from the pinned files.
