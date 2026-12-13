# Evidence — stack

<!-- Written by one researcher role. Consumed by the decider. -->

Dimension: stack
Questions assigned: 学習の計算資源: NixOS 上で RDNA4（RX 9070 系）に ROCm 版 PyTorch が使えるか、CPU のみで M3/M4 が現実的な時間で終わるか、外部 GPU が必要か（ユーザー回答 3d）。; Python 3.11/3.12 と PyTorch・onnxruntime の wheel 対応、NixOS で manylinux wheel が動くか。

Probe environment (all throwaway, under `/tmp/claude-1000/s/927804971520/scratchpad/stack-probe`, `UV_CACHE_DIR` in the same dir, `UV_PYTHON_DOWNLOADS=never`): NixOS 26.11 (`nixos-version` → 26.11.20261208.4d32be5), AMD Ryzen 7 9800X3D (8C/16T, AVX-512), RX 9070 reported by KFD as `gfx_target_version 120001` (= gfx1201) plus an iGPU at `100306` (= gfx1036). No system ROCm (`rocminfo` absent), no nix-ld. Benchmark scripts: `/tmp/claude-1000/s/927804971520/scratchpad/stack-scripts/bench.py`, `bench_gpu.py`, `bench2.py`.

## Finding: ROCm PyTorch from pip works on this RX 9070 under NixOS without any system ROCm

- **Claim**: Installing `torch==2.15.0+rocm7.14` plus `rocm`, `rocm-sdk-core`, `rocm-sdk-libraries`, `rocm-sdk-device-gfx1201` (all 7.14.1, `--no-deps`) from `https://download.pytorch.org/whl/rocm7.14` into a venv on the NixOS system Python 3.14 gave `torch.version.hip` 7.14.60850, `torch.cuda.is_available()` True, device 0 `AMD Radeon RX 9070` `gfx1201`; the only host addition needed was `LD_LIBRARY_PATH` pointing at a Nix `gcc-16.2.0-lib/lib` for `libstdc++.so.6`.
- **Source**: command run: `./rvenv/bin/python -I -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).gcnArchName)"` → `2.15.0+rocm7.14 7.14.60850`, `avail True 2`, `0 AMD Radeon RX 9070 gfx1201`, `1 AMD Radeon Graphics gfx1036`
- **Confidence**: high
- **Why it matters here**: Answers 3d directly: local GPU training for M3/M4 is feasible today; the remaining work is packaging (uv config + libstdc++ on NixOS), not hardware support. `/dev/kfd` is world-rw (`crw-rw-rw- root render`), so no group change was needed.

## Finding: Spec-sized model trains ~10–14x faster on the RX 9070 than on the 16-thread CPU

- **Claim**: A proxy of the spec §7 model (char embedding V=8000, d_model=256, 6 layers, 4 heads, FFN 1024, span MLP over 200 candidate nodes; 7.6M params) with AdamW at L=64, B=64 ran 0.42–0.44 s/step on CPU (~150 sent/s, 8 threads default; 16 threads was slower at 0.66–0.72 s/step) and 0.031–0.045 s/step on the RX 9070 (~1,400–2,070 sent/s; B=256 → ~2,100 sent/s).
- **Source**: commands run: `bench.py 64` on `torch 2.15.0+cpu` → `causal=False ... step=0.429s sent/s=149 100k-epoch-min=11.2`, `causal=True ... step=0.424s sent/s=151`; 16-thread run → `step=0.724s sent/s=88`; `bench_gpu.py 64 64` with `HIP_VISIBLE_DEVICES=0` → `causal=False step=0.045s sent/s=1417`, `causal=True step=0.031s sent/s=2069`; `bench_gpu.py 64 256` → `sent/s=2072`/`2152`
- **Confidence**: medium
- **Why it matters here**: For M3 (100k sentences) one epoch is ~11 min on CPU vs ~1 min on GPU for the network alone, so M3 is feasible on CPU-only (tens of epochs ≈ hours); at M4 scale CPU costs ~1.9 h per million sentences per epoch vs ~8–12 min on GPU. Caveat: the proxy omits the lattice-CRF forward DP (§8.1), data loading, and the real vocab size, so real steps will be slower; treat as lower bounds and relative ratio.

## Finding: uv-managed CPython does not run on this host (no nix-ld)

- **Claim**: `~/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/bin/python3` and `uv run --no-project --python 3.12 ...` fail with "Could not start dynamically linked executable ... NixOS cannot run dynamically linked executables intended for generic linux environments"; `/lib64/ld-linux-x86-64.so.2` is NixOS's `stub-ld`, and nix-ld is not installed.
- **Source**: commands run: direct exec of the uv interpreter; `uv run --no-project --python 3.12 python -c ...`; `readlink -f /lib64/ld-linux-x86-64.so.2` → `...-stub-ld-x86_64-unknown-linux-musl`; nix.dev stub-ld page https://nix.dev/permalink/stub-ld (nix-ld via `programs.nix-ld.enable = true;` + `programs.nix-ld.libraries`, then `nixos-rebuild switch` and re-login; alternatives: nixpkgs package, autoPatchelf, buildFHSEnv, steam-run)
- **Confidence**: high
- **Why it matters here**: Corrects the charter assumption "uv 管理の 3.11/3.12 を使う想定": as-is, uv-managed interpreters are unusable. Options are (a) enable nix-ld system-wide (user action, needs `nixos-rebuild`), or (b) point uv at a Nix-provided interpreter (`uv venv --python /nix/store/...python3-3.12.16/bin/python3`, `UV_PYTHON_DOWNLOADS=never`). Side note: `uv run --python 3.12` auto-downloaded 3.12.16 during this probe and repointed the `cpython-3.12` symlink; it was uninstalled and the symlink restored to 3.12.13.

## Finding: manylinux wheels (torch, onnxruntime, pyarrow) import on NixOS only with libstdc++ on the loader path

- **Claim**: In a venv on Nix-built Python 3.14.10, `import torch` (2.15.0+cpu), `import onnxruntime` (1.32.0) and `import pyarrow` (26.0.1, via `datasets` 5.2.0) all fail with `ImportError: libstdc++.so.6: cannot open shared object file`, and all succeed with only `LD_LIBRARY_PATH=<nix gcc-16.2.0-lib>/lib`; a 32-bit `libstdc++` from another gcc store path gave `wrong ELF class: ELFCLASS32`.
- **Source**: commands run in `stack-probe/venv`: `python -I -c "import torch"` → libstdc++ error; `LD_LIBRARY_PATH=/nix/store/3r57nrabqka34f0rscv7i167sivz3fly-gcc-16.2.0-lib/lib python -I -c "import torch,onnxruntime"` → ok; `... import datasets,pyarrow` → `5.2.0 26.0.1`
- **Confidence**: high
- **Why it matters here**: Every M1–M5 command (tests, train, eval, export) depends on this. The project needs a reproducible way to supply libstdc++ (nix-ld with `stdenv.cc.cc.lib`, or a `shell.nix`/flake devShell exporting `LD_LIBRARY_PATH`), not a hard-coded store path. Store hashes differ per machine/nixpkgs rev.

## Finding: Wheel availability for Python 3.11/3.12 is complete for every required package

- **Claim**: PyPI `torch` 2.15.0 (`requires_python >=3.11`) ships cp311–cp315 `manylinux_2_28_x86_64`; `onnxruntime` 1.32.0 (`>=3.11`) ships cp311–cp314 manylinux_2_28; `datasets` 5.2.0 is `py3` (`>=3.10.0`); the PyTorch CPU index has `torch-2.15.0+cpu` cp311–cp315; the ROCm indexes have `torch-2.14.1+rocm7.2` cp310–cp315 and `torch-2.15.0+rocm7.14`/`+rocm10.0` cp311–cp315, all manylinux_2_28; host glibc is 2.44.
- **Source**: `curl https://pypi.org/pypi/{torch,onnxruntime,datasets}/json`; `curl https://download.pytorch.org/whl/torch/` filename listing; `ldd --version` → GNU libc 2.44
- **Confidence**: high
- **Why it matters here**: `requires-python = ">=3.11"` with either 3.11 or 3.12 resolves; Python version is not the constraint. Note `onnxruntime` 1.32.0 also requires `>=3.11`, so 3.10 is out anyway. The binding issue on this host is the interpreter/loader (previous findings), not tags.

## Finding: ROCm 7.14 torch wheel pulls every GPU device pack unless overridden

- **Claim**: `torch-2.15.0+rocm7.14` metadata declares `Requires-Dist: rocm[device-all,libraries]==7.14.*` and `triton-rocm~=3.9.0`; a dry-run `uv pip install --index-url .../rocm7.14 torch` resolves 39 packages including 24 `rocm-sdk-device-gfx*` wheels; installing only the gfx1201 device pack with `--no-deps` worked (venv 5.5 GB). The older `torch-2.14.1+rocm7.2` cp312 wheel is a single 6.22 GB file (Content-Length 6224872823) vs 1.73 GB for the rocm7.14 torch wheel.
- **Source**: `curl https://download.pytorch.org/whl/rocm7.14/torch-2.15.0%2Brocm7.14-cp312-cp312-manylinux_2_28_x86_64.whl.metadata`; `uv pip install --dry-run --index-url https://download.pytorch.org/whl/rocm7.14 torch` → `Resolved 39 packages`; `curl -sI` on both wheels
- **Confidence**: high
- **Why it matters here**: A `uv sync` with plain `torch` from the rocm7.14 index will download all device packs. Restricting to gfx1201 inside a uv project (e.g. `override-dependencies`) is untested; the decider should either accept the larger download or have wave 1 prove an override.

## Finding: AMD lists RX 9070 support in ROCm 7.2.1 (Ubuntu/RHEL only); NixOS is not an AMD-supported OS

- **Claim**: AMD's Radeon Linux compatibility matrix lists RX 9070 / 9070 XT under ROCm 7.2.1 with supported OSes Ubuntu 24.04.4 HWE, Ubuntu 22.04.5 HWE and RHEL 10.1, and PyTorch 2.9.1 as "Official production support"; NixOS is not listed. The `download.pytorch.org/whl/rocm7.14` index publishes a `rocm-sdk-device-gfx1201` package.
- **Source**: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html; `curl https://download.pytorch.org/whl/rocm7.14/` package listing
- **Confidence**: medium
- **Why it matters here**: gfx1201 is an AMD-targeted architecture, so the working probe is not a hack (no `HSA_OVERRIDE_GFX_VERSION` needed), but NixOS support is community-only; failures will not get vendor help. The AMD page version and the PyTorch index (7.14, 10.0) disagree on currency, so the matrix page may be stale.

## Finding: nixpkgs has ROCm 7.2.4 with gfx1201 and a cached torchWithRocm only for Python 3.13/3.14

- **Claim**: At the host's nixpkgs rev 4d32be5, `rocmPackages.clr` is 7.2.4 with `gpuTargets` including `gfx1200`, `gfx1201`; `python3{13,14}Packages.torchWithRocm` (2.15.0), `torch` and `onnxruntime` (1.27.1) are in cache.nixos.org, while the `python312Packages` equivalents are not cached (would build from source) and `python311Packages` does not evaluate; the `python311`/`python312` interpreters themselves are cached (3.11.18, 3.12.16).
- **Source**: `nix eval --raw nixpkgs#rocmPackages.clr.version` → 7.2.4; `nix eval --json nixpkgs#rocmPackages.clr.gpuTargets`; `nix path-info --store https://cache.nixos.org <outPath>` for each attr
- **Confidence**: high
- **Why it matters here**: A pure-Nix stack would push the project to Python 3.13+ and away from uv-resolved deps, conflicting with the charter's uv constraint; the realistic use of nixpkgs is only to provide the interpreter and libstdc++, with uv managing packages from PyPI/PyTorch indexes.

## Finding: uv supports per-extra CPU vs ROCm torch indexes in pyproject

- **Claim**: uv's PyTorch guide documents `[[tool.uv.index]]` entries with `explicit = true` for `https://download.pytorch.org/whl/cpu` and `.../whl/rocm7.2`, `[tool.uv.sources]` mapping `torch` per extra, and `[tool.uv] conflicts = [[{ extra = "cpu" }, { extra = "rocm" }]]`, selected with `uv sync --extra cpu|rocm`; ROCm additionally sources `pytorch-triton-rocm`/`triton-rocm` from the PyTorch index.
- **Source**: https://docs.astral.sh/uv/guides/integration/pytorch/
- **Confidence**: high
- **Why it matters here**: Lets one `lattice_scorer/pyproject.toml` serve CPU-only CI/tests and ROCm training on this host; the guide's example is rocm7.2, so moving to rocm7.14 (split SDK packages) needs its own resolution check.

## Finding: Dynamo ONNX exporter preserves dynamic sequence length; legacy exporter broke it

- **Claim**: Exporting the 6-layer `nn.TransformerEncoder` with `torch.onnx.export(..., dynamic_axes={"x":{1:"L"}}, dynamo=False)` produced a graph that failed in onnxruntime 1.32.0 at L=10 (`Reshape_4 ... Input shape:{10,1,256}, requested shape:{20,4,64}`); with `dynamo=True, dynamic_shapes={"x":{1:Dim("L")}}` (needs `onnx` + `onnxscript`) it ran at L=10/20/40 with single-thread p50 0.55/1.01/1.83 ms and max |torch − ort| = 9.5e-07.
- **Source**: commands run: `bench.py` (legacy) → ORT Reshape error; `bench2.py` (dynamo) → `ort 1-thread L=10 p50=0.55ms ... L=40 p50=1.83ms`, `max|torch-ort| 9.5367431640625e-07`
- **Confidence**: medium
- **Why it matters here**: M5 requires dynamic axes L, N and 1e-4 parity (§10.2), and eval needs CPU single-thread latency; the dev dependency set should include `onnx` and `onnxscript`, and the exporter choice matters. Measured on the encoder only, random weights.

## Finding: Remote GPU is available but not needed on current evidence

- **Claim**: RunPod lists on-demand pods at RTX 4090 $0.89/hr, RTX 5090 $1.39/hr, A100 PCIe $2.09/hr, L4 $0.69/hr (Community Cloud lower, e.g. RTX 4090 $0.34/hr).
- **Source**: https://www.runpod.io/pricing
- **Confidence**: medium
- **Why it matters here**: A fallback if local ROCm regresses; costs a CUDA index variant and data transfer of the streamed dataset/shards, so it only pays off if local GPU training proves unstable. Prices change frequently.

## Assigned questions — answers

- 学習の計算資源: NixOS 上で RDNA4（RX 9070 系）に ROCm 版 PyTorch が使えるか、CPU のみで M3/M4 が現実的な時間で終わるか、外部 GPU が必要か（ユーザー回答 3d）。 → Yes: `torch 2.15.0+rocm7.14` from download.pytorch.org/whl/rocm7.14 with `rocm-sdk-device-gfx1201` detected and trained on the RX 9070 (gfx1201) on this NixOS host with no system ROCm, needing only libstdc++ on the loader path (probe commands above). CPU-only is viable for M3 (~11 min/epoch per 100k sentences for the network alone, ~150 sent/s on 8 threads) but ~10–14x slower than the GPU (~1,400–2,100 sent/s), so M4 at multi-million scale is far more practical on the local GPU. External GPU is not required on current evidence; RunPod-class rental (https://www.runpod.io/pricing) is a fallback. Caveat: benchmark excludes lattice-CRF DP and data pipeline cost.
- Python 3.11/3.12 と PyTorch・onnxruntime の wheel 対応、NixOS で manylinux wheel が動くか。 → All required wheels exist for cp311 and cp312 (torch 2.15.0 cp311–cp315 on PyPI/CPU/ROCm indexes, onnxruntime 1.32.0 cp311–cp314, datasets py3; all manylinux_2_28, host glibc 2.44). On NixOS they run only with libstdc++ supplied (`LD_LIBRARY_PATH` to a Nix gcc lib, or nix-ld); moreover uv-managed CPython 3.11/3.12 binaries themselves do not start on this host without nix-ld (stub-ld), so the interpreter must come from nixpkgs (python311 3.11.18 / python312 3.12.16 cached) or nix-ld must be enabled (https://nix.dev/permalink/stub-ld).

## Dead ends

- AMD ROCm 7.14 announcement blog (https://rocm.blogs.amd.com/ecosystems-and-partners/rocm-7.14-blog/README.html) and latest release notes (https://rocm.docs.amd.com/en/latest/_sources/about/release-notes.md) — neither names RX 9070/gfx1201 as supported hardware; the GPU tables load from external data not rendered; support was instead established by the live probe and the index's `rocm-sdk-device-gfx1201` package.
- Exact sizes of `rocm-sdk-*` 7.14.1 wheels — HEAD and PEP 691 JSON queries returned nothing usable; total installed footprint measured instead (5.5 GB venv with gfx1201 only).
- uv-managed Python 3.12 probe — cannot run on this host (stub-ld); used Nix system Python 3.14 for the wheel probes, so cp311/cp312-specific import was not executed (only tag availability verified).
- ROCm 7.2 monolithic wheel (6.2 GB) and nixpkgs `torchWithRocm` — not installed/tested to keep downloads bounded.
- CPU 16-thread training — slower than the default 8 threads (SMT), not a speedup path.
