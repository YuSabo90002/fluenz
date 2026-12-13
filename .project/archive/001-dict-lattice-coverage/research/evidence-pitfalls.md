# Evidence — pitfalls

<!-- Written by one researcher role. Consumed by the decider. -->

Dimension: pitfalls
Questions assigned: 学習の計算資源: NixOS 上で RDNA4（RX 9070 系）に ROCm 版 PyTorch が使えるか、CPU のみで M3/M4 が現実的な時間で終わるか、外部 GPU が必要か（ユーザー回答 3d）。; Python 3.11/3.12 と PyTorch・onnxruntime の wheel 対応、NixOS で manylinux wheel が動くか。

Host probes were read-only (no install, no system or repo change). The GPU and CPU probes ran from the scratchpad using Python environments that were already in the Nix store, with `python3 -I`.

## Finding: uv-managed CPython cannot start on this host today (nix-ld is not enabled)

- **Claim**: `/lib64/ld-linux-x86-64.so.2` on this host is a symlink to NixOS `stub-ld`, and `NIX_LD` / `NIX_LD_LIBRARY_PATH` are empty. Running the uv-managed `~/.local/share/uv/python/cpython-3.12-linux-x86_64-gnu/bin/python3.12` prints "Could not start dynamically linked executable ... NixOS cannot run dynamically linked executables intended for generic linux environments out of the box" and exits. Its ELF interpreter is `/lib64/ld-linux-x86-64.so.2`.
- **Source**: commands run on host: `ls -la /lib64/ld-linux-x86-64.so.2`, `echo $NIX_LD`, running the uv python binary, `readelf -l` on it; https://nix.dev/permalink/stub-ld
- **Confidence**: high
- **Why it matters here**: The charter assumes uv-managed 3.11/3.12, and evidence-codebase.md lists them as "available". In fact none of them run, so the first `uv sync` / `uv run` of M1 fails. Before any task Verify can run, the user must enable `programs.nix-ld.enable = true` (plus libraries), or the plan must use a Nix-provided interpreter.

## Finding: The NixOS fix for manylinux wheels is nix-ld with the C++ runtime and zlib, without a global LD_LIBRARY_PATH

- **Claim**: NixOS guidance says to enable `programs.nix-ld.enable = true;`, list the libraries under `programs.nix-ld.libraries` (the pydevtools sample lists the C++ runtime `stdenv.cc.cc.lib`, zlib, OpenSSL, libffi and glibc), then `nixos-rebuild switch` and log in again. The guidance warns against `LD_LIBRARY_PATH` because it "overrides the RPATH of correctly-built Nix programs". The Python wiki gives `libstdc++.so.6` load errors from precompiled wheels as the typical symptom and nix-ld as the fix. Even with nix-ld, one forum user hit the same `libstdc++` error when importing torch.
- **Source**: https://nix.dev/permalink/stub-ld ; https://wiki.nixos.org/wiki/Python ; https://pydevtools.com/handbook/how-to/how-to-use-uv-on-nixos/ ; https://wiki.nixos.org/wiki/Python_quickstart_using_uv ; NixOS Discourse search results (poetry2nix torch libstdc++ report)
- **Confidence**: high
- **Why it matters here**: The torch, onnxruntime and numpy manylinux wheels all link `libstdc++`. Enabling nix-ld is a system change that only the user can make (the charter has no host-mutation scope). Planning needs a wave-1 smoke task (`uv run python -c "import torch, onnxruntime"`) that fails loudly if the user has not done it.

## Finding: The ROCm stack runs natively on gfx1201 on this host, with no HSA_OVERRIDE_GFX_VERSION needed

- **Claim**: The nixpkgs `rocminfo-7.2.3` (already in the Nix store) reports "ROCk module is loaded", agent `gfx1201` "AMD Radeon RX 9070", and a second agent `gfx1036` (the Ryzen 7 9800X3D iGPU). In the KFD topology, `gfx_target_version` is 120001. `/dev/kfd` and `/dev/dri/renderD*` are mode 0666, so the user can open them without being in the `render` group. An existing nixpkgs ROCm torch 2.15.0 (HIP 7.2) env shows `torch.cuda.is_available() == True` with `device_count == 2`. Device 0 is the RX 9070 (gfx1201) and device 1 is the iGPU (gfx1036).
- **Source**: commands run on host: `/nix/store/...-rocminfo-7.2.3/bin/rocminfo`, `cat /sys/class/kfd/kfd/topology/nodes/*/properties`, `ls -l /dev/kfd /dev/dri`, torch probe via `/nix/store/6g7niz1721lrnyhnjxrcmlp9lhmmqs0r-python3-3.14.10-env/bin/python3`
- **Confidence**: high
- **Why it matters here**: The "does ROCm work on RDNA4 on NixOS" question resolves to yes for the kernel/driver and the nixpkgs HIP runtime. The common gfx override hack is not needed. Only the RX 9070 is a usable training target, so device selection matters (next finding).

## Finding: The iGPU (gfx1036) is exposed as a second HIP device and must be hidden

- **Claim**: Without device filtering, torch on this host sees 2 HIP devices, one of them the gfx1036 iGPU. With `HIP_VISIBLE_DEVICES=0`, `device_count` is 1. ROCm docs say `ROCR_VISIBLE_DEVICES` (runtime-wide, recommended on Linux) or `HIP_VISIBLE_DEVICES` (HIP-only) choose which GPUs an application sees. AMD's Radeon limitations page notes "common errors when running ROCm on Radeon multi-GPU configuration".
- **Source**: host torch probe with and without `HIP_VISIBLE_DEVICES=0`; https://rocm.docs.amd.com/en/latest/reference/environment-variables/index.html (via search result summary of the GPU isolation / env-variable pages); https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/limitations/limitationsrad.html
- **Confidence**: medium
- **Why it matters here**: The training config or launcher should pin the dGPU (for example `ROCR_VISIBLE_DEVICES=0`). Otherwise device enumeration, `.cuda()` defaults or multi-device code paths may land on an unsupported iGPU. Confidence is medium because I did not observe an actual iGPU-induced crash.

## Finding: Fused SDPA attention fails on gfx1201; only the MATH backend works

- **Claim**: On this host (nixpkgs torch 2.15.0, HIP 7.2, RX 9070), `F.scaled_dot_product_attention` forward+backward and `nn.TransformerEncoderLayer` forward+backward fail with `torch.AcceleratorError: CUDA error: operation not supported` (`hipErrorNotSupported`). With an explicit backend, `EFFICIENT_ATTENTION` fails the same way and `FLASH_ATTENTION` reports "No available kernel". `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1` does not help. Forcing `sdpa_kernel(SDPBackend.MATH)` makes the transformer layer train. Linear, LayerNorm, dropout, `nn.MultiheadAttention` and `logsumexp` backward work. An AMD ROCm blog says PyTorch SDPA (CK/AOTriton) on RDNA is experimental and not officially supported.
- **Source**: host torch probe (scripts run from the scratchpad against `/nix/store/6g7niz1721lrnyhnjxrcmlp9lhmmqs0r-python3-3.14.10-env`); https://rocm.blogs.amd.com/software-tools-optimization/comfyui-fa-backends/README.html (via search result)
- **Confidence**: high
- **Why it matters here**: Spec §7's character Transformer encoders crash on the GPU unless the code forces the MATH SDPA backend or uses `nn.MultiheadAttention`. A shared helper or config switch for this belongs in the model task. I tested only the nixpkgs build. The official `rocm7.2` wheel may ship different AOTriton kernels; that is untested.

## Finding: The official ROCm torch wheel is about 6.2 GB, is not on PyPI, and its versions lag PyPI

- **Claim**: `torch-2.14.1+rocm7.2-cp312-...-manylinux_2_28_x86_64.whl` has content-length 6,224,872,823 bytes. The CPU wheel `torch-2.14.1+cpu` has 196,253,677. The `download.pytorch.org/whl/rocm7.2` index tops out at torch 2.14.1 (cp310–cp314 wheels, manylinux_2_28), while PyPI's latest torch is 2.15.0. uv docs say that on Linux a plain `uv add torch` installs CUDA builds. A ROCm index must be declared with `explicit = true` and wired through `[tool.uv.sources]` (with `pytorch-triton-rocm` also from that index), using `sys_platform` markers.
- **Source**: `curl -sIL` on both wheel URLs; https://download.pytorch.org/whl/rocm7.2/torch/ ; https://pypi.org/pypi/torch/json ; https://docs.astral.sh/uv/guides/integration/pytorch/
- **Confidence**: high
- **Why it matters here**: Unpinned `torch` silently pulls CUDA wheels plus NVIDIA dependencies, which are useless on this AMD-only host. A ROCm lock can drift against PyPI pins. A ROCm wheel bloats every fresh venv/worktree and uv cache by about 6 GB, which also hits per-task worktree builds. A CPU index for tests/CI and a separate opt-in ROCm extra avoid this.

## Finding: AMD's official RX 9070 Linux support matrix does not include NixOS

- **Claim**: AMD's Radeon native-Linux matrix lists the RX 9070 under ROCm 7.2.1 with supported distros Ubuntu 24.04.4 / 22.04.5 HWE and RHEL 10.1. PyTorch 2.9.1 has "Official production support". NixOS is not listed. The NixOS AMD GPU wiki notes that ROCm is not installed in `/opt/rocm` (software with hard-coded paths needs a tmpfiles symlink) and that torch prints `(null): No such file or directory` without `amdgpu.ids` (fixed with a symlink to `/opt/amdgpu/share/libdrm/amdgpu.ids`).
- **Source**: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html ; https://wiki.nixos.org/wiki/AMD_GPU
- **Confidence**: high
- **Why it matters here**: GPU training on this host runs on an unsupported distro. Failures would have no vendor support, so the plan should keep a CPU path that works and treat the GPU as an accelerator, not a dependency. On this host `/opt/rocm` is absent (`ls /opt/rocm` fails), so a pip ROCm wheel that expects it may misbehave. That is untested.

## Finding: Known RDNA4 instability reports exist for ROCm PyTorch

- **Claim**: AMD's Radeon limitations pages list "intermittent script failure ... while running PyTorch training and inference workloads" on the Radeon AI PRO R9700 (gfx1201) for 7.1.1, and "GPU memory access fault errors" for QLoRA fine-tuning with ROCm PyTorch on the R9700 for 7.2.1. A Framework forum report ties a ROCm PyTorch memory access fault to the kernel version (fixed by rolling back to 6.17.8). This host runs kernel 6.18.67.
- **Source**: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/limitations/limitationsrad.html ; search results for docs-7.1.1 limitations and https://community.frame.work/t/issues-with-pytorch-on-framework-13-gpu/78711 ; `uname -r`
- **Confidence**: medium
- **Why it matters here**: Long M4 runs on the GPU may crash mid-run. Training needs checkpoint/resume (also required for spec §13 reproducibility) so a crash costs minutes, not the run. The R9700 is the same gfx1201 die family; the RX 9070 itself is not named in these issues.

## Finding: FP32 matmul throughput on the RX 9070 is low; bf16/fp16 is about 6x faster

- **Claim**: On this host (nixpkgs torch 2.15.0 ROCm, `HIP_VISIBLE_DEVICES=0`), 4096×4096 matmul measured about 9.7 TFLOPs in fp32 versus about 62 TFLOPs in bf16 and fp16.
- **Source**: host torch probe (timed 20 matmuls per dtype after warm-up)
- **Confidence**: medium
- **Why it matters here**: If M3/M4 use the GPU, mixed precision (bf16 autocast) is the main speed lever. CRF forward in log space should stay in fp32 to avoid logsumexp precision loss, which matters for the 1e-4 ONNX parity in M5. This is a single microbenchmark, hence medium.

## Finding: CPU training is about 4.4x slower than the GPU, and 16 threads on 8 SMT cores is slower than 8

- **Claim**: The CPU is an AMD Ryzen 7 9800X3D (8 cores / 16 threads, AVX-512 including bf16). Torch defaults to 16 intra-op threads. A 10.6M-param 6-layer Transformer encoder (d=384, B=64, L=40, AdamW) took 0.593 s/step with 16 threads, 0.367 s/step with 8 threads, and 0.083 s/step on the RX 9070 in fp32 (MATH SDPA).
- **Source**: host torch benchmark; `lscpu`; `torch.__config__.parallel_info()`; https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html (OMP_NUM_THREADS / affinity guidance)
- **Confidence**: medium
- **Why it matters here**: Thread oversubscription from the default thread count is a live trap on this host: training should set `torch.set_num_threads(8)` / `OMP_NUM_THREADS=8` and account for DataLoader workers. By extrapolation (an inference), the encoder alone on CPU at 0.37 s per 64 samples is about 1.6 h per 1M samples per epoch. That is feasible for M3's ~100k-sample subset, but slow for M4 full-dataset training. The candidate encoder, lattice construction and CRF cost are excluded.

## Finding: A per-sample Python-loop lattice DP is cheap at small scale but serializes the batch

- **Claim**: A Python-loop log-space forward over T=40 positions with K=8 states, plus backward, took 0.048 s for 64 sequential samples on CPU on this host.
- **Source**: host torch benchmark
- **Confidence**: low
- **Why it matters here**: Spec §8 asks for a "batched" CRF forward. A naive per-sample Python loop is not the bottleneck at this size, but on GPU it would launch about T kernels per sample and lose the GPU advantage. Real lattices have variable node counts per position, so the synthetic K×K benchmark understates real cost (hence low).

## Finding: onnxruntime CPU wheels cover Python 3.11–3.14 but need the same nix-ld fix

- **Claim**: onnxruntime 1.32.0 on PyPI requires Python >=3.11 and ships Linux x86_64 wheels for cp311, cp312, cp313 and cp314, all tagged `manylinux_2_28_x86_64`. PyPI torch 2.15.0 ships cp311–cp315 `manylinux_2_28_x86_64` wheels.
- **Source**: https://pypi.org/pypi/onnxruntime/json ; https://pypi.org/pypi/torch/json
- **Confidence**: high
- **Why it matters here**: Python 3.11 and 3.12 are both fully covered by wheels, so version choice is not the blocker. The blocker is the NixOS dynamic loader (first finding). Charter M4 latency is measured with onnxruntime CPU single-thread, so `intra_op_num_threads=1` must be set explicitly, which is the same oversubscription trap.

## Finding: A working nixpkgs ROCm torch exists for Python 3.13/3.14 only, not 3.11/3.12

- **Claim**: The local Nix store contains ROCm-enabled torch builds (`libtorch_hip.so`, `libc10_hip.so` present) for `python3.13-torch-2.11.0` and `python3.14-torch-2.15.0`, and Python envs wrapping them (for example the comfyui-rocm closure). No python3.11 or python3.12 torch build was found there.
- **Source**: `ls /nix/store` and listing of `torch/lib` in each `python3.1[34]-torch-*` store path on host
- **Confidence**: medium
- **Why it matters here**: A Nix-native route (no 6 GB wheel, no nix-ld) is proven to work on this GPU, but it fits the charter's "3.11+" only if 3.13 or 3.14 is chosen. It also conflicts with "uv for package management" unless uv uses the Nix interpreter with `--system-site-packages`, which is an inference and untested. Medium because I checked only the store contents, not nixpkgs policy.

## Assigned questions — answers

- 学習の計算資源: NixOS 上で RDNA4（RX 9070 系）に ROCm 版 PyTorch が使えるか、CPU のみで M3/M4 が現実的な時間で終わるか、外部 GPU が必要か（ユーザー回答 3d）。 → Yes, with caveats. On this host the nixpkgs HIP 7.2 runtime and torch 2.15.0 ROCm detect gfx1201 natively with no HSA override, and training works (host probe), but fused SDPA fails with `hipErrorNotSupported`, so code must force the MATH attention backend. The iGPU must be hidden with `ROCR_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES`. NixOS is not an AMD-supported distro, and gfx1201 has open instability reports, so checkpoint/resume is needed. The official pip ROCm wheel route (6.2 GB, torch ≤2.14.1) is untested here and needs nix-ld. CPU-only training is about 4.4x slower than the GPU in fp32 (0.37 vs 0.083 s/step for a 10.6M-param encoder at B=64, L=40, 8 threads). That looks realistic for M3's ~100k subset and slow but possible for M4 full data (inference from the microbenchmark). An external GPU is not required by this evidence. Sources: host probes; https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/native_linux/native_linux_compatibility.html ; https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/limitations/limitationsrad.html
- Python 3.11/3.12 と PyTorch・onnxruntime の wheel 対応、NixOS で manylinux wheel が動くか。 → Wheel coverage is complete: PyPI torch 2.15.0 has cp311–cp315 and onnxruntime 1.32.0 has cp311–cp314 (manylinux_2_28), and the ROCm 7.2 index has cp310–cp314 up to torch 2.14.1. On this host neither manylinux wheels nor uv-managed CPython 3.11/3.12 currently run: `/lib64/ld-linux-x86-64.so.2` is `stub-ld` and nix-ld is not enabled, so the uv python binary refuses to start (host probe). The documented fix is the user enabling `programs.nix-ld` with `stdenv.cc.cc.lib` and zlib among its libraries, not a global `LD_LIBRARY_PATH`. Sources: https://nix.dev/permalink/stub-ld ; https://pydevtools.com/handbook/how-to/how-to-use-uv-on-nixos/ ; https://pypi.org/pypi/torch/json ; https://pypi.org/pypi/onnxruntime/json ; https://download.pytorch.org/whl/rocm7.2/torch/

## Dead ends

- Searching for a documented PyTorch/ROCm issue that matches the gfx1201 SDPA `hipErrorNotSupported` found no exact report. The finding rests on the host reproduction.
- The PyTorch CPU-threading notes page (`cpu_threading_torchscript_inference.html`) now redirects to a TorchScript deprecation stub with no threading text. The thread-count evidence comes from the host benchmark instead.
- The ROCm GPU isolation page at `rocm.docs.amd.com/en/latest/conceptual/gpu-isolation.html` returns 404. The env-variable guidance comes from the search summary of the current reference pages.
- I did not install the official `rocm7.2` pip wheel (6.2 GB, and install is forbidden for this read-only role). Its behaviour on gfx1201 under nix-ld, including AOTriton SDPA kernels and `/opt/rocm` assumptions, is unverified.
