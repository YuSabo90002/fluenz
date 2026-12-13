---
id: T001
title: Lock the gfx1201 rocm extra, add libdrm to the devShell, and add the device resolver, shared attention helper, and ROCm probe
wave: 1
deps: []
status: done
agent: build_T001
base: b5889f64fd83c46ccbe049495f30759aec065e0a
worktree: null
task_branch: null
files:
  - flake.nix
  - lattice_scorer/pyproject.toml
  - lattice_scorer/uv.lock
  - lattice_scorer/src/lattice_scorer/device.py
  - lattice_scorer/tests/test_device.py
  - lattice_scorer/tests/test_env.py
  - lattice_scorer/tests/test_lock.py
---

# T001 — Lock the gfx1201 rocm extra, add libdrm to the devShell, and add the device resolver, shared attention helper, and ROCm probe

## Context

M003 trains on the local RX 9070 (gfx1201) through ROCm PyTorch while the CPU
path keeps working end to end; tests run on CPU and a GPU is an accelerator,
never a dependency (SYNTHESIS Settled "Compute"). Torch comes from two
conflicting extras, `cpu` and `rocm`, both torch 2.15.0 from explicit indexes
(`https://download.pytorch.org/whl/cpu`, `https://download.pytorch.org/whl/rocm7.14`);
torch must never resolve from PyPI. In M001 T001 the plain
`rocm = ["torch==2.15.0"]` failed to lock because torch+rocm7.14 needs
`rocm[device-all,libraries]==7.14.*` and `triton-rocm`, which exist only on
the rocm index, and uv extra-scoped sources apply only to direct deps of the
extra; listing `rocm`, `rocm-sdk-core`, `rocm-sdk-libraries`, `triton-rocm`,
and the device packs as direct rocm-extra deps mapped to the rocm index
locked (LESSONS 001; evidence-codebase.md "The rocm extra was proven
unlockable as originally specified"). The ruled shape lists only the
`rocm-sdk-device-gfx1201` device pack; if that cannot lock, the rocm extra
alone may allow all device packs (INTENT User rulings item 5). Inside the
devShell `/dev/kfd` and both render nodes are visible, `/opt/rocm` and
`/usr/share/libdrm/amdgpu.ids` are not; KFD node 1 is the RX 9070, node 2
the gfx1036 iGPU, hidden with `ROCR_VISIBLE_DEVICES=0`. Attention goes
through one helper selected by `attention_backend: auto | math | fused`;
`auto` forces the MATH kernel on ROCm (fused SDPA may raise
hipErrorNotSupported on gfx1201) and keeps default kernels on CPU (SYNTHESIS
Settled "Attention backend").

## Approach

- Prove the lock for real: run `uv lock` inside the task with the ruled
  shape first; only on failure switch the rocm extra to all device packs, and
  record the failing resolver message and the chosen shape in this task's Log
  and as a comment in `lattice_scorer/pyproject.toml`. Never drop
  `explicit = true` on either index and never let `rocm` resolve from PyPI
  (PyPI has an unrelated `rocm` 0.1.0). Keep `[tool.uv] conflicts` between
  the `cpu` and `rocm` extras. The cpu extra's resolution must not change
  (same torch wheel, same numpy etc.) so `uv sync --extra cpu` stays as in
  M002.
- `flake.nix`: add `libdrm` to `fhsLibs` (provides `amdgpu.ids`) and any
  other FHS library the ROCm wheel demonstrably needs to import or run;
  no host NixOS change, no `/nix/store` path literals, no `/opt/rocm`
  assumption. `flake.lock` must not need to change.
- `lattice_scorer/src/lattice_scorer/device.py`: device resolution, the env
  helper, the attention helper, and the probe CLI (`python -m
  lattice_scorer.device probe`) as in the Interface contract.
  `configure_rocm_env` must run before the first HIP call (setting it after
  torch has initialised the GPU has no effect) — callers invoke it at CLI
  start. The `math` backend uses `torch.nn.attention.sdpa_kernel` with
  `SDPBackend.MATH` (or the equivalent torch 2.15 API); `fused` must not
  silently fall back to MATH — the probe records the actual error when the
  fused kernel is unsupported.
- Probe content: torch and HIP versions, `ROCR_VISIBLE_DEVICES`,
  `torch.cuda.is_available()`, device name and `gcnArchName`, MATH vs fused
  SDPA (max abs difference on a fixed random input, or the error string),
  a bf16 autocast matmul, and one toy training step (small MLP
  forward/backward/optimizer on the device, loss finite). A missing GPU,
  missing `/dev/kfd`, or a HIP error is recorded in `reason`, never a crash:
  per INTENT User rulings item 8, ROCm unusable means M003 continues on CPU.
  Write outputs only under `--out-dir` (callers use the git-ignored data
  dir). No dataset text is involved.
- `lattice_scorer/tests/test_env.py`: `test_torch_is_pinned_cpu_build` skips
  (with a reason) when `torch.version.hip` is not None, and a new test
  asserts the ROCm build (`torch.version.hip` set, version 2.15.0) and skips
  in the cpu env, so `uv run pytest` passes in both envs (INTENT
  Constraints).
- `lattice_scorer/tests/test_lock.py` parses `lattice_scorer/uv.lock`
  offline: torch 2.15.0 appears once per extra, the cpu one from the cpu
  index and the rocm one from the rocm7.14 index; no torch, `rocm`, or
  `triton-rocm` package resolves from pypi.org; `rocm-sdk-device-gfx1201` is
  present; and, unless the pyproject records the all-device-pack fallback, no
  other `rocm-sdk-device-*` package is present.
- `lattice_scorer/tests/test_device.py` (CPU, offline): `resolve_device`
  semantics with `torch.cuda.is_available` monkeypatched, `auto`/`math`
  attention equal to a hand-written softmax attention within 1e-5 with and
  without `is_causal` and a key-padding mask, unknown backend raises
  `ValueError`, `configure_rocm_env` sets `ROCR_VISIBLE_DEVICES` to `0`
  only when unset, and the probe CLI writes both files with every key and
  exits 0 on CPU (exit 1 with `--require-hip` in the cpu env).
- The rocm env is multi-GB: only this task syncs it; every other task's
  Verify uses `uv sync --extra cpu`.

## Interface contract

- `lattice_scorer.device.configure_rocm_env() -> None` sets `ROCR_VISIBLE_DEVICES` to `"0"` when it is unset (leaves an existing value); CLIs call it before the first GPU call.
- `lattice_scorer.device.resolve_device(name: str) -> torch.device`: `"cpu"` → `torch.device("cpu")`; `"cuda"` → `torch.device("cuda", 0)`, raising `RuntimeError` when `torch.cuda.is_available()` is False; `"auto"` → `cuda:0` when available, else `cpu`; any other name raises `ValueError`. ROCm torch exposes the HIP GPU as `cuda`.
- `lattice_scorer.device.ATTENTION_BACKENDS: tuple[str, ...] = ("auto", "math", "fused")`.
- `lattice_scorer.device.attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, attn_mask: torch.Tensor | None = None, is_causal: bool = False, backend: str = "auto") -> torch.Tensor` is scaled dot-product attention over `[batch, heads, tokens, head_dim]` with `torch.nn.functional.scaled_dot_product_attention` semantics for `attn_mask` (boolean, True = may attend) and `is_causal`; `math` forces the MATH kernel, `fused` allows the fused kernels, `auto` means `math` when `torch.version.hip` is not None and torch's default selection otherwise; a backend outside `ATTENTION_BACKENDS` raises `ValueError`.
- Probe command, run from `lattice_scorer/`: `uv run python -m lattice_scorer.device probe --out-dir DIR [--require-hip]` writes `probe.json` and `probe.md` into DIR with the keys `torch_version`, `hip_version`, `rocr_visible_devices`, `gpu_available`, `device_name`, `gcn_arch`, `attention_math`, `attention_fused`, `bf16_autocast`, `train_step`, `reason` (`null` for values that do not apply); exits 0 whether or not a GPU is usable; with `--require-hip` exits 1 when `torch.version.hip` is None.

## Intent coverage

- None

## Acceptance criteria

1. A real `uv lock` inside the task resolves the rocm extra in the ruled shape (gfx1201 device pack only) or, only after that fails, the all-device-pack fallback; the Log records the command, the resolver outcome, and the shape; `uv lock --locked` passes on the committed `lattice_scorer/pyproject.toml` and `lattice_scorer/uv.lock`, and `lattice_scorer/tests/test_lock.py` passes.
2. `uv sync --extra cpu` still yields torch 2.15.0+cpu and `uv run pytest` passes there (with the ROCm build test skipped); `uv sync --extra rocm` yields a torch whose `torch.version.hip` is set, and `uv run --extra rocm pytest tests/test_env.py tests/test_device.py` passes there with the CPU-build test skipped.
3. `flake.nix` adds `libdrm` to the FHS libraries; inside `nix develop` the rocm env imports torch without a missing-`amdgpu.ids` failure.
4. `uv run --extra rocm python -m lattice_scorer.device probe --require-hip --out-dir data/probe` exits 0 and records `gpu_available`, the device name and `gcn_arch` (gfx1201 expected with `ROCR_VISIBLE_DEVICES=0`), MATH vs fused SDPA (difference or error), bf16 autocast, and the toy training step, or a concrete `reason` when the GPU is unusable; the Log quotes the probe's `probe.md`.
5. `attention`, `resolve_device`, and `configure_rocm_env` behave as in the Interface contract (`lattice_scorer/tests/test_device.py`).

## Verify

```bash
test -s lattice_scorer/tests/test_lock.py && test -s lattice_scorer/src/lattice_scorer/device.py && grep -q libdrm flake.nix && nix develop -c sh -c 'cd lattice_scorer && uv lock --locked && uv sync --extra rocm && uv run --extra rocm python -m lattice_scorer.device probe --require-hip --out-dir data/probe && cd tests && uv run --extra rocm pytest -rs test_env.py test_device.py && cd .. && uv sync --extra cpu && uv run pytest -rs'
```

Heavy: yes

## Log

- 2026-12-14 — created by planner
- 2026-12-14 — build_T001: lock proof. Command `nix develop -c sh -c 'cd lattice_scorer && uv lock'`. Attempt 1 (gfx1201 pack + rocm/rocm-sdk-core/rocm-sdk-libraries/triton-rocm as direct rocm-extra deps, all extra-scoped to the explicit rocm7.14 index, no override) failed: "Because there is no version of rocm-sdk-device-gfx1010==7.14.0 and rocm[device-all]>=7.14.0,<=7.14.0.post1 depends on rocm-sdk-device-gfx1010==7.14.0 ... torch>=2.15.0+rocm7.14 depends on rocm[device-all]>=7.14.dev0 ... your project's requirements are unsatisfiable." Attempt 2 (+ `[tool.uv] override-dependencies = ["rocm[libraries]==7.14.*"]`) failed: "only rocm[libraries]==0.1.0 is available" (the override drops the extra-scoped source, so PyPI's unrelated rocm was seen). Attempt 3 (same, with the `rocm` package's source mapped to the explicit pytorch-rocm index without an extra scope) resolved 50 packages: torch 2.15.0+rocm7.14, rocm 7.14.1, rocm-sdk-core/libraries 7.14.1, rocm-sdk-device-gfx1201 7.14.1 (the only device pack), triton-rocm 3.9.0, all from whl/rocm7.14. Shape = ruled gfx1201-only (all-device-pack fallback NOT used); recorded as a comment in lattice_scorer/pyproject.toml. Both indexes keep `explicit = true`; cpu/rocm conflicts kept; cpu resolution unchanged (uv.lock diff touches only resolution markers for the cpu side: same torch 2.15.0+cpu, numpy 2.5.5, etc.).
- 2026-12-14 — build_T001: flake.nix adds `libdrm` to fhsLibs; inside the FHS env `/usr/share/libdrm/amdgpu.ids` exists and rocm torch imports and runs; flake.lock unchanged. Added lattice_scorer/src/lattice_scorer/device.py (configure_rocm_env, resolve_device, ATTENTION_BACKENDS, attention, probe CLI). attention: when attn_mask and is_causal are both given (torch's SDPA rejects that combination) the top-left causal mask is intersected with attn_mask, so causal + key padding works. test_env.py: CPU-build test skips under hip, new ROCm-build test skips under cpu. New tests/test_lock.py (5 tests, offline) and tests/test_device.py (28 tests, CPU).
- 2026-12-14 — build_T001: probe `uv run --extra rocm python -m lattice_scorer.device probe --require-hip --out-dir data/probe` exit 0; probe.md:
  ```
  | `torch_version` | `"2.15.0+rocm7.14"` |
  | `hip_version` | `"7.14.60850"` |
  | `rocr_visible_devices` | `"0"` |
  | `gpu_available` | `true` |
  | `device_name` | `"AMD Radeon RX 9070"` |
  | `gcn_arch` | `"gfx1201"` |
  | `attention_math` | `{"device": "cuda:0", "max_abs_diff_vs_cpu_fp32": 1.7881393432617188e-07, "ok": true}` |
  | `attention_fused` | `{"cases": {"bf16": {"max_abs_diff_vs_math": 0.0078125, "ok": true}, "fp32": {"max_abs_diff_vs_math": 7.152557373046875e-07, "ok": true}, "fp32_causal": {"max_abs_diff_vs_math": 4.76837158203125e-07, "ok": true}, "fp32_causal_key_padding_mask": {"max_abs_diff_vs_math": 4.76837158203125e-07, "ok": true}, "fp32_key_padding_mask": {"max_abs_diff_vs_math": 7.152557373046875e-07, "ok": true}}, "device": "cuda:0", "ok": true}` |
  | `bf16_autocast` | `{"device": "cuda:0", "max_abs_diff_vs_fp32": 0.19795989990234375, "max_rel_diff_vs_fp32": 0.003250365611165762, "ok": true, "output_dtype": "bfloat16"}` |
  | `train_step` | `{"device": "cuda:0", "losses": [1.4182301759719849, 1.2990429401397705, 1.1918163299560547], "ok": true, "seconds": 0.542, "steps": 3}` |
  | `reason` | `null` |
  ```
  Finding: on the rocm7.14 pip wheel fused SDPA works on gfx1201 (no hipErrorNotSupported); `auto` still forces MATH on ROCm per the contract.
- 2026-12-14 — build_T001: coder Verify (dispatch_driver.py verify): status pass, exit 0 — uv lock --locked ok; rocm sync; probe exit 0; rocm pytest test_env.py test_device.py 32 passed, 2 skipped (CPU-build test, require-hip-on-cpu test); cpu sync back to torch 2.15.0+cpu; full `uv run pytest` 258 passed, 8 skipped.
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t001-verify): pass, exit 0; output tail:
  ```
   + rocm-sdk-libraries==7.14.1
   + setuptools==84.2.1
   + sympy==1.14.0
   + torch==2.15.0+rocm7.14
   + tqdm==4.70.1
   + triton-rocm==3.9.0
   + truststore==0.10.5
   + typing-extensions==4.16.0
   + tzdata==2026.6
   + xxhash==4.1.0
  Resolved 50 packages in 1ms
  Uninstalled 6 packages in 249ms
  Installed 1 package in 146ms
   - rocm==7.14.1
   - rocm-sdk-core==7.14.1
   - rocm-sdk-device-gfx1201==7.14.1
   - rocm-sdk-libraries==7.14.1
   - torch==2.15.0+rocm7.14
   + torch==2.15.0+cpu
   - triton-rocm==3.9.0
  ```
