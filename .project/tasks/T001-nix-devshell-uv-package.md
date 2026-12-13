---
id: T001
title: Add the buildFHSEnv flake devShell and the uv-managed lattice_scorer package skeleton with CPU torch
wave: 1
deps: []
status: done
agent: build_T001
base: a2e373a3d1518e6d7e391ce46f9211142d8898bd
worktree: null
task_branch: null
files:
  - flake.nix
  - flake.lock
  - lattice_scorer/pyproject.toml
  - lattice_scorer/uv.lock
  - lattice_scorer/.python-version
  - lattice_scorer/src/lattice_scorer/__init__.py
  - lattice_scorer/tests/conftest.py
  - lattice_scorer/tests/test_env.py
---

# T001 — Add the buildFHSEnv flake devShell and the uv-managed lattice_scorer package skeleton with CPU torch

## Context

The host is NixOS with nix-ld disabled, so uv-managed CPython and manylinux
wheels (torch, onnxruntime, pyarrow) cannot load today. The user ruled
(SYNTHESIS "Python interpreter source on NixOS", 2026-12-13): a repo-root
`flake.nix` with committed `flake.lock` pinning nixpkgs exposes a devShell
built with `pkgs.buildFHSEnv`, which supplies the standard loader
`/lib64/ld-linux-x86-64.so.2`, `stdenv.cc.cc.lib` (libstdc++), `zlib`, and the
other libraries the wheels need; uv still manages CPython 3.12 and every
Python package. Every Verify and project command runs from the repo root
prefixed with `nix develop -c`. Torch comes only from the explicit PyTorch CPU index
through the uv extra `cpu`, torch 2.15.0; M001 syncs only `--extra cpu`. The
`rocm` extra is deferred to M003 wave 1 (user ruling 2026-12-13 "1"; see Log
Orchestrator answer). `requires-python = ">=3.11"`, develop
and lock on 3.12. This is the plan-invalidating risk of the milestone: if the
FHS env cannot run uv Python and import the wheels, stop and report rather
than switch approach.

## Approach

- `flake.nix` at repo root; pin nixpkgs through `flake.lock` (generate it with
  `nix flake lock`). Flakes only see git-tracked files: `git add` the new
  files in your worktree before running `nix develop`.
- The constraint is behavioural: a command of the form
  `nix develop -c sh -c 'cd lattice_scorer && uv ...'` run from the repo root
  must execute `uv` and every Python process it starts inside the FHS
  environment. Note that the buildFHSEnv `.env` shell's hook `exec`s into the
  sandbox and may swallow `-c`; one workable shape is a `mkShell` devShell
  whose `uv` on PATH is itself a buildFHSEnv wrapper (`runScript = "uv"`), but
  the coder chooses the mechanism. Include `uv` from nixpkgs in the env; do not
  rely on a host-installed uv.
- Never hard-code a `/nix/store` path in any tracked file. No host
  configuration change (no nix-ld, no global `LD_LIBRARY_PATH`). Do not edit
  `.claude/`, `.gsd-path/`, `AGENTS.md`, `WORKFLOW.md`.
- `lattice_scorer/pyproject.toml`: src layout package `lattice_scorer` with a
  build backend so `uv sync` installs it editable; `requires-python =
  ">=3.11"`; runtime deps `onnxruntime`, `datasets`, `numpy`, `pyyaml`;
  optional-dependencies `cpu = ["torch==2.15.0"]` only; `[tool.uv.sources]`
  mapping `torch` for extra `cpu` to an `explicit = true` index
  `https://download.pytorch.org/whl/cpu`; dev dependency group with
  `pytest`. Plain `torch` must never resolve from PyPI (CUDA wheels). Do not
  add a `rocm` extra, the rocm7.14 index, or any ROCm/device-pack package:
  the `rocm` extra (conflicting with `cpu`) and its resolution are M003
  wave-1 work (user ruling 2026-12-13 "1"; torch 2.15.0+rocm7.14's
  `rocm[device-all,libraries]` and `triton-rocm` dependencies cannot resolve
  from an extra-scoped explicit index).
- `lattice_scorer/.python-version` = `3.12`; commit `lattice_scorer/uv.lock`.
- `lattice_scorer/tests/conftest.py` is shared test infrastructure for later tasks (see
  Interface contract). Use no `importorskip` or skip in `test_env.py`: a
  missing package must fail.
- `.venv/` is already ignored by the root `.gitignore`; do not edit it (T002
  owns `.gitignore`).

## Interface contract

- Devshell command form: from the repo root, nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run ...' runs uv and every Python process it starts inside the buildFHSEnv environment defined by flake.nix (pinned by flake.lock).
- Package environment: after uv sync --extra cpu in lattice_scorer, package `lattice_scorer` (src layout, editable install) imports, with torch==2.15.0 (CPU build), onnxruntime, datasets, numpy, pyyaml, and pytest installed; later tasks add no dependencies.
- Test infrastructure in lattice_scorer/tests/conftest.py: pytest marker `network` — marked tests are skipped unless environment variable LATTICE_NETWORK_TESTS equals 1; fixture `mozc_dir` (function scope) returns the pathlib.Path of the directory lattice_scorer/data/mozc, resolved from the conftest file location, and calls pytest.skip when id.def is absent in that directory.

## Intent coverage

- SC1

## Acceptance criteria

1. SC1: from the repo root, `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -c "import torch, onnxruntime, datasets"'` exits 0 in a fresh checkout, and a failing import inside the same command form exits non-zero (never skipped).
2. `uv run pytest tests/test_env.py` passes inside the devShell and asserts: interpreter is CPython 3.12; `torch.__version__` starts with `2.15.0` and is a CPU build (`torch.version.cuda is None` and `torch.version.hip is None`); onnxruntime lists `CPUExecutionProvider`; `datasets` imports.
3. `flake.nix` and `flake.lock` exist at the repo root, and no tracked file in this task contains the string `/nix/store`.
4. `lattice_scorer/pyproject.toml` declares extra `cpu` mapping `torch` to the explicit index `whl/cpu`, declares no `rocm` extra (deferred to M003 by user ruling 2026-12-13), pins `torch==2.15.0`, and `requires-python = ">=3.11"`; `lattice_scorer/uv.lock` and `lattice_scorer/.python-version` (`3.12`) are committed.
5. `tests/conftest.py` implements the `network` marker gating and the `mozc_dir` fixture exactly as in the Interface contract.

## Verify

```bash
nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -c "import torch, onnxruntime, datasets" && cd tests && uv run pytest test_env.py && cd .. && if uv run python -c "import nonexistent_module_xyz"; then exit 1; fi' && ! grep -l /nix/store flake.nix lattice_scorer/pyproject.toml
```

Heavy: yes

## Log

- 2026-12-13 — created by planner
- 2026-12-13 — build_T001: wrote flake.nix (mkShell whose `uv` is a buildFHSEnv wrapper, runScript = "uv", nixpkgs uv + stdenv.cc.cc.lib/zlib/etc.; UV_PYTHON_PREFERENCE=only-managed), flake.lock (nixpkgs a349d4b3, 2026-12-09), lattice_scorer/pyproject.toml (contract-literal), .python-version (3.12), src/lattice_scorer/__init__.py, tests/conftest.py (network marker + mozc_dir), tests/test_env.py. No uv.lock written. FHS risk burned in a scratch git copy: with a lock that resolves, `nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -c "import torch, onnxruntime, datasets" ...'` gave torch 2.15.0+cpu, test_env.py 5 passed, failing import exits non-zero (EXIT=0 overall). Blocker: `uv lock` with the contract-literal pyproject fails on the rocm split: torch 2.15.0+rocm7.14 requires `rocm[device-all,libraries]==7.14.*` and `triton-rocm~=3.9.0`, which exist only on the explicit pytorch-rocm index; PyPI has only an unrelated `rocm` 0.1.0. Extra-scoped uv sources apply only to direct deps of that extra (uv error: "Source entry for `pytorch-triton-rocm` only applies to extra `rocm`, but ... was not found under project.optional-dependencies"). Verify not run (no uv.lock).
- NEEDS-ORCHESTRATOR: How may the rocm extra resolve, given torch+rocm7.14 needs ROCm SDK wheels that live only on the explicit pytorch-rocm index? — readings: (a) widen the rocm extra to `["torch==2.15.0", "rocm", "rocm-sdk-core", "rocm-sdk-libraries", "triton-rocm", "rocm-sdk-device-<each of 25 gfx targets>"]`, each mapped `{ index = "pytorch-rocm", extra = "rocm" }` (tested: `uv lock` resolves 74 packages, CPU path passes; deviates from AC4/contract `rocm = ["torch==2.15.0"]` and adds device packs, near the M003 override); (b) drop `explicit = true` on the pytorch-rocm index (violates Approach "two explicit = true indexes" and lets it shadow PyPI packages); (c) leave the rocm extra unresolvable for M003 and lock only cpu (violates "do not drop the extra").
- Orchestrator answer: reading (c) adopted — the `rocm` extra is deferred to M003 wave 1 and M001 locks only the `cpu` extra (explicit `whl/cpu` index, torch 2.15.0); AC4 and Approach repaired accordingly as a documented plan defect. — user ruling 2026-12-13 "1" (after asking why not drop `explicit = true`: rejected because a non-explicit rocm7.14 index either shadows PyPI packages such as numpy/jinja2/requests with its mirror copies, or, with PyPI first, resolves `rocm` to the unrelated PyPI `rocm` 0.1.0); .project/research/SYNTHESIS.md Settled "Torch installation" (M001 uses only the cpu extra); .project/SYNTHESIS.md For the planner (ROCm extra opt-in, added and proven in M3 wave 1). Attempt-1 product files were preserved outside the repo at /tmp/claude-1000/s/927804971520/scratchpad/t001-attempt1 and removed from the primary to restore a clean base.
- 2026-12-13 — build_T001 (attempt 2, base a2e373a): restored attempt-1 files from scratchpad; pyproject.toml now has only extra `cpu = ["torch==2.15.0"]`, torch sourced from explicit index `pytorch-cpu` (whl/cpu); removed rocm extra, conflicts, and rocm7.14 index. Generated lattice_scorer/uv.lock in a scratch git copy via `nix develop -c sh -c 'cd lattice_scorer && uv lock'` (44 packages; torch 2.15.0+cpu from whl/cpu). No `/nix/store` in flake.nix, flake.lock, pyproject.toml, uv.lock. Coder Verify (dispatch_driver.py verify): status pass, exit 0 — uv sync installed torch 2.15.0+cpu, onnxruntime 1.32.0, datasets 5.2.0; test_env.py 5 passed on CPython 3.12.13; failing import raised ModuleNotFoundError (non-zero) as required. Primary worktree left unstaged.
- 2026-12-13 — orchestrator Verify (sidecar gsd-path-verify/task-t001-verify): pass, exit 0; output tail:
  ```
   + packaging==26.4
   + pandas==3.1.2
   + pluggy==1.7.0
   + protobuf==7.37.0
   + pyarrow==26.0.1
   + pygments==2.21.0
   + pytest==9.2.0
   + python-dateutil==4.0.0
   + pyyaml==6.0.4
   + setuptools==84.2.1
   + sympy==1.14.0
   + torch==2.15.0+cpu
   + tqdm==4.70.1
   + truststore==0.10.5
   + typing-extensions==4.16.0
   + tzdata==2026.6
   + xxhash==4.1.0
  Traceback (most recent call last):
    File "<string>", line 1, in <module>
  ModuleNotFoundError: No module named 'nonexistent_module_xyz'
  ```
