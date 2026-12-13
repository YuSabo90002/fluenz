---
id: T001
title: Add the buildFHSEnv flake devShell and the uv-managed lattice_scorer package skeleton with CPU torch
wave: 1
deps: []
status: pending
agent: null
base: null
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
prefixed with `nix develop -c`. Torch comes only from explicit PyTorch indexes
through uv extras `cpu` and `rocm` declared conflicting, torch 2.15.0, CPU by
default; M001 syncs only `--extra cpu`. `requires-python = ">=3.11"`, develop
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
  optional-dependencies `cpu = ["torch==2.15.0"]` and
  `rocm = ["torch==2.15.0"]`; `[tool.uv] conflicts` declaring cpu vs rocm;
  `[tool.uv.sources]` mapping `torch` per extra to two `explicit = true`
  indexes `https://download.pytorch.org/whl/cpu` and
  `https://download.pytorch.org/whl/rocm7.14`; dev dependency group with
  `pytest`. Plain `torch` must never resolve from PyPI (CUDA wheels). The
  gfx1201 device-pack override is M003 work; do not add it. If `uv lock`
  cannot resolve the rocm extra at all, record a `NEEDS-ORCHESTRATOR` block in
  the Log instead of dropping the extra.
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
4. `lattice_scorer/pyproject.toml` declares extras `cpu` and `rocm` as conflicting, maps `torch` per extra to explicit indexes `whl/cpu` and `whl/rocm7.14`, pins `torch==2.15.0`, and `requires-python = ">=3.11"`; `lattice_scorer/uv.lock` and `lattice_scorer/.python-version` (`3.12`) are committed.
5. `tests/conftest.py` implements the `network` marker gating and the `mozc_dir` fixture exactly as in the Interface contract.

## Verify

```bash
nix develop -c sh -c 'cd lattice_scorer && uv sync --extra cpu && uv run python -c "import torch, onnxruntime, datasets" && cd tests && uv run pytest test_env.py && cd .. && if uv run python -c "import nonexistent_module_xyz"; then exit 1; fi' && ! grep -l /nix/store flake.nix lattice_scorer/pyproject.toml
```

Heavy: yes

## Log

- 2026-12-13 — created by planner
