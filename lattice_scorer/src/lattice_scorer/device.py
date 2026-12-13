"""Device resolution, the ROCm environment helper, the shared attention helper, and the ROCm probe.

Usage (from the ``lattice_scorer`` directory)::

    uv run python -m lattice_scorer.device probe --out-dir DIR [--require-hip]

``probe`` writes ``probe.json`` and ``probe.md`` into DIR: torch and HIP
versions, ``ROCR_VISIBLE_DEVICES``, GPU availability, device name and
``gcnArchName``, MATH vs fused SDPA, a bf16 autocast matmul, and one toy
training step. A missing GPU or a HIP error is recorded in ``reason`` and the
command still exits 0; with ``--require-hip`` it exits 1 when torch is not a
ROCm build. ROCm torch exposes the HIP GPU as ``cuda``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ATTENTION_BACKENDS: tuple[str, ...] = ("auto", "math", "fused")

# Fused kernels only: `fused` must never fall back to MATH silently.
_FUSED_BACKENDS = [
    getattr(SDPBackend, name)
    for name in ("FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION")
    if hasattr(SDPBackend, name)
]

PROBE_KEYS: tuple[str, ...] = (
    "torch_version",
    "hip_version",
    "rocr_visible_devices",
    "gpu_available",
    "device_name",
    "gcn_arch",
    "attention_math",
    "attention_fused",
    "bf16_autocast",
    "train_step",
    "reason",
)


def configure_rocm_env() -> None:
    """Hide the iGPU: set ``ROCR_VISIBLE_DEVICES=0`` when unset.

    Must run before the first HIP call; an existing value is left alone.
    """
    if "ROCR_VISIBLE_DEVICES" not in os.environ:
        os.environ["ROCR_VISIBLE_DEVICES"] = "0"


def resolve_device(name: str) -> torch.device:
    """Map ``cpu`` / ``cuda`` / ``auto`` to a torch device."""
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("device 'cuda' requested but torch.cuda.is_available() is False")
        return torch.device("cuda", 0)
    if name == "auto":
        return torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    raise ValueError(f"unknown device {name!r}; expected one of cpu, cuda, auto")


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    attn_mask: torch.Tensor | None = None,
    is_causal: bool = False,
    backend: str = "auto",
) -> torch.Tensor:
    """Scaled dot-product attention over ``[batch, heads, tokens, head_dim]``.

    ``attn_mask`` is boolean (True = may attend) with
    ``torch.nn.functional.scaled_dot_product_attention`` semantics; given
    together with ``is_causal`` the two masks are intersected. ``math``
    forces the MATH kernel, ``fused`` allows only the fused kernels, ``auto``
    is ``math`` on ROCm torch and torch's default selection otherwise.
    """
    if backend not in ATTENTION_BACKENDS:
        raise ValueError(f"unknown attention backend {backend!r}; expected one of {ATTENTION_BACKENDS}")
    if backend == "auto":
        backend = "math" if torch.version.hip is not None else "default"
    if attn_mask is not None and is_causal:
        # torch rejects attn_mask together with is_causal; a causal model with
        # key padding needs both, so fold the (top-left aligned) causal mask in.
        lq, lk = q.shape[-2], k.shape[-2]
        causal = torch.ones(lq, lk, dtype=torch.bool, device=q.device).tril()
        attn_mask = attn_mask & causal
        is_causal = False
    if backend == "default":
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)
    allowed = [SDPBackend.MATH] if backend == "math" else _FUSED_BACKENDS
    with sdpa_kernel(allowed):
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=is_causal)


# --------------------------------------------------------------------------- probe


def _error(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}".strip()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _probe_attention(device: torch.device) -> tuple[dict[str, Any], dict[str, Any]]:
    """MATH on the device vs a CPU fp32 reference, and fused vs MATH per case."""
    gen = torch.Generator().manual_seed(0)
    shape = (2, 4, 16, 32)
    q, k, v = (torch.randn(shape, generator=gen) for _ in range(3))
    mask = torch.ones(shape[0], 1, 1, shape[2], dtype=torch.bool)
    mask[1, :, :, 11:] = False  # key padding on the second sequence
    with sdpa_kernel([SDPBackend.MATH]):
        reference = F.scaled_dot_product_attention(q, k, v)

    math_result: dict[str, Any] = {"device": str(device)}
    try:
        out = attention(q.to(device), k.to(device), v.to(device), backend="math")
        _sync(device)
        math_result["ok"] = True
        math_result["max_abs_diff_vs_cpu_fp32"] = float((out.float().cpu() - reference).abs().max())
    except Exception as exc:  # noqa: BLE001 - a HIP error is a probe result
        math_result["ok"] = False
        math_result["error"] = _error(exc)

    cases: dict[str, dict[str, Any]] = {}
    specs = {
        "fp32": (torch.float32, None, False),
        "fp32_causal": (torch.float32, None, True),
        "fp32_key_padding_mask": (torch.float32, mask, False),
        "fp32_causal_key_padding_mask": (torch.float32, mask, True),
        "bf16": (torch.bfloat16, None, False),
    }
    for label, (dtype, case_mask, causal) in specs.items():
        qd, kd, vd = (t.to(device=device, dtype=dtype) for t in (q, k, v))
        md = None if case_mask is None else case_mask.to(device)
        entry: dict[str, Any] = {}
        try:
            fused = attention(qd, kd, vd, attn_mask=md, is_causal=causal, backend="fused")
            ref = attention(qd, kd, vd, attn_mask=md, is_causal=causal, backend="math")
            _sync(device)
            entry["ok"] = True
            entry["max_abs_diff_vs_math"] = float((fused.float() - ref.float()).abs().max())
        except Exception as exc:  # noqa: BLE001
            entry["ok"] = False
            entry["error"] = _error(exc)
        cases[label] = entry
    fused_result: dict[str, Any] = {
        "device": str(device),
        "ok": all(c["ok"] for c in cases.values()),
        "cases": cases,
    }
    return math_result, fused_result


def _probe_bf16(device: torch.device) -> dict[str, Any]:
    gen = torch.Generator().manual_seed(1)
    a = torch.randn(128, 256, generator=gen).to(device)
    b = torch.randn(256, 64, generator=gen).to(device)
    result: dict[str, Any] = {"device": str(device)}
    try:
        exact = a @ b
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            out = a @ b
        _sync(device)
        diff = (out.float() - exact).abs().max()
        result["ok"] = bool(torch.isfinite(out.float()).all())
        result["output_dtype"] = str(out.dtype).removeprefix("torch.")
        result["max_abs_diff_vs_fp32"] = float(diff)
        result["max_rel_diff_vs_fp32"] = float(diff / exact.abs().max())
    except Exception as exc:  # noqa: BLE001
        result["ok"] = False
        result["error"] = _error(exc)
    return result


def _probe_train_step(device: torch.device) -> dict[str, Any]:
    result: dict[str, Any] = {"device": str(device)}
    try:
        torch.manual_seed(0)
        model = torch.nn.Sequential(
            torch.nn.Linear(32, 64), torch.nn.GELU(), torch.nn.Linear(64, 4)
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
        gen = torch.Generator().manual_seed(2)
        x = torch.randn(64, 32, generator=gen).to(device)
        y = torch.randint(0, 4, (64,), generator=gen).to(device)
        losses: list[float] = []
        start = time.perf_counter()
        for _ in range(3):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        _sync(device)
        result["steps"] = len(losses)
        result["losses"] = losses
        result["ok"] = all(math.isfinite(v) for v in losses)
        result["seconds"] = round(time.perf_counter() - start, 4)
    except Exception as exc:  # noqa: BLE001
        result["ok"] = False
        result["error"] = _error(exc)
    return result


def run_probe() -> dict[str, Any]:
    """Collect the probe record; never raises for a missing or broken GPU."""
    reasons: list[str] = []
    record: dict[str, Any] = {key: None for key in PROBE_KEYS}
    record["torch_version"] = torch.__version__
    record["hip_version"] = torch.version.hip
    record["rocr_visible_devices"] = os.environ.get("ROCR_VISIBLE_DEVICES")

    if torch.version.hip is None:
        reasons.append("torch is not a ROCm build (torch.version.hip is None)")
    if not os.path.exists("/dev/kfd"):
        reasons.append("/dev/kfd is missing")
    try:
        available = bool(torch.cuda.is_available())
    except Exception as exc:  # noqa: BLE001
        available = False
        reasons.append(f"torch.cuda.is_available() raised {_error(exc)}")
    device = torch.device("cpu")
    if available:
        try:
            props = torch.cuda.get_device_properties(0)
            record["device_name"] = props.name
            record["gcn_arch"] = getattr(props, "gcnArchName", None)
            device = torch.device("cuda", 0)
        except Exception as exc:  # noqa: BLE001
            available = False
            reasons.append(f"GPU 0 unusable: {_error(exc)}")
    elif torch.version.hip is not None:
        reasons.append("torch.cuda.is_available() is False")
    record["gpu_available"] = available

    record["attention_math"], record["attention_fused"] = _probe_attention(device)
    record["bf16_autocast"] = _probe_bf16(device)
    record["train_step"] = _probe_train_step(device)
    if available:
        for key in ("attention_math", "bf16_autocast", "train_step"):
            if not record[key].get("ok"):
                reasons.append(f"{key} failed on the GPU: {record[key].get('error')}")
    record["reason"] = "; ".join(reasons) if reasons else None
    return record


def render_probe_md(record: dict[str, Any]) -> str:
    lines = ["# ROCm probe", "", "| Key | Value |", "|-----|-------|"]
    for key in PROBE_KEYS:
        value = json.dumps(record.get(key), ensure_ascii=False, sort_keys=True).replace("|", "\\|")
        lines.append(f"| `{key}` | `{value}` |")
    return "\n".join(lines) + "\n"


def _cmd_probe(args: argparse.Namespace) -> int:
    configure_rocm_env()  # before the first HIP call
    record = run_probe()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "probe.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    (out_dir / "probe.md").write_text(render_probe_md(record), encoding="utf-8")
    print(render_probe_md(record), end="")
    if args.require_hip and torch.version.hip is None:
        print("error: --require-hip given but torch.version.hip is None", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lattice_scorer.device")
    sub = parser.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe", help="probe the ROCm GPU and write probe.json / probe.md")
    probe.add_argument("--out-dir", required=True, help="directory for probe.json and probe.md")
    probe.add_argument(
        "--require-hip", action="store_true", help="exit 1 when torch is not a ROCm build"
    )
    args = parser.parse_args(argv)
    return _cmd_probe(args)


if __name__ == "__main__":
    raise SystemExit(main())
