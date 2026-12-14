"""Spec §10.2 ONNX export of a trained causal model (``export.py``; INTENT SC1, SC2, E1, E3-E5, E11, N2, N5).

Usage (from the ``lattice_scorer`` directory)::

    uv run python export.py --checkpoint CK --trainset-meta META --out-dir DIR

writes exactly ``cand_encoder.onnx``, ``scorer.onnx`` and ``attachment.json``
into ``DIR``, which must resolve inside the git-ignored ``data/`` tree
(``DATA_DIR``; INTENT N2, User rulings "ONNX はコミットしない"). The graphs
(``lattice_scorer.export.graphs``; SYNTHESIS Settled "Graph split", "Cost
input") are exported on CPU in fp32 with ``torch.onnx.export(dynamo=True)``
and ``torch.export.Dim`` axes ``L`` (max ``num_positions`` = 97), ``N`` and
``S`` from an example of ``EXPORT_EXAMPLE`` shape (SYNTHESIS Settled "Dynamic
axes"). The exporter needs ``min=2`` for tracing and may rename axes, so after
saving every input and output shape is read back from the file
(``dim_params``) and must equal the contract (E1). The attachment
(``lattice_scorer.export.attachment``) is cross-checked against the loaded
checkpoint after writing (N5).

All three files are written into a temporary directory beside ``DIR`` and
moved into place only after both checks pass; any failure removes the
temporary directory, so a non-zero exit leaves no new or partial file in
``DIR`` (E11). Exit 2 with ``error: ...`` on stderr for a missing or
unreadable checkpoint, an ``h_last`` checkpoint, a missing or inconsistent
trainset meta, or an out dir outside ``data/``, not a directory, or not
writable; exit 1 when the export, the axis check, or the cross-check fails.
Rerunning with the same ``DIR`` replaces the three files.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import yaml

from lattice_scorer.evalset.config import PROJECT_DIR, display_path
from lattice_scorer.export import attachment
from lattice_scorer.export.graphs import CandEncoderGraph, ExportError, ScorerGraph, build_graphs
from lattice_scorer.export.inputs import (
    CAND_INPUTS,
    CAND_OUTPUT,
    MAX_CONTEXT_CHARS,
    MAX_READING_CHARS,
    MAX_TOKENS,
    SCORER_INPUTS,
    SCORER_OUTPUT,
    InputError,
    SpecInputs,
    spec_inputs,
)
from lattice_scorer.model import ModelConfig, ModelConfigError
from lattice_scorer.training.checkpoint import CheckpointError, LoadedModel, build_model, load_checkpoint

DATA_DIR = PROJECT_DIR / "data"
CAND_ENCODER_FILE = "cand_encoder.onnx"
SCORER_FILE = "scorer.onnx"
ATTACHMENT_FILE = "attachment.json"
OUTPUT_FILES: tuple[str, ...] = (CAND_ENCODER_FILE, SCORER_FILE, ATTACHMENT_FILE)
EXPORT_EXAMPLE: dict[str, dict[str, int]] = {"cand_encoder": {"N": 40, "S": 4}, "scorer": {"L": 24, "N": 40}}
NORMALIZATION_PATH = PROJECT_DIR / "configs" / "normalization.yaml"

_ONNX_DTYPES = {1: "float32", 7: "int64"}

__all__ = [
    "ATTACHMENT_FILE",
    "CAND_ENCODER_FILE",
    "CAND_INPUTS",
    "CAND_OUTPUT",
    "DATA_DIR",
    "EXPORT_EXAMPLE",
    "MAX_CONTEXT_CHARS",
    "MAX_READING_CHARS",
    "MAX_TOKENS",
    "SCORER_FILE",
    "SCORER_INPUTS",
    "SCORER_OUTPUT",
    "CandEncoderGraph",
    "ExportError",
    "ExportInputError",
    "InputError",
    "ScorerGraph",
    "SpecInputs",
    "build_graphs",
    "dim_params",
    "expected_dims",
    "export_graphs",
    "main",
    "spec_inputs",
]


class ExportInputError(RuntimeError):
    """A bad checkpoint, trainset meta, or out dir (exit 2)."""


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- axes


def expected_dims(cand_hidden: int) -> dict[str, dict[str, tuple[str | int, ...]]]:
    """The contract's shape of every graph input and output, keyed by file name."""
    n = ("N",)
    return {
        CAND_ENCODER_FILE: {"surface_ids": ("N", "S"), "surface_len": n, "cand_vec": ("N", cand_hidden)},
        SCORER_FILE: {
            "tokens": ("L",),
            "read_offset": (),
            "node_start": n,
            "node_end": n,
            "cand_vec": ("N", cand_hidden),
            "node_lid": n,
            "node_rid": n,
            "node_cost": n,
            "node_unk": n,
            "node_score": n,
        },
    }


EXPECTED_DTYPES: dict[str, dict[str, str]] = {
    CAND_ENCODER_FILE: {"surface_ids": "int64", "surface_len": "int64", "cand_vec": "float32"},
    SCORER_FILE: {
        "tokens": "int64",
        "read_offset": "int64",
        "node_start": "int64",
        "node_end": "int64",
        "cand_vec": "float32",
        "node_lid": "int64",
        "node_rid": "int64",
        "node_cost": "float32",
        "node_unk": "float32",
        "node_score": "float32",
    },
}


def _value_infos(path: Path) -> list[tuple[str, Any, str]]:
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    out = []
    for kind, values in (("input", model.graph.input), ("output", model.graph.output)):
        for v in values:
            out.append((kind, v, v.name))
    return out


def dim_params(path: Path) -> dict[str, tuple[str | int, ...]]:
    """Every graph input and output of a saved ONNX file: ``dim_param`` string or ``dim_value`` int per axis."""
    result: dict[str, tuple[str | int, ...]] = {}
    for _, v, name in _value_infos(path):
        dims = v.type.tensor_type.shape.dim
        result[name] = tuple(d.dim_param if d.HasField("dim_param") else int(d.dim_value) for d in dims)
    return result


def io_spec(path: Path) -> dict[str, list[dict[str, Any]]]:
    """``{inputs, outputs}`` of a saved ONNX file as ``{name, dtype, shape}`` in graph order."""
    shapes = dim_params(path)
    spec: dict[str, list[dict[str, Any]]] = {"inputs": [], "outputs": []}
    for kind, v, name in _value_infos(path):
        dtype = _ONNX_DTYPES.get(v.type.tensor_type.elem_type, str(v.type.tensor_type.elem_type))
        spec[kind + "s"].append({"name": name, "dtype": dtype, "shape": list(shapes[name])})
    return spec


def check_saved(path: Path, cand_hidden: int) -> None:
    """``ExportError`` unless names, order, element types and axes of ``path`` equal the contract (E1)."""
    name = path.name
    want = expected_dims(cand_hidden)[name]
    names = (CAND_INPUTS, (CAND_OUTPUT,)) if name == CAND_ENCODER_FILE else (SCORER_INPUTS, (SCORER_OUTPUT,))
    spec = io_spec(path)
    got_in = tuple(e["name"] for e in spec["inputs"])
    got_out = tuple(e["name"] for e in spec["outputs"])
    if (got_in, got_out) != names:
        raise ExportError(f"{name}: inputs {got_in} / outputs {got_out} differ from the contract {names}")
    for entry in spec["inputs"] + spec["outputs"]:
        n = entry["name"]
        if tuple(entry["shape"]) != want[n]:
            raise ExportError(f"{name}: {n} has axes {tuple(entry['shape'])}, the contract needs {want[n]}")
        if entry["dtype"] != EXPECTED_DTYPES[name][n]:
            raise ExportError(f"{name}: {n} has element type {entry['dtype']}, the contract needs {EXPECTED_DTYPES[name][n]}")


# --------------------------------------------------------------------------- export


def example_inputs(loaded: LoadedModel) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Deterministic in-range example tensors of ``EXPORT_EXAMPLE`` shape for both graphs."""
    gen = torch.Generator().manual_seed(0)
    cfg = loaded.model_config
    vocab_size = len(loaded.vocab)
    num_pos = loaded.model.candidate_encoder.lid_embedding.num_embeddings
    cn, cs = EXPORT_EXAMPLE["cand_encoder"]["N"], EXPORT_EXAMPLE["cand_encoder"]["S"]
    surface_len = torch.randint(0, cs + 1, (cn,), generator=gen)
    surface_ids = torch.randint(3, max(4, vocab_size), (cn, cs), generator=gen)
    surface_ids = torch.where(torch.arange(cs)[None, :] < surface_len[:, None], surface_ids, torch.zeros_like(surface_ids))
    cand_args = (surface_ids, surface_len)

    length, n = EXPORT_EXAMPLE["scorer"]["L"], EXPORT_EXAMPLE["scorer"]["N"]
    tokens = torch.randint(3, max(4, vocab_size), (length,), generator=gen)
    read_offset = min(8, length - 1)
    tokens[read_offset - 1] = 2
    reading = length - read_offset
    start = torch.randint(0, reading, (n,), generator=gen)
    end = torch.minimum(start + torch.randint(1, 4, (n,), generator=gen), torch.tensor(reading))
    start[0], end[0], start[-1], end[-1] = 0, 0, reading, reading
    scorer_args = (
        tokens,
        torch.tensor(read_offset, dtype=torch.int64),
        start,
        end,
        torch.randn(n, cfg.cand_hidden, generator=gen),
        torch.randint(0, num_pos, (n,), generator=gen),
        torch.randint(0, num_pos, (n,), generator=gen),
        torch.randint(0, 20000, (n,), generator=gen).float(),
        (torch.rand(n, generator=gen) < 0.2).float(),
    )
    return cand_args, scorer_args


def _export_one(graph: torch.nn.Module, args: tuple, names: tuple[str, ...], output: str, dynamic: dict, path: Path) -> None:
    try:
        program = torch.onnx.export(
            graph,
            args,
            dynamo=True,
            input_names=list(names),
            output_names=[output],
            dynamic_shapes=dynamic,
            external_data=False,
            verbose=False,
        )
        program.save(str(path), external_data=False)
    except Exception as exc:  # noqa: BLE001 - any exporter failure is an export error
        raise ExportError(f"{path.name}: ONNX export failed: {type(exc).__name__}: {exc}") from exc


def export_graphs(loaded: LoadedModel, out_dir: Path) -> dict[str, Path]:
    """Write ``cand_encoder.onnx`` and ``scorer.onnx`` into ``out_dir`` and check their saved axes (E1)."""
    out_dir = Path(out_dir)
    cand_graph, scorer_graph = build_graphs(loaded)
    cand_args, scorer_args = example_inputs(loaded)
    n_dim = torch.export.Dim("N", min=2)
    s_dim = torch.export.Dim("S", min=2)
    l_dim = torch.export.Dim("L", min=2, max=loaded.model.encoder.num_positions)
    cand_path = out_dir / CAND_ENCODER_FILE
    scorer_path = out_dir / SCORER_FILE
    _export_one(
        cand_graph,
        cand_args,
        CAND_INPUTS,
        CAND_OUTPUT,
        {"surface_ids": {0: n_dim, 1: s_dim}, "surface_len": {0: n_dim}},
        cand_path,
    )
    scorer_dynamic: dict[str, Any] = {name: {0: n_dim} for name in SCORER_INPUTS}
    scorer_dynamic["tokens"] = {0: l_dim}
    scorer_dynamic["read_offset"] = None
    _export_one(scorer_graph, scorer_args, SCORER_INPUTS, SCORER_OUTPUT, scorer_dynamic, scorer_path)
    for path in (cand_path, scorer_path):
        check_saved(path, loaded.model_config.cand_hidden)
    return {"cand_encoder": cand_path, "scorer": scorer_path}


# --------------------------------------------------------------------------- CLI


def _resolve(path: Path) -> Path:
    absolute = Path(os.path.abspath(path if path.is_absolute() else Path.cwd() / path))
    return absolute.parent.resolve() / absolute.name


def check_out_dir(out_dir: Path) -> Path:
    """The resolved out dir; ``ExportInputError`` outside ``DATA_DIR``, not a directory, or not writable."""
    root = Path(DATA_DIR).resolve()
    target = _resolve(Path(out_dir))
    if target.exists():
        target = target.resolve()
    if not target.is_relative_to(root) or target == root:
        raise ExportInputError(f"--out-dir must be inside the git-ignored data directory {display_path(root)}/, got {out_dir}")
    if target.exists() and not target.is_dir():
        raise ExportInputError(f"--out-dir is not a directory: {out_dir}")
    if target.is_dir() and not os.access(target, os.W_OK | os.X_OK):
        raise ExportInputError(f"--out-dir is not writable: {out_dir}")
    ancestor = target.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
        raise ExportInputError(f"--out-dir parent is not writable: {display_path(ancestor)}")
    return target


def load_model(path: Path) -> tuple[dict[str, Any], LoadedModel]:
    """The checkpoint payload and its CPU eval-mode model; ``ExportInputError`` for a bad or h_last checkpoint."""
    try:
        payload = load_checkpoint(Path(path))
    except (FileNotFoundError, CheckpointError) as exc:
        raise ExportInputError(str(exc)) from exc
    try:
        config = ModelConfig.from_dict(payload["config"]["model"])
        if config.h_last:
            raise ExportInputError(f"{path}: h_last checkpoints are outside this export (causal, h_last off only)")
        model, vocab, model_config, cost_stats = build_model(payload)
        model.load_state_dict(payload["model"])
        missing = [k for k in ("step", "mozc_commit", "dataset_revision", "num_pos_ids") if k not in payload]
        if missing:
            raise KeyError(", ".join(missing))
    except ExportInputError:
        raise
    except (KeyError, TypeError, ValueError, RuntimeError, ModelConfigError) as exc:
        raise ExportInputError(f"cannot read checkpoint {path}: {type(exc).__name__}: {exc}") from exc
    model.eval()
    loaded = LoadedModel(
        model=model,
        vocab=vocab,
        model_config=model_config,
        cost_stats=cost_stats,
        step=int(payload["step"]),
        meta={k: payload.get(k) for k in ("mozc_commit", "dataset_revision", "subsets")},
    )
    return payload, loaded


def load_meta(path: Path) -> dict[str, Any]:
    import json

    if not Path(path).is_file():
        raise ExportInputError(f"trainset meta not found: {path}")
    try:
        meta = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ExportInputError(f"cannot read trainset meta {path}: {exc}") from exc
    if not isinstance(meta, Mapping):
        raise ExportInputError(f"trainset meta {path} is not a JSON object")
    return dict(meta)


def load_normalization(path: Path = NORMALIZATION_PATH) -> tuple[Any, str]:
    if not Path(path).is_file():
        raise ExportInputError(f"normalization table not found: {path}")
    try:
        table = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ExportInputError(f"cannot read normalization table {path}: {exc}") from exc
    if not isinstance(table, Mapping) or "version" not in table:
        raise ExportInputError(f"normalization table {path} has no version")
    return table["version"], attachment.sha256_file(Path(path))


def run(checkpoint: Path, trainset_meta: Path, out_dir: Path) -> dict[str, Path]:
    """Validate, export, check, and move the three files into place; the written paths by file name."""
    target = check_out_dir(out_dir)
    payload, loaded = load_model(checkpoint)
    meta = load_meta(trainset_meta)
    norm_version, norm_sha = load_normalization()
    try:
        attachment.check_meta(payload, meta, norm_sha)
    except attachment.MetaMismatch as exc:
        raise ExportInputError(str(exc)) from exc
    _log(f"checkpoint {display_path(checkpoint)}: step {loaded.step}, {loaded.model_config.direction}")
    ck_sha = attachment.sha256_file(Path(checkpoint))

    created: list[Path] = []
    probe = target
    while not probe.exists():
        created.append(probe)
        probe = probe.parent
    try:
        target.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=f".{target.name}.export-", dir=target.parent))
    except OSError as exc:
        for d in created:
            if d.is_dir():
                try:
                    d.rmdir()
                except OSError:
                    pass
        raise ExportInputError(f"cannot create --out-dir {out_dir}: {exc}") from exc
    try:
        try:
            paths = export_graphs(loaded, tmp)
            graphs = {
                "cand_encoder": {"file": CAND_ENCODER_FILE, **io_spec(paths["cand_encoder"])},
                "scorer": {"file": SCORER_FILE, **io_spec(paths["scorer"])},
            }
            data = attachment.build_attachment(
                checkpoint_file=display_path(Path(checkpoint)),
                checkpoint_sha256=ck_sha,
                payload=payload,
                loaded=loaded,
                meta=meta,
                normalization_version=norm_version,
                normalization_sha256=norm_sha,
                graphs=graphs,
            )
            attachment.write_attachment(tmp / ATTACHMENT_FILE, data)
            attachment.cross_check(tmp / ATTACHMENT_FILE, loaded, ck_sha, loaded.step)
        except ExportError:
            raise
        except Exception as exc:  # noqa: BLE001 - any failure after validation is an export failure
            raise ExportError(f"{type(exc).__name__}: {exc}") from exc
        written = {}
        for name in OUTPUT_FILES:
            os.replace(tmp / name, target / name)
            written[name] = target / name
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        for d in created:
            try:
                d.rmdir()
            except OSError:
                pass
        raise
    shutil.rmtree(tmp, ignore_errors=True)
    for name, path in written.items():
        _log(f"wrote {display_path(path)}")
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python export.py",
        description="Export a trained causal model as spec §10.2 cand_encoder.onnx, scorer.onnx and attachment.json.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True, help="training checkpoint.pt (causal, h_last off)")
    parser.add_argument("--trainset-meta", type=Path, required=True, help="the trainset meta.json of the checkpoint")
    parser.add_argument("--out-dir", type=Path, required=True, help="output directory inside data/ (git-ignored)")
    args = parser.parse_args(argv)
    try:
        run(args.checkpoint, args.trainset_meta, args.out_dir)
    except ExportInputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
