"""Training CLI, loop, checkpoints, and resume (lattice_scorer.training; INTENT SC1, SC3, E4, E5, E9-E11).

CPU and offline: synthetic trainsets written with ``write_trainset`` from
small hand-made lattices (identity nodes with digits, Latin letters, and
symbols; an empty left context). Every output goes to ``tmp_path``.

``test_real_smoke_log`` checks the ``log.jsonl`` of the stop-then-resume
smoke run named by ``LATTICE_TRAIN_LOG`` (skipped when unset).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

import lattice_scorer.training.checkpoint as checkpoint_module
import lattice_scorer.training.loop as loop_module
from lattice_scorer.crf.packed import pack_sample
from lattice_scorer.data.stream import DATASET_REVISION
from lattice_scorer.dict.fetch import MOZC_COMMIT
from lattice_scorer.dict.loader import ConnectionMatrix
from lattice_scorer.lattice import gold_paths
from lattice_scorer.lattice.node import Lattice, Node
from lattice_scorer.model import ModelBatch, ModelItem, Vocab, build_batch
from lattice_scorer.trainset import TrainSample, write_trainset
from lattice_scorer.training import (
    LoadedModel,
    TrainConfigError,
    Trainer,
    load_checkpoint_model,
    load_train_config,
    main,
)
from lattice_scorer.training.loop import BatchItems, batch_loss, epoch_order, epoch_windows

PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = PROJECT_DIR / "configs"
NUM_POS = 4
CTX = 8
LOG_ENV = "LATTICE_TRAIN_LOG"
START_KEYS = ["event", "seed", "config", "mozc_commit", "dataset_revision", "subsets", "total_samples", "device",
              "torch_version", "threads", "resumed_from_step", "num_parameters"]


@pytest.fixture(autouse=True)
def _keep_threads():
    threads = torch.get_num_threads()
    yield
    torch.set_num_threads(threads)


# --------------------------------------------------------------------------- synthetic trainset


def bos() -> Node:
    return Node(0, 0, "", 0, 0, 0, 0)


def eos(n: int) -> Node:
    return Node(n, n, "", 0, 0, 0, 0)


def conn() -> ConnectionMatrix:
    rng = np.random.default_rng(7)
    return ConnectionMatrix(rng.integers(-500, 6000, size=(NUM_POS, NUM_POS)).astype(np.int32))


def lattice_ame() -> Lattice:
    return Lattice("あめ", [bos(), Node(0, 2, "雨", 1, 1, 4000, 0), Node(0, 2, "飴", 2, 2, 5000, 0),
                           Node(0, 1, "あ", 3, 3, 3000, 0), Node(1, 2, "め", 1, 2, 3500, 0), Node(1, 2, "目", 2, 1, 4200, 0),
                           eos(2)])


def lattice_long() -> Lattice:
    return Lattice("あめがふる", [bos(), Node(0, 2, "雨", 1, 1, 4000, 0), Node(0, 2, "飴", 2, 2, 5000, 0),
                               Node(0, 1, "あ", 3, 3, 3000, 0), Node(1, 2, "め", 1, 2, 3500, 0), Node(2, 3, "が", 3, 3, 1000, 0),
                               Node(3, 5, "降る", 1, 2, 4500, 0), Node(3, 5, "振る", 2, 1, 4600, 0),
                               Node(3, 4, "ふ", 3, 3, 3000, 1), Node(4, 5, "る", 3, 1, 2000, 0), eos(5)])


def lattice_identity() -> Lattice:
    """Identity nodes: Latin letter, ASCII and full-width digit, symbol (INTENT E4)."""
    return Lattice("a1%", [bos(), Node(0, 1, "a", 1, 1, 32767, 0), Node(0, 1, "A", 2, 2, 6000, 0),
                           Node(1, 2, "1", 1, 1, 32767, 0), Node(1, 2, "１", 2, 3, 32767, 0),
                           Node(2, 3, "%", 3, 3, 32767, 0), Node(0, 2, "A1", 1, 2, 8000, 1), eos(3)])


SPECS: list[tuple[Any, str, str]] = [
    (lattice_ame, "雨", ""),
    (lattice_long, "雨が降る", "今日は"),
    (lattice_identity, "A１%", "x=2"),
    (lattice_ame, "飴", "ね"),
    (lattice_long, "あめが振る", ""),
    (lattice_identity, "a1%", "今日は天気"),
]


def samples(count: int = 12) -> list[TrainSample]:
    out = []
    for i in range(count):
        make, output, context = SPECS[i % len(SPECS)]
        lat = make()
        gold = gold_paths(lat, output)
        assert gold is not None, output
        out.append(TrainSample(subset="a.jsonl" if i % 2 == 0 else "b.jsonl", source_row_index=i,
                               source_content_hash=f"{i:064x}", left_context=context[-CTX:], reading=lat.reading,
                               packed=pack_sample(lat, conn(), gold), augment=()))
    return out


def write_set(path: Path, count: int = 12, shard_size: int = 5, **meta_over: Any) -> dict[str, Any]:
    items = samples(count)
    chars: set[str] = set()
    costs: list[int] = []
    for s in items:
        chars.update(s.reading + s.left_context)
        chars.update("".join(s.packed.surface(i) for i in range(s.packed.num_nodes)))
        costs.extend(s.packed.node_cost[1:-1].tolist())
    meta = {
        "dataset_revision": "rev-test",
        "mozc_commit": "mozc-test",
        "seed": 1,
        "ctx_max_len": CTX,
        "subsets": {"a.jsonl": sum(s.subset == "a.jsonl" for s in items), "b.jsonl": sum(s.subset == "b.jsonl" for s in items)},
        "total": len(items),
        "charset": "".join(sorted(chars)),
        "cost_stats": {"mean": float(np.mean(costs)), "std": float(np.std(costs))},
        "num_pos_ids": NUM_POS,
        "reading_length": {"min": 2, "max": 5},
        **meta_over,
    }
    write_trainset(path, items, meta, shard_size=shard_size)
    return json.loads((path / "meta.json").read_text(encoding="utf-8"))


def config_dict(trainset: Path, **over: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "seed": 3,
        "trainset": str(trainset),
        "model": {"direction": "causal", "d_model": 16, "layers": 1, "heads": 2, "ffn": 32, "dropout": 0.1,
                  "ctx_max_len": CTX, "max_reading_len": 16, "cand_hidden": 8, "pos_dim": 4,
                  "attention_backend": "auto", "alpha_init": 0.0009},
        "optim": {"lr": 0.01, "alpha_lr": 0.001, "weight_decay": 0.01, "betas": [0.9, 0.999], "eps": 1.0e-8,
                  "warmup_steps": 2, "schedule": "cosine", "min_lr_ratio": 0.1, "grad_clip": 1.0},
        "train": {"steps": 7, "batch_size": 5},
        "runtime": {"device": "cpu", "threads": 2, "num_workers": 0, "log_every": 1, "checkpoint_every": 2},
    }
    for dotted, value in over.items():
        node = d
        *parents, leaf = dotted.split("__")
        for p in parents:
            node = node[p]
        node[leaf] = value
    return d


def write_config(path: Path, trainset: Path, **over: Any) -> Path:
    path.write_text("# test config\n" + yaml.safe_dump(config_dict(trainset, **over), sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def env(tmp_path: Path) -> tuple[Path, Path]:
    trainset = tmp_path / "trainset"
    write_set(trainset)
    return trainset, write_config(tmp_path / "train.yaml", trainset)


def train(config: Path, out: Path, *extra: str) -> int:
    return main(["--config", str(config), "--out-dir", str(out), *extra])


def records(out: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (out / "log.jsonl").read_text(encoding="utf-8").splitlines()]


def params(out: Path) -> dict[str, torch.Tensor]:
    return torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=True)["model"]


def max_param_diff(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> float:
    assert a.keys() == b.keys()
    return max(float((a[k].double() - b[k].double()).abs().max()) if a[k].numel() else 0.0 for k in a)


# --------------------------------------------------------------------------- SC1


def test_sc1_run_writes_config_copy_and_log(env: tuple[Path, Path], tmp_path: Path) -> None:
    trainset, config = env
    out = tmp_path / "run"
    assert train(config, out) == 0
    assert (out / "config.yaml").read_bytes() == config.read_bytes()
    recs = records(out)
    start = recs[0]
    assert list(start) == START_KEYS and start["event"] == "start"
    assert start["seed"] == 3
    assert start["config"] == load_train_config(config).to_dict()
    assert start["config"]["train"] == {"steps": 7, "batch_size": 5, "mix_shards": 1} and start["config"]["model"]["direction"] == "causal"
    assert start["mozc_commit"] == "mozc-test" and start["dataset_revision"] == "rev-test"
    assert start["subsets"] == {"a.jsonl": 6, "b.jsonl": 6} and start["total_samples"] == 12
    assert start["device"] == "cpu" and start["threads"] == 2 and start["torch_version"] == torch.__version__
    assert start["resumed_from_step"] is None
    model = load_checkpoint_model(out / "checkpoint.pt", torch.device("cpu")).model
    assert start["num_parameters"] == sum(p.numel() for p in model.parameters())
    steps = [r for r in recs if r["event"] == "step"]
    assert [r["step"] for r in steps] == list(range(1, 8))
    for r in steps:
        assert set(r) == {"event", "step", "loss", "alpha", "lr", "seconds"} and np.isfinite(r["loss"])
    assert [r["step"] for r in recs if r["event"] == "checkpoint"] == [2, 4, 6, 7]
    assert recs[-1] == {"event": "done", "step": 7}
    # Settings and numbers only: no reading, context, or surface text in the log.
    text = (out / "log.jsonl").read_text(encoding="utf-8")
    assert "あめ" not in text and "今日は" not in text
    assert torch.load(out / "checkpoint.pt", weights_only=True)["step"] == 7
    assert not (out / "checkpoint.pt.tmp").exists()


@pytest.mark.parametrize("direction", ["causal", "bidirectional"])
def test_configs(direction: str) -> None:
    full = load_train_config(CONFIG_DIR / f"train-{direction}.yaml")
    smoke = load_train_config(CONFIG_DIR / f"train-smoke-{direction}.yaml")
    assert full.model.direction == smoke.model.direction == direction
    assert full.trainset == PROJECT_DIR / "data" / "trainset" / "m003"
    assert smoke.trainset == PROJECT_DIR / "data" / "trainset" / "smoke"
    assert full.model.alpha_init == 0.0009 and full.model.ctx_max_len == smoke.model.ctx_max_len == 32
    assert (full.model.d_model, full.model.layers, full.model.heads, full.model.ffn) == (256, 6, 4, 1024)
    assert full.runtime.device == "auto" and full.runtime.threads == 8
    assert smoke.runtime.device == "cpu" and smoke.steps <= 20
    assert full.steps * full.train_batch_size >= 100_000
    other = "bidirectional" if direction == "causal" else "causal"
    a, b = full.to_dict(), load_train_config(CONFIG_DIR / f"train-{other}.yaml").to_dict()
    assert a["model"].pop("direction") != b["model"].pop("direction") and a == b


def test_train_py_wraps_main(tmp_path: Path) -> None:
    source = (PROJECT_DIR / "train.py").read_text(encoding="utf-8")
    assert "from lattice_scorer.training import main" in source and "sys.exit(main())" in source
    for cmd in ([sys.executable, "train.py"], [sys.executable, "-m", "lattice_scorer.training"]):
        proc = subprocess.run([*cmd, "--config", str(tmp_path / "absent.yaml"), "--out-dir", str(tmp_path / "o")],
                              cwd=PROJECT_DIR, capture_output=True, text=True, timeout=120)
        assert proc.returncode == 2, proc.stderr
        assert proc.stderr.startswith("error: config file not found")


# --------------------------------------------------------------------------- config and API


def test_config_errors_name_the_key(env: tuple[Path, Path], tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    trainset, _ = env
    cases = {
        "unknown config key optim.momentum": config_dict(trainset, optim__momentum=0.9),
        "missing config key train.steps": {**config_dict(trainset), "train": {"batch_size": 2}},
        "config key runtime.threads": config_dict(trainset, runtime__threads=0),
        "config key model: unknown model config key colour": config_dict(trainset, model__colour=1),
        "unknown config key extra": {**config_dict(trainset), "extra": 1},
        "config key seed": config_dict(trainset, seed="x"),
    }
    for i, (message, raw) in enumerate(cases.items()):
        path = tmp_path / f"bad{i}.yaml"
        path.write_text(yaml.safe_dump(raw), encoding="utf-8")
        with pytest.raises(TrainConfigError, match=message):
            load_train_config(path)
        assert train(path, tmp_path / f"o{i}") == 2
        assert message in capsys.readouterr().err
    # runtime is optional (threads default 8).
    raw = config_dict(trainset)
    del raw["runtime"]
    path = tmp_path / "noruntime.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert load_train_config(path).runtime.threads == 8

    # Missing trainset and a ctx_max_len that disagrees with the trainset: exit 2 naming them.
    assert train(write_config(tmp_path / "m.yaml", tmp_path / "nowhere"), tmp_path / "o-m") == 2
    assert "error: trainset directory not found" in capsys.readouterr().err
    assert train(write_config(tmp_path / "c.yaml", trainset, model__ctx_max_len=4), tmp_path / "o-c") == 2
    assert "model.ctx_max_len" in capsys.readouterr().err
    assert not (tmp_path / "o-c" / "log.jsonl").exists()


def test_trainer_api(env: tuple[Path, Path]) -> None:
    trainset, config = env
    cfg = load_train_config(config)
    assert cfg.trainset == trainset and cfg.train_batch_size == 5
    trainer = Trainer(cfg, torch.device("cpu"))
    assert trainer.step == 0
    batches = trainer.batches()
    first = next(batches)
    assert isinstance(first, ModelBatch) and first.tokens.device.type == "cpu" and first.packed.batch_size == 5
    loss = trainer.train_step(first)
    assert isinstance(loss, float) and np.isfinite(loss) and trainer.step == 1
    trainer.train_step(next(batches))
    assert trainer.step == 2

    # The resume position follows from the step alone: batches from step 2 equal batch 3, 4 of a fresh stream.
    fresh = Trainer(cfg, torch.device("cpu")).batches()
    stream = [next(fresh) for _ in range(5)]
    later = trainer.batches()
    for expected in stream[2:]:
        got = next(later)
        assert torch.equal(got.tokens, expected.tokens) and torch.equal(got.node_cost, expected.node_cost)
    assert len(list(trainer.batches(limit=2))) == 2


def test_epoch_order_is_shard_major_and_seeded() -> None:
    sizes = (5, 5, 2)
    shard, local = epoch_order(3, 0, sizes)
    assert len(shard) == 12
    runs = [int(s) for i, s in enumerate(shard) if i == 0 or s != shard[i - 1]]
    assert sorted(runs) == [0, 1, 2]  # each shard read once, contiguously
    for s in range(3):
        assert sorted(local[shard == s].tolist()) == list(range(sizes[s]))
    again = epoch_order(3, 0, sizes)
    assert np.array_equal(again[0], shard) and np.array_equal(again[1], local)
    other = [epoch_order(3, e, sizes) for e in (1, 2, 3)]
    assert any(not np.array_equal(o[1], local) or not np.array_equal(o[0], shard) for o in other)


def test_non_finite_loss_exits_1_naming_the_step(env: tuple[Path, Path], tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch,
                                                 capsys: pytest.CaptureFixture[str]) -> None:
    _, config = env
    real = loop_module.crf_loss
    monkeypatch.setattr(loop_module, "crf_loss", lambda *a: real(*a) * float("nan"))
    assert train(config, tmp_path / "nan") == 1
    err = capsys.readouterr().err
    assert "error: non-finite loss" in err and "at step 1" in err
    assert not [r for r in records(tmp_path / "nan") if r["event"] in ("step", "done")]


# --------------------------------------------------------------------------- E4


def test_e4_vocab_from_training_chars_saved_with_checkpoint(env: tuple[Path, Path], tmp_path: Path) -> None:
    trainset, config = env
    meta = json.loads((trainset / "meta.json").read_text(encoding="utf-8"))
    trainer = Trainer(load_train_config(config), torch.device("cpu"))
    assert trainer.vocab == Vocab.build(meta["charset"])
    for ch in "a1１%A=xあ雨今":  # identity-node digits/Latin/symbols, readings, contexts, surfaces
        assert trainer.vocab.encode(ch) != [Vocab.UNK], ch

    out = tmp_path / "run"
    assert train(config, out, "--stop-after-steps", "2") == 0
    # The vocabulary travels with the checkpoint: a resume reuses the saved one even if meta.json's charset changed.
    changed = dict(meta, charset=meta["charset"] + "ん")
    (trainset / "meta.json").write_text(json.dumps(changed, ensure_ascii=False), encoding="utf-8")
    assert train(config, out) == 0
    loaded = load_checkpoint_model(out / "checkpoint.pt", torch.device("cpu"))
    assert isinstance(loaded, LoadedModel) and loaded.step == 7
    assert loaded.vocab == trainer.vocab and loaded.vocab.encode("ん") == [Vocab.UNK]
    assert not loaded.model.training and loaded.model_config == load_train_config(config).model
    assert loaded.cost_stats == trainer.cost_stats
    assert loaded.meta == {"seed": 3, "config": load_train_config(config).to_dict(), "mozc_commit": "mozc-test",
                           "dataset_revision": "rev-test", "subsets": {"a.jsonl": 6, "b.jsonl": 6}}

    # Characters outside the vocabulary map to UNK (context, reading surface) and scoring does not fail.
    lat = Lattice("a1%", [bos(), Node(0, 1, "Ω", 1, 1, 32767, 0), Node(1, 2, "1", 1, 1, 32767, 0),
                          Node(2, 3, "€", 3, 3, 32767, 0), eos(3)])
    item = ModelItem(left_context="😀Zん", reading="a1%", packed=pack_sample(lat, conn(), gold_paths(lat, "Ω1€")))
    batch = build_batch([item], loaded.vocab, loaded.cost_stats, CTX)
    assert batch.tokens[0, :3].tolist() == [Vocab.UNK, Vocab.UNK, Vocab.UNK]
    assert Vocab.UNK in batch.surface_ids.tolist()[1]
    with torch.no_grad():
        loss, _, _ = batch_loss(loaded.model, batch)
    assert torch.isfinite(loss)

    with pytest.raises(FileNotFoundError, match="nope.pt"):
        load_checkpoint_model(tmp_path / "nope.pt", torch.device("cpu"))


# --------------------------------------------------------------------------- E5


def _e5_batch(trainset: Path, config: Path) -> tuple[Trainer, ModelBatch]:
    trainer = Trainer(load_train_config(config), torch.device("cpu"))
    trainer.model.eval()
    return trainer, next(trainer.batches())


def test_e5_bf16_autocast_loss_matches_fp32(env: tuple[Path, Path]) -> None:
    trainset, config = env
    trainer, batch = _e5_batch(trainset, config)
    with torch.no_grad():
        fp32, nodes, edges = batch_loss(trainer.model, batch)
        bf16, nodes_bf, edges_bf = batch_loss(trainer.model, batch, "cpu")
    # CRF inputs are fp32 even under autocast; the loss is finite.
    for t in (nodes, edges, nodes_bf, edges_bf, fp32, bf16):
        assert t.dtype == torch.float32
    assert torch.isfinite(fp32) and torch.isfinite(bf16)
    assert abs(float(bf16) - float(fp32)) <= 1e-2 * abs(float(fp32))
    # The forward really ran in bf16 under autocast (CPU proxy for the GPU path).
    assert not torch.equal(nodes, nodes_bf)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU not available (torch.cuda.is_available() is False)")
def test_e5_gpu_bf16_loss_matches_cpu_fp32(env: tuple[Path, Path]) -> None:
    trainset, config = env
    trainer, batch = _e5_batch(trainset, config)
    with torch.no_grad():
        cpu, _, _ = batch_loss(trainer.model, batch)
        trainer.model.to("cuda")
        gpu, nodes, edges = batch_loss(trainer.model, batch.to("cuda"), "cuda")
    assert nodes.dtype == edges.dtype == gpu.dtype == torch.float32 and torch.isfinite(gpu)
    assert abs(float(gpu) - float(cpu)) <= 1e-2 * abs(float(cpu))


# --------------------------------------------------------------------------- E9


def test_e9_resume_matches_uninterrupted(env: tuple[Path, Path], tmp_path: Path) -> None:
    trainset, config = env
    straight = tmp_path / "straight"
    assert train(config, straight) == 0
    # Stop at step 3 (mid-epoch: 15 of 12 samples consumed), then resume with a DataLoader worker:
    # runtime keys are not part of the resume identity and results must not depend on num_workers.
    resumed = tmp_path / "resumed"
    assert train(config, resumed, "--stop-after-steps", "3") == 0
    assert records(resumed)[-1] == {"event": "stopped", "step": 3}
    worker_config = write_config(tmp_path / "workers.yaml", trainset, runtime__num_workers=1)
    assert train(worker_config, resumed) == 0
    recs = records(resumed)
    starts = [r for r in recs if r["event"] == "start"]
    assert [s["resumed_from_step"] for s in starts] == [None, 3]
    assert [r["step"] for r in recs if r["event"] == "step"] == list(range(1, 8))
    assert recs[-1] == {"event": "done", "step": 7}
    diff = max_param_diff(params(straight), params(resumed))
    assert diff <= 1e-6, diff
    a = torch.load(straight / "checkpoint.pt", weights_only=True)
    b = torch.load(resumed / "checkpoint.pt", weights_only=True)
    assert a["step"] == b["step"] == 7
    assert torch.equal(a["rng"]["torch"], b["rng"]["torch"])
    # Per-step losses agree too.
    la = [r["loss"] for r in records(straight) if r["event"] == "step"]
    lb = [r["loss"] for r in recs if r["event"] == "step"]
    assert np.allclose(la, lb, rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------------------- E10


def test_e10_checkpoint_write_is_atomic(env: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                        capsys: pytest.CaptureFixture[str]) -> None:
    trainset, config = env
    out = tmp_path / "run"
    real = checkpoint_module._serialize
    calls = {"n": 0}

    def interrupted(obj: Any, fh: Any) -> None:
        calls["n"] += 1
        if calls["n"] == 2:  # the step-4 checkpoint: write half a file, then die
            fh.write(b"PK\x03\x04partial checkpoint bytes")
            raise OSError("simulated interruption while writing the checkpoint")
        real(obj, fh)

    monkeypatch.setattr(checkpoint_module, "_serialize", interrupted)
    assert train(config, out) == 1
    assert "simulated interruption" in capsys.readouterr().err
    # The previous checkpoint is intact and loadable; only the temp file is broken.
    assert (out / "checkpoint.pt.tmp").exists()
    assert load_checkpoint_model(out / "checkpoint.pt", torch.device("cpu")).step == 2
    assert torch.load(out / "checkpoint.pt", weights_only=True)["step"] == 2

    monkeypatch.setattr(checkpoint_module, "_serialize", real)
    assert train(config, out) == 0
    starts = [r for r in records(out) if r["event"] == "start"]
    assert [s["resumed_from_step"] for s in starts] == [None, 2]
    assert not (out / "checkpoint.pt.tmp").exists()
    straight = tmp_path / "straight"
    assert train(config, straight) == 0
    assert max_param_diff(params(straight), params(out)) <= 1e-6


# --------------------------------------------------------------------------- E11


def test_e11_fresh_complete_and_mismatch(env: tuple[Path, Path], tmp_path: Path,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    trainset, config = env
    out = tmp_path / "run"
    assert train(config, out) == 0
    assert records(out)[0]["resumed_from_step"] is None
    ckpt = (out / "checkpoint.pt").read_bytes()
    n = len(records(out))

    # Complete: no further training, checkpoint untouched.
    assert train(config, out) == 0
    new = records(out)[n:]
    assert [r["event"] for r in new] == ["start", "already_complete"]
    assert new[0]["resumed_from_step"] == 7 and new[1] == {"event": "already_complete", "step": 7}
    assert (out / "checkpoint.pt").read_bytes() == ckpt
    # runtime keys are not part of the identity.
    assert train(write_config(tmp_path / "rt.yaml", trainset, runtime__threads=1, runtime__log_every=3), out) == 0
    assert records(out)[-1]["event"] == "already_complete"
    capsys.readouterr()

    def expect_mismatch(cfg_path: Path, item: str) -> None:
        before = (out / "log.jsonl").read_bytes()
        assert train(cfg_path, out) == 2
        assert f"error: checkpoint mismatch: {item}" in capsys.readouterr().err
        assert (out / "log.jsonl").read_bytes() == before and (out / "checkpoint.pt").read_bytes() == ckpt

    expect_mismatch(write_config(tmp_path / "d.yaml", trainset, model__d_model=32), "config.model.d_model")
    expect_mismatch(write_config(tmp_path / "s.yaml", trainset, train__steps=9), "config.train.steps")
    expect_mismatch(write_config(tmp_path / "seed.yaml", trainset, seed=4), "config.seed")
    expect_mismatch(write_config(tmp_path / "lr.yaml", trainset, optim__lr=0.02), "config.optim.lr")
    # A refused invocation leaves the out dir as it was (config.yaml is from the last accepted run).
    assert (out / "config.yaml").read_bytes() == (tmp_path / "rt.yaml").read_bytes()

    meta_path = trainset / "meta.json"
    original = json.loads(meta_path.read_text(encoding="utf-8"))
    for key, value in (("mozc_commit", "other-mozc"), ("dataset_revision", "other-rev"),
                       ("subsets", {"a.jsonl": 6, "b.jsonl": 5})):
        meta_path.write_text(json.dumps(dict(original, **{key: value}), ensure_ascii=False), encoding="utf-8")
        expect_mismatch(config, key)
    meta_path.write_text(json.dumps(original, ensure_ascii=False), encoding="utf-8")
    assert train(config, out) == 0


# --------------------------------------------------------------------------- real smoke run


def test_real_smoke_log() -> None:
    value = os.environ.get(LOG_ENV)
    if not value:
        pytest.skip(f"{LOG_ENV} not set (names the log.jsonl of the stop-then-resume smoke run)")
    path = Path(value)
    assert path.is_file(), f"{LOG_ENV}={value}: file not found"
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    stopped = [i for i, r in enumerate(recs) if r == {"event": "stopped", "step": 2}]
    assert stopped, "no stopped record at step 2"
    later_starts = [r for r in recs[stopped[0]:] if r["event"] == "start" and r["resumed_from_step"] == 2]
    assert later_starts, "no start record with resumed_from_step 2 after the stop"
    start = recs[0]
    assert start["event"] == "start" and start["resumed_from_step"] is None and list(start) == START_KEYS
    steps = start["config"]["train"]["steps"]
    assert recs[-1] == {"event": "done", "step": steps}
    for r in (start, later_starts[0]):
        assert r["mozc_commit"] == MOZC_COMMIT and r["dataset_revision"] == DATASET_REVISION
        assert r["seed"] == r["config"]["seed"]
        assert r["subsets"] and all(isinstance(v, int) and v > 0 for v in r["subsets"].values())
        assert r["total_samples"] == sum(r["subsets"].values())
        assert r["device"] in ("cpu", "cuda:0") and r["threads"] >= 1
        assert isinstance(r["num_parameters"], int) and r["num_parameters"] > 0
    assert [r["step"] for r in recs if r["event"] == "step"][-1] == steps


# --------------------------------------------------------------------------- M004: shard mixing, snapshots, configs


def _window_concat(seed: int, epoch: int, sizes: tuple[int, ...], mix: int) -> tuple[np.ndarray, np.ndarray]:
    windows = list(epoch_windows(seed, epoch, sizes, mix))
    return np.concatenate([w[0] for w in windows]), np.concatenate([w[1] for w in windows])


def test_mix_shards_1_equals_m003_epoch_order() -> None:
    sizes = (5, 5, 2, 7)
    for epoch in range(4):
        shard, local = epoch_order(3, epoch, sizes)
        mixed_shard, mixed_local = _window_concat(3, epoch, sizes, 1)
        assert np.array_equal(shard, mixed_shard) and np.array_equal(local, mixed_local)


def test_mix_shards_windows_mix_and_cover_each_sample_once(env: tuple[Path, Path]) -> None:
    sizes = (5, 5, 2, 7, 4, 6)
    shard, local = _window_concat(3, 0, sizes, 3)
    assert sorted(zip(shard.tolist(), local.tolist())) == [(s, i) for s, n in enumerate(sizes) for i in range(n)]
    windows = list(epoch_windows(3, 0, sizes, 3))
    assert len(windows) == 2
    for w_shard, _ in windows:
        assert len(set(w_shard.tolist())) == 3
        # Samples of the window's shards are interleaved, not shard by shard.
        runs = sum(1 for i in range(1, len(w_shard)) if w_shard[i] != w_shard[i - 1]) + 1
        assert runs > 3
    again = _window_concat(3, 0, sizes, 3)
    assert np.array_equal(again[0], shard) and np.array_equal(again[1], local)
    assert not np.array_equal(_window_concat(3, 1, sizes, 3)[1], local)

    # The loader holds at most mix_shards shards, reads each shard once per epoch, and its first batch
    # mixes samples of several shards.
    trainset, config = env
    cfg = load_train_config(config)
    trainer = Trainer(cfg, torch.device("cpu"))
    reads: list[int] = []
    real = trainer.trainset.read_shard

    def counting(i: int) -> Any:
        reads.append(i)
        return real(i)

    trainer.trainset.read_shard = counting  # type: ignore[method-assign]
    shards = len(trainer.trainset.shard_sizes)
    items = BatchItems(trainer.trainset, cfg.seed, 4, 0, limit=3, mix_shards=2)  # 12 samples = one epoch
    batches = list(items)
    assert items.max_loaded == 2 and sorted(reads) == list(range(shards))
    seen = [(b.reading, b.left_context) for batch in batches for b in batch]
    expected = [(s.reading, s.left_context) for s in samples(12)]
    assert sorted(seen) == sorted(expected)
    shard_of, _ = next(epoch_windows(cfg.seed, 0, trainer.trainset.shard_sizes, 2))
    assert len(set(shard_of[:4].tolist())) > 1


def test_mix_shards_resume_matches_uninterrupted(env: tuple[Path, Path], tmp_path: Path) -> None:
    trainset, _ = env
    config = write_config(tmp_path / "mix.yaml", trainset, train__mix_shards=2)
    assert load_train_config(config).identity()["train"]["mix_shards"] == 2
    straight = tmp_path / "straight"
    assert train(config, straight) == 0
    resumed = tmp_path / "resumed"
    assert train(config, resumed, "--stop-after-steps", "3") == 0
    assert train(write_config(tmp_path / "mix-w.yaml", trainset, train__mix_shards=2, runtime__num_workers=1),
                 resumed) == 0
    assert records(resumed)[-1] == {"event": "done", "step": 7}
    assert max_param_diff(params(straight), params(resumed)) <= 1e-6
    la = [r["loss"] for r in records(straight) if r["event"] == "step"]
    lb = [r["loss"] for r in records(resumed) if r["event"] == "step"]
    assert np.allclose(la, lb, rtol=1e-6, atol=1e-6)
    # The order differs from mix_shards 1, and mix_shards is part of the resume identity.
    plain = tmp_path / "plain"
    assert train(write_config(tmp_path / "plain.yaml", trainset), plain) == 0
    assert la != [r["loss"] for r in records(plain) if r["event"] == "step"]
    assert train(write_config(tmp_path / "plain2.yaml", trainset), straight) == 2


def test_snapshots_written_atomically_loadable_and_ignored_on_resume(env: tuple[Path, Path], tmp_path: Path) -> None:
    trainset, _ = env
    config = write_config(tmp_path / "snap.yaml", trainset, runtime__snapshot_every=3)
    assert load_train_config(config).runtime.snapshot_every == 3
    assert "snapshot_every" not in json.dumps(load_train_config(config).identity())
    out = tmp_path / "run"
    assert train(config, out, "--stop-after-steps", "4") == 0
    assert sorted(p.name for p in out.glob("snapshot-*")) == ["snapshot-3.pt"]
    # A corrupt snapshot does not affect resume: resume reads checkpoint.pt only.
    (out / "snapshot-3.pt").write_bytes(b"not a checkpoint")
    assert train(config, out) == 0
    names = sorted(p.name for p in out.iterdir())
    assert "snapshot-3.pt" in names and "snapshot-6.pt" in names and not any(n.endswith(".tmp") for n in names)
    recs = records(out)
    assert [r for r in recs if r["event"] == "snapshot"] == [
        {"event": "snapshot", "step": 3, "file": "snapshot-3.pt"},
        {"event": "snapshot", "step": 6, "file": "snapshot-6.pt"},
    ]
    assert recs[-1] == {"event": "done", "step": 7}
    snap = load_checkpoint_model(out / "snapshot-6.pt", torch.device("cpu"))
    assert snap.step == 6 and snap.meta["config"] == load_train_config(config).to_dict()
    payload = torch.load(out / "snapshot-6.pt", weights_only=True)
    assert "optimizer" not in payload and "rng" not in payload
    # Same results as a run without snapshots (snapshot_every is runtime-only).
    plain = tmp_path / "plain"
    assert train(write_config(tmp_path / "plain.yaml", trainset), plain) == 0
    assert max_param_diff(params(plain), params(out)) <= 1e-6
    assert not list(plain.glob("snapshot-*"))


def test_m003_config_and_checkpoint_still_load(env: tuple[Path, Path], tmp_path: Path) -> None:
    trainset, config = env
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    assert "mix_shards" not in raw["train"] and "snapshot_every" not in raw["runtime"]
    cfg = load_train_config(config)
    assert cfg.mix_shards == 1 and cfg.runtime.snapshot_every == 0
    assert cfg.to_dict()["train"]["mix_shards"] == 1 and cfg.to_dict()["runtime"]["snapshot_every"] == 0
    for name in ("train-causal", "train-bidirectional", "train-smoke-causal", "train-smoke-bidirectional"):
        m003 = load_train_config(CONFIG_DIR / f"{name}.yaml")
        assert m003.mix_shards == 1 and m003.runtime.snapshot_every == 0 and not m003.model.h_last
    with pytest.raises(TrainConfigError, match="config key train.mix_shards"):
        load_train_config(write_config(tmp_path / "bad.yaml", trainset, train__mix_shards=0))
    with pytest.raises(TrainConfigError, match="config key runtime.snapshot_every"):
        load_train_config(write_config(tmp_path / "bad2.yaml", trainset, runtime__snapshot_every=-1))

    # An M003-era checkpoint (config stored without mix_shards, snapshot_every, or model.h_last) resumes.
    out = tmp_path / "run"
    assert train(config, out, "--stop-after-steps", "2") == 0
    payload = torch.load(out / "checkpoint.pt", weights_only=True)
    del payload["config"]["train"]["mix_shards"], payload["config"]["runtime"]["snapshot_every"]
    del payload["config"]["model"]["h_last"]
    torch.save(payload, out / "checkpoint.pt")
    assert load_checkpoint_model(out / "checkpoint.pt", torch.device("cpu")).model_config.h_last is False
    assert train(config, out) == 0
    assert records(out)[-1] == {"event": "done", "step": 7}


def test_m004_configs() -> None:
    smoke = load_train_config(CONFIG_DIR / "train-smoke-causal-hlast.yaml")
    m003_smoke = load_train_config(CONFIG_DIR / "train-smoke-causal.yaml")
    assert smoke.model.h_last and smoke.model.direction == "causal"
    assert smoke.model.to_dict() == {**m003_smoke.model.to_dict(), "h_last": True}
    assert smoke.mix_shards == 2 and smoke.runtime.snapshot_every == 4 and smoke.steps == 8
    assert smoke.runtime.device == "cpu" and smoke.trainset == PROJECT_DIR / "data" / "trainset" / "smoke-parallel"
    runs = {name: load_train_config(CONFIG_DIR / f"train-m004-{name}.yaml")
            for name in ("2m-causal", "2m-bidirectional", "400k-causal", "400k-causal-hlast")}
    for name, cfg in runs.items():
        assert cfg.mix_shards >= 2 and cfg.runtime.snapshot_every > 0
        assert cfg.steps // cfg.runtime.snapshot_every >= 2, name
        assert cfg.trainset == PROJECT_DIR / "data" / "trainset" / ("m004-2m" if name.startswith("2m") else "m004-400k")
        assert cfg.model.h_last == (name == "400k-causal-hlast")


def test_smoke_hlast_model_trains_on_cpu(env: tuple[Path, Path], tmp_path: Path) -> None:
    trainset, _ = env
    config = write_config(tmp_path / "hlast.yaml", trainset, model__h_last=True, train__mix_shards=2,
                          runtime__snapshot_every=4)
    out = tmp_path / "run"
    assert train(config, out) == 0
    recs = records(out)
    assert recs[0]["config"]["model"]["h_last"] is True and list(recs[0]) == START_KEYS
    assert recs[-1] == {"event": "done", "step": 7}
    assert all(np.isfinite(r["loss"]) for r in recs if r["event"] == "step")
    plain = tmp_path / "plain"
    assert train(write_config(tmp_path / "p.yaml", trainset, train__mix_shards=2), plain) == 0
    assert recs[0]["num_parameters"] > records(plain)[0]["num_parameters"]
    assert load_checkpoint_model(out / "snapshot-4.pt", torch.device("cpu")).model_config.h_last
