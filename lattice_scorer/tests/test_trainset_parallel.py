"""M004 training-set build: parallel (E1), resumable (E2), stream-to-end, row counts, CLI (INTENT SC3).

Offline: the fixture dictionaries and synthetic in-memory streams of
``test_trainset``; spawn workers receive the fixture dictionaries by value
(``InlineResources``). No network, no Mozc download.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import yaml

from lattice_scorer.data.stream import DATASET_REVISION, SUBSETS
from lattice_scorer.dict.loader import CONNECTION_FILE, DICTIONARY_FILES, ID_DEF_FILE
from lattice_scorer.evalset.partition import is_train_row
from lattice_scorer.trainset import __main__ as cli
from lattice_scorer.trainset import open_trainset
from lattice_scorer.trainset.build import (
    BUILD_LOG_FILE,
    PROGRESS_FILE,
    TrainsetDirError,
    build_trainset,
    count_subsets,
)
from lattice_scorer.trainset.config import ConfigError, load_trainset_config
from lattice_scorer.trainset.shards import shard_name
from test_trainset import (
    CONNECTION,
    ENTRIES,
    NORMALIZER,
    NUM_POS_IDS,
    PROJECT,
    STREAMS,
    UNK,
    _config,
    _stream,
    _write_configs,
)


def _build(out: Path, cfg=None, stream=_stream, **kwargs):
    kwargs.setdefault("chunk_size", 5)  # small chunks: many in flight, out-of-order completion is likely
    return build_trainset(cfg or _config(), out, NORMALIZER, ENTRIES, CONNECTION, NUM_POS_IDS, stream, **kwargs)


def _tree(path: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(path.iterdir()) if p.name != BUILD_LOG_FILE}


def _log_events(path: Path) -> list[dict]:
    return [json.loads(line) for line in (path / BUILD_LOG_FILE).read_text(encoding="utf-8").splitlines()]


# --- E1 ------------------------------------------------------------------------


def test_e1_parallel_equals_single_process(tmp_path: Path) -> None:
    trees = {}
    metas = {}
    for workers in (1, 2, 3):
        metas[workers] = _build(tmp_path / f"w{workers}", workers=workers)
        trees[workers] = _tree(tmp_path / f"w{workers}")
    assert metas[1] == metas[2] == metas[3]
    assert trees[1] == trees[2] == trees[3]
    assert list(trees[1]) == ["meta.json", *[shard_name(i) for i in range(len(metas[1]["shard_sizes"]))]]
    assert metas[1]["total"] == 120 and len(metas[1]["shard_sizes"]) == 8

    # The chunk size (worker task granularity) does not change the result either.
    _build(tmp_path / "chunk1", workers=2, chunk_size=1)
    assert _tree(tmp_path / "chunk1") == trees[1]

    # Same set, same order: the decoded rows agree sample for sample.
    a = [(s.subset, s.source_row_index, s.augment, s.reading) for s in open_trainset(tmp_path / "w1")]
    b = [(s.subset, s.source_row_index, s.augment, s.reading) for s in open_trainset(tmp_path / "w3")]
    assert a == b and len(set((x[0], x[1]) for x in a)) == len(a)

    # Neither the worker count nor timings reach meta.json.
    text = (tmp_path / "w3" / "meta.json").read_text(encoding="utf-8")
    assert "workers" not in text and "seconds" not in text


def test_e1_streamed_counters_match_serial_when_capped(tmp_path: Path) -> None:
    # Workers draw candidates ahead of the cap; the recorded stream counters stay those of the serial build.
    cfg = _config(rows_per_subset=7, shard_size=4, buffer_size=10)
    one = _build(tmp_path / "one", cfg, workers=1, chunk_size=50)
    three = _build(tmp_path / "three", cfg, workers=3, chunk_size=3)
    assert one == three and _tree(tmp_path / "one") == _tree(tmp_path / "three")
    for subset in SUBSETS:
        assert one["per_subset"][subset]["streamed"] < len(STREAMS[subset])


# --- E2 ------------------------------------------------------------------------


def test_e2_resume_equals_uninterrupted(tmp_path: Path) -> None:
    full = _build(tmp_path / "full", workers=1)
    expected = _tree(tmp_path / "full")
    out = tmp_path / "resumed"

    # Stopped after two shards by a 2-worker build: no meta.json, the trainset refuses to open.
    assert _build(out, workers=2, stop_after_shards=2) is None
    assert sorted(p.name for p in out.iterdir()) == [PROGRESS_FILE, shard_name(0), shard_name(1)]
    with pytest.raises(FileNotFoundError, match="meta.json"):
        open_trainset(out)
    assert {n: expected[n] for n in (shard_name(0), shard_name(1))} == {n: _tree(out)[n] for n in (shard_name(0), shard_name(1))}

    # A half-written temporary shard and a truncated, unrecorded shard file are ignored and replaced.
    (out / (shard_name(2) + ".tmp")).write_bytes(b"PK\x03\x04 partial")
    (out / shard_name(2)).write_bytes(expected[shard_name(2)][:100])
    assert _build(out, workers=3, stop_after_shards=1) is None
    assert sorted(p.name for p in out.iterdir()) == [PROGRESS_FILE, *[shard_name(i) for i in range(3)]]

    # Resume to the end with yet another worker count: byte-identical to the uninterrupted build.
    assert _build(out, workers=1) == full
    assert _tree(out) == expected

    # A complete build is a no-op.
    messages: list[str] = []
    assert _build(out, workers=2, log=messages.append) == full
    assert any("already complete" in m for m in messages)
    assert _tree(out) == expected


class _Crash(RuntimeError):
    pass


def _crashing_stream(subset: str, after: int):
    def gen():
        for i, row in enumerate(STREAMS[subset]):
            if subset == SUBSETS[1] and i == after:
                raise _Crash("simulated crash")
            yield row

    return gen()


def test_e2_worker_backed_build_crashes_mid_shard_and_resumes(tmp_path: Path) -> None:
    cfg = _config(rows_per_subset=100000, shard_size=16)
    full = _build(tmp_path / "full", cfg, workers=1)
    expected = _tree(tmp_path / "full")
    out = tmp_path / "crashed"
    # The second subset's stream dies partway: samples already drawn but not yet in a complete shard are lost.
    with pytest.raises(_Crash):
        _build(out, cfg, stream=lambda s: _crashing_stream(s, 400), workers=2)
    progress = json.loads((out / PROGRESS_FILE).read_text(encoding="utf-8"))
    done = len(progress["shard_sizes"])
    assert 0 < done < len(full["shard_sizes"]) and progress["subset_index"] == 1
    assert "meta.json" not in {p.name for p in out.iterdir()}
    assert sorted(_SHARDS(out)) == [shard_name(i) for i in range(done)]

    assert _build(out, cfg, workers=3) == full
    assert _tree(out) == expected


def _SHARDS(path: Path) -> list[str]:
    return [p.name for p in path.iterdir() if p.name.startswith("shard-")]


# --- stream to the end and counts -------------------------------------------------


def test_rows_per_subset_all_streams_to_the_end(tmp_path: Path) -> None:
    meta = _build(tmp_path / "all", _config(rows_per_subset=None), workers=2)
    capped = _build(tmp_path / "big", _config(rows_per_subset=100000), workers=1)
    assert meta["config"]["rows_per_subset"] == "all"
    for subset in SUBSETS:
        stats = meta["per_subset"][subset]
        assert stats["streamed"] == len(STREAMS[subset])
        assert stats["train_partition"] == sum(is_train_row(r, NORMALIZER) for r in STREAMS[subset])
        assert stats["selected"] == stats["covered"] == meta["subsets"][subset] > 0
        assert stats["selected"] + sum(stats["dropped"].values()) == stats["prepared"] == stats["train_partition"]
    assert meta["per_subset"] == capped["per_subset"]
    shards = {k: v for k, v in _tree(tmp_path / "all").items() if k != "meta.json"}
    assert shards == {k: v for k, v in _tree(tmp_path / "big").items() if k != "meta.json"}


def test_count_subsets() -> None:
    result = count_subsets(_config(rows_per_subset=1), NORMALIZER, _stream)
    assert result["dataset_revision"] == DATASET_REVISION
    assert set(result) == {"dataset_revision", "subsets", "seconds"} and isinstance(result["seconds"], float)
    for subset in SUBSETS:
        assert result["subsets"][subset] == {
            "rows": len(STREAMS[subset]),
            "train_partition": sum(is_train_row(r, NORMALIZER) for r in STREAMS[subset]),
        }


# --- directory guards ------------------------------------------------------------


def test_directory_guards(tmp_path: Path) -> None:
    _build(tmp_path / "a")
    with pytest.raises(TrainsetDirError, match="different config"):
        _build(tmp_path / "a", _config(seed=5))
    # An unfinished build of another config is not resumed either.
    assert _build(tmp_path / "b", stop_after_shards=1) is None
    with pytest.raises(TrainsetDirError, match="unfinished build of a different config"):
        _build(tmp_path / "b", _config(ctx_max_len=4))
    # Unknown files: refused, nothing deleted.
    (tmp_path / "c").mkdir()
    (tmp_path / "c" / "notes.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(TrainsetDirError, match="notes.txt"):
        _build(tmp_path / "c")
    assert (tmp_path / "c" / "notes.txt").read_text(encoding="utf-8") == "keep"
    # Shards without a progress record (not from this builder): refused.
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / shard_name(0)).write_bytes(b"x")
    with pytest.raises(TrainsetDirError, match="without"):
        _build(tmp_path / "d")
    assert (tmp_path / "d" / shard_name(0)).read_bytes() == b"x"


def test_build_log_records_workers(tmp_path: Path) -> None:
    out = tmp_path / "logged"
    assert _build(out, workers=2, stop_after_shards=3, build_log=True) is None
    _build(out, workers=3, build_log=True)
    events = _log_events(out)
    assert [e["event"] for e in events][0] == "start" and events[0]["workers"] == 2
    kinds = [e["event"] for e in events]
    assert kinds.count("progress") >= 3 and "stopped" in kinds and "resume" in kinds and kinds[-1] == "done"
    done = events[-1]
    assert done["workers"] == 3 and done["total"] == 120
    for key in ("samples", "seconds", "samples_per_second"):
        assert isinstance(done[key], (int, float))
    assert done["samples"] == 120 - 3 * 16
    # The log is not part of the build: the tree equals an unlogged build.
    _build(tmp_path / "plain")
    assert _tree(out) == _tree(tmp_path / "plain")


# --- configs and CLI -------------------------------------------------------------


def test_configs_load() -> None:
    m003 = load_trainset_config(PROJECT / "configs" / "trainset.yaml")
    assert m003.workers == 1 and m003.as_meta()["rows_per_subset"] == 50000 and "workers" not in m003.as_meta()
    big = load_trainset_config(PROJECT / "configs" / "trainset-m004-2m.yaml")
    small = load_trainset_config(PROJECT / "configs" / "trainset-m004-400k.yaml")
    smoke = load_trainset_config(PROJECT / "configs" / "trainset-smoke-parallel.yaml")
    thr = load_trainset_config(PROJECT / "configs" / "trainset-throughput.yaml")
    assert (big.rows_per_subset, small.rows_per_subset, smoke.rows_per_subset) == (1_000_000, 200_000, 100)
    assert big.out_dir.as_posix().endswith("lattice_scorer/data/trainset/m004-2m")
    assert small.out_dir.as_posix().endswith("lattice_scorer/data/trainset/m004-400k")
    assert smoke.out_dir.as_posix().endswith("lattice_scorer/data/trainset/smoke-parallel")
    assert thr.out_dir.as_posix().endswith("lattice_scorer/data/trainset/throughput")
    assert (smoke.shard_size, smoke.workers, smoke.buffer_size) == (32, 2, 1000)
    assert big.shard_size == small.shard_size == 1000 and big.workers > 1
    for cfg in (big, small, smoke, thr):
        assert (cfg.fractions, cfg.seed, cfg.ctx_max_len, cfg.subsets) == (
            m003.fractions,
            m003.seed,
            m003.ctx_max_len,
            m003.subsets,
        )
        assert cfg.evalset_config == m003.evalset_config


def test_config_rows_all_and_workers_validation(tmp_path: Path) -> None:
    good = _write_configs(tmp_path, [], rows_per_subset="all", workers=4)
    cfg = load_trainset_config(good)
    assert cfg.rows_per_subset is None and cfg.workers == 4
    for i, (key, value, expected) in enumerate(
        [("rows_per_subset", "many", "rows_per_subset"), ("workers", 0, "workers"), ("workers", "2", "workers")]
    ):
        d = tmp_path / f"bad{i}"
        d.mkdir()
        with pytest.raises(ConfigError, match=expected):
            load_trainset_config(_write_configs(d, [], **{key: value}))


@dataclasses.dataclass
class _FakeMozc:
    entries: dict
    connection: object
    pos: dict

    def pos_id(self, label: str) -> int:
        return UNK


def _cli_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **overrides) -> tuple[Path, Path]:
    config = _write_configs(tmp_path, [], **overrides)
    evalset_path = tmp_path / "evalset.yaml"
    evalset = yaml.safe_load(evalset_path.read_text(encoding="utf-8"))
    evalset["lattice"]["unk_pos_id"] = UNK
    evalset_path.write_text(yaml.safe_dump(evalset), encoding="utf-8")
    mozc = tmp_path / "mozc"
    mozc.mkdir(exist_ok=True)
    for name in (*DICTIONARY_FILES, CONNECTION_FILE, ID_DEF_FILE):
        (mozc / name).write_text("", encoding="utf-8")
    monkeypatch.setattr(cli, "load_mozc", lambda d, key_normalizer=None: _FakeMozc(ENTRIES, CONNECTION, dict.fromkeys(range(NUM_POS_IDS), "x")))
    monkeypatch.setattr(cli, "stream_subset", _stream)
    return config, mozc


def test_cli_build_resume_noop_and_count(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    config, mozc = _cli_setup(tmp_path, monkeypatch, rows_per_subset=40, shard_size=8)
    out = tmp_path / "out"
    base = ["build", "--config", str(config), "--mozc-dir", str(mozc), "--out-dir", str(out), "--workers", "1"]
    assert cli.main([*base, "--stop-after-shards", "2"]) == 0
    assert not (out / "meta.json").exists()
    capsys.readouterr()
    assert cli.main(base) == 0
    assert (out / "meta.json").is_file() and not (out / PROGRESS_FILE).exists()
    events = _log_events(out)
    assert [e["event"] for e in events if e["event"] != "progress"] == ["start", "stopped", "resume", "done"]
    assert events[-1]["workers"] == 1
    capsys.readouterr()
    assert cli.main(base) == 0
    assert "already complete" in capsys.readouterr().err
    assert cli.main(["check", "--config", str(config), "--shards", str(out)]) == 0
    assert capsys.readouterr().out == "overlap: 0\n"

    # Another config into the same directory: exit 2 naming the mismatch, nothing removed.
    (tmp_path / "x").mkdir()
    other, _ = _cli_setup(tmp_path / "x", monkeypatch, rows_per_subset=41, shard_size=8)
    before = _tree(out)
    assert cli.main(["build", "--config", str(other), "--mozc-dir", str(mozc), "--out-dir", str(out)]) == 2
    err = capsys.readouterr().err
    last = err.splitlines()[-1]
    assert last.startswith("error: ") and "different config" in last and "config.rows_per_subset" in last
    assert _tree(out) == before

    # count: per-subset streamed rows, no text.
    counts = tmp_path / "counts.json"
    assert cli.main(["count", "--config", str(config), "--out", str(counts)]) == 0
    data = json.loads(counts.read_text(encoding="utf-8"))
    assert {s: v["rows"] for s, v in data["subsets"].items()} == {s: len(STREAMS[s]) for s in SUBSETS}
    assert data["dataset_revision"] == DATASET_REVISION
