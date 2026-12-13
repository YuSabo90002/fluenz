"""Tests for lattice_scorer.dict.fetch using locally served fixture files (no network)."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from lattice_scorer.dict import fetch

FIXTURE_FILES = {
    "alpha.txt": ("src/data/a/alpha.txt", b"alpha contents\n"),
    "beta.def": ("src/data/b/beta.def", b"0 BOS/EOS\n" * 500),
}


def _build_source(tmp_path: Path) -> tuple[str, Path]:
    """Create a file:// source tree and a matching manifest under tmp_path."""
    src = tmp_path / "remote"
    files = []
    for name, (rel, content) in FIXTURE_FILES.items():
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
        files.append({"name": name, "path": rel, "size": len(content), "sha256": hashlib.sha256(content).hexdigest()})
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"commit": "test", "files": files}), encoding="utf-8")
    return src.as_uri() + "/", manifest


def _run_cli(dest: Path, base_url: str, manifest: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "lattice_scorer.dict.fetch", "--dest", str(dest), "--base-url", base_url,
         "--manifest", str(manifest)],
        capture_output=True,
        text=True,
    )


def test_manifest_lists_the_13_pinned_files() -> None:
    assert fetch.MOZC_COMMIT == "40437a0731f6b358a5478b74f346e8c121c37342"
    data = json.loads(fetch.MANIFEST_PATH.read_text(encoding="utf-8"))
    assert data["commit"] == fetch.MOZC_COMMIT
    entries = fetch.load_manifest()
    names = {e.name for e in entries}
    assert names == {f"dictionary0{i}.txt" for i in range(10)} | {
        "connection_single_column.txt",
        "id.def",
        "segmenter.def",
    }
    paths = {e.name: e.path for e in entries}
    assert paths["segmenter.def"] == "src/data/rules/segmenter.def"
    assert paths["id.def"] == "src/data/dictionary_oss/id.def"
    for e in entries:
        assert len(e.sha256) == 64 and int(e.sha256, 16) >= 0
    assert fetch.DEFAULT_BASE_URL.endswith(f"/google/mozc/{fetch.MOZC_COMMIT}/")


def test_fetch_downloads_and_verifies(tmp_path: Path) -> None:
    base_url, manifest = _build_source(tmp_path)
    dest = tmp_path / "dest"
    proc = _run_cli(dest, base_url, manifest)
    assert proc.returncode == 0, proc.stderr
    for name, (_, content) in FIXTURE_FILES.items():
        assert (dest / name).read_bytes() == content
    assert sorted(p.name for p in dest.iterdir()) == sorted(FIXTURE_FILES)


def test_base_url_env_override(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base_url, manifest = _build_source(tmp_path)
    monkeypatch.setenv(fetch.BASE_URL_ENV, base_url)
    dest = tmp_path / "dest"
    assert fetch.fetch_all(dest, manifest_path=manifest) == []
    assert (dest / "alpha.txt").read_bytes() == FIXTURE_FILES["alpha.txt"][1]


def test_download_hash_mismatch_fails_naming_file(tmp_path: Path) -> None:
    base_url, manifest = _build_source(tmp_path)
    (tmp_path / "remote" / "src/data/b/beta.def").write_bytes(b"tampered upstream\n")
    dest = tmp_path / "dest"
    proc = _run_cli(dest, base_url, manifest)
    assert proc.returncode != 0
    assert "beta.def" in proc.stderr
    assert not (dest / "beta.def").exists()
    assert (dest / "alpha.txt").exists()
    assert not list(dest.glob(".*.part"))


def test_missing_remote_file_fails_naming_file(tmp_path: Path) -> None:
    base_url, manifest = _build_source(tmp_path)
    (tmp_path / "remote" / "src/data/a/alpha.txt").unlink()
    proc = _run_cli(tmp_path / "dest", base_url, manifest)
    assert proc.returncode != 0
    assert "alpha.txt" in proc.stderr


def test_e2_idempotent_rerun_and_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base_url, manifest = _build_source(tmp_path)
    dest = tmp_path / "dest"
    assert _run_cli(dest, base_url, manifest).returncode == 0

    # Rerun with verified files: no download attempted, exit 0.
    def no_network(*args, **kwargs):
        raise AssertionError("re-run must not download a verified file")

    monkeypatch.setattr(fetch.urllib.request, "urlopen", no_network)
    assert fetch.main(["--dest", str(dest), "--base-url", base_url, "--manifest", str(manifest)]) == 0
    monkeypatch.undo()

    # A modified existing file is not overwritten and fails naming the file.
    tampered = b"locally modified\n"
    (dest / "beta.def").write_bytes(tampered)
    proc = _run_cli(dest, base_url, manifest)
    assert proc.returncode != 0
    assert "beta.def" in proc.stderr
    assert "alpha.txt" not in proc.stderr
    assert (dest / "beta.def").read_bytes() == tampered


class _InterruptingResponse:
    """urlopen stand-in that yields some bytes, then fails mid-transfer."""

    def __init__(self, data: bytes, exc: BaseException) -> None:
        self._data = data
        self._exc = exc
        self._sent = False

    def read(self, n: int = -1) -> bytes:
        if not self._sent:
            self._sent = True
            return self._data[: max(1, len(self._data) // 2)]
        raise self._exc

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.mark.parametrize("exc", [ConnectionResetError("connection dropped"), KeyboardInterrupt()])
def test_e3_interrupted_download_leaves_no_final_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exc: BaseException
) -> None:
    base_url, manifest = _build_source(tmp_path)
    dest = tmp_path / "dest"
    content = FIXTURE_FILES["beta.def"][1]
    real_urlopen = fetch.urllib.request.urlopen

    def interrupting(url, *args, **kwargs):
        if url.endswith("beta.def"):
            return _InterruptingResponse(content, exc)
        return real_urlopen(url, *args, **kwargs)

    monkeypatch.setattr(fetch.urllib.request, "urlopen", interrupting)
    if isinstance(exc, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            fetch.fetch_all(dest, base_url=base_url, manifest_path=manifest)
    else:
        errors = fetch.fetch_all(dest, base_url=base_url, manifest_path=manifest)
        assert [e.name for e in errors] == ["beta.def"]
    assert not (dest / "beta.def").exists()
    assert not list(dest.glob(".*.part"))
    monkeypatch.undo()

    # A stale partial file from a hard kill (no cleanup ran) must not block recovery.
    (dest / ".beta.def.part").write_bytes(content[:10])
    proc = _run_cli(dest, base_url, manifest)
    assert proc.returncode == 0, proc.stderr
    assert (dest / "beta.def").read_bytes() == content
    assert (dest / "alpha.txt").read_bytes() == FIXTURE_FILES["alpha.txt"][1]
    assert not list(dest.glob(".*.part"))


@pytest.mark.network
def test_real_fetch_matches_manifest(tmp_path: Path) -> None:
    entries = fetch.load_manifest()
    one = [e for e in entries if e.name == "segmenter.def"]
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"commit": fetch.MOZC_COMMIT, "files": [e.__dict__ for e in one]}), encoding="utf-8"
    )
    assert fetch.fetch_all(tmp_path / "dest", base_url=fetch.DEFAULT_BASE_URL, manifest_path=manifest) == []
