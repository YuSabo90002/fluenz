"""Download the pinned Mozc dictionary files and verify them against a sha256 manifest.

Usage (from the ``lattice_scorer`` directory)::

    uv run python -m lattice_scorer.dict.fetch [--dest DIR] [--base-url URL]

Files are fetched one by one from raw.githubusercontent.com at the pinned
commit and are never committed to the repository. Each download is written to
a temporary file in the destination directory, checked against the manifest
sha256, and only then atomically renamed to its final name. Existing files
whose sha256 matches are kept without re-downloading; an existing file whose
sha256 does not match is never overwritten and makes the command fail.

The base URL can be overridden with ``--base-url`` or the environment variable
``LATTICE_MOZC_BASE_URL`` (any URL scheme urllib supports, e.g. ``file://``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import ssl
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MOZC_COMMIT: str = "40437a0731f6b358a5478b74f346e8c121c37342"
DEFAULT_BASE_URL: str = f"https://raw.githubusercontent.com/google/mozc/{MOZC_COMMIT}/"
BASE_URL_ENV: str = "LATTICE_MOZC_BASE_URL"
MANIFEST_PATH: Path = Path(__file__).resolve().with_name("mozc_manifest.json")
# lattice_scorer/src/lattice_scorer/dict/fetch.py -> lattice_scorer/data/mozc
DEFAULT_DEST: Path = Path(__file__).resolve().parents[3] / "data" / "mozc"

_CHUNK = 1 << 20
_TIMEOUT = 60

# Common system CA bundle locations. uv-managed CPython looks only at
# /etc/ssl/cert.pem and a hashed /etc/ssl/certs directory, which NixOS (and
# the buildFHSEnv devShell that forwards the host /etc/ssl/certs) does not
# provide, so HTTPS verification would fail without an explicit bundle.
_CA_BUNDLES = (
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/ssl/certs/ca-bundle.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/cert.pem",
)


def _ssl_context() -> ssl.SSLContext:
    """Default verifying context; adds a system CA bundle when none is configured."""
    if os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
        return ssl.create_default_context()
    for bundle in _CA_BUNDLES:
        if os.path.isfile(bundle):
            return ssl.create_default_context(cafile=bundle)
    return ssl.create_default_context()


@dataclass(frozen=True)
class ManifestFile:
    name: str
    path: str
    size: int
    sha256: str


class FetchError(Exception):
    """A file could not be fetched or failed verification; ``name`` is the file name."""

    def __init__(self, name: str, message: str) -> None:
        super().__init__(f"{name}: {message}")
        self.name = name


def load_manifest(path: Path = MANIFEST_PATH) -> list[ManifestFile]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    files = [
        ManifestFile(name=f["name"], path=f["path"], size=int(f["size"]), sha256=f["sha256"].lower())
        for f in data["files"]
    ]
    names = [f.name for f in files]
    if len(set(names)) != len(names):
        raise ValueError(f"manifest {path} lists a file name more than once")
    return files


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(_CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _temp_path(dest: Path, name: str) -> Path:
    return dest / f".{name}.part"


def fetch_file(entry: ManifestFile, dest: Path, base_url: str) -> bool:
    """Ensure ``dest/entry.name`` exists with the manifest sha256.

    Returns True when the file was downloaded, False when a verified copy was
    already present. Raises FetchError on any failure or mismatch.
    """
    final = dest / entry.name
    if final.exists():
        actual = sha256_file(final)
        if actual != entry.sha256:
            raise FetchError(
                entry.name,
                f"existing file {final} has sha256 {actual}, manifest expects {entry.sha256}; "
                "refusing to overwrite (delete it to re-download)",
            )
        return False

    tmp = _temp_path(dest, entry.name)
    tmp.unlink(missing_ok=True)  # leftover from an interrupted run
    url = base_url.rstrip("/") + "/" + entry.path
    h = hashlib.sha256()
    try:
        try:
            kwargs = {"context": _ssl_context()} if url.startswith("https:") else {}
            with urllib.request.urlopen(url, timeout=_TIMEOUT, **kwargs) as resp, open(tmp, "wb") as out:
                for chunk in iter(lambda: resp.read(_CHUNK), b""):
                    h.update(chunk)
                    out.write(chunk)
                out.flush()
                os.fsync(out.fileno())
        except OSError as exc:  # URLError, HTTPError, socket and disk errors
            raise FetchError(entry.name, f"download from {url} failed: {exc}") from exc
        actual = h.hexdigest()
        if actual != entry.sha256:
            raise FetchError(
                entry.name,
                f"downloaded file from {url} has sha256 {actual}, manifest expects {entry.sha256}",
            )
        os.replace(tmp, final)
    finally:
        # Any failure or interruption (including KeyboardInterrupt) removes the
        # partial download so no incomplete file is left under its final name.
        tmp.unlink(missing_ok=True)
    return True


def fetch_all(
    dest: Path = DEFAULT_DEST,
    base_url: str | None = None,
    manifest_path: Path = MANIFEST_PATH,
    log=None,
) -> list[FetchError]:
    """Fetch and verify every manifest file into ``dest``; return the errors (empty on success)."""
    if base_url is None:
        base_url = os.environ.get(BASE_URL_ENV) or DEFAULT_BASE_URL
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    errors: list[FetchError] = []
    for entry in load_manifest(manifest_path):
        try:
            downloaded = fetch_file(entry, dest, base_url)
        except FetchError as exc:
            errors.append(exc)
            continue
        if log is not None:
            log(f"{'downloaded' if downloaded else 'verified'} {entry.name}")
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m lattice_scorer.dict.fetch",
        description=f"Download Mozc dictionary files at commit {MOZC_COMMIT} and verify their sha256.",
    )
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST, help="destination directory (default: data/mozc)")
    parser.add_argument(
        "--base-url",
        default=None,
        help=f"base URL the manifest paths are appended to (default: ${BASE_URL_ENV} or {DEFAULT_BASE_URL})",
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    errors = fetch_all(
        args.dest, base_url=args.base_url, manifest_path=args.manifest, log=lambda m: print(m, flush=True)
    )
    for err in errors:
        print(f"error: {err}", file=sys.stderr)
    if errors:
        print(f"error: {len(errors)} file(s) failed: {', '.join(e.name for e in errors)}", file=sys.stderr)
        return 1
    print(f"all files present and sha256-verified in {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
