"""Install hash-pinned ARM64 media tools. Run with native Windows Python."""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
import urllib.request
import urllib.error
import http.client
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from native_audit import inspect_pe
from media_runtime import probe_version


def sha256(path):
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def download(url, destination, digest):
    destination = Path(destination)
    if destination.exists() and sha256(destination) == digest:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    try:
        for attempt in range(4):
            start = partial.stat().st_size if partial.exists() else 0
            request = urllib.request.Request(url, headers={"User-Agent": "Video-Producer-Setup",
                                                          "Range": f"bytes={start}-"})
            try:
                with urllib.request.urlopen(request, timeout=60) as source:
                    append = source.status == 206 and start > 0
                    if source.status == 206 and not source.headers.get("Content-Range", "").startswith(f"bytes {start}-"):
                        raise ValueError("download returned an unexpected byte range")
                    with partial.open("ab" if append else "wb") as target:
                        shutil.copyfileobj(source, target, length=64 * 1024)
                if sha256(partial) == digest:
                    break
            except (OSError, urllib.error.URLError, http.client.HTTPException):
                if attempt == 3:
                    raise
            if attempt < 3:
                time.sleep(2)
        if sha256(partial) != digest:
            raise ValueError(f"SHA-256 mismatch: {url}")
        partial.replace(destination)
        return destination
    finally:
        partial.unlink(missing_ok=True)


def download_ranges(url, destination, digest, size):
    """Resume large public assets in bounded, independently retried byte ranges."""
    import requests
    destination = Path(destination)
    if destination.exists() and sha256(destination) == digest:
        return destination
    parts = destination.with_suffix(".chunks")
    parts.mkdir(parents=True, exist_ok=True)
    chunk_size = 4 * 1024 * 1024
    ranges = [(start, min(start + chunk_size, size) - 1) for start in range(0, size, chunk_size)]

    def fetch(bounds):
        start, end = bounds
        path = parts / f"{start}-{end}"
        if path.exists() and path.stat().st_size == end - start + 1:
            return path
        for attempt in range(4):
            try:
                with requests.get(url, headers={"Range": f"bytes={start}-{end}"},
                                  timeout=(15, 45), stream=True) as response:
                    response.raise_for_status()
                    if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError("server did not honor requested download range")
                    partial = path.with_suffix(".part")
                    with partial.open("wb") as target:
                        for chunk in response.iter_content(64 * 1024):
                            target.write(chunk)
                    if partial.stat().st_size != end - start + 1:
                        raise ValueError("incomplete download range")
                    partial.replace(path)
                    print(f"Downloaded {start}-{end} of {size}", flush=True)
                    return path
            except (requests.RequestException, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(fetch, ranges))
    partial = destination.with_suffix(".assembled")
    try:
        with partial.open("wb") as output:
            for path in paths:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, output)
        if sha256(partial) != digest:
            # Never publish unverified bytes; a subsequent run must refetch these parts.
            for path in paths:
                path.unlink()
            raise ValueError(f"SHA-256 mismatch: {url}")
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)
    return destination


def install(name, spec):
    destination = ROOT / spec["destination"]
    if not destination.resolve().is_relative_to((ROOT / "vendor").resolve()):
        raise ValueError("asset destination must stay inside vendor")
    if "entrypoint" not in spec:
        download(spec["url"], destination, spec["sha256"])
        print(f"Verified {name}", flush=True)
        return
    target = ROOT / "vendor/downloads" / (spec["sha256"] + ".zip")
    if spec.get("size", 0) > 100 * 1024 * 1024:
        archive = download_ranges(spec["url"], target, spec["sha256"], spec["size"])
    else:
        archive = download(spec["url"], target, spec["sha256"])
    # Validate every member before extraction, then validate native binaries before installation.
    with tempfile.TemporaryDirectory(prefix="vp-native-") as temporary:
        staging = Path(temporary)
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                if not (staging / member.filename).resolve().is_relative_to(staging.resolve()):
                    raise ValueError("archive path escapes staging directory")
            bundle.extractall(staging)
        entries = list(staging.rglob(spec["entrypoint"]))
        if len(entries) != 1:
            raise ValueError(f"expected one {spec['entrypoint']}, found {len(entries)}")
        binaries = entries[0].parent
        for path in binaries.rglob("*"):
            if path.suffix.lower() in (".exe", ".dll", ".pyd"):
                info = inspect_pe(path)
                if not info["native"]:
                    raise ValueError(f"non-native asset: {info}")
        if name == 'ffmpeg':
            for executable in ('ffmpeg.exe', 'ffprobe.exe'):
                result = probe_version(binaries / executable)
                if not result['passed']:
                    raise RuntimeError(f"FFmpeg startup check failed; existing installation preserved: {result['error']}")
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copytree(binaries, destination, dirs_exist_ok=True)
        # Preserve upstream license/readme material outside the binary subdirectory.
        for path in staging.rglob("*"):
            if path.is_file() and any(word in path.name.lower() for word in ("license", "copying", "readme")):
                target = destination / "licenses" / path.relative_to(staging)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
    print(f"Verified and installed {name}: {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", nargs="*", default=["whisper", "ffmpeg", "whisper-model"])
    args = parser.parse_args()
    if not inspect_pe(sys.executable)["native"]:
        raise SystemExit("Run setup with native Windows ARM64 Python.")
    manifest = json.loads((ROOT / "deploy/native-assets.json").read_text())
    # Model and whisper share a destination; install the model after the archives.
    names = [name for name in args.assets if name != "whisper-model"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        jobs = [executor.submit(install, name, manifest[name]) for name in names]
        for job in jobs:
            job.result()
    if "whisper-model" in args.assets:
        install("whisper-model", manifest["whisper-model"])


if __name__ == "__main__":
    main()
