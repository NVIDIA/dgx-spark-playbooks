"""Fetch an official pinned source snapshot when Git pack transfers are unreliable.

Each file is checked against its Git blob SHA from the commit's GitHub tree.
The snapshot is immutable: updates require a new vendor directory or a clone.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import hashlib
import json
from pathlib import Path
import time
import zipfile

import requests

COMMIT = "345cd2b057a452236de401d3534b8502a7465e8d"
ROOT = Path(__file__).resolve().parents[1]
DESTINATION = ROOT / "vendor/hermes-agent"


def blob_hash(data):
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()


def fetch(entry, archive=None, prefix=""):
    path = DESTINATION / entry["path"]
    if not path.resolve().is_relative_to(DESTINATION.resolve()):
        raise ValueError(f"source path escapes vendor directory: {entry['path']} -> {path.resolve()}")
    if entry["mode"] not in ("100644", "100755"):
        raise ValueError(f"unsupported source mode: {entry['path']}")
    if path.is_file() and blob_hash(path.read_bytes()) == entry["sha"]:
        return
    if archive is not None:
        content = archive.read(prefix + entry["path"])
        # GitHub archives honor .gitattributes eol=crlf; Git blob IDs use repository bytes.
        if blob_hash(content) != entry["sha"] and blob_hash(content.replace(b"\r\n", b"\n")) == entry["sha"]:
            content = content.replace(b"\r\n", b"\n")
        if blob_hash(content) != entry["sha"]:
            raise ValueError(f"Git blob mismatch: {entry['path']}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return
    for attempt in range(4):
        try:
            response = requests.get(f"https://raw.githubusercontent.com/NousResearch/hermes-agent/{COMMIT}/{entry['path']}",
                                    timeout=(15, 45))
            response.raise_for_status()
            if blob_hash(response.content) != entry["sha"]:
                raise ValueError(f"Git blob mismatch: {entry['path']}")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
            return
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if (DESTINATION / ".git").exists():
        raise SystemExit("Existing Git checkout: repair it with Git; do not overlay a snapshot.")
    DESTINATION.mkdir(parents=True, exist_ok=True)
    response = requests.get(f"https://api.github.com/repos/NousResearch/hermes-agent/git/trees/{COMMIT}?recursive=1", timeout=60)
    response.raise_for_status()
    tree = response.json()
    if tree.get("truncated"):
        raise SystemExit("GitHub returned a truncated source tree")
    entries = [entry for entry in tree["tree"] if entry["type"] == "blob"]
    # Omit only development docs/tests outside the runtime/build workspaces.
    excluded = {"tests", "website", "evals", ".github", "contributors", "optional-skills"}
    entries = [entry for entry in entries if entry["path"].split("/")[0] not in excluded]
    archive = zipfile.ZipFile(args.archive) if args.archive else None
    prefix = archive.namelist()[0].split("/")[0] + "/" if archive else ""
    try:
        with ThreadPoolExecutor(max_workers=16) as pool:
            jobs = [pool.submit(fetch, entry, archive, prefix) for entry in entries]
            for count, job in enumerate(as_completed(jobs), 1):
                job.result()
                if count % 250 == 0:
                    print(f"Verified {count}/{len(entries)} source files", flush=True)
    finally:
        if archive:
            archive.close()
    (DESTINATION / ".vp-source.json").write_text(json.dumps({"commit": COMMIT, "files": entries}, indent=2))
    print(f"Hermes source ready: {COMMIT}", flush=True)


if __name__ == "__main__":
    main()
