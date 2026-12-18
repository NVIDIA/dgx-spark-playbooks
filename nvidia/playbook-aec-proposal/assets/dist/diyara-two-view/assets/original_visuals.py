"""Select a verified local copy of the approved Studio scene and camera compositions."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

from run_original import PIN, sha


def verify(source):
    source = Path(source).expanduser().resolve(strict=True)
    manifest = (source / "inputs.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != PIN:
        raise ValueError("Original visual assets require the approved UB-03 input manifest.")
    if (source / "public-design.json").exists():
        raise ValueError("Select the original UB-03 input pack in its own directory.")
    for name, expected in json.loads(manifest).items():
        if sha(source / name) != expected:
            raise ValueError("Original input differs from the approved release: " + name)
    return source


def select(design, workspace):
    selection = workspace / "original-visuals.json"
    if not (design / "public-design.json").is_file() or not selection.is_file():
        return design
    location = Path(json.loads(selection.read_text(encoding="utf-8-sig"))["inputs"])
    if not location.is_absolute():
        raise ValueError("The configured original visual input folder must be absolute.")
    return verify(location)


def activate(source):
    source = verify(source)
    workspace = Path(os.environ["LOCALAPPDATA"]) / "AEC-Playbook/workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=workspace, delete=False) as stream:
        json.dump({"inputs": str(source)}, stream)
    Path(stream.name).replace(workspace / "original-visuals.json")
    print("Verified and selected the original scene, Hero and Southeast compositions.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Supply the extracted original UB-03 input folder.")
    activate(sys.argv[1])
