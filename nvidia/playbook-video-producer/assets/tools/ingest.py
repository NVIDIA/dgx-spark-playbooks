"""ingest.py - the INGEST primitive (tutorial step 0): take an ARCHIVE (.zip/.7z) or a FOLDER of footage
and import the videos into a Resolve bin. Extraction is native arm64 (stdlib zipfile / 7-Zip for .7z);
the import goes through the x64 shim (resolve_bridge/import_media_resolve.py -> ImportMedia, ADR-031).

Paths stay real: we import the actual extracted file paths, never a reconstructed convention.

  .venv/Scripts/python.exe tools/ingest.py <archive|folder> [--bin Inbox]
"""
from __future__ import annotations
import os
import sys
import json
import glob
import zipfile
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
X64PY = os.environ.get("VP_X64PY") or os.path.join(os.path.expanduser("~"), "python312-x64", "python.exe")
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi")


def _sevenzip():
    """Path to 7z.exe (for .7z), or None."""
    for p in (os.environ.get("VP_7ZIP"), r"C:\Program Files\7-Zip\7z.exe",
              r"C:\Program Files (x86)\7-Zip\7z.exe"):
        if p and os.path.exists(p):
            return p
    return None


def video_files(folder):
    """All video files under a folder (recursive), sorted, absolute."""
    out = []
    for r, _d, files in os.walk(folder):
        for f in files:
            if os.path.splitext(f)[1].lower() in VIDEO_EXT:
                out.append(os.path.abspath(os.path.join(r, f)))
    return sorted(out)


def extract(archive, dest=None):
    """Extract .zip/.7z next to the archive and return the folder holding JUST this archive's content -
    the archive's top-level folder (e.g. `<Downloads>/tutorialfootage/`), NOT the whole parent dir (that
    would sweep every other video in Downloads). Idempotent: if it's already extracted (that subfolder
    exists with videos), reuse it - no 35 GB re-extract."""
    archive = os.path.abspath(archive)
    base = dest or os.path.dirname(archive)
    stem = os.path.splitext(os.path.basename(archive))[0]
    sub = os.path.join(base, stem)                    # ISOLATED folder for THIS archive's content
    if os.path.isdir(sub) and video_files(sub):       # already extracted -> reuse (no 35 GB re-extract)
        return sub
    ext = os.path.splitext(archive)[1].lower()
    os.makedirs(sub, exist_ok=True)
    if ext == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(sub)                         # into the isolated folder, NOT `base` (would spill)
    elif ext == ".7z":
        sz = _sevenzip()
        if not sz:
            raise RuntimeError("7z.exe not found - install 7-Zip or set VP_7ZIP (needed for .7z)")
        r = subprocess.run([sz, "x", archive, f"-o{sub}", "-y"], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"7-Zip failed: {(r.stderr or r.stdout)[-300:]}")
    else:
        raise RuntimeError(f"unsupported archive type: {ext} (use .zip or .7z)")
    return sub                                        # ALWAYS the isolated folder - never the parent dir


def import_to_bin(files, bin_name="Inbox", timeout=600):
    """Import a list of file paths into a Resolve bin. Runs on EITHER backend (ADR-041): the same
    operation body goes to the x64 shim or the vendor MCP server. Existence checking stays here on the
    arm64 side - the MCP sandbox has no filesystem."""
    sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))
    import import_media_resolve
    return import_media_resolve.import_files(files, bin_name=bin_name, timeout=float(timeout))


def ingest(path, bin_name="Inbox"):
    """Extract (if an archive) + import the videos into `bin_name`. `path` may be an archive, a folder,
    or a single video file. Returns {source, extracted_to, videos, ...bridge summary}."""
    path = os.path.abspath(path)
    if not os.path.exists(path):
        return {"error": f"not found: {path}"}
    if os.path.isdir(path):
        folder = path
    elif os.path.splitext(path)[1].lower() in (".zip", ".7z"):
        folder = extract(path)
    elif os.path.splitext(path)[1].lower() in VIDEO_EXT:
        vids = [path]
        res = import_to_bin(vids, bin_name)
        res.update({"source": path, "videos": 1})
        return res
    else:
        return {"error": f"not an archive/folder/video: {path}"}
    vids = video_files(folder)
    if not vids:
        return {"error": f"no video files found under {folder}"}
    res = import_to_bin(vids, bin_name)
    res.update({"source": path, "extracted_to": folder, "videos": len(vids)})
    return res


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: ingest.py <archive|folder|video> [--bin Inbox]")
        raise SystemExit(2)
    b = sys.argv[sys.argv.index("--bin") + 1] if "--bin" in sys.argv else "Inbox"
    print(json.dumps(ingest(sys.argv[1], bin_name=b), indent=2))
