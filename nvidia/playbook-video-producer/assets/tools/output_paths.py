"""output_paths.py - ONE source of truth for WHERE deliverables go + a consistent naming scheme, so a
render / package / cut / extract / reframe is ALWAYS findable ("where did it go?" retired).

Two jobs:
  1. Canonical output roots + a timestamp + `deliverable()` for consistently-named NEW outputs.
  2. `recent()` - scans every output root so the agent can TELL you where things are (the `where_is_it`
     tool) and `register()` - an optional ledger so even un-stamped outputs are listed.

Back-compatible: the roots match what the tools already write (data/packages, data/cuts, ...), so this
DOCUMENTS + centralizes the layout rather than moving files.
"""
from __future__ import annotations
import os
import re
import json
import time
import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")

def publish_dir():
    """Where social/platform renders land. Configurable via 'set publish_dir <path>'.
    Reads from data/model_config.json (same file as all other agent settings)."""
    cfg_file = os.path.join(DATA, "model_config.json")
    try:
        raw = json.load(open(cfg_file, encoding="utf-8")).get("publish_dir")
        if raw:
            return os.path.abspath(raw)
    except (OSError, ValueError):
        pass
    return os.path.join(DATA, "publish_for_media")


# category -> (subdir under data/, human label). The documented, predictable layout.
CATEGORIES = {
    "packages":   ("packages",       "Delivery packages (manifest + index.html)"),
    "renders":    ("resolve_render", "Resolve GPU renders"),
    "cuts":       ("cuts",           "Batch-cut segments"),
    "extracts":   ("extracts",       "Content-type extractions"),
    "reframes":   ("reframes",       "Reframed / cropped clips"),
    "highlights": ("highlights",     "Highlight reels + moment clips"),
    "recipes":    ("recipes",        "Edit recipes + EDL/DRT/FCPXML exports"),
    "edits":      ("edits",          "Ripple-removed cuts (filler / dead-air / entity removal)"),
    "archives":   ("archives",       "DaVinci Resolve project archives (.dra)"),
}
MEDIA_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".wav",
              ".drt", ".edl", ".fcpxml", ".xml", ".json", ".html", ".dra", ".drp")
_LEDGER = os.path.join(DATA, "index", "deliverables.json")


def root(category):
    """Absolute output dir for a category (created on demand)."""
    sub = CATEGORIES.get(category, (category, category))[0]
    return os.path.join(DATA, sub)


def _rel(path):
    """Repo-relative POSIX path, but fall back to the absolute path if it's on a different drive
    (e.g. footage/outputs on C: vs the project on D:) - os.path.relpath raises ValueError across drives."""
    try:
        return os.path.relpath(path, ROOT).replace("\\", "/")
    except ValueError:
        return path.replace("\\", "/")


def stamp():
    return datetime.datetime.now().strftime("%Y%m%d_%H%M%S")


def _safe(name):
    return re.sub(r"[^\w.-]+", "_", (name or "output").strip()).strip("_") or "output"


def deliverable(category, name, ext=None, ts=True):
    """Canonical path: data/<category-dir>/<name>[_<stamp>][.<ext>] (dir is created).
    ext=None -> a FOLDER path; otherwise a file path."""
    d = root(category)
    os.makedirs(d, exist_ok=True)
    base = _safe(name) + (("_" + stamp()) if ts else "")
    return os.path.join(d, base + ("." + ext.lstrip(".") if ext else ""))


def register(path, category=None, note=None):
    """Append a deliverable to the ledger so `where_is_it` lists it even if the producer didn't stamp.
    A corrupt/unreadable ledger is RESET (not aborted), so one bad file never permanently blocks writes."""
    led = []
    try:
        if os.path.exists(_LEDGER):
            led = json.load(open(_LEDGER, encoding="utf-8"))
        if not isinstance(led, list):
            led = []
    except (OSError, ValueError):
        led = []
    led.append({"path": _rel(path), "category": category, "note": note, "at": time.time()})
    try:
        os.makedirs(os.path.dirname(_LEDGER), exist_ok=True)
        json.dump(led[-500:], open(_LEDGER, "w", encoding="utf-8"))
    except OSError:
        pass


def _dir_size(d):
    total = 0
    for r, _dirs, files in os.walk(d):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(r, f))
            except OSError:
                pass
    return total


def recent(per_category=4, max_categories=12):
    """Scan every output root; return newest-first deliverables per category:
    [{category, label, dir, items:[{path, name, bytes, is_dir, mtime}]}]. The 'where did it go?' engine."""
    # Gather scan roots and ledger entries together before limiting or sorting.
    # A configured publish directory can be outside the checkout.
    groups = {}
    seen = set()

    def identity(path):
        return os.path.normcase(os.path.realpath(os.path.abspath(path)))

    def add(cat, label, directory, path):
        key = identity(path)
        if key in seen:
            return
        try:
            st = os.stat(path)
        except OSError:
            return
        is_dir = os.path.isdir(path)
        if not is_dir and not path.lower().endswith(MEDIA_EXTS):
            return
        seen.add(key)
        group = groups.setdefault(cat, {"category": cat, "label": label, "dir": _rel(directory), "items": []})
        group["items"].append({"path": _rel(path), "name": os.path.basename(path),
                               "bytes": st.st_size,
                               "is_dir": is_dir, "mtime": st.st_mtime})

    roots = [(cat, label, os.path.join(DATA, sub)) for cat, (sub, label) in CATEGORIES.items()]
    roots.append(("publish", "Published media", publish_dir()))
    for cat, label, directory in roots:
        try:
            names = os.listdir(directory)
        except OSError:
            continue
        for name in names:
            add(cat, label, directory, os.path.join(directory, name))
    try:
        with open(_LEDGER, encoding="utf-8") as stream:
            ledger = json.load(stream)
    except (OSError, ValueError):
        ledger = []
    for entry in ledger if isinstance(ledger, list) else []:
        if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
            continue
        path = os.path.abspath(os.path.join(ROOT, entry["path"]))
        cat = entry.get("category") or "external"
        label = CATEGORIES.get(cat, (cat, "Registered outputs"))[1]
        add(cat, label, os.path.dirname(path), path)
    out = list(groups.values())
    for group in out:
        group["items"].sort(key=lambda item: item["mtime"], reverse=True)
        group["items"] = group["items"][:per_category]
    out = [group for group in out if group["items"]]
    out.sort(key=lambda group: group["items"][0]["mtime"], reverse=True)
    out = out[:max_categories]
    for group in out:
        for item in group["items"]:
            if item["is_dir"]:
                item["bytes"] = _dir_size(os.path.join(ROOT, item["path"]))
    return out


def layout_doc():
    """The documented layout as (category, dir, label) rows - for the agent to explain on request."""
    return [(cat, "data/" + sub, label) for cat, (sub, label) in CATEGORIES.items()]


if __name__ == "__main__":
    import sys
    if "--layout" in sys.argv:
        for cat, d, label in layout_doc():
            print(f"{cat:11s} {d:22s} {label}")
    else:
        print(json.dumps(recent(), indent=2, default=str))
