"""build_embeddings.py - backfill the persistent frame-description VECTOR INDEX for already-prepped clips.

Writes data/index/<stem>.emb.npy (+ an emb_model/emb_count header on the JSON) for every visual index
that doesn't have an up-to-date one, so find can dot-product the query against stored vectors instead of
re-encoding every description on each search. Headless, CPU, incremental (skips already-current clips).

  .venv/Scripts/python.exe tools/build_embeddings.py           # all prepped clips missing/stale vectors
  .venv/Scripts/python.exe tools/build_embeddings.py --force   # rebuild all
"""
from __future__ import annotations
import os
import sys
import glob
import json
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
import visual_index
import embed_rank


def _clip_indexes():
    out = []
    for p in glob.glob(os.path.join(ROOT, "data", "index", "*.json")):
        if p.endswith("_audio.json"):
            continue
        try:
            d = json.load(open(p, encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(d, dict) and isinstance(d.get("frames"), list) and d["frames"]:
            out.append((p, d))
    return out


def _current(d, p):
    ep = visual_index.emb_path(p)
    if not os.path.exists(ep):
        return False
    try:
        import numpy as np
        arr = np.load(ep, mmap_mode="r")
        n = int(arr.shape[0])
        del arr                              # release the memmap before the caller may overwrite the file (Windows lock)
        return n == len(d.get("frames", []))
    except Exception:
        return False


def main(force=False):
    if embed_rank.encode(["_probe_"]) is None:
        print("sentence-transformers not available -> cannot build the vector index")
        return
    idxs = _clip_indexes()
    built = skipped = 0
    t0 = time.time()
    for p, d in idxs:
        if not force and _current(d, p):
            skipped += 1
            continue
        visual_index.save_embeddings(d, p)
        built += 1
        if built % 20 == 0:
            print(f"  built {built} (skipped {skipped}) {time.time() - t0:.0f}s", flush=True)
    print(f"DONE: built {built}, skipped {skipped} up-to-date, {len(idxs)} total clips, "
          f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main(force="--force" in sys.argv)
