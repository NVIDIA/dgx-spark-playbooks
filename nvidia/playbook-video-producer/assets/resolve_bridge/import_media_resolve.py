"""import_media_resolve.py - import a list of media files into a Resolve bin (create it if missing).
The 'ingest' half of tutorial step 0. ImportMedia is verified working on this build (ADR-031).

  <x64py> resolve_bridge/import_media_resolve.py --plan plan.json
plan = {"bin": "Inbox"|null, "files": ["<abs path>", ...]}   # bin null -> current Media Pool folder

ONE BODY, TWO BACKENDS (ADR-041): `IMPORT_BODY` is the only copy. The FILE-EXISTENCE check stays on the
arm64 side - the MCP sandbox has no filesystem, and a caller that already knows which paths are real
should not make Resolve find out. So the caller filters, and the body imports what it is given.
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CHUNK = 50

# ---- THE operation. Builtins only; `project` injected by both backends; args: {bin, files}.
IMPORT_BODY = '''
def _child(parent, name):
    for f in (parent.GetSubFolderList() or []):
        if (f.GetName() or "") == name:
            return f
    return None

mp = project.GetMediaPool()
root = mp.GetRootFolder()
binname = args.get("bin")
target = (_child(root, binname) or mp.AddSubFolder(root, binname)) if binname else mp.GetCurrentFolder()
if not target:
    result = {"error": "no target bin"}
else:
    mp.SetCurrentFolder(target)
    files = list(args.get("files") or [])
    before = len(target.GetClipList() or [])
    warns = []
    n = int(args.get("chunk") or 50)
    # import in chunks so one bad file cannot sink the batch, and a huge list cannot overflow the call
    for i in range(0, len(files), n):
        try:
            mp.ImportMedia(files[i:i + n])
        except Exception as e:
            warns.append("chunk %d: %r" % (i, e))
    after = len(target.GetClipList() or [])
    result = {"bin": target.GetName(), "requested": len(files), "imported": after - before,
              "bin_total": after}
    if warns:
        result["warnings"] = warns[:5]
'''


def args_for(files, bin_name=None):
    return {"bin": bin_name, "files": list(files), "chunk": CHUNK}


def import_files(files, bin_name=None, timeout=600.0):
    """ARM64 entry: filter to files that actually exist, then run IMPORT_BODY on either backend.
    Returns the same shape the CLI prints, including `missing` (computed here - the body can't stat)."""
    import resolve_op
    requested = list(files)
    missing = [f for f in requested if not os.path.exists(f)]
    real = [f for f in requested if os.path.exists(f)]
    if not real:
        return {"bin": bin_name, "requested": len(requested), "imported": 0, "bin_total": 0,
                "missing": missing, "error": "none of the requested files exist"}
    try:
        r = resolve_op.run(IMPORT_BODY, args_for(real, bin_name), timeout=timeout)
    except resolve_op.OpError as e:
        return {"error": str(e), "missing": missing}
    if isinstance(r, dict):
        r["requested"] = len(requested)
        r["missing"] = missing
        return r
    return {"error": "unexpected result: %r" % (r,), "missing": missing}


def main():
    plan = json.load(open(sys.argv[sys.argv.index("--plan") + 1], encoding="utf-8"))
    import connect
    r = connect.get_resolve()
    if not r:
        print(json.dumps({"error": "could not connect to Resolve"}))
        return
    p = r.GetProjectManager().GetCurrentProject()
    requested = plan.get("files", [])
    missing = [f for f in requested if not os.path.exists(f)]
    real = [f for f in requested if os.path.exists(f)]
    ns = {"resolve": r, "project": p, "args": args_for(real, plan.get("bin"))}
    exec(IMPORT_BODY, ns)                   # noqa: S102 - our own body, the same one MCP runs
    out = ns["result"]
    out["requested"] = len(requested)
    out["missing"] = missing
    print(json.dumps(out))


if __name__ == "__main__":
    main()
