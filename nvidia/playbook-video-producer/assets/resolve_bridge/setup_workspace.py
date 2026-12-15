"""setup_workspace.py - create a project's standard top-level Media Pool bins, once, idempotently.

The user's stated daily habit: every project gets the same bin layout (Inbox / Edited / Templates /
Audio / Effects / Social Cuts) created by hand, every time. This is that, automated.

ONE BODY (ADR-041 pattern, same as resolve_bridge/analyze_slate.py) so it runs on any backend via
resolve_op.run(). Idempotent by construction: REUSE an existing bin by name rather than creating a
second one, same guard resolve_bridge/content_bins_resolve.py already uses - AddSubFolder happily
creates a duplicate if you call it again on a name that already exists, so a naive "just call
AddSubFolder for each name" version would double up bins on every re-run.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

DEFAULT_BINS = ["Inbox", "Edited", "Templates", "Audio", "Effects", "Social Cuts"]

SETUP_BODY = """
mp = project.GetMediaPool()
root = mp.GetRootFolder()
want = args.get("bins") or []
existing = {(s.GetName() or ""): s for s in (root.GetSubFolderList() or [])}
created, already, failed = [], [], []
for name in want:
    if name in existing:
        already.append(name)
    else:
        f = mp.AddSubFolder(root, name)
        if f:
            created.append(name)
        else:
            failed.append(name)
result = {"created": created, "already_existed": already, "project": project.GetName()}
if failed:
    result["error"] = "Could not create bins: " + ", ".join(failed) + ". Open a saved project, then retry."

"""


def setup(bins=None, backend=None, timeout=30.0):
    """Create every bin in `bins` (default DEFAULT_BINS) at the Media Pool root that doesn't already
    exist by that exact name. Returns {created, already_existed, project} or {error}. Safe to call
    repeatedly - existing bins are reused, never duplicated."""
    import resolve_op
    try:
        return resolve_op.run(SETUP_BODY, {"bins": list(bins or DEFAULT_BINS)}, backend=backend, timeout=timeout)
    except resolve_op.OpError as e:
        return {"error": str(e)}


if __name__ == "__main__":
    import json
    print(json.dumps(setup()))
