"""sort_clips_resolve.py - THE organize primitive (Resolve side): execute a SORT PLAN that routes clips
in a bin into named sub-bins. RULE-AGNOSTIC: the caller (arm64) decides each clip's target bin (by
duration for step 1, by content for step 2, ...); this just creates the bins and moves/copies the clips.

Verified scriptable on this ARM build (ADR-031): AddSubFolder + MoveClips + ImportMedia work; CopyClips
is INERT (a None attribute), so mode 'copy' re-ImportMedia's the clip's file path (a second reference)
instead of CopyClips. mode 'move' (default) uses MoveClips.

  <x64py> resolve_bridge/sort_clips_resolve.py --plan plan.json
plan = {"source_bin": null|"<name>",   # null = the current Media Pool folder
        "parent":     null|"<name>",   # where new sub-bins go; null = under the source bin
        "mode":       "move",          # default per-assignment mode
        "assignments":[{"clip":"<name|path>", "bin":"<target>", "mode":"move|copy"?}, ...]}

ONE BODY, TWO BACKENDS (ADR-041): `SORT_BODY` is the only copy - `run()` execs it locally under the x64
shim for the --plan CLI, and `tools/organize.execute()` runs the identical string through resolve_op, so
the primitive works on the shim OR the vendor MCP server. The whole sort is ONE crossing (rule 2 in
resolve_op.py): bins, moves and copies all happen inside a single body rather than a chatty conversation.
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ---- THE operation. Builtins only; `project` injected by both backends; `args` IS the plan.
SORT_BODY = '''
def _find_folder(root, name):
    stack = [root]
    while stack:
        f = stack.pop()
        if (f.GetName() or "") == name:
            return f
        stack.extend(f.GetSubFolderList() or [])
    return None

def _child(parent, name):
    for f in (parent.GetSubFolderList() or []):
        if (f.GetName() or "") == name:
            return f
    return None

def _path(clip):
    try:
        return clip.GetClipProperty("File Path") or ""
    except Exception:
        return ""

def _norm(p):
    # Stands in for os.path.normcase on Windows (sandbox blocks imports): lowercase + one separator.
    return (p or "").lower().replace("/", "\\\\")

mp = project.GetMediaPool()
root = mp.GetRootFolder()

src = _find_folder(root, args["source_bin"]) if args.get("source_bin") else mp.GetCurrentFolder()
if not src:
    result = {"error": "source bin not found: " + repr(args.get("source_bin"))}
else:
    parent = _find_folder(root, args["parent"]) if args.get("parent") else src
    default_mode = args.get("mode", "move")

    clips = src.GetClipList() or []
    by_name = {}
    by_path = {}
    for c in clips:
        if c.GetName() not in by_name:
            by_name[c.GetName()] = c
        p = _path(c)
        if p:
            by_path[_norm(p)] = c

    result = {"source": src.GetName(), "parent": parent.GetName(), "created": [],
              "moved": 0, "copied": 0, "missing": [], "errors": []}

    # 1) ensure every target sub-bin exists (reuse an existing one - idempotent)
    bins = {}
    for a in (args.get("assignments") or []):
        bn = a["bin"]
        if bn not in bins:
            f = _child(parent, bn)
            if not f:
                f = mp.AddSubFolder(parent, bn)
                if f:
                    result["created"].append(bn)
                else:
                    result["errors"].append("AddSubFolder failed: " + bn)
            bins[bn] = f

    # 2) route each clip; batch MoveClips per target for efficiency, ImportMedia per copy
    moves = {}                                   # target-name -> (folder, [clips])
    for a in (args.get("assignments") or []):
        clip = by_name.get(a["clip"]) or by_path.get(_norm(a["clip"]))
        if not clip:
            result["missing"].append(a["clip"])
            continue
        tgt = bins[a["bin"]]
        if not tgt:
            continue
        mode = a.get("mode", default_mode)
        try:
            if mode == "copy":                   # CopyClips is inert -> re-import the file (2nd reference)
                p = _path(clip)
                if not p:
                    result["errors"].append("no file path to copy: " + str(a["clip"]))
                    continue
                if not mp.SetCurrentFolder(tgt):
                    result["errors"].append("SetCurrentFolder failed: " + a["bin"])
                    continue
                if mp.ImportMedia([p]):
                    result["copied"] += 1
                else:
                    result["errors"].append("ImportMedia failed: " + str(a["clip"]))
            else:
                if a["bin"] not in moves:
                    moves[a["bin"]] = (tgt, [])
                moves[a["bin"]][1].append(clip)
        except Exception as e:
            result["errors"].append(str(a["clip"]) + ": " + repr(e))

    for _bn in moves:
        tgt, cl = moves[_bn]
        try:
            if mp.MoveClips(cl, tgt):
                result["moved"] += len(cl)
            else:
                result["errors"].append("MoveClips returned false -> " + str(tgt.GetName()))
        except Exception as e:
            result["errors"].append("move -> " + str(tgt.GetName()) + ": " + repr(e))

    mp.SetCurrentFolder(src)
'''


def run(plan):
    """Exec the operation in-process under the x64 shim (this file's own entry point)."""
    import connect
    r = connect.get_resolve()
    if not r:
        return {"error": "could not connect to Resolve"}
    p = r.GetProjectManager().GetCurrentProject()
    ns = {"resolve": r, "project": p, "args": plan}
    exec(SORT_BODY, ns)                         # noqa: S102 - our own body, the same one MCP runs
    return ns["result"]


def main():
    if "--plan" not in sys.argv:
        print(json.dumps({"error": "usage: sort_clips_resolve.py --plan plan.json"}))
        return
    plan = json.load(open(sys.argv[sys.argv.index("--plan") + 1], encoding="utf-8"))
    print(json.dumps(run(plan), indent=2))


if __name__ == "__main__":
    main()
