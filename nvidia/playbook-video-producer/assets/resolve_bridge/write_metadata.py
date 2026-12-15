"""write_metadata.py - write our VLM-derived Description + Keywords onto matching Media Pool clips so
Resolve's NATIVE metadata search + Smart Bins can find our footage (ADR-026).

  <x64py> resolve_bridge/write_metadata.py --plan data/index/metadata_plan.json

Plan: {"clips": [{"stem": "<clip stem>", "description": "...", "keywords": "a, b, c"}, ...]}
Matches plan entries to the OPEN Media Pool folder's clips by stem (filename without extension).
Only sets Description/Keywords on matched clips (idempotent, overwrites).

ONE BODY, TWO BACKENDS (ADR-041): `WRITE_METADATA_BODY` is the only copy of this logic - `run()` execs
it locally under the x64 shim, and callers can run the identical string through resolve_op on the vendor
MCP server. Reading the plan FILE stays on the arm64 side (the MCP sandbox has no filesystem); the plan's
contents travel in as `args`. See resolve_op.py for the rules.
"""
import os
import sys
import json

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

# ---- THE operation. Builtins only; `project` injected by both backends; `args`: {"clips": [...]}.
WRITE_METADATA_BODY = '''
def _stem(name):
    # No os.path (sandbox blocks imports): strip any directory part, then the final extension.
    n = (name or "").replace("\\\\", "/").rsplit("/", 1)[-1]
    return n.rsplit(".", 1)[0] if "." in n else n

mp = project.GetMediaPool()
folder = mp.GetCurrentFolder()
clips = (folder.GetClipList() or []) if folder else []
by_stem = {}
for e in (args.get("clips") or []):
    if e.get("stem"):
        by_stem[e["stem"]] = e

matched = 0
written = 0
errors = []
for c in clips:
    e = by_stem.get(_stem(c.GetName()))
    if not e:
        continue
    matched += 1
    requested = [(field, e[key]) for field, key in (("Description", "description"), ("Keywords", "keywords"))
                 if e.get(key)]
    ok = bool(requested)
    try:
        for field, value in requested:
            if not c.SetMetadata(field, value):
                ok = False
                errors.append(str(c.GetName()) + ": SetMetadata failed for " + field)
    except Exception as ex:          # one bad clip shouldn't sink the batch
        ok = False
        errors.append(str(c.GetName()) + ": " + str(ex))
    if ok:
        written += 1

result = {"bin": folder.GetName() if folder else None, "total_in_bin": len(clips),
          "matched": matched, "written": written}
if errors:
    result["errors"] = errors[:5]
'''


def args_for(plan):
    """The plan's CONTENTS become the body's args - the file itself is read arm64-side."""
    return {"clips": list((plan or {}).get("clips") or [])}


def run(plan):
    """Exec the operation in-process under the x64 shim (this file's own entry point)."""
    from connect import get_resolve
    r = get_resolve()
    p = r.GetProjectManager().GetCurrentProject()
    if not p:
        return {"error": "no project open"}
    ns = {"resolve": r, "project": p, "args": args_for(plan)}
    exec(WRITE_METADATA_BODY, ns)           # noqa: S102 - our own body, the same one MCP runs
    return ns["result"]


if __name__ == "__main__":
    planfile = sys.argv[sys.argv.index("--plan") + 1] if "--plan" in sys.argv else None
    try:
        plan = json.load(open(planfile, encoding="utf-8")) if planfile else {"clips": []}
        result = run(plan)
    except Exception as e:
        result = {"error": str(e)}
    print(json.dumps(result))
