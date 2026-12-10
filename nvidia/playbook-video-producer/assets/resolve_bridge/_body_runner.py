"""_body_runner.py - the SHIM half of resolve_op: exec an operation body against Resolve (x64 only).

Reads {"body": "<source>", "args": {...}} on stdin, connects to Resolve, injects the same names the
vendor MCP server's run_script injects (`resolve`, `project`) plus our `args`, execs the body, and
prints {"result": ...} - or {"error": "..."} on any failure, so the caller never has to parse a
traceback out of stderr.

This is what lets ONE body serve both backends: the MCP server provides this environment itself, and
this script reproduces it on the shim side.

Run under the x64 shim interpreter (VP_X64PY); arm64 Python cannot load fusionscript.dll.
"""
import os
import sys
import json
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    try:
        payload = json.loads(sys.stdin.read())
    except ValueError as e:
        print(json.dumps({"error": "bad payload: %s" % e}))
        return 1
    try:
        from connect import get_resolve
        r = get_resolve()
        if r is None:
            print(json.dumps({"error": "scriptapp('Resolve') returned None - open Resolve, then retry."}))
            return 1
        p = r.GetProjectManager().GetCurrentProject()
        if p is None:
            print(json.dumps({"error": "no current project - open or create one, then retry."}))
            return 1
        ns = {"resolve": r, "project": p, "args": payload.get("args") or {}}
        exec(payload["body"], ns)                  # noqa: S102 - executing OUR OWN operation body, by design
        print(json.dumps({"result": ns.get("result")}, default=str))
        return 0
    except (Exception, SystemExit):
        print(json.dumps({"error": traceback.format_exc()[-1200:]}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
