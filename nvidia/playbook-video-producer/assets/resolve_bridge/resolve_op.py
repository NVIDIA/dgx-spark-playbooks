"""resolve_op.py - ONE operation body, THREE transports (the shim<->MCP migration helper).

The problem this solves: the first MCP port (`resolve_state`) had to write its logic TWICE - once as
Python for the x64 shim, once as a source string for `run_script`. Doing that across the ~29 bridge
scripts would mean 29 pairs of near-identical logic that silently drift apart, and a bug fixed on one
backend but not the other is exactly the kind of thing nobody notices until a demo.

So: an operation is defined ONCE, as a source string that talks only to Resolve's API. Both transports
execute that same string.

    native -> exec the body RIGHT HERE on ARM64 via the pure-Python Resolve API (vendor/dvr_api). No
            subprocess, no server, no x64 interpreter. ~0.3 ms/call. The default where available.
    shim -> subprocess an x64 Python (`_body_runner.py`) that connects, injects `resolve`/`project`/
            `args` into a namespace, exec()s the body and prints `result` as JSON.
    mcp  -> hand the same body to the vendor server's `run_script`, which injects `resolve`/`project`
            itself; `args` is prepended as a Python literal (repr - see _with_args for why not JSON).

Backend comes from VP_RESOLVE_BACKEND ('shim' default, or 'mcp'), overridable per call.

THREE RULES FOR WRITING A BODY (learned the hard way on 2026-09-01, ADR-041):

 1. BUILTINS ONLY - no `import` of anything. The MCP sandbox blocks imports at EVERY scope, including
    inside a function body. Do file/path/ffmpeg work in the arm64 CALLER and pass results in via `args`.
    (If an operation genuinely needs OS access it must use unsafe=True - a deliberate exception, not a
    default, and it only means anything on the mcp backend.)
 2. ONE BODY PER LOGICAL OPERATION. Both transports pay a fixed cost per crossing (~150 ms mcp, ~160 ms
    shim), so a chatty port that makes five round trips where the old script made one is a regression.
    Put the whole operation in the body and return everything the caller needs in `result`.
 3. SET `result` TO A JSON-SERIALISABLE DICT. It is the only channel out. Resolve objects are not
    serialisable - pull names/paths/numbers off them inside the body.

Usage:
    from resolve_op import run, Session
    BODY = "mp = project.GetMediaPool()\\nresult = {'bin': mp.GetCurrentFolder().GetName()}"
    run(BODY)                      # honours VP_RESOLVE_BACKEND
    run(BODY, backend="mcp")       # force one
    with Session() as s:           # reuse ONE mcp server across many ops (saves ~200 ms spawn each)
        s.run(BODY_A)
        s.run(BODY_B)
"""
from __future__ import annotations
import os
import sys
import json
import subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RUNNER = os.path.join(HERE, "_body_runner.py")


class OpError(Exception):
    """An operation failed on either backend. Carries which one, so the message says which road broke."""

    def __init__(self, msg, backend=None):
        super().__init__("[%s] %s" % (backend, msg) if backend else str(msg))
        self.backend = backend


def backend_name(explicit=None):
    """Which backend to use: explicit argument > VP_RESOLVE_BACKEND > AUTO-DETECT (mcp > native > shim).

    **Why mcp is the default even though `native` is ~500x faster per call:** the vendor MCP server
    SHIPS WITH RESOLVE, while the pure-Python `DaVinciResolve` package is a PRIVATE, unreleased
    Blackmagic build. A product whose default path depends on something we cannot ship - or that a
    customer, teammate or reviewer cannot obtain - is not a product. So the default is the road anyone
    with Resolve can walk, and `native` is opt-in per machine (`VP_RESOLVE_BACKEND=native`) for boxes
    that have the private package. If it is ever released publicly, promoting it is a one-line change
    here (ADR-044).

    Auto-detect prefers **mcp when the vendor server is installed**, else the x64 shim. Deliberately not
    a hardcoded default either way: hardcoding 'shim' means a box with the vendor MCP never uses it
    (and still needs the x64 interpreter installed - the one manual step we want gone); hardcoding 'mcp'
    breaks every box on Max's custom build, which ships no MCP at all. Detection makes the SAME payload
    correct on both, which is the portability pillar - `deploy/` is the product.

    Override per machine with VP_RESOLVE_BACKEND=shim|mcp in .env when you need to pin one.
    """
    if explicit:
        return str(explicit).strip().lower()
    env = os.environ.get("VP_RESOLVE_BACKEND")
    if env:
        return env.strip().lower()
    sys.path.insert(0, HERE)
    try:                                    # 1st choice: the VENDOR MCP server (ships with Resolve)
        import mcp_client
        if mcp_client.available():
            return "mcp"
    except Exception:
        pass
    try:                                    # 2nd: the pure-Python API, if this box has it (see below)
        import connect
        if connect.native_api_available():
            return "native"
    except Exception:
        pass
    return "shim"                           # last resort: subprocess an x64 interpreter


def _x64py():
    return os.environ.get("VP_X64PY") or os.path.join(os.path.expanduser("~"), "python312-x64", "python.exe")


def compose(body, args=None, prelude=()):
    """Assemble the source that actually runs: args literal, then any PRELUDE fragments, then the body.

    A prelude is a reusable import-free source fragment (e.g. smartreframe.REFRAME_SRC) that several
    operations share. It exists because a body cannot `import` a helper module inside the sandbox - and
    the alternative, copy-pasting helper logic into every body, would reintroduce exactly the duplication
    this module was built to remove. The SAME fragment text is exec'd by the helper module itself, so
    there is still one copy of the logic.
    """
    return _with_args("\n".join(list(prelude) + [body]), args)


def _with_args(body, args):
    """Prepend `args` as a PYTHON literal (repr), NOT JSON.
    Textual injection because the sandbox gives us no other channel in, and the body cannot
    `import json` to parse a string. It must be repr(), NOT json.dumps(): JSON renders
    True/False/None as true/false/null, which are not Python names, so any body handed a
    boolean or None dies with `NameError: name 'true' is not defined` the moment it runs.
    Only ever affected the mcp backend - the shim gets `args` as a real dict via stdin JSON,
    so a shim-only test would have missed it entirely."""
    return "args = " + repr(dict(args or {})) + "\n" + body


def _run_native(body, args, prelude=()):
    """Run the body IN-PROCESS on ARM64 via the pure-Python Resolve API (ADR-044).

    No subprocess, no server, no x64 interpreter: `connect.get_resolve_native()` speaks the fusionscript
    protocol over a socket from this very process, so the body executes here with `resolve`/`project`
    injected exactly as the other two transports inject them. Measured ~0.3 ms/call against ~137 ms for
    the shim (which pays a process spawn per call) and ~140 ms for MCP (a JSON-RPC round trip)."""
    sys.path.insert(0, HERE)
    import connect
    r = connect.get_resolve_native()
    if r is None:
        raise OpError("pure-Python Resolve API unavailable (vendor/dvr_api missing, or Resolve closed)",
                      "native")
    p = r.GetProjectManager().GetCurrentProject()
    if p is None:
        raise OpError("no current project - open or create one, then retry", "native")
    ns = {"resolve": r, "project": p, "args": dict(args or {})}
    try:
        exec("\n".join(list(prelude) + [body]), ns)     # noqa: S102 - our own operation body
    except Exception as e:
        raise OpError("%s: %s" % (type(e).__name__, e), "native")
    return ns.get("result")


def _run_shim(body, args, timeout, prelude=()):
    """x64 subprocess: _body_runner.py connects, injects, execs, prints {"result": ...}."""
    payload = json.dumps({"body": "\n".join(list(prelude) + [body]), "args": args or {}})
    try:
        p = subprocess.run([_x64py(), RUNNER], input=payload, capture_output=True, text=True,
                           cwd=ROOT, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise OpError("timed out after %ss" % timeout, "shim")
    except OSError as e:
        raise OpError("cannot start the x64 shim (%s): %s" % (_x64py(), e), "shim")
    out = p.stdout or ""
    try:
        d = json.loads(out[out.index("{"):out.rindex("}") + 1])
    except ValueError:
        raise OpError("no JSON from the shim runner. stderr: %s" % (p.stderr or "")[-300:], "shim")
    if "error" in d:
        raise OpError(d["error"], "shim")
    return d.get("result")


def _run_mcp(body, args, timeout, unsafe, mcp=None, prelude=()):
    sys.path.insert(0, HERE)
    own = mcp is None
    executable = "Resolve MCP backend"
    try:
        import mcp_client
        executable = mcp_client.EXE
        mcp = mcp or mcp_client.ResolveMCP()
    except Exception as e:
        raise OpError("cannot start %s: %s" % (executable, e), "mcp") from e
    try:
        r = mcp.run_script(compose(body, args, prelude), unsafe=unsafe, timeout=timeout)
    except mcp_client.MCPError as e:
        raise OpError(str(e), "mcp")
    finally:
        if own:
            mcp.close()
    if not isinstance(r, dict):
        raise OpError("unexpected response: %r" % (r,), "mcp")
    if "error" in r:
        # run_script REPORTS script-side failures as {"error": traceback} instead of raising. Letting
        # that reach a caller as data is how a failure gets mistaken for an empty-but-valid answer
        # (it did exactly that in state_via_mcp - "no clips selected" when the script had crashed).
        raise OpError(str(r["error"])[-400:], "mcp")
    if "result" not in r:
        raise OpError(str(r.get("raw") or "missing result in MCP response")[-1200:], "mcp")
    return r["result"]


def run(body, args=None, backend=None, timeout=120.0, unsafe=False, mcp=None, prelude=()):
    """Execute `body` against Resolve on the selected backend and return its `result`.
    `prelude` = reusable import-free source fragments prepended to the body (see compose).
    Raises OpError on any failure - callers decide whether to degrade or propagate."""
    b = backend_name(backend)
    if b == "native":
        return _run_native(body, args, prelude)
    if b == "mcp":
        return _run_mcp(body, args, timeout, unsafe, mcp=mcp, prelude=prelude)
    return _run_shim(body, args, timeout, prelude)   # the shim has full OS access; `unsafe` is moot there


class Session:
    """Reuse ONE backend connection across several operations. On mcp this keeps a single ResolveMCP.exe
    alive (saving the ~200 ms spawn per op); on shim it is a passthrough, since the shim's cost is
    inherently per-call. Use it for any flow that makes more than a couple of calls."""

    def __init__(self, backend=None):
        self.backend = backend_name(backend)
        self._mcp = None

    def __enter__(self):
        if self.backend == "mcp":
            sys.path.insert(0, HERE)
            try:
                import mcp_client
                self._mcp = mcp_client.ResolveMCP()
            except Exception as e:
                raise OpError(str(e), self.backend) from e
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self._mcp is not None:
            self._mcp.close()
            self._mcp = None

    def run(self, body, args=None, timeout=120.0, unsafe=False, prelude=()):
        return run(body, args, backend=self.backend, timeout=timeout, unsafe=unsafe, mcp=self._mcp,
                   prelude=prelude)
