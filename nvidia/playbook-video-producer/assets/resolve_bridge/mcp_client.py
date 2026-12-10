"""mcp_client.py - stdlib-only MCP client for the vendor-shipped Resolve MCP server (ResolveMCP.exe).

This is the SECOND Resolve backend (alongside the x64 shim subprocess pattern): instead of
subprocess-ing a standalone script into a separate x64 Python interpreter that imports
DaVinciResolveScript and connects itself, we hand a script BODY to the vendor's own MCP server,
which runs it in-process against Resolve with `resolve` and `project` already injected. No import,
no connect boilerplate, no x64 interpreter needed for anything the sandbox allows.

Historical transport observations (2026-08-31, build 21.1.00009):
  - Q1 (native arm64 fusionscript.dll): still FALSE on this build - Resolve.exe + fusionscript.dll are
    still PE 0x8664 (x64). The x64 shim (resolve_bridge/*.py + VP_X64PY) is NOT retired by this build.
  - Q2 (MCP coverage): FULL coverage of all 6 critical capabilities, confirmed LIVE (not just by name-
    match): SmartReframe, SetMetadata, AddSubFolder/MoveClips, AppendToTimeline/CreateEmptyTimeline,
    MarkInOut/GetStart+EndFrame, and project/media-pool read all work through `run_script`.
  - GOTCHA 1: `run_script` is a hard sandbox - `import os` (and sys/pathlib/shutil/subprocess/network)
    raises PermissionError. Anything that needs real OS access (ffmpeg, file paths beyond what Resolve's
    own API returns) needs `run_script(..., unsafe=True)` -> the `run_script_unsafe` tool.
  - GOTCHA 2: media-pool WRITES (AddSubFolder, CreateEmptyTimeline) silently return None on the
    transient "Untitled Project" - no exception, same inert-call footgun as ADR-026/031. A real
    created/saved project accepts them fine. Never assume a write failed without checking which
    project is current.
  - GOTCHA 3 (found 2026-09-01, cost hours): responses over ~2 KB DEADLOCK unless stderr is drained.
    stderr is a PIPE with a finite OS buffer; when it fills, the server blocks writing to it and
    therefore stops writing stdout too, so the client waits forever for a reply that can never arrive.
    Symptom is indistinguishable from "the server wedged": small scripts fine, real ones hang. Measured:
    2 KB ok, 8 KB hung every time - and a 20-clip project's state payload sits right in that window,
    which is why `resolve_state.state_via_mcp` appeared broken. Fix: a daemon thread draining stderr
    from __init__ (below). After it: 200 KB in ~0.5 s.
  - GOTCHA 4: the sandbox blocks `import os` at EVERY scope - module level AND inside a function body.
    `resolve_state.MCP_SCRIPT` originally did `import os as _os` inside `_is_video()` and raised
    PermissionError on the first clip. Script bodies must use pure builtins/string ops, or go `unsafe=True`.
  - A sandbox violation POISONS THE SESSION: after a PermissionError the server stops answering that
    connection entirely. A fresh ResolveMCP() works fine - so recover by re-spawning, not by retrying
    on the same handle.
  - PROTOCOL GOTCHA: talking to ResolveMCP.exe from a bare Python subprocess with `text=True` +
    line-buffered stdout HANGS - the response sits in the OS pipe but readline() never wakes up
    (a Windows text-mode pipe-buffering quirk, not a server bug - confirmed via
    `Support/logs/mcp.log`, which shows the server replying instantly). Fix: bufsize=0 (unbuffered
    BINARY), read one byte at a time until b"\\n".

Usage:
    from mcp_client import ResolveMCP
    with ResolveMCP() as mcp:
        r = mcp.run_script("result = {'name': project.GetName()}")
        r = mcp.run_script("import subprocess; result = {'ok': True}", unsafe=True)
"""
from __future__ import annotations
import os
import json
import time
import threading
import collections
import subprocess

DEFAULT_EXE = r"C:\Program Files\Blackmagic Design\DaVinci Resolve\ResolveMCP.exe"
EXE = os.environ.get("VP_RESOLVE_MCP_EXE", DEFAULT_EXE)


class MCPError(Exception):
    pass


class ResolveMCP:
    """A minimal MCP stdio client, scoped to what we need: initialize + run_script/run_script_unsafe.
    Not a general MCP SDK - just enough to drive ResolveMCP.exe from our own process (no Claude Code
    host in the loop). One process per `with` block; cheap to spin up per call."""

    def __init__(self, exe=None, start_timeout=15.0):
        self.exe = exe or EXE
        self._id = 0
        self.p = subprocess.Popen([self.exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, bufsize=0)
        # DRAIN STDERR CONTINUOUSLY, or large responses deadlock. stderr is a PIPE with a finite OS
        # buffer (~64 KB): once it fills, the server BLOCKS writing to it, which means it also stops
        # writing stdout, and we wait forever for a reply it can no longer send. Measured 2026-09-01:
        # responses up to ~2 KB were fine, >=8 KB hung every time - and the real state payload for a
        # 20-clip project lands in exactly that range, which is why `state_via_mcp` looked broken.
        # Keep the last chunk so a crash still reports something useful.
        self._err = collections.deque(maxlen=64)
        t = threading.Thread(target=self._drain_stderr, daemon=True)
        t.start()
        try:
            self._initialize(start_timeout)
        except BaseException:
            self.close()
            raise

    def _drain_stderr(self):
        try:
            while True:
                chunk = self.p.stderr.read(4096)
                if not chunk:
                    return
                self._err.append(chunk)
        except Exception:
            return

    def stderr_tail(self, n=2000):
        return b"".join(self._err).decode(errors="replace")[-n:]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        try:
            self.p.terminate()
        except Exception:
            pass
        try:
            self.p.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait(timeout=3)
        except Exception:
            pass
        finally:
            for pipe in (self.p.stdin, self.p.stdout, self.p.stderr):
                try:
                    if pipe is not None:
                        pipe.close()
                except Exception:
                    pass

    # ---- wire ----------------------------------------------------------------------------------
    def _send(self, obj):
        self.p.stdin.write((json.dumps(obj) + "\n").encode())
        self.p.stdin.flush()

    def _read(self, timeout):
        """Read ONE newline-delimited JSON message. MUST be unbuffered binary reads - see the
        PROTOCOL GOTCHA above; readline() on a text-mode pipe hangs even though the server has
        already written the reply (verified via Support/logs/mcp.log).

        The read runs on a DAEMON THREAD because `stdout.read(1)` BLOCKS: a bare `while time.time()-t0 <
        timeout` loop only re-checks the deadline BETWEEN reads, so if the server goes quiet mid-message
        the timeout can never fire and the caller hangs forever. That is fine while the server always
        answers (it did throughout the 2026-09-01 verification) - but every ported bridge call site would
        inherit an un-timeout-able hang, which is strictly worse than a clean error. Fixed before the
        migration rather than after (ADR-041)."""
        import threading
        box = {}

        def _pump():
            try:
                box["msg"] = self._read_blocking()
            except BaseException as e:                       # noqa: BLE001 - relayed to the caller below
                box["err"] = e

        t = threading.Thread(target=_pump, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            # Thread is parked in a blocking read we cannot interrupt - kill the server so it can't leak,
            # and surface a real error instead of hanging the caller.
            self.close()
            raise MCPError(f"no response within {timeout}s (server stopped replying mid-message)")
        if "err" in box:
            raise box["err"]
        return box["msg"]

    def _read_blocking(self):
        """The actual byte-at-a-time framing read. Always call via _read() so it is bounded."""
        buf = b""
        while True:
            c = self.p.stdout.read(1)
            if not c:
                # Popen was opened with bufsize=0, so stderr is a raw (unbuffered) FileIO - .read(n) on
                # a raw stream returns whatever is already available (or b"" at EOF) rather than
                # blocking to fill n bytes the way a BufferedReader would. read1() would be the
                # equivalent on a BUFFERED stream, but raw FileIO doesn't have it at all.
                raise MCPError(f"server closed stdout before replying. stderr: {self.stderr_tail()}")
            buf += c
            if c == b"\n":
                return json.loads(buf.decode())

    def _call(self, method, params=None, notify=False, timeout=30.0):
        msg = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        if not notify:
            self._id += 1
            msg["id"] = self._id
        self._send(msg)
        if notify:
            return None
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.close()
                raise MCPError(f"no response to {method} within {timeout}s")
            response = self._read(remaining)
            # Launch/prep can emit progress notifications before the response.
            # These are not the result of our request (JSON-RPC notifications have no id).
            if "id" not in response and "method" in response:
                continue
            if response.get("id") != msg["id"]:
                self.close()
                raise MCPError(f"unexpected response id to {method}: {response.get('id')}")
            return response

    def _initialize(self, timeout):
        r = self._call("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                       "clientInfo": {"name": "video-producer-agent", "version": "0.1"}},
                       timeout=timeout)
        if "error" in r:
            raise MCPError(f"initialize failed: {r['error']}")
        self.server_info = r.get("result", {}).get("serverInfo")
        self._call("notifications/initialized", notify=True)

    # ---- generic passthrough (any of ResolveMCP.exe's tools, not just run_script) --------------
    def call_tool(self, name, arguments=None, timeout=30.0):
        """Call any ResolveMCP.exe tool by name (run_script, list_luts, generate_lut, get_scripting_api,
        etc.) - not just the two convenience wrappers below. Returns the tool's raw text content,
        parsed as JSON if it looks like JSON, else the raw string. Used by agent_core.py to expose
        ResolveMCP's other 12 tools directly to devstral/Hermes, alongside the run_script/
        run_script_unsafe path our own compound tools already use internally via resolve_op.py."""
        r = self._call("tools/call", {"name": name, "arguments": arguments or {}}, timeout=timeout + 5)
        if "error" in r:
            raise MCPError(f"tools/call({name}) failed: {r['error']}")
        content = r.get("result", {}).get("content", [])
        text = content[0].get("text") if content else None
        if text is None:
            raise MCPError(f"unexpected {name} response: {r}")
        if r.get("result", {}).get("isError") or text.lstrip().lower().startswith("error:"):
            raise MCPError(text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text

    # ---- the one tool we need ---------------------------------------------------------------
    def run_script(self, script, unsafe=False, timeout=30.0):
        """Run `script` inside Resolve's own scripting context (`resolve`/`project` pre-injected).
        Set a `result` variable in the script for structured data back; stdout is also captured.
        unsafe=True -> run_script_unsafe (real OS access: files/network/subprocess) - only when the
        script genuinely needs it (ffmpeg, file paths). Returns the parsed {'result': ...} dict, or
        raises MCPError with the tool's own error text on failure."""
        r = self._call("tools/call", {"name": "run_script_unsafe" if unsafe else "run_script",
                                       "arguments": {"script": script, "timeout": min(timeout, 60)}},
                       timeout=timeout + 5)
        if "error" in r:
            raise MCPError(f"tools/call failed: {r['error']}")
        content = r.get("result", {}).get("content", [])
        text = content[0].get("text") if content else None
        if text is None:
            raise MCPError(f"unexpected run_script response: {r}")
        if r.get("result", {}).get("isError") or text.lstrip().lower().startswith("error:"):
            raise MCPError(text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"raw": text}


def available():
    """True if the vendor Resolve MCP exe is present on this box (cheap existence check, no launch)."""
    return os.path.exists(EXE)


if __name__ == "__main__":
    with ResolveMCP() as mcp:
        print(json.dumps(mcp.run_script("result = {'project': project.GetName()}"), indent=2))
