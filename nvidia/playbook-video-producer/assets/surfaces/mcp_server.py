"""mcp_server.py - expose the SAME tool core (surfaces/agent_core.py's TOOLS + DISPATCH) as a first-class
MCP server, so Codex's OWN reasoning can select + call our tools directly instead of shell-invoking them.

Hand-rolled, stdlib-only stdio JSON-RPC (no `mcp` SDK dependency - same approach as
resolve_bridge/mcp_client.py, which we already verified works talking to the vendor Resolve MCP server).
This is the SERVER side of that same protocol.

Why hand-rolled and not the underlying agent_core.run_turn(): run_turn is OUR orchestrator's loop (it picks
the model, drives the tool-choice loop itself, and has deterministic routers/tutorial hooks baked in for
OUR chat surface). Codex is a DIFFERENT orchestrator - it should do its own tool selection over the same
tools, not hand control back to our loop. So this exposes the raw TOOLS/DISPATCH pair, one level below
run_turn, exactly the boundary the codex-migration runbook describes ("the core stays surface-agnostic").

TOOLS is already OpenAI function-calling JSON - its "parameters" field IS a valid JSON Schema, so it's used
directly as MCP's "inputSchema" with zero conversion.

Register with Codex (per-machine, not tracked in git - see ~/.codex/vp-ollama.config.toml):
    [mcp_servers.video_producer]
    command = "C:\\Video-Producer-Agent\\.venv\\Scripts\\python.exe"
    args = ["C:\\Video-Producer-Agent\\surfaces\\mcp_server.py"]

Run standalone for a smoke test:
    .venv/Scripts/python.exe surfaces/mcp_server.py < requests.jsonl
"""
from __future__ import annotations
import os
import sys
import json
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import agent_core

PROTOCOL_VERSION = "2024-11-05"


def _read(stream):
    """One newline-delimited JSON-RPC message from a BINARY stdin. Must be unbuffered/line-based reads,
    not a text-mode readline() loop - see resolve_bridge/mcp_client.py's PROTOCOL GOTCHA for why (a
    Windows pipe-buffering quirk on the OTHER side of this same wire format bit us there; reading here
    the same defensive way rather than assuming stdin buffering behaves)."""
    line = stream.readline()
    if not line:
        return None
    line = line.strip()
    if not line:
        return _read(stream)
    return json.loads(line)


def _write(obj):
    s = json.dumps(obj)
    _dbg(f"SEND: {s}")
    sys.stdout.write(s + "\n")
    sys.stdout.flush()


# Optional CURATED tool surface: VP_MCP_TOOLS="a,b,c" exposes only those tools.
# Why: our own harness gives devstral 38 tools with descriptions tuned to our own system prompt, and it
# scores 100%. Codex hands it 49 in a coding-agent framing, and it stops selecting ours. The bake-off
# measured devstral at 100%/100% on FIVE tools - so tool-surface size looks like the live variable.
# (Those 38/49 are a snapshot from the ADR this comment documents, not the current live count -
# agent_core.TOOLS has grown since; check len(agent_core.TOOLS) for today's real number, currently 61.)
# Empty (default) = expose everything, unchanged.
_ONLY = {t.strip() for t in os.environ.get("VP_MCP_TOOLS", "").split(",") if t.strip()}


def _tool_defs():
    """agent_core.TOOLS (OpenAI function-calling format) -> MCP tool definitions. No schema conversion
    needed - "parameters" is already valid JSON Schema."""
    out = []
    for t in agent_core.TOOLS:
        fn = t["function"]
        if _ONLY and fn["name"] not in _ONLY:
            continue
        out.append({"name": fn["name"], "description": fn.get("description", ""),
                    "inputSchema": fn.get("parameters", {"type": "object", "properties": {}})})
    return out


def _call_tool(name, args):
    """Dispatch one tool call. Tool code prints diagnostics with bare print() in a few places
    (reframe_all_tracked.py's per-ratio progress lines, at least) - those go to sys.stdout just like
    _write()'s JSON-RPC responses do, since this whole process talks stdio JSON-RPC to the client.

    LIVE BUG FOUND 2026-09-22: a stray print() firing mid-tool-call (e.g. reframe_all_ratios_fast with
    social=true, which prints once per ratio while the WHOLE 4-ratio call is still one in-flight
    tools/call request) lands on stdout BEFORE the real JSON-RPC response - the client's readline()
    picks up that non-JSON line first, json.loads() throws, and the client treats the whole call as
    failed/garbled even though the tool is still correctly working in Resolve. Reproduced live: a
    fast+social reframe that completes all 4 formats when run directly in Python only produced 2
    timelines through real Hermes, and the FOLLOWING save_media_package call also came back wrong -
    consistent with the stdio stream getting desynced by the first corrupted response, not two
    unrelated bugs. Fix: redirect stdout to stderr for the duration of the call so ANY print() inside
    DISPATCH's whole call tree (present or future - dozens of files) can never reach the wire; restore
    the real stdout immediately after so _write() sends the actual response on a clean pipe."""
    if name not in agent_core.DISPATCH:
        return f"ERROR: unknown tool '{name}'"
    try:
        # stdout is exclusively JSON-RPC. Compound tools emit human progress
        # (e.g. each completed reframe); send it to the MCP stderr log instead.
        with redirect_stdout(sys.stderr):
            result = agent_core.DISPATCH[name](**args)
    except Exception as e:
        result = f"ERROR: {e}"
    return str(agent_core._tut_advance(result, [name]))


# Opt-in wire-trace for debugging a client (Codex, etc.) that seems to not be calling tools it was
# given - VP_MCP_DEBUG=1 logs every message to data/_mcp_server_debug.log. Off by default (no per-call
# disk write in normal operation).
_DEBUG = os.environ.get("VP_MCP_DEBUG") == "1"
_DEBUG_LOG = os.path.join(HERE, "..", "data", "_mcp_server_debug.log")


def _dbg(s):
    if not _DEBUG:
        return
    try:
        os.makedirs(os.path.dirname(_DEBUG_LOG), exist_ok=True)
        with open(_DEBUG_LOG, "a", encoding="utf-8") as f:
            f.write(s + "\n")
    except Exception:
        pass


def _warm_embedder():
    """Pre-load the sentence-transformers scorer (tools/embed_rank.py) off the critical path.

    Why: measured 2026-09-15 (Hermes session 20260915_163721_de0da1) - the FIRST real transcript search
    in a fresh MCP server process paid ~17s to load all-MiniLM-L6-v2, and that landed inside the user's
    first "find ..." turn (0.15s once warm). Hermes launches this server minutes before anyone types, so
    the load is free if it happens now. Daemon thread + swallow-everything: a warm-up must never be able
    to break or delay serving. If sentence-transformers isn't installed, embed_rank already degrades to
    keyword scoring on its own - nothing to do here."""
    try:
        import embed_rank          # tools/ is on sys.path via agent_core's own import-time setup
        embed_rank._model()
        _dbg("warm-up: embedding model loaded")
    except Exception as e:         # noqa: BLE001 - best-effort by design
        _dbg(f"warm-up skipped: {e}")
        return
    # Second cold cost, measured right after the model-load fix: the FIRST search of each transcript
    # still paid ~11s to encode its segment corpus (embed_rank.rank caches it in-process, keyed on the
    # exact texts). Running one throwaway search per transcript on disk populates that cache with the
    # identical texts a real search will use. Only a handful of transcripts exist per project; the
    # thread is a daemon, so a huge library just warms progressively rather than blocking anything.
    try:
        import glob
        import transcript_search
        tdir = os.path.join(HERE, "..", "data", "transcripts")
        stems = sorted({os.path.splitext(os.path.basename(p))[0]
                        for ext in ("json", "srt", "txt") for p in glob.glob(os.path.join(tdir, f"*.{ext}"))},
                       key=lambda s: -os.path.getmtime(next(glob.iglob(os.path.join(tdir, s + ".*")))))
        for stem in stems:
            try:
                transcript_search.search("warm-up", clip=stem, n=1)
                _dbg(f"warm-up: transcript corpus encoded for {stem}")
            except Exception as e:  # noqa: BLE001
                _dbg(f"warm-up: skipped {stem}: {e}")
    except Exception as e:         # noqa: BLE001
        _dbg(f"warm-up (transcripts) skipped: {e}")


def serve():
    _dbg(f"--- serve() started, pid={os.getpid()} ---")
    import threading
    threading.Thread(target=_warm_embedder, name="vp-warm-embedder", daemon=True).start()
    stdin = sys.stdin.buffer if hasattr(sys.stdin, "buffer") else sys.stdin
    while True:
        try:
            line = stdin.readline()
        except Exception as e:
            _dbg(f"readline exception: {e}")
            break
        if not line:
            _dbg("readline: EOF, stdin closed")
            break
        try:
            line = line.decode("utf-8") if isinstance(line, bytes) else line
            line = line.strip()
            if not line:
                continue
            _dbg(f"RECV: {line}")
            msg = json.loads(line)
        except Exception as e:
            _dbg(f"parse error: {e} line={line!r}")
            continue

        method = msg.get("method")
        msg_id = msg.get("id")
        is_notification = "id" not in msg

        if method == "initialize":
            _write({"jsonrpc": "2.0", "id": msg_id, "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "video-producer", "version": "0.1"},
            }})
        elif method == "notifications/initialized":
            pass                                       # no response for notifications
        elif method == "tools/list":
            _write({"jsonrpc": "2.0", "id": msg_id, "result": {"tools": _tool_defs()}})
        elif method == "tools/call":
            params = msg.get("params", {})
            name = params.get("name")
            args = params.get("arguments") or {}
            text = _call_tool(name, args)
            _write({"jsonrpc": "2.0", "id": msg_id,
                    "result": {"content": [{"type": "text", "text": text}]}})
        elif method in ("resources/list", "resources/templates/list", "prompts/list"):
            # We expose TOOLS, not resources or prompts. Answer these anyway, with an empty list.
            # Returning -32601 here actively harms us: Codex's core tools (list_mcp_resources,
            # read_mcp_resource, ...) probe them, and a local model reads three consecutive protocol
            # ERRORS as "this server is broken" - observed live, devstral concluded "I don't see the
            # video_producer server listed" and went looking for AGENTS.md instead of calling a tool.
            # An empty result is both protocol-correct (these are optional capabilities we don't
            # advertise) and, more importantly, unambiguous: nothing here, move on to the tools.
            key = {"resources/list": "resources",
                   "resources/templates/list": "resourceTemplates",
                   "prompts/list": "prompts"}[method]
            _write({"jsonrpc": "2.0", "id": msg_id, "result": {key: []}})
        elif method == "resources/read":
            # Same reasoning, but a read of a specific URI genuinely has no answer - say so as a
            # well-formed error rather than "method not found", which reads as a broken server.
            _write({"jsonrpc": "2.0", "id": msg_id, "error": {
                "code": -32002,
                "message": "no resources: this server exposes tools only (call tools/list)"}})
        elif is_notification:
            pass
        else:
            _write({"jsonrpc": "2.0", "id": msg_id,
                    "error": {"code": -32601, "message": f"method not found: {method}"}})


if __name__ == "__main__":
    serve()
