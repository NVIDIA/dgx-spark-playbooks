"""Local shim between Codex CLI and Ollama's OpenAI-compatible API.

Codex wraps every MCP server's tools in a `{"type": "namespace", "tools": [...]}`
object before sending them to the model (its "code mode" tool-exposure format,
used for ALL MCP servers regardless of size - confirmed with a 2-tool dummy
server). Small local models (devstral, gemma, etc, served via Ollama) were never
trained on that convention and either can't see the nested tools at all, or
narrate about calling them without ever emitting a real tool_call. GPT-5-class
models understand it natively, so this only matters for the local-Ollama path.

This shim sits between Codex and Ollama, unwraps each `namespace` tool's nested
`tools` list into plain top-level {"type": "function", ...} entries (the shape
Ollama's tool-calling chat templates actually expect), and forwards everything
else unchanged. Codex itself doesn't care whether a tool_call name is namespaced
or not - it dispatches by matching the name against whatever it registered - so
the model calling the plain sub-tool name (e.g. "where_is_it") round-trips fine.

Point `model_providers.ollama_local.base_url` at this shim instead of Ollama
directly; it forwards everything else to the real Ollama untouched.
"""
import os
import http.server
import socketserver
import urllib.request
import urllib.error
import json
import sys

REAL = "http://127.0.0.1:11434"
PORT = 11436

# A few of our own tool names, so the log can answer the only question that matters when the model
# ignores the tools: are they actually IN the request, or were they never sent / silently dropped?
_OURS = {"where_is_it", "reframe_video", "find_moment_said", "sort_clips", "batch_cut", "tutorial",
         "prep_media", "remove_fillers", "find_all_to_timeline", "reframe_all_ratios"}
_LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data",
                    "codex_proxy.log")


def _log(msg):
    try:
        with open(_LOG, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    except Exception:
        pass


# Namespaces to DROP entirely before forwarding, as a comma-separated prefix list.
# Why: flattening is necessary but not sufficient. On a real run this proxy sees 20 tools arrive and 125
# leave - ours (38) plus Codex's bundled `codex_apps` (~85) plus multi_agent. A frontier model picks
# correctly from 125; devstral does not - it ignored our `where_is_it` and shelled out instead, then
# reported success having failed. Dropping the bundled app namespaces for THIS PROFILE ONLY takes the
# list back to something a local model can choose from, and does it here rather than by disabling
# anyone's plugins globally - the Desktop app and the GPT-5 profile keep every tool they had.
# Set VP_CODEX_KEEP_ALL=1 to forward everything unfiltered.
DROP_NAMESPACE_PREFIXES = [p for p in os.environ.get(
    "VP_CODEX_DROP_NAMESPACES", "mcp__codex_apps__,multi_agent").split(",") if p]

# Individual (non-namespaced) tools to drop by exact name. Empty by default.
# Why this exists: devstral is a CODING model - given both a shell and our 38 tools, it reaches for the
# shell it was trained on, even when told not to (observed: it piped JSON-RPC into our own mcp_server.py
# from PowerShell rather than just calling the tool). Setting
#   VP_CODEX_DROP_TOOLS=exec_command,write_stdin
# removes the shell entirely, making our tools the only way to act. That is both a diagnostic - it
# proves whether the cause is affordance/bias rather than capability - and arguably the right shape for
# a "drive the video tools" profile, where running arbitrary commands was never the point.
# Codex's other core tools (view_image, request_user_input, get_goal, the MCP-resource helpers) are
# left alone; they don't compete with ours.
DROP_TOOL_NAMES = {t for t in os.environ.get("VP_CODEX_DROP_TOOLS", "").split(",") if t}


def _flatten_tools(tools):
    out = []
    dropped = []
    keep_all = os.environ.get("VP_CODEX_KEEP_ALL") == "1"
    for t in tools:
        if t and t.get("type") == "namespace" and isinstance(t.get("tools"), list):
            nm = t.get("name") or ""
            if not keep_all and any(nm.startswith(pre) for pre in DROP_NAMESPACE_PREFIXES):
                dropped.append("%s(%d)" % (nm, len(t["tools"])))
                continue
            out.extend(t["tools"])
        else:
            nm = t.get("name") or (t.get("function") or {}).get("name") or ""
            if nm in DROP_TOOL_NAMES:
                dropped.append(nm)
                continue
            out.append(t)
    if dropped:
        _log("  dropped namespaces: " + ", ".join(dropped))
    return out


class H(http.server.BaseHTTPRequestHandler):
    def _relay(self, resp):
        data = resp.read()
        self.send_response(resp.status)
        for k, v in resp.headers.items():
            if k.lower() not in ("content-length", "transfer-encoding"):
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        try:
            j = json.loads(body)
            if isinstance(j.get("tools"), list):
                before = len(j["tools"])
                ns = [t.get("name") for t in j["tools"] if t and t.get("type") == "namespace"]
                j["tools"] = _flatten_tools(j["tools"])
                names = [t.get("name") or (t.get("function") or {}).get("name") for t in j["tools"]]
                if os.environ.get("VP_CODEX_DUMP_NAMES") == "1":
                    _log("  ALL NAMES: " + ", ".join(str(n) for n in names))
                _log("%s tools %d -> %d | namespaces unwrapped: %s | ours visible: %s"
                     % (self.path, before, len(j["tools"]), ns or "none",
                        sorted(n for n in names if n in _OURS)[:6] or "NONE"))
                body = json.dumps(j).encode("utf-8")
        except Exception as e:
            print("flatten error (forwarding body unmodified):", e, file=sys.stderr)
        req = urllib.request.Request(
            REAL + self.path, data=body, method="POST",
            headers={k: v for k, v in self.headers.items() if k.lower() not in ("host", "content-length")},
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                self._relay(resp)
        except urllib.error.HTTPError as e:
            with e:
                self._relay(e)
        except Exception as e:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(str(e).encode())

    def do_GET(self):
        req = urllib.request.Request(REAL + self.path, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                self._relay(resp)
        except urllib.error.HTTPError as e:
            with e:
                self._relay(e)
        except Exception as e:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(str(e).encode())

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", PORT), H) as srv:
        print("codex_mcp_flatten_proxy on :%d -> %s" % (PORT, REAL))
        srv.serve_forever()
