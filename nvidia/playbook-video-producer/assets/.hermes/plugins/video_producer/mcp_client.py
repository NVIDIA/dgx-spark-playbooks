"""Persistent stdio connection from the Hermes plugin to the project MCP server."""
import atexit
from collections import deque
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
_project_binding = Path(HERE) / 'project-root.txt'
PROJECT_ROOT = (_project_binding.read_text(encoding='utf-8').strip() if _project_binding.is_file()
                else os.path.abspath(os.path.join(HERE, "..", "..", "..")))
VENV_PY = os.path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe")
SERVER = os.path.join(PROJECT_ROOT, "surfaces", "mcp_server.py")


class VideoProducerMCP:
    """Serialize calls to one persistent server; never replay a failed editing call."""

    def __init__(self):
        self._proc = None
        self._id = 0
        self._lock = threading.Lock()
        self._responses = queue.Queue()
        self._errors = deque(maxlen=20)
        atexit.register(self.close)

    def close(self):
        proc, self._proc = self._proc, None
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream:
                    stream.close()

    @staticmethod
    def _read_stdout(stream, responses):
        try:
            for line in stream:
                responses.put(json.loads(line))
        except (ValueError, OSError) as exc:
            responses.put(exc)
        finally:
            responses.put(EOFError("Project MCP server closed stdout"))

    @staticmethod
    def _read_stderr(stream, errors):
        try:
            for line in stream:
                errors.append(line.rstrip())
        except (OSError, ValueError):
            pass

    def _ensure_started(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        self.close()
        if not os.path.isfile(VENV_PY):
            raise RuntimeError(f"Project Python missing: {VENV_PY}; run deploy/install.ps1")
        env = os.environ.copy()
        # Keep the host's packages out of the independently managed video venv.
        env.pop('PYTHONPATH', None)
        env.pop('PYTHONHOME', None)
        env['PYTHONNOUSERSITE'] = '1'
        env.update(VP_RESOLVE_BACKEND="mcp", VP_TRANSCRIBE_BACKEND="whispercpp",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONIOENCODING="utf-8")
        env["PATH"] = os.path.join(PROJECT_ROOT, "vendor", "ffmpeg") + os.pathsep + env.get("PATH", "")
        self._responses = queue.Queue()
        self._errors = deque(maxlen=20)
        self._proc = subprocess.Popen(
            [VENV_PY, "-u", SERVER], cwd=PROJECT_ROOT, env=env,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        threading.Thread(target=self._read_stdout, args=(self._proc.stdout, self._responses), daemon=True).start()
        threading.Thread(target=self._read_stderr, args=(self._proc.stderr, self._errors), daemon=True).start()
        self._request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                      "clientInfo": {"name": "video-producer-hermes-plugin", "version": "1.0"}})
        self._notify("notifications/initialized", {})

    def _notify(self, method, params):
        self._proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n")
        self._proc.stdin.flush()

    def _request(self, method, params, timeout=30):
        self._id += 1
        request_id = self._id
        deadline = time.monotonic() + timeout
        try:
            self._proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": request_id,
                                              "method": method, "params": params}) + "\n")
            self._proc.stdin.flush()
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise queue.Empty()
                message = self._responses.get(timeout=remaining)
                if isinstance(message, Exception):
                    raise message
                if not isinstance(message, dict):
                    raise ValueError("MCP response must be an object")
                if "id" not in message and "method" in message:
                    continue  # Notifications do not consume the pending response.
                if message.get("id") != request_id:
                    raise ValueError(f"MCP response id mismatch: {message.get('id')} != {request_id}")
                if "error" in message:
                    raise RuntimeError(f"Tool server error: {message['error']}")
                if "result" not in message:
                    raise ValueError("MCP response lacks a result")
                return message["result"]
        except queue.Empty as exc:
            self.close()
            raise TimeoutError(f"{method} timed out; the operation may have completed. Check state before retrying.") from exc
        except Exception as exc:
            tail = "\n".join(self._errors)[-2000:]
            self.close()
            raise RuntimeError(f"{method} failed: {exc}. Check state before retrying. {tail}") from exc

    def list_tools(self):
        with self._lock:
            self._ensure_started()
            return self._request("tools/list", {}).get("tools", [])

    def call_tool(self, name, arguments):
        with self._lock:
            self._ensure_started()
            result = self._request("tools/call", {"name": name, "arguments": arguments}, timeout=1800)
            text = "\n".join(p.get("text", "") for p in result.get("content", []) if p.get("type") == "text")
            if result.get("isError"):
                raise RuntimeError(text or json.dumps(result))
            return text or json.dumps(result)
