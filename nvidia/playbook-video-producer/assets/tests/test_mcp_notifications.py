"""A vendor progress notification must not consume a JSON-RPC response."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "resolve_bridge"))
from mcp_client import MCPError, ResolveMCP


def client(messages):
    instance = object.__new__(ResolveMCP)
    instance._id = 0
    instance._send = lambda message: None
    responses = iter(messages)
    instance._read = lambda timeout: next(responses)
    instance.close = lambda: None
    return instance


def test_progress_then_response():
    instance = client([{"method": "notifications/message", "params": {}},
                       {"id": 1, "result": {"ready": True}}])
    assert instance._call("tools/call")["result"] == {"ready": True}


def test_wrong_id_fails():
    with pytest.raises(MCPError, match="response id"):
        client([{"id": 99, "result": {}}])._call("tools/call")
