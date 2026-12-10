"""Unit tests for resolve_op - the one-body-two-transports helper (ADR-041).

Pure: no Resolve, no MCP server. These cover the parts that decide correctness of every port:
argument injection, backend selection, and - most importantly - that a script-side failure becomes an
EXCEPTION rather than being handed back as data. That last one is the bug class that has bitten this
project repeatedly (a crashed script returning "no clips" reads as a valid empty answer).
"""
import os
import sys
import json
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "resolve_bridge"))

import resolve_op  # noqa: E402


def test_args_are_injected_as_valid_python():
    """`args` crosses into the body as a JSON literal - the sandbox gives us no other channel in."""
    out = resolve_op._with_args("result = args", {"ext": [".mp4"], "n": 3, "flag": True, "none": None})
    assert out.startswith("args = ")
    ns = {}
    exec(out.replace("result = args", "result = args"), ns)   # must be executable Python
    assert ns["args"] == {"ext": [".mp4"], "n": 3, "flag": True, "none": None}


def test_args_default_to_empty_dict():
    ns = {}
    exec(resolve_op._with_args("result = args", None), ns)
    assert ns["args"] == {}


def test_backend_detection_order_mcp_then_native_then_shim(monkeypatch):
    """With no env override the backend is DETECTED, not hardcoded, in SHIPPABILITY order:
      mcp    - the vendor server, which ships with Resolve. The default.
      native - the pure-Python API: far faster (~0.3ms vs ~140ms) but a PRIVATE, unreleased package.
      shim   - last resort: subprocess an x64 Python.

    mcp wins over native DESPITE being ~500x slower per call, and that is deliberate: a product whose
    default path depends on something we cannot ship - that a customer or teammate cannot obtain - is
    not a product. `native` stays opt-in via VP_RESOLVE_BACKEND for boxes that have the package.
    Every branch is patched so the result never depends on what the test machine has installed."""
    import connect
    import mcp_client
    monkeypatch.delenv("VP_RESOLVE_BACKEND", raising=False)

    monkeypatch.setattr(connect, "native_api_available", lambda: True)
    monkeypatch.setattr(mcp_client, "available", lambda: True)
    assert resolve_op.backend_name() == "mcp"           # shippable beats fast

    monkeypatch.setattr(mcp_client, "available", lambda: False)
    assert resolve_op.backend_name() == "native"        # no vendor server -> the private API

    monkeypatch.setattr(connect, "native_api_available", lambda: False)
    assert resolve_op.backend_name() == "shim"          # neither -> the x64 shim


def test_env_override_beats_autodetection(monkeypatch):
    """A machine must always be able to pin a backend - that is the escape hatch when detection is
    right about what is installed but wrong about what we want to use."""
    import mcp_client
    monkeypatch.setattr(mcp_client, "available", lambda: True)
    monkeypatch.setenv("VP_RESOLVE_BACKEND", "shim")
    assert resolve_op.backend_name() == "shim"


def test_backend_name_reads_env_and_normalises(monkeypatch):
    monkeypatch.setenv("VP_RESOLVE_BACKEND", "  MCP ")
    assert resolve_op.backend_name() == "mcp"
    assert resolve_op.backend_name("shim") == "shim"          # explicit beats env


def test_mcp_script_error_raises_instead_of_returning_data(monkeypatch):
    """run_script REPORTS script failures as {"error": ...} instead of raising. If that reaches a caller
    as a return value it looks like a valid-but-empty result - exactly how state_via_mcp silently
    reported "nothing selected" while its script was crashing on a sandbox PermissionError."""
    class FakeMCP:
        def run_script(self, *a, **k):
            return {"error": "PermissionError: import not allowed: os"}

        def close(self):
            pass

    with pytest.raises(resolve_op.OpError) as e:
        resolve_op._run_mcp("result = {}", None, 10, False, mcp=FakeMCP())
    assert "import not allowed" in str(e.value)
    assert e.value.backend == "mcp"


def test_mcp_returns_result_payload(monkeypatch):
    class FakeMCP:
        def run_script(self, *a, **k):
            return {"result": {"project": "Tutorial"}}

        def close(self):
            pass

    assert resolve_op._run_mcp("result = {}", None, 10, False, mcp=FakeMCP()) == {"project": "Tutorial"}


def test_op_error_names_the_backend():
    assert "[mcp]" in str(resolve_op.OpError("boom", "mcp"))
    assert resolve_op.OpError("boom", "shim").backend == "shim"


def test_state_body_has_no_imports():
    """The MCP sandbox blocks `import` at EVERY scope, so no body may contain one. Guarding it in a test
    because the failure mode is remote and confusing: PermissionError inside a helper, mid-iteration."""
    import resolve_state
    for line in resolve_state.STATE_BODY.splitlines():
        stripped = line.strip()
        assert not stripped.startswith("import "), f"body imports: {stripped}"
        assert not stripped.startswith("from "), f"body imports: {stripped}"
