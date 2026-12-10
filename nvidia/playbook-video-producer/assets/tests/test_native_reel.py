"""The found-moment workflow must use the selected source and MCP operation."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "surfaces"))
sys.path.insert(0, str(ROOT / "resolve_bridge"))


def test_visual_search_preserves_resolve_failure(monkeypatch):
    import agent_core
    import scope
    import progress
    import segment_finder
    import resolve_highlights
    monkeypatch.setattr(agent_core, "LAST_EDIT", {})
    monkeypatch.setattr(agent_core, "_remember_found", lambda *a, **k: None)
    monkeypatch.setattr(scope, "resolve_target", lambda **k: {
        "ok": True, "name": "demo.mp4", "stem": "demo", "path": "demo.mp4"})
    monkeypatch.setattr(progress, "job", lambda *a, **k: nullcontext(
        SimpleNamespace(update=lambda **kw: None)))
    monkeypatch.setattr(segment_finder, "find_object_spans", lambda *a, **k: {"spans": [(1, 3)]})
    monkeypatch.setattr(resolve_highlights, "spans_to_timeline", lambda *a, **k: {
        "error": "Resolve MCP connection unavailable"})
    result = agent_core._find_all_to_timeline("robot", refine=False, clip="demo.mp4")
    assert "Found 1 segments" in result
    assert "didn't build the timeline" in result
    assert "Resolve MCP connection unavailable" in result


def test_found_reel_uses_native_bridge_and_search_source(monkeypatch):
    import agent_core
    import scope
    import progress
    import resolve_highlights
    monkeypatch.setattr(agent_core, "LAST_FOUND_LIST", [12.3, 48.1, 93.0])
    monkeypatch.setattr(agent_core, "LAST_FOUND_CLIP", "User footage.mp4")
    calls = []
    def target(**kwargs):
        assert kwargs["explicit"] == "User footage.mp4"
        return {"ok": True, "name": "User footage.mp4"}
    def build(spans, **kwargs):
        calls.append((spans, kwargs))
        return {"clips": 3, "timeline": kwargs["name"], "reframed": False}
    def forbidden(*args, **kwargs):
        raise AssertionError("must not launch the x64 shim")
    monkeypatch.setattr(scope, "resolve_target", target)
    monkeypatch.setattr(progress, "job", lambda *a, **k: nullcontext())
    monkeypatch.setattr(resolve_highlights, "spans_to_timeline", build)
    monkeypatch.setattr(agent_core.subprocess, "run", forbidden)
    result = agent_core._make_reel_from_found(timeline_name="Test reel")
    assert "3 found moments" in result
    assert calls[0][0] == [(12.3, 20.3), (48.1, 56.1), (93.0, 101.0)]
    assert calls[0][1]["clip_name"] == "User footage.mp4"
    assert calls[0][1]["reframe"] is False


def test_background_prep_cannot_inherit_mcp_stdin(tmp_path, monkeypatch):
    import agent_core
    import subprocess
    monkeypatch.setattr(agent_core, "ROOT", str(tmp_path))
    launches = []
    monkeypatch.setattr(agent_core.subprocess, "Popen", lambda args, **kw: launches.append((args, kw)))
    agent_core._prep_media(source=r"C:\video\demo.mp4")
    assert launches[0][1]["stdin"] == subprocess.DEVNULL
    assert launches[0][1]["stdout"].closed


def test_mcp_tool_progress_cannot_corrupt_protocol(monkeypatch, capsys):
    import mcp_server
    def noisy():
        print("render progress")
        return "Complete"
    monkeypatch.setitem(mcp_server.agent_core.DISPATCH, "test_progress", noisy)
    assert mcp_server._call_tool("test_progress", {}) == "Complete"
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "render progress" in captured.err
