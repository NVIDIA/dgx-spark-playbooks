"""Batch-wide source preservation through actual cutting entry points."""
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import batch_cut


MODES = [
    {"precise": True},
    {"stamp": True},
    {"mode": "time"},
    {"mode": "scene"},
    {"mode": "frames", "value": 60},
    {"mode": "size", "value": 1},
]


def protect_later_source(tmp_path, alias, *, stamp=False, ordinal="001"):
    source = tmp_path / "a.mp4"
    source.write_bytes(b"first source")
    out_root = tmp_path / "out"
    out_dir = out_root / "a"
    if alias == "junction":
        real = tmp_path / "originals"
        real.mkdir()
        out_root.mkdir()
        subprocess.run(["cmd", "/c", "mklink", "/J", str(out_dir), str(real)],
                       check=True, capture_output=True)
    else:
        out_dir.mkdir(parents=True)
    label = "00-00-00" if stamp else ordinal
    destination = out_dir / f"a_{label}.mp4"
    if alias == "hardlink":
        protected = tmp_path / "later.mp4"
        protected.write_bytes(b"later protected source")
        os.link(protected, destination)
    elif alias == "junction":
        protected = real / destination.name
        protected.write_bytes(b"later protected source")
    else:
        destination.write_bytes(b"later protected source")
        protected = destination
    spelling = str(protected)
    if alias == "case":
        spelling = spelling.swapcase()
    elif alias == "extended":
        spelling = "\\\\?\\" + spelling
    return source, spelling, protected, out_root


def read_only_processes(monkeypatch):
    writes = []
    mkdirs = []
    original_makedirs = os.makedirs
    def makedirs(*args, **kwargs):
        mkdirs.append(os.fspath(args[0]))
        return original_makedirs(*args, **kwargs)
    def run(command, **kwargs):
        if command[0] == "ffprobe":
            entries = command[command.index("-show_entries") + 1]
            output = "30/1" if "r_frame_rate" in entries else "8000000" if "bit_rate" in entries else "5"
            return SimpleNamespace(returncode=0, stdout=output, stderr="")
        writes.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(batch_cut.shutil, "which", lambda name: name)
    monkeypatch.setattr(batch_cut.subprocess, "run", run)
    monkeypatch.setattr(batch_cut.os, "makedirs", makedirs)
    monkeypatch.setattr(batch_cut, "scene_spans", lambda *a, **k: [(0, 2), (2, 5)])
    return writes, mkdirs


@pytest.mark.parametrize("options", MODES, ids=["precise", "stamp", "muxer-time", "muxer-scene", "muxer-frames", "muxer-size"])
@pytest.mark.parametrize("alias", ["path", "case", "extended", "hardlink", "junction"])
def test_batch_rejects_output_alias_of_later_source_before_any_write(monkeypatch, tmp_path, options, alias):
    first, later_arg, protected, out_root = protect_later_source(tmp_path, alias, stamp=options.get("stamp", False))
    writes, mkdirs = read_only_processes(monkeypatch)
    result = batch_cut.batch(paths=[str(first), later_arg], out_root=str(out_root), **options)
    assert writes == [], "batch must validate every protected source before encoding its first output"
    assert mkdirs == [], "read-only preflight must precede output directory creation"
    assert len(result) == 2 and all("source" in r.get("error", "") for r in result)
    assert protected.read_bytes() == b"later protected source"
    assert first.read_bytes() == b"first source"


def test_stream_muxer_protects_existing_numbered_alias_beyond_duration_estimate(monkeypatch, tmp_path):
    first, later_arg, protected, out_root = protect_later_source(tmp_path, "hardlink", ordinal="1001")
    writes, mkdirs = read_only_processes(monkeypatch)
    result = batch_cut.batch(paths=[str(first), later_arg], value=60, out_root=str(out_root))
    assert writes == [] and mkdirs == []
    assert all("source" in r.get("error", "") for r in result)
    assert protected.read_bytes() == b"later protected source"


@pytest.mark.parametrize("options", MODES, ids=["precise", "stamp", "muxer-time", "muxer-scene", "muxer-frames", "muxer-size"])
def test_single_cut_checks_its_own_alias_before_directory_creation(monkeypatch, tmp_path, options):
    first, _, _, out_root = protect_later_source(tmp_path, "path", stamp=options.get("stamp", False))
    output = out_root / "a" / ("a_00-00-00.mp4" if options.get("stamp") else "a_001.mp4")
    output.unlink()
    os.link(first, output)
    writes, mkdirs = read_only_processes(monkeypatch)
    with pytest.raises(ValueError, match="source"):
        batch_cut.cut_one(str(first), out_root=str(out_root), **options)
    assert writes == [] and mkdirs == []
    assert first.read_bytes() == b"first source"


def test_edit_recipe_apply_remains_callable_as_fresh_package_import():
    code = """
import json
from unittest.mock import patch
from tools.edit_recipe import apply_ffmpeg
with patch('shutil.which', return_value='ffmpeg'):
    try:
        apply_ffmpeg({}, 'source.mp4', 'different.mp4')
    except ValueError as exc:
        print(json.dumps({'validation': str(exc)}))
"""
    result = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == {"validation": "recipe has no clips"}


@pytest.mark.parametrize("options", MODES, ids=["precise", "stamp", "muxer-time", "muxer-scene", "muxer-frames", "muxer-size"])
def test_safe_batch_retains_result_shape_and_progress(monkeypatch, tmp_path, options):
    source = tmp_path / "a.mp4"
    source.write_bytes(b"protected")
    out_root = tmp_path / "out"
    writes, _ = read_only_processes(monkeypatch)
    read_or_record = batch_cut.subprocess.run
    def render(command, **kwargs):
        if command[0] == "ffmpeg":
            destination = command[-1]
            if "%03d" in destination:
                destination = destination % 1
            Path(destination).write_bytes(b"rendered")
        return read_or_record(command, **kwargs)
    monkeypatch.setattr(batch_cut.subprocess, "run", render)
    progress = []
    result = batch_cut.batch(paths=[str(source)], out_root=str(out_root),
                             progress=lambda *args: progress.append(args), **options)
    expected_name = "a_00-00-00.mp4" if options.get("stamp") else "a_001.mp4"
    expected_files = [expected_name]
    if options.get("precise"):
        assert len(writes) == 1
    assert result == [{"video": "a", "mode": options.get("mode", "time"), "segments": 1,
                       "out_dir": str(out_root / "a"), "files": expected_files}]
    assert progress == [(0, 1, "a.mp4"), (1, 1, "done")]
    assert source.read_bytes() == b"protected"
