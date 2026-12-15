"""Exercise subprocess contracts and timestamp compatibility without loading models."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import transcribe as tx


@pytest.fixture
def whisper(tmp_path, monkeypatch):
    exe, model = tmp_path / "whisper-cli.exe", tmp_path / "base.bin"
    exe.touch()
    model.touch()
    monkeypatch.setattr(tx, "WHISPER_CPP_CLI", str(exe))
    monkeypatch.setattr(tx, "WHISPER_CPP_DIR", str(tmp_path))
    monkeypatch.setattr(tx, "WHISPER_CPP_MODEL", str(model))
    monkeypatch.delenv("VP_WHISPERCPP_MODEL", raising=False)
    monkeypatch.delenv("VP_CUDA_DIR", raising=False)
    monkeypatch.setenv("VP_TRANSCRIBE_BACKEND", "whispercpp")
    return tmp_path


def test_explicit_missing_backend_fails(whisper):
    Path(tx.WHISPER_CPP_MODEL).unlink()
    with pytest.raises(RuntimeError, match="missing"):
        tx.transcribe("input.mp4")


def test_auto_and_explicit_cpu_selection(whisper, monkeypatch):
    monkeypatch.setenv("VP_TRANSCRIBE_BACKEND", "auto")
    assert tx._backend() == "whispercpp"
    Path(tx.WHISPER_CPP_MODEL).unlink()
    assert tx._backend() == "transformers"
    monkeypatch.setenv("VP_TRANSCRIBE_BACKEND", "invalid")
    with pytest.raises(ValueError):
        tx._backend()


def test_prep_segment_contract_and_cleanup(whisper, monkeypatch):
    outputs = []
    def run(command, **kwargs):
        if command[0] == "ffprobe":
            return SimpleNamespace(returncode=0, stdout="video\naudio\n")
        if command[0] == "ffmpeg":
            Path(command[-1]).write_bytes(b"wav")
        else:
            output = Path(command[command.index("-of") + 1] + ".json")
            outputs.append(output)
            assert kwargs["env"]["PATH"].split(tx.os.pathsep)[0] == tx.WHISPER_CPP_DIR
            output.write_text(json.dumps({"transcription": [
                {"text": " Hello world.", "offsets": {"from": 1250, "to": 2500}}
            ]}))
        return SimpleNamespace(returncode=0, stderr="")
    monkeypatch.setattr(tx.subprocess, "run", run)
    segments, info = tx.transcribe("input with spaces.mp4")
    assert segments == [{"start_s": 1.25, "end_s": 2.5, "text": "Hello world."}]
    assert info["engine"] == "whisper.cpp"
    assert all(not p.parent.exists() for p in outputs)


@pytest.mark.parametrize("payload", [{}, {"transcription": "bad"},
    {"transcription": [{"text": "x", "offsets": {"from": -1, "to": 1}}]},
    {"transcription": [{"text": "x", "offsets": {"from": 10, "to": 1}}]},
    {"transcription": [{"text": "x", "offsets": {"from": "0", "to": 1}}]},
])
def test_bad_json_contract_rejected(whisper, monkeypatch, payload):
    monkeypatch.setattr(tx, "_whispercpp_run", lambda *a, **kw: json.dumps(payload))
    with pytest.raises(ValueError):
        tx._whispercpp_segments("input.wav", tx.WHISPER_CPP_MODEL)


def test_silence_and_word_contract(whisper, monkeypatch):
    monkeypatch.setattr(tx, "_whispercpp_run", lambda *a, **kw: '{"transcription": []}')
    assert tx._whispercpp_words("input.wav") == []
    monkeypatch.setattr(tx, "_whispercpp_run", lambda *a, **kw: json.dumps({"transcription": [
        {"text": " word", "offsets": {"from": 100, "to": 300}}]}))
    assert tx._whispercpp_words("input.wav") == [{"word": "word", "start": 0.1, "end": 0.3}]


@pytest.mark.parametrize("mode", ["exit", "missing", "timeout"])
def test_subprocess_failure_is_not_empty_transcript(whisper, monkeypatch, mode):
    def run(*args, **kwargs):
        if mode == "timeout":
            raise subprocess.TimeoutExpired("whisper", 1)
        return SimpleNamespace(returncode=5 if mode == "exit" else 0, stderr="DLL failure")
    monkeypatch.setattr(tx.subprocess, "run", run)
    with pytest.raises((RuntimeError, subprocess.TimeoutExpired)):
        tx._whispercpp_transcribe("input.wav")


def test_audio_extraction_failure_stops_transcription(whisper, monkeypatch):
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, "ffmpeg")
    monkeypatch.setattr(tx.subprocess, "run", fail)
    with pytest.raises(subprocess.CalledProcessError):
        tx.transcribe("missing.mp4")


def test_model_request_is_not_silently_changed(whisper):
    assert tx._model_path("small").endswith("ggml-small.en.bin")
    with pytest.raises(RuntimeError):
        tx.transcribe("input.mp4", model_size="small")


def test_video_only_clip_skips_before_backend_selection(whisper, monkeypatch):
    Path(tx.WHISPER_CPP_MODEL).unlink()
    calls = []
    def probe(command, **kwargs):
        calls.append(command[0])
        assert command[0] == "ffprobe"
        return SimpleNamespace(returncode=0, stdout="video\n")
    monkeypatch.setattr(tx.subprocess, "run", probe)
    segments, info = tx.transcribe("silent.mp4")
    assert segments == [] and info["no_audio"] is True
    assert info["engine"] is None and calls == ["ffprobe"]


@pytest.mark.parametrize("failure", ["exit", "missing", "timeout"])
def test_failed_audio_probe_does_not_claim_silent_clip(monkeypatch, failure):
    def probe(*args, **kwargs):
        if failure == "missing":
            raise FileNotFoundError("ffprobe")
        if failure == "timeout":
            raise subprocess.TimeoutExpired("ffprobe", 30)
        return SimpleNamespace(returncode=1, stdout="")
    monkeypatch.setattr(tx.subprocess, "run", probe)
    assert tx.has_audio_stream("broken.mp4") is True
