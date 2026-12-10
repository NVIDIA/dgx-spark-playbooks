"""
transcribe.py - local Whisper -> timed segments, text, and word timestamps.

Prefers the public ARM64 whisper.cpp CLI, with native CPU Transformers available
when selected or when auto mode cannot find the requested CLI/model. An installed
CLI that fails never becomes an empty successful transcript or a silent CPU retry.

  python tools/transcribe.py <video> [--model small]
"""
from __future__ import annotations
import os
import sys
import subprocess
import json
import math
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

_PIPE = {}


def _get_pipe(model_size="base"):
    if model_size not in _PIPE:
        from transformers import pipeline
        _PIPE[model_size] = pipeline("automatic-speech-recognition",
                                     model=f"openai/whisper-{model_size}", device="cpu")
    return _PIPE[model_size]


def _extract_wav(video_path, out_wav):
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-i", video_path,
                    "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", "-y", out_wav],
                   check=True, capture_output=True, timeout=1800)


def has_audio_stream(video_path):
    """True if `video_path` has at least one audio stream. Checked up front so a silent/video-only
    clip gets a clean 'skipped, no audio' before backend selection or extraction."""
    try:
        result = subprocess.run(["ffprobe", "-hide_banner", "-loglevel", "error", "-show_entries",
                              "stream=codec_type", "-of", "csv=p=0", video_path],
                             capture_output=True, text=True, check=False, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return True    # ffprobe missing - don't block prep on a diagnostic step, let transcribe() try
    return result.returncode != 0 or "audio" in result.stdout.splitlines()


def transcribe(video_path, model_size="base", language="en"):
    """Return (segments, info). segments = [{start_s, end_s, text}, ...]."""
    if not has_audio_stream(video_path):
        return [], {"language": language, "model": model_size, "engine": None, "chunks": 0, "no_audio": True}
    model = _model_path(model_size, language)
    engine = _backend(model)
    with tempfile.TemporaryDirectory(prefix="vp-transcribe-") as temporary:
        wav = os.path.join(temporary, "audio.wav")
        _extract_wav(os.path.abspath(video_path), wav)
        if engine == "whispercpp":
            segments = _whispercpp_segments(wav, model, language)
            return segments, {"language": language, "model": os.path.basename(model),
                              "chunks": len(segments), "engine": "whisper.cpp"}
        out = _get_pipe(model_size)(wav, return_timestamps=True, chunk_length_s=30,
                    generate_kwargs={"language": language} if language else None)
    segs = []
    for c in out.get("chunks", []):
        ts = c.get("timestamp") or (None, None)
        text = (c.get("text") or "").strip()
        if text:
            segs.append({"start_s": round(ts[0] or 0.0, 2), "end_s": round(ts[1] or ts[0] or 0.0, 2),
                         "text": text})
    return segs, {"language": language, "model": model_size, "chunks": len(segs), "engine": "transformers"}


def _mean_volume_db(wav):
    """RMS loudness (dBFS) read straight from the 16k mono wav - no extra ffmpeg pass. Very low
    (< ~-45 dB) = effectively silence."""
    import wave
    import math
    import numpy as np
    try:
        with wave.open(wav, "rb") as w:
            raw = w.readframes(w.getnframes())
        a = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        if a.size == 0:
            return -99.0
        rms = float(np.sqrt(np.mean(a * a))) + 1e-9
        return 20.0 * math.log10(rms / 32768.0)
    except Exception:
        return -99.0


def _dehallucinate(text):
    """Whisper loops a single phrase on silence ('Thank you very much' x30). If the text is dominated
    by one repeated phrase, treat it as garbage; otherwise collapse consecutive duplicates."""
    import re as _re
    from collections import Counter
    parts = [p.strip() for p in _re.split(r"(?<=[.!?])\s+", (text or "").strip()) if p.strip()]
    if not parts:
        return (text or "").strip()
    top, n = Counter(parts).most_common(1)[0]
    if n >= 4 and len(set(parts)) <= 2:          # dominated by 1-2 repeated phrases -> hallucination
        return ""
    out = []
    for p in parts:
        if not out or out[-1] != p:
            out.append(p)
    return " ".join(out)


# --- whisper.cpp (vendored, GPU) - the fast path on the Spark's Blackwell GPU (~0.4s vs CPU torch) ---
WHISPER_CPP_DIR = os.path.join(ROOT, "vendor", "whisper-cpp")
WHISPER_CPP_CLI = os.path.join(WHISPER_CPP_DIR, "whisper-cli.exe")
WHISPER_CPP_MODEL = os.environ.get("VP_WHISPERCPP_MODEL") or os.path.join(WHISPER_CPP_DIR, "models", "ggml-base.en.bin")


def _cuda_dir():
    """Legacy runtime directory, used only when explicitly configured."""
    return os.environ.get("VP_CUDA_DIR", "")


def _model_path(model_size="base", language="en"):
    override = os.environ.get("VP_WHISPERCPP_MODEL")
    if override:
        return os.path.abspath(override)
    if model_size == "base" and language == "en":
        return WHISPER_CPP_MODEL
    suffix = ".en" if language == "en" and not model_size.endswith(".en") else ""
    return os.path.join(WHISPER_CPP_DIR, "models", f"ggml-{model_size}{suffix}.bin")


def whispercpp_available(model=None):
    return os.path.isfile(WHISPER_CPP_CLI) and os.path.isfile(model or WHISPER_CPP_MODEL)


def _backend(model=None):
    selected = os.environ.get("VP_TRANSCRIBE_BACKEND", "auto").strip().lower()
    if selected not in ("auto", "whispercpp", "transformers"):
        raise ValueError("VP_TRANSCRIBE_BACKEND must be auto, whispercpp, or transformers")
    available = whispercpp_available(model)
    if selected == "whispercpp" and not available:
        raise RuntimeError(f"whisper.cpp executable/model missing: {WHISPER_CPP_CLI}, {model or WHISPER_CPP_MODEL}")
    return "whispercpp" if selected == "whispercpp" or (selected == "auto" and available) else "transformers"


def _whispercpp_run(wav_path, model, options, extension, timeout=1800):
    env = os.environ.copy()
    # The official release is self-contained. Do not discover Ollama's CUDA installation.
    env["PATH"] = os.pathsep.join(p for p in (WHISPER_CPP_DIR, _cuda_dir(), env.get("PATH", "")) if p)
    with tempfile.TemporaryDirectory(prefix="vp-whisper-") as temporary:
        stem = os.path.join(temporary, "result")
        command = [WHISPER_CPP_CLI, "-m", model, "-f", os.path.abspath(wav_path),
                   *options, "-of", stem]
        completed = subprocess.run(command, cwd=WHISPER_CPP_DIR, env=env, capture_output=True,
                                   text=True, encoding="utf-8", errors="replace", timeout=timeout)
        if completed.returncode:
            raise RuntimeError(f"whisper.cpp failed ({completed.returncode}): {completed.stderr[-2000:]}")
        output = stem + extension
        if not os.path.isfile(output):
            raise RuntimeError(f"whisper.cpp produced no {extension} output: {completed.stderr[-1000:]}")
        with open(output, encoding="utf-8-sig") as source:
            return source.read()


def _whispercpp_segments(wav_path, model, language="en", words=False):
    flags = ["-oj", "-np", "-l", language or "auto"]
    if words:
        flags += ["-ml", "1", "-sow"]
    payload = json.loads(_whispercpp_run(wav_path, model, flags, ".json"))
    if not isinstance(payload, dict) or not isinstance(payload.get("transcription"), list):
        raise ValueError("whisper.cpp JSON lacks a transcription list")
    segments = []
    previous = 0.0
    for entry in payload["transcription"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("text"), str):
            raise ValueError("invalid whisper.cpp transcript entry")
        offsets = entry.get("offsets", {})
        start, end = offsets.get("from"), offsets.get("to")
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
               for v in (start, end)) or start < previous or end < start:
            raise ValueError("invalid/non-monotonic whisper.cpp timestamps")
        previous = start
        text = entry["text"].strip()
        if text:
            segments.append({"start_s": round(start / 1000, 3), "end_s": round(end / 1000, 3), "text": text})
    return segments


def _whispercpp_transcribe(wav_path):
    """GPU transcription via the vendored whisper.cpp. Writes a .txt for reliable capture (the ARM exe's
    stdout is flaky through pipes). Runs on the Blackwell GPU."""
    return _whispercpp_run(wav_path, WHISPER_CPP_MODEL, ["-nt", "-np", "-otxt"], ".txt", 120).strip()


GATE_DB = -45.0                                  # below this RMS dBFS = treated as silence (gate Whisper)


def mic_transcribe(audio_path, model_size="tiny", debug=False):
    """Short-utterance STT for the speak-to-agent mic. Prefers the vendored whisper.cpp (GPU, ~0.4s) when
    present, else transformers Whisper (CPU). Silence-gated + hallucination-guarded either way, so a
    quiet/empty mic returns '' instead of Whisper's repeat loop. debug=True returns a dict with the
    measured level + gate decision (for diagnosing 'the mic isn't picking up audio')."""
    engine = _backend()
    temporary = tempfile.TemporaryDirectory(prefix="vp-mic-")
    tmp = os.path.join(temporary.name, "audio.wav")
    try:
        _extract_wav(os.path.abspath(audio_path), tmp)
        exists = os.path.exists(tmp)
        size = os.path.getsize(tmp) if exists else 0
        level = _mean_volume_db(tmp) if exists else -99.0
        gated = (size < 2000) or (level < GATE_DB)
        if gated:
            text = ""                            # empty / near-silent -> don't let Whisper hallucinate
        elif engine == "whispercpp":
            text = _whispercpp_transcribe(tmp)
        else:
            out = _get_pipe(model_size)(tmp, generate_kwargs={"language": "en", "task": "transcribe"})
            text = (out.get("text") or "").strip()
        text = _dehallucinate(text)
        if debug:
            return {"text": text, "level_db": round(level, 1), "gated": bool(gated), "wav_bytes": size,
                    "engine": "whisper.cpp" if engine == "whispercpp" else "transformers"}
        return text
    finally:
        temporary.cleanup()


# --- word-level timestamps (for filler / dead-air removal) ----------------------------------------
def word_timestamps(video_path, model_size="base"):
    """Return [{word, start, end}] in seconds. Prefers whisper.cpp WORD mode (`-ml 1 -sow -oj`, GPU) - it
    gives distinct, monotonic per-word boundaries (verified). Falls back to the transformers pipeline's
    `return_timestamps='word'` (CPU, rougher - it tends to collapse several words onto one timestamp, so
    it's a last resort). Word text is kept verbatim (incl. leading space/punctuation) for the filler match."""
    model = _model_path(model_size)
    engine = _backend(model)
    with tempfile.TemporaryDirectory(prefix="vp-words-") as temporary:
        tmp = os.path.join(temporary, "audio.wav")
        _extract_wav(os.path.abspath(video_path), tmp)
        if engine == "whispercpp":
            return _whispercpp_words(tmp, model)
        return _transformers_words(tmp, model_size)


def _whispercpp_words(wav_path, model=None):
    """whisper.cpp per-word segments -> [{word, start, end}]. `-ml 1 -sow` splits on every word; the JSON
    `offsets` are milliseconds relative to the wav."""
    return [{"word": s["text"], "start": s["start_s"], "end": s["end_s"]}
            for s in _whispercpp_segments(wav_path, model or WHISPER_CPP_MODEL, words=True)]


def _transformers_words(wav, model_size):
    out = _get_pipe(model_size)(wav, return_timestamps="word", chunk_length_s=30,
                                generate_kwargs={"language": "en"})
    words = []
    for c in out.get("chunks", []):
        t = c.get("timestamp") or (None, None)
        w = (c.get("text") or "").strip()
        if w and t[0] is not None:
            words.append({"word": w, "start": round(t[0], 3), "end": round(t[1] or t[0], 3)})
    return words


if __name__ == "__main__":
    import json
    if len(sys.argv) < 2:
        print("usage: python tools/transcribe.py <video> [--model base|small|tiny] [--words]")
        raise SystemExit(2)
    if "--words" in sys.argv:
        ws = word_timestamps(sys.argv[1])
        print(json.dumps({"words": len(ws), "sample": ws[:30]}, indent=2))
        raise SystemExit(0)
    model = "base"
    if "--model" in sys.argv:
        model = sys.argv[sys.argv.index("--model") + 1]
    segs, info = transcribe(sys.argv[1], model_size=model)
    print(json.dumps({"info": info, "segments": segs[:20]}, indent=2))
