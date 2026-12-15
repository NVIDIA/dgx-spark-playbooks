"""Read-only reviewer setup checks; no downloads, service starts, or configuration writes."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from native_audit import inspect_pe
from media_runtime import probe_version

OLLAMA_MIN_VERSION = "0.34.3"
OLLAMA_DOWNLOAD_URL = "https://ollama.com/download/windows"
OLLAMA_ACTION = (f"Install and start Ollama {OLLAMA_MIN_VERSION} or later for Windows ARM64 "
                 f"from {OLLAMA_DOWNLOAD_URL}, then rerun setup. "
                 "If already installed, open Ollama and check its running version; do not downgrade a newer release.")
WHISPER_DLLS = {"whisper.dll", "ggml.dll", "ggml-base.dll", "ggml-cpu.dll", "ggml-cuda.dll",
                "cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll", "libomp140.aarch64.dll", "parakeet.dll"}


def check(root=ROOT, installed=False, skip_project_python=False):
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    resolve = Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Blackmagic Design/DaVinci Resolve"
    ollama = local / "Programs/Ollama/ollama.exe"
    if not ollama.is_file():
        ollama = Path(shutil.which('ollama.exe') or ollama)
    images = {"Python": Path(sys.executable), "Ollama": ollama,
              "Resolve MCP": resolve / "ResolveMCP.exe"}
    if installed:
        images.update({
            "Project Python": root / ".venv/Scripts/python.exe",
            "FFmpeg": root / "vendor/ffmpeg/ffmpeg.exe",
            "ffprobe": root / "vendor/ffmpeg/ffprobe.exe",
            "Whisper": root / "vendor/whisper-cpp/whisper-cli.exe",
        })
    results = []
    for name, path in {
        "Project Python": root / ".venv/Scripts/python.exe",
    }.items():
        if skip_project_python and not installed:
            continue  # Installer migrates the old environment after base checks pass.
        if not installed and not path.exists():
            continue  # A fresh install will create this environment.
        images[name] = path
        try:
            proc = subprocess.run([str(path), "--version"], capture_output=True, text=True, timeout=15)
            version = (proc.stdout + "\n" + proc.stderr).strip()
            passed = proc.returncode == 0 and bool(re.fullmatch(r"Python 3\.14\.\d+", version))
        except (OSError, subprocess.TimeoutExpired) as exc:
            version, passed = str(exc), False
        results.append({"component": f"{name} version", "passed": passed, "version": version,
                        "action": f"Recreate the environment at {path.parent.parent} using deploy/install.ps1 and native ARM64 Python 3.14 from public Hermes."})
    for name, path in images.items():
        image = inspect_pe(path)
        results.append({"component": name, "passed": image["native"], "image": image,
                        "action": "" if image["native"] else (
                            OLLAMA_ACTION if name == "Ollama" else f"Install or select the native ARM64 {name} build.")})
    results.append({"component": "Python version", "passed": sys.version_info[:2] == (3, 14),
                    "version": sys.version.split()[0], "action": "Use native ARM64 Python 3.14 from public Hermes for this setup path."})
    results.append({"component": "Git", "passed": bool(shutil.which("git")),
                    "action": "Install Git and reopen the terminal."})
    try:
        proc = subprocess.run([str(ollama), "--version"], capture_output=True, text=True, timeout=15)
        version_text = proc.stdout + "\n" + proc.stderr
        # Require the reported running version. A separate newer client warning is not sufficient.
        found = re.search(r"ollama version is (\d+\.\d+\.\d+)(?=\s|$)", version_text)
        version = found.group(1) if found else None
        supported = version is not None and tuple(map(int, version.split("."))) >= tuple(map(int, OLLAMA_MIN_VERSION.split(".")))
        results.append({"component": "Ollama version", "passed": proc.returncode == 0 and supported,
                        "version": version, "minimum": OLLAMA_MIN_VERSION,
                        "action": OLLAMA_ACTION})
    except (OSError, subprocess.TimeoutExpired) as exc:
        results.append({"component": "Ollama version", "passed": False, "error": str(exc),
                        "action": OLLAMA_ACTION})
    # Resolve may be hybrid. Report it separately; do not certify the editor as pure ARM64.
    editor = inspect_pe(resolve / "Resolve.exe")
    results.append({"component": "Resolve editor present", "passed": not bool(editor.get("error")),
                    "action": "Download Resolve Studio 21.1 or later for Windows ARM64 from https://www.blackmagicdesign.com/products/davinciresolve, install it, activate your Studio license, and set External scripting to Local."})
    if installed:
        for name in ('FFmpeg', 'ffprobe'):
            results.append({'component': f'{name} startup', **probe_version(images[name]),
                            'action': 'Repair the FFmpeg bundle from the updated deploy/native-assets.json; architecture alone does not establish a working executable.'})
        model = root / "vendor/whisper-cpp/models/ggml-base.en.bin"
        results.append({"component": "Whisper model", "passed": model.is_file() and model.stat().st_size > 0,
                        "action": "Rerun setup to install the checksum-pinned Whisper model."})
        whisper_dir = root / "vendor/whisper-cpp"
        dlls = {whisper_dir / name for name in WHISPER_DLLS} | set(whisper_dir.glob("*.dll"))
        for path in sorted(dlls):
            image = inspect_pe(path)
            results.append({"component": f"Whisper DLL {path.name}", "passed": image["native"], "image": image,
                            "action": "Reinstall the public Whisper ARM64 runtime if this check fails."})
    return {"passed": all(row["passed"] for row in results),
            "phase": "installed" if installed else "prerequisites", "checks": results,
            "resolve_editor": editor,
            "limitations": ["Static prerequisite checks do not validate licensing, model readiness, or live workflows.",
                            "Resolve hybrid code and loaded modules require separate runtime validation.",
                            "Version strings do not establish binary provenance; install from approved release sources."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--installed", action="store_true")
    parser.add_argument("--skip-project-python", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = check(installed=args.installed, skip_project_python=args.skip_project_python)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for row in report["checks"]:
        print(f"{'OK' if row['passed'] else 'BLOCKED'}: {row['component']}" +
              (f" - {row['action']}" if not row["passed"] else ""))
    print("Resolve editor architecture: " + report["resolve_editor"].get("architecture", "unknown"))
    print("Live Resolve, model, and workflow validation is still required.")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
