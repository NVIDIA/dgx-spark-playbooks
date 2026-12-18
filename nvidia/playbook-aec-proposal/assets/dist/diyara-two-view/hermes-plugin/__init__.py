"""Register the attended Station commands in the aec-lite Hermes profile."""
import ctypes
from ctypes import wintypes
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HEALTH = "Initiate Health"
WORKFLOW = "run AEC RFP workflow"
CLEAN = "clean slate"
READY = f'Study the schematic and then input “{WORKFLOW}” here when you are ready.'


def seed_history(path):
    # Hermes classic uses prompt_toolkit FileHistory. Append a complete record in
    # one write and leave existing user entries and their order untouched.
    path = Path(path)
    with path.open("a+b") as stream:
        stream.seek(0)
        records = stream.read().decode("utf-8", errors="replace").splitlines()
        entries = set()
        lines = []
        for line in [*records, ""]:
            if line.startswith("+"):
                lines.append(line[1:])
            elif lines:
                entries.add("\n".join(lines))
                lines = []
        stamp = datetime.now().isoformat(sep=" ")
        additions = "".join(f"\n# {stamp}\n+{phrase}\n" for phrase in (HEALTH, WORKFLOW, CLEAN) if phrase not in entries)
        if additions:
            stream.write(additions.encode("utf-8"))


def arguments(parser):
    parser.description = "Present the Diyara Towers RFP on this Station."
    parser.add_argument("--rehearse",action="store_true",help="Run Health and one live workflow, then return to the presenter prompt.")
    parser.add_argument("--refresh-chat", action="store_true",
                        help="Reload the AEC chat commands in the gateway serving this profile and exit.")


def presenter_command():
    settings = json.loads(Path(__file__).with_name("station.json").read_text(encoding="utf-8-sig"))
    # The packaged Hermes shim can run base Python with a managed venv overlaid.
    # Launch that venv's interpreter so prompt_toolkit, its metadata and httpx travel together.
    terminal = importlib.util.find_spec("prompt_toolkit")
    if terminal is None or not terminal.origin:
        raise RuntimeError("The installed Hermes terminal is missing prompt_toolkit.")
    library = Path(terminal.origin).parent.parent
    environment = library.parent.parent
    candidate = environment / "Scripts" / "python.exe"
    python = candidate if (environment / "pyvenv.cfg").is_file() and candidate.is_file() else sys.executable
    command = [str(python), "-E", "-s", "-B", "-u", settings["presenter"], "--inputs", settings["inputs"]]
    for name in ("freecad", "blender"):
        if settings.get(name):
            command.extend(["--" + name, settings[name]])
    return command


def present(args):
    if args.refresh_chat:
        # Opening a classic chat or re-enabling an enabled plugin can keep the old
        # gateway callbacks alive. Use Hermes' own profile-aware control operation.
        try:
            from hermes_cli.plugins_activation import reload_running_gateway
        except ImportError:
            result = None
        else:
            result = reload_running_gateway()
        if result and result.get("reloaded"):
            print("The Hermes gateway serving this profile reloaded its plugins.")
        else:
            detail = result.get("error") if result else None
            print("Live gateway reload was not confirmed" + (f": {detail}." if detail else "."))
            print("Use hermes -p aec-lite aec-present for the attended demo.")
        return
    command=presenter_command()
    if args.rehearse:command.append("--rehearse")
    raise SystemExit(subprocess.call(command))


def process_alive(pid):
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle:
        return False
    try:
        return kernel.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT
    finally:
        kernel.CloseHandle(handle)


def route(root, owner, phrase):
    active = root / "active.json"
    if active.is_file():
        record = json.loads(active.read_text(encoding="utf-8"))
        channel = root / record["channel"]
        state_file = channel / "state.json"
        state = json.loads(state_file.read_text(encoding="utf-8")) if state_file.exists() else {"phase": "starting"}
        phase = state["phase"]
        if phase not in ("failed", "closed", "clean") and process_alive(record["pid"]):
            if record["owner"] != owner:
                return "The Station presenter is active in another Hermes chat. Continue in the chat where you started Health."
            if phase == "complete":
                if phrase == HEALTH:
                    if (channel/"clean.request").exists():return "Clean slate is already queued."
                    (channel/"next.request").touch(exist_ok=True)
                    return "Starting Health for a new presentation."
                if phrase != CLEAN:
                    return "This presentation is complete. Type clean slate to reset the workspace."
                if (channel/"next.request").exists():return "Health is already queued."
                try:
                    (channel/"clean.request").touch(exist_ok=False)
                except FileExistsError:
                    return "Clean slate is already queued."
                return "Clean slate requested. The presenter keeps the issued proposal files."
            if phase == "resetting":return "Clean slate is in progress. Wait for the ready message."
            if phase == "preparing_replay":return "The presenter is preparing the next run."
            if phrase == CLEAN:
                return "The workspace is already reset. Type run AEC RFP workflow." if phase=="replay_ready" else "Clean slate is available after the workflow completes."
            if phase in ("ready","replay_ready"):
                if phrase == HEALTH:
                    return READY if phase=="ready" else "The workspace is reset. Type run AEC RFP workflow."
                try:
                    (channel / "run.request").touch(exist_ok=False)
                except FileExistsError:
                    return "The workflow request is already queued."
                return "Workflow requested. The AEC presenter window shows live progress through the final proposal."
            return ("The AEC workflow is running. Follow the presenter window for progress."
                    if phase == "running" else "Health is starting. Wait for the schematic prompt in the presenter window.")
        if phrase == WORKFLOW and record["owner"] == owner:
            if phase == "complete":
                return "This presentation is complete. Type Initiate Health to start a new one."
            if phase == "failed":
                return "The presenter stopped. " + str(state.get("detail", "")) + " Type Initiate Health to retry."
    if phrase == CLEAN:
        return "Use clean slate in the presenter that owns the completed workflow."
    if phrase == WORKFLOW:
        return "Type Initiate Health in this Hermes chat first. Wait for the schematic prompt, then type run AEC RFP workflow."
    channel = Path(tempfile.mkdtemp(prefix="session-", dir=root))
    proc = subprocess.Popen(presenter_command() + ["--chat-channel", str(channel)],
                            creationflags=subprocess.CREATE_NEW_CONSOLE)
    temp = active.with_suffix(".tmp")
    temp.write_text(json.dumps({"owner": owner, "channel": channel.name, "pid": proc.pid}), encoding="utf-8")
    temp.replace(active)
    return "Starting Health. Follow the AEC presenter window for live updates. When it shows the schematic prompt, enter run AEC RFP workflow in this chat."


def on_prompt(user_message=None, platform=None, session_id=None, parent_session_id=None, **kwargs):
    if not isinstance(user_message, str) or parent_session_id or str(platform).lower() not in ("cli", "tui"):
        return None
    normalized = " ".join(user_message.casefold().split())
    phrase = {HEALTH.casefold(): HEALTH, WORKFLOW.casefold(): WORKFLOW, CLEAN.casefold(): CLEAN}.get(normalized)
    if not phrase:
        return None
    if not session_id:
        return {"action": "block", "message": "Open a local aec-lite Hermes chat for the Station presentation."}
    try:
        import msvcrt
        root = Path(os.environ["LOCALAPPDATA"]) / "AecLite" / "presenter-chat"
        root.mkdir(parents=True, exist_ok=True)
        owner = hashlib.sha256(str(session_id).encode()).hexdigest()
        with (root / "dispatch.lock").open("a+b") as lock:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                message = "Hermes is processing another presenter command. Try again in a moment."
            else:
                message = route(root, owner, phrase)
    except Exception as exc:
        message = f"The AEC presenter could not handle this command. {exc}"
    return {"action": "block", "message": message}


def register(ctx):
    ctx.register_cli_command("aec-present", "Open the AEC Station presentation", arguments, present)
    ctx.register_hook("pre_llm_call", on_prompt)


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--seed-history":
    seed_history(sys.argv[2])
