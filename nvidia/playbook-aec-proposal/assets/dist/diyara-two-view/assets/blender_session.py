"""Manage the single visible Blender process for an attended Station run."""
import ctypes
from ctypes import wintypes
import json
import msvcrt
import re
from pathlib import Path
import uuid


def reserve(home):
    stream = (home/"blender-presenter.lock").open("a+b")
    stream.seek(0)
    try:
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        stream.close()
        raise RuntimeError("Another AEC presenter owns the Blender session. Continue in that presenter window.") from exc
    return stream


class ExistingProcess:
    def __init__(self, pid, exe):
        self.pid = pid
        self.exe = exe

    def poll(self):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.QueryFullProcessImageNameW.argtypes = (wintypes.HANDLE,wintypes.DWORD,wintypes.LPWSTR,ctypes.POINTER(wintypes.DWORD))
        kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel.OpenProcess(0x101000, False, self.pid)
        if not handle:
            return 0
        try:
            path = ctypes.create_unicode_buffer(32768)
            size = wintypes.DWORD(len(path))
            if (kernel.WaitForSingleObject(handle, 0) == 258
                    and kernel.QueryFullProcessImageNameW(handle, 0, path, ctypes.byref(size))
                    and Path(path.value) == self.exe):
                return None
            return 0
        finally:
            kernel.CloseHandle(handle)


def visible_blenders():
    from presentation_desktop import processes
    return processes(["blender"])


def write_json(file, value):
    temp = file.with_suffix(".tmp-" + uuid.uuid4().hex)
    temp.write_text(json.dumps(value), encoding="utf-8")
    temp.replace(file)


def connect(session, rect, spawn, wait, focus):
    if getattr(session, "blender_lease", None) is None:
        session.blender_lease = reserve(session.home)
    state = session.home/"blender-presenter.json"
    info = json.loads(state.read_text(encoding="utf-8")) if state.exists() else {}
    origin = session.run
    process = getattr(session, "blender_process", None)
    if info:
        if not re.fullmatch(r"show-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}", info["origin"]):
            raise ValueError("Invalid Blender presenter run directory")
        origin = session.home/"runs"/info["origin"]
        if process is None:
            process = ExistingProcess(info["pid"], session.blender)
    alive = process is not None and process.poll() is None
    others = [w for w in visible_blenders() if not alive or w["Id"] != process.pid]
    if others:
        titles = ", ".join(w["MainWindowTitle"] or f'Blender PID {w["Id"]}' for w in others)
        raise RuntimeError("Blender is already open: " + titles + ". Save and close the extra window, then retry Initiate Health.")
    if alive and origin != session.run:
        previous = origin/"input-pin.txt"
        current = session.run/"input-pin.txt"
        if current.is_file() and (not previous.is_file() or previous.read_bytes() != current.read_bytes()):
            raise RuntimeError("Blender is showing a different edition. Save any edits, close that Blender window and retry Initiate Health.")
    if not alive:
        origin = session.run
        (origin/"blender-ready.json").unlink(missing_ok=True)
        process = spawn()
        session.blender_process = process
        write_json(state, {"pid":process.pid, "origin":origin.name})
    session.blender_process = process
    ready = session.run/"blender-ready.json"
    if origin != session.run:
        token = uuid.uuid4().hex
        ready = session.run/("blender-attach-" + token + ".json")
        write_json(origin/"blender-next.json", {"run":session.run.name,"request":token})
    result = wait(ready, 120, process)
    if result.get("state") != "ready":
        raise RuntimeError(result.get("detail", "Blender did not accept the run"))
    focus(process.pid, rect)


def clean(home, run, exe, wait):
    state = home/"blender-presenter.json"
    if not state.is_file():
        if visible_blenders():raise RuntimeError("Close the older Blender presentation window before resetting.")
        return
    info=json.loads(state.read_text(encoding="utf-8"))
    if not re.fullmatch(r"show-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}",info["origin"]):raise ValueError("Invalid Blender session")
    process=ExistingProcess(info["pid"],exe)
    if process.poll() is not None:return
    token=uuid.uuid4().hex
    write_json(home/"runs"/info["origin"]/"blender-next.json",
               {"run":run.name,"request":token,"action":"clean"})
    reply=wait(run/("blender-attach-"+token+".json"),30,process)
    if reply.get("state")!="blank":raise RuntimeError(reply.get("detail","Blender did not reset"))
