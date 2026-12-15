"""
connect.py — Resolve scripting bridge connection test (Gate G3).

Run with DaVinci Resolve OPEN:  python resolve_bridge/connect.py
Proves arm64 Python can drive the running Resolve over fusionscript IPC.

Bridge rules (see best-practices / plan §2):
  - Windows-native ONLY (fusionscript.dll). Never runs in WSL2.
  - Every bridge call is timeout-guarded: fusionscript IPC can hang and
    deadlock the agent. We wrap GetResolve() in a watchdog thread.
"""
from __future__ import annotations
import os
import sys
import importlib
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FTimeout


def _ensure_on_path() -> None:
    """Add Resolve's scripting Modules dir so `DaVinciResolveScript` imports."""
    api = os.environ.get("RESOLVE_SCRIPT_API")
    if not api:
        # Windows default location
        api = r"C:\ProgramData\Blackmagic Design\DaVinci Resolve\Support\Developer\Scripting"
        os.environ.setdefault("RESOLVE_SCRIPT_API", api)
    os.environ.setdefault(
        "RESOLVE_SCRIPT_LIB",
        r"C:\Program Files\Blackmagic Design\DaVinci Resolve\fusionscript.dll",
    )
    modules = os.path.join(api, "Modules")
    if modules not in sys.path:
        sys.path.append(modules)


# The pure-Python Resolve API (Blackmagic `DaVinciResolve` package, vendored in vendor/dvr_api).
# It reimplements the fusionscript protocol over the FuScript broker SOCKET, so there is NO native
# module to load and it runs on ARM64 Python directly - which is what finally retires the x64 shim
# (ADR-044). Kept in vendor/ (git-ignored) like the whisper.cpp build and Resolve itself: it is an
# internal Blackmagic package, not ours to redistribute in a public repo.
NATIVE_API_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "vendor", "dvr_api")


def native_api_available() -> bool:
    """True if the pure-Python DaVinciResolve package is present (no connection attempted)."""
    return os.path.isdir(os.path.join(NATIVE_API_DIR, "DaVinciResolve"))


def get_resolve_native(app: str = "Resolve"):
    """Connect via the pure-Python API. Returns the app object, or None if unavailable/not connected."""
    if not native_api_available():
        return None
    if NATIVE_API_DIR not in sys.path:
        sys.path.insert(0, NATIVE_API_DIR)
    try:
        dvr = importlib.import_module("DaVinciResolve")
        return dvr.scriptapp(app)
    except Exception:
        return None


def get_resolve(timeout_s: float = 10.0):
    """Return the Resolve app object, or raise with a clear message. Timeout-guarded.

    Prefers the pure-Python API (works on ARM64, no shim); falls back to the native
    `DaVinciResolveScript` module (x64 only) so nothing that worked before stops working."""
    r = get_resolve_native()
    if r is not None:
        return r
    _ensure_on_path()
    try:
        dvr = importlib.import_module("DaVinciResolveScript")
    except ModuleNotFoundError as e:
        raise SystemExit(
            "Could not import DaVinciResolveScript.\n"
            "  - Is Resolve Studio installed?\n"
            "  - Are RESOLVE_SCRIPT_API / RESOLVE_SCRIPT_LIB set? (see .env / checklist)\n"
            f"  ({e})"
        )
    except ImportError as e:
        msg = str(e)
        if "not a valid Win32 application" in msg or "DLL load failed" in msg:
            raise SystemExit(
                "fusionscript.dll failed to load: ARCHITECTURE MISMATCH.\n"
                "  This Python is ARM64, but the installed DaVinci Resolve is x64 (Prism emulation).\n"
                "  An env var CANNOT fix this - it's a CPU-architecture mismatch, not a path issue.\n"
                "  FIX: install the native 'DaVinci Resolve for Windows (ARM)' build from Blackmagic\n"
                "       (also enables GPU/CUDA). Reopen Resolve (External scripting = Local), then re-run.\n"
                f"  ({e})"
            )
        raise

    def _connect():
        return dvr.scriptapp("Resolve")

    with ThreadPoolExecutor(max_workers=1) as ex:
        try:
            resolve = ex.submit(_connect).result(timeout=timeout_s)
        except FTimeout:
            raise SystemExit("Resolve IPC timed out — is Resolve open and responsive?")
    if resolve is None:
        raise SystemExit("scriptapp('Resolve') returned None — open Resolve, then retry.")
    return resolve


def main() -> int:
    resolve = get_resolve()
    pm = resolve.GetProjectManager()
    project = pm.GetCurrentProject()
    print("[OK] Connected to DaVinci Resolve")
    print("     Product     :", resolve.GetProductName(), resolve.GetVersionString())
    if project:
        tl = project.GetCurrentTimeline()
        print("     Project     :", project.GetName())
        if tl:
            print("     Timeline    :", tl.GetName())
            print("     Timeline fps:", tl.GetSetting("timelineFrameRate"))
        else:
            print("     (no timeline open)")
    else:
        print("     (no project open)")
    print("\nGate G3: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
