"""progress.py - a tiny shared "current job" reporter for long SYNCHRONOUS tools.

prep runs in a detached process and writes its own status; but reframe / highlights / reels run
INSIDE the web request and block it. This lets any such tool report live progress into the SAME
status file the UI already polls (data/index/prep_status.json), so the chat shows the same spinner +
elapsed timer + progress bar, and a heartbeat proves liveness during a slow black-box render.

Usage (exception-safe):
    import progress
    with progress.job("Reframing to all ratios", total=5) as j:
        for i, ratio in enumerate(ratios):
            j.update(done=i, current=ratio, message=f"Reframing to {ratio}")
            ...render...
    # __exit__ writes state=done (or state=error if the block raised)
"""
from __future__ import annotations
import os
import json
import time
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
# Same file the prep bar + /api/prep_status use, so one UI element covers every long job.
STATUS_PATH = os.path.join(ROOT, "data", "index", "prep_status.json")
# Out-of-band control for an IN-PROCESS job (e.g. a library find that blocks the chat turn): the UI's
# Pause/Stop buttons hit /api/job_control which writes these flags; the job loop checks them via j.check().
PAUSE_FLAG = os.path.join(ROOT, "data", "index", "job_pause.flag")
STOP_FLAG = os.path.join(ROOT, "data", "index", "job_stop.flag")


class JobStopped(Exception):
    """Raised inside a job loop when the user hits Stop, so the caller can exit cleanly (and, e.g.,
    still build a partial result from what it found so far)."""


def _clear_control():
    """Drop any stale pause/stop flags so a FRESH job never starts pre-paused or instantly stopped."""
    for f in (PAUSE_FLAG, STOP_FLAG):
        try:
            os.remove(f)
        except OSError:
            pass


def _write(st):
    try:
        os.makedirs(os.path.dirname(STATUS_PATH), exist_ok=True)
        with open(STATUS_PATH, "w", encoding="utf-8") as fh:
            json.dump(st, fh)
    except OSError:
        pass


def seed(label, total=0, message=None):
    """One-shot 'starting' status with NO heartbeat thread - for a tool that then hands off to a
    separate process (e.g. prep, or the x64 Resolve bridge). The child process's own job() takes
    over with a real heartbeat + per-item updates."""
    _write({"state": "starting", "label": label, "total": total, "done_clips": 0, "pct": 0,
            "current": None, "step": None, "started_at": time.time(), "updated_at": time.time(),
            "heartbeat": 0, "message": message or f"{label}..."})


def finalize(state, message, pct=None):
    """Write an authoritative terminal status ('done'/'error') from the PARENT after a child process
    (that was reporting per-item progress) returns - so the bar always ends cleanly even if the child
    died before finalizing. Reads the child's last status and stamps the terminal state onto it."""
    st = {}
    try:
        with open(STATUS_PATH, encoding="utf-8") as fh:
            st = json.load(fh)
    except (OSError, ValueError):
        pass
    st.update({"state": state, "updated_at": time.time(),
               "message": message, "current": None, "step": None})
    st["pct"] = 100 if state == "done" else (pct if pct is not None else st.get("pct", 0))
    _write(st)


class _Job:
    def __init__(self, label, total, message):
        self.st = {"state": "running", "label": label, "total": total, "done_clips": 0,
                   "current": None, "step": None, "pct": 0, "started_at": time.time(),
                   "updated_at": time.time(), "heartbeat": 0, "message": message or f"{label}..."}
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._beats = 0

    def _hb(self):
        while not self._stop.wait(5.0):     # prove liveness every 5s during a slow black-box step
            with self._lock:
                self._beats += 1
                self.st["heartbeat"] = self._beats
                self.st["updated_at"] = time.time()
                _write(self.st)

    def start(self):
        _clear_control()               # a new job is never born paused/stopped by a stale flag
        _write(self.st)
        threading.Thread(target=self._hb, daemon=True).start()
        return self

    def check(self):
        """Call once per loop iteration. Honors STOP (raises JobStopped) and PAUSE (blocks here,
        state='paused', until the user Resumes or Stops). No-op when neither flag is set."""
        if os.path.exists(STOP_FLAG):
            raise JobStopped()
        if os.path.exists(PAUSE_FLAG):
            with self._lock:
                done, tot = self.st.get("done_clips", 0), self.st.get("total", 0)
                self.st.update({"state": "paused",
                                "message": f"Paused at {done}/{tot} - Resume or Stop.",
                                "updated_at": time.time()})
                _write(self.st)
            while os.path.exists(PAUSE_FLAG):
                if os.path.exists(STOP_FLAG):
                    raise JobStopped()
                with self._lock:
                    self.st["updated_at"] = time.time()
                    _write(self.st)
                time.sleep(0.5)
            with self._lock:
                self.st["state"] = "running"
                self.st["updated_at"] = time.time()
                _write(self.st)

    def stopped(self, message=None):
        """Terminal state for a user-requested Stop (distinct from 'done'/'error')."""
        self._stop.set()
        with self._lock:
            self.st.update({"state": "stopped", "current": None, "step": None,
                            "updated_at": time.time(),
                            "message": message or f"{self.st['label']} - stopped."})
            _write(self.st)

    def update(self, done=None, total=None, current=None, step=None, pct=None, message=None):
        with self._lock:
            if total is not None:
                self.st["total"] = total
            if done is not None:
                self.st["done_clips"] = done
            if current is not None:
                self.st["current"] = current
            if step is not None:
                self.st["step"] = step
            if message is not None:
                self.st["message"] = message
            t = self.st.get("total") or 0
            self.st["pct"] = pct if pct is not None else (round(self.st["done_clips"] / t * 100) if t else self.st.get("pct", 0))
            self.st["updated_at"] = time.time()
            _write(self.st)

    def done(self, message=None):
        self._stop.set()
        with self._lock:
            self.st.update({"state": "done", "pct": 100, "current": None, "step": None,
                            "updated_at": time.time(),
                            "message": message or f"{self.st['label']} - complete."})
            _write(self.st)

    def error(self, message):
        self._stop.set()
        with self._lock:
            self.st.update({"state": "error", "updated_at": time.time(), "message": message})
            _write(self.st)

    def __enter__(self):
        return self

    def __exit__(self, et, ev, tb):
        if et is JobStopped:                 # a Stop that the caller didn't handle -> clean stop, swallow it
            if self.st["state"] != "stopped":
                self.stopped()
            return True
        if et:
            self.error(f"{self.st['label']} failed: {str(ev)[:180]}")
        elif self.st["state"] == "running":
            self.done()
        return False


def job(label, total=0, message=None):
    """Start a job (writes running + starts the heartbeat). Use as a context manager."""
    return _Job(label, total, message).start()
