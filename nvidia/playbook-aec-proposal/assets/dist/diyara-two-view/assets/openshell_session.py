"""Talk to the selected Hermes backend through the OpenShell launcher's loopback proxy."""
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time
import uuid

PROFILE = "aec-lite"


def check(hermes, *, start_if_stopped=False):
    result = subprocess.run([str(hermes), "-p", PROFILE, "sandbox", "status"],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
    if result.returncode:
        raise RuntimeError("Hermes could not confirm a running sandbox. Run hermes -p aec-lite sandbox status.")
    status = json.loads(result.stdout)
    if start_if_stopped and status.get("profile")==PROFILE and status.get("state") in ("off","stopped"):
        started=subprocess.run([str(hermes),"-p",PROFILE,"sandbox","on"],capture_output=True,timeout=180)
        if started.returncode:
            raise RuntimeError("Hermes could not start the installed OpenShell sandbox for aec-lite.")
        return check(hermes)
    if status.get("profile") != PROFILE or status.get("state") != "running" or status.get("sandboxed") is not True:
        raise RuntimeError("OpenShell has not confirmed a running sandbox for aec-lite.")
    check_clock(status.get("started_at"))
    return {key:status.get(key) for key in ("profile","state","sandboxed","driver","started_at")}


CLOCK_ACTIONS = ("Check Windows Date & time and sync only if the displayed time is wrong. "
                 "In a separate PowerShell run hermes -p aec-lite sandbox off, then "
                 "hermes -p aec-lite sandbox on. Once the status is running, start or retry the presenter.")
CLOCK_REMEDY = "OpenShell rejected its session token because the Station clock is earlier than its issue time. "+CLOCK_ACTIONS


def check_clock(started):
    if isinstance(started,(int,float)) and started>time.time()+60:
        state_dir=Path(os.environ.get("HERMES_HOME") or Path(os.environ["LOCALAPPDATA"])/"hermes")/"openshell"/PROFILE
        if relay_clock_denial(state_dir/"serve.log"):
            raise RuntimeError(CLOCK_REMEDY)
        raise RuntimeError("Windows time moved backward since this OpenShell launcher started. "+CLOCK_ACTIONS)


def relay_position(path):
    try:
        stat=path.stat()
        return stat.st_ino,stat.st_size
    except OSError:
        return None


def relay_clock_denial(path, previous=None):
    """Match only the known relay denial. Keep log contents and credentials out of run output."""
    try:
        with path.open("rb") as stream:
            stat=os.fstat(stream.fileno())
            start=max(0,stat.st_size-65536)
            if previous and stat.st_ino==previous[0] and stat.st_size>=previous[1]:
                start=max(start,previous[1])
            stream.seek(start)
            lines=stream.read(65536).lower().splitlines()
    except OSError:
        return False
    signature=(b"attachment denied",b"sandbox jwt validation failed",b"session token was issued in the future")
    return any(all(part in line for part in signature) for line in lines)


def ask(prompt, hermes):
    from websocket import create_connection
    check(hermes)
    root = Path(os.environ.get("HERMES_HOME") or Path(os.environ["LOCALAPPDATA"]) / "hermes")
    state_dir = root / "openshell" / PROFILE
    state=json.loads((state_dir/"state.json").read_text(encoding="utf-8"))
    port=state["port"]
    relay=state_dir/"serve.log"
    check_clock(state.get("since"))
    cursor=relay_position(relay)
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Invalid local launcher port")
    token = (state_dir / "token").read_text(encoding="utf-8").strip()
    if not token or not token.isascii() or any(c.isspace() for c in token):
        raise ValueError("Invalid launcher session token")
    # This authenticated native client has no browser origin. websocket-client otherwise
    # invents the outer proxy as an Origin, which differs from the dashboard listener.
    try:
        socket = create_connection(f"ws://127.0.0.1:{port}/api/ws",timeout=30,
                                   header={"X-Hermes-Session-Token":token},
                                   suppress_origin=True,http_no_proxy=["127.0.0.1"],redirect_limit=0)
    except Exception as exc:
        if relay_clock_denial(relay,cursor):raise RuntimeError(CLOCK_REMEDY) from exc
        raise
    methods = {0:"gateway.capabilities", 1:"session.create", 2:"prompt.submit"}
    submitted=False
    def send(request, params):
        nonlocal submitted
        if request==2:submitted=True
        socket.send(json.dumps({"jsonrpc":"2.0","id":request,"method":methods[request],"params":params}))

    def failure(method, error):
        if not isinstance(error, dict):
            error = {"message":error}
        detail = error.get("data") or {}
        parts = [str(error.get("message") or "request declined")]
        if isinstance(detail,dict):
            for key in ("reason","field","detail"):
                if isinstance(detail.get(key),str):
                    parts.append(detail[key])
        message = " ".join(" ".join(parts).split()).replace(token,"[redacted]")
        message = re.sub(r"(?i)(bearer\s+|(?:token|api[_-]?key|password)=)[^\s&]+",r"\1[redacted]",message)
        return RuntimeError(f"Hermes {method} ({error.get('code','error')}): {message[:400]}")

    try:
        send(0,{})
        authority = None
        sid = None
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            socket.settimeout(max(1, deadline - time.monotonic()))
            raw = socket.recv()
            if not raw:
                raise ConnectionError("The OpenShell chat connection closed before the RFP reply.")
            for line in raw.splitlines():
                frame = json.loads(line)
                rid = frame.get("id")
                if rid in methods and "error" in frame:
                    raise failure(methods[rid],frame["error"])
                if rid==0 and "result" in frame and authority is None:
                    authority = frame["result"].get("resumed_handshake") is True
                    parameters = {"source":"cli"}
                    if authority:
                        parameters["request_id"] = uuid.uuid4().hex
                    else:
                        parameters.update(idempotency_key=uuid.uuid4().hex,close_on_disconnect=True)
                    send(1,parameters)
                elif rid==1 and "result" in frame and sid is None:
                    sid = frame["result"]["session_id"]
                    parameters = {"session_id":sid,"text":prompt}
                    if authority:
                        parameters["input_id"] = uuid.uuid4().hex
                    send(2,parameters)
                event = frame.get("params") or {}
                if frame.get("method") != "event" or not sid or event.get("session_id") != sid: continue
                payload = event.get("payload") or {}
                if event.get("type") == "error":
                    raise failure("RFP turn",payload)
                if event.get("type") == "message.complete":
                    if payload.get("status") not in (None,"complete") or not isinstance(payload.get("text"), str) or not payload["text"].strip():
                        raise failure("RFP completion",{"message":payload.get("failure_reason") or payload.get("status") or "empty reply"})
                    return payload["text"]
        raise TimeoutError("Timed out waiting for the sandboxed RFP reply")
    except Exception as exc:
        if relay_clock_denial(relay,cursor):
            if submitted:
                raise RuntimeError("The relay logged a clock-related attachment denial after RFP dispatch. "
                                   "Check the existing Hermes session before sending another RFP.") from exc
            raise RuntimeError(CLOCK_REMEDY) from exc
        raise
    finally:
        socket.close()



def check_rfp(source):
    """Exercise the real RFP turn without opening the desktop or touching a project."""
    from datetime import datetime
    from run_original import brief, inputs
    import shutil
    import tempfile
    source = inputs(Path(source),None)
    base = Path(os.environ["LOCALAPPDATA"])/"AEC-Playbook"/"diagnostics"
    base.mkdir(parents=True,exist_ok=True)
    directory=Path(tempfile.mkdtemp(prefix="rfp-"+datetime.now().strftime("%Y%m%d-%H%M%S")+"-",dir=base))
    print("Diagnostic directory:",directory,flush=True)
    shutil.copyfile(source/"presentation/RFP-UB03-summary.txt",directory/"RFP-summary.txt")
    shutil.copyfile(Path(__file__).resolve().parent.parent/"scope-addendum.md",directory/"scope-addendum.md")
    try:
        brief(directory,source,sandboxed=True)
    except Exception as exc:
        (directory/"status.json").write_text(json.dumps({"stage":"RFP check failed","detail":str(exc)}),encoding="utf-8")
        raise
    (directory/"status.json").write_text(json.dumps({"stage":"RFP extraction verified"}),encoding="utf-8")
    print("PASS  OpenShell returned the verified UB-03 RFP through Hermes.",flush=True)

if __name__ == "__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--check-rfp":
        check_rfp(sys.argv[2])
    else:
        print(json.dumps(check(sys.argv[1]), indent=2))
        print("Hermes with OpenShell is running (aec-lite).")
