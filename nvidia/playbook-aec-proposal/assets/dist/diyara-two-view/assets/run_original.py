"""Station entry point. Source captures and current-run results have separate paths."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid
from xmlrpc.client import ServerProxy

KIT = Path(__file__).resolve().parent
PIN = "185a78315cbb37315be5cc23ea4d2ee804cc5fbf2659a195a048ab8c5edff459"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_edition(source):
    if not (source / "public-design.json").is_file():
        return sha(source / "inputs.json")

    # Identify the public inputs so Blender can avoid reusing a different edition.
    edition = hashlib.sha256()
    for path in sorted(source.rglob("*"), key=lambda path: path.as_posix()):
        relative = path.relative_to(source).as_posix()
        if path.is_file() and relative != "inputs.json":
            edition.update(relative.encode("utf-8") + b"\0")
            edition.update(bytes.fromhex(sha(path)))
    return edition.hexdigest()


def inputs(source, home):
    if (source / "public-design.json").is_file():
        return source.resolve()
    manifest = source / "inputs.json"
    if sha(manifest) != PIN:
        raise ValueError("Unexpected UB-03 sidecar manifest. Select the pinned inputs directory.")
    target = home / "original-inputs" / PIN[:12]
    target.mkdir(parents=True, exist_ok=True)
    for key, digest in json.loads(manifest.read_text()).items():
        dest = target / key
        if dest.is_file() and sha(dest) == digest:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = dest.with_name(dest.name + "." + uuid.uuid4().hex + ".partial")
        shutil.copyfile(source / key, temp)
        if sha(temp) != digest:
            temp.unlink()
            raise ValueError("Private source checksum mismatch: " + key)
        temp.replace(dest)
    return target


def status(run, phase, **data):
    dest = run / "status.json"
    tmp = run / "status.partial"
    tmp.write_text(json.dumps(dict(stage=phase,**data),indent=2),encoding="utf-8")
    tmp.replace(dest)


def start_build(run, src, presentation=False, on_stage=None):
    rpc = ServerProxy("http://127.0.0.1:9875", allow_none=True)
    path = str(KIT / "build_original.py")
    code = f"""
def _start_original(path={path!r}, run={str(run)!r}, inputs={str(src)!r}):
    import runpy, traceback, json
    from pathlib import Path
    try:
        runpy.run_path(path, init_globals={{'RUN_DIRECTORY': run, 'INPUT_DIRECTORY': inputs, 'PRESENTATION_MODE': {presentation!r}}}, run_name='__main__')
    except Exception:
        d=Path(run)
        temp=d/'cad-failure.partial'
        temp.write_text(json.dumps({{'state':'failed','detail':traceback.format_exc()}}),encoding='utf-8')
        temp.replace(d/'cad-result.json')
from PySide import QtCore
QtCore.QTimer.singleShot(250, _start_original)
"""
    ack = rpc.execute_code(code)
    if not ack.get("success"):
        raise RuntimeError("FreeCAD could not schedule the original tower: " + str(ack))
    until = time.monotonic() + 7200
    last = None
    while time.monotonic() < until:
        result = run / "cad-result.json"
        if result.is_file():
            data = json.loads(result.read_text())
            if data["state"] != "complete":
                raise RuntimeError(data["detail"])
            if not presentation:print("IFC4 readback:", data["ifc"],flush=True)
            return
        progress = run / "live-progress.json"
        if progress.exists():
            event = json.loads(progress.read_text())[-1]
            if event != last:
                label = event["stage"]
                if on_stage is not None:
                    on_stage()
                print(("Hermes  "+label) if presentation else f"{event['seconds']:8.1f}s   {label}", flush=True)
                last = event
        time.sleep(1)
    raise TimeoutError("FreeCAD is still outstanding. Inspect the current run before launching another build.")


def brief(run, src, sandboxed=False):
    # Hermes interprets the original numerical schedule. The pin and numeric checks
    # keep RFP interpretation separate from IFC measurements.
    exe = shutil.which("hermes") or str(Path(os.environ["LOCALAPPDATA"])/"hermes/bin/hermes.exe")
    presentation_summary = run/"RFP-summary.txt"
    if presentation_summary.is_file():
        summary = presentation_summary.read_text(encoding="utf-8")
    else:
        text = (src/"RFP.md").read_text(encoding="utf-8")
        summary = text.split("## A. Executive Summary",1)[1].split("## B.",1)[0]
    addendum = (run/"scope-addendum.md").read_text(encoding="utf-8")
    prompt = ("Extract the seven fields directly from the supplied RFP executive summary and scope addendum. "
              "Answer in one turn without calling tools. Return only the JSON object. "
              "Use numeric keys homes, above_grade_sf, below_grade_sf, tower_a_ft and tower_b_ft, "
              "an ordered array named camera_ids containing the two issued camera IDs, and a boolean "
              "structural_analysis describing the amended scope.\n" + summary + "\n" + addendum)
    env = dict(os.environ, PYTHONIOENCODING="utf-8",PYTHONUTF8="1")
    if sandboxed:
        from openshell_session import ask, check
        output = ask(prompt, exe).strip()
        (run/"hermes.txt").write_text(output, encoding="utf-8")
        (run/"openshell-status.json").write_text(json.dumps(check(exe),indent=2),encoding="utf-8")
    else:
        proc = subprocess.run([exe,"-p","aec-lite","-z",prompt],stdin=subprocess.DEVNULL,
                capture_output=True,encoding="utf-8",errors="replace",env=env,timeout=300,cwd=run)
        (run/"hermes.txt").write_text(proc.stdout+"\n"+proc.stderr,encoding="utf-8")
        proc.check_returncode()
        output = proc.stdout.strip()
    if output.startswith(chr(96)*3):
        output = "\n".join(output.splitlines()[1:-1])
    expected = dict(homes=320,above_grade_sf=459000,below_grade_sf=60000,tower_a_ft=591,tower_b_ft=455,
                    camera_ids=["hero","ext_se"],structural_analysis=False)
    if json.loads(output)!=expected:
        raise ValueError("Hermes brief disagreed with UB-03. See hermes.txt.")
    (run/"rfp-extraction.json").write_text(json.dumps(expected,indent=2))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["Check","CheckDisplay","Build","Finish","Demo","Models"])
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--existing-run",type=Path)
    parser.add_argument("--images",choices=["Live","Reference"],default="Live")
    parser.add_argument("--models",type=Path)
    parser.add_argument("--blender",type=Path)
    args=parser.parse_args()
    home=Path(os.environ["LOCALAPPDATA"])/"AecLite"
    if args.stage=="CheckDisplay":
        from original_images import show_graph
        runs=(Path(os.environ["LOCALAPPDATA"])/"AEC-Playbook/workspace/runs" if (args.inputs/"public-design.json").is_file() else home/"runs").resolve()
        if args.existing_run:
            run=args.existing_run.resolve()
        else:
            issued=(p for p in sorted(runs.glob("show-*"),reverse=True)
                    if (p/"proposal.pdf").is_file() and (p/"desktop.json").is_file())
            run=next(issued,None)
        if run is None or run.parent!=runs or not (run/"desktop.json").is_file():
            raise ValueError("Choose an issued run from this presenter workspace with -ExistingRun.")
        print("Checking the displayed workflows for",run,flush=True)
        for view in ("hero","ext_se"):
            show_graph(run,view,run/"gallery"/view/"submitted-workflow.json")
            result=json.loads((run/("comfy-display-"+view+".json")).read_text(encoding="utf-8"))
            print(view,result["image_nodes"],"image selectors,",result["missing_media"],"missing media;",result["tab"],flush=True)
        return
    src=inputs(args.inputs, home)
    if args.stage in ("Check","Models"):
        from original_images import check, prepare_models
        if args.stage=="Models":
            prepare_models(src,home,args.models)
        else:
            print("Verified original design inputs and cameras:",src)
            print("FreeCAD RPC:",ServerProxy("http://127.0.0.1:9875",allow_none=True).get_rpc_status())
            if args.images=="Live": check(src)
        return
    if args.stage=="Finish":
        if not args.existing_run: parser.error("Finish requires --existing-run")
        run=args.existing_run.resolve()
        if not run.is_relative_to((home/"runs").resolve()) or (run/"input-pin.txt").read_text()!=PIN:
            raise ValueError("Expected a local original-tower run with matching source pin")
        if json.loads((run/"cad-result.json").read_text())["state"]!="complete":
            raise ValueError("Finish requires a completed live build")
    else:
        if args.existing_run: parser.error("--existing-run applies only to Finish")
        run=home/"runs"/("ub03-"+datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:6])
        run.mkdir(parents=True)
    start=time.monotonic()
    print("Run directory:",run,flush=True)
    try:
        if args.stage=="Demo" and args.images=="Live":
            from original_images import check
            check(src)
        if args.stage!="Finish":
            status(run,"Preparing original brief and native source")
            shutil.copytree(src/"cad",run,dirs_exist_ok=True)
            shutil.copyfile(src/"RFP.md",run/"RFP.md")
            shutil.copyfile(KIT.parent/"scope-addendum.md",run/"scope-addendum.md")
            (run/"input-pin.txt").write_text(PIN)
            print("Hermes reads the UB-03 RFP",flush=True)
            brief(run,src)
            status(run,"Live FreeCAD build")
            start_build(run,src)
            elapsed=time.monotonic()-start
            (run/"build-seconds.json").write_text(json.dumps(elapsed))
            print(f"Live build including RFP: {elapsed:.1f} s",flush=True)
        if args.stage in ("Demo","Finish"):
            from original_images import finish
            from issue_original import issue
            status(run,"Preparing two exterior views")
            finish(run,src,args.images,args.blender)
            issue(run,args.images)
            elapsed=time.monotonic()-start
            total=elapsed+(json.loads((run/"build-seconds.json").read_text()) if args.stage=="Finish" else 0)
            status(run,"Proposal issued",image_mode=args.images,elapsed_seconds=total)
            print(f"Proposal: {run/'proposal.pdf'} | {total:.1f} s of execution | {args.images} images")
        else:
            status(run,"Live build complete",seconds=elapsed)
    except Exception as exc:
        status(run,"Stopped",detail=str(exc))
        raise

if __name__=="__main__":
    main()
