"""Attended presentation backend invoked by the installed Hermes CLI command."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from xmlrpc.client import ServerProxy,Transport
from zipfile import ZipFile

import httpx
from prompt_toolkit import print_formatted_text
from prompt_toolkit.formatted_text import FormattedText
import blender_session
import desktop_windows as windows
import presentation_desktop as desktop
import present_warmup
import original_visuals
from issue_original import issue,locate
from original_images import finish, preview_hero
from run_original import KIT,PIN,brief,input_edition,inputs,sha,start_build,status

SCHEMATIC="ebd055ba9d84ba29c372afc29093b6a7e160af7c57c3acd3039358479bbc1195"
BASELINE="33204e9479225cd9f9acfe2354a419067e0e09ded95b1552887dcf6bfb88f660"
READY_MESSAGE='Study the schematic and then input “run AEC RFP workflow” here when you are ready.'


def report(message):
    line = "Hermes  " + message
    if message == READY_MESSAGE and sys.stdout.isatty() and not os.environ.get("NO_COLOR"):
        print_formatted_text(FormattedText([("bold ansibrightgreen", line)]), file=sys.stdout, flush=True)
    else:
        print(line, flush=True)


def hidden(args,log,*,env=None):
    with log.open("ab") as stream:
        return subprocess.Popen(args,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)


def wait_json(path,timeout,proc=None):
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        if path.is_file():return json.loads(path.read_text(encoding="utf-8"))
        if proc and proc.poll() is not None:raise RuntimeError("Desktop application exited. See "+str(path.parent))
        time.sleep(.5)
    raise TimeoutError("Timed out waiting for "+path.name)


def baseline(home):
    public_base=KIT.parent/"support/Get-AecLite.ps1"
    if public_base.is_file(): return public_base
    source=KIT.parents[1]/"aec-lite/assets/Get-AecLite.ps1"
    if source.is_file():return source
    bundled=KIT.parent/"baseline/aec-lite-station.zip"
    if sha(bundled)!=BASELINE:raise ValueError("Baseline launcher package changed")
    root=home/"baseline"/BASELINE[:12]
    with ZipFile(bundled) as z:
        for name in ("Get-AecLite.ps1","assets.json"):
            key="aec-lite/assets/"+name
            path=root/key
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(z.read(key))
    return root/"aec-lite/assets/Get-AecLite.ps1"


def ensure_service(stage,url,home,run):
    deadline=time.monotonic()+240
    child=None
    with httpx.Client(trust_env=False,timeout=3) as c:
        while time.monotonic()<deadline:
            try:
                response=c.get(url)
                if response.is_success:return
            except httpx.RequestError:
                if child is None:
                    report("Starting "+stage+".")
                    child=hidden(["powershell.exe","-NoProfile","-File",str(baseline(home)),"-Stage",stage,
                                  "-TargetComputer",os.environ["COMPUTERNAME"]],run/(stage+".log"))
            if child and child.poll() is not None and child.returncode:
                raise RuntimeError(stage+" startup failed. See "+str(run/(stage+".log")))
            time.sleep(1)
    raise TimeoutError(stage+" service did not become ready")


class LocalRPC(Transport):
    def __init__(self, timeout=5):
        super().__init__()
        self.timeout=timeout

    def make_connection(self,host):
        connection=super().make_connection(host);connection.timeout=self.timeout;return connection


def freecad_ready():
    try:
        with ServerProxy("http://127.0.0.1:9875",transport=LocalRPC(),allow_none=True) as rpc:
            return bool(rpc.get_rpc_status())
    except OSError:return False


def freecad(exe,rect,run):
    visible=desktop.processes(["FreeCAD"])
    if len(visible)>1:raise RuntimeError("Multiple FreeCAD instances are visible. Save and close the extra instance.")
    if not freecad_ready():
        if visible:raise RuntimeError("Enable Start RPC Server in the existing FreeCAD MCP window, then retry Health.")
        if not exe:
            choices=[]
            for folder in (Path.home()/"Downloads",Path(os.environ["ProgramFiles"])):
                if folder.is_dir():
                    choices.extend(p for d in folder.glob("FreeCAD*") for p in d.glob("**/bin/FreeCAD.exe"))
            if len(choices)!=1:raise RuntimeError("Supply -FreeCADExe for the installed FreeCAD in -Stage Present")
            exe=choices[0]
        env=dict(os.environ,AEC_STATION_ASSETS=str(KIT),AEC_STATION_HEALTH_RUN=str(run))
        proc=subprocess.Popen([str(exe),str(KIT/"Start-PresentationRPC.FCMacro")],env=env)
        deadline=time.monotonic()+90
        while not freecad_ready():
            if time.monotonic()>deadline:raise RuntimeError("FreeCAD RPC did not open on 127.0.0.1:9875. Enable Start RPC Server in FreeCAD MCP.")
            time.sleep(1)
    with ServerProxy("http://127.0.0.1:9875",transport=LocalRPC(),allow_none=True) as rpc:
        result=rpc.get_rpc_status()
    (run/"freecad-health.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    if not result.get("success") or result.get("rpc_server")!="running":
        raise RuntimeError("FreeCAD RPC is not ready. See freecad-health.json.")
    if not visible:
        deadline=time.monotonic()+20
        while not visible and time.monotonic()<deadline:
            visible=desktop.processes(["FreeCAD"])
            if not visible:time.sleep(.3)
    if len(visible)!=1:raise RuntimeError("Expected one visible FreeCAD window for the connected bridge.")
    windows.place_main_window(visible[0],rect)
    window={key:visible[0][key] for key in ("Id","WindowHandle")}
    cold_start = run / "freecad-viewport.json"
    if cold_start.is_file():
        setup = json.loads(cold_start.read_text(encoding="utf-8"))
        if setup.get("blank") is True:
            return window
        raise RuntimeError("FreeCAD viewport setup failed: " + str(setup.get("error")))
    settings_script = KIT / "presentation_notifications.py"
    with ServerProxy("http://127.0.0.1:9875", transport=LocalRPC(timeout=60), allow_none=True) as rpc:
        reply = rpc.execute_code(
            f"import runpy; runpy.run_path({str(settings_script)!r})['hide_console_panels'](); "
            f"runpy.run_path({str(KIT/'freecad_reset.py')!r})['show_blank_view']()")
    if not reply.get("success"):
        raise RuntimeError("Could not set FreeCAD panel preferences: " + str(reply))
    return window


class Presentation:
    def __init__(self,args):
        local=Path(os.environ["LOCALAPPDATA"])
        self.runtime_home=local/"AecLite"
        self.home=(local/"AEC-Playbook/workspace" if (args.inputs/"public-design.json").is_file() else self.runtime_home)
        self.terminal = windows.presenter_window()
        self.terminal_owner=windows.identity(self.terminal) if self.terminal else None
        self.display_windows={}
        self.window_rects={}
        self.sandboxed = getattr(args, "openshell", False)
        self.source=args.inputs
        self.src=None
        self.visual_src=None
        self.schematic=KIT/"aec-lite-schematic.png"
        if not self.schematic.is_file() or sha(self.schematic)!=SCHEMATIC:
            raise ValueError("The AEC Lite workflow schematic is missing or changed. Extract the current Station playbook.")
        self.freecad_exe=args.freecad
        self.blender=args.blender or Path(os.environ["ProgramFiles"])/"Blender Foundation/Blender 5.3/blender.exe"
        self.edge=locate("msedge.exe","Microsoft/Edge/Application/msedge.exe")
        self.calc=Path(locate("soffice.exe","LibreOffice/program/soffice.exe"))
        self.calc_python=self.calc.with_name("python.exe")
        self.run=self.home/"runs"/("show-"+datetime.now().strftime("%Y%m%d-%H%M%S")+"-"+uuid.uuid4().hex[:6])
        self.run.mkdir(parents=True)
        if getattr(args,"cold_receipt",None):
            shutil.copyfile(args.cold_receipt,self.run/"cold-start.json")
        self.phase="new"
        self.completed=set()

    def calc_step(self,stage):
        log = self.run / ("calc-" + stage + "-process.log")
        with log.open("wb") as output:
            result = subprocess.run([str(self.calc_python), str(KIT/"live_calc.py"), stage, str(self.run)],
                                    stdout=output, stderr=subprocess.STDOUT, timeout=120,
                                    creationflags=subprocess.CREATE_NO_WINDOW)
        if result.returncode:
            child_log = self.run / ("calc-" + stage + ".log")
            detail = (child_log if child_log.exists() else log).read_text(encoding="utf-8", errors="replace").strip()
            reason = detail.splitlines()[-1] if detail else f"exit {result.returncode}"
            raise RuntimeError(f"Calc {stage} failed: {reason}. See {log.name}.")

    def timed(self, name, action):
        started=time.monotonic()
        entry={"stage":name,"result":"failed"}
        try:
            value=action()
            entry["result"]="complete"
            return value
        except Exception as exc:
            entry["detail"]=str(exc)
            raise
        finally:
            entry["seconds"]=round(time.monotonic()-started,2)
            with (self.run/"timings.jsonl").open("a",encoding="utf-8") as stream:
                print(json.dumps(entry),file=stream)

    def once(self,name,action):
        if name not in self.completed:
            self.timed(name,action)
            self.completed.add(name)
            report(name)

    def health(self, warm=True):
        if self.phase=="ready":report(READY_MESSAGE);return
        if self.phase not in ("new","replay_ready"):raise RuntimeError("Start a new presentation for a new run.")
        run=self.run
        print("Run directory:",run,flush=True)
        if self.src is None:
            report("Checking the original RFP and design files.")
            self.src=inputs(self.source,self.home)
        if self.visual_src is None:
            self.visual_src=original_visuals.select(self.src,self.home)
        original_look=self.visual_src!=self.src
        if original_look:
            report("Original Blender scene and Hero / Southeast ComfyUI compositions verified.")
        rects=self.refresh_layout()
        desktop_file=run/"desktop.json"
        if not desktop_file.exists():
            settings={"pipe":"aec_lite_presentation","calc_rect":rects["calc"],"layout":rects,
                      "edge_profile":str(self.home/"presentation-edge")}
            desktop_file.write_text(json.dumps(settings),encoding="utf-8")
        shutil.copytree(self.src/"cad",run,dirs_exist_ok=True)
        for name,source in (("RFP.md",self.src/"RFP.md"),("scope-addendum.md",KIT.parent/"scope-addendum.md")):
            shutil.copyfile(source,run/name)
        with (run/"scope-addendum.md").open("a",encoding="utf-8") as f:
            f.write("\nFor the attended architectural presentation omit the separate beam and column frame. Retain the cores, storeys, slabs, envelope and two original camera views.\n")
        design_pin=input_edition(self.src)
        visual_pin=PIN if original_look else design_pin
        # A running Blender timer holds its Python modules and source directory until it exits.
        renderer_pin="/".join(sha(KIT/name) for name in ("visible_blender.py","render_original.py","subject_passes.py"))
        (run/"input-pin.txt").write_text("/".join((design_pin,visual_pin,renderer_pin)))
        visual_record={"profile":"redistributable" if (self.visual_src/"public-design.json").is_file() else "original",
                       "input_sha256":visual_pin,
                       "graphs":{v:sha(self.visual_src/"visual"/(v+"_qwen")/"workflow-api.json") for v in ("hero","ext_se")}}
        (run/"visual-profile.json").write_text(json.dumps(visual_record,indent=2),encoding="utf-8")
        for name in ("RFP.pdf", "RFP-summary.txt"):
            document = self.source/"presentation"/name.replace("RFP","RFP-UB03",1)
            if not document.is_file():
                raise FileNotFoundError("Extract the current private inputs pack containing presentation/" + name)
            shutil.copyfile(document, run/name)
        def browser():
            self.display_windows["edge"]=desktop.Edge(run).open(self.edge,self.refresh_layout()["edge"])
            self.show_app("edge")
        def calc():
            self.refresh_layout()
            self.display_windows["calc"]=desktop.ensure_calc(self)
            self.show_app("calc")
        def setup_cad():
            self.display_windows["freecad"]=freecad(self.freecad_exe,self.refresh_layout()["freecad"],run)
            self.show_app("freecad")
        def blender():
            rects=self.refresh_layout()
            x,y,w,h=rects["blender"]
            blend=self.visual_src/"visual/blender/Diyara_Tower_Massing.blend"
            def spawn():
                source_args=[str(blend)]
                env=None
                if (self.src/"public-design.json").is_file():
                    source_args=["--factory-startup"]
                    config=run/"blender-config"
                    config.mkdir(exist_ok=True)
                    env=dict(os.environ,BLENDER_USER_CONFIG=str(config))
                return hidden([str(self.blender),"-p",str(x),str(y),str(w),str(h),"--disable-autoexec",*source_args,
                                         "--python-exit-code","17","--python",str(KIT/"visible_blender.py"),"--",
                                         *(["--blank-health"] if original_look else []),str(run),str(self.visual_src)],run/"blender-live.log",env=env)
            def position(pid,rect):
                self.display_windows["blender"]=windows.blender_window(pid,rect)
                self.show_app("blender")
            blender_session.connect(self,rects["blender"],spawn,wait_json,position)
        self.once("Qwen online.",lambda:ensure_service("Qwen","http://127.0.0.1:8080/v1/models",self.runtime_home,run))
        self.once("ComfyUI online.",lambda:ensure_service("Comfy","http://127.0.0.1:8188/system_stats",self.runtime_home,run))
        self.once("RFP and ComfyUI opened in Edge.",browser)
        self.once("Hero workflow opened in ComfyUI.",
                  lambda:preview_hero(run,self.visual_src,self.source,blank=True) if original_look else preview_hero(run,self.visual_src,self.source))
        local_schematic=self.home/("AEC Lite workflow "+SCHEMATIC[:8]+".png")
        if not local_schematic.is_file() or sha(local_schematic)!=SCHEMATIC:
            shutil.copyfile(self.schematic,local_schematic)
        if sha(local_schematic)!=SCHEMATIC:raise RuntimeError("Schematic copy failed verification")
        errors=[]
        def prepare(name, task):
            try:
                self.once(name, task)
            except (RuntimeError, OSError, subprocess.SubprocessError) as exc:
                error=f"{name.rstrip('.')} failed: {exc}"
                errors.append(error)
                report(error)
        prepare("Untitled Calc workbook ready.",calc)
        prepare("FreeCAD connected.",setup_cad)
        process = getattr(self, "blender_process", None)
        if process is not None and process.poll() is not None:
            self.completed.discard("Blender ready.")
        prepare("Blender ready.",blender)
        if errors:
            raise RuntimeError(" | ".join(errors))
        if warm:
            report("Warming the local models.")
            self.once("Qwen warm.",present_warmup.qwen)
            self.once("Image models warm.",lambda:present_warmup.comfy(self.visual_src))
            self.once("Schematic opened in Photos.",lambda:windows.photos(local_schematic,self.refresh_layout()["photos"],owner=self.home/"photos-presenter.json"))
            self.record_photos()
            self.return_to_prompt()
        self.phase="ready"
        status(run,"Awaiting workflow command" if warm else "Replay prepared")
        if warm:report(READY_MESSAGE)

    def refresh_layout(self):
        if self.terminal and windows.identity(self.terminal)!=self.terminal_owner:
            self.terminal=None
            self.terminal_owner=None
        anchor=self.terminal
        if not anchor:
            edge=self.display_windows.get("edge")
            if edge and windows.identity(edge["WindowHandle"])==edge:
                anchor=edge["WindowHandle"]
        rects=windows.layout(anchor)
        if rects==self.window_rects:
            return rects
        self.window_rects=rects
        if self.terminal:
            windows.place_window(self.terminal,rects["hermes"])
            windows.record_placement(self.run,"layout","hermes",self.terminal_owner,rects["hermes"],anchor)
        for name,window in self.display_windows.items():
            if window and windows.identity(window["WindowHandle"])==window:
                windows.place_main_window(window,rects[name])
                windows.record_placement(self.run,"layout",name,window,rects[name],anchor)
        settings_file=self.run/"desktop.json"
        if settings_file.exists():
            settings=desktop.config(self.run)
            settings.update(calc_rect=rects["calc"],layout=rects)
            settings_file.write_text(json.dumps(settings),encoding="utf-8")
        return rects

    def record_photos(self):
        owner=self.home/"photos-presenter.json"
        if owner.is_file():
            photo=json.loads(owner.read_text(encoding="utf-8"))
            self.display_windows["photos"]={"Id":photo["pid"],"WindowHandle":photo["hwnd"]}
            self.show_app("photos")

    def owned_windows(self):
        owned=list(getattr(self,"display_windows",{}).values())
        terminal=getattr(self,"terminal_owner",None)
        if terminal:owned.append(terminal)
        return owned

    def show_app(self,name):
        rects=self.refresh_layout()
        window=self.display_windows.get(name)
        if window and windows.identity(window["WindowHandle"])==window:
            raised=windows.reveal(window,self.owned_windows())
            windows.record_placement(self.run,"show",name,window,rects[name],self.terminal,raised=raised)

    def return_to_prompt(self):
        terminal=getattr(self,"terminal_owner",None)
        if terminal:
            rects=self.refresh_layout()
            windows.return_input(terminal,self.owned_windows())
            windows.record_placement(self.run,"input","hermes",terminal,rects["hermes"],self.terminal)

    def drawings(self):
        from drawing_review import review
        receipt=review(self.run,self.home,self.refresh_layout()["photos"])
        if receipt["displayed"]:
            self.record_photos()
            report(f"{len(receipt['sheets'])} drawings are ready in Photos. Use the arrow keys to review them.")
        else:
            report(f"{len(receipt['sheets'])} drawing PNGs are ready in "+str(self.run/"drawing-review")+". "+receipt["detail"])

    def clean(self):
        if self.phase != "complete":
            raise RuntimeError("Complete the workflow before clean slate.")
        if freecad_ready():
            script=KIT/"freecad_reset.py"
            code="import runpy; runpy.run_path("+repr(str(script))+")['reset']("+repr(str(self.run))+")"
            with ServerProxy("http://127.0.0.1:9875",allow_none=True) as rpc:
                reply=rpc.execute_code(code)
                if not reply.get("success"):raise RuntimeError("FreeCAD reset: "+str(reply))
            receipt=self.run/"freecad-reset.json"
            if receipt.is_file():
                retained=json.loads(receipt.read_text(encoding="utf-8"))["retained_modified"]
                if retained:report("FreeCAD kept modified documents open behind the blank view: "+", ".join(retained))
        blender_session.clean(self.home,self.run,self.blender,wait_json)
        if desktop.processes(["soffice","soffice.bin"]):self.calc_step("clean")
        desktop.Edge(self.run).clean()
        local_schematic=self.home/("AEC Lite workflow "+SCHEMATIC[:8]+".png")
        if local_schematic.is_file():
            try:
                windows.photos(local_schematic,self.refresh_layout()["photos"],owner=self.home/"photos-presenter.json")
                self.record_photos()
            except (OSError,RuntimeError) as exc:report("Photos reset: "+str(exc))
        self.phase="clean"
        self.return_to_prompt()
        report("Presentation reset. Proposal files saved.")

    def open_proposal(self):
        tab=desktop.Edge(self.run).page((self.run/"proposal.html").as_uri())
        self.show_app("edge")
        python,= (self.runtime_home/"runtime").glob("*/ComfyUI_windows_portable/python_embeded/python.exe")
        subprocess.run([str(python),"-s",str(KIT/"visible_comfy.py"),str(self.run),"--print-proposal",tab],
                       check=True,timeout=90,creationflags=subprocess.CREATE_NO_WINDOW)

    def workflow(self):
        if self.phase!="ready":raise RuntimeError("Type Initiate Health first, then wait for the schematic prompt.")
        self.phase="running";run=self.run;started=time.monotonic()
        try:
            status(run,"RFP and Calc program")
            report("Hands off the demo apps during the run, especially FreeCAD while it generates drawings.")
            if getattr(self,"display_windows",{}).get("edge"):
                desktop.Edge(run).page((run/"RFP.pdf").as_uri())
                self.show_app("edge")
            report("Reading the RFP.")
            def read_rfp():
                if getattr(self, "sandboxed", False):
                    brief(run,self.src,sandboxed=True)
                else:
                    brief(run,self.src)
            try:
                self.timed("Read and validate the RFP",read_rfp)
            except Exception:
                # The desktop is still ready; construction has not started.
                self.phase="ready"
                raise
            self.show_app("calc")
            report("Building the program in Calc.")
            self.timed("Build the program in Calc",lambda:self.calc_step("program"))
            self.show_app("freecad")
            report("Modeling in FreeCAD.");status(run,"Architectural BIM")
            start_build(run,self.src,presentation=True,on_stage=lambda: self.show_app("freecad"))
            self.show_app("calc")
            self.calc_step("reconcile");report("Calc measurements reconciled.")
            self.timed("Export and show drawing PNGs",self.drawings)
            status(run,"Blender and ComfyUI")
            self.show_app("blender")
            def show_comfy():
                desktop.Edge(run).page(desktop.COMFY)
                self.show_app("edge")
            finish(run,self.visual_src,"Live",self.blender,visible_run=True,notify=report,process=self.blender_process,on_comfy=show_comfy)
            report("Issuing the proposal.");issue(run,"Live",attended=True)
            self.open_proposal()
            self.return_to_prompt()
            self.phase="complete";status(run,"Proposal issued",seconds=round(time.monotonic()-started,2))
            report("Final proposal opened in Edge.")
        except Exception:
            if self.phase!="ready":self.phase="stopped"
            raise


def check_station():
    # Retain the hardware guard even when Hermes invokes this command directly.
    gpu=subprocess.check_output(["nvidia-smi.exe","--query-gpu=name","--format=csv,noheader"],text=True)
    architecture=os.environ.get("PROCESSOR_ARCHITEW6432",os.environ.get("PROCESSOR_ARCHITECTURE","")).upper()
    if "GB300" not in gpu or (architecture!="ARM64" and "ARM64" not in subprocess.check_output(
            ["powershell.exe","-NoProfile","-Command","(Get-CimInstance Win32_ComputerSystem).SystemType"],text=True).upper()):
        raise SystemExit("Open the Hermes presenter in the signed-in Windows ARM64 GB300 session.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--cold-receipt",type=Path)
    parser.add_argument("--freecad", type=Path)
    parser.add_argument("--blender", type=Path)
    parser.add_argument("--chat-channel", type=Path)
    parser.add_argument("--rehearse",action="store_true")
    parser.add_argument("--openshell", action="store_true", help="Require a running sandbox for RFP reasoning")
    args = parser.parse_args()
    args.openshell = args.openshell or (args.inputs/"public-design.json").is_file()
    from presenter_input import CommandPrompt, HEALTH, WORKFLOW, CLEAN, channel_state
    channel = args.chat_channel
    phase = "closed"
    detail = ""
    session = None
    try:
        check_station()
        if args.openshell:
            from openshell_session import check
            hermes = shutil.which("hermes.exe") or str(Path(os.environ["LOCALAPPDATA"])/"hermes/bin/hermes.exe")
            check(hermes, start_if_stopped=True)
            report("Hermes with OpenShell is running (aec-lite).")
        session = Presentation(args)
        report("Original UB-03 | 56- and 43-storey towers | Hero and Southeast | Microsoft Edge")
        prompt = CommandPrompt()
        rehearse=args.rehearse
        pending = HEALTH if channel is not None or rehearse else None
        if pending is None:
            report('Type “Initiate Health” to begin. Tab accepts the suggestion. Enter runs it.')
        elif channel is not None:
            import ctypes
            ctypes.windll.kernel32.SetConsoleTitleW("Hermes | AEC presenter")
            report("Health requested from Hermes chat.")
        while True:
            if pending is not None:
                raw, pending = pending, None
            else:
                try:
                    raw = prompt.read(session.phase in ("ready","replay_ready"),channel,complete=session.phase=="complete")
                except (EOFError, KeyboardInterrupt):
                    break
            command = " ".join(raw.casefold().split())
            if command in ("exit", "quit"):
                break
            try:
                if command == HEALTH.casefold():
                    if session.phase in ("complete","clean"):
                        if channel is not None:
                            for flag in ("run.request","next.request","clean.request"):
                                (channel/flag).unlink(missing_ok=True)
                            channel_state(channel,"starting")
                        lease=getattr(session,"blender_lease",None)
                        session=Presentation(args)
                        session.blender_lease=lease
                    if getattr(session,"blender_lease",None) is None:
                        session.blender_lease=blender_session.reserve(session.home)
                    session.timed(HEALTH,session.health)
                    if rehearse:
                        pending=WORKFLOW
                        rehearse=False
                    channel_state(channel, "ready")
                    if channel is not None:
                        report("Enter the workflow command in the Hermes chat where you started Health.")
                elif command == WORKFLOW.casefold():
                    if session.phase=="replay_ready":
                        channel_state(channel,"preparing_replay")
                        session.timed("Prepare warm replay",lambda:session.health(warm=False))
                    if session.phase != "ready":
                        report("Type Initiate Health first and wait for the schematic prompt.")
                        continue
                    channel_state(channel, "running")
                    session.timed(WORKFLOW,session.workflow)
                    channel_state(channel,"complete")
                    report("Type clean slate to reset the workspace, Initiate Health for another run, or exit.")
                elif command == CLEAN.casefold():
                    if session.phase!="complete":
                        report("Clean slate is available after a successful workflow.")
                        continue
                    channel_state(channel,"resetting")
                    session.timed(CLEAN,session.clean)
                    lease=session.blender_lease
                    session=Presentation(args)
                    session.blender_lease=lease
                    session.phase="replay_ready"
                    if channel is not None:
                        for flag in ("clean.request","run.request","next.request"):
                            (channel/flag).unlink(missing_ok=True)
                    channel_state(channel,"replay_ready")
                    report("Ready for another run. Type run AEC RFP workflow.")
                elif command:
                    report("Commands: Initiate Health, run AEC RFP workflow, clean slate, exit.")
                phase=session.phase
            except Exception as exc:
                detail = str(exc)
                retry_rfp=(command==WORKFLOW.casefold() and session.phase=="ready")
                if session.phase!="complete":status(session.run, "RFP check failed" if retry_rfp else "Stopped", detail=detail)
                report(detail.strip().splitlines()[-1] if detail.strip() else type(exc).__name__)
                diagnostic="timings.jsonl" if command==CLEAN.casefold() and session.phase=="complete" else "status.json"
                report("Details: " + str(session.run / diagnostic))
                if retry_rfp:report("Desktop ready. Retry run AEC RFP workflow after resolving the RFP error.")
                if channel is not None and session.phase=="complete" and command==CLEAN.casefold():
                    (channel/"clean.request").unlink(missing_ok=True)
                    channel_state(channel,"complete",detail)
                    continue
                if channel is not None and session.phase=="replay_ready":
                    (channel/"run.request").unlink(missing_ok=True)
                    channel_state(channel,"replay_ready",detail)
                    continue
                if session.phase == "stopped" or channel is not None:
                    phase = "failed"
                    break
    except (Exception, SystemExit) as exc:
        phase, detail = "failed", str(exc)
        raise
    finally:
        if session is not None and getattr(session, "blender_lease", None) is not None:
            session.blender_lease.close()
        channel_state(channel, phase, detail)


if __name__ == "__main__":
    main()
