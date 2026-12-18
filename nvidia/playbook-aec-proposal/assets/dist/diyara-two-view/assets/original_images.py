"""Prepare pinned model files and run the two original ComfyUI API workflows."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import time
import uuid
import httpx
from run_original import KIT, sha

URL="http://127.0.0.1:8188"
VIEWS=("hero","ext_se")
LOADER={"UNETLoader":"unet_name","CLIPLoader":"clip_name","VAELoader":"vae_name","ModelPatchLoader":"name"}


def graph(src,view):
    return json.loads((src/"visual"/(view+"_qwen")/"workflow-api.json").read_text())


def manifests(src):
    return [dict(f,category=m["category"],url=f"https://huggingface.co/{m['repo']}/resolve/{m['revision']}/{f['remote_name']}")
            for path in sorted((src/"models").glob("*.json"))
            for m in json.loads(path.read_text())["models"] for f in m["files"]]


def prepare_models(src,home,folder):
    if not folder:
        found=list((home/"runtime").glob("*/ComfyUI_windows_portable/ComfyUI/models"))
        if len(found)!=1: raise RuntimeError("Supply -ComfyModels with the active ComfyUI models directory")
        folder=found[0]
    if not folder.is_dir(): raise FileNotFoundError(folder)
    for f in manifests(src):
        path=folder/f["category"]/f["name"]
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            if path.stat().st_size!=f["size"] or sha(path)!=f["sha256"]:
                raise ValueError("Existing model differs from pin: "+str(path))
            print("Reusing",path.name,flush=True)
            continue
        partial=path.with_suffix(path.suffix+".partial")
        remaining=f["size"]-(partial.stat().st_size if partial.exists() else 0)
        if shutil.disk_usage(folder).free<remaining: raise OSError("Insufficient free space for "+path.name)
        if remaining!=0:
            subprocess.run(["curl.exe","--fail","--location","--retry","3","--continue-at","-","--output",str(partial),f["url"]],check=True)
        if partial.stat().st_size!=f["size"] or sha(partial)!=f["sha256"]: raise ValueError("Model download checksum mismatch: "+str(partial))
        partial.replace(path)
        print("Verified",path.name,flush=True)


def preflight(http,src):
    info=http.get("/object_info").raise_for_status().json()
    missing=set()
    for view in VIEWS:
        for node in graph(src,view).values():
            kind=node["class_type"]
            if kind not in info:
                missing.add("node "+kind)
            elif kind in LOADER:
                field=LOADER[kind]
                opts=info[kind]["input"]["required"][field]
                choices=opts[0] if isinstance(opts[0],list) else opts[1].get("options",[]) if len(opts)>1 else []
                if node["inputs"][field] not in choices: missing.add("model "+node["inputs"][field])
    devices=http.get("/system_stats").raise_for_status().json()["devices"]
    if not any("GB300" in d["name"].upper() for d in devices):missing.add("GB300 device")
    return sorted(missing)

def check(src):
    with httpx.Client(base_url=URL,trust_env=False,timeout=45) as http:
        missing=preflight(http,src)
        if missing: raise RuntimeError("Original image prerequisites: "+", ".join(missing))
        print("Both graphs, four original image weights and GB300 are visible in ComfyUI")


def upload(http,path,name):
    with path.open("rb") as stream:
        reply=http.post("/upload/image",files={"image":(name,stream,"image/png" if path.suffix==".png" else "image/jpeg")}).raise_for_status().json()
    if reply["name"]!=name or reply.get("subfolder"):raise ValueError("Unexpected uploaded image location")
    return reply["name"]


def bind(workflow,view,run,src,upload_file,*,passes=None):
    preview=passes is not None
    if passes is None:passes=run/"views"/view
    uploaded={}
    for node_id,node in workflow.items():
        values=node["inputs"]
        if node["class_type"]=="LoadImage":
            original=values["image"]
            if original not in uploaded:
                match=re.fullmatch(r"ub02_[0-9a-f]+_"+view+r"_(beauty|depth|mask)_[0-9a-f]+\.png",original)
                if match:
                    file=passes/(match[1]+".png")
                elif original==f"visual/plates/{view}.jpg" and (src/"public-design.json").is_file():
                    file=src/original
                elif Path(original).name==original:
                    file=src/original
                else:
                    raise ValueError("Unexpected image binding for "+view+": "+original)
                if not file.is_file(): raise FileNotFoundError(file)
                scope="aec-ub03-health" if preview else run.name
                name=f"{scope}-{view}-{sha(file)[:16]}{file.suffix}"
                # Distinct original bindings can intentionally carry the same bytes.
                reusable=next((u for u in uploaded.values() if u==name),None)
                uploaded[original]=reusable or upload_file(file,name)
            values["image"]=uploaded[original]
        if node["class_type"]=="SaveImage":
            folder="health-preview" if preview else view
            values["filename_prefix"]=f"diyara-two-view/{run.name}/{folder}/{node_id}"
    return workflow


PREVIEW_SHA256={
    "beauty":"5b72217c0f30887a6e697ae3598e30d3d5c98703478e49f1db7d462fcc6a92d2",
    "depth":"b9e23fca961f86381fd2f9075c488584deb22b01d18bbf5b8f55db9c3584becf",
    "mask":"307d4f436d0358969dafd5852a41d0e57d222fb9c4e90b3bf511faf047f3fed8",
}


def preview_hero(run,src,private_inputs,*,blank=False):
    if blank or (src/"public-design.json").is_file():
        # Keep the issue graph visible without borrowing media from another run.
        workflow=graph(src,"hero")
        for node in workflow.values():
            if node["class_type"]=="LoadImage":
                node["_meta"]["title"] += " | awaiting workflow"
                node["class_type"]="EmptyImage"
                node["inputs"]={"width":896,"height":1120,"batch_size":1,"color":0x404040}
        path=run/"health-hero-graph.json"
        path.write_text(json.dumps(workflow),encoding="utf-8")
        return show_graph(run,"hero",path,activate=False)
    passes=private_inputs/"presentation/hero-preview"
    expected=PREVIEW_SHA256
    for kind,digest in expected.items():
        if sha(passes/(kind+".png"))!=digest:
            raise ValueError("The pinned Hero preview differs from the private inputs pack: "+kind)
    with httpx.Client(base_url=URL,trust_env=False,timeout=45) as http:
        workflow=bind(graph(src,"hero"),"hero",run,src,lambda p,n:upload(http,p,n),passes=passes)
    path=run/"health-hero-preview.json"
    path.write_text(json.dumps(workflow),encoding="utf-8")
    return show_graph(run,"hero",path,activate=False)


def show_graph(run, view, workflow_path, *, activate=True):
    runtime = Path(os.environ["LOCALAPPDATA"]) / "AecLite/runtime"
    interpreters = list(runtime.glob("*/ComfyUI_windows_portable/python_embeded/python.exe"))
    if len(interpreters) != 1:
        raise RuntimeError("Expected one installed Station ComfyUI portable runtime")
    args = [str(interpreters[0]), "-s", str(KIT/"visible_comfy.py"), str(run), view, str(workflow_path)]
    if not activate:
        args.append("--background-tab")
    proc=subprocess.run(args,capture_output=True,text=True,errors="replace",timeout=120,creationflags=subprocess.CREATE_NO_WINDOW)
    if proc.returncode:
        detail=(proc.stderr or proc.stdout).strip()
        (run/("comfy-display-"+view+".log")).write_text(detail,encoding="utf-8")
        raise RuntimeError("ComfyUI display failed: "+(detail.splitlines()[-1] if detail else str(proc.returncode)))
    client=proc.stdout.strip()
    if not client:
        raise RuntimeError("The displayed ComfyUI graph did not return its browser client ID")
    return client


def check_original_passes(run, src, view):
    """Validate the registered native passes against their camera before uploading."""
    folder = run / "views" / view
    render = json.loads((folder / "render.json").read_bytes())
    mask = json.loads((folder / "mask.json").read_bytes())
    contract = json.loads((src / "visual" / "camera-contract.json").read_bytes())
    camera = next(item for item in contract["views"] if item["id"] == view)
    if (render["view"] != view or mask["view"] != view or
            render["camera_contract"] != contract["id"] or
            not math.isclose(render["lens"], camera["lens"], abs_tol=1e-5) or
            render["size"] != camera["size"] or not mask["protected_objects"]):
        raise ValueError("Incorrect camera or empty building mask for " + view)

    reference = camera["camera_world_matrix"]
    for receipt in (render, mask):
        matrix = receipt["camera_world_matrix"]
        if (len(matrix) != 4 or any(len(row) != 4 for row in matrix) or
                any(not math.isclose(matrix[i][j], reference[i][j], rel_tol=0, abs_tol=1e-4)
                    for i in range(4) for j in range(4))):
            raise ValueError("Camera registration differs from the original " + view)

    expected = {"beauty": render["beauty_sha256"], "depth": render["depth_sha256"], "mask": mask["sha256"]}
    for role, digest in expected.items():
        path = folder / (role + ".png")
        with path.open("rb") as stream:
            header = stream.read(24)
        if (header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR" or
                list(struct.unpack(">II", header[16:24])) != camera["size"] or sha(path) != digest):
            raise ValueError(f"{view} {role} differs from its registered Blender render")


def require_live_image(out):
    record=json.loads((out/"result.json").read_bytes())
    request=json.loads((out/"request.json").read_bytes())
    if (record.get("origin")!="fresh_comfy" or not record.get("prompt_id") or
            record["prompt_id"]!=request.get("prompt_id") or request.get("invalid_nodes")):
        raise ValueError("Missing matching fresh ComfyUI request and result for "+out.name)
    if request.get("workflow_sha256") and sha(out/"submitted-workflow.json")!=request["workflow_sha256"]:
        raise ValueError("The submitted workflow changed for "+out.name)
    image=out/"final.png"
    with image.open("rb") as stream:
        header=stream.read(24)
        stream.seek(-12,2)
        end=stream.read()
    if (header[:16]!=b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" or len(header)!=24 or
            min(struct.unpack(">II",header[16:24]))<=0 or end!=b"\0\0\0\0IEND\xaeB`\x82" or
            sha(image)!=record.get("sha256")):
        raise ValueError("ComfyUI output failed PNG integrity or checksum validation for "+out.name)


def display_warning(run,view,stage,error,notify):
    folder=run/"gallery"/view
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/"display-warnings.jsonl"
    with path.open("a",encoding="utf-8") as output:
        output.write(json.dumps({"stage":stage,"error":str(error)[:1000],"utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())})+"\n")
    title="Hero" if view=="hero" else "Southeast"
    notify(f"Warning: {title} {stage} unavailable in Edge. Continuing with the run's verified inputs. See {path.name}.")


def check_bound_media(http,workflow):
    files={n["inputs"]["image"] for n in workflow.values() if n["class_type"]=="LoadImage"}
    info=http.get("/object_info/LoadImage").raise_for_status().json()
    spec=info["LoadImage"]["input"]["required"]["image"]
    options=spec[0] if isinstance(spec[0],list) else spec[1]["options"]
    missing=files.difference(options)
    if missing:
        raise ValueError("ComfyUI is missing bound workflow media: "+", ".join(sorted(missing)))


def generate(http,src,run,view,visible=False,notify=print):
    out=run/"gallery"/view
    out.mkdir(parents=True,exist_ok=True)
    complete=out/"result.json"
    if complete.is_file():
        require_live_image(out)
        return
    receipt=out/"request.json"
    if not receipt.exists():
        if not (src/"public-design.json").is_file():
            check_original_passes(run,src,view)
        workflow=bind(graph(src,view),view,run,src,lambda p,n:upload(http,p,n))
        submitted=out/"submitted-workflow.json"
        submitted.write_text(json.dumps(workflow))
        client_id=uuid.uuid4().hex
        if visible:
            try:
                client_id=show_graph(run,view,submitted)
            except (RuntimeError,OSError,subprocess.SubprocessError) as exc:
                display_warning(run,view,"workflow display",exc,notify)
                check_bound_media(http,workflow)
        # Preserve ambiguous submissions after an interrupted request.
        with receipt.open("x") as f:json.dump({"state":"dispatching"},f)
        r=http.post("/prompt",json={"prompt":workflow,"client_id":client_id})
        if r.is_error:raise RuntimeError(r.text[:3500])
        accepted=r.json()
        job=accepted["prompt_id"]
        request={"prompt_id":job,"workflow_sha256":sha(submitted)}
        if accepted.get("node_errors"):
            request["invalid_nodes"]=sorted(accepted["node_errors"])
        tmp=out/"request.partial"
        tmp.write_text(json.dumps(request));tmp.replace(receipt)
        if request.get("invalid_nodes"):raise RuntimeError("ComfyUI rejected nodes in the submitted "+view+" graph.")
    else:
        data=json.loads(receipt.read_text())
        if data.get("invalid_nodes"):raise RuntimeError("ComfyUI rejected nodes in the submitted "+view+" graph.")
        if data.get("workflow_sha256") and sha(out/"submitted-workflow.json")!=data["workflow_sha256"]:
            raise ValueError("The submitted workflow changed for "+view)
        if "prompt_id" not in data:raise RuntimeError("Inspect ComfyUI history for the uncertain submission in "+str(out))
        job=data["prompt_id"]
    deadline=time.monotonic()+1800
    while time.monotonic()<deadline:
        item=http.get("/history/"+job).raise_for_status().json().get(job)
        if item:
            if item["status"]["status_str"]!="success":raise RuntimeError(str(item["status"])[:3500])
            image,=item["outputs"]["9"]["images"]
            data=http.get("/view",params=image).raise_for_status().content
            if (data[:16]!=b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR" or len(data)<36 or
                    data[-12:]!=b"\0\0\0\0IEND\xaeB`\x82" or struct.unpack(">II",data[16:24])!=(896,1120)):
                raise ValueError("Unexpected final PNG dimensions for "+view)
            (out/"final.png").write_bytes(data)
            (out/"result.json").write_text(json.dumps({"origin":"fresh_comfy","prompt_id":job,"output":image,"sha256":hashlib.sha256(data).hexdigest()}))
            return
        time.sleep(2)
    raise TimeoutError("ComfyUI job still outstanding: "+job)


def finish(run,src,mode,blender,visible_run=False,notify=print,process=None,on_comfy=None):
    gallery=run/"gallery"
    gallery.mkdir(exist_ok=True)
    selection=gallery/"mode.txt"
    if selection.exists() and selection.read_text()!=mode:raise RuntimeError("This run already uses another image mode.")
    selection.write_text(mode)
    if mode=="Reference":
        for view in VIEWS:
            dest=gallery/view;dest.mkdir(exist_ok=True)
            shutil.copyfile(src/"reference"/(view+".png"),dest/"final.png")
            (dest/"result.json").write_text(json.dumps({"origin":"archived_approved_example","sha256":sha(dest/"final.png")}))
        return
    check(src)
    blender=blender or Path(os.environ["ProgramFiles"])/"Blender Foundation/Blender 5.3/blender.exe"
    blend=src/"visual/blender/Diyara_Tower_Massing.blend"
    public=(src/"public-design.json").is_file()
    if public:
        (run/"render-input.json").write_text(json.dumps({"design_sha256":sha(src/"design.json"),
                                                         "program_sha256":sha(src/"cad/program.json")}))
    else:
        (run/"render-input.json").write_text(json.dumps({"scene_sha256":sha(blend)}))
        for name in ("render-profile.json","source.json","camera-contract.json"):
            shutil.copyfile(src/"visual"/name,run/name)
    if visible_run:
        notify("Blender rendering Hero and Southeast.")
        (run/"blender-start.json").write_text(json.dumps({"views":list(VIEWS)}))
        deadline=time.monotonic()+3600
        while not (run/"blender-done.json").is_file():
            if process and process.poll() is not None:raise RuntimeError("The presentation Blender window closed. Inspect blender-live.log.")
            if time.monotonic()>deadline:raise TimeoutError("Visible Blender timed out. Inspect blender-live.log")
            time.sleep(1)
        result=json.loads((run/"blender-done.json").read_text())
        if result["state"]!="complete":raise RuntimeError(result["detail"])
    else:
        with (run/"blender.log").open("a",encoding="utf-8") as log:
            subprocess.run([str(blender),"--background","--disable-autoexec",*(["--factory-startup"] if public else [str(blend)]),"--python-exit-code","17",
                            "--python",str(KIT/"render_original.py"),"--",str(run),str(src)],check=True,stdout=log,stderr=subprocess.STDOUT)
    with httpx.Client(base_url=URL,trust_env=False,timeout=90) as http:
        for view in VIEWS:
            if visible_run and on_comfy is not None:
                try:
                    on_comfy()
                except (RuntimeError,OSError,subprocess.SubprocessError,httpx.HTTPError) as exc:
                    display_warning(run,view,"window activation",exc,notify)
            notify("ComfyUI finishing "+("Hero" if view=="hero" else "Southeast")+".")
            generate(http,src,run,view,visible=visible_run,notify=notify)
