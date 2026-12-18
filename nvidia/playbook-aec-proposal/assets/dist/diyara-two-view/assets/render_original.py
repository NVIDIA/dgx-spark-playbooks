"""Blender background entry. Render only the two issued camera transforms."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import bpy

run, src = globals()["PRESENTATION_INPUTS"] if "PRESENTATION_INPUTS" in globals() else map(Path, sys.argv[sys.argv.index("--")+1:])
sys.path.insert(0,str(Path(__file__).resolve().parent))
from subject_passes import select_architecture, verify_subject

if (src/"public-design.json").is_file():
    from public_blender import build_for_run, render as render_public
    if "PRESENTATION_INPUTS" not in globals():
        bpy.ops.wm.read_factory_settings(use_empty=True)
        build_for_run(src)
        bpy.ops.wm.save_as_mainfile(filepath=str(run/"presentation.blend"))
    for view in globals().get("RENDER_VIEWS",("hero","ext_se")):
        render_public(src,run/"views"/view,view,192)
        verify_subject(run/"views"/view,view)
else:
    sys.path.insert(0,str(src/"runtime"))
    from scripts import blender_ub02_render as render

    def gb300():
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.get_devices_for_type("CUDA")
        selected = [d for d in prefs.devices if d.type=="CUDA" and "GB300" in d.name.upper()]
        if len(selected)!=1:
            raise RuntimeError("CUDA device selection failed: "+str([(d.name,d.type) for d in prefs.devices]))
        for device in prefs.devices:
            device.use = device.id == selected[0].id
        return selected[0].name

    def source_check():
        source_file = Path(bpy.data.filepath)
        with source_file.open("rb") as stream:
            actual = hashlib.file_digest(stream,"sha256").hexdigest()
        expected = json.loads((run/"render-input.json").read_text())["scene_sha256"]
        if actual!=expected:
            raise ValueError("Exterior scene checksum changed")
        missing = [im.name for im in bpy.data.images if im.source=="FILE" and im.filepath
                   and not im.packed_file and not Path(bpy.path.abspath(im.filepath,library=im.library)).is_file()]
        if missing: raise FileNotFoundError("Unresolved scene textures: "+", ".join(missing))

    views = [v for v in json.loads((src/"visual/views.json").read_text()) if v["id"] in ("hero","ext_se")]
    if len(views)!=2: raise ValueError("Missing original cameras")
    scenes = [s for s in bpy.data.scenes if all(any(o.get("concept_view")==v["id"] for o in s.objects) for v in views)]
    if len(scenes)!=1: raise ValueError("Expected one original exterior scene")
    scene = scenes[0]
    scene.render.engine="CYCLES"
    scene.cycles.device="GPU"
    render.gpu=gb300
    p=SimpleNamespace(run=run,scene=scene,views=views,scenes={},profile=json.loads((run/"render-profile.json").read_text()),
                      source_check=source_check,refresh=lambda label: print(label,flush=True))
    source_check()
    select_architecture(scene)
    for key in globals().get("RENDER_VIEWS",("hero","ext_se")):
        meta=render.render(p,key)
        mask=render.mask(p,key)
        if not mask["protected_objects"]: raise ValueError("Empty building protection mask")
        verify_subject(run/"views"/key,key)
        print(key, meta["size"], meta["samples"], gb300(),flush=True)
