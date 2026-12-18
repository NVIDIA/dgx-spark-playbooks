"""Keep one visible Blender window and render the two cameras in that session."""
import json
from pathlib import Path
import runpy
import re
import sys
import traceback
import bpy

folder=Path(__file__).resolve().parent
arguments=sys.argv[sys.argv.index("--")+1:]
blank_requested=arguments[:1]==["--blank-health"]
run,src=map(Path,arguments[1:] if blank_requested else arguments)
origin = run
scene_path = (src/"visual/blender/Diyara_Tower_Massing.blend").resolve()
views = ["hero", "ext_se"]
attach_receipt = None
last_request = None
public = (src/"public-design.json").is_file()
blank_health = public or blank_requested
blank = blank_health

def empty_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if blank_health:
        # The command-line script runs before Blender checks whether to show its splash.
        # Loading factory settings resets preferences, including on a replay.
        preferences=bpy.context.preferences
        preferences.use_preferences_save=False
        preferences.view.show_splash=False


if blank_health:
    empty_scene()

def write_receipt(path,data):
    tmp=path.with_suffix(".partial");tmp.write_text(json.dumps(data),encoding="utf-8");tmp.replace(path)

def receipt(name,data):
    write_receipt(run/name,data)


def switch_if_requested():
    global run, views, attach_receipt, last_request, blank
    message = origin/"blender-next.json"
    if not message.is_file():
        return False
    request = json.loads(message.read_text(encoding="utf-8"))
    token = request["request"]
    if token == last_request or not re.fullmatch(r"[0-9a-f]{32}", token):
        return False
    name = request["run"]
    if not re.fullmatch(r"show-[0-9]{8}-[0-9]{6}-[0-9a-f]{6}", name):
        return False
    target = origin.parent/name
    reply = target/("blender-attach-" + token + ".json")
    last_request = token
    cleaning = request.get("action") == "clean"
    if cleaning and target != run:
        write_receipt(reply, {"state":"failed","detail":"Another run owns this Blender scene."})
        return False
    if not cleaning and target == run and not blank:
        write_receipt(reply, {"state":"ready"})
        return False
    allowed = {scene_path, (run/"presentation.blend").resolve()}
    current = bpy.data.filepath
    if bpy.data.is_dirty or (Path(current).resolve() not in allowed if current else not blank):
        write_receipt(reply, {"state":"failed","detail":"Save the edited Blender scene and close its window before resetting."})
        return False
    if cleaning:
        if blank:
            write_receipt(reply, {"state":"blank"})
            return False
        empty_scene()
        blank = True
        bpy.app.timers.register(step,first_interval=.5)
        write_receipt(reply, {"state":"blank"})
        return True
    try:
        # Reset only the original, unmodified scene inside the same Blender process.
        if blank_health:
            empty_scene()
        else:
            bpy.ops.wm.open_mainfile(filepath=str(scene_path), load_ui=True, use_scripts=False)
        blank = blank_health
        run = target
        views = ["hero", "ext_se"]
        attach_receipt = reply
        bpy.app.timers.register(ready, first_interval=.5)
        return True
    except Exception:
        write_receipt(reply, {"state":"failed", "detail":traceback.format_exc()})
        return False


def step():
    global blank
    try:
        if not (run/"blender-start.json").exists() or (run/"blender-done.json").exists():
            if switch_if_requested():
                return None
            return .5
        if blank_health and blank:
            if bpy.data.is_dirty or len(bpy.data.objects):
                raise RuntimeError("The blank presenter scene was edited. Save it before opening the tower for render.")
            if public:
                sys.path.insert(0,str(folder))
                from public_blender import build_for_run
                build_for_run(src)
            else:
                import hashlib
                expected=json.loads((run/"render-input.json").read_text())["scene_sha256"]
                with scene_path.open("rb") as stream:
                    if hashlib.file_digest(stream,"sha256").hexdigest()!=expected:
                        raise ValueError("Original exterior scene differs from this run's source")
                bpy.ops.wm.open_mainfile(filepath=str(scene_path),load_ui=False,use_scripts=False)
                # The original .blend also contains room scenes. Select its exterior explicitly.
                scenes=[s for s in bpy.data.scenes
                        if {"hero","ext_se"}<={o.get("concept_view") for o in s.objects}]
                if len(scenes)!=1:
                    raise ValueError("Expected one original scene with both exterior cameras")
                window=bpy.context.window or next(iter(bpy.context.window_manager.windows))
                window.scene=scenes[0]
                sys.path.insert(0,str(folder))
                from subject_passes import select_architecture
                select_architecture(window.scene)
            blank=False
            bpy.app.timers.register(step,first_interval=.5)
            return None
        view=views.pop(0)
        window=bpy.context.window or next(iter(bpy.context.window_manager.windows),None)
        if window is None:
            raise RuntimeError("The Blender presentation window closed before rendering")
        scene=window.scene
        camera=next(o for o in scene.objects if o.get("concept_view")==view)
        scene.camera=camera
        for area in window.screen.areas:
            if area.type=="VIEW_3D":
                area.spaces.active.region_3d.view_perspective="CAMERA"
                area.tag_redraw()
        with bpy.context.temp_override(window=window):
            runpy.run_path(str(folder/"render_original.py"),init_globals={"RENDER_VIEWS":[view],"PRESENTATION_INPUTS":(run,src)})
        path=run/"views"/view/"beauty.png"
        if not path.is_file():raise RuntimeError("Missing Blender beauty pass for "+view)
        canvas=max((a for a in window.screen.areas if a.type in ("VIEW_3D","IMAGE_EDITOR")),key=lambda a:a.width*a.height)
        canvas.type="IMAGE_EDITOR";canvas.spaces.active.image=bpy.data.images.load(str(path),check_existing=True)
        if views:return 1.0
        bpy.ops.wm.save_as_mainfile(filepath=str(run/"presentation.blend"))
        receipt("blender-done.json",{"state":"complete","views":["hero","ext_se"]})
    except Exception:
        receipt("blender-done.json",{"state":"failed","detail":traceback.format_exc()})
    return .5

def ready():
    if blank_health:
        if not blank or len(bpy.data.objects):
            raise RuntimeError("Expected an empty Blender scene during Health")
    else:
        scene=next(s for s in bpy.data.scenes if any(o.get("concept_view")=="hero" for o in s.objects))
        bpy.context.window.scene=scene
        scene.camera=next(o for o in scene.objects if o.get("concept_view")=="hero")
        for area in bpy.context.screen.areas:
            if area.type=="VIEW_3D":area.spaces.active.region_3d.view_perspective="CAMERA"
    receipt("blender-ready.json",{"state":"ready","viewport":"blank" if blank_health else "hero"})
    if attach_receipt is not None:
        write_receipt(attach_receipt, {"state":"ready"})
    bpy.app.timers.register(step,first_interval=.5)
    return None

bpy.app.timers.register(ready,first_interval=.5)
