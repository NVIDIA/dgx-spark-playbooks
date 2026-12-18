"""Select the archived architectural subject and verify its registered PNG passes."""
import json
import struct


def select_architecture(scene):
    """Isolate original protected objects in the run's Blender session; preserve lighting."""
    protected=[o for o in scene.objects if o.get("archie_protect")
               and not o.get("archie_context_plate") and not o.hide_render]
    if not protected:
        raise ValueError("The native exterior scene contains no visible protected architecture")
    names={o.name for o in protected}
    for obj in scene.objects:
        if obj.name in names or obj.type in ("CAMERA","LIGHT","ARMATURE"):
            continue
        if obj.type=="EMPTY" and obj.instance_type=="NONE":
            continue
        obj.hide_render=True
        obj.hide_viewport=True
    scene.render.film_transparent=True
    scene.render.image_settings.file_format="PNG"
    scene.render.image_settings.color_mode="RGBA"
    if scene.sequence_editor:
        scene.render.use_sequencer=False
    return len(protected)


def verify_subject(folder,view):
    import bpy
    import numpy as np
    def pixels(name):
        path=folder/(name+".png")
        with path.open("rb") as stream:
            header=stream.read(33)
        if header[:16]!=b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
            raise ValueError(f"{view} {name} is not a PNG")
        size=struct.unpack(">II",header[16:24])
        if size!=(1024,1280) or (name=="beauty" and header[25]!=6):
            raise ValueError(f"{view} {name} expected registered 1024 x 1280 PNGs and an RGBA beauty")
        image=bpy.data.images.load(str(path),check_existing=False)
        try:
            # Read the decoded plane, including grayscale depth buffers.
            values=np.empty(len(image.pixels),dtype=np.float32)
            image.pixels.foreach_get(values)
            rgba=values.reshape(size[1],size[0],-1)
            return rgba[:,:,(3 if name=="beauty" else 0)].copy()
        finally:
            bpy.data.images.remove(image)
    alpha=pixels("beauty")
    mask=pixels("mask")
    depth=pixels("depth")
    interior=mask>.95
    exterior=mask<.005
    if not (interior.any() and exterior.any() and (alpha<.005).any() and (alpha>.95).any()):
        raise ValueError(f"{view} alpha or white building mask has no foreground/background separation")
    # Direct illumination, leaf cutouts and glass make the beauty alpha differ at fine edges.
    # Opaque beauty outside the independently rendered mask indicates background geometry.
    spill=float(np.count_nonzero(exterior & (alpha>.95))/max(1,np.count_nonzero(alpha>.95)))
    if spill>.015 or not np.any(interior & (alpha>.95) & (depth>.005)):
        raise ValueError(f"{view} building passes disagree (opaque coverage outside mask {spill:.2%})")
    (folder/"subject.json").write_text(json.dumps({
        "view":view,"beauty":"RGBA","size":[1024,1280],"mask_foreground_fraction":float(interior.mean()),
        "opaque_coverage_outside_mask":spill
    }),encoding="utf-8")
