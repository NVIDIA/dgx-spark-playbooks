"""Generate the editable exterior scene and render its two camera passes on the Station."""
from pathlib import Path
import json
import math
import sys
import bpy
from mathutils import Matrix
sys.path.insert(0,str(Path(__file__).resolve().parent))
from public_geometry import floor_outline

def gpu():
    prefs=bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type="CUDA";prefs.get_devices_for_type("CUDA")
    selected=[d for d in prefs.devices if d.type=="CUDA" and "GB300" in d.name]
    if len(selected)!=1:raise RuntimeError("Expected one CUDA GB300 in Blender")
    for d in prefs.devices:d.use=d.id==selected[0].id
    scene=bpy.context.scene;scene.render.engine="CYCLES";scene.cycles.device="GPU"

def mat(name,rgb,rough=.5,metal=0.,coat=0.):
    m=bpy.data.materials.new(name);m.diffuse_color=(*rgb,1)
    if not m.node_tree:m.use_nodes=True
    b=m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value=(*rgb,1);b.inputs["Roughness"].default_value=rough
    b.inputs["Metallic"].default_value=metal;b.inputs["Coat Weight"].default_value=coat
    return m

def obj(name,data,site=False):
    o=bpy.data.objects.new(name,data);bpy.context.scene.collection.objects.link(o);return o

def loft(name,rings,m,smooth=True):
    n=len(rings[0]);vertices=[v for r in rings for v in r]
    if any(len(r)!=n for r in rings):raise ValueError(name)
    faces=[tuple(reversed(range(n)))]
    for j in range(len(rings)-1):
        a=j*n;faces.extend((a+i,a+(i+1)%n,a+n+(i+1)%n,a+n+i) for i in range(n))
    faces.append(tuple(range(len(vertices)-n,len(vertices))))
    mesh=bpy.data.meshes.new(name);mesh.from_pydata(vertices,[],faces);mesh.update()
    o=obj(name,mesh);o.data.materials.append(m)
    if smooth:
        for p in mesh.polygons[1:-1]:p.use_smooth=True
    return o

def scene_from_data(src,hdr):
    from public_facade import add_mullions, add_terrace_planting
    scene=bpy.context.scene
    glass=mat("Reflective blue glazing",(.16,.30,.36),.13,.72,.8)
    stone=mat("Podium limestone",(.59,.54,.46),.48)
    fins=mat("Champagne anodized aluminium",(.50,.44,.32),.24,.72)
    shopfront=mat("Podium shopfront glazing",(.115,.19,.205),.14,.56,.65)
    bronze=mat("Glazing pressure caps",(.31,.30,.245),.30,.70)
    leaves=mat("Terrace planting",(.092,.155,.060),.83)
    shapes={o["name"]:o for o in json.loads((src/"design.json").read_text())}
    program=json.loads((src/"cad/program.json").read_text())
    podium_shape=shapes["Shared_Occupied_Podium"]
    podium_radii=(podium_shape["rx"],podium_shape["ry"])
    for name,o in shapes.items():
        if o["kind"]=="ellipse_extrusion":
            ring=[(o["rx"]*math.cos(i*math.pi/48),o["ry"]*math.sin(i*math.pi/48)) for i in range(96)]
            levels=[[(x,y,z) for x,y in ring] for z in (o["z"],o["z"]+o["height"])]
        elif "rings" in o:levels=o["rings"]
        else:levels=[o["ring"],[(x,y,z+o["height"]) for x,y,z in o["ring"]]]
        tower=name.startswith("Tower_")
        podium=o["kind"]=="ellipse_extrusion"
        surface=glass if tower else shopfront if podium else fins if o["kind"]=="fair_loft" else stone
        loft(name,levels,surface)
        if tower or podium:
            add_mullions(name,levels,bronze)
        if o["kind"]=="smooth_extrusion":
            add_terrace_planting(name,o["ring"],o["height"],leaves,podium_radii)
    for r in program["levels"]:
        if not r["counted"]:continue
        coords=floor_outline(r,shapes);z=r["elevation_ft"]*.3048
        loft(r["id"]+" slab edge",[[(x,y,h) for x,y in coords] for h in (z,z+.22)],fins)
    # Environment lighting contributes to the glass without painting the camera background.
    world=bpy.data.worlds.new("Diyara city environment")
    scene.world=world
    world.use_nodes=True
    nodes=world.node_tree.nodes
    link=world.node_tree.links.new
    hdr_texture=nodes.new("ShaderNodeTexEnvironment")
    hdr_texture.image=bpy.data.images.load(str(hdr))
    hdr_texture.image.pack()
    indirect=nodes.get("Background")
    link(hdr_texture.outputs["Color"],indirect.inputs["Color"])
    indirect.inputs["Strength"].default_value=.65
    sun=bpy.data.lights.new("Late afternoon sunlight","SUN")
    sun.energy=2.0;sun.color=(1,.82,.63);sun.angle=math.radians(3)
    obj("Late afternoon sunlight",sun).rotation_euler=(math.radians(69),math.radians(-14),math.radians(-58))
    cameras=json.loads((src/"visual/cameras.json").read_text())
    for name in ("hero","ext_se"):
        record=cameras[name]
        camera=bpy.data.cameras.new(name)
        for prop in ("lens","sensor_fit","sensor_width","sensor_height","shift_x","shift_y","clip_start","clip_end"):
            setattr(camera,prop,record["camera_data"][prop])
        view=obj(name,camera)
        view["concept_view"]=name
        view.matrix_world=Matrix(record["camera_world_matrix"])
        if name=="hero":
            scene.camera=view
    scene.render.film_transparent=True
    scene.view_settings.view_transform="Standard"
    scene.view_settings.look="None"
    scene.render.resolution_x=1024;scene.render.resolution_y=1280;scene.render.resolution_percentage=100
    scene.cycles.use_denoising=True;gpu()
    return scene

def render(src,folder,view,samples):
    scene=bpy.context.scene;gpu()
    scene.camera=next(o for o in scene.objects if o.get("concept_view")==view)
    folder.mkdir(parents=True,exist_ok=True)
    scene.render.image_settings.file_format="PNG"
    scene.render.image_settings.color_mode="RGBA"
    scene.render.film_transparent=True
    scene.cycles.samples=samples
    scene.render.filepath=str(folder/"beauty.png")
    bpy.ops.render.render(write_still=True)
    # All camera-visible mesh geometry in this scene belongs to the actual design.
    # Keep camera and geometry identical for beauty, metric depth and the coverage mask.
    passes=bpy.data.materials.new("Diyara data passes")
    if not passes.node_tree:passes.use_nodes=True
    tree=passes.node_tree
    camera=tree.nodes.new("ShaderNodeCameraData")
    depth=tree.nodes.new("ShaderNodeMapRange")
    depth.inputs["From Min"].default_value=115.
    depth.inputs["From Max"].default_value=340.
    depth.inputs["To Min"].default_value=1.
    depth.inputs["To Max"].default_value=0.
    emission=tree.nodes.new("ShaderNodeEmission")
    tree.links.new(camera.outputs["View Z Depth"],depth.inputs["Value"])
    depth_link=tree.links.new(depth.outputs[0],emission.inputs["Color"])
    tree.links.new(emission.outputs[0],tree.nodes.get("Material Output").inputs["Surface"])
    layer=bpy.context.view_layer
    previous=(layer.material_override,scene.world,scene.view_settings.view_transform,
              scene.cycles.samples,scene.cycles.use_denoising,scene.render.filepath)
    try:
        layer.material_override=passes
        scene.world=None
        scene.render.film_transparent=False
        scene.render.image_settings.color_mode="RGB"
        scene.cycles.use_denoising=False
        scene.cycles.samples=4
        scene.view_settings.view_transform="Raw"
        scene.render.filepath=str(folder/"depth.png")
        bpy.ops.render.render(write_still=True)
        tree.links.remove(depth_link)
        emission.inputs["Color"].default_value=(1,1,1,1)
        scene.render.filepath=str(folder/"mask.png")
        bpy.ops.render.render(write_still=True)
    finally:
        (layer.material_override,scene.world,scene.view_settings.view_transform,scene.cycles.samples,
         scene.cycles.use_denoising,scene.render.filepath)=previous
        scene.render.image_settings.color_mode="RGBA"
        scene.render.film_transparent=True
        bpy.data.materials.remove(passes)
    return scene

def build_for_run(src):
    import hashlib
    import os
    assets=Path(__file__).resolve().parent
    downloads=json.loads((assets/"station-downloads.json").read_text(encoding="utf-8"))
    item=next(item for item in downloads["bridge_and_services"] if item.get("id")=="diyara-dusk")
    panorama=Path(os.environ["LOCALAPPDATA"])/"AecLite/cache"/item["file"]
    with panorama.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=item["sha256"]:
            raise ValueError("The installed panorama differs from the pinned Station input.")
    return scene_from_data(src,panorama)
