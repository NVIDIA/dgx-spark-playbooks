"""Build the public two-view BIM and drawings inside FreeCAD's signed-in GUI."""
import json
import runpy
import time
from pathlib import Path
import FreeCAD as App
import FreeCADGui as Gui
import Part
import ifcopenshell
import ifcopenshell.api
from public_geometry import allocations, floor_outline

def _build(run,src,write):
    start=time.monotonic()
    events=[]
    def stage(label):
        events.append(dict(stage=label,seconds=round(time.monotonic()-start,2)))
        write(run/"live-progress.json",events)
        Gui.updateGui()
    program=json.loads((run/"program.json").read_text())
    shapes={op["name"]:op for op in json.loads((src/"design.json").read_text())}
    homes=allocations(program)
    doc=App.newDocument("DiyaraPublic")
    doc.Label="Diyara Towers | UB-03"
    v=App.Vector
    def face(points,z):
        pts=[v(x*1000,y*1000,z*1000) for x,y in points]
        return Part.Face(Part.makePolygon(pts+[pts[0]]))
    def native(container,name,shape,col,kind):
        obj=doc.addObject("Part::Feature",kind)
        obj.Label=name; obj.Shape=shape
        obj.addProperty("App::PropertyString","IfcClass","BIM");obj.IfcClass=kind
        container.addObject(obj)
        obj.ViewObject.ShapeColor=col
        return obj
    stage("Build the podium and both tower masses")
    study=doc.addObject("App::DocumentObjectGroup","Massing")
    from west_elevation import native_profiles
    mass_profiles=[]; band_profiles=[]; floor_rims=[]
    def wire(ring):
        points=[v(float(x),float(y),float(z)) for x,y,z in ring]
        return Part.makePolygon(points+[points[0]])
    podium_op=shapes["Shared_Occupied_Podium"]
    podium_profiles=native_profiles(podium_op);mass_profiles.append(podium_profiles)
    native(study,"Shared podium mass",Part.Face(wire(podium_profiles[0])).extrude(v(0,0,podium_op["height"]*1000)),(.66,.65,.59),"IfcBuildingElementProxy")
    for key in ("A","B"):
        profiles=native_profiles(shapes["Tower_"+key]);mass_profiles.append(profiles)
        wires=[wire(ring) for ring in profiles]
        native(study,"Tower "+key+" mass",Part.makeLoft(wires,True,True),(.50,.67,.72),"IfcBuildingElementProxy")
    doc.recompute()
    Gui.activeDocument().activeView().viewAxonometric();Gui.activeDocument().activeView().fitAll();Gui.updateGui()
    for item in study.Group:item.ViewObject.hide()
    study.ViewObject.hide()
    model=ifcopenshell.file(schema="IFC4")
    def api(action,**kw):return ifcopenshell.api.run(action,model,**kw)
    def root(kind,name):return api("root.create_entity",ifc_class=kind,name=name)
    project=root("IfcProject","Diyara UB-03")
    api("unit.assign_unit",units=[api("unit.add_si_unit",unit_type=k) for k in ("LENGTHUNIT","AREAUNIT","VOLUMEUNIT")])
    ctx=api("context.add_context",context_type="Model")
    body=api("context.add_context",context_type="Model",context_identifier="Body",target_view="MODEL_VIEW",parent=ctx)
    site=root("IfcSite","Diyara site");building=root("IfcBuilding","Diyara Towers")
    def link(parent,child):api("aggregate.assign_object",products=[child],relating_object=parent)
    link(project,site);link(site,building)
    def product(kind,name,shape,level):
        obj=root(kind,name)
        if kind=="IfcSpace":link(level,obj)
        else:api("spatial.assign_container",products=[obj],relating_structure=level)
        verts,tris=shape.tessellate(2.)
        rep=api("geometry.add_mesh_representation",context=body,vertices=[[(p.x/1000,p.y/1000,p.z/1000) for p in verts]],faces=[list(tris)])
        api("geometry.assign_representation",product=obj,representation=rep)
    floors=[];plans={};slabs=[];groups={};cores=[];glazing=[]
    stage("Form 98 storeys and floor slabs")
    for row in program["levels"]:
        key=row["id"];z=row["elevation_ft"]*.3048;outline=floor_outline(row,shapes)
        f=face(outline,z);solid=f.extrude(v(0,0,220))
        if row["counted"]:
            floor_rims.append([tuple(vertex.Point) for vertex in f.OuterWire.OrderedVertexes])
        group=doc.addObject("App::DocumentObjectGroup","Storey");group.Label=key
        level=root("IfcBuildingStorey",key);level.Elevation=z;link(building,level)
        obj=native(group,key+" slab",solid,(.72,.73,.70),"IfcSlab");product("IfcSlab",key+" slab",solid,level)
        measured=f.Area/92903.04
        if abs(measured-row["area_sf"])>.05:raise ValueError(key+" slab area")
        floors.append(dict(id=key,zone=row["zone"],area_sf=measured,units=homes[key],counted=row["counted"]))
        plans[key]=[f.OuterWire];slabs.append(obj);groups[key]=(group,level,outline,z)
        if len(slabs)%12==0:doc.recompute();Gui.updateGui()
    stage("Build cores and 320 concept apartment allocations")
    for row in program["levels"]:
        key=row["id"];group,level,outline,z=groups[key];h=row["height_ft"]*304.8
        cx=sum(x for x,y in outline)/len(outline);cy=sum(y for x,y in outline)/len(outline)
        def rect(w,d):
            return face([(cx-w,cy-d),(cx+w,cy-d),(cx+w,cy+d),(cx-w,cy+d)],z)
        outer=rect(3,4);core=outer.cut(rect(2.75,3.75)).extrude(v(0,0,h))
        cores.append(core)
        native(group,key+" core",core,(.61,.60,.56),"IfcWall");product("IfcWall",key+" core",core,level)
        plans[key].append(outer.OuterWire)
        count=homes[key]
        for j in range(count):
            a=j*len(outline)//count;b=(j+1)*len(outline)//count
            sector=[(cx,cy)]+(outline+[outline[0]])[a:b+1]
            footprint=face(sector,z).cut(outer)
            shape=footprint.extrude(v(0,0,h-220))
            if shape.isNull() or shape.Volume<=0:raise ValueError("Empty apartment "+key)
            name=f"{key} apartment {j+1}"
            native(group,name,shape,(.77,.73,.65),"IfcSpace").ViewObject.hide()
            product("IfcSpace",name,shape,level)
            plans[key].extend(footprint.Wires)
    stage("Wrap the floor-by-floor envelope and add the planted terraces")
    for row in program["levels"]:
        if not row["counted"]:continue
        key=row["id"];group,level,outline,z=groups[key]
        cx=sum(x for x,y in outline)/len(outline);cy=sum(y for x,y in outline)/len(outline)
        inner=[(cx+.992*(x-cx),cy+.992*(y-cy)) for x,y in outline]
        shell=face(outline,z+.22).cut(face(inner,z+.22)).extrude(v(0,0,row["height_ft"]*304.8-220))
        obj=native(group,key+" glazing",shell,(.29,.52,.63),"IfcCurtainWall");obj.ViewObject.Transparency=65
        glazing.append(shell)
        product("IfcCurtainWall",key+" glazing",shell,level)
    podium,level,_,_=groups["P1"]
    for op in shapes.values():
        if op["kind"] not in ("smooth_extrusion","fair_loft"):continue
        profiles=native_profiles(op);band_profiles.append(profiles)
        if op["kind"]=="smooth_extrusion":
            shape=Part.Face(wire(profiles[0])).extrude(v(0,0,op["height"]*1000));kind="IfcSlab"
        else:
            shape=Part.makeLoft([wire(ring) for ring in profiles],True,True);kind="IfcBuildingElementProxy"
        native(podium,op["name"],shape,(.77,.72,.62),kind);product(kind,op["name"],shape,level)
    stage("Issue and reopen the IFC4 model")
    dest=run/"bim_live_01";dest.mkdir()
    doc.recompute();Gui.activeDocument().activeView().fitAll();Gui.updateGui()
    doc.saveAs(str(dest/"Diyara_Tower_BIM.FCStd"))
    path=dest/"Diyara_Tower_BIM.ifc";model.write(str(path))
    verify=ifcopenshell.open(str(path))
    counts={k:len(verify.by_type(k)) for k in ("IfcBuildingStorey","IfcSlab","IfcSpace","IfcWall","IfcCurtainWall","IfcColumn","IfcBeam")}
    if verify.schema!="IFC4" or (counts["IfcBuildingStorey"],counts["IfcSlab"],counts["IfcSpace"])!=(98,101,320):raise ValueError(str(counts))
    # The FreeCAD process can outlive upgrades to the installed playbook.
    issue = runpy.run_path(str(Path(__file__).with_name("public_sheets.py")))["issue"]
    stage("Issue three model-derived coordination drawings")
    issued = issue(run,plans,[obj.Shape for obj in slabs],cores,[obj.Shape for obj in study.Group],glazing,(mass_profiles,band_profiles,floor_rims),stage)
    write(run/"cad-result.json",dict(state="complete",schema=verify.schema,ifc=counts,floors=floors,drawing_codes=issued,separate_frame_included=False,analysis_performed=False,elapsed_seconds=time.monotonic()-start))
