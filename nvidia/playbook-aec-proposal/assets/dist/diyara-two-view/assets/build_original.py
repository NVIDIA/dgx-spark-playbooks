"""Run inside the signed-in FreeCAD GUI. The archive supplies input geometry only."""
import json
import sys
import time
import traceback
from math import isclose
from unittest.mock import patch
from pathlib import Path

import FreeCAD as App
import FreeCADGui as Gui
import Part
import TechDrawGui


def write(path, data):
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def massing(builder, run):
    doc = builder.doc
    ops = json.loads((run / "rhino-spec.json").read_text())["operations"]
    study = doc.addObject("App::DocumentObjectGroup", "ProceduralMassing")
    for op in ops:
        if op["kind"] == "ellipse_extrusion":
            curve = Part.Ellipse(App.Vector(0, 0, op["z"] * 1000), op["rx"] * 1000, op["ry"] * 1000)
            shape = Part.Face(Part.Wire([curve.toShape()])).extrude(App.Vector(0, 0, op["height"] * 1000))
        elif op["kind"] == "smooth_loft":
            rings = op["rings"]
            indices = sorted({0, len(rings) - 1, *range(0, len(rings), 4)})
            profiles = []
            for i in indices:
                curve = Part.BSplineCurve()
                points = [App.Vector(*(n * 1000 for n in xyz)) for xyz in rings[i]]
                curve.interpolate(Points=points, PeriodicFlag=True)
                profiles.append(Part.Wire([curve.toShape()]))
            shape = Part.makeLoft(profiles, True, False)
        else:
            continue
        if shape.isNull() or not shape.Solids or shape.Volume <= 0:
            raise ValueError("Unable to make solid for " + op["name"])
        obj = doc.addObject("Part::Feature", "Massing_" + op["name"])
        obj.Shape = shape
        study.addObject(obj)
        obj.ViewObject.ShapeColor = (.65, .78, .82)
        obj.ViewObject.DisplayMode = "Flat Lines"
        doc.Label = "01  Massing | " + op["name"]
        doc.recompute([obj])
        Gui.activeDocument().activeView().viewAxonometric()
        Gui.activeDocument().activeView().fitAll()
        Gui.updateGui()
    Gui.activeDocument().activeView().saveImage(str(run / "massing.png"), 1100, 950, "Current")
    return study


def plan_sheet(b, run):
    drawing = App.newDocument("DiyaraDrawing")
    page = drawing.addObject("TechDraw::DrawPage", "TypicalResidentialPlan")
    template = drawing.addObject("TechDraw::DrawSVGTemplate", "PlanTitleBlock")
    template.Template = str(Path(App.getResourceDir()) / "Mod/TechDraw/Templates/ISO/A4_Landscape_ISO5457_minimal.svg")
    page.Template = template
    page.Scale = 1 / 200
    view = drawing.addObject("TechDraw::DrawViewPart", "LevelA4Plan")
    floor = b.levels["A4"]
    # Cut at one metre so the slab top cannot occlude the core walls and columns.
    wires = []
    for obj in floor.Group:
        kind = getattr(obj, "IfcType", "")
        if kind == "Slab":
            wires.append(b.faces["A4"].OuterWire)
        elif kind in ("Wall", "Column"):
            wires.extend(obj.Shape.slice(App.Vector(0, 0, 1), b.faces["A4"].CenterOfMass.z + 1000))
    if len(wires) < 3:
        raise ValueError("A4 BIM section lacks expected core or column geometry")
    cut = drawing.addObject("Part::Feature", "A4SectionGeometry")
    cut.Label = "Tower A level 4 | BIM section at 1 m"
    cut.Shape = Part.makeCompound(wires)
    cut.ViewObject.Visibility = False
    view.Source = [cut]
    view.Direction = App.Vector(0, 0, 1)
    view.XDirection = App.Vector(1, 0, 0)
    view.ScaleType = "Page"
    page.addView(view)
    view.X, view.Y = 142, 123
    drawing.recompute([cut, view, page])
    Gui.activeDocument().getObject(page.Name).show()
    deadline = time.monotonic() + 90
    while len(view.getVisibleEdges()) < 3 and time.monotonic() < deadline:
        Gui.updateGui()
        time.sleep(.025)
    if len(view.getVisibleEdges()) < 3:
        raise RuntimeError("TechDraw projection did not complete")
    fields = dict(template.EditableTexts)
    values = {"title":"Tower A | Typical level 04", "document_type":"Concept BIM plan",
              "drawing_number":"A-104", "creator":"AEC Lite contributors", "scale":"1 : 200",
              "revision_index":"UB-03", "sheet_number":"1 / 1", "approval_person":"-",
              "legal_owner_1":"", "legal_owner_2":"", "legal_owner_3":""}
    fields.update({key:value for key,value in values.items() if key in fields})
    template.EditableTexts = fields
    drawing.recompute([template,page])
    Gui.updateGui()
    pdf = run / "A-104.pdf"
    TechDrawGui.exportPageAsPdf(page, str(pdf))
    blob = pdf.read_bytes()
    if not blob.startswith(b"%PDF-") or b"%%EOF" not in blob[-1024:]:
        raise ValueError("Invalid TechDraw PDF")
    drawing.saveAs(str(run / "A-104.FCStd"))
    return len(view.getVisibleEdges())


def main(run, presentation=False):
    from floor_area import area
    from ir import native_area
    from scripts.ub02_bim_live import Builder
    from scripts import ub02_bim_finish as finish
    import ifcopenshell

    started = time.monotonic()
    events = []
    def progress(stage):
        events.append({"stage":stage,"seconds":round(time.monotonic() - started, 2)})
        write(run / "live-progress.json", events)
        App.Console.PrintMessage(stage + "\n")
        Gui.updateGui()

    progress("Import original STEP and bind the archived RFP")
    b = Builder(run)
    if presentation:
        b.redraw_budget.interval = 8.0
        # Select zero nominal frame members in this run's in-memory work list.
        b.graph = dict(b.graph, members=[])
    # Exercise the same trimmed STEP face, core intersection and hole subtraction
    # as the space allocator, before spending time on the 2,036 frame solids.
    progress("Check native floor and core areas on Tower A level 04")
    row = next(row for row in b.spec["levels"] if row["id"] == "A4")
    floor = b.floor_face(row)
    tower = next(t for t in b.concept["towers"] if t["zone"] == "A")
    core = b.rectangle(tower["center_x"]*1000, tower["center_y"]*1000,
                       6000, 8000, row["elevation_ft"]*304.8)
    gross, error = area(floor)
    intersection, _ = area(core.common(floor))
    remaining, _ = area(floor.cut(core))
    if not (isclose(intersection, 48000000, rel_tol=0, abs_tol=.1)
            and isclose(gross, remaining + intersection, rel_tol=0, abs_tol=.1)
            and abs(gross/92903.04 - row["area_sf"]) < .05):
        raise ValueError(f"A4 floor-area check failed: gross {gross}, core {intersection}, remainder {remaining}")
    write(run/"area-check.json", {"floor":"A4","gross_sf":gross/92903.04,
          "core_mm2":intersection,"remainder_mm2":remaining,"estimated_relative_error":error})
    progress("Generate podium and unequal tower lofts")
    study = massing(b,run)
    for item in study.Group:
        item.ViewObject.Visibility = False
    study.ViewObject.Visibility = False
    progress("Construct 98 storeys and slabs")
    while b.index < len(b.spec["levels"]):
        b.next_level()
    if b.graph["members"]:
        progress("Construct provisional frame members")
        while b.frame_index < len(b.graph["members"]):
            b.frame_batch(80)
    progress("Build cores and 320 apartment allocations")
    # This archived builder imports ir.native_area.area inside each space operation.
    measurements = {"calls": 0, "seconds": 0.0}
    def measured_area(shape, *args, **kwargs):
        tick = time.perf_counter()
        result = area(shape, *args, **kwargs)
        measurements["calls"] += 1
        measurements["seconds"] += time.perf_counter() - tick
        return result

    before_recompute = b.performance["recompute_seconds"]
    before_redraw = b.redraw_budget.report()["seconds"]
    before_spaces = time.perf_counter()
    with patch.object(native_area, "area", measured_area):
        while b.space_index < len(b.spec["levels"]):
            b.next_spaces()
    space_profile = {"elapsed_seconds": time.perf_counter()-before_spaces,
                     "area_measurement": measurements,
                     "recompute_seconds": b.performance["recompute_seconds"]-before_recompute,
                     "redraw_including_recompute_seconds": b.redraw_budget.report()["seconds"]-before_redraw}
    progress("Build floor-by-floor envelope, terraces and border bands")
    for ix in range(len(b.spec["levels"])):
        finish.envelope(b, ix)
    finish.ornaments(b)
    finish.clip_crowns(b)
    progress("Save the native BIM and export IFC4")
    from ir.freecad_save_options import native_save_options
    from ir.freecad_native_package import normalize_empty_shapes
    from ir.concept_recovery import digest
    b.ensure()
    b.flush()
    b.doc.recompute()
    b.doc.Label = "Diyara UB-03 | Architectural BIM" if presentation else "Diyara UB-03 | Concept BIM | Nominal frame"
    native = b.dest / "Diyara_Tower_BIM.FCStd"
    with native_save_options(App):
        b.doc.saveAs(str(native))
    normalize_empty_shapes(native)
    write(b.dest / "expected.json", {"native_sha256":digest(native),"products":b.native_expected})
    ifc_path = finish.export(b)
    progress("Extract elevations, sections and plans for seven A2 TechDraw sheets")
    from coordination_sheets import generate
    generate(b)
    progress("Generate and show the BIM plan in TechDraw")
    edges = plan_sheet(b, run)
    model = ifcopenshell.open(ifc_path)
    counts = {kind:len(model.by_type(kind)) for kind in ("IfcBuildingStorey","IfcSlab","IfcColumn","IfcBeam","IfcSpace","IfcCurtainWall")}
    expected_counts = {"IfcBuildingStorey":98,"IfcSlab":101,"IfcColumn":1212,"IfcBeam":824,"IfcSpace":627,"IfcCurtainWall":96}
    if presentation:expected_counts.update(IfcColumn=0,IfcBeam=0)
    if model.schema != "IFC4" or counts != expected_counts:
        raise ValueError(f"IFC readback disagrees with UB-03: {counts}")
    identifiers = [entity.GlobalId for entity in model.by_type("IfcRoot")]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Duplicate IFC global identities")
    floors = [{"id":r["id"],"zone":r["zone"],"area_sf":area(b.faces[r["id"]])[0]/92903.04,
               "units":len(r["units"]),"counted":r["counted"]} for r in b.spec["levels"]]
    progress("Completed fresh BIM, drawing and IFC readback")
    write(run/"cad-result.json",{"state":"complete","ifc":counts,"schema":model.schema,"floors":floors,
          "performance":dict(b.performance, redraw=b.redraw_budget.report()),
          "space_construction":space_profile,
          "drawing_edges":edges,"separate_frame_included":not presentation,"analysis_performed":False,"elapsed_seconds":time.monotonic()-started})

if __name__=="__main__":
    directory = Path(RUN_DIRECTORY)
    sys.path.insert(0, str(Path(INPUT_DIRECTORY)/"runtime"))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from presentation_notifications import during_build
    with during_build(directory):
        try:
            source = Path(INPUT_DIRECTORY)
            if (source/"public-design.json").is_file():
                import runpy
                builder=runpy.run_path(str(Path(__file__).with_name("public_cad.py")))
                builder["_build"](directory,source,write)
            else:
                main(directory, globals().get("PRESENTATION_MODE",False))
        except Exception:
            detail=traceback.format_exc()
            write(directory/"cad-result.json", {"state":"failed","detail":detail})
            App.Console.PrintError(detail)
            Gui.updateGui()
