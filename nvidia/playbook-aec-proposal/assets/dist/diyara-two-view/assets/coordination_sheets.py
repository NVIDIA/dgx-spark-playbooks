"""Seven A2 coordination sheets from the fresh FreeCAD extraction, in millimetres."""
import json
from pathlib import Path

import TechDrawGui

from sheet_layout import ACCENT, INK, write_sheet

def plan(data,key):
    p=data["plans"][key]
    return [(p["outline"],INK)]+[(r["paths"],ACCENT if r["kind"]=="Wall" else "#63808a") for r in p["objects"]]

def generate(builder):
    from scripts import ub02_drawing_source as native
    directory=builder.run/"drawings_live_01"
    source=Path(native.extract(builder))
    d=json.loads(source.read_text())
    bounds=d["site"]["buildable_bounds_m"]
    x0,y0,x1,y1=[v*1000 for v in bounds]
    footprint=d["plans"]["P1"]["outline"]
    # The archive defines its own parcel origin and setbacks.
    site=builder.concept["site"]
    ox,oy = (v*304.8 for v in site["local_origin_in_parcel_ft"])
    parcel=(-ox,-oy,site["width_m"]*1000-ox,site["depth_m"]*1000-oy)
    def rectangle(x0,y0,x1,y1):
        return [[[x0,y0],[x1,y0],[x1,y1],[x0,y1],[x0,y0]]]
    site_layers=[(footprint,INK),(rectangle(x0,y0,x1,y1),ACCENT),(rectangle(*parcel),"#718593")]
    specs=[
        ("Ground floor and public arrival",[("Podium level 01",plan(d,"P1"))]),
        ("West elevation",[("West elevation",[(d["west"],INK),(d["west_sculpture"],ACCENT)])]),
        ("Section through the shared podium",[("Section through both cores",[(d["section"],INK),(d["section_core_walls"],ACCENT)])]),
        ("Office floors and shared amenity",[(k,plan(d,k)) for k in ("P2","P3")]),
        ("Typical residential levels",[(k,plan(d,k)) for k in ("A4","B4")]),
        ("Crown and roof geometry",[("Tower "+k,[(d["roof"][k],INK)]) for k in ("A","B")]),
        ("Site and setbacks",[("Parcel, buildable footprint and occupied podium",site_layers)])]
    for number,(title,panels) in enumerate(specs,1):
        code=f"DW-{number:02}"
        path=write_sheet(directory,code,title,panels)
        name=native.add_sheet(builder,path,code)
        pdf=directory/(code+".pdf")
        TechDrawGui.exportPageAsPdf(builder.drawing_doc.getObject(name),str(pdf))
        if not pdf.read_bytes().startswith(b"%PDF-"):raise ValueError("Failed TechDraw export "+code)
    native.save(builder)
