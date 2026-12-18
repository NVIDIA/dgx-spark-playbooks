"""Issue the measured floor register in Calc and print the formal two-view proposal."""
import html
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import workbook_data
from xml.etree import ElementTree as ET
from zipfile import ZipFile

NS={k:"urn:oasis:names:tc:opendocument:xmlns:"+k+":1.0" for k in ("office","table","text")}
for key,value in NS.items():ET.register_namespace(key,value)
def tag(k,name):return "{"+NS[k]+"}"+name


def register(run,floors,calc):
    root=ET.Element(tag("office","document"),{tag("office","version"):"1.3",
        tag("office","mimetype"):"application/vnd.oasis.opendocument.spreadsheet","xmlns:of":"urn:oasis:names:tc:opendocument:xmlns:of:1.2"})
    book=ET.SubElement(ET.SubElement(root,tag("office","body")),tag("office","spreadsheet"))
    def tab(name):
        return ET.SubElement(book,tag("table","table"),{tag("table","name"):name})
    program=json.loads((run/"program.json").read_text(encoding="utf-8"))
    sheet=tab("Project Program")
    def row(values,formulas=None):
        line=ET.SubElement(sheet,tag("table","table-row"))
        for idx,value in enumerate(values):
            attrs={tag("office","value-type"):"string"}
            if isinstance(value,(int,float)):
                attrs={tag("office","value-type"):"float",tag("office","value"):str(value)}
            if formulas and idx in formulas:attrs[tag("table","formula")]="of:="+formulas[idx]
            cell=ET.SubElement(line,tag("table","table-cell"),attrs)
            ET.SubElement(cell,tag("text","p")).text=str(value)
    for item in workbook_data.program_rows(program):row(item)
    sheet=tab("Floor Register")
    row(["Storey","Zone","Gross footprint (SF)","Homes","Above grade (SF)","Below grade (SF)"])
    for i,f in enumerate(floors,2):
        area=f["area_sf"]
        row([f["id"],f["zone"],area,f["units"],area if f["counted"] else 0,0 if f["counted"] else area])
    sums=[sum(f["area_sf"] for f in floors),sum(f["units"] for f in floors),
          sum(f["area_sf"] for f in floors if f["counted"]),sum(f["area_sf"] for f in floors if not f["counted"])]
    row(["TOTAL","",*sums],{i:f"SUM([.{c}2:.{c}{len(floors)+1}])" for i,c in enumerate("CDEF",2)})
    sheet=tab("Unit Mix")
    row(["Unit type","Homes","Net area per home (ft²)","Total net area (ft²)"])
    for i, unit in enumerate(workbook_data.unit_rows(program),2):
        row(unit,{3:f"[.B{i}]*[.C{i}]"})
    fods=run/"floor-register.fods"
    ET.ElementTree(root).write(fods,encoding="utf-8",xml_declaration=True)
    with tempfile.TemporaryDirectory(prefix="diyara-calc-",ignore_cleanup_errors=True) as profile:
        subprocess.run([str(calc),"-env:UserInstallation="+Path(profile).as_uri(),"--headless","--convert-to","ods","--outdir",str(run),str(fods)],check=True,timeout=90)
    with ZipFile(run/"floor-register.ods") as z:
        contents=ET.fromstring(z.read("content.xml"))
        sheets={table.get(tag("table","name")):table for table in contents.findall(".//table:table",NS)}
        if set(sheets)!=set(workbook_data.NAMES):
            raise ValueError("Calc workbook is missing a required coordination sheet")
        rows=sheets["Floor Register"].findall("table:table-row",NS)
        last=next(line for line in rows if "".join(line.itertext()).startswith("TOTAL"))
        cells=last.findall("table:table-cell",NS)[2:6]
        if len(cells)!=4 or any(not c.get(tag("table","formula")) or
                not math.isclose(float(c.get(tag("office","value"),"nan")),v,abs_tol=.05) for c,v in zip(cells,sums)):
            raise ValueError("Calc did not retain the four measured totals")
    return sums


def locate(name,relative):
    candidates=[Path(os.environ[k])/relative for k in ("ProgramFiles","ProgramFiles(x86)") if k in os.environ]
    return next((str(p) for p in candidates if p.is_file()),None) or shutil.which(name) or name

def issue(run,mode, *, attended=False):
    if mode=="Live":
        from original_images import VIEWS, require_live_image
        for view in VIEWS:
            require_live_image(run/"gallery"/view)
    cad=json.loads((run/"cad-result.json").read_text())
    floors=cad["floors"]
    if len(floors)!=98 or len({f["id"] for f in floors})!=98:raise ValueError("Invalid floor register")
    if attended:
        with ZipFile(run/"RFP-program.ods") as archive:
            content=ET.fromstring(archive.read("content.xml"))
        sheets=content.findall(".//table:table",NS)
        if tuple(t.get(tag("table","name")) for t in sheets)!=workbook_data.NAMES:
            raise ValueError("The live Calc workbook does not contain the three RFP sheets")
        shutil.copyfile(run/"RFP-program.ods",run/"floor-register.ods")
        totals=workbook_data.totals(floors)
    else:
        totals=register(run,floors,locate("soffice.exe","LibreOffice/program/soffice.exe"))
    for actual,target in zip(totals,(519000,320,459000,60000)):
        if not math.isclose(actual,target,abs_tol=1):raise ValueError(f"RFP and measured schedule disagree: {actual} vs {target}")
    marks={"Live":"Fresh Blender and ComfyUI image","Reference":"Approved archived image"}
    vals=dict(CAPTION=marks[mode],GROSS=f"{totals[0]:,.0f}",UNITS=str(totals[1]),ABOVE=f"{totals[2]:,.0f}",
              BELOW=f"{totals[3]:,.0f}",COLS=str(cad["ifc"]["IfcColumn"]),BEAMS=str(cad["ifc"]["IfcBeam"]))
    template=Path(__file__).with_name("proposal.html").read_text(encoding="utf-8")
    vals["FRAME"]=("IFC4 readback identifies "+vals["COLS"]+" columns and "+vals["BEAMS"]+" beams."
                   if cad.get("separate_frame_included",True) else "The architectural model includes the cores, floor plates and curtain walls.")
    from drawing_review import issued_codes
    codes=issued_codes(run)
    titles=("Ground floor and public arrival","West elevation","Section through the shared podium",
            "Office floors and amenity","Typical residential levels","Crown and roof geometry","Site and setbacks")
    rows=[]
    for code,title in zip((c for c in codes if c.startswith("DW-")),titles):
        if not (run/"drawings_live_01"/(code+".pdf")).is_file():
            raise FileNotFoundError("Missing issued drawing "+code)
        rows.append(f'<tr><td>{title}</td><td><a href="drawings_live_01/{code}.pdf">{code}</a></td></tr>')
    level_row=('<tr><td><a href="A-104.pdf">Tower A level 04 plan</a></td><td>A4 PDF</td></tr>'
               if "A-104" in codes else "")
    template=template.replace("{{DRAWING_ROWS}}","".join(rows)).replace("{{LEVEL_PLAN_ROW}}",level_row)
    for key,value in vals.items():template=template.replace("{{"+key+"}}",html.escape(value))
    out=run/"proposal.html"
    out.write_text(template,encoding="utf-8")
    if attended:
        return  # The visible proposal tab prints the PDF in the same Edge session.
    edge=locate("msedge.exe","Microsoft/Edge/Application/msedge.exe")
    candidate=run/"proposal-print.pdf"
    if candidate.exists():candidate.unlink()
    with tempfile.TemporaryDirectory(prefix="diyara-print-",ignore_cleanup_errors=True) as profile:
        subprocess.run([edge,"--headless","--disable-extensions","--disable-background-networking","--no-first-run",
                  "--user-data-dir="+profile,"--no-pdf-header-footer","--print-to-pdf="+str(candidate),out.as_uri()],
                   capture_output=True,check=True,timeout=90)
    blob=candidate.read_bytes()
    if not blob.startswith(b"%PDF-") or b"%%EOF" not in blob[-1024:]:raise ValueError("Edge PDF did not finish")
    candidate.replace(run/"proposal.pdf")
