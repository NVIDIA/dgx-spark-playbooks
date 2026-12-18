"""Run with LibreOffice's bundled python.exe; connect only to this session's named pipe."""
import argparse
import json
from pathlib import Path
import time
import sys
import traceback


def record_failure(kind, error, tb):
    # Capture even an early UNO import failure when launched without a console.
    try:
        if len(sys.argv) == 3 and sys.argv[1] in ("open", "program", "reconcile", "clean"):
            log = Path(sys.argv[2]) / ("calc-" + sys.argv[1] + ".log")
            log.write_text("".join(traceback.format_exception(kind, error, tb)), encoding="utf-8")
    finally:
        sys.__excepthook__(kind, error, tb)


if __name__ == "__main__":
    sys.excepthook = record_failure

from workbook_data import NAMES, program_rows, unit_rows
import uno
from com.sun.star.beans import PropertyValue


def prop(name,value):
    return PropertyValue(name,0,value,0)

def desktop(pipe, timeout=45):
    local=uno.getComponentContext()
    resolver=local.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver",local)
    deadline=time.monotonic()+timeout
    while True:
        try:
            ctx=resolver.resolve("uno:pipe,name="+pipe+";urp;StarOffice.ComponentContext")
            return ctx.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop",ctx)
        except Exception:
            if time.monotonic()>deadline:raise
            time.sleep(.3)

def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["open","program","reconcile","clean"]);p.add_argument("run",type=Path)
    args=p.parse_args();run=args.run;cfg=json.loads((run/"desktop.json").read_text(encoding="utf-8"))
    if args.stage=="open" and cfg.get("discover_calc"):
        pipes=[cfg["pipe"]]
        for previous in sorted(run.parent.glob("show-*/desktop.json"),reverse=True):
            pipe=json.loads(previous.read_text(encoding="utf-8")).get("pipe")
            if pipe and pipe not in pipes and pipe.startswith("aec_"):pipes.append(pipe)
        for pipe in pipes:
            try:desk=desktop(pipe,timeout=.6)
            except Exception:continue
            cfg["pipe"]=pipe
            (run/"desktop.json").write_text(json.dumps(cfg),encoding="utf-8")
            break
        else:raise RuntimeError("Calc is open outside the presenter. Save and close that window before Health.")
    else:
        desk=desktop(cfg["pipe"])
    url=uno.systemPathToFileUrl(str(run/"RFP-program.ods"))
    marker=run.parent.parent/"presentation-calc-blank.json"
    ownership=json.loads(marker.read_text(encoding="utf-8")) if marker.is_file() else {}
    uid=ownership.get("uid") if isinstance(ownership,dict) and ownership.get("pipe")==cfg["pipe"] else None
    docs=desk.getComponents().createEnumeration()
    books=[]
    while docs.hasMoreElements():
        component=docs.nextElement()
        if component is not None and component.supportsService("com.sun.star.sheet.SpreadsheetDocument"):
            books.append(component)
    doc=next((book for book in books if book.URL==url),None)
    blank=next((book for book in books if uid and book.RuntimeUID==uid and not book.URL),None)

    if args.stage in ("open","clean"):
        # Never select a past RFP as the startup document. Only close saved,
        # unmodified workbooks that the presenter created under its own runs.
        previous=[]
        for book in books:
            if book is blank:
                if book.isModified():
                    raise RuntimeError("Save your edits to the untitled Calc workbook before continuing.")
                continue
            path=Path(uno.fileUrlToSystemPath(book.URL)) if book.URL.startswith("file:") else None
            if path is None or path.name!="RFP-program.ods" or path.parent.parent!=run.parent or book.isModified():
                raise RuntimeError("Save and close the other Calc workbook before continuing.")
            previous.append(book)
        if blank is None:
            blank=desk.loadComponentFromURL("private:factory/scalc","_blank",0,())
        if blank is None or blank.URL:
            raise RuntimeError("Calc could not open an untitled workbook.")
        if blank.Sheets.Count != 1 or blank.Sheets.getByIndex(0).queryContentCells(1|2|4|16).Count:
            raise RuntimeError("Calc needs one completely empty sheet at Health.")
        for book in previous:
            book.close(True)
        marker.write_text(json.dumps({"uid":blank.RuntimeUID,"pipe":cfg["pipe"]}),encoding="utf-8")
        blank.getCurrentController().Frame.activate()
        (run/"calc-blank.json").write_text(json.dumps({"untitled":True,"sheets":1,"populated_cells":0}),encoding="utf-8")
        return

    if doc is None:
        if args.stage!="program" or blank is None or blank.isModified():
            raise RuntimeError("The untitled Health workbook was edited or closed. Save your work and restart Health.")
        doc=blank
    ctl=doc.getCurrentController()
    if args.stage=="program":
        sheets=doc.Sheets
        if NAMES[0] not in sheets.ElementNames:
            sheets.getByIndex(0).Name=NAMES[0]
        for index,name in enumerate(NAMES):
            if name not in sheets.ElementNames:
                sheets.insertNewByName(name,index)
            sheet=sheets.getByName(name)
            sheet.getCellRangeByName("A1").String="Diyara Towers | "+name
            sheet.getCellRangeByName("A1").CharHeight=18
            for i,width in enumerate((6200,7000,4300,4200,4200,3500)):
                sheet.Columns.getByIndex(i).Width=width
        if tuple(sheets.ElementNames)!=NAMES:
            raise RuntimeError("Unexpected Calc tabs")
        if not doc.URL:
            doc.storeAsURL(url,(prop("FilterName","calc8"),))
    ctl.Frame.activate()
    if hasattr(ctl.Frame.ContainerWindow,"toFront"):ctl.Frame.ContainerWindow.toFront()
    sheet=doc.Sheets.getByName("Floor Register")
    program=json.loads((run/"program.json").read_text(encoding="utf-8"))
    rows=program["levels"]
    if args.stage=="program":
        facts=json.loads((run/"rfp-extraction.json").read_text())
        for name, headers, records in (
                ("Project Program",("Requirement","RFP value"),program_rows(program)),
                ("Unit Mix",("Unit type","Homes","Net ft² per home","Total net ft²"),unit_rows(program))):
            tab=doc.Sheets.getByName(name)
            ctl.setActiveSheet(tab)
            tab.getCellRangeByName("A2").String="UB-03 | Owner requirements"
            heading=tab.getCellRangeByPosition(0,3,len(headers)-1,3)
            heading.setDataArray((headers,));heading.CellBackColor=0x284A47;heading.CharColor=0xFFFFFF
            tab.getCellRangeByPosition(0,4,len(headers)-1,3+len(records)).setDataArray(tuple(tuple(float(v) if isinstance(v,(int,float)) else v for v in r) for r in records))
            if name=="Unit Mix":
                for i in range(5,5+len(records)):
                    tab.getCellRangeByName(f"D{i}").Formula=f"=B{i}*C{i}"
                end=5+len(records)
                tab.getCellRangeByName(f"A{end}").String="TOTAL"
                for col in "BD":tab.getCellRangeByName(f"{col}{end}").Formula=f"=SUM({col}5:{col}{end-1})"
                doc.calculateAll()
                if tab.getCellRangeByName(f"B{end}").Value!=facts["homes"] or abs(tab.getCellRangeByName(f"D{end}").Value-program["metrics"]["unit_net_sf"])>.1:
                    raise ValueError("Unit mix totals disagree with the RFP")
        sheet.getCellRangeByName("A2").String=f"{facts['homes']} homes | RFP target schedule"
        sheet.getCellRangeByName("A4:F4").setDataArray((("Storey","Zone","RFP area (ft²)","BIM area (ft²)","Difference (ft²)","BIM homes"),))
        heading=sheet.getCellRangeByName("A4:F4");heading.CellBackColor=0x284A47;heading.CharColor=0xFFFFFF
        ctl.setActiveSheet(sheet);ctl.freezeAtPosition(0,4)
        for first in range(0,len(rows),12):
            batch=rows[first:first+12]
            dest=sheet.getCellRangeByPosition(0,4+first,2,3+first+len(batch))
            dest.setDataArray(tuple((r["id"],r["zone"],float(r["area_sf"])) for r in batch))
            ctl.select(dest);time.sleep(.35)
        sheet.getCellRangeByName("A2").String="RFP targets entered | awaiting BIM measurements"
    else:
        floors=json.loads((run/"cad-result.json").read_text())["floors"]
        measured={r["id"]:r["area_sf"] for r in floors}
        if set(measured)!={r["id"] for r in rows}:raise ValueError("Measured and requested storeys differ")
        homes={r["id"]:r["units"] for r in floors}
        for i,r in enumerate(rows,5):
            sheet.getCellRangeByName(f"F{i}").Value=homes[r["id"]]
            sheet.getCellRangeByName(f"D{i}").Value=float(measured[r["id"]])
            sheet.getCellRangeByName(f"E{i}").Formula=f"=D{i}-C{i}"
        sheet.getCellRangeByName("A2").String="RFP targets and fresh BIM measurements"
    end=len(rows)+5
    sheet.getCellRangeByName(f"A{end}").String="TOTAL"
    cols="C" if args.stage=="program" else "CDEF"
    for col in cols:sheet.getCellRangeByName(f"{col}{end}").Formula=f"=SUM({col}5:{col}{end-1})"
    doc.calculateAll()
    expected=sum(r["area_sf"] for r in rows)
    if abs(sheet.getCellRangeByName(f"C{end}").Value-expected)>.1:raise ValueError("Calc target total disagrees with RFP")
    if args.stage=="reconcile" and abs(sheet.getCellRangeByName(f"D{end}").Value-sum(measured.values()))>.1:
        raise ValueError("Calc measured total disagrees with BIM")
    if args.stage=="reconcile" and abs(sheet.getCellRangeByName(f"F{end}").Value-program["metrics"]["units"])>.1:
        raise ValueError("Measured home count disagrees with the RFP")
    ctl.setActiveSheet(sheet);ctl.select(sheet.getCellRangeByName("A5"));doc.store()

if __name__=="__main__":main()
