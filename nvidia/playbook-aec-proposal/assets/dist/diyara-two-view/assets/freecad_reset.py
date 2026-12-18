"""Reset the visible FreeCAD workspace after an attended issue."""
import json
from pathlib import Path


def reset(run):
    import FreeCAD as App
    import FreeCADGui as Gui

    root = Path(run).resolve()
    owned = {root / "A-104.FCStd", root / "bim_live_01/Diyara_Tower_BIM.FCStd",
             root / "drawings_live_01/Diyara_Tower_Drawings.FCStd"}
    docs = [doc for doc in App.listDocuments().values()
            if doc.FileName and Path(doc.FileName).resolve() in owned]
    close_names = []
    retained = []
    for doc in docs:
        gui_doc = Gui.getDocument(doc.Name)
        if gui_doc.getInEdit() is not None:
            raise RuntimeError("Finish the active edit in " + doc.Label + " and retry clean slate.")
        # FreeCAD tracks unsaved edits on the GUI document. The main window can
        # belong to another view and isTouched() describes pending recomputes.
        if gui_doc.Modified:
            retained.append(doc.Label)
        else:
            close_names.append(doc.Name)
    for name in close_names:
        App.closeDocument(name)
    blank = show_blank_view() if App.listDocuments() else None
    receipt = {"closed": close_names, "retained_modified": retained, "blank_document": blank}
    (root / "freecad-reset.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    if retained:
        App.Console.PrintMessage("Clean slate kept modified documents open: " + ", ".join(retained) + "\n")

def show_blank_view():
    """Activate one empty presentation document while keeping the user's documents open."""
    import FreeCAD as App
    import FreeCADGui as Gui
    current = App.ActiveDocument
    if current and Gui.getDocument(current.Name).getInEdit() is not None:
        raise RuntimeError("Finish the active edit before preparing the FreeCAD viewport.")
    blank = getattr(App, "_aec_lite_blank_doc", None)
    if blank not in App.listDocuments() or App.getDocument(blank).Objects:
        blank = App.newDocument("AecBlank").Name
        App._aec_lite_blank_doc = blank
    App.setActiveDocument(blank)
    return blank
