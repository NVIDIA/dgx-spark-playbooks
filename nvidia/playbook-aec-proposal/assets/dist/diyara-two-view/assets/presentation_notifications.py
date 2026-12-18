"""Temporarily quiet notification toasts and capture diagnostics for this FreeCAD build."""
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import json

def hide_console_panels():
    """Apply and save the two View > Panels choices for the presenter."""
    import FreeCAD as App
    import FreeCADGui as Gui
    from PySide import QtWidgets

    window = Gui.getMainWindow()
    prefs = App.ParamGet("User parameter:BaseApp/MainWindow/DockWindows")
    for name, key in (("Python console", "Std_PythonView"), ("Report view", "Std_ReportView")):
        dock = window.findChild(QtWidgets.QDockWidget, name)
        if dock is not None:
            dock.hide()
        prefs.SetBool(key, False)
    App.saveParameter()


def record(path,kind,title,message):
    with path.open("a",encoding="utf-8") as f:
        f.write(json.dumps({"utc":datetime.now(timezone.utc).isoformat(),"kind":kind,
                            "title":str(title),"message":str(message)[:4000]},ensure_ascii=False)+"\n")

@contextmanager
def during_build(run):
    import FreeCAD as App
    import FreeCADGui as Gui
    from PySide import QtCore,QtGui,QtWidgets
    prefs=App.ParamGet("User parameter:BaseApp/Preferences/NotificationArea")
    key="NonIntrusiveNotificationsEnabled"
    existed=any(row[1]==key for row in (prefs.GetContents() or ()))
    previous=prefs.GetBool(key,True)
    path=Path(run)/"freecad-messages.jsonl"
    app=QtWidgets.QApplication.instance()
    class DialogRecorder(QtCore.QObject):
        def eventFilter(self,obj,event):
            if event.type()==QtCore.QEvent.Show and isinstance(obj,QtWidgets.QDialog):
                labels=[w.text() for w in obj.findChildren(QtWidgets.QLabel) if w.text().strip()]
                record(path,"dialog",obj.windowTitle()," ".join(labels))
            return False
    recorder=DialogRecorder()
    dock=Gui.getMainWindow().findChild(QtWidgets.QDockWidget,"Report view")
    editor=None
    if dock:
        editor=dock.findChild(QtWidgets.QTextEdit) or dock.findChild(QtWidgets.QPlainTextEdit)
    def changed(pos,removed,added):
        if not added:return
        doc=editor.document();end=min(doc.characterCount()-1,pos+added)
        if end<=pos:return
        cursor=QtGui.QTextCursor(doc);cursor.setPosition(pos);cursor.setPosition(end,QtGui.QTextCursor.KeepAnchor)
        text=cursor.selectedText().replace("\u2029","\n").strip()
        if text:record(path,"report","FreeCAD",text)
    if editor:editor.document().contentsChange.connect(changed)
    app.installEventFilter(recorder)
    try:
        prefs.SetBool(key,False)
        record(path,"presentation","FreeCAD","Notification pop-ups paused")
        yield
    finally:
        prefs.SetBool(key,previous)
        if not existed:prefs.RemBool(key)
        app.removeEventFilter(recorder)
        if editor:editor.document().contentsChange.disconnect(changed)
        record(path,"presentation","FreeCAD","Notification settings restored")
