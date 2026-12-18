"""Window placement for the signed-in Station. Windows stay resizable and movable."""
import ctypes
import json
from ctypes import wintypes as wt
from datetime import datetime, timezone
import os
from pathlib import Path
import time
from urllib.parse import quote


def presenter_window():
    """Find the interactive host while the user's terminal still has focus."""
    user = ctypes.windll.user32
    # Keep monitor metrics and Win32 placement in physical pixels on mixed-DPI desktops.
    user.SetThreadDpiAwarenessContext.argtypes = [wt.HANDLE]
    user.SetThreadDpiAwarenessContext.restype = wt.HANDLE
    user.SetThreadDpiAwarenessContext(wt.HANDLE(-4))
    kernel = ctypes.windll.kernel32
    kernel.GetConsoleWindow.restype = wt.HWND
    user.IsWindowVisible.argtypes = [wt.HWND]
    hwnd = kernel.GetConsoleWindow()
    if hwnd and user.IsWindowVisible(hwnd):
        return hwnd
    # A Windows Terminal pseudoconsole exposes a hidden legacy HWND.
    if os.environ.get("WT_SESSION"):
        user.GetAncestor.argtypes = [wt.HWND, wt.UINT]
        user.GetAncestor.restype = wt.HWND
        user.GetForegroundWindow.restype = wt.HWND
        user.GetClassNameW.argtypes = [wt.HWND, wt.LPWSTR, ctypes.c_int]
        def is_terminal(handle):
            name=ctypes.create_unicode_buffer(128)
            return (handle and user.IsWindowVisible(handle) and user.GetClassNameW(handle,name,len(name))
                    and name.value=="CASCADIA_HOSTING_WINDOW_CLASS")
        owner=user.GetAncestor(hwnd,3) if hwnd else None
        if is_terminal(owner):
            return owner
        # Confirm the foreground WT tab is this console, even with other terminals open.
        candidate=user.GetForegroundWindow()
        if is_terminal(candidate):
            import uuid
            kernel.GetConsoleTitleW.argtypes=[wt.LPWSTR,wt.DWORD]
            kernel.SetConsoleTitleW.argtypes=[wt.LPCWSTR]
            user.GetWindowTextW.argtypes=[wt.HWND,wt.LPWSTR,ctypes.c_int]
            previous=ctypes.create_unicode_buffer(32768)
            kernel.GetConsoleTitleW(previous,len(previous))
            marker="AEC presenter "+uuid.uuid4().hex[:12]
            if kernel.SetConsoleTitleW(marker):
                try:
                    title=ctypes.create_unicode_buffer(1024)
                    end=time.monotonic()+.8
                    while time.monotonic()<end:
                        user.GetWindowTextW(candidate,title,len(title))
                        if marker in title.value:return candidate
                        time.sleep(.04)
                finally:
                    kernel.SetConsoleTitleW(previous.value)
    return None


def work_area(hwnd=None):
    """Return the monitor's usable rectangle in the presenter's coordinate space."""
    user = ctypes.windll.user32
    class MonitorInfo(ctypes.Structure):
        _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT),
                    ("rcWork", wt.RECT), ("dwFlags", wt.DWORD)]
    user.MonitorFromWindow.argtypes = [wt.HWND, wt.DWORD]
    user.MonitorFromWindow.restype = wt.HANDLE
    user.GetMonitorInfoW.argtypes = [wt.HANDLE, ctypes.POINTER(MonitorInfo)]
    info = MonitorInfo()
    info.cbSize = ctypes.sizeof(info)
    if hwnd:
        monitor=user.MonitorFromWindow(hwnd,2)
    else:
        cursor=wt.POINT()
        user.GetCursorPos.argtypes=[ctypes.POINTER(wt.POINT)]
        user.MonitorFromPoint.argtypes=[wt.POINT,wt.DWORD]
        user.MonitorFromPoint.restype=wt.HANDLE
        monitor=user.MonitorFromPoint(cursor,2) if user.GetCursorPos(ctypes.byref(cursor)) else user.MonitorFromWindow(None,1)
    if not user.GetMonitorInfoW(monitor, ctypes.byref(info)):
        raise ctypes.WinError()
    r = info.rcWork
    return r.left, r.top, r.right-r.left, r.bottom-r.top


def monitor_dpi(hwnd=None):
    if hwnd:
        get_dpi=ctypes.windll.user32.GetDpiForWindow
        get_dpi.argtypes=[wt.HWND]
        return get_dpi(hwnd) or 96
    # Per-monitor-aware: use the monitor under the pointer when no terminal can be identified.
    point=wt.POINT()
    user=ctypes.windll.user32
    user.MonitorFromPoint.argtypes=[wt.POINT,wt.DWORD]
    user.MonitorFromPoint.restype=wt.HANDLE
    if user.GetCursorPos(ctypes.byref(point)):
        monitor=user.MonitorFromPoint(point,2)
        get_dpi=ctypes.windll.shcore.GetDpiForMonitor
        get_dpi.argtypes=[wt.HANDLE,ctypes.c_int,ctypes.POINTER(wt.UINT),ctypes.POINTER(wt.UINT)]
        horizontal,vertical=wt.UINT(),wt.UINT()
        if get_dpi(monitor,0,ctypes.byref(horizontal),ctypes.byref(vertical))==0:
            return horizontal.value or 96
    return 96


def presentation_rectangles(area, dpi):
    """Tile as many readable editors as fit the usable area; cascade only the remaining windows."""
    x,y,w,h=area
    if h<3 or w<3:
        return {name:list(area) for name in ("hermes","edge","calc","freecad","blender","photos")}
    scale=max(1,dpi)/96
    gap=min(round(8*scale),(w-1)//12,(h-1)//12)
    # Room for a CAD viewport and its controls, measured in Windows logical pixels.
    min_width,min_height=round(650*scale),round(300*scale)
    fit_two_columns=w>=2*min_width+3*gap
    fit_two_rows=h>=2*min_height+3*gap
    fit_wide_grid=w>=3*min_width+4*gap and fit_two_rows
    fit_tall_grid=fit_two_columns and h>=3*round(350*scale)+4*gap
    if fit_wide_grid and (not fit_tall_grid or 2*w>=3*h):
        columns,rows=3,2
    elif fit_tall_grid:
        columns,rows=2,3
    elif fit_two_columns and fit_two_rows:
        columns,rows=2,2
    else:
        columns,rows=1,1
    if columns==1:
        top=max(1,(h-3*gap)//4)
        console_width=max(1,(w-2*gap)*3//4)
        console=[x+w-gap-console_width,y+gap,console_width,top]
        body=max(1,h-3*gap-top)
        body_rows=2 if body>=2*min_height+gap else 1
        groups=[("edge","freecad","calc"),("blender","photos")] if body_rows==2 else [("edge","calc","freecad","blender","photos")]
        tiles=[(x+gap,y+2*gap+top+i*(body+gap)//body_rows,max(1,w-2*gap),
                max(1,(i+1)*(body+gap)//body_rows-i*(body+gap)//body_rows-gap),group)
               for i,group in enumerate(groups)]
    else:
        if columns==3:
            grid=[("freecad",),("edge",),("hermes",),("calc",),("blender",),("photos",)]
        elif rows==3:
            grid=[("edge",),("hermes",),("freecad",),("calc",),("blender",),("photos",)]
        else:
            grid=[("edge","freecad"),("hermes",),("calc","photos"),("blender",)]
        tiles=[]
        for i,group in enumerate(grid):
            col,row=i%columns,i//columns
            left=(w-gap)*col//columns
            top=(h-gap)*row//rows
            cell=(x+gap+left,y+gap+top,(w-gap)*(col+1)//columns-left-gap,(h-gap)*(row+1)//rows-top-gap)
            if group==("hermes",):
                console=list(cell)
            else:
                tiles.append((*cell,group))
    results={"hermes":console}
    for left,top,width,height,group in tiles:
        # Expose earlier window headings when sharing a tile.
        step=min(round(24*scale),width//max(12,8*len(group)),height//max(10,6*len(group)))
        inset=step*(len(group)-1)
        for index,name in enumerate(group):
            results[name]=[left+step*index,top+step*index,max(1,width-inset),max(1,height-inset)]
    return results


def layout(hwnd=None):
    return presentation_rectangles(work_area(hwnd),monitor_dpi(hwnd))


def foreground_window():
    user=ctypes.windll.user32
    user.GetForegroundWindow.restype=wt.HWND
    return user.GetForegroundWindow()


def identity(hwnd):
    user=ctypes.windll.user32
    user.GetWindowThreadProcessId.argtypes=[wt.HWND,ctypes.POINTER(wt.DWORD)]
    owner=wt.DWORD()
    user.GetWindowThreadProcessId(hwnd,ctypes.byref(owner))
    return {"WindowHandle":int(hwnd),"Id":owner.value}


def reveal(window,owned=()):
    """Raise a confirmed window. Transfer focus only within the active demo."""
    if not window or identity(window["WindowHandle"])!=window:
        return False
    user=ctypes.windll.user32
    user.SetWindowPos.argtypes=[wt.HWND,wt.HWND,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,wt.UINT]
    user.GetForegroundWindow.restype=wt.HWND
    user.SetForegroundWindow.argtypes=[wt.HWND]
    foreground=user.GetForegroundWindow()
    user.IsIconic.argtypes=[wt.HWND]
    user.ShowWindowAsync.argtypes=[wt.HWND,ctypes.c_int]
    if user.IsIconic(window["WindowHandle"]):
        user.ShowWindowAsync(window['WindowHandle'],9)
    raised=user.SetWindowPos(window["WindowHandle"],0,0,0,0,0,0x4000|0x0010|0x0002|0x0001)
    if foreground and identity(foreground) in owned:
        user.SetForegroundWindow(window["WindowHandle"])
    return bool(raised)


def return_input(terminal, owned):
    if not terminal or identity(terminal["WindowHandle"])!=terminal:return
    user=ctypes.windll.user32
    user.GetForegroundWindow.restype=wt.HWND
    user.SetForegroundWindow.argtypes=[wt.HWND]
    current=user.GetForegroundWindow()
    if current and identity(current) in owned:
        user.SetForegroundWindow(terminal["WindowHandle"])


def measured_bounds(hwnd):
    user = ctypes.windll.user32
    user.GetWindowRect.argtypes = [wt.HWND, ctypes.POINTER(wt.RECT)]
    r = wt.RECT()
    if not user.GetWindowRect(hwnd, ctypes.byref(r)):
        raise ctypes.WinError()
    return [r.left, r.top, r.right-r.left, r.bottom-r.top]


def record_placement(run,event,app,window,rect,monitor_window=None,*,raised=None):
    """Record physical screen geometry only. Titles and desktop contents are private."""
    hwnd=window["WindowHandle"]
    if identity(hwnd)!=window:
        return
    anchor=monitor_window or hwnd
    item={"event":event,"app":app,"utc":datetime.now(timezone.utc).isoformat(),
          "work_area":work_area(anchor),"dpi":monitor_dpi(anchor),
          "requested":list(rect),"actual":measured_bounds(hwnd),
          "foreground":foreground_window()==hwnd}
    if raised is not None:
        item["raised"]=bool(raised)
    with (run/"window-layout.jsonl").open("a",encoding="utf-8") as stream:
        stream.write(json.dumps(item)+"\n")


def place_window(hwnd, rect):
    """Restore first so a saved maximized state cannot override the requested size."""
    user = ctypes.windll.user32
    user.IsZoomed.argtypes = user.IsIconic.argtypes = [wt.HWND]
    user.ShowWindowAsync.argtypes = [wt.HWND, ctypes.c_int]
    user.SetWindowPos.argtypes = [wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int, wt.UINT]
    if user.IsZoomed(hwnd) or user.IsIconic(hwnd):
        user.ShowWindowAsync(hwnd, 9)
        end = time.monotonic()+2
        while (user.IsZoomed(hwnd) or user.IsIconic(hwnd)) and time.monotonic()<end:
            time.sleep(.05)
    if not user.SetWindowPos(hwnd, None, *rect, 0x4000 | 0x0010 | 0x0004):
        raise ctypes.WinError()
    # Some native editors clamp to their own minimum sizes. Keep the title bar
    # on this monitor and fit any clamped window back inside the work area if it fits.
    end=time.monotonic()+.35
    actual=measured_bounds(hwnd)
    while actual!=list(rect) and time.monotonic()<end:
        time.sleep(.04)
        actual=measured_bounds(hwnd)
    if actual!=list(rect):
        x,y,w,h=work_area(hwnd)
        left=max(x,min(rect[0],x+w-actual[2]))
        top=max(y,min(rect[1],y+h-actual[3]))
        if (left,top)!=(actual[0],actual[1]):
            user.SetWindowPos(hwnd,None,left,top,0,0,0x4015)
            actual=measured_bounds(hwnd)
    return actual



def place_main_window(window, rect):
    user = ctypes.windll.user32
    hwnd = window["WindowHandle"]
    owner = wt.DWORD()
    user.GetWindowThreadProcessId.argtypes = [wt.HWND, ctypes.POINTER(wt.DWORD)]
    user.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
    if owner.value != window["Id"]:
        raise RuntimeError("The desktop window changed during setup.")
    return place_window(hwnd, rect)


def blender_window(pid,rect=None):
    user=ctypes.windll.user32
    user.GetWindowThreadProcessId.argtypes=[wt.HWND,ctypes.POINTER(wt.DWORD)]
    user.IsWindowVisible.argtypes=[wt.HWND]
    user.ShowWindow.argtypes=[wt.HWND,ctypes.c_int]
    user.SetWindowPos.argtypes=[wt.HWND,wt.HWND,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,wt.UINT]
    user.SetForegroundWindow.argtypes=[wt.HWND]
    found=[]
    @ctypes.WINFUNCTYPE(wt.BOOL,wt.HWND,wt.LPARAM)
    def visit(hwnd,_):
        owner=wt.DWORD()
        user.GetWindowThreadProcessId(hwnd,ctypes.byref(owner))
        if owner.value==pid and user.IsWindowVisible(hwnd):found.append(hwnd)
        return True
    user.EnumWindows(visit,0)
    if not found:raise RuntimeError("The Blender presentation window is no longer visible")
    if rect:
        place_window(found[0],rect)
    window=identity(found[0])
    reveal(window)
    return window


def photo_matches(title, filenames):
    title=title.replace("\u200e","").replace("\u200f","").strip().casefold()
    for sep in (" - "," – "," — "):
        for app in ("photos","microsoft photos"):
            title=title.removeprefix(app+sep).removesuffix(sep+app)
    return any(title in (name.casefold(),Path(name).stem.casefold()) for name in filenames)


def photos(path,rect,*,owner=None,open_image=None,siblings=None):
    user=ctypes.windll.user32
    kernel=ctypes.windll.kernel32
    kernel.OpenProcess.argtypes=[wt.DWORD,wt.BOOL,wt.DWORD];kernel.OpenProcess.restype=wt.HANDLE
    kernel.QueryFullProcessImageNameW.argtypes=[wt.HANDLE,wt.DWORD,wt.LPWSTR,ctypes.POINTER(wt.DWORD)]
    kernel.CloseHandle.argtypes=[wt.HANDLE]
    user.IsWindowVisible.argtypes=[wt.HWND]
    user.GetWindowThreadProcessId.argtypes=[wt.HWND,ctypes.POINTER(wt.DWORD)]
    user.ShowWindow.argtypes=[wt.HWND,ctypes.c_int]
    user.SetWindowPos.argtypes=[wt.HWND,wt.HWND,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,wt.UINT]
    callback=ctypes.WINFUNCTYPE(wt.BOOL,wt.HWND,wt.LPARAM)
    def windows():
        found=[]
        @callback
        def visit(hwnd,_):
            if user.IsWindowVisible(hwnd):
                pid=wt.DWORD();user.GetWindowThreadProcessId(hwnd,ctypes.byref(pid))
                handle=kernel.OpenProcess(0x1000,False,pid)
                if handle:
                    try:
                        buf=ctypes.create_unicode_buffer(4096);size=wt.DWORD(len(buf))
                        if kernel.QueryFullProcessImageNameW(handle,0,buf,ctypes.byref(size)) and Path(buf.value).name.lower() in ("photos.exe","microsoft.photos.exe","microsoft.windows.photos.exe"):
                            found.append(hwnd)
                    finally:kernel.CloseHandle(handle)
            return True
        user.EnumWindows(visit,0);return found
    before=set(windows())
    user.GetWindowTextW.argtypes=[wt.HWND,wt.LPWSTR,ctypes.c_int]
    user.GetForegroundWindow.restype=wt.HWND
    def identity(handle):
        pid=wt.DWORD()
        user.GetWindowThreadProcessId(handle,ctypes.byref(pid))
        return {"hwnd":handle,"pid":pid.value}
    def title_of(handle):
        title=ctypes.create_unicode_buffer(512)
        user.GetWindowTextW(handle,title,len(title))
        return title.value
    def display(handle):
        place_window(handle,rect)
        user.SetForegroundWindow(handle)
        if owner is not None:
            record={**identity(handle),"names":[f.name for f in (siblings or [path])],"directory":str(path.parent)}
            tmp=owner.with_suffix(".tmp")
            tmp.write_text(json.dumps(record),encoding="utf-8");tmp.replace(owner)
    if before:
        if len(before)!=1:raise RuntimeError("Multiple Photos windows are open. Close the extra windows to use the presentation viewer.")
        handle=next(iter(before));title=title_of(handle)
        prior=json.loads(owner.read_text(encoding="utf-8")) if owner is not None and owner.is_file() else {}
        # Match the folder as well when runs use the same numbered sheet names.
        if photo_matches(title,[path.name]) and (not siblings or prior.get("directory")==str(path.parent)):
            display(handle);return
        if not all(prior.get(k)==v for k,v in identity(handle).items()) or not photo_matches(title,prior.get("names",[])):
            raise RuntimeError("Photos is displaying another document. Its window was left open.")
        user.PostMessageW.argtypes=[wt.HWND,wt.UINT,wt.WPARAM,wt.LPARAM]
        if not user.PostMessageW(handle,0x0010,0,0):raise ctypes.WinError()
        end=time.monotonic()+8
        while windows():
            if time.monotonic()>=end:raise RuntimeError("Photos still has an open window. Complete any save prompt there.")
            time.sleep(.1)
    if open_image is None:
        os.startfile("ms-photos:viewer?fileName="+quote(str(path),safe=":/\\"))
    else:
        open_image()
    opened=time.monotonic()
    end=opened+18
    while time.monotonic()<end:
        handles=windows()
        if len(handles)==1 and photo_matches(title_of(handles[0]),[path.name]):
            display(handles[0]);return
        if not siblings and len(handles)==1 and user.GetForegroundWindow()==handles[0] and time.monotonic()-opened>2:
            # Some Photos builds initially report only the application title. A later
            # replacement still requires a matching photo title and window identity.
            display(handles[0]);return
        time.sleep(.2)
    raise RuntimeError("Microsoft Photos did not confirm the requested image: "+path.name)
