"""Manage the dedicated browser and avoid duplicate interactive application instances."""
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.parse import quote

import httpx
from desktop_windows import place_main_window

from presentation_urls import is_comfy_editor

COMFY = "http://127.0.0.1:8188/"


def processes(names):
    allowed = {"blender", "FreeCAD", "soffice", "soffice.bin", "msedge"}
    if not set(names) <= allowed:
        raise ValueError("Unknown presentation application")
    names_ps = ",".join("'" + n + "'" for n in names)
    query = ("[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false); "
             "$sid=(Get-Process -Id $PID).SessionId; "
             "ConvertTo-Json -Compress -InputObject @(Get-Process -Name " + names_ps +
             " -ErrorAction SilentlyContinue | Where-Object { $_.SessionId -eq $sid -and $_.MainWindowHandle -ne 0 } | "
             "Select-Object Id,MainWindowTitle,@{N='WindowHandle';E={$_.MainWindowHandle.ToInt64()}})")
    output = subprocess.check_output(["powershell.exe","-NoProfile","-NonInteractive","-Command",query],
                                     creationflags=subprocess.CREATE_NO_WINDOW)
    return json.loads(output.decode("utf-8-sig"))


def place_app(names, rect, pid=None):
    # App startup can publish its service before a top-level window exists.
    end = time.monotonic() + 12
    while True:
        visible = processes(names)
        if pid is not None:
            visible=[window for window in visible if window["Id"]==pid]
        if len(visible) == 1:
            place_main_window(visible[0], rect)
            return {key:visible[0][key] for key in ("Id","WindowHandle")}
        if len(visible) > 1 or time.monotonic() >= end:
            raise RuntimeError("Could not identify one presentation window for " + names[0])
        time.sleep(.2)


def endpoint(profile):
    try:
        port, browser = (profile/"DevToolsActivePort").read_text().splitlines()[:2]
        base = "http://127.0.0.1:" + str(int(port))
        with httpx.Client(trust_env=False, timeout=2) as http:
            ws = http.get(base+"/json/version").raise_for_status().json()["webSocketDebuggerUrl"]
        return base if ws.endswith(browser) else None
    except (OSError, ValueError, KeyError, httpx.HTTPError):
        return None


def config(run):
    return json.loads((run/"desktop.json").read_text(encoding="utf-8"))


def profile_for(run):
    settings = config(run)
    return Path(settings.get("edge_profile",run/"edge-profile"))


class Edge:
    def __init__(self, run):
        self.run = run
        self.profile = profile_for(run)

    def get_base(self):
        base = endpoint(self.profile)
        if not base:raise RuntimeError("The presentation Edge window is closed.")
        return base

    def page(self, url, activate=True):
        with httpx.Client(base_url=self.get_base(), trust_env=False, timeout=10) as http:
            tabs = http.get("/json/list").raise_for_status().json()
            tab = next((t for t in tabs if t["type"]=="page" and (is_comfy_editor(t["url"]) if url==COMFY else t["url"].split("#",1)[0]==url)),None)
            if tab is None:
                tab = http.put("/json/new?"+quote(url,safe="")).raise_for_status().json()
            if activate:http.get("/json/activate/"+tab["id"]).raise_for_status()
            return tab["id"]

    def open(self, exe, rect):
        visible = processes(["msedge"])
        if len(visible)>1:raise RuntimeError("More than one Edge instance is visible. Close the extra window and retry Health.")
        if visible and not endpoint(self.profile):
            # Reuse the dedicated Edge demo window from an earlier playbook release.
            for previous in sorted(self.run.parent.glob("show-*/edge-profile"),reverse=True):
                if endpoint(previous):
                    self.profile=previous
                    cfg=config(self.run);cfg["edge_profile"]=str(previous)
                    (self.run/"desktop.json").write_text(json.dumps(cfg),encoding="utf-8")
                    break
        if not endpoint(self.profile):
            if visible:raise RuntimeError("Edge is open outside the presentation profile. Save any work and close its window before Health.")
            self.profile=self.run/"edge-profile"
            cfg=config(self.run)
            cfg["edge_profile"]=str(self.profile)
            (self.run/"desktop.json").write_text(json.dumps(cfg),encoding="utf-8")
            x,y,w,h=rect
            subprocess.Popen([exe,"--user-data-dir="+str(self.profile),"--remote-debugging-address=127.0.0.1",
                              "--remote-debugging-port=0","--no-first-run","--no-default-browser-check","--new-window",
                              f"--window-position={x},{y}",f"--window-size={w},{h}","about:blank"])
            deadline=time.monotonic()+40
            while not endpoint(self.profile):
                if time.monotonic()>deadline:raise TimeoutError("Edge did not open its presentation profile.")
                time.sleep(.3)
        previous_urls = { (folder / name).as_uri() for folder in self.run.parent.glob("show-*")
                          if folder != self.run for name in ("RFP.html","RFP.pdf","proposal.html") }
        comfy=self.page(COMFY,activate=False)
        rfp_url=(self.run/"RFP.pdf").as_uri()
        rfp=self.page(rfp_url)
        deadline=time.monotonic()+40
        with httpx.Client(base_url=self.get_base(),trust_env=False) as http:
            while True:
                tabs=http.get("/json/list").raise_for_status().json()
                urls={t["id"]:t["url"].split("#",1)[0] for t in tabs}
                if urls.get(rfp)==rfp_url and is_comfy_editor(urls.get(comfy,"")):break
                if time.monotonic()>deadline:raise TimeoutError("Edge did not display both presentation tabs.")
                time.sleep(.15)
            for t in tabs:
                if t["id"] not in (comfy,rfp) and t["type"]=="page" and (t["url"]=="about:blank" or t["url"].split("#",1)[0] in previous_urls):
                    http.get("/json/close/"+t["id"]).raise_for_status()

        # Match the window to the actual dedicated CDP browser process.
        import websocket
        with httpx.Client(base_url=self.get_base(),trust_env=False,timeout=3) as http:
            socket_url=http.get("/json/version").raise_for_status().json()["webSocketDebuggerUrl"]
        ws=websocket.create_connection(socket_url,timeout=5,suppress_origin=True)
        try:
            ws.send(json.dumps({"id":1,"method":"SystemInfo.getProcessInfo"}))
            reply=json.loads(ws.recv())
            pid,=(int(p["id"]) for p in reply["result"]["processInfo"] if p["type"]=="browser")
        finally:
            ws.close()
        return place_app(["msedge"],rect,pid=pid)

    def clean(self):
        if not endpoint(self.profile):return
        urls = {(self.run/name).as_uri() for name in ("RFP.pdf","proposal.html")}
        self.page("about:blank")
        with httpx.Client(base_url=self.get_base(),trust_env=False) as http:
            tabs=[t for t in http.get("/json/list").raise_for_status().json() if t["type"]=="page"]
            owned=[t for t in tabs if t["url"].split("#",1)[0] in urls]
            for t in owned:http.get("/json/close/"+t["id"]).raise_for_status()


def ensure_calc(session):
    running = processes(["soffice","soffice.bin"])
    if len(running)>1:raise RuntimeError("Multiple Calc instances are visible. Save and close the extra instance before Health.")
    cfg=config(session.run)
    if not running:
        # A new desktop receives a clean, dedicated profile. Previous workbooks
        # and crash recovery state cannot populate a first-launch window.
        cfg["pipe"]="aec_"+session.run.name.replace("-","_")
        profile=(session.run/"calc-profile").as_uri()
        subprocess.Popen([str(session.calc),"-env:UserInstallation="+profile,"--nologo","--norestore","--nodefault",
                          "--accept=pipe,name="+cfg["pipe"]+";urp;StarOffice.ComponentContext"])
    cfg["discover_calc"]=bool(running)
    (session.run/"desktop.json").write_text(json.dumps(cfg),encoding="utf-8")
    session.calc_step("open")
    return place_app(["soffice","soffice.bin"], cfg["calc_rect"])
