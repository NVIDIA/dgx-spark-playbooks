"""Use ComfyUI's own Python and browser API to display the exact graph being submitted."""
import asyncio
import base64
import hashlib
import json
from pathlib import Path
import sys
import aiohttp

# Portable ComfyUI Python uses an isolated search path.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from presentation_urls import is_comfy_editor

class DisplayGraphError(RuntimeError):
    """The editor returned a completed graph validation error."""


async def display(run,view,workflow_path,activate=True):
    cfg=json.loads((run/"desktop.json").read_text(encoding="utf-8"))
    profile=Path(cfg.get("edge_profile",run/"edge-profile"))
    encoded=workflow_path.read_bytes()
    workflow=json.loads(encoded)
    graph_hash=hashlib.sha256(encoded).hexdigest()
    title="Diyara | "+{"hero":"Hero","ext_se":"Southeast street level"}[view]
    script=Path(__file__).with_name("comfy_canvas.js").read_text(encoding="utf-8")
    state={"view":view,"file":workflow_path.name,"sha256":graph_hash,"attempts":[]}
    log=run/("comfy-display-"+view+".json")

    def record(stage,**details):
        state.update(stage=stage,**details)
        log.write_text(json.dumps(state,indent=2),encoding="utf-8")

    async def attempt(http,number):
        # Edge may have replaced the target or DevTools port since Health.
        port=int((profile/"DevToolsActivePort").read_text().splitlines()[0])
        base=f"http://127.0.0.1:{port}"
        async def focus(tab_id):
            async with http.get(base+"/json/activate/"+tab_id) as response:
                response.raise_for_status()
        record("find presentation tabs",attempt=number)
        async with http.get(base+"/json/list") as response:
            response.raise_for_status()
            pages=await response.json()
        tab=next((p for p in pages if p.get("type")=="page" and is_comfy_editor(p.get("url",""))),None)
        if tab is None:
            raise ConnectionError("The ComfyUI editor tab is unavailable in the dedicated Edge profile.")
        rfp=next((p for p in pages if p.get("url","").split("#",1)[0]==(run/"RFP.pdf").as_uri()),None)
        if not activate and not rfp:
            raise ConnectionError("The run's RFP tab is missing from the presentation browser.")
        try:
            await focus(tab["id"])
            async with http.ws_connect(base.replace("http:","ws:")+"/devtools/page/"+tab["id"],
                                       max_msg_size=4*1024*1024) as ws:
                seq=0
                async def call(method,params,timeout):
                    nonlocal seq
                    seq+=1
                    await ws.send_json({"id":seq,"method":method,"params":params})
                    async with asyncio.timeout(timeout):
                        async for message in ws:
                            reply=message.json()
                            if reply.get("id")!=seq:continue
                            if "error" in reply:raise ConnectionError(str(reply["error"])[:300])
                            return reply["result"]
                    raise ConnectionError("Edge disconnected from the ComfyUI canvas.")
                async def evaluate(expression,timeout):
                    reply=await call("Runtime.evaluate",{"expression":expression,"awaitPromise":True,"returnByValue":True},timeout)
                    if "exceptionDetails" in reply:
                        error=reply["exceptionDetails"]
                        raise DisplayGraphError(error.get("exception",{}).get("description") or error.get("text","Editor evaluation failed."))
                    return reply.get("result",{}).get("value")
                record("wait for editor",tab_id=tab["id"])
                await call("Page.bringToFront",{},4)
                # Drive readiness from Python. A covered Edge window may throttle
                # page timers, even when the editor is ready to load a workflow.
                ready="""(async () => {
                    const {app}=await import('/scripts/app.js');
                    const {api}=await import('/scripts/api.js');
                    return {ready:!!(app.canvas && app.graph && api.clientId),visibility:document.visibilityState};
                })()"""
                async with asyncio.timeout(12):
                    while True:
                        observed=await evaluate(ready,5)
                        if observed and observed.get("ready"):break
                        await asyncio.sleep(.25)
                record("load graph",expected_nodes=len(workflow),visibility=observed["visibility"])
                # If CDP disconnects after submitting the UI operation, a second
                # connection can join the very same import on this page.
                key=json.dumps(run.name+"/"+view+"/"+graph_hash)
                expression=("(() => {const key="+key+";const old=window.__aecCanvasImport;"
                            "if(old?.key===key)return old.promise;"
                            "const next=("+script.strip()+")("+json.dumps(workflow)+","+json.dumps(title)+");"
                            "const op={key,promise:next};window.__aecCanvasImport=op;"
                            "return next.finally(()=>{if(window.__aecCanvasImport===op)delete window.__aecCanvasImport});})()")
                result=await evaluate(expression,65)
                if not isinstance(result,dict) or not result.get("client"):
                    raise DisplayGraphError("ComfyUI did not verify its graph and browser client.")
                client=result.pop("client")
                record("verified",**result)
                return client
        finally:
            if not activate and rfp:
                await focus(rfp["id"])

    async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=5)) as http:
        async with asyncio.timeout(100):
            for number in (1,2):
                try:
                    return await attempt(http,number)
                except (aiohttp.ClientError,ConnectionError,TimeoutError,OSError,DisplayGraphError) as exc:
                    detail=f"{type(exc).__name__}: {str(exc) or state['stage']}"
                    state["attempts"].append({"attempt":number,"stage":state["stage"],"detail":detail[:500]})
                    record(state["stage"])
                    if number==2 or isinstance(exc,DisplayGraphError):
                        raise RuntimeError(f"{state['stage']}: {detail}") from exc
                    await asyncio.sleep(.5)


async def print_proposal(run, tab):
    cfg=json.loads((run/"desktop.json").read_text(encoding="utf-8"))
    port=int((Path(cfg["edge_profile"])/"DevToolsActivePort").read_text().splitlines()[0])
    async with aiohttp.ClientSession(trust_env=False) as http:
        async with http.ws_connect(f"ws://127.0.0.1:{port}/devtools/page/{tab}",max_msg_size=48*1024*1024) as ws:
            async def call(i, method, params):
                await ws.send_json({"id":i,"method":method,"params":params})
                async with asyncio.timeout(50):
                    async for msg in ws:
                        reply=msg.json()
                        if reply.get("id")==i:
                            if "error" in reply:raise RuntimeError(str(reply["error"]))
                            return reply["result"]
                raise RuntimeError("The proposal tab closed during PDF printing")
            check = "document.readyState==='complete' && document.images.length>=2 && Array.from(document.images).every(i=>i.complete && i.naturalWidth>0)"
            for i in range(100):
                result=await call(i,"Runtime.evaluate",{"expression":check,"returnByValue":True})
                if result.get("result",{}).get("value") is True:break
                await asyncio.sleep(.25)
            else: raise RuntimeError("Proposal images did not finish loading in Edge")
            result=await call(120,"Page.printToPDF",{"printBackground":True,"preferCSSPageSize":True,"displayHeaderFooter":False})
            data=base64.b64decode(result["data"],validate=True)
            if not data.startswith(b"%PDF-") or b"%%EOF" not in data[-1024:]:raise ValueError("Incomplete proposal PDF")
            tmp=run/"proposal-print.partial"
            tmp.write_bytes(data);tmp.replace(run/"proposal.pdf")


if __name__=="__main__":
    if sys.argv[2]=="--print-proposal":
        asyncio.run(print_proposal(Path(sys.argv[1]), sys.argv[3]))
    else:
        print(asyncio.run(display(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]),"--background-tab" not in sys.argv[4:])))
