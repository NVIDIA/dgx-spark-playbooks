"""Actual local inference for Health; the warm-up produces no proposal images."""
import time
import uuid
import httpx
from original_images import URL,graph,preflight

def qwen():
    with httpx.Client(base_url="http://127.0.0.1:8080",trust_env=False,timeout=180) as c:
        image="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKElEQVR4nO3NsQ0AAAzCMP5/un0CNkuZ41wybXsHAAAAAAAAAAAAxR4yw/wuPL6QkAAAAABJRU5ErkJggg=="
        content=[{"type":"image_url","image_url":{"url":image}},{"type":"text","text":"Name the single color."}]
        r=c.post("/v1/chat/completions",json={"model":"aec-qwen","messages":[{"role":"user","content":content}],"max_tokens":16}).raise_for_status().json()
        if not r.get("choices"):raise RuntimeError("Qwen warm-up returned no completion")

def image_prompt(src):
    if (src/"public-design.json").is_file():
        from public_graph import recipe
        return recipe("hero",warm=True)
    original=graph(src,"hero")
    keep=("2161","2162","2146","2240","2145","2152","2243","2151","2149","2148","2147","2156","2169","2158")
    warm={key:original[key] for key in keep}
    warm["1"]={"class_type":"EmptyImage","inputs":{"width":256,"height":256,"batch_size":1,"color":8421504}}
    for key,prompt in (("2151","architecture"),("2149","")):
        warm[key]["inputs"]={"clip":["2162",0],"vae":["2146",0],"image1":["1",0],"prompt":prompt}
    warm["2243"]["inputs"]["image"]=["1",0]
    warm["2156"]["inputs"]["pixels"]=["1",0]
    warm["2169"]["inputs"]["steps"]=1
    warm["2"]={"class_type":"PreviewImage","inputs":{"images":["2158",0]}}
    return warm

def comfy(src):
    with httpx.Client(base_url=URL,trust_env=False,timeout=60) as c:
        missing=preflight(c,src)
        if missing:raise RuntimeError("ComfyUI needs "+", ".join(missing)+". Install the original image weights with -Stage Models and refresh ComfyUI.")
        warm=image_prompt(src)
        nonce=uuid.uuid4().hex[:8]
        public = (src/"public-design.json").is_file()
        sampler, positive, output = ("23","20","9") if public else ("2169","2151","2")
        warm[sampler]["inputs"]["seed"]=int(nonce,16)
        warm[positive]["inputs"]["prompt"]="Architectural study "+nonce
        response=c.post("/prompt",json={"prompt":warm})
        if response.is_error:raise RuntimeError("ComfyUI warm-up rejected: "+response.text[:1000])
        job=response.json()["prompt_id"];deadline=time.monotonic()+900
        while time.monotonic()<deadline:
            result=c.get("/history/"+job).raise_for_status().json().get(job)
            if result:
                if result["status"]["status_str"]!="success" or not result.get("outputs",{}).get(output):
                    raise RuntimeError("ComfyUI warm-up failed; inspect its queue history for "+job)
                return job
            time.sleep(1)
        raise TimeoutError("Image warm-up still outstanding: "+job)
