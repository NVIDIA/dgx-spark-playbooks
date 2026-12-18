"""Hermes stdio tools for the local ComfyUI API. Inputs are run-specific PNGs."""
import json
import os
import re
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from mcp.server.fastmcp import FastMCP

server = FastMCP("aec-lite-image")
api = build_opener(ProxyHandler({}))
endpoint = "http://127.0.0.1:8188"
state = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "AecLite" / "image-jobs"
template = Path(__file__).with_name("exterior.api.json")


def request(path, body=None):
    payload = json.dumps(body).encode() if body is not None else None
    req = Request(endpoint + path, data=payload, headers={"Content-Type": "application/json"})
    with api.open(req, timeout=15) as response:
        return json.load(response)


def job_directory(run_id):
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,47}", run_id) or run_id.partition("-")[0] in {
        "con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))
    }:
        raise ValueError("Use a short lowercase run ID beginning with a letter.")
    return state / run_id


def receipt(folder, value):
    tmp = folder / (uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    tmp.replace(folder / "receipt.json")
    return value


@server.tool()
def image_health() -> dict:
    """Check that the graph's node classes and named checkpoint are available."""
    graph = json.loads(template.read_text(encoding="utf-8-sig"))
    nodes = request("/object_info")
    missing = sorted({node["class_type"] for node in graph.values()} - set(nodes))
    names = nodes.get("CheckpointLoaderSimple", {}).get("input", {}).get("required", {}).get("ckpt_name", [[]])[0]
    expected = graph["1"]["inputs"]["ckpt_name"]
    return {"missing_nodes": missing, "checkpoint": expected, "checkpoint_present": expected in names}


@server.tool()
def finish_exterior(run_id: str) -> dict:
    """Submit one saved graph for <run_id>-beauty.png and <run_id>-mask.png in ComfyUI/input."""
    folder = job_directory(run_id)
    graph = json.loads(template.read_text(encoding="utf-8-sig"))
    if run_id.startswith("dt30-"):
        graph["4"]["inputs"]["text"] = "Architectural photograph at dusk, burnished orange sunset below violet clouds, warm street lamps and amber reflections, soft urban skyline, realistic street trees and stone paving, subtle lens contrast, natural photographic grain."
        graph["7"]["inputs"].update(seed=20260915,steps=20,denoise=.14)
    graph["2"]["inputs"]["image"] = f"{run_id}-beauty.png"
    graph["3"]["inputs"]["image"] = f"{run_id}-mask.png"
    graph["10"]["inputs"]["filename_prefix"] = f"aec-lite/{run_id}"
    folder.parent.mkdir(parents=True, exist_ok=True)
    try:
        folder.mkdir()
    except FileExistsError:
        return exterior_status(run_id)
    client_id = uuid.uuid4().hex
    receipt(folder, {"state": "submission_pending", "client_id": client_id})
    try:
        answer = request("/prompt", {"prompt": graph, "client_id": client_id})
    except HTTPError as error:
        if error.code == 400:
            return receipt(folder, {"state": "rejected", "detail": error.read(4000).decode(errors="replace")})
        raise
    return receipt(folder, {"state": "submitted", "client_id": client_id, "prompt_id": str(uuid.UUID(answer["prompt_id"]))})


@server.tool()
def exterior_status(run_id: str) -> dict:
    """Read this run's submission receipt and actual saved ComfyUI image names."""
    path = job_directory(run_id) / "receipt.json"
    if not path.is_file():
        return {"state": "no_receipt"}
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("state") != "submitted":
        return record
    key = record["prompt_id"]
    done = request("/history/" + key).get(key, {})
    status = done.get("status", {})
    images = done.get("outputs", {}).get("10", {}).get("images", [])
    if images and status.get("completed") and status.get("status_str") == "success":
        return receipt(path.parent, {**record, "state": "image_saved", "images": images})
    if status.get("status_str") == "error":
        return receipt(path.parent, {**record, "state": "generation_error"})
    return record


if __name__ == "__main__":
    server.run(transport="stdio")
