"""Check the running local Qwen and ComfyUI services from the Station's bridge venv."""
import base64
import json
import secrets
import struct
import time
import uuid
import zlib

import httpx

import comfy_mcp as image

QWEN = "http://127.0.0.1:8080/v1"
PNG = b"\x89PNG\r\n\x1a\n"


def swatch(background, center, side):
    """RGB test image with a centered square, encoded using the standard library."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    margin = side // 4
    outer = b"\0" + background * side
    middle = b"\0" + background * margin + center * (side - 2 * margin) + background * margin
    rows = outer * margin + middle * (side - 2 * margin) + outer * margin
    header = struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)
    return PNG + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def check_qwen(http):
    models = http.get(QWEN + "/models").raise_for_status().json()["data"]
    if "aec-qwen" not in [entry["id"] for entry in models]:
        raise ValueError("The service on 8080 did not advertise aec-qwen.")
    colors = {"red": b"\xff\0\0", "green": b"\0\xff\0", "blue": b"\0\0\xff"}
    expected = secrets.choice(list(colors))
    encoded = base64.b64encode(swatch(colors[expected], colors[expected], 224)).decode("ascii")
    content = [
        {"type": "text", "text": "Inspect the image and call report_color with its dominant color."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}},
    ]
    tool = {"name": "report_color", "description": "Report the dominant color in the supplied image.",
            "parameters": {"type": "object", "properties": {"color": {"type": "string", "enum": list(colors)}},
                           "required": ["color"]}}
    body = {"model": "aec-qwen", "messages": [{"role": "user", "content": content}],
            "tools": [{"type": "function", "function": tool}], "tool_choice": "auto",
            "temperature": 0, "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": False}}
    reply = http.post(QWEN + "/chat/completions", json=body, timeout=180).raise_for_status().json()
    calls = reply["choices"][0]["message"].get("tool_calls") or []
    for call in calls:
        function = call["function"]
        if function["name"] == "report_color" and json.loads(function["arguments"]).get("color") == expected:
            return f"aec-qwen correctly called report_color for the {expected} image."
    raise ValueError(f"Expected a report_color tool call for {expected}. Received {calls!r}.")


def check_comfy(http):
    device = image.request("/system_stats")["devices"][0]
    if device["type"] != "cuda" or "GB300" not in device["name"]:
        raise ValueError(f"ComfyUI primary device is {device['name']!r}. Expected GB300 CUDA.")
    health = image.image_health()
    if health["missing_nodes"] or not health["checkpoint_present"]:
        raise ValueError(f"Exterior graph requirements: {health}")
    run_id = "smoke-" + uuid.uuid4().hex[:12]
    for suffix, background, center in (("beauty", b"\x71\x93\xb4", b"\xdf\xd4\xc2"),
                                       ("mask", b"\0\0\0", b"\xff\xff\xff")):
        name = f"{run_id}-{suffix}.png"
        result = http.post(image.endpoint + "/upload/image", files={"image": (name, swatch(background, center, 512), "image/png")})
        if result.raise_for_status().json()["name"] != name:
            raise ValueError(f"ComfyUI could not use the input name {name}.")
    result = image.finish_exterior(run_id)
    print(f"  {device['name']}, {health['checkpoint']}, run {run_id}", flush=True)
    deadline = time.monotonic() + 300
    while result["state"] == "submitted" and time.monotonic() < deadline:
        time.sleep(2)
        result = image.exterior_status(run_id)
    if result["state"] != "image_saved":
        raise ValueError(f"Image job did not finish successfully: {result}")
    descriptor = result["images"][0]
    params = {key: descriptor[key] for key in ("filename", "subfolder", "type")}
    response = http.get(image.endpoint + "/view", params=params).raise_for_status()
    if (params["type"] != "output" or not response.content.startswith(PNG)
            or response.content[16:24] != struct.pack(">II", 512, 512)):
        raise ValueError("Saved result is not the expected 512 x 512 output PNG.")
    return f"Exterior graph generated a 512 x 512 PNG. Open on the Station: {response.url}"


def main():
    failed = False
    with httpx.Client(trust_env=False, timeout=20) as http:
        for label, check in (("Qwen vision and tool call", check_qwen), ("ComfyUI GB300 image generation", check_comfy)):
            print(f"Checking {label}...", flush=True)
            try:
                message = check(http)
            except Exception as error:
                print(f"FAIL {label}: {error}", flush=True)
                failed = True
            else:
                print(f"PASS {label}: {message}", flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
