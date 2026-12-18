"""Set the local model and the two stdio connectors in a dedicated AEC profile."""
from pathlib import Path
import os
import sys
import tempfile
import yaml

def configure(config, assets):
    data = (yaml.safe_load(config.read_text(encoding="utf-8-sig")) or {}) if config.exists() else {}
    before = config.read_bytes() if config.exists() else None
    model = data.setdefault("model", {})
    model.update(provider="custom", default="aec-qwen", base_url="http://127.0.0.1:8080/v1", context_length=65536)
    scripts = Path(sys.executable).parent
    servers = data.setdefault("mcp_servers", {})
    for name, command, args, allowed in (
        ("freecad", scripts/"freecad-mcp.exe", [], ["get_rpc_status","list_documents","get_objects","get_view"]),
        ("aec_image", scripts/"python.exe", [str(assets/"comfy_mcp.py")], ["image_health","finish_exterior","exterior_status"]),
    ):
        if not command.is_file(): raise FileNotFoundError(command)
        servers[name] = dict(command=str(command), args=args, tools={"include":allowed})
    encoded = yaml.safe_dump(data, allow_unicode=True, sort_keys=False).encode("utf-8")
    if encoded == before: return
    if before is not None:
        with tempfile.NamedTemporaryFile(dir=config.parent, prefix="config-before-aec-", suffix=".yaml", delete=False) as backup:
            backup.write(before)
    config.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=config.parent, delete=False) as tmp:
        tmp.write(encoded)
    os.replace(tmp.name,config)

if __name__ == "__main__":
    configure(Path(sys.argv[1]), Path(sys.argv[2]).resolve())
