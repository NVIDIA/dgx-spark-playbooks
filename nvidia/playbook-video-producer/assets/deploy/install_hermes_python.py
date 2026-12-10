"""Install the native typed-video Hermes profile in its separate ARM64 venv.

The pinned document parser and cryptography have no win_arm64 wheels. Neither
is needed by local Ollama + the 1.30 MCP stdio client; omit document extraction
and remote auth. MCP 2 imports cryptography even for stdio, so pin 1.30.0,
which Hermes explicitly supports through its SDK compatibility layer.
pywinpty 3.0.5 provides native wheels with the PtyProcess API used by Hermes.
These declared-dependency exceptions remain visible to pip check.
"""
from pathlib import Path
import subprocess
import sys
import tomllib
import json
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vendor/hermes-agent"


def main():
    python = SOURCE / "venv/Scripts/python.exe"
    metadata = tomllib.loads((SOURCE / "pyproject.toml").read_text(encoding="utf-8"))
    dependencies = metadata["project"]["dependencies"] + metadata["project"]["optional-dependencies"]["mcp"]
    excluded = ("firecrawl-anydoc", "cryptography", "pywinpty", "mcp==", "ruamel.yaml")
    dependencies = [d.replace("PyJWT[crypto]", "PyJWT").replace("uvicorn[standard]", "uvicorn")
                    for d in dependencies if not d.startswith(excluded)]
    dependencies.append("pywinpty==3.0.5")
    # stdio transport does not use MCP's remote OAuth/JWT crypto extra.
    with urllib.request.urlopen("https://pypi.org/pypi/mcp/1.30.0/json", timeout=30) as response:
        mcp = json.load(response)
    dependencies += [d.replace("pyjwt[crypto]", "pyjwt") for d in mcp["info"]["requires_dist"]
                     if "extra ==" not in d]
    subprocess.run([str(python), "-m", "pip", "install", "--only-binary=:all:", *dependencies], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "--no-deps", "mcp==1.30.0"], check=True)
    # ruamel.yaml includes its Python parser; its optional C accelerator has no ARM64 wheel.
    subprocess.run([str(python), "-m", "pip", "install", "--no-deps", "ruamel.yaml==0.18.17"], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "--no-deps", "-e", str(SOURCE)], check=True)
    subprocess.run([str(python), "-c", "from mcp import ClientSession, StdioServerParameters"], check=True)
    print("Hermes local typed-video profile installed; document extraction and remote crypto auth are unavailable.")


if __name__ == "__main__":
    main()
