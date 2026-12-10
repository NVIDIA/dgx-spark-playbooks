"""Native architecture and pinned-download gates, without hardware or downloads."""
import importlib.util
from pathlib import Path
import struct
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from native_audit import inspect_pe, native_process_view


def pe_fixture(machine, ranges=None):
    data = bytearray(2048)
    data[:2] = b"MZ"
    struct.pack_into("<I", data, 60, 128)
    data[128:132] = b"PE\0\0"
    struct.pack_into("<HH", data, 132, machine, 1)
    struct.pack_into("<H", data, 148, 240)
    optional = 152
    struct.pack_into("<H", data, optional, 0x20B)
    struct.pack_into("<Q", data, optional + 24, 0x140000000)
    struct.pack_into("<I", data, optional + 108, 16)
    struct.pack_into("<IIII", data, optional + 240 + 8, 1536, 4096, 1536, 512)
    if ranges is not None:
        struct.pack_into("<II", data, optional + 192, 4096, 208)
        struct.pack_into("<I", data, 512, 208)
        struct.pack_into("<Q", data, 712, 0x140001100)
        struct.pack_into("<III", data, 768, 1, 0x1200, len(ranges))
        for i, kind in enumerate(ranges):
            struct.pack_into("<II", data, 1024 + i * 8, 0x2000 + i * 256 + kind, 128)
    return data


@pytest.mark.parametrize("machine,ranges,native", [
    (0xAA64, None, True), (0x8664, None, False), (0x14C, None, False),
    (0x8664, [0, 1], True), (0x8664, [1, 2], False), (0x8664, [3], False),
    (0x8664, [], False),
])
def test_pe_code_maps(tmp_path, machine, ranges, native):
    path = tmp_path / "image.exe"
    path.write_bytes(pe_fixture(machine, ranges))
    assert inspect_pe(path)["native"] is native


def test_bad_or_missing_image_fails_closed(tmp_path):
    assert not inspect_pe(tmp_path / "missing")["native"]
    path = tmp_path / "broken.exe"
    path.write_bytes(b"MZ")
    assert "error" in inspect_pe(path)


def test_arm64_label_with_32bit_optional_header_is_rejected(tmp_path):
    data = pe_fixture(0xAA64)
    struct.pack_into("<H", data, 152, 0x10B)
    path = tmp_path / "invalid.exe"
    path.write_bytes(data)
    assert not inspect_pe(path)["native"]


def test_native_process_accepts_arm64x_view_but_not_x64_or_hybrid_process():
    executable = {"machine": "0xAA64", "native": True, "chpe": False}
    identity = {"wow64_machine": "0x0000", "host_machine": "0xAA64", "executable": executable}
    arm64x = {"machine": "0xAA64", "native": False,
              "code_bytes": {"ARM64": 100, "ARM64EC": 100, "AMD64": 16, "unknown": 0}}
    assert native_process_view(identity, [arm64x])
    assert not native_process_view(identity, [{"machine": "0x8664", "native": False}])
    assert not native_process_view({**identity, "wow64_machine": "0x8664"}, [arm64x])
    assert not native_process_view({**identity, "executable": {**executable, "chpe": True}}, [arm64x])
    assert not native_process_view(identity, [{**arm64x, "error": "malformed"}])


def test_download_hash_mismatch_does_not_replace_existing_file(tmp_path, monkeypatch):
    import io
    spec = importlib.util.spec_from_file_location("native_assets", ROOT / "deploy/install_native_assets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    target = tmp_path / "asset.zip"
    target.write_bytes(b"previous install")
    def response(*args, **kwargs):
        stream = io.BytesIO(b"bad download")
        stream.status = 200
        stream.headers = {}
        return stream
    monkeypatch.setattr(module.urllib.request, "urlopen", response)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    with pytest.raises(ValueError, match="SHA-256"):
        module.download("https://example.invalid/asset", target, "0" * 64)
    assert target.read_bytes() == b"previous install"
    assert not target.with_suffix(".zip.part").exists()


@pytest.mark.parametrize("invalid_member", ["../outside.exe", "bin/tool.exe"])
def test_invalid_archive_does_not_replace_install(tmp_path, monkeypatch, invalid_member):
    import zipfile
    spec = importlib.util.spec_from_file_location("native_assets", ROOT / "deploy/install_native_assets.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "ROOT", tmp_path)
    destination = tmp_path / "vendor/tool"
    destination.mkdir(parents=True)
    (destination / "tool.exe").write_bytes(b"keep existing")
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(invalid_member, pe_fixture(0x8664))
    monkeypatch.setattr(module, "download", lambda *args: archive)
    with pytest.raises(ValueError):
        module.install("tool", {"destination": "vendor/tool", "entrypoint": "tool.exe",
                               "url": "https://example.invalid", "sha256": "0" * 64})
    assert (destination / "tool.exe").read_bytes() == b"keep existing"
    assert not (tmp_path / "outside.exe").exists()


def test_hermes_config_rerun_preserves_other_settings(tmp_path, monkeypatch):
    import yaml
    spec = importlib.util.spec_from_file_location("configure_hermes", ROOT / "deploy/configure_hermes.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # A checkout path with spaces exercises absolute MCP command/argument handling.
    checkout = tmp_path / "project with spaces"
    home = checkout / "vendor/hermes-home"
    home.mkdir(parents=True)
    monkeypatch.setattr(module, "ROOT", checkout)
    monkeypatch.setattr(module, "HOME", home)
    path = home / "config.yaml"
    path.write_text(yaml.safe_dump({"theme": "existing", "mcp_servers": {"other": {"command": "keep"}}}))
    module.main()
    first = path.read_bytes()
    module.main()
    assert path.read_bytes() == first
    config = yaml.safe_load(first)
    assert config["theme"] == "existing"
    assert config["mcp_servers"]["other"]["command"] == "keep"
    assert len(config["custom_providers"]) == 1
    assert config['mcp_servers']['video_producer']['command'] == str(checkout / '.venv/Scripts/python.exe')
    assert 'video_producer' in config['plugins']['disabled']
    assert (checkout / ".env").read_text().count("VP_TRANSCRIBE_BACKEND=") == 1


def test_crashing_native_ffmpeg_preserves_existing_install(tmp_path, monkeypatch):
    import zipfile
    spec = importlib.util.spec_from_file_location('native_assets', ROOT / 'deploy/install_native_assets.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, 'ROOT', tmp_path)
    destination = tmp_path / 'vendor/ffmpeg'
    destination.mkdir(parents=True)
    existing = destination / 'ffmpeg.exe'
    existing.write_bytes(b'previous working version')
    archive = tmp_path / 'ffmpeg.zip'
    with zipfile.ZipFile(archive, 'w') as bundle:
        for name in ('ffmpeg.exe', 'ffprobe.exe'):
            bundle.writestr('bin/' + name, pe_fixture(0xAA64))
    monkeypatch.setattr(module, 'download', lambda *a: archive)
    monkeypatch.setattr(module, 'probe_version', lambda p: {'passed': False, 'error': '0xc0000005'})
    with pytest.raises(RuntimeError, match='startup check failed'):
        module.install('ffmpeg', {'destination': 'vendor/ffmpeg', 'entrypoint': 'ffmpeg.exe',
                                 'url': 'https://example.invalid/asset', 'sha256': '0' * 64})
    assert existing.read_bytes() == b'previous working version'
    assert not (destination / 'ffprobe.exe').exists()
