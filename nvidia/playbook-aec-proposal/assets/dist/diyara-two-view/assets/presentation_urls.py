"""Recognize only the loopback Station editor in the dedicated Edge profile."""
from urllib.parse import urlsplit


def is_comfy_editor(url):
    parts = urlsplit(url)
    return (parts.scheme == "http" and parts.netloc == "127.0.0.1:8188"
            and (parts.path in ("", "/") or parts.path.startswith(("/workflow/", "/workflows/"))))
