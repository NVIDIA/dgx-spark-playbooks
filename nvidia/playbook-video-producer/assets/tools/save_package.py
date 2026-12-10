"""
save_package.py - bundle the clips the agent produced into a dated DELIVERY PACKAGE.

The last step of a real editing session: "save the media package" -> collect every clip we
made (reframes, highlights, renders), copy them into one dated folder, and write a manifest
(machine-readable JSON + a browsable index.html with inline previews). So the artist walks away
with a single folder of finished media, not scattered outputs.

Fully local, no dependencies beyond the stdlib. Native-ARM friendly.

  from tools import save_package
  pkg_dir, manifest = save_package.save_package(items=[...paths...], name="jensen_verticals")
  # or bundle a whole directory:
  save_package.save_package_dir("data/highlights", name="highlights_reel")

CLI:
  python tools/save_package.py data/highlights --name demo_package
"""
from __future__ import annotations
import os
import sys
import json
import shutil
import datetime
from html import escape
from urllib.parse import quote

if __package__:
    from .media_safety import assert_distinct_output
else:
    from media_safety import assert_distinct_output

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))


def display_path(path):
    try:
        return os.path.relpath(path, ROOT).replace('\\', '/')
    except ValueError:
        return os.path.abspath(path).replace('\\', '/')

MEDIA_EXTS = (".mp4", ".mov", ".mkv", ".webm", ".jpg", ".jpeg", ".png", ".wav", ".mp3", ".m4a")


def _abs(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def _safe_name(name):
    keep = "-_.() "
    cleaned = "".join(c for c in str(name) if c.isalnum() or c in keep).strip().replace(" ", "_")
    return cleaned or "package"


def _human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n/1:.0f} {unit}" if False else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def save_package(items, name=None, out_root=None, stamp=None):
    """Copy `items` (a list of file paths, abs or repo-relative) into a dated package folder
    with manifest.json + index.html. Missing files are skipped and recorded. Returns
    (package_dir, manifest_dict)."""
    out_root = _abs(out_root or os.path.join("data", "packages"))
    stamp = stamp or datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    pkg_name = _safe_name(name or f"package_{stamp}")
    pkg_dir = os.path.join(out_root, pkg_name)
    sources = [_abs(it) for it in dict.fromkeys(items or [])]
    seen, planned = {os.path.normcase("manifest.json"), os.path.normcase("index.html")}, []
    for src in sources:
        if not os.path.exists(src):
            continue
        base = os.path.basename(src)
        dst_base, i = base, 1
        while os.path.normcase(dst_base) in seen:
            stem, ext = os.path.splitext(base)
            dst_base = f"{stem}_{i}{ext}"
            i += 1
        seen.add(os.path.normcase(dst_base))
        planned.append((src, dst_base))
    # Preflight the entire package: an early copy must never overwrite a later source.
    for dst in [os.path.join(pkg_dir, base) for _, base in planned] + [
            os.path.join(pkg_dir, "manifest.json"), os.path.join(pkg_dir, "index.html")]:
        for src in sources:
            assert_distinct_output(src, dst)
    os.makedirs(pkg_dir, exist_ok=True)

    saved, missing, total = [], [display_path(src) for src in sources if not os.path.exists(src)], 0
    for src, dst_base in planned:
        shutil.copy2(src, os.path.join(pkg_dir, dst_base))
        sz = os.path.getsize(src)
        total += sz
        saved.append({"file": dst_base, "bytes": sz, "size": _human(sz),
                      "source": display_path(src)})

    manifest = {
        "package": pkg_name,
        "created": stamp,
        "count": len(saved),
        "total_bytes": total,
        "total_size": _human(total) if saved else "0 B",
        "items": saved,
        "missing": missing,
    }
    with open(os.path.join(pkg_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    _write_index(pkg_dir, manifest)
    try:                                          # ledger it so `where_is_it` always finds it
        import output_paths
        output_paths.register(pkg_dir, "packages", note=f"{len(saved)} item(s)")
    except Exception:
        pass
    return pkg_dir, manifest


def save_package_dir(folder, name=None, exts=MEDIA_EXTS, **kw):
    """Bundle every media file in `folder` (non-recursive) into a package."""
    fld = _abs(folder)
    items = [os.path.join(fld, f) for f in sorted(os.listdir(fld))
             if f.lower().endswith(tuple(exts))] if os.path.isdir(fld) else []
    return save_package(items, name=name or _safe_name(os.path.basename(fld.rstrip("/\\"))), **kw)


def _write_index(pkg_dir, manifest):
    """A browsable index.html for the package — inline video/image previews + a file list."""
    def card(it):
        f = it["file"]
        low = f.lower()
        url = escape(quote(f, safe=""))
        f = escape(f)
        if low.endswith((".mp4", ".mov", ".mkv", ".webm")):
            media = f'<video src="{url}" controls preload="metadata" muted playsinline ' \
                    'style="width:100%;display:block;background:#000;max-height:260px;object-fit:contain"></video>'
        elif low.endswith((".jpg", ".jpeg", ".png")):
            media = f'<img src="{url}" alt="{f}" loading="lazy" ' \
                    'style="width:100%;display:block;background:#000;max-height:260px;object-fit:contain">'
        else:
            media = '<div style="padding:26px;text-align:center;color:#9aa3b2">audio / file</div>'
        return (f'<div style="background:#16181d;border:1px solid #282b33;border-radius:12px;overflow:hidden">'
                f'{media}<div style="padding:9px 12px"><div style="font-weight:700;font-size:13.5px;'
                f'word-break:break-all">{f}</div><div style="font-size:12px;color:#9aa3b2">{escape(it["size"])}</div></div></div>')
    cards = "".join(card(it) for it in manifest["items"]) or \
        '<p style="color:#9aa3b2">No media in this package.</p>'
    miss = ("" if not manifest["missing"] else
            '<p style="color:#f2b134;font-size:13px">Skipped (not found): '
            + escape(", ".join(manifest["missing"])) + "</p>")
    html = f"""<!doctype html><meta charset=utf-8>
<title>Media package - {escape(manifest['package'])}</title>
<body style="margin:0;background:#0c0d10;color:#e9ecf1;font:15px system-ui,-apple-system,Segoe UI,sans-serif">
<div style="max-width:1000px;margin:0 auto;padding:26px">
<h1 style="margin:0 0 2px">📦 {escape(manifest['package'])}</h1>
<p style="color:#9aa3b2;margin:2px 0 18px">{manifest['count']} clips · {escape(manifest['total_size'])} · saved {escape(manifest['created'])}
 · all rendered locally on the RTX Spark</p>
{miss}
<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(220px,1fr));gap:14px">{cards}</div>
</div></body>"""
    with open(os.path.join(pkg_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(html)


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    name = None
    if "--name" in argv:
        i = argv.index("--name")
        name = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    if not argv:
        print("usage: save_package.py <dir | file...> [--name NAME]")
        return 2
    if len(argv) == 1 and os.path.isdir(_abs(argv[0])):
        pkg_dir, man = save_package_dir(argv[0], name=name)
    else:
        pkg_dir, man = save_package(argv, name=name)
    print(f"packaged {man['count']} clips ({man['total_size']}) -> {display_path(pkg_dir)}")
    print(f"  index: {display_path(os.path.join(pkg_dir, 'index.html'))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
