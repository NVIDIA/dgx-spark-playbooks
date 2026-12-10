"""library_server.py - a small standalone local server for browsing every prepped clip and editing
its transcript + visual-frame descriptions, with real frame-accurate video playback.

This server starts on demand through the open_clip_library tool (agent_core.py).
It follows the same "tool call -> browser
opens" shape as show_prep_status_window, except this one needs a live backend because SAVING an edit
has to write back to data/transcripts/<clip>.json and data/index/<clip>.json - a static popup can't
do that (browsers can't write local files from a file:// page).

Editing a visual description re-embeds it immediately (visual_index.save_embeddings) so search stays
consistent with what's on screen - an edited description that was never re-embedded would silently
keep matching (or failing to match) on its STALE vector, which is a worse bug than not editing at all.

  python surfaces/library_server.py            # serves on LIBRARY_PORT (default 8091)
"""
from __future__ import annotations
import os
import sys
import json
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, HERE)

from flask import Flask, jsonify, request, Response, abort
from werkzeug.serving import make_server
import visual_index

app = Flask(__name__)
DATA = os.path.join(ROOT, "data")
INDEX_DIR = os.path.join(DATA, "index")
TRANSCRIPT_DIR = os.path.join(DATA, "transcripts")

# Filenames in data/index/ that are project state, not a clip's visual index - never list these as
# "clips" in the library (they're missing the "frames"/"video" keys a real index has, but checking
# by name up front is cheaper than opening+inspecting every json in the folder).
_NOT_A_CLIP = {"prep_status.json", "prep_job_paths.json", "_binpaths.json", "find_cache.json",
               "find_across_plan.json", "cut_plan.json", "sort_plan.json", "metadata_plan.json",
               "deliverables.json", "extract_job.json"}


def _clip_stems():
    if not os.path.isdir(INDEX_DIR):
        return []
    return sorted(
        os.path.splitext(f)[0] for f in os.listdir(INDEX_DIR)
        if f.endswith(".json") and f not in _NOT_A_CLIP and not f.endswith("_audio.json")
    )


def _load_index(stem):
    p = os.path.join(INDEX_DIR, stem + ".json")
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _load_transcript(stem):
    p = os.path.join(TRANSCRIPT_DIR, stem + ".json")
    try:
        return json.load(open(p, encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _resolve_video_path(idx):
    """The index stores 'video' relative to ROOT when possible (visual_index.build_index), absolute
    when the source is on a different drive. Try both; None if the file's genuinely gone (moved/
    deleted since prep) so the UI can say so instead of a broken <video> tag."""
    v = (idx or {}).get("video") or ""
    for candidate in (v, os.path.join(ROOT, v)):
        if candidate and os.path.isfile(candidate):
            return os.path.abspath(candidate)
    return None


def _esc(s):
    return (str(s or "")).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


PAGE_STYLE = """body{margin:0;background:#0c0d10;color:#e9ecf1;font:14px -apple-system,Segoe UI,Roboto,sans-serif}
a{color:#76b900;text-decoration:none} a:hover{text-decoration:underline}
.wrap{max-width:1100px;margin:0 auto;padding:24px}
table{border-collapse:collapse;width:100%}
td,th{padding:8px 10px;border-top:1px solid #282b33;text-align:left;font-size:13px}
th{color:#9aa3b2}
.seg{display:flex;gap:10px;align-items:flex-start;padding:6px 0;border-top:1px solid #1c2027}
.seg .tc{color:#9aa3b2;width:80px;flex:none;padding-top:6px;cursor:pointer}
.seg .tc:hover{color:#76b900}
.seg textarea{flex:1;background:#14161b;color:#e9ecf1;border:1px solid #282b33;border-radius:6px;
  padding:6px 8px;font:13px inherit;resize:vertical;min-height:34px}
button{background:#76b900;color:#0c0d10;border:none;border-radius:6px;padding:8px 16px;font-weight:700;
  cursor:pointer;margin-top:10px}
button:hover{background:#8fd400}
.savemsg{margin-left:12px;color:#9aa3b2;font-size:13px}
h1,h2{margin:0 0 12px}
.col{flex:1;min-width:340px}
.cols{display:flex;gap:28px;flex-wrap:wrap;margin-top:16px}"""


@app.route("/")
def library():
    rows = []
    for stem in _clip_stems():
        idx = _load_index(stem) or {}
        tr = _load_transcript(stem)
        n_frames = len(idx.get("frames") or [])
        n_segs = len((tr or {}).get("segments") or [])
        dur = idx.get("duration")
        durstr = f"{int(dur // 60)}:{int(dur % 60):02d}" if dur else "?"
        thumb = (f'<a href="/clip/{_esc(stem)}"><img src="/thumb/{_esc(stem)}" loading="lazy" '
                 f'style="width:120px;height:68px;object-fit:cover;border-radius:4px;background:#1c2027;'
                 f'display:block" onerror="this.style.visibility=\'hidden\'"></a>')
        rows.append(f'<tr><td>{thumb}</td><td><a href="/clip/{_esc(stem)}">{_esc(stem)}</a></td>'
                    f'<td>{durstr}</td><td>{n_frames} frame(s)</td>'
                    f'<td>{n_segs} segment(s)' + ('' if tr else ' <span style="color:#9aa3b2">(none)</span>')
                    + '</td></tr>')
    body = ("<table><tr><th></th><th>Clip</th><th>Duration</th><th>Visual index</th><th>Transcript</th></tr>"
            + "".join(rows) + "</table>") if rows else "<p style='color:#9aa3b2'>No prepped clips yet.</p>"
    return f"""<!doctype html><meta charset=utf-8><title>Clip library</title><style>{PAGE_STYLE}</style>
<div class="wrap"><h1>Prepped clips ({len(rows)})</h1><p><a href="/aliases">manage name aliases &rarr;</a></p>{body}</div>"""


_THUMB_DIR = os.path.join(INDEX_DIR, "_thumbs")


@app.route("/thumb/<stem>")
def thumb(stem):
    """A small cached JPEG for the library grid - extracted ONCE per clip (disk-cached under
    data/index/_thumbs/), not re-extracted on every page load. Picks the middle sampled frame's
    timestamp from the visual index when one exists (a real, VLM-described moment, not just frame 0
    which is often a black/fade-in frame) - falls back to the clip's midpoint duration otherwise."""
    import subprocess
    cache = os.path.join(_THUMB_DIR, stem + ".jpg")
    if os.path.exists(cache):
        return Response(open(cache, "rb").read(), mimetype="image/jpeg")
    idx = _load_index(stem)
    if idx is None:
        abort(404)
    path = _resolve_video_path(idx)
    if not path:
        abort(404)
    frames = idx.get("frames") or []
    t = frames[len(frames) // 2]["t"] if frames else (idx.get("duration") or 0) / 2
    os.makedirs(_THUMB_DIR, exist_ok=True)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{t}", "-i", path,
                    "-frames:v", "1", "-vf", "scale=240:-1", "-q:v", "5", "-y", cache], check=False)
    if not os.path.exists(cache):
        abort(404)
    return Response(open(cache, "rb").read(), mimetype="image/jpeg")


@app.route("/aliases")
def aliases_page():
    import transcript_search
    al = transcript_search.load_aliases()
    rows = "".join(
        f'<tr><td>{_esc(a)}</td><td>{_esc(c)}</td>'
        f'<td><button class="danger" onclick="removeAlias(this.dataset.a,this.dataset.c)" '
        f'data-a="{_esc(a)}" data-c="{_esc(c)}">remove</button></td></tr>'
        for a, cs in sorted(al.items()) for c in cs)
    table = (f'<table><tr><th>Alias (what you say)</th><th>Canonical (what\'s actually in the data)</th>'
             f'<th></th></tr>{rows}</table>') if al else "<p style='color:#9aa3b2'>No aliases taught yet.</p>"
    return f"""<!doctype html><meta charset=utf-8><title>Name aliases</title><style>{PAGE_STYLE}
.danger{{background:#7a2323;color:#fca5a5;padding:4px 10px;font-size:12px;margin:0}}
.danger:hover{{background:#9c2e2e}}
input{{background:#14161b;color:#e9ecf1;border:1px solid #282b33;border-radius:6px;padding:7px 9px;font:13px inherit}}</style>
<div class="wrap">
<p><a href="/">&larr; clip library</a></p>
<h1>Name aliases ({len(al)})</h1>
<p style="color:#9aa3b2">One alias can have several entries (add it again with another canonical); searching it matches any of them.</p>
<p style="color:#9aa3b2">Teaches BOTH transcript search and visual search that a name you say shows up differently
in the data - a garbled transcript spelling, or a VLM description that named something generically instead of
by its proper noun. Every add/remove is logged to data/name_aliases.log.</p>
{table}
<h2 style="margin-top:24px">Add an alias</h2>
<div style="display:flex;gap:10px;align-items:center">
<input id="a" placeholder="what you say, e.g. golden gate bridge" style="flex:1">
<input id="c" placeholder="how it appears in the data, e.g. iconic orange suspension bridge" style="flex:1">
<button onclick="addAlias()">Add</button>
</div>
<span class="savemsg" id="amsg"></span>
</div>
<script>
async function addAlias(){{
  const alias=document.getElementById('a').value.trim(),canonical=document.getElementById('c').value.trim();
  if(!alias||!canonical)return;
  const r=await fetch('/api/add_alias',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{alias,canonical}})}});
  if(r.ok)location.reload(); else document.getElementById('amsg').textContent='add failed';
}}
async function removeAlias(alias,canonical){{
  const r=await fetch('/api/remove_alias',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{alias,canonical}})}});
  if(r.ok)location.reload(); else alert('remove failed');
}}
</script>"""


@app.route("/api/add_alias", methods=["POST"])
def api_add_alias():
    import transcript_search
    d = request.json or {}
    alias, canonical = (d.get("alias") or "").strip(), (d.get("canonical") or "").strip()
    if not alias or not canonical:
        return jsonify({"ok": False, "error": "alias and canonical are both required"}), 400
    transcript_search.add_alias(alias, canonical)
    return jsonify({"ok": True})


@app.route("/api/remove_alias", methods=["POST"])
def api_remove_alias():
    import transcript_search
    d = request.json or {}
    alias = (d.get("alias") or "").strip()
    ok, removed = transcript_search.remove_alias(alias, (d.get("canonical") or "").strip() or None)
    return jsonify({"ok": ok, "removed_canonical": removed})


@app.route("/video/<stem>")
def video(stem):
    """Streams the ORIGINAL source file for <video> playback - resolved only via a real clip's own
    index (never an arbitrary path from the request), so this can't be used to read random files."""
    idx = _load_index(stem)
    if idx is None:
        abort(404)
    path = _resolve_video_path(idx)
    if not path:
        abort(404)
    range_header = request.headers.get("Range")
    size = os.path.getsize(path)
    if not range_header:
        with open(path, "rb") as f:
            data = f.read()
        return Response(data, 200, mimetype="video/mp4",
                        headers={"Content-Length": str(size), "Accept-Ranges": "bytes"})
    # HTML5 <video> scrubbing needs real Range support, or seeking silently fails/re-downloads.
    start_s, _, end_s = range_header.replace("bytes=", "").partition("-")
    start = int(start_s) if start_s else 0
    end = min(int(end_s), size - 1) if end_s else size - 1
    with open(path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start + 1)
    return Response(chunk, 206, mimetype="video/mp4", headers={
        "Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes",
        "Content-Length": str(len(chunk))})


@app.route("/clip/<stem>")
def clip_editor(stem):
    idx = _load_index(stem)
    if idx is None:
        abort(404)
    tr = _load_transcript(stem) or {"segments": []}
    has_video = _resolve_video_path(idx) is not None
    video_html = (f'<video id="v" controls style="width:100%;max-height:360px;background:#000" '
                 f'src="/video/{_esc(stem)}"></video>') if has_video else \
                 '<p style="color:#9aa3b2">Source file not found on disk (moved/deleted since prep) - editing still works, just no playback.</p>'
    frame_rows = "".join(
        f'<div class="seg"><div class="tc" onclick="seek({f["t"]})">{_esc(f["tc"])}</div>'
        f'<textarea data-t="{f["t"]}" class="vdesc">{_esc(f["desc"])}</textarea></div>'
        for f in (idx.get("frames") or []))
    seg_rows = "".join(
        f'<div class="seg"><div class="tc" onclick="seek({s["start_s"]})">{_esc(_mmss(s["start_s"]))}</div>'
        f'<textarea data-start="{s["start_s"]}" data-end="{s.get("end_s", s["start_s"])}" '
        f'class="tseg">{_esc(s["text"])}</textarea></div>'
        for s in (tr.get("segments") or []))
    return f"""<!doctype html><meta charset=utf-8><title>{_esc(stem)}</title><style>{PAGE_STYLE}</style>
<div class="wrap">
<p><a href="/">&larr; all clips</a></p>
<h1>{_esc(stem)}</h1>
{video_html}
<div class="cols">
<div class="col"><h2>Visual descriptions (click a time to seek)</h2>
{frame_rows or '<p style="color:#9aa3b2">No visual index.</p>'}
<button onclick="saveVisual('{_esc(stem)}')">Save visual descriptions</button>
<span class="savemsg" id="vmsg"></span></div>
<div class="col"><h2>Transcript (click a time to seek)</h2>
{seg_rows or '<p style="color:#9aa3b2">No transcript.</p>'}
<button onclick="saveTranscript('{_esc(stem)}')">Save transcript</button>
<span class="savemsg" id="tmsg"></span></div>
</div>
</div>
<script>
function seek(t){{const v=document.getElementById('v');if(v){{v.currentTime=t;v.play();}}}}
async function saveVisual(stem){{
  const frames=[...document.querySelectorAll('.vdesc')].map(el=>({{t:parseFloat(el.dataset.t),desc:el.value}}));
  const r=await fetch('/api/save_visual/'+stem,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{frames}})}});
  document.getElementById('vmsg').textContent=r.ok?'saved + re-indexed for search':'save failed';
}}
async function saveTranscript(stem){{
  const segments=[...document.querySelectorAll('.tseg')].map(el=>({{start_s:parseFloat(el.dataset.start),end_s:parseFloat(el.dataset.end),text:el.value}}));
  const r=await fetch('/api/save_transcript/'+stem,{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify({{segments}})}});
  document.getElementById('tmsg').textContent=r.ok?'saved':'save failed';
}}
</script>"""


def _mmss(t):
    t = t or 0
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


@app.route("/api/save_visual/<stem>", methods=["POST"])
def save_visual(stem):
    idx = _load_index(stem)
    if idx is None:
        return jsonify({"ok": False, "error": "no such clip"}), 404
    edits = {round(f["t"], 1): f["desc"] for f in (request.json or {}).get("frames") or []}
    for f in idx.get("frames") or []:
        if round(f["t"], 1) in edits:
            f["desc"] = edits[round(f["t"], 1)]
    out = os.path.join(INDEX_DIR, stem + ".json")
    json.dump(idx, open(out, "w", encoding="utf-8"), indent=2)
    visual_index.save_embeddings(idx, out)   # re-embed so search matches the EDITED text, not the stale one
    return jsonify({"ok": True})


@app.route("/api/save_transcript/<stem>", methods=["POST"])
def save_transcript(stem):
    tr = _load_transcript(stem) or {"source": "manual-edit", "segments": []}
    tr["segments"] = (request.json or {}).get("segments") or []
    os.makedirs(TRANSCRIPT_DIR, exist_ok=True)
    json.dump(tr, open(os.path.join(TRANSCRIPT_DIR, stem + ".json"), "w", encoding="utf-8"), indent=2)
    return jsonify({"ok": True})


def serve(port):
    """Stop cooperatively, draining active requests before releasing the process."""
    stop = Path(DATA) / 'index/library_stop.flag'
    stop.unlink(missing_ok=True)
    with make_server('127.0.0.1', port, app, threaded=True) as server:
        server.daemon_threads = False  # server_close waits for active saves/playback.
        server.timeout = 0.25
        while not stop.exists():
            server.handle_request()
    stop.unlink(missing_ok=True)


if __name__ == "__main__":
    serve(int(os.environ.get("LIBRARY_PORT", "8091")))
