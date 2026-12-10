"""transcribe_native.py - Resolve's own Neural-Engine transcription (TranscribeAudio + GetTranscription),
as an alternative/complement to the Whisper pipeline in tools/transcribe.py.

Re-verified live 2026-09-21 on vendor Resolve Studio 21.1 (ADR-026's original hazard was found on an
OLD custom ARM build and explicitly never re-tested on this one): a single TranscribeAudio() call on a
disposable test clip in a disposable saved project completed cleanly, Resolve stayed healthy before and
after, and the immediately-following GetTranscription() returned real, correctly-timed data matching the
actual audio - not another silent no-op (the exact failure mode a sibling Resolve scripting API has shown
before, see transcript_search.py's own comment about the timeline-subtitle API). GetTranscription() is
new API surface - it did not exist when this was first spiked (ADR-026); that's what unblocks this.

NOT re-verified for BATCH/repeated calls in one session - ADR-026's crash was on REPEATED calls, not a
single one. Keep this to one clip per resolve_op call (see run() below) until that's tested too.

ONE BODY, THREE TRANSPORTS (ADR-043/044) - see resolve_op.py for the rules (builtins only, no imports,
one body per logical operation, JSON-serialisable result).
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "tools"))

# ---- THE operation. Finds ONE clip by name in the current Media Pool folder, transcribes it, reads
# the result back. Deliberately one clip per call (not a bin-wide loop) so a single slow/failing clip
# can't blow the ~60s hard cap on the mcp transport, and so the caller can show real progress.
TRANSCRIBE_BODY = """
def _stem(name):
    n = (name or "").replace("\\\\", "/").rsplit("/", 1)[-1]
    return n.rsplit(".", 1)[0] if "." in n else n

mp = project.GetMediaPool()
folder = mp.GetCurrentFolder()
clips = (folder.GetClipList() or []) if folder else []
target_name = args.get("name")
clip = None
for c in clips:
    if c.GetName() == target_name or _stem(c.GetName()) == _stem(target_name or ""):
        clip = c
        break
if clip is None:
    result = {"error": "clip not found in the current Media Pool folder: " + str(target_name)}
else:
    ok = clip.TranscribeAudio(useSpeakerDetection=True)
    if not ok:
        result = {"error": "TranscribeAudio returned False", "clip": clip.GetName()}
    else:
        t = clip.GetTranscription() or {}
        result = {"clip": clip.GetName(), "fps": clip.GetClipProperty("FPS"),
                   "language": t.get("language"), "segments": t.get("segments") or []}
"""


def run(name, backend=None, timeout=45.0):
    """Transcribe ONE clip (by Media Pool name/stem) via Resolve's native Neural Engine. Returns raw
    Resolve-shaped segments (HH:MM:SS:FF timecodes) - convert with tools/timecode.py, this module has
    no opinion on seconds vs frames, same division of labor as every other resolve_bridge op."""
    import resolve_op
    try:
        return resolve_op.run(TRANSCRIBE_BODY, {"name": name}, backend=backend, timeout=timeout)
    except resolve_op.OpError as e:
        return {"error": str(e)}


if __name__ == "__main__":
    import json
    name = sys.argv[1] if len(sys.argv) > 1 else None
    print(json.dumps(run(name)))
