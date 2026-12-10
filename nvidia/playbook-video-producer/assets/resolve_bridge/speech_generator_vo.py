"""
speech_generator_vo.py - generate scratch VO/dialogue via Resolve's AI Speech Generator
(project.GenerateSpeech), tested live and confirmed working (v21.1, AI Speech Generator Extra
installed 2026-09-16). Runs on whichever backend VP_RESOLVE_BACKEND selects (ADR-041/043).

Confirmed live: GenerateSpeech(settings) failed silently (returned None, no exception) until the
AI Speech Generator Extra was installed via Resolve's own Extras Download Manager - the scripting
docs' "Studio and AI Scripting APIs" section documents this as an Extras-gated call. A None return
here almost always means that Extra isn't installed, not a bad argument.

Confirmed live (2026-09-16): the ACTIVE project can change between calls in a real interactive
Resolve session (observed: current project silently moved from "Tutorial" to "New Project 5"
between two calls seconds apart, independently confirmed on two separate connections to the same
live app). GenerateSpeech writes into whatever project is current AT CALL TIME with no warning if
that isn't the one you expect - result always includes "project" now so this is never silent.

ADR-041/native-resolve-api gotcha this script deliberately avoids: PyFunctionCall (native/shim
transports) takes NO KEYWORD ARGUMENTS - StartRendering(ids, isInteractiveMode=False) raises
TypeError; must be positional. GenerateSpeech(settings) takes exactly one positional dict, so it
is naturally safe here, but any NEW call added to SPEECH_BODY must stay positional-only too.

  python resolve_bridge/speech_generator_vo.py "Three, two, one, action." --voice "Male 1"
  python resolve_bridge/speech_generator_vo.py "Line two." --voice "Male 1" --timeline --track 2
"""
import os
import sys
import json
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# ---- THE operation. Builtins only; `project` injected by all three backends; args: see below.
SPEECH_BODY = """
text = str(args.get("text") or "")
settings = {"TextInput": text, "VoiceModel": args.get("voice") or "Male 1"}
if args.get("custom_voice_file"):
    settings["CustomVoiceFile"] = args["custom_voice_file"]
for key in ("speed", "pitch", "variation"):
    if args.get(key) is not None:
        settings[key[0].upper() + key[1:]] = float(args[key])
if args.get("generation_id") is not None:
    settings["GenerationID"] = int(args["generation_id"])
add_to_tl = bool(args.get("add_to_timeline"))
settings["AddToTimeline"] = add_to_tl
if add_to_tl:
    settings["AudioTrack"] = int(args.get("track") or 0)

if not text:
    result = {"error": "no text given"}
elif len(text) > 350:
    result = {"error": "text exceeds the 350-character limit (" + str(len(text)) +
              " chars) - split into multiple calls"}
elif add_to_tl and not project.GetCurrentTimeline():
    result = {"error": "add_to_timeline requested but no timeline is open - open/create one "
              "first, or drop add_to_timeline to just land it in the media pool"}
else:
    item = project.GenerateSpeech(settings)
    if not item:
        result = {"error": "GenerateSpeech returned nothing - most likely the AI Speech "
                  "Generator Extra isn't installed (Resolve app menu -> Extras Download "
                  "Manager), or VoiceModel/CustomVoiceFile is invalid"}
    else:
        path = ""
        try:
            path = item.GetClipProperty("File Path") or ""
        except Exception:
            pass
        result = {"ok": True, "name": item.GetName(), "id": item.GetUniqueId(),
                  "path": path, "added_to_timeline": add_to_tl,
                  "project": project.GetName()}
"""


def generate_speech(text, voice="Male 1", custom_voice_file=None, speed=None, pitch=None,
                     variation=None, generation_id=None, add_to_timeline=False, track=0):
    """Runs on whichever backend VP_RESOLVE_BACKEND selects. Always returns a dict - a failure
    (Extra not installed, no timeline, text too long) is data, not an exception."""
    import resolve_op
    op_args = {"text": text, "voice": voice, "custom_voice_file": custom_voice_file,
               "speed": speed, "pitch": pitch, "variation": variation,
               "generation_id": generation_id, "add_to_timeline": bool(add_to_timeline),
               "track": track}
    try:
        return resolve_op.run(SPEECH_BODY, op_args, timeout=60)
    except resolve_op.OpError as e:
        return {"error": str(e)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Generate scratch VO via Resolve's AI Speech Generator")
    p.add_argument("text", help="text to synthesize (max 350 chars)")
    p.add_argument("--voice", default="Male 1", help="'Female 1', 'Male 1', or 'Custom Voice'")
    p.add_argument("--custom-voice-file", help="path to custom voice file (with --voice 'Custom Voice')")
    p.add_argument("--speed", type=float, help="-10.0 to 10.0")
    p.add_argument("--pitch", type=float, help="-2.0 to 2.0")
    p.add_argument("--variation", type=float, help="0.0 to 1.0")
    p.add_argument("--generation-id", type=int, help="reproducible seed (> 0)")
    p.add_argument("--timeline", action="store_true", help="add the result to the current timeline")
    p.add_argument("--track", type=int, default=0, help="audio track number (0 = new track)")
    a = p.parse_args()
    print(json.dumps(generate_speech(
        a.text, voice=a.voice, custom_voice_file=a.custom_voice_file, speed=a.speed,
        pitch=a.pitch, variation=a.variation, generation_id=a.generation_id,
        add_to_timeline=a.timeline, track=a.track,
    ), indent=2))
