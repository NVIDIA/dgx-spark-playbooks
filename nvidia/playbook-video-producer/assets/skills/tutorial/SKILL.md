---
name: tutorial
description: "Enter/leave the guided TUTORIAL - a hands-on tour that TEACHES the user the real commands (ingest → organize → chop → find → reframe/track → export). It COACHES one command at a time; the USER types that command and the normal tool runs it, then the tour advances on its own. Call this ONLY to start/stop/reset/status - NOT to run the steps (the user runs those by typing the real commands). action='start' for 'give me a tutorial', 'show me what you can do', 'walk me through it', 'start/begin the tutorial'. action='stop' for 'stop/exit the tutorial'. action='reset' for 'reset/restart the tutorial' (clears the tour's bins). action='status' for 'where are we in the tutorial'. Do NOT call this for 'next'/'continue' - there is no 'next'. Relay the reply verbatim (it's the coaching script)."
when_to_use: "Enter/leave the guided TUTORIAL - a hands-on tour that TEACHES the user the real commands (ingest → organize → chop → find → reframe/track → export). It COACHES one command at a time; the USER types that command and the normal tool runs it, then the tour advances on its own. Call this ONLY to start/stop/reset/status - NOT to run the steps (the user runs those by typing the real commands). action='start' for 'give me a tutorial', 'show me what you can do', 'walk me through it', 'start/begin the tutorial'. action='stop' for 'stop/exit the tutorial'. action='reset' for 'reset/restart the tutorial' (clears the tour's bins). action='status' for 'where are we in the tutorial'. Do NOT call this for 'next'/'continue' - there is no 'next'. Relay the reply verbatim (it's the coaching script)."
generated_from: surfaces/agent_core.py TOOLS["tutorial"]
---

# tutorial

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["tutorial"]` ->
> `_tutorial()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `action` (string): start | stop | reset | status
