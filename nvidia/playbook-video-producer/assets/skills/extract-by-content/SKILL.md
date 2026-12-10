---
name: extract-by-content
description: "Go through EVERY video in the open Resolve bin(s) and extract fixed-length clips grouped by CONTENT TYPE, building one Resolve BIN per content type (each clip becomes its OWN timeline inside that bin) and rendering the clips out. Use for 'go through the footage in these bins and pull 300-frame clips of fast gameplay / slow gameplay / podcasts / natural fast movement (sports,racing) / natural slow pans / movies, one bin per type, export them, named by source + type'. It measures motion (fast vs slow) and uses the vision model for content type. `categories` = the content types the user asked for (their words are fine, e.g. 'fast paced gameplay'). length+unit = clip size (default 300 frames; unit 'frames' or 'seconds'). export=true renders the clips out (default true; export=false = build bins/timelines only, no render). name_by 'timestamp' (default) or 'frames' -> files named <source>_<contenttype>_<stamp>. per_video = how many clips per type per video (default 3; raise it for 'all/every')."
when_to_use: "Go through EVERY video in the open Resolve bin(s) and extract fixed-length clips grouped by CONTENT TYPE, building one Resolve BIN per content type (each clip becomes its OWN timeline inside that bin) and rendering the clips out. Use for 'go through the footage in these bins and pull 300-frame clips of fast gameplay / slow gameplay / podcasts / natural fast movement (sports,racing) / natural slow pans / movies, one bin per type, export them, named by source + type'. It measures motion (fast vs slow) and uses the vision model for content type. `categories` = the content types the user asked for (their words are fine, e.g. 'fast paced gameplay'). length+unit = clip size (default 300 frames; unit 'frames' or 'seconds'). export=true renders the clips out (default true; export=false = build bins/timelines only, no render). name_by 'timestamp' (default) or 'frames' -> files named <source>_<contenttype>_<stamp>. per_video = how many clips per type per video (default 3; raise it for 'all/every')."
generated_from: surfaces/agent_core.py TOOLS["extract_by_content"]
---

# extract_by_content

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["extract_by_content"]` ->
> `_extract_by_content()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `categories` (array) (required): content types to extract, in the user's words (e.g. ['fast paced gameplay','podcasts','natural slow pans'])
- `length` (number): clip length (default 300)
- `unit` (string): 'frames' (default) or 'seconds'
- `per_video` (number): clips per type per video (default 3; larger for 'all')
- `export` (boolean): render the clips out (default true); false = bins/timelines only
- `name_by` (string): 'timestamp' (default) or 'frames' for the filename tag
