---
name: review-content
description: "Agent loop: process every clip in a folder, validate, and FLAG clips needing human review (blurry, badly framed, off-topic, low quality). Use for 'loop through / batch / review / flag content', 'flag anything blurry or badly framed', 'check these clips for quality issues', 'go through this footage and flag problems'. If the user does NOT name a folder, use the CURRENTLY OPEN bin/Media Pool in Resolve (omit `folder`) - do NOT ask which folder unless nothing is open/selected at all."
when_to_use: "Agent loop: process every clip in a folder, validate, and FLAG clips needing human review (blurry, badly framed, off-topic, low quality). Use for 'loop through / batch / review / flag content', 'flag anything blurry or badly framed', 'check these clips for quality issues', 'go through this footage and flag problems'. If the user does NOT name a folder, use the CURRENTLY OPEN bin/Media Pool in Resolve (omit `folder`) - do NOT ask which folder unless nothing is open/selected at all."
generated_from: surfaces/agent_core.py TOOLS["review_content"]
---

# review_content

> GENERATED - do not hand-edit. Regenerate: `tools/gen_skills.py`. Calls `DISPATCH["review_content"]` ->
> `_review_content()` directly (or over MCP) - this file is a label, not a code path.

## Parameters

- `folder` (string): folder path to review; omit to use the open Resolve bin
- `ratio` (string): optional aspect-ratio filter; omit unless the user names one
