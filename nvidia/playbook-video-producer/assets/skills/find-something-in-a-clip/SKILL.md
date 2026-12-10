---
name: find-something-in-a-clip
description: Find a moment/moments in footage — the multi-stage decision behind "find X in this clip", not a single tool call.
when_to_use: Any "find/where's/find all" request about footage content — a single moment, every instance of something, by what's said, what's visible, or how loud it was.
---

# Find Something in a Clip

One phrase ("find all the clips with robots") hides 5 decisions a single tool description can't
carry. Get #2 wrong and the call still "succeeds" — it just searches the wrong signal.

## 1. Scope — one clip, or the whole bin?

- Named/selected clip, or no "these videos"/"whole bin" language → single-clip tools (below).
- "across these videos", "whole bin/library", "whatever's prepped" → `find_all_across_bin` —
  searches every PREPPED video in the open bin, one timeline for all matches.

## 2. Pick the search signal (single clip)

| Described by... | Tool |
|---|---|
| What's **spoken** — "where they say/mention/talk about X" | `find_moment_said` |
| What's **visible** — object, person, on-screen text, "beautiful visuals" | `find_moment_about` — prefer this whenever content/appearance is named, even if user says "key moments" |
| **Sound/reaction** — applause, cheers, a reveal | `find_loud_moment` |
| Nothing specific — generic "top 3 moments" | `find_key_moments` — ONLY when no content is named |
| **Every/all** instance, meant for a timeline | `find_all_to_timeline` — search + build in ONE call, don't chain find + make_reel |

Choose by the requested signal, not whether the query contains a proper name:
"show the Reachy robot" is visual; "where they mention the Reachy robot" is spoken.

## 3. Let the tool resolve the clip
Pass an explicit name/path if the user gave one. Otherwise omit `clip` and call the
tool: it reads the Media Pool selection, then the single clip in the open bin.
Ask the user to select a clip only if the tool reports an ambiguous target. Do not
ask for a bin/folder before a whole-bin tool call; it reads the current bin itself.
If preparation is missing, report the tool's result and use the existing `prep_media`
workflow; do not search a different clip or invent a default file.

## 4. "Every/all" requests: use the compound search
`find_all_to_timeline`/`find_all_across_bin` combine transcript and cached visual hits.
They can find visual matches even when nothing is said. With refinement enabled,
the tools check candidate spans against actual frames and trim to visible matches.
Let the tool do these stages; do not add separate transcript or vision calls first.
Report skipped clips and refinement failures from the result, not as absent matches.

## 5. Report vs. build the timeline

- A plain "find X" always means search the footage, never ask what kind of X, and tolerate typos.
  With no number it means ALL the matches: call `find_moment_about` and omit `n`; set `n` only when
  the user gives a count. It reports every confirmed match with timecodes; building a timeline is a
  separate later step (`make_reel_from_found`, which places every match listed) — user reviews first.
- "Find every/all X **and put them on a timeline**" → `find_all_to_timeline`/`find_all_across_bin`
  does both in one call — don't call a find_* tool then `make_reel_from_found` separately.
- Named timeline ("...called Robots") → pass as `timeline_name`, don't drop it.

## Tools
`find_moment_said` / `find_moment_about` / `find_loud_moment` / `find_key_moments` (single-moment,
four signals) · `find_all_to_timeline` (one clip, search+build) · `find_all_across_bin` (whole bin,
prepped-only, search+build) · `tools/scope.py::resolve_target()` (step 3) ·
`tools/segment_finder.py::find_object_spans()`/`refine_spans()` (step 4)
