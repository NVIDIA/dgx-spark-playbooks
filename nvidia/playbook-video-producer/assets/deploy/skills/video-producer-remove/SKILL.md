---
name: video-producer-remove
description: Remove Video Producer, fully or in parts. Shows a plan first; never removes Hermes, Resolve or user footage.
---

# Remove Video Producer

Use this only when the user clearly asks to remove, uninstall, hide or reset Video Producer or part
of it. Removal is never implied by a setup, repair or troubleshooting request, and a request to set up
Video Producer does not authorize removing anything. If the request is ambiguous, ask one short question
and offer the three tiers below.

This skill runs through Hermes's terminal tool. It uses two PowerShell scripts in the checkout's
`review-tools` folder. Read `project-root.txt` beside this installed skill to locate the checkout, and run
commands from there. Do not guess the path or edit a different clone.

Hermes itself is an application and is never removed. Neither are DaVinci Resolve, Git, the NVIDIA driver,
the user's footage, or Resolve projects.

## 1. Choose what to remove

| The user wants | Use |
|---|---|
| Hide Video Producer from Hermes but keep everything installed (models, tools) | `-Scope Unregister` |
| Remove Video Producer (the usual meaning of "uninstall the agent") | `-Scope Agent` |
| Remove Video Producer and the shared tools and models it needs, including Ollama | `-Scope Full` |
| Only one part, for example just Whisper or just the Ollama app | `-Remove <components>` (no `-Scope`) |
| Everything in a tier except something | add `-Keep <components>` |

Components: `profile`, `config`, `junction`, `shortcuts`, `skills`, `derived-models`, `venv`, `ffmpeg`,
`whisper`, `downloads`, `tools-other`, `project-settings`, `minilm`, `devstral`, `gemma`, `keep-alive`,
`ollama`. Two are never part of a tier and are removed only if the user names them: `data` (preparation
caches, transcripts and outputs, which is the user's work) and `ollama-data` (the whole `.ollama` folder,
including models that are not Video Producer's). Never add either on your own; if the user asks for a
"complete" removal, say these two exist and ask whether they want them.

Run `-List` to show every component with its tier, whether it is present, and its size.

## 2. Always show the plan first

Run the script without `-Apply`:

```json
{"command":"powershell.exe -NoProfile -ExecutionPolicy Bypass -File ./review-tools/Remove-VideoProducer.ps1 -Scope Agent","workdir":"<checkout path>"}
```

Nothing changes in this step. Summarize the plan in plain words: what will be removed, what stays, the
approximate size, and that Hermes-side files are moved to a backup folder (`vp-removed-<time>` in the user's
home folder) and can be restored. Say plainly if the plan includes shared tools, models, Ollama or the
user's data.

## 3. Applying: two cases

**Reversible removals** are the `Unregister` and `Agent` tiers and any single component from them. Everything
in them can be re-created by running the installer again. After the user explicitly agrees in this
conversation, apply with:

```json
{"command":"powershell.exe -NoProfile -ExecutionPolicy Bypass -File ./review-tools/Remove-VideoProducer.ps1 -Scope Agent -Apply -ConfirmWord REMOVE -ApplyAfterExit -ClearOrphans","workdir":"<checkout path>"}
```

Hermes is running this session and its background service holds the profile files open, so the removal cannot
happen while Hermes is open. `-ApplyAfterExit` starts a background helper that waits for Hermes to exit
(up to 30 minutes) and then removes. Tell the user to close Hermes now and then run
`.\review-tools\Stop-Hermes.ps1 -Apply` to make sure nothing is left running (a closed window is not enough, and
Hermes Desktop may have no tray icon). A Windows notice and the files `status.txt`
and `removal-log.txt` in the backup folder show the result. If the helper times out, nothing was removed.

After an Agent-tier removal the `/video-producer-setup` and `/video-producer-remove` skills are gone. To
install again, run `deploy\add-to-hermes.ps1` from the checkout and then `/video-producer-setup`.

**Anything else** (the `Full` tier, `devstral`, `gemma`, `keep-alive`, `ollama`, `data`, `ollama-data`)
deletes shared tools, models or the user's work. Do **not** run `-Apply` and never pass `-ConfirmWord` for
these; the script refuses it anyway. Instead give the user the exact command to run themselves in
PowerShell after quitting Hermes, and explain that the script will ask them to type `DELETE`:

```powershell
cd <checkout path>
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\review-tools\Remove-VideoProducer.ps1 -Scope Full -Apply
```

## 4. Rules

- Never apply without an explicit yes from the user in this conversation after they have seen the plan.
- Never use `-StopHermes` on the user's behalf. It ends Hermes processes, including this session.
- Never delete anything by other means (no manual `Remove-Item`, `rmdir` or `ollama rm`). Use the script,
  which moves Hermes-side files to a backup, edits `config.yaml` safely, and verifies the result.
- If a step reports "being used by another process", the script lists the program holding the folder. Hermes's
  background service is the usual cause; ask the user to close Hermes and run `.\review-tools\Stop-Hermes.ps1 -Apply`.
- To check the result later, the user can run `.\review-tools\Check-VideoProducer.ps1 -Absent <components>`.
  The removal runs this check itself and prints the outcome.
