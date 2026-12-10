# Video Producer review tools: verify and remove

PowerShell scripts for people installing or reviewing Video Producer. They live in `review-tools\` and are
**not** part of installation: the installer never runs them. The `/video-producer-remove` Hermes skill
(registered by `deploy\add-to-hermes.ps1`) drives the same removal script.

| File | What it does | Changes anything? |
|---|---|---|
| `Check-VideoProducer.ps1` | Verifies an install, or proves a removal worked | No (read-only) |
| `Remove-VideoProducer.ps1` | Removes Video Producer, fully or in parts | Only with `-Apply` |
| `Stop-Hermes.ps1` | Lists (and with `-Apply` ends) everything Hermes-related still running after the window is closed, including its local-model server and the GPU memory it holds | Only with `-Apply` |
| `Diagnose-Search.ps1` (+ `search_diagnose.py`) | Explains why a search ("find all moments of ...") finds nothing | No (read-only; sends one frame to Ollama) |
| `VpCommon.ps1`, `VpComponents.ps1` | Shared helpers and the component model (keep them in this folder) | n/a |

Windows PowerShell 5.1, no installs. Run from this folder, for example:
`powershell -NoProfile -ExecutionPolicy Bypass -File .\Check-VideoProducer.ps1`

The checkout is found from the setup skill's `project-root.txt` (the checkout Hermes actually uses), then from
the checkout these scripts sit in. Pass `-Repo` if you have more than one copy.

**Hermes is an application and is never removed.** Neither are DaVinci Resolve, Git, the NVIDIA driver, your
footage, your Resolve projects, or the checkout folder itself.

## Verify an install

```powershell
.\Check-VideoProducer.ps1                 # add -Json report.json to save a report
```

It prints PASS / WARN / FAIL / INFO and exits 1 if anything FAILED. It checks:

- the checkout pieces (`.venv`, ffmpeg, whisper, `.env`, `data\model_config.json`, the installed-state report);
- **which route is installed**: *profile* (the Video Producer profile with the V button) or *symlink*
  (a `video_producer` server in your main profile's config). **Both at once is a FAIL**, because tools can load
  twice. A leftover `.agents\skills` junction or trusted-folder line with no main-config server is harmless and is
  reported as INFO only;
- **running tool servers**: one server per Hermes process is expected. Two servers from the same parent is
  reported as DUPLICATED (with both command lines), orphans (parent already gone) as WARN, and a Hermes backend
  started for a profile folder that no longer exists as WARN (quit Hermes fully and relaunch);
- Ollama (running, version, the models Video Producer needs, what is loaded now) and `OLLAMA_*` user variables.

## Diagnose a search that finds nothing

```powershell
.\Diagnose-Search.ps1 -Query "RTX spark laptop"        # add -Clip <name> to look at one clip
```

Read-only. For each prepared clip it shows how many frames were described, whether any descriptions failed, which
query words appear in them, the similarity score, transcripts, and what the search itself returns, with a
plain-language verdict. It also runs a **live probe of the vision-confirm step**: the search checks candidate
matches by sending a frame to a model and asking "is this visible?". The probe makes that same call with the model
the search uses and with the dedicated vision model, and prints the raw answer or the exact error. A failed call is
read by the search as "not visible", so a broken vision model looks exactly like "nothing found".

## Remove: tiers and components

Pick a tier with `-Scope`, then fine-tune with `-Remove` (add components) and `-Keep` (subtract). With `-Remove`
and no `-Scope`, only the named components are removed. `-List` shows every component, its tier, whether it is
present, and its size.

| `-Scope` | Removes | Keeps |
|---|---|---|
| `Unregister` | Video Producer's profile, its entries in the main Hermes config, the skills junction, shortcuts | Everything installed: models, tools, `.venv`, the setup skill |
| `Agent` (default) | The above, plus the setup and remove skills, `.venv`, vendored ffmpeg and whisper, the download cache, the settings the installer wrote, MiniLM, and the derived Devstral models | Ollama, the pulled models, your `data\` |
| `Full` | The above, plus the pulled models (`devstral-small-2`, `gemma4:12b`), `OLLAMA_KEEP_ALIVE`, and the Ollama app | Hermes, your `data\` |

Components: `profile`, `config`, `junction`, `shortcuts`, `skills`, `derived-models`, `venv`, `ffmpeg`, `whisper`,
`downloads`, `tools-other`, `project-settings`, `minilm`, `devstral`, `gemma`, `keep-alive`, `ollama`. Two are
**never in a tier** and are removed only if you name them, because they can hold your work or models that are not
Video Producer's: `data` (preparation caches, transcripts, outputs) and `ollama-data` (the whole `~\.ollama`
folder, including other models). `-IncludeData` is the same as `-Remove data`; `-IncludePulledModels` is
`-Remove devstral,gemma`.

```powershell
.\Remove-VideoProducer.ps1 -List
.\Remove-VideoProducer.ps1                                  # the plan for the Agent tier; nothing changes
.\Remove-VideoProducer.ps1 -Scope Unregister -Apply         # hide it from Hermes, keep everything installed
.\Remove-VideoProducer.ps1 -Scope Agent -Keep ffmpeg,whisper -Apply
.\Remove-VideoProducer.ps1 -Remove ollama -Apply            # only the Ollama app
.\Remove-VideoProducer.ps1 -Scope Full -Apply               # everything Video Producer needs, except Hermes
```

### Safety rules

- **Plan first.** Without `-Apply` it only prints what would happen.
- **You confirm by typing.** `REMOVE` for the Agent tier or smaller; `DELETE` if the plan includes anything
  outside it (models, Ollama, `keep-alive`, `data`, `ollama-data`).
- **`-ConfirmWord` is limited on purpose.** A caller (such as the Hermes skill) may supply the word
  non-interactively **only** for components that can be re-created by running the installer again. For anything
  shared or holding your data the script refuses (exit 2) and you must type the word yourself in PowerShell.
- **Only the installer's own settings are removed.** In `.env` and `data\model_config.json` it removes just the
  keys the installer wrote; your other keys and tuned values stay, and a file is deleted only if nothing else is
  left. `vendor\hermes-agent` and `vendor\hermes-home` (legacy Hermes data) are never touched.
- **Backups.** Hermes-side files are **moved** to `~\vp-removed-<time>` with a `removal-log.txt`, and
  `config.yaml` is backed up before it is edited (line by line, no BOM, restored if the edit does not verify).
  The backup can hold credentials: add `-Purge` (you type `DELETE`) or delete it yourself when satisfied.
- **Junctions are unlinked, never followed**, so a link inside a folder being removed cannot reach its target.

### Quit Hermes first

The script refuses while Hermes or its tool servers are running. Hermes's background service can run inside
`python.exe` (for example `python.exe -m hermes_cli.main gateway run`) and keep the profile folder open after the
window is closed, so the check looks at command lines and program locations, not just process names. Close Hermes,
then run `.\Stop-Hermes.ps1` to list what is still running (it does not rely on a tray icon, which Hermes Desktop
may not have); `.\Stop-Hermes.ps1 -Apply` ends it. `-StopHermes` here does the same after you confirm (save your
work first); `-ClearOrphans` ends tool servers whose parent is gone.

If a step reports "being used by another process", the script asks Windows which programs have files in that
folder open and lists them by PID, program and command line. Windows does not report a program whose *working
directory* is that folder (a terminal opened there) or an open Explorer window; if the list is empty, close any
such window and run again. Steps that already succeeded do nothing on a re-run.

## Removing from inside Hermes: `/video-producer-remove`

`deploy\add-to-hermes.ps1` registers a second skill next to `/video-producer-setup`. In a Hermes session, say what
you want ("remove Video Producer", "hide it but keep my models", "uninstall just Whisper"). The skill shows the
plan first and applies nothing without your explicit yes.

- **Reversible removals** (the `Unregister` and `Agent` tiers and single components from them): after you agree,
  the skill runs the script with `-ApplyAfterExit`. Hermes cannot remove itself while it is running, so this
  starts a background helper that waits for Hermes to exit (up to 30 minutes) and then removes. Close Hermes,
  then run `Stop-Hermes.ps1 -Apply` to make sure nothing is left. The result appears in a Windows notice and in `status.txt` and
  `removal-log.txt` in the backup folder. If Hermes never exits, the helper times out and removes nothing.
- **Everything else** (the `Full` tier, models, Ollama, `keep-alive`, `data`, `ollama-data`): the skill does not
  apply anything. It gives you the exact command to run yourself in PowerShell after quitting Hermes, where you
  type `DELETE`.
- After an Agent-tier removal the setup and remove skills are gone. Run `deploy\add-to-hermes.ps1` again to
  get `/video-producer-setup` back.

## Prove a removal worked

```powershell
.\Check-VideoProducer.ps1 -Absent profile,config,junction     # these must be gone; others are only reported
.\Check-VideoProducer.ps1 -Expect AgentRemoved                # same as -Absent for the whole Agent tier
```

The removal script runs this check itself at the end and prints the result.

## Other options
`-Repo` and `-HermesHome` point at a non-default checkout or Hermes data folder. `-SkipOllamaModels` leaves
Ollama's models alone and stops contacting it. `-SkipProcessCheck` skips the "nothing is running" pre-flight:
use only if you are sure. `-NoNotify` suppresses the Windows notice from the background helper.

## What has and has not been tested

Tested on one Windows ARM64 machine:

- `Check-VideoProducer.ps1`, read-only, in install mode and `-Absent` mode (it flagged a real duplicate server and
  stale Hermes backends), and the earlier version on a second machine.
- The earlier removal script, `-Scope Agent -Apply`, on a real machine (plan, apply and verify).
- This version in sandboxes that mimic an install: all three tiers as plans (nothing changed); an Agent-tier apply
  (installer keys removed from `.env` and `model_config.json` while your own keys and tuned values stay; legacy
  `vendor` folders, other people's skills and `data\` kept; junctions unlinked without following; backups
  written); `-Keep`, `-Remove`, and the refusals (`-ConfirmWord` for data, a wrong word, `-ApplyAfterExit` without
  a word); the detached helper end to end; and its timeout when Hermes never exits. These run as automated tests
  (`tests\test_review_tools.py`).
- Ollama model removal through its API, with throwaway tags.

**Not tested**: the new script against the real Ollama and its models (the sandbox tests skip Ollama), removing the
Ollama app or `~\.ollama`, `-Scope Full`, `-Purge`, `-ClearOrphans` on a real machine, `-StopHermes`, and the
`/video-producer-remove` skill inside a live Hermes session. A Hermes that was not installed from the Store, or an
Ollama installed by a setup program on another machine, uses whatever uninstaller Windows has registered; check the
plan before applying.
