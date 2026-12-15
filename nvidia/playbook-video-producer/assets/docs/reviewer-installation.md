# Install Video Producer

This is the Windows ARM64 path for an RTX Spark laptop with 128 GB of unified
memory. In this bundle, application commands run from
`nvidia/playbook-video-producer/assets/`; references below to the repository root
mean that application directory. Follow the [playbook](../../overview.md) for the
end-to-end walkthrough. Clean-device installation and live workflow validation
remain release gates.

## 1. Install and activate Resolve Studio

Install Resolve first; this step does not require Hermes.
If Resolve Studio is already installed, confirm its license and setting below.

1. Use a matching installer already in Downloads or visit the
   [official DaVinci Resolve download page](https://www.blackmagicdesign.com/products/davinciresolve).
   Choose **DaVinci Resolve Studio 21.1 or later for Windows ARM64**. The playbook
   assumes the required ARM64 release will be available there.
2. Extract and run the installer, open Resolve Studio and activate your license.
3. Set **Preferences > System > General > External scripting = Local**.
4. Continue with public Hermes below.

## 2. Install public Hermes and add Video Producer setup instructions

1. Download the Windows installer from the [official public Hermes Desktop page](https://hermes-agent.nousresearch.com/desktop). Use the public release, without a custom build or commit override.
2. Install it, open the app from Windows Start, and select **Qwen3.8 27B** under
   **LOCAL** in the default profile. Wait for downloading and loading to finish,
   then open a **New session**.
   Use this profile for setup and prerequisite repair. Keep using this same app
   for Video Producer; its separate editing profile will use local Devstral.

   **Use local Qwen for setup, then local Devstral through Ollama for editing.**
   Devstral takes about 24 GB of GPU memory once loaded (14 GB of weights plus its context).
   Qwen can stay resident after switching profiles or after the
   install finishes and hold that memory. Hermes's own local-model feature runs its model in
   its own `llama-server.exe` (under `%LOCALAPPDATA%\hermes\tools\llamacpp-...`), not in Ollama,
   so `ollama ps` does not list it. On a reviewer machine a 27B model held about 28 GB of
   committed memory, and Hermes started it again every time it launched. The install
   can then report success and the installed-state checks can pass, while Ollama cannot load Devstral and
   Hermes sits on "loading" (see [Hermes sits on "loading"](#hermes-sits-on-loading-or-provider-temporarily-unavailable)).
   If Devstral cannot load, follow that memory troubleshooting and confirm it loads
   before you rely on the profile (see [step 4](#4-open-the-video-producer-profile-and-verify-the-connection)).
   Watch for questions or errors and wait for confirmation at each setup step. If setup
   stalls or fails, inspect completed work and any running installer before retrying.
   If local setup cannot resolve the issue, a cloud model with tool support is an
   optional fallback to resume the existing setup. The [direct setup](#direct-setup-and-checks)
   below needs no model at all. Preserve existing settings, providers, and credentials.

   **If Qwen is holding memory needed by Devstral:** the setup session checks for a
   running local-model server and reports it. Follow the memory troubleshooting above.
   You can choose **Devstral** (`devstral-small-2:hermes-static`) for the default profile
   to avoid restarting Qwen's server, or optionally choose a cloud model. Only the cloud
   recovery has been tried on a reviewer machine; Devstral in the default profile has not.
   The installer adds the Ollama provider only to
   the Video Producer profile, so Devstral may not be listed for the default profile. If so, close Hermes
   and run `.\deploy\add-ollama-provider.ps1` (it shows a plan; add `-Apply` to write it, with a backup),
   then reopen Hermes and pick Devstral. It makes Devstral selectable and does not change your selected
   model. Then close Hermes completely and relaunch it (a large model server can take a minute or two to
   exit; `Get-Process llama-server` shows whether it is gone). The installer never changes your default
   model itself.
3. Acquire the playbooks repository as described in [Step 3 of the playbook](../../overview.md#step-3-add-the-setup-instructions-to-hermes), then run from `nvidia/playbook-video-producer/assets/`:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\deploy\add-to-hermes.ps1
```

The script uses an explicit `-HermesHome`, then `HERMES_HOME`, otherwise
`%LOCALAPPDATA%\hermes`. Pass `-HermesHome 'C:\actual\profile'` to select a
nondefault profile. Existing custom `HERMES_HOME` paths are honored.
Existing installation data is not moved or modified.
This registers the setup skill only. It does not install Hermes or change your
default model. **There is no Video Producer profile or V button yet.** Continue in
your existing Hermes profile. The execution-policy override applies only to this
child process.

4. Open **New session** in Hermes and send:

```text
/video-producer-setup Set up Video Producer on this machine.
```

Hermes checks the prerequisites, then runs the Video Producer installer.

### Install Ollama before continuing

Install the full [Ollama Windows app](https://ollama.com/download/windows)
using **OllamaSetup.exe**, rather than the standalone CLI ZIP, with **ARM64
support, version 0.34.3 or later**. Version **0.34.3** is the tested baseline.
Open Ollama and leave it running, then return to Hermes to verify the connection
and running version before continuing setup.
Reuse an existing installation that meets these requirements; a newer version
does not need downgrading. Hermes and the Video Producer installer check Ollama
but do not automatically download, install, replace, restart, or stop it. If a
prerequisite check fails, follow its instructions and resume setup after
installing or opening Ollama.

## 3. Complete Video Producer installation

Hermes runs the editing installer as a tracked background process. Keep Hermes
open while it monitors downloads to completion. After an interruption, it checks
existing installer processes before retrying. The **Video Producer** profile is
created only after dependency/model installation and installed-state checks succeed.

Use a supported NVIDIA driver, Git on PATH and internet access. The installer
reuses the public Hermes installation's native ARM64 Python 3.14 and handles
project dependencies, FFmpeg, Whisper, Devstral, Gemma and MiniLM.
Ollama must already be installed and running.
Allow disk space and time.

The public Windows download currently uses `Hermes-Setup.exe`, a bootstrap
installer that provisions Hermes's runtime. Video Producer asks its installed
launcher for the Python path and creates an isolated video `.venv`; it does not
modify Hermes or copy an internal MSIX runtime. If runtime discovery is unavailable,
pass `-Python` with an existing native ARM64 Python 3.14 executable. Setup validates
architecture and Python version before installing video dependencies.
NVIDIA's index supplies the pinned Python 3.14 ARM64 CUDA wheels. An older video
environment is preserved as `.venv-backup-<id>` before migration.

Public-installation compatibility still requires a clean-device test: registration,
profile discovery, plugin tools, local inference, and Resolve editing/export.
Internal-build results do not establish those public-release results.

### Direct setup and checks

For a direct install after Resolve and Ollama are installed and Ollama is running, run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\deploy\install.ps1 -EditingOnly
```

Pass `-HermesHome` for a nondefault active profile and `-Python` for an existing
native ARM64 Python 3.14 override. Normally omit `-Python`. `-CheckOnly` performs prerequisite checks without
installing or starting anything. Both full and editing-only setup add Video Producer
as a named profile inside the existing Hermes app; neither builds a second Hermes
or installs Node.

Setup creates **Video Producer** under the Hermes home's `profiles/video-producer`,
with Devstral selected, the `video_producer_local` alias and direct MCP connections
for `video_producer` and `resolve`. The latter uses `ResolveMCP.exe` supplied by
Resolve Studio; an existing `resolve` connection is preserved. Open a saved
Resolve project with Local external scripting enabled before verification.
Existing editing skills are copied into this profile; no new skills are needed.
Setup verifies both catalogs and a harmless Video Producer help call through Hermes before publishing
the profile. A failure preserves its previous configuration. The result is recorded
in `data/setup/agent-connection.json`; Desktop editing is a separate check.
New profiles receive the existing `SYSTEM` prompt from `surfaces/agent_core.py`
as their `SOUL.md`; there is no separate persona template. Setup preserves any
customized `SOUL.md`. Installer-owned text updates automatically with backups.
To reapply the profile configuration and replace an old Hermes
persona with the existing Video Producer prompt, run from the updated checkout:

```powershell
$VideoProducerHome = & .\deploy\hermes-home.ps1
$HermesPython = & .\deploy\hermes-python.ps1
.\.venv\Scripts\python.exe deploy/configure_hermes.py --home $VideoProducerHome --hermes-python $HermesPython --video-profile --reset-persona
```

This saves a uniquely named `SOUL.md.before-vp-*` backup before replacing a
different persona in the Video Producer profile. Open a new session afterward.
Other profiles are preserved. The MCP command's absolute paths bind it to this
checkout. Keep the checkout in place.

Verify installed video dependencies:

```powershell
./.venv/Scripts/python.exe deploy/check_reviewer.py --installed --output data/setup/reviewer-installed.json
```

Follow each blocked check's remediation. Static checks do not establish live model
inference or editing. Resolve's hybrid editor is reported separately from ARM64
toolchain checks. Leave `VP_CUDA_DIR` unset for the public Whisper baseline; the
[demo CUDA option](configuration.md#demo-runtime-option) is separate.

### Settings that keep it fast

These come from testing on RTX Spark ARM64 laptops. Timings on other hardware may differ.

- **Keep the model loaded.** Ollama unloads an idle model after about five minutes, and the
  next message then reloads the whole model and prompt. Set the user variable
  `OLLAMA_KEEP_ALIVE` to `24h` (or something shorter such as `4h` if Resolve and preparation
  need the memory), then quit Ollama (from its tray icon if it has one, otherwise end `ollama.exe`),
  confirm no `llama-server.exe` is still running, and reopen it. A changed Ollama setting does not apply until its server restarts, and
  quitting `ollama.exe` alone does not stop an already-loaded `llama-server.exe`.

  ```powershell
  [Environment]::SetEnvironmentVariable('OLLAMA_KEEP_ALIVE', '24h', 'User')
  ```

  The installer does not set this and does not restart Ollama. This is recommended, not yet proven
  by a clean with/without comparison on a fresh machine.

  **A server that is already running keeps its old environment.** A server started from a terminal
  (or by a script) has the environment that window had when it was opened, so a variable saved later
  does not reach it, and restarting the tray app does not replace it. Check which one you have
  (`Get-CimInstance Win32_Process -Filter "Name='ollama.exe'"` shows its parent), end it, and start it
  again from a new window, or set the value in that window first:

  ```powershell
  $env:OLLAMA_KEEP_ALIVE = '24h'
  Start-Process "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" serve -WindowStyle Hidden
  ```

  Then load Devstral (`ollama run devstral-small-2:hermes-static "say ok"`) and run `ollama ps`: the
  UNTIL column should say about 24 hours, not a few minutes. A server started this way stops when
  Windows restarts. The first reply after loading is slower (it loads about 24 GB); later ones are
  fast. In testing, preparing a video was slow only on that first call.
- **Use one route.** The Video Producer profile and the optional
  [symlink route](reviewer-installation-symlink-route.md) each add a `video_producer` tool
  server. Using both can load every tool twice (extra memory and a slower start). If the main
  Hermes `config.yaml` has its own `mcp_servers.video_producer` entry, remove it; the profile has
  its own.
- **Leave `OLLAMA_NUM_PARALLEL` alone.** Preparation uses one caption worker by default and does
  not need it. On an earlier build, raising it sped up visual preparation but could stop the chat
  model from loading.
- **Quit Hermes completely** before reinstalling or removing anything (see
  [Shut down the demo](#shut-down-the-demo)).
- **Confirm the result** with the check below, which flags duplicated tool servers and stale
  background processes.

Observed so far: an install on a reset machine through `/video-producer-setup` completed and ran
fast. A clean second device and other hardware are still outstanding.

## 4. Open the Video Producer profile and verify the connection

Continue here after the installer exits successfully and the installed-state checks
pass. If setup stopped earlier, resolve the reported blocker and resume step 3;
restarting Hermes alone cannot complete profile creation.

1. Open DaVinci Resolve Studio.
2. In Project Manager, click **New Project**.
3. Name it **Video Producer Test**, then **Create**. Open it if it already exists.
4. Press **Ctrl+S** and leave Resolve open. An empty saved project is enough for
   the connection check; import a short video afterward for workflow testing.

Click the **V profile button at the bottom of the left sidebar** in your Hermes
app. Hover over it to see **Video Producer**. This switches the active profile;
you do not need the three-dot menu or Profiles settings page. If the V button is
missing, quit and reopen the app from Windows Start/Search. You do not need
another local install or a special Video Producer launcher.

![The V profile button at the bottom of Hermes's left sidebar, with the Video Producer tooltip visible.](../hermes-video-producer-profile.png)

Confirm the Video Producer profile selects **Devstral**
(`devstral-small-2:hermes-static`).

**Prove Devstral can load before you rely on the profile.** The installed-state checks only show
that the model files exist, not that the GPU has room to load them. In PowerShell, before sending
anything in Hermes:

```powershell
ollama run devstral-small-2:hermes-static "say hi"
```

It should answer within a minute or two the first time (the model is read into GPU memory).
If it fails with `cudaMalloc failed: out of memory`, something else is holding the GPU:
follow [Hermes sits on "loading"](#hermes-sits-on-loading-or-provider-temporarily-unavailable).

Then open **New session** and send:

```text
Verify the Video Producer installation without reinstalling. Check the installed-state and agent-connection reports, confirm the MCP tools and profile skills are available, then call where_is_it and report the actual result. With a saved Resolve project open, run ./.venv/Scripts/python.exe resolve_bridge/mcp_client.py from this checkout and report the current project name separately.
```

Passing installation checks does not prove licensing, MCP connectivity, model
inference or editing/rendering. Test visual search, spoken search and tracked
reframe/export through Hermes, inspect the results, and repeat on a clean second
device before releasing the playbook.

### Check the installation and its speed settings

From the repository root, run the read-only check from [review-tools](../review-tools/README.md):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\review-tools\Check-VideoProducer.ps1 -Json check.json
```

It changes nothing and exits 1 if anything fails. A good result shows `PASS route profile route`,
no `FAIL` lines, and `one tool server per parent process; no orphans` once a session has started.
Each Hermes process appears to start its own tool server, so two servers from two different parents is
expected; two servers from the **same** parent is reported as duplicated. It also lists leftover background
Hermes processes, the Ollama version, the models and their IDs, and `OLLAMA_KEEP_ALIVE`.
Attach `check.json` to any report. With a model loaded, `ollama ps` shows when it will unload.

### Previously validated dependencies

The following versions were confirmed working in manual testing, as recorded in
the existing setup notes:

| Dependency | Validated version or build label | Validation date |
| --- | --- | --- |
| Ollama | 0.34.3 | September 18 |
| Whisper | 1.9.2 | September 16 |
| FFmpeg | [Gyan Windows builds](https://www.gyan.dev/ffmpeg/builds/) via `winget install Gyan.FFmpeg`; `v52` is the setup notes' label, not an identified FFmpeg release | July 2 |

These results do not establish validation of different bundles. The current
[native asset manifest](../deploy/native-assets.json) selects Whisper build
`b5130` (documented as 1.9.4) and FFmpeg `n9.0.1-11-ge47273f4d9` for Windows ARM64.
The latter is the August 31 monthly BtbN build also bundled with public Hermes.
On September 30 it passed native architecture, startup, H.264/AAC encoding,
probing, audio extraction, and frame extraction checks on the setup machine.
This is separate from the Gyan validation above and from full editing validation.

The older pinned daily download expired, and a September 30 8.1.3 replacement
crashed on startup. Setup now checks both `ffmpeg -version` and `ffprobe -version`
before replacing an existing FFmpeg installation and during installed-state checks.
Use a retained monthly release when updating the pin; BtbN keeps daily builds for
only 14 days. Record the exact archive and checksum, not the website revision.

## Workflow validation

Follow the [playbook walkthrough](../../overview.md#step-6-import-the-samples)
for SFArchive preparation, whole-bin Golden Gate Bridge search, five reframed
timelines, and five completed exports. The playbook requires 128 GB unified memory.
Keep Hermes Desktop open during preparation: a one-shot CLI session can terminate
its MCP process tree, including a background prep worker. Use CLI one-shot mode
only for bounded checks such as `where_is_it`.

In a fresh Video Producer session, use `skills_list`, then `skill_view` with
`find-something-in-a-clip`. Discover the live catalog and call `where_is_it`.
With a saved Resolve project open, run from the repository root:

```powershell
./.venv/Scripts/python.exe resolve_bridge/mcp_client.py
./.venv/Scripts/python.exe deploy/check_reviewer.py --installed --output data/setup/reviewer-installed.json
./deploy/verify.ps1 -NativeOnly
```

Confirm the bridge reports the current project name. `resolve_status` is no
longer exposed by the Video Producer catalog. These checks do not establish
successful editing or zero emulation in Resolve's hybrid editor.

After prep completes, repeat it to confirm caching. Search for a known spoken
phrase and verify its timecode against the audio. Inspect returned visual matches,
rendered audio/video, dimensions, duration, and subject framing. Preparation uses
one caption worker by default, preserves successful captions on retry, and does
not restart Ollama or change its server-wide parallelism.

Before release, repeat on a clean device, with other Hermes profiles present,
and with a checkout on another drive. Check agent restart between reframe and
delivery, failed-render recovery, missing named timelines, and packaging to
another drive. Verify each ratio derives from the original source timeline.
Record source revision, Hermes and dependency versions, hardware, models, sample
resolution/duration, cold and cached timings, and actual loaded Whisper/CUDA DLLs.
Compare the same sample on main and this branch; connection checks alone do not
establish editing quality or transcription performance.

## Shut down the demo

From the repository root, run:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\deploy\stop.ps1
```

This is a guided shutdown: finish or cancel active jobs in Hermes and Resolve,
wait for them to stop, save the Resolve project with **Ctrl+S**, and save any
clip-library edits in the browser. Type `SAVED`
when prompted. The script requests normal app closure; respond to save dialogs
or run `review-tools\Stop-Hermes.ps1` if something stays running. It closes all Hermes/Resolve windows,
so finish work in other profiles too. It never force-kills a process.

The clip-library server receives a local stop signal and finishes active requests
before exiting. Unsaved text in the browser must be saved before confirmation.

If apps or project Python/FFmpeg/Whisper workers remain after 30 seconds, it
reports their process IDs and exits with an error. Quit them normally and rerun.
Once they have exited, it resolves both models through the app's shared settings
(per-model overrides, environment, `.env`, then defaults) and unloads them from local Ollama,
leaving the shared Ollama server and unrelated models available. Other clients
using the same model can reload it. API failures or models remaining loaded
produce an error rather than a successful shutdown message.

Footage, saved projects, exports, analysis caches, profiles and downloaded models
are preserved. Reopen Hermes and Resolve to resume. `-CheckOnly` lists processes
without changing anything; it does not inspect unsaved edits or job status.

**A closed window is not a stopped Hermes.** Hermes can keep a background service running after its
window is closed or the app exits, for example `python.exe -m hermes_cli.main gateway run`. It keeps
profile files open, can keep old configuration in memory, and can leave a stale `--profile` backend
behind. `stop.ps1` looks for `hermes*.exe` windows and project workers, so it may not list this
service. Hermes Desktop may have no tray icon to quit from, so do not rely on one: close Hermes, then run
`review-tools\Stop-Hermes.ps1` (it lists what is still running, and `-Apply` ends it) and
`review-tools\Check-VideoProducer.ps1`; the check reports leftover Hermes processes and orphaned tool
servers. Do this before reinstalling or removing Video Producer.

## Starting over or removing Video Producer

The [review tools](../review-tools/README.md) are not part of installation. They are for reviewers who
need to remove Video Producer and install again, or to prove a machine is clean.

```powershell
.\review-tools\Remove-VideoProducer.ps1 -List              # every component, its tier, and what is present
.\review-tools\Remove-VideoProducer.ps1                    # the plan for the default tier; nothing changes
.\review-tools\Remove-VideoProducer.ps1 -Apply             # apply it; you type REMOVE
.\review-tools\Check-VideoProducer.ps1 -Expect AgentRemoved
```

Choose how much to remove with `-Scope`, then fine-tune with `-Remove` and `-Keep`:

- **`-Scope Unregister`** hides Video Producer from Hermes (its profile, its entries in the main Hermes
  config, the skills junction, shortcuts) and keeps everything installed: models, tools, `.venv`.
- **`-Scope Agent`** (the default) also removes the setup and remove skills, the checkout's `.venv`, ffmpeg,
  whisper and download cache, the settings the installer wrote (only its own keys in `.env` and
  `data\model_config.json`), the MiniLM cache, and the two derived Devstral models. Ollama, the pulled models
  and your `data\` stay.
- **`-Scope Full`** also removes the pulled models (`devstral-small-2`, `gemma4:12b`), `OLLAMA_KEEP_ALIVE`
  and the Ollama app. You type `DELETE`, and it means re-downloading tens of GB.
- **Single parts:** `-Remove ollama`, `-Remove whisper,ffmpeg`, or `-Scope Agent -Keep ffmpeg`.
- **Never in a tier** (name them to remove them): `data`, your preparation caches, transcripts and outputs;
  and `ollama-data`, the whole `.ollama` folder including models that are not Video Producer's.
- **Hermes is an application and is never removed**, nor are DaVinci Resolve, Git, the NVIDIA driver, your
  footage, or the checkout folder.

Quit Hermes first. The script refuses while Hermes or its tool servers are running, and ends them only if you
add `-StopHermes` or `-ClearOrphans`. Hermes-side files are moved to a `vp-removed-<time>` backup folder in your
home directory, and `config.yaml` is backed up before it is edited. The backup can hold credentials; delete it
when you are satisfied, or add `-Purge`.

**From inside Hermes:** `deploy\add-to-hermes.ps1` registers `/video-producer-remove` next to
`/video-producer-setup`. It shows the plan first and applies nothing without your explicit yes. For the
Unregister and Agent tiers it starts a background helper that waits for you to quit Hermes and then removes;
for anything that deletes shared tools, models or your data it only gives you the command to run yourself in
PowerShell, where you type `DELETE`.

Tested so far: the earlier removal script on a real machine (Agent tier), and this version in sandboxes and
automated tests (all tiers as plans, an Agent-tier apply, the guards, the background helper and its timeout).
Not yet run: removal of the Ollama app or its models on a real machine, `-Scope Full -Apply`, `-Purge`,
`-StopHermes`, and `/video-producer-remove` inside a live Hermes session. See the
[review tools README](../review-tools/README.md) for details.

## Transcription and troubleshooting

Ollama is installed outside Python's `.venv`, normally at
`%LOCALAPPDATA%\Programs\Ollama\ollama.exe`. Ollama's installer adds that directory to the user's
PATH. In an already-open terminal or Desktop session, use the path helper; it
checks that default location first, then an existing Ollama on PATH:

```powershell
$Ollama = & ./deploy/ollama-path.ps1
& $Ollama --version
```

Do not look for `.venv/Scripts/ollama.exe` or install a Python package to replace
the application. Editing tools reach Ollama through `http://127.0.0.1:11434`.

Setup checks that every editing skill resolves to one readable file, including
older nested copies such as `skills/_generated/`. Ambiguous names stop publication
and report the conflicting paths. User-customized skills are preserved and listed
in `data/setup/agent-connection.json`; review those instructions if routing differs
from this checkout. Use a new Hermes session after updating the profile so already
loaded skill text does not remain in conversation history.

For Resolve's own transcription, ask Hermes to **“transcribe these selected clips
with Resolve's native AI.”** `run_ai_clip_analysis` uses `TranscribeAudio` and
`GetTranscription`, preserving speaker labels and converting frame timecodes. It
handles at most five clips synchronously and saves results under `data/resolve_ai/`.
Spoken search prefers a human-exported SRT/TXT, then this native cache, then the
Whisper cache. Native analysis runs only when requested; it does not replace visual
preparation or change the default Whisper setup.

The release branch reports a successful single-clip test on Resolve Studio 21.1.
Repeated-call/batch stability still needs validation on the target installation.
Start the live check with one disposable clip in a saved test project, then inspect
the transcript and returned search timecodes before trying a batch.

The public whisper.cpp v1.9.4 binary is attached to build **b5130**, not the empty
version-tag asset list. `deploy/native-assets.json` pins the ARM64 CUDA archive and
model hashes. The editor/playbook baseline uses its bundled CUDA runtime, accepting
the transcription slowdown. The demo option in [configuration](configuration.md#demo-runtime-option) preserves Ollama CUDA DLL use.

`VP_TRANSCRIBE_BACKEND=whispercpp` requires the installed executable/model and
surfaces failures. `auto` chooses native CPU Transformers only when the requested
CLI/model is absent; an installed CLI that fails does not silently switch engines.
`transformers` explicitly selects CPU. `VP_WHISPERCPP_MODEL` overrides the model;
`VP_CUDA_DIR` supplies an explicit demo CUDA DLL directory; leave it unset for the
editor/playbook baseline.

- Missing DLL/model or malformed transcription: fix the reported problem before prep;
  failed transcription must not create a successful empty cache.
- Desktop has no repository tools: select **Video Producer** in the public Hermes
  app, open a new session and inspect `data/setup/agent-connection.json`. Use the
  connection setup below if the profile predates these changes.
- First Desktop launch appears idle: fully quit that Hermes instance and relaunch.
- Tools load twice, or the agent is slower than expected: run
  `review-tools\Check-VideoProducer.ps1`. Two servers from the same parent mean two routes are
  installed; delete the main-config `mcp_servers.video_producer` entry. A first message that is slow
  only after a pause usually means Ollama unloaded the model (see
  [Settings that keep it fast](#settings-that-keep-it-fast)).
- A search such as "find all moments of ..." finds nothing in footage that clearly shows it: run
  `review-tools\Diagnose-Search.ps1 -Query "<what you asked>"`. It shows, per prepared clip, how many frames were
  described and what the search returns, and it probes the vision model that confirms matches. If that probe
  reports an error (Ollama could not start the model, usually out of GPU memory), the search now says the
  check failed instead of "none contained"; free GPU memory or restart Ollama and ask again. Older builds
  cached the empty answer; the current build re-searches those clips once.
- A removal or reinstall step says a file is "being used by another process": Hermes's background
  service is probably still running. Close Hermes, run `review-tools\Stop-Hermes.ps1 -Apply`, and retry;
  the removal script names the program holding the folder.
- Resolve is unreachable: open a saved project and enable Local external scripting.
- Binary downloads reset: rerun setup; large release assets use resumable checked ranges.
- Setup stops: inspect the failed command. Do not install an x64 fallback.
- The Video Producer profile never answers: see the next section.

### Hermes sits on "loading", or "Provider temporarily unavailable"

**What you see:** in the Video Producer profile Hermes shows *loading Devstral Small 2 Hermes:Static*, or
*Provider temporarily unavailable, retrying automatically (cycle n/5)*. `ollama ps` lists nothing.

**What it means:** in this profile the "provider" is your local Ollama. Hermes sent a request and Ollama could
not answer it, usually because it cannot load Devstral: there is not enough free GPU memory (about 24 GB once loaded: 14 GB for the
weights plus its context), or Ollama is not running. The installer and its installed-state checks do not see
this, so they can all pass. Press **Esc** to stop the retries; they will not succeed until the cause is fixed.

1. **Ask Ollama directly**, taking Hermes out of the picture:

   ```powershell
   ollama ps
   ollama run devstral-small-2:hermes-static "say hi"
   ```

   An answer means Ollama is fine and the problem is on the Hermes side. An error is the real cause. Out of
   memory looks like `cudaMalloc failed: out of memory ... failed to allocate CUDA0 buffer`. If `ollama ps`
   itself fails, Ollama is not running: open it.
2. **See what is holding the GPU.** Run `review-tools\Check-VideoProducer.ps1` (its GPU lines show memory used
   and free, warn when under 26 GB is free, and list processes that may be holding it) or `nvidia-smi`.
3. **Free the memory**, then repeat step 1:
   - unload other Ollama models: `ollama stop <model name>` (this only unloads, it does not delete);
   - quit any other local model server, including a local model used to run setup;
   - quit GPU-heavy apps (DaVinci Resolve can hold several GB);
   - **Hermes's own local model.** Look for its server and its memory:

     ```powershell
     Get-Process llama-server | Select-Object Id, @{n='CommittedGB';e={[math]::Round($_.PrivateMemorySize64/1GB,1)}}
     ```

     Use the committed figure; the resident (working set) figure understates it badly (a 27B model showed
     1.1 GB resident and 27.8 GB committed). Closing Hermes stopped the server and freed the memory on a
     reviewer machine (Devstral loaded straight afterwards). Another time it was still running after Hermes
     closed and then disappeared on its own a while later, so a server this large may take a minute or more to
     exit: wait and re-run the command before assuming it is stuck. If it is still there after a few minutes,
     run `review-tools\Stop-Hermes.ps1` to list it and `-Apply` to end it. Hermes can
     start it again the next time it launches, so also change the default profile's model away from the local
     one (for example to a cloud model) in Hermes's model settings, relaunch, and run the command above
     again. Confirmed on a reviewer machine: after the default profile was switched from the local model to a
     cloud model, Hermes no longer started the model server and Devstral worked. Only the cloud-model case has
     been tried; selecting Devstral for the default profile (after `deploy\add-ollama-provider.ps1`) has not;
   - a `llama-server.exe` can outlive Ollama and keep holding memory. If one is listed and nothing needs it,
     end that process.
4. When `ollama run` answers, return to Hermes and send a message. The first one after a pause is slow while the
   model loads; see [Settings that keep it fast](#settings-that-keep-it-fast).

How much memory is free depends on everything running on the machine, so the same install can load on one day
and fail on another.

See [configuration and output locations](configuration.md) for local settings and saved files.

## Resolve MCP setup

The Video Producer installer registers both `video_producer` and `resolve`
in the **Video Producer** profile. Resolve's installer supplies `ResolveMCP.exe`,
normally at `C:\Program Files\Blackmagic Design\DaVinci Resolve\ResolveMCP.exe`;
there is no separate Python package to install. Open a saved Resolve project with
Local external scripting enabled before verification.

For an existing working video environment, update the profile connections from
this checkout without repeating dependency or model installation:

```powershell
$VideoProducerHome = & .\deploy\hermes-home.ps1
$HermesPython = & .\deploy\hermes-python.ps1
.\.venv\Scripts\python.exe deploy/configure_hermes.py --home $VideoProducerHome --hermes-python $HermesPython --video-profile
```

An existing `resolve` connection and customized skill/persona files are preserved.
Setup verifies both catalogs through public Hermes before publishing the profile;
failure leaves the previous profile configuration in place. Reopen a new Video
Producer session afterward. The report is `data/setup/agent-connection.json`.

Use Video Producer's existing compound tools for the [playbook workflows](../../overview.md). The
vendor Resolve MCP tools support direct scripting and API discovery; discover
their exact live names before calling them. Catalog verification does not replace
the project-name bridge check or the live editing/export test.
