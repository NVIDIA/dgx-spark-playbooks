---
name: video-producer-setup
description: Install Video Producer or repair missing prerequisites.
---

# Set up Video Producer

Use this for installation, configuration, or missing-prerequisite repair requests.
This skill runs through Hermes's terminal and file tools. It does not require the
Video Producer editing plugin or its MCP server to work.
The setup skill is already installed locally. Use the repository's PowerShell
installer below; no MCP catalog installation is needed.

The recommended onboarding order is Resolve Studio installation, activation and
Local external scripting first, then public Hermes and this setup skill, then
Ollama installed and running before the Video Producer installer. If the user is already in Hermes with Resolve missing,
guide that prerequisite before running the installer. The standard setup path uses
**Qwen3.8 27B** under **LOCAL** in Hermes Desktop's default profile. Ask the user to
select it, wait for downloading and loading to finish, then open a **New session**
for setup and prerequisite repair. Preserve existing settings, providers, and
credentials; do not change their selected model yourself or switch this profile to
Devstral during installation. If local setup cannot resolve a problem, offer a
cloud model with tool support as an optional fallback. Check completed work and
any running installer before resuming the existing setup. The separate Video Producer profile uses
local Devstral through Ollama for MCP tools and Resolve work after setup completes.
Hermes's LOCAL Qwen model is managed separately from Ollama. The editing profile appears only after
dependency/model installation and installed-state checks succeed. Setup-skill
registration and prerequisite checks alone do not create it.

1. Read `project-root.txt` beside this installed skill to locate the checkout;
   otherwise confirm the current working directory and its `AGENTS.md`.
   Read `docs/reviewer-installation.md`. Run commands from that checkout; do not
   assume a drive letter or edit a different clone. The target is Windows ARM64,
   native ARM64 Python 3.14, and an RTX Spark with 128 GB recommended for 4K editing.
   Before downloads or profile changes, verify installed physical memory with
   PowerShell: `(Get-CimInstance Win32_PhysicalMemory | Measure-Object Capacity -Sum).Sum / 1GB`.
   Do not use OS-visible RAM or `nvidia-smi` GPU totals to determine hardware
   eligibility; unified memory can be partitioned. On machines with at least 64 GB
   but less than 128 GB installed, warn that memory is below the recommended 4K
   configuration and that Resolve and local AI models may compete for memory.
   Continue the authorized installation without an additional confirmation; do not
   block downloads or profile creation solely because the machine has 64 GB.
   Explain that successful installation does not establish that the 4K workflow
   will fit in memory; model loading, editing, and export need live verification.
   Below 64 GB, stop setup before downloads, finish useful prerequisite checks,
   and report the hardware shortfall separately.
   Use the user's installed public Hermes app. Setup uses an explicit
   `-HermesHome` first, then `HERMES_HOME`, otherwise `%LOCALAPPDATA%\hermes`.
   It honors custom home paths and creates its named Video Producer profile
   under the selected home. Do not build a separate Hermes installation.
   Setup discovers the public Hermes installation's native ARM64 Python 3.14
   through its launcher and creates a separate video `.venv` with NVIDIA's
   pinned ARM64 CUDA PyTorch wheels. It preserves Hermes's dependencies and
   existing profiles. Older video environments are preserved in
   `.venv-backup-<id>` during migration.
   If an import reports packages from a different Python environment, inspect inherited
   `PYTHONPATH` and `PYTHONHOME` and use the updated installer, which clears them
   for the video environment. Do not repair this by upgrading NumPy or running
   bare `python`/`pip`; use the explicit project interpreter. Confirm the checkout
   path and `.venv/Scripts/python.exe` before claiming the environment is missing.
   Ollama is a separate application at `%LOCALAPPDATA%\Programs\Ollama\ollama.exe`,
   not a Python package or `.venv/Scripts/ollama.exe`. For CLI work, resolve it with
   `$Ollama = & ./deploy/ollama-path.ps1`, then use `& $Ollama --version`.
   This also handles an installed Ollama on PATH. Editing tools connect to its
   local HTTP server; activating a venv does not install or start Ollama.
   Ollama is a user-installed prerequisite: link directly to
   [Ollama for Windows](https://ollama.com/download/windows), ask the user to
   install the full Windows app using **OllamaSetup.exe**, with ARM64 support
   (0.34.3 or later; tested with 0.34.3), rather than the standalone CLI ZIP.
   Ask the user to open Ollama and leave it running, then verify its local server
   connection and running version with the prerequisite checks below before
   continuing setup. Reuse an existing compatible installation. Do not
   automatically download, install, replace, downgrade, restart, or stop Ollama
   as part of Video Producer setup. If checks cannot find an
   executable that a running process reports, explain the conflicting observations
   rather than declaring it deleted or terminating the process.
2. A request to set up Video Producer authorizes the documented dependency downloads
   and local setup. Explain the next step and run it; do not repeatedly ask for the
   same authorization. A request only to check the machine stays read-only. An
   editing request alone does not authorize installation.
3. Inspect prerequisites with
   `powershell.exe -NoProfile -ExecutionPolicy Bypass -File ./deploy/install.ps1 -CheckOnly`.
   This installs nothing; it writes `data/setup/reviewer-prerequisites.json`.
   Normally omit `-Python` so setup discovers the public Hermes runtime. If
   discovery fails while Desktop is installed, use PowerShell
   `Get-Command python.exe -All | Select-Object -ExpandProperty Source` to locate
   the installed runtime. Skip WindowsApps execution aliases. Retry `-CheckOnly`
   with `-Python '<absolute path to python.exe>'`; require the audit to confirm
   native ARM64 and Python 3.14 before reusing that override for installation.
   A launcher lookup failure alone does not establish that Hermes is missing.
   If Hermes is actually missing, use the official public download page in the
   installation guide. Report each remaining blocked component and its action.
4. For missing Git, guide the user to install Git for Windows and reopen the terminal. For a missing NVIDIA
   driver, guide them through the device's supported driver installation.
   When Resolve or ResolveMCP is missing, give the user concrete steps in chat:
   first check their Downloads folder for a matching Resolve Studio Windows ARM64
   installer and link its actual path if found. Always include the clickable
   [official DaVinci Resolve download page](https://www.blackmagicdesign.com/products/davinciresolve).
   Tell them to choose **DaVinci Resolve Studio 21.1 or later, Windows ARM64**
   (the Studio edition is required), extract the download, run the installer,
   launch Resolve and activate their Studio license. Then set
   **Preferences > System > General > External scripting = Local** and open a
   saved project. The released playbook assumes the required ARM64 build is
   available on the official download page. Provide the link and steps directly;
   a pointer to a repository document alone is insufficient. Finish with the
   resume prompt: `/video-producer-setup Continue setting up Video Producer.`
   Continue independent checks while the user completes installation and licensing.
   If Resolve is running with a saved project, verify the vendor bridge before
   starting downloads. From the checkout, run
   `& '<absolute path to verified Python>' -I resolve_bridge/mcp_client.py`
   in PowerShell. The client uses only the standard library, so this check does
   not need the project `.venv`. A returned project name verifies the live Resolve
   bridge only, not the Hermes profile, model inference, editing, or export.
5. Once Resolve Studio is installed and activated with Local external scripting
   enabled, Ollama is installed and running, and the user has requested setup, check for an
   existing installation before starting one. On resuming setup or recovering
   from exit 124, use `process_manage(action="list")` and inspect running installer
   processes with terminal tools. Monitor an existing installation; start another
   only after confirming the previous installer and its child work have stopped
   and fixing the reported cause. A timeout alone does not establish what completed.

   Start the installer as a tracked background terminal process. Downloads and model setup can take
   much longer than the terminal's default 180-second foreground timeout. Call
   `terminal` with these arguments and the checkout's absolute path as `workdir`:

   ```json
   {"command":"powershell.exe -NoProfile -ExecutionPolicy Bypass -File ./deploy/install.ps1 -EditingOnly","background":true,"notify":true}
   ```

   Optional alternative, only when the user asks to keep working in their current
   profile instead of a separate Video Producer profile: add `-SymlinkRoute` to the
   command. It installs the same dependencies, then links `.agents/skills`, trusts the
   repo and adds one `video_producer` MCP server to the current profile's config
   (see `docs/reviewer-installation-symlink-route.md`). Never combine it with the
   Video Producer profile: the tools would load twice.

   Save the returned `session_id`. Monitor that same process using
   `process_manage(action="wait", session_id="<returned id>", timeout=30)`;
   use `action="log"` for additional output. A wait returning while the process
   is still running means keep monitoring, not restart. Report meaningful progress
   until an exit code is available. If completion notifications are unavailable,
   continue polling the same process until it exits.

   This checks Python and the existing Ollama installation,
   installs the project dependencies, FFmpeg and Whisper, downloads the
   vision and semantic-search models, then creates the Video Producer profile and
   configures both Video Producer and vendor Resolve MCP connections and copies
   the existing editing skills after installed-state checks succeed. Resolve's
   installer supplies `ResolveMCP.exe`; preserve an existing `resolve` connection.
   It verifies both catalogs, skill discovery, tool selection, and a
   harmless help call through the installed Hermes runtime before publishing the
   profile. A failed connection check preserves the existing profile. It preserves the
   running Hermes interpreter and Desktop. Require exit code 0 before proceeding
   to verification. Apply this background-and-monitor pattern to other long setup
   commands too, including full installation and model downloads.
6. Keep `VP_CUDA_DIR` unset for editor/playbook setup. The demo DLL option is a
   separate explicit choice described in `docs/configuration.md#demo-runtime-option`; never enable it
   automatically. Do not remove caches, media, models, or existing applications as
   routine installation recovery.
7. Inspect `data/setup/reviewer-installed.json` or rerun
   `./.venv/Scripts/python.exe deploy/check_reviewer.py --installed`.
   Do not equate installed files with a working model or successful editing.

   **Before the user closes Hermes, check what is holding the GPU, and tell them.**
   Hermes's own local-model feature runs its model in its own `llama-server.exe`, separate
   from Ollama, and it can hold tens of GB of GPU memory (a 27B model held about 28 GB). The
   Video Producer profile uses local Devstral through Ollama, which takes about 24 GB once
   loaded (14 GB of weights plus its context). Qwen may remain resident after switching
   profiles and leave too little free memory for Devstral. The installed-state checks do not see this, so
   the install can report success while Hermes later sits on "loading". Run this with the
   terminal tool and report the result in plain words:

   ```json
   {"command":"powershell.exe -NoProfile -Command \"Get-Process llama-server -ErrorAction SilentlyContinue | Select-Object Id, @{n='CommittedGB';e={[math]::Round($_.PrivateMemorySize64/1GB,1)}} | Format-Table -AutoSize\""}
   ```

   Also query actual GPU headroom with
   `nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv`.
   Report process commit and GPU free memory separately: commit does not measure
   GPU usage, and free memory is a snapshot, not proof that Devstral can load.
   Report any resident setup model and link to
   [memory troubleshooting](../../../docs/reviewer-installation.md#hermes-sits-on-loading-or-provider-temporarily-unavailable).
   If Devstral cannot load because memory is occupied, recommend the following recovery:

   - In Hermes's model settings, the user can switch the **default profile** away from
     Qwen to avoid restarting its server: **Devstral** (`devstral-small-2:hermes-static`)
     is a local option; a cloud model is optional. Only the cloud-model recovery has
     been tried on a reviewer machine; using Devstral in the default profile has not.
   - If Devstral is not listed for the default profile, close Hermes and run
     `.\deploy\add-ollama-provider.ps1` from the checkout (it shows a plan first; add `-Apply` to
     write it, with a backup), then reopen Hermes and pick Devstral in the model settings.
   - Then close Hermes completely and relaunch it. A large model server can take a minute or two
     to exit, so check `Get-Process llama-server` before relaunching. If it is still running after
     a few minutes, run `.\review-tools\Stop-Hermes.ps1 -Apply`.

   You may recommend these steps; do not change the user's default model or edit their Hermes
   config yourself, and do not switch this profile to Devstral during installation. It is their
   choice and their credentials.

   After successful installation and installed-state checks, give the following
   concrete handoff in the final reply. Assume a new laptop with no existing
   Resolve projects; include these steps directly instead of only linking docs:

   **Installation is complete. Next, connect Hermes to a test project:**

   1. Open DaVinci Resolve Studio.
   2. In Project Manager, click **New Project**.
   3. Name it **Video Producer Test**, then click **Create**. If that project
      already exists, open it instead.
   4. Press **Ctrl+S**. Leave Resolve open. An empty saved project is enough for
      the connection check; you can import a short video afterward.

   Then tell the user to click the **V profile button at the bottom of the left
   sidebar** in their Hermes app (hover to see **Video Producer**), then open
   **New session**. They do not need the three-dot menu or Profiles settings page.
   Confirm this profile selects `devstral-small-2:hermes-static` for local editing.
   It has the direct MCP connections and editing skills configured. If the V button is
   missing, quit and reopen Hermes.
   They do not need to repeat local setup or use a separate launcher. Their other
   profiles and default models are preserved.

   In that new Video Producer session, paste:

   ```text
   Verify the Video Producer installation without reinstalling. Check the installed-state and agent-connection reports, confirm the MCP tools and profile skills are available, then call where_is_it and report the actual result. With a saved Resolve project open, run ./.venv/Scripts/python.exe resolve_bridge/mcp_client.py from this checkout and report the current project name separately.
   ```

   Explain that this verifies the connection; editing and export still need a
   live test. Let the user quit Hermes themselves so they can read the handoff.

8. In the fresh session, use `skills_list` to confirm the existing editing skills
   and call the available `where_is_it` tool. With a saved Resolve project open, run
   `./.venv/Scripts/python.exe resolve_bridge/mcp_client.py` from the checkout
   and report its project name. The catalog no longer exposes `resolve_status`. Follow `../overview.md` relative to the application root and
   `docs/reviewer-installation.md#workflow-validation` for the playbook workflow:
   SFArchive preparation, whole-bin Golden Gate Bridge search, and five reframed
   exports. Recommend 128 GB unified memory for this 4K workflow. A 64 GB machine
   may proceed with the memory warning above; do not claim its workflow is
   validated until model loading, editing, and export have been tested live.
   Report setup, plugin connection, and live workflow results separately.

Install the setup skill with `deploy/add-to-hermes.ps1` after completing the
official public Hermes app's setup. `install.ps1` and `install.ps1 -EditingOnly` both add
Video Producer as a named profile inside that same app; neither installs Hermes.
