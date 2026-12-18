# Build an Architectural Proposal with Local AI

> A building model, drawings, and illustrated report with Hermes and ComfyUI

## Table of Contents

- [Overview](#overview)
- [Set Up](#set-up)
  - [Step 1. Check Windows and your GPU](#step-1-check-windows-and-your-gpu)
  - [Step 2. Download and open the kit](#step-2-download-and-open-the-kit)
  - [Step 3. Install the desktop applications](#step-3-install-the-desktop-applications)
  - [Step 4. Find the FreeCAD connector folder](#step-4-find-the-freecad-connector-folder)
  - [Step 5. Download the models and install the connectors](#step-5-download-the-models-and-install-the-connectors)
  - [Step 6. Configure the Hermes profile](#step-6-configure-the-hermes-profile)
  - [Step 7. Enable OpenShell and check readiness](#step-7-enable-openshell-and-check-readiness)
  - [Next steps](#next-steps)
- [Run the Demo](#run-the-demo)
  - [Step 1. Open the presenter](#step-1-open-the-presenter)
  - [Step 2. Prepare the applications](#step-2-prepare-the-applications)
  - [Step 3. Build the model and proposal](#step-3-build-the-model-and-proposal)
  - [Step 4. Review and save the outputs](#step-4-review-and-save-the-outputs)
  - [Step 5. Run the workflow again](#step-5-run-the-workflow-again)
  - [Stop the demo](#stop-the-demo)
  - [Next steps](#next-steps)
- [Troubleshooting](#troubleshooting)

---

## Overview

## Basic idea

An architectural request for proposal (RFP) describes what a client wants to build. Turning that brief into a building model, drawings, and a presentation usually means moving information between several applications.

This playbook brings those applications together on a DGX Station running Windows. You will install a supplied kit, then run a workflow that turns its residential tower brief into an illustrated proposal using local AI models and desktop design tools.

Hermes Agent reads the brief with Qwen3.8-27B through an OpenShell sandbox. The kit's presenter runs supplied scripts to populate a workbook, build the architecture, render two views, and assemble the proposal. The workflow uses a fixed project and checks the extracted requirements before building it.

## What you'll accomplish

- Set up the applications, local models, and Hermes profile for the workflow.
- Generate a building information model (BIM), an editable workbook, and three architectural drawings from the supplied project data.
- Render two exterior views and create an illustrated HTML and PDF proposal.
- Review the outputs and reset the applications for another run.

Start with **Set Up** for your first installation. Once setup is complete, use **Run the Demo** each time you want to create a proposal.

## What to know before starting

- How to open Windows PowerShell, paste commands, and find a downloaded file.
- How to install Windows applications and respond to installer prompts.
- How to open an application's menu and run a supplied script or macro.

You do not need to model the buildings by hand. The kit supplies the design data and scripts for this example.

## Supported hardware platforms

| Hardware platform | OS | GPU | Multi-node capable hardware |
| --- | --- | --- | --- |
| **DGX Station** | Windows 11 ARM64, 24H2 or newer | NVIDIA GB300 | — |

Use the September 2026 Windows cumulative update or later and a driver supplied for your Station. OpenShell also requires working Microsoft MXC support; the setup check verifies the runtime on your system. Applications, inference, and rendering run in Windows.

## Prerequisites

**Hardware requirements**

- One DGX Station with the GPU and OS listed above.
- About 150 GiB of free space on your Windows user volume for roughly 82 GiB of downloads, extracted applications, models, and generated files. Allow more space for repeated runs.

**Software and access requirements**

- Internet access to download the kit, applications, and model weights.
- Permission to install Windows software and approve installer prompts.
- Windows Package Manager (WinGet), provided by [App Installer](https://apps.microsoft.com/detail/9NBLGGH4NNS1).
- A signed-in Windows desktop session. Use the same Windows account for setup and the demo.

The setup installs or configures the following tools:

| Tool | Role in the workflow |
| --- | --- |
| Hermes Agent and OpenShell | Read the supplied RFP summary using a sandboxed agent profile |
| llama.cpp and Qwen3.8-27B | Serve the local reasoning model |
| LibreOffice Calc | Show the project program, floor register, and apartment totals |
| FreeCAD | Generate the building model, exchange files, and dimensioned drawings |
| Blender | Build an editable scene and render two exterior views |
| ComfyUI | Finish the exterior images with local image models |
| Microsoft Edge and Photos | Display the brief, drawings, and final proposal |

## The supplied project

The UB-03 brief describes 320 homes in two residential towers of 56 and 43 storeys above a shared podium. The program totals 459,000 ft² above grade and 60,000 ft² below grade.

The workflow produces an architectural concept. Structural analysis and member sizing are outside its scope.

## Ancillary files

Download the complete kit and checksum from the release linked in **Set Up**. Keep the extracted folder in place after installation: the registered presenter uses scripts from that folder.

The kit includes its design inputs, application scripts, image workflows, and download manifest. Applications and model weights download from their publishers during setup and retain their own license terms. The kit includes `LICENSE` and `NOTICES.md` for its code and supplied assets.

## Time & risk

- **Estimated time:** 2 HOURS for first setup and a run, as a planning estimate. Large model downloads dominate the first installation; allow longer for a slow connection, Windows updates, or restarts. Once installed, a run was reported to take about nine minutes on the source system.
- **Risk level:** Medium. Setup installs software and configures a Hermes profile, and the demo controls several desktop applications.
- **Stop or rollback:** Let an active workflow finish before closing its applications. Enter `exit` to leave the presenter, then stop the OpenShell profile as described in **Run the Demo**. Downloaded files and installed applications remain available for another run.
- **Last updated:** 12/14/2026
  - Added Windows setup and a repeatable RFP-to-proposal workflow using the public input kit.

## Set Up

## Set up the architectural proposal workflow

You will download the kit, install the design applications and local AI models, and configure Hermes to run the workflow.

Run the PowerShell commands on your Station in the same Windows account throughout setup. Keep the kit in its installation folder after you finish.

### Step 1. Check Windows and your GPU

**First, update Windows and the Station driver.**

Open **Settings → Windows Update**, install available updates, and restart if requested. Use the Windows ARM64 display and compute driver supplied by your Station manufacturer.

**Then, open Windows PowerShell and check the tools.**

Open **Start**, search for **Windows PowerShell**, and open it in your signed-in desktop session. Run:

```powershell
(Get-CimInstance Win32_ComputerSystem).SystemType
nvidia-smi.exe --query-gpu=name,driver_version --format=csv,noheader
winget.exe --version
```

The first command should report `ARM64-based PC`. The second should list `NVIDIA GB300` and its driver version. The third should print a WinGet version.

If WinGet is missing, install [App Installer](https://apps.microsoft.com/detail/9NBLGGH4NNS1), then open a new PowerShell window and repeat the check.

**Success:** PowerShell reports the ARM64 system, GB300 GPU, and WinGet version.

### Step 2. Download and open the kit

**First, save both files below to your Downloads folder.**

- [Download the Station kit](https://github.com/cbnv3d/AEC-Agentic-GB300-Station/releases/download/station-review-2026-12-12.15/diyara-station-public-kit.zip)
- [Download its SHA-256 checksum](https://github.com/cbnv3d/AEC-Agentic-GB300-Station/releases/download/station-review-2026-12-12.15/diyara-station-public-kit.zip.sha256)

Keep the filenames `diyara-station-public-kit.zip` and `diyara-station-public-kit.zip.sha256`. The checksum lets you check that the ZIP matches the supplied release.

**Then, verify and extract the download in PowerShell.**

These commands use your default Downloads folder. If you saved the ZIP elsewhere, change the first line to its full path before running the block.

```powershell
$zip = Join-Path $env:USERPROFILE 'Downloads\diyara-station-public-kit.zip'
$expected = ((Get-Content -LiteralPath "$zip.sha256" -Raw).Trim() -split '\s+')[0]
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'Kit checksum mismatch' }
Unblock-File -LiteralPath $zip
$installRoot = Join-Path $env:LOCALAPPDATA 'AEC-Playbook'
Expand-Archive -LiteralPath $zip -DestinationPath $installRoot
Set-Location (Join-Path $installRoot 'diyara-two-view')
```

The kit is now under `%LOCALAPPDATA%\AEC-Playbook\diyara-two-view`. Keep this folder in place. If it already exists from an earlier setup, use **The kit folder already exists** in Troubleshooting before extracting again.

**Next, list the downloads the installer will use.**

```powershell
.\Install-Station.ps1 -Stage Plan
```

This command lists filenames and publisher URLs without installing anything. If Windows blocks the local script, see **PowerShell blocks a script** in Troubleshooting.

**Success:** The ZIP checksum matches, and PowerShell lists the planned downloads.

### Step 3. Install the desktop applications

**First, run the desktop installer from the kit folder.**

```powershell
.\Install-Station.ps1 -Stage Desktop
```

This installs 7-Zip and Git as needed, downloads portable FreeCAD and Blender, installs LibreOffice Calc, and installs the kit's Hermes release. Approve the Windows installer prompts and wait for the command to finish.

If the installer requests a restart, restart Windows, open PowerShell, return to the kit folder using the command below, and repeat the Desktop command.

**Then, save the application paths and open a new PowerShell window.**

The installer prints paths beginning with `FreeCAD:` and `Blender:`. Keep them for the next step. Close this PowerShell window and open a new one so it picks up the updated command paths.

Run:

```powershell
Set-Location (Join-Path $env:LOCALAPPDATA 'AEC-Playbook\diyara-two-view')
hermes --version
```

If an existing Hermes installation differs from the kit's release, follow **An existing Hermes version blocks setup** in Troubleshooting before replacing it.

**Success:** The installer prints `Verified Hermes Agent v1.0.2 from its local release commit.`, and `hermes --version` reports `v1.0.2` in the new window.

### Step 4. Find the FreeCAD connector folder

**First, open the portable FreeCAD application installed in Step 3.**

Use the full `FreeCAD:` path printed by the installer. In FreeCAD, select **View → Panels → Python Console**.

**Then, find where FreeCAD loads its add-ons.**

Paste this line into the FreeCAD Python console and press Enter:

```python
import FreeCAD, os; print(os.path.join(FreeCAD.getUserAppDataDir(), "Mod"))
```

Copy the full path it prints, including the final `Mod`. Save it in a text file or keep it on the clipboard. The next step uses this location to install the connector that lets the workflow control FreeCAD.

Close FreeCAD before continuing.

**Success:** You have saved the `Mod` path for this FreeCAD version.

### Step 5. Download the models and install the connectors

**First, return to PowerShell in the kit folder.**

Run:

```powershell
$mod = Read-Host 'Paste the FreeCAD Mod directory'
.\Install-Station.ps1 -Stage Services -FreeCADModDirectory $mod
```

At the prompt, paste the path from Step 4 without surrounding quotes and press Enter.

The installer prepares the local Qwen model server, ComfyUI and its image models, and the connectors used by the applications. It also installs or updates Edge and Photos.

This is the largest download step. Leave PowerShell open until it returns to its prompt. Interrupted transfers can resume when you run the same command again; a checksum mismatch needs inspection before retrying.

**Then, check FreeCAD's model export.**

1. Reopen the same **FreeCAD.exe** from Step 3.
2. Select **File → Open** and open `Repair-FreeCADShapely.FCMacro` from the kit's `support` folder.
3. Select **Macro → Macros**, select the macro, and select **Execute**.
4. Read the result in FreeCAD's report view. If it is hidden, enable **View → Panels → Report view**.

The macro installs the matching Shapely package if needed, creates a test wall, and reopens its Industry Foundation Classes (IFC) exchange file. IFC lets other design tools read building geometry and information.

**Next, check drawing export and start the connector.**

1. Open and execute `support\Check-WallDrawing.FCMacro` in the same way.
2. Check that the generated drawing measures **4,000 × 3,000 mm**.
3. In the workbench selector, choose **MCP Addon**.
4. Select **FreeCAD MCP → Start RPC Server**.
5. Check that the report shows `127.0.0.1:9875`.
6. Turn off **View → Panels → Python Console** when finished.

Leave FreeCAD open for now. The connector lets the presenter send the supplied modeling scripts to FreeCAD.

**Success:** The Services command finishes without an error, the IFC test reports a **2.400 m³** wall, the test drawing has the expected dimensions, and the connector reports `127.0.0.1:9875`.

### Step 6. Configure the Hermes profile

**First, return to PowerShell in the kit folder and run:**

```powershell
.\Install-Station.ps1 -Stage Profile
```

This creates the `aec-lite` profile, connects it to the local Qwen endpoint, registers the FreeCAD and ComfyUI services, and installs the presenter. It also downloads the lighting panorama for Blender.

The presenter uses the public design inputs and image workflows included in the kit. Keep the default application paths for this walkthrough.

**Then, check the registration message.**

Look for `Presenter registered.` in the output. The presenter retains the location of this kit, so keep the folder in place after registration.

**Success:** PowerShell reports that the presenter is registered.

### Step 7. Enable OpenShell and check readiness

**First, close Hermes Desktop if it is using the `aec-lite` profile.**

OpenShell runs the agent's RFP reasoning in a sandbox. The Windows presenter runs the visible desktop applications.

**Then, install and check the OpenShell runtime.**

In PowerShell in the kit folder, run:

```powershell
.\Install-Station.ps1 -Stage OpenShell
.\Install-Station.ps1 -Stage CheckOpenShell
```

The first command installs the plugin and runtime, checks Windows support, and starts the sandbox. The second checks the active profile. The plugin is beta; if the check reports an OS or MXC problem, follow the reported diagnostic before continuing.

**Success:** The check reports profile `aec-lite`, `sandboxed: true`, and `state: running`, followed by `Hermes with OpenShell is running (aec-lite).`

### Next steps

Open **Run the Demo** to prepare the desktop and create your first proposal. You only need to repeat setup when repairing or changing the installation.

## Run the Demo

## Create a proposal from the supplied brief

You will start the presenter, prepare the applications, and run the supplied architectural workflow. It creates a new set of outputs for the UB-03 project on each run.

Complete **Set Up** first. Use the same Windows account and keep the kit in its original folder.

### Step 1. Open the presenter

**First, save any work in the demo applications.**

The workflow uses Calc, FreeCAD, Blender, Edge, and Photos. Save edited documents before closing them if the presenter asks for a blank workspace.

**Then, open Windows PowerShell on your Station and run:**

```powershell
& "$env:LOCALAPPDATA\AEC-Playbook\diyara-two-view\Start-Station.ps1"
```

You can run this command from any folder. It opens the presenter and checks the `aec-lite` OpenShell profile.

**Success:** The presenter reports `Hermes with OpenShell is running (aec-lite).` and shows the `aec-present` prompt.

### Step 2. Prepare the applications

**First, enter this command at the presenter's `aec-present` prompt:**

```text
Initiate Health
```

This prepares the desktop and warms the local models. It also prints a `Run directory:` path. Copy that path so you can find the generated files later.

**Then, check the desktop and arrange the windows.**

The presenter opens the following:

| Application | What you should see before the workflow starts |
| --- | --- |
| Edge | The RFP and ComfyUI workflow in browser tabs |
| Calc | An untitled workbook with one empty sheet |
| FreeCAD | A blank document |
| Blender | An empty viewport |
| Photos | The workflow schematic |

Move or resize the windows while preparation runs. Some windows can overlap on a smaller display; the presenter brings the working application forward during the workflow.

Wait for the green **Study the schematic** prompt before continuing. If preparation fails, read the reported diagnostic and use Troubleshooting.

**Success:** The applications are ready, and the presenter asks you to study the schematic and enter the workflow command.

### Step 3. Build the model and proposal

**First, enter this command at `aec-present`:**

```text
run AEC RFP workflow
```

The workflow reads the supplied brief and checks its requirements. It then uses the kit's scripts and design data to build the example project.

**Then, leave the applications untouched while the workflow runs.**

Watch the presenter's progress messages. In particular, let FreeCAD finish generating drawings before clicking in its window or closing it.

| Stage | What happens |
| --- | --- |
| Read the RFP | Hermes extracts the specified requirements from the supplied summary and scope addendum |
| Fill the workbook | Calc populates the project program, floor register, and unit mix |
| Build the architecture | FreeCAD generates the building information model, exports it, and creates three drawings |
| Review the drawings | The workflow reconciles measurements and prepares drawing images for Photos |
| Render the views | Blender builds the scene and renders the Hero and Southeast views |
| Finish the images | ComfyUI applies the supplied image workflows and city backgrounds |
| Create the proposal | The workflow checks the new images and opens the illustrated proposal in Edge |

If a drawing stays on screen, check the presenter's last message before interacting with FreeCAD. Rendering and drawing generation can take time.

**Success:** The presenter reports `Final proposal opened in Edge.`, and Edge displays the generated proposal.

### Step 4. Review and save the outputs

**First, open the run folder printed in Step 2.**

In File Explorer, paste the full path into the address bar and press Enter. Keep this folder if you want to share or review the results later.

| Output | What to check |
| --- | --- |
| `proposal.html` and `proposal.pdf` | The illustrated proposal opens and includes both exterior views |
| `RFP.pdf` | The supplied brief is available beside the proposal |
| `floor-register.ods` | The **Project Program**, **Floor Register**, and **Unit Mix** sheets account for 320 homes and 519,000 ft² in total |
| `bim_live_01` | Native FreeCAD and IFC4 building files are present |
| `drawings_live_01` | Three A2 PDFs cover DW-01 ground floor, DW-02 West elevation, and DW-03 tower section |
| `presentation.blend` | The editable Blender scene is saved |
| `gallery\hero\final.png` and `gallery\ext_se\final.png` | Both images are 896 × 1,120 pixels and show the Hero and Southeast views |

**Then, check that the workflow finished.**

Open `status.json` in the run folder. Its `stage` should read `Proposal issued`. The folder also includes `timings.jsonl` for stage durations and `openshell-status.json` for the sandbox state used when reading the RFP.

**Success:** The proposal, workbook, building files, drawings, and two exterior images are present, and the run status is `Proposal issued`.

### Step 5. Run the workflow again

**First, reset the applications after a successful run.**

At `aec-present`, enter:

```text
clean slate
```

Wait for `Ready for another run.` The reset keeps the completed proposal files. If you edited a document, save your changes before closing it.

**Then, create another proposal.**

Enter:

```text
run AEC RFP workflow
```

Use the new run directory for its outputs.

**Success:** You can repeat the workflow without reinstalling the kit, and the earlier run's files remain available.

### Stop the demo

Let an active workflow finish before stopping. Enter `exit` at `aec-present` to return to PowerShell, then run:

```powershell
hermes -p aec-lite sandbox off
```

Review any profile changes Hermes offers when stopping the sandbox. Save your work and close the desktop applications when you are done. Exiting the presenter does not establish that every application or local model service has stopped.

To resume later, run the following in PowerShell, then return to Step 1:

```powershell
hermes -p aec-lite sandbox on
& "$env:LOCALAPPDATA\AEC-Playbook\diyara-two-view\Install-Station.ps1" -Stage CheckOpenShell
```

### Next steps

- Review the generated FreeCAD and Blender files to explore how the supplied scripts build the example project.
- Use `-CheckRfp` as described in Troubleshooting to check the agent's RFP extraction without building the model.
- Use the optional cold-start procedure in Troubleshooting to rehearse from closed applications.

## Troubleshooting

## Common issues

Run PowerShell commands below in your Station's signed-in Windows account. Installer commands beginning with `.\` run from `%LOCALAPPDATA%\AEC-Playbook\diyara-two-view`.

| Symptom | Cause | Fix |
| --- | --- | --- |
| `winget` is not found | App Installer is missing or the terminal has an older command path | Install [App Installer](https://apps.microsoft.com/detail/9NBLGGH4NNS1), open a new PowerShell window, and repeat the check. |
| A script cannot run because script execution is disabled | PowerShell's execution policy blocks local scripts | Follow **PowerShell blocks a script** below. |
| `Expand-Archive` reports existing files | The kit folder already contains a previous extraction | Follow **The kit folder already exists** below. |
| A download stops | The transfer was interrupted | Repeat the same installer stage. The downloader resumes partial transfers and reuses completed files whose checksums match. |
| An installer reports `Checksum mismatch` | A partial or cached file differs from the pinned download | Inspect the exact path in the error. Move that file aside, download the pinned file again, and retry the stage. Keep completed downloads that passed their checks. |
| Desktop reports a different existing Hermes release | The installed Hermes checkout differs from the kit's pinned release | Follow **An existing Hermes version blocks setup** below. |
| FreeCAD has no **MCP Addon** workbench | The connector may have been installed in another FreeCAD version's profile | Repeat the FreeCAD console path check in Set Up, Step 4. Run Services with that exact `Mod` path, restart FreeCAD, and select **MCP Addon**. |
| Photos is missing or does not open | Photos needs installation or an update | Install or update [Microsoft Photos](https://apps.microsoft.com/detail/9WZDNCRFJBH4), open it once, and repeat Services. |
| OpenShell readiness fails | Windows support, MXC, or profile configuration needs attention | Read the reported diagnostic. Apply requested Windows updates and restart if needed, then repeat OpenShell and CheckOpenShell from Set Up, Step 7. |
| Hermes reports that the profile runs elsewhere | The sandboxed profile needs the supplied presenter route | Start the demo with `Start-Station.ps1` from Run the Demo, Step 1. Close Hermes Desktop if it is displaying `aec-lite`. |
| `Start-Station.ps1` asks you to register this copy | The registered presenter points to another kit location | From the intended kit folder, run `.\Install-Station.ps1 -Stage Profile`, then start that copy. |
| Preparation finds an edited CAD or Blender document | An existing document is using the application | Save your work before closing its window, then retry `Initiate Health`. |
| Models exist, but preparation reports a missing dependency | The active service may use another model directory or installation | Read the run's service logs. Compare the named files and paths with `assets\station-downloads.json` in the kit and confirm that ComfyUI is the copy installed by this kit. |
| The workflow stops | A stage failed before the proposal completed | Open the `status.json` path printed by the presenter and inspect the named stage and error. Preserve the run folder. Follow the specific recovery below for an RFP connection failure; do not start another build while FreeCAD is still working. |

## PowerShell blocks a script

If your organization's policy permits local scripts, run this in the PowerShell window used for setup:

```powershell
Set-ExecutionPolicy -Scope Process RemoteSigned
```

Repeat the blocked command. This setting applies only to this PowerShell process. If organizational policy still blocks the script, use your organization's approved process to enable it.

## The kit folder already exists

If you are continuing setup with the same extracted release, return to the existing folder and continue with the relevant stage:

```powershell
Set-Location (Join-Path $env:LOCALAPPDATA 'AEC-Playbook\diyara-two-view')
```

If you intend to replace an earlier kit, first save your work and stop the presenter and its applications. Preserve the existing folder before extracting the replacement. After extraction, repeat the Profile stage to register the intended copy. Avoid overwriting scripts while a workflow is active.

## An existing Hermes version blocks setup

The kit expects Hermes v1.0.2 at a specific release commit. Review the [Hermes release](https://github.com/NousResearch/hermes-agent/releases/tag/v1.0.2) and preserve your existing profiles and sessions before replacing a different version.

To install the kit's release, run from the kit folder:

```powershell
.\Install-Station.ps1 -Stage Desktop -UpgradeHermes
```

Open a new PowerShell window and check `hermes --version` before continuing setup. A GitHub rate-limit message from the optional update check can appear after the installed version is printed; the Desktop stage also verifies the local release commit.

## Check RFP extraction without building the model

After completing setup, run:

```powershell
& "$env:LOCALAPPDATA\AEC-Playbook\diyara-two-view\Start-Station.ps1" -CheckRfp
```

This sends the supplied RFP summary and scope addendum through the installed Hermes profile and checks seven expected fields. It does not open the desktop applications or build the proposal.

**Success:** The command prints `PASS` and the location of its diagnostics. A passing RFP check covers extraction only; use the full workflow to check modeling, rendering, and proposal generation.

## The RFP connection closes while Hermes is reading

Keep the presenter and demo applications open. Check the diagnostic from the failed RFP turn. If it reports that a token was issued in the future, open Windows **Settings → Time & language → Date & time**. Use **Sync now** if the displayed clock is incorrect.

**First, stop the profile from a second PowerShell window.**

Close Hermes Desktop if it is using `aec-lite`, then run:

```powershell
hermes -p aec-lite sandbox off
```

If Hermes lists profile changes, inspect them with:

```powershell
hermes -p aec-lite sandbox handback
```

Use `hermes -p aec-lite sandbox off --keep` only if you recognize the changes and want to retain them on the host.

**Then, restart the profile and check it.**

```powershell
hermes -p aec-lite sandbox on
hermes -p aec-lite sandbox status
```

Wait for `state: running` and `sandboxed: true`. Return to the original presenter and retry `run AEC RFP workflow` only when it reports `Desktop ready. Retry run AEC RFP workflow after resolving the RFP error.` If the connection fails again, keep the diagnostic for review.

## Rehearse from closed applications

Use this optional check after setup to repeat the demo from an idle desktop.

1. Enter `exit` if the presenter is open.
2. Save your work and close Calc, FreeCAD, Blender, Edge, and Photos.
3. In PowerShell, run:

```powershell
& "$env:LOCALAPPDATA\AEC-Playbook\diyara-two-view\Start-Station.ps1" -ColdStart
```

The launcher checks the applications and model services. If it identifies idle demo processes, it can ask for confirmation before stopping them. Review every listed process. Type `STOP` only at that confirmation prompt and only when work has finished for every process shown. Press Enter to leave them running.

A busy or unreadable queue, active client, or unexpected port owner blocks the launch. Resolve the reported blocker before retrying. If you are back at the normal PowerShell prompt, the launcher has exited; it is no longer accepting confirmation.

When `aec-present` appears, follow Run the Demo from Step 2. The launcher saves a receipt under `%LOCALAPPDATA%\AEC-Playbook\cold-starts`; preparation copies it into the new run folder as `cold-start.json`.

For an automated rehearsal after the same cold checks, use `-ColdRehearse` instead of `-ColdStart`. It runs preparation and the workflow without waiting for the two presenter commands.
