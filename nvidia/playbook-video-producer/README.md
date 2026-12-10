# Set Up An AI Video Production Assistant

> Have local AI help you prepare and deliver videos with DaVinci Resolve

## Table of Contents

- [Overview](#overview)
- [Instructions](#instructions)
- [Troubleshooting](#troubleshooting)

---

## Overview

## Basic idea

Video Producer Agent is a local AI editing assistant for DaVinci Resolve. Use Hermes Desktop to find moments in footage, assemble editable timelines, and export videos in multiple aspect ratios while retaining control over the edit in Resolve.

We will first use Hermes with a cloud based model for initial setup, though you can choose to configure a local model. After setup, a separate Video Producer profile will use a local Devstral model with footage-analysis through Ollama.

## What you'll accomplish

* Set up Video Producer and verify its connection to a saved Resolve project.
* Prepare sample footage, find laptop shots in one clip, and find moments within varying video shots across a bin.
* Build editable timelines, reframe the Spark edit into five aspect ratios, and inspect the rendered media package.

## What to know before starting

**Required:** Basic Resolve project and Media Pool navigation, Windows application installation, and access to a cloud model with tool support in Hermes for guided setup.

**Optional:** If you haven’t already, go through [Set Up an AI Agent playbook](https://build.nvidia.com/playbooks/start-with-agent), then return here with Hermes Desktop installed and a working cloud-model session.

## Supported hardware platforms

|Hardware platform|OS|Memory|
|-|-|-|
|**RTX Spark**|Windows 11 ARM64|128 GB unified memory|

## Prerequisites

**Hardware requirements**

* The hardware platform in the matrix above, with a supported NVIDIA driver.
* Storage for local models, approximately **5.92 GB** of sample downloads, extracted footage, preparation caches, and rendered exports.



**Software and access requirements**

* [Ollama for Windows](https://ollama.com/download/windows), full app with ARM64 support, **0.34.3 or later**.
* [DaVinci Resolve Studio](https://www.blackmagicdesign.com/products/davinciresolve/studio), with a license and a **21.1 or later Windows ARM64** installer.
* Official [Hermes Desktop](https://hermes-agent.nousresearch.com/desktop), with a cloud model configured for setup. The installer reuses its native ARM64 Python runtime and creates an isolated video environment.
* Git on PATH and internet access for dependencies, models, and samples.

Download and extract both sample files, preferably into your **Videos** folder.

|Download|Size|
|-|-|
|[RTX\_Spark\_26CPTX\_Announcement\_Clip.mp4](https://drive.google.com/file/d/1qJadpUBsKMD2eTJzdJKyw_Gv-_XO4akZ/view)|5.12 GB|
|[SFArchive.zip](https://drive.google.com/file/d/1r9DWT08L5l9wIZHeIxcY7TsbC-DZ1fBD/view)|806 MB|

## Time to Complete

* **Estimated time:** 1 hour. This accounts for initial model/sample downloads and footage preparation. Slower networks or larger footage can take longer.

## Instructions

## Step 1. Install and start Ollama

Install the full [Ollama Windows app](https://ollama.com/download/windows) with ARM64 support, version 0.34.3 or later. Reuse a compatible existing installation without downgrading it. Run **OllamaSetup.exe**, then make sure the **Ollama icon appears in the Windows system tray** in your task bar near the clock (check **Show hidden icons** if needed). Leave Ollama running while you use Video Producer.

- *Note: You don't need to run an `ollama` terminal command or choose a "Launch" option. Our Video Producer setup will download the models and configure Hermes for you.*

## Step 2. Prepare Resolve

**In Resolve:** Use the [official download page](https://www.blackmagicdesign.com/products/davinciresolve) or an approved installer already available to you. Confirm it is **DaVinci Resolve Studio 21.1 or later for Windows ARM64**. If that build is unavailable, stop and record the prerequisite blocker. Extract and run the installer, install the default components, then launch Resolve and activate your license.

If prompted to Optimize DaVinci Neural Engines, select **Optimize.** Then restart the application.

In the top toolbar, set **DaVinci Resolve > Preferences > System > General > External scripting = Local** and save the setting. This lets Hermes connect to Resolve on your computer.

In Resolve's Project Manager, create a new project named **Video Producer Test**. Press **Ctrl+S** and leave Resolve open.

## Step 3. Add the setup instructions to Hermes

**In Hermes:** Install and open the official [Hermes Desktop Windows app](https://hermes-agent.nousresearch.com/desktop) if needed. Configure a cloud model with tool support in the default profile, then open a New session. We'll use cloud for the initial setup, where a bigger model helps, then switch to a local model for the demo, where privacy and speed matter. Paste this prompt:

```text
Clone https://github.com/NVIDIA/Video-Producer-Agent with --branch public-repo-cleanup into a Projects\Video-Producer-Agent folder under my Windows user folder. Do not use the default main branch. This walkthrough was authored from commit 984e526d5f6b5dd400b1482b80a08c78c5d7d693; report the checked-out commit and any difference before installation. If a copy already exists, inspect its branch, commit, and local changes. Preserve my files and do not switch branches over uncommitted changes. Confirm the checkout is on public-repo-cleanup before registering its setup instructions.

Read AGENTS.md, deploy/skills/video-producer-setup/SKILL.md, and docs/reviewer-installation.md. Register the setup instructions by running this command from the repository folder:

powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\deploy\add-to-hermes.ps1

Use my active Hermes home and preserve my existing settings. Verify the registered skill matches this checkout and Hermes can load video-producer-setup. Report the repository location and registration result. Do not start installation.
```

## Step 4. Install Video Producer

After registration succeeds, open **New session** in the same default profile and send:

```text
/video-producer-setup Set up Video Producer on this machine.
```

If you do not see this skill, try restarting the app and opening a new session.

Hermes will check prerequisites and guide any missing installations. It then installs Video Producer's dependencies and local editing models. The source walkthrough estimates 10–20 minutes for first-install downloads. Keep Hermes open until installation finishes.

If setup pauses for an installation or an error, complete the requested action, then send:

```text
/video-producer-setup Continue setting up Video Producer. Check the existing installation and any running installer before resuming.
```

**Check:** Hermes reports successful installation and creation of the **Video Producer** profile.

## Step 5. Switch profiles and check the connection

For the rest of this walkthrough, use the **Video Producer** profile with local
**Devstral** (`devstral-small-2:hermes-static`). It has the skills and MCP connections
for Resolve editing. The setup profile keeps your cloud model configured, while the editing profile uses local Devstral for footage-analysis and tool calling.

Click the **V profile button at the bottom of the left sidebar**, then open a **New session**. If the button is missing after successful installation, quit and reopen Hermes.

![The V button switches to the Video Producer profile in Hermes.](https://raw.githubusercontent.com/NVIDIA/dgx-spark-playbooks/refs/heads/main/nvidia/playbook-video-producer/assets/hermes-video-producer-profile.png)

Paste this into Hermes (and make sure your **Video Producer Test** project is still open in Resolve):

```text
Verify the Video Producer installation without reinstalling. Check the installed-state and agent-connection reports, confirm the MCP tools and profile skills are available, then call where_is_it and report the actual result. With a saved Resolve project open, run ./.venv/Scripts/python.exe resolve_bridge/mcp_client.py from the Video Producer repository folder and report the current project name separately.
```

**Check:** Hermes reports **Video Producer Test** as the current project. Installed tools alone do not confirm the connection. If the check fails, keep the saved project open and send:

```text
Diagnose the failed Video Producer connection check. Explain the error and guide me through the specific correction before checking again.
```

## Step 6. Import the samples

Use the files you downloaded and extracted in the **Overview** tab’s **Prerequisites** section.

**In Resolve:** Create a Media Pool bin named **Demo Footage**. Import the announcement video and **all videos from the extracted archive** into it. Then click inside the bin's clip list and select all the videos so Hermes can prepare the entire sample set.

## Step 7. Make the footage searchable

**In Hermes:** Send:

```text
Prep all these selected videos.
```

Preparation analyzes footage so later searches can find its contents. Keep Hermes and Resolve open while it runs. To check progress, send:

```text
Show prep status.
```

**Check:** All sample videos have completed preparation before continuing.

If progress appears stuck or clips fail, send:

```text
Check the current preparation job and report its progress or errors. If it is still running, monitor that job instead of starting another. Check for model or memory errors and explain any blocker. Keep the shared Ollama server running; do not restart it or increase its parallelism.
```

## Step 8. Build the Spark timeline

**In Hermes:** After preparation finishes, open **New session** in Video Producer. Keep using this session through export.

**In Resolve:** Select only **RTX_Spark_26CPTX_Announcement_Clip** in the Media Pool.

**In Hermes:** Send:

```text
Find every moment with an NVIDIA Spark laptop and put them on a timeline called Spark.
```

**Check in Resolve:** Open **Spark** and play its segments to confirm they show the laptop. With the sample footage, expect approximately **3–6 matching segments**. They remain editable at their original framing.

If you get only one segment, no matches, or unrelated footage, send:

```text
The Spark search returned fewer or different matches than expected. Check which source clip was searched, whether its preparation is complete, and any reported search errors. Explain what you find before retrying or changing the timeline.
```

## Step 9. Search for the Golden Gate Bridge

**In Resolve:** Keep **Demo Footage** open in the Media Pool.

**In Hermes:** Send:

```text
Search the whole bin for the golden gate bridge.
```

**Check in Resolve:** Open the new timeline Hermes reports and play the results. With the sample footage, expect approximately **three matching segments**. Confirm they show the bridge and retain their original framing. Resolve any reported skipped or unprepared videos before treating the search as complete.

## Step 10. Create five versions of Spark

**In Resolve:** Open the **Spark** timeline again so it is the active timeline.

**In Hermes:** Send:

```text
Fast reframe this to all ratios.
```

**Check in Resolve:** Five new Spark timelines appear: **9:16, 1:1, 16:9, 4:3, and 21:9**, with names such as **Spark_9x16**. Fast reframing tracks the assembled timeline as a whole. Review each version across cuts to check that the laptop stays in frame

## Step 11. Save and review the media package

**In Hermes:** Continue in the same session and send:

```text
Save the media package.
```

Keep Resolve and Hermes open until rendering and packaging finish. Hermes reports the package location and opens it in File Explorer. If you cannot find the folder, send:

```text
Where did you save it?
```

**Check:** The package contains five rendered Spark versions, one per ratio. Play the videos, or use the folder's **index.html** to browse them, and check audio and framing. Each video contains the assembled Spark edit. The Golden Gate Bridge search remains an editable Resolve timeline.

If export is interrupted or reports a failure, send:

```text
Check the existing export jobs and media package. Report which Spark versions finished, which are still running, and which failed. Inspect Resolve's render queue before retrying so we do not start duplicate exports.
```

Save the Resolve project with **Ctrl+S**. To return later, open Ollama and leave it running, reopen Resolve and Hermes, select Video Producer, and use your saved project.

## Cleanup

Save the Resolve project with **Ctrl+S** and wait for active preparation or export jobs to finish. Close the applications normally when finished. Keep the shared Ollama server available if another application uses it.

For optional removal, first inspect the plan from the Video Producer checkout in PowerShell:

```powershell
.\review-tools\Remove-VideoProducer.ps1 -Scope Unregister
```

This displays the unregistered plan without applying it. Read the [removal guidance](https://github.com/NVIDIA/Video-Producer-Agent/blob/984e526d5f6b5dd400b1482b80a08c78c5d7d693/docs/reviewer-installation.md#starting-over-or-removing-video-producer) before choosing a scope or applying it. Unregistering is intended to preserve footage, exports, models, and the installed environment.

## Optional — next steps / advanced usage

- Repeat the workflow with footage you have permission to use, checking every visual match and rendered result.
- Review [configuration and output locations](https://github.com/NVIDIA/Video-Producer-Agent/blob/984e526d5f6b5dd400b1482b80a08c78c5d7d693/docs/configuration.md) before changing model settings or output destinations.
- Use the [review tools](https://github.com/NVIDIA/Video-Producer-Agent/blob/984e526d5f6b5dd400b1482b80a08c78c5d7d693/review-tools/README.md) to capture diagnostics for a failed connection or workflow.

## Troubleshooting

| Symptom | Possible cause | Check and recovery |
| --- | --- | --- |
| Repository or sample link returns 404 or access denied | Repository or file permission is missing | Confirm authorized access to the selected branch and both sample files. Do not substitute the older main workflow. Record access as a blocker if unavailable. |
| Required Resolve ARM64 installer is unavailable | The required release is not available from the approved download route | Confirm Studio 21.1 or later for Windows ARM64 with the content owner. Do not substitute an x64 installer and claim the same coverage. |
| Setup skill is missing | Registration used another profile, checkout, or an older session | Confirm registration completed from public-repo-cleanup in the active Hermes home. Open a new session; restart Hermes if necessary. Registration alone does not create the Video Producer profile. |
| V profile button is missing | Installation has not completed or Desktop has not refreshed | Check the existing install process and its report before retrying. After successful profile creation, quit and reopen Hermes and start a new session. |
| Installation reports success but no editing tools are available | Wrong profile, missing connection, or stale session | Select Video Producer, open a new session, and inspect data/setup/agent-connection.json. Verify the live tool catalog and where_is_it before attempting edits. |
| Resolve connection fails | No saved project is open, or external scripting is disabled | Open the saved Video Producer Test project and set Preferences > System > General > External scripting to Local. Repeat the project-name bridge check from Instructions. |
| Hermes remains on loading or reports Provider temporarily unavailable | Ollama is stopped or cannot load Devstral, often because memory is occupied | Stop repeated requests with Esc, verify Ollama is running, and follow the model/memory checks below. Installed-state checks do not establish working inference. |
| Preparation stalls or a search returns unexpectedly few results | Incomplete preparation, wrong source selection, or a model failure | Check the existing preparation job and selected clip/bin. Inspect errors before retrying. Keep Hermes Desktop open during preparation; do not start duplicate jobs or change shared Ollama parallelism. |
| Search matches are unrelated | Search did not identify the expected content | Inspect actual timeline segments and confirm the source clip/bin. Use the diagnostic prompt in Instructions and review reported errors before changing the edit. |
| Export is incomplete or interrupted | Render or packaging failed, or jobs are still running | Inspect Resolve's render queue and existing package before retrying. Report finished, running, and failed versions separately; avoid duplicate exports. |
| Dependency setup fails | Download, architecture, or runtime prerequisite mismatch | Inspect the failed command and installed-state report. Resume the existing setup after correcting the reported prerequisite; do not install an x64 fallback. |

## Check local model availability and memory

Run in PowerShell with Ollama running:

```powershell
ollama ps
ollama run devstral-small-2:hermes-static "say hi"
```

A response establishes that Ollama can serve the model. An error such as `cudaMalloc failed: out of memory` identifies an inference failure, even if setup reported success.

From the Video Producer checkout, collect diagnostics:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\review-tools\Check-VideoProducer.ps1 -Json check.json
```

The source guide reports approximately 24 GB for loaded Devstral, including its context. Other models and Resolve compete for memory. Hermes's own local-model server is separate from Ollama and does not appear in `ollama ps`. Keep the default Hermes profile on a cloud model, save active work, close unused local-model applications normally, and confirm memory is available before retrying. Reopen the saved Resolve project before checking its connection.

Do not delete models or force-stop shared applications as a generic fix. Capture the actual error and consult the [installation troubleshooting guidance](https://github.com/NVIDIA/Video-Producer-Agent/blob/984e526d5f6b5dd400b1482b80a08c78c5d7d693/docs/reviewer-installation.md#hermes-sits-on-loading-or-provider-temporarily-unavailable) if the cause remains unresolved.
