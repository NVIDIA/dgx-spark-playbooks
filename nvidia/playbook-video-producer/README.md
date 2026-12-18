# Set Up An AI Video Production Assistant

> Have local AI help you prepare and deliver videos with DaVinci Resolve

## Table of Contents

- [Guide](#guide)
  - [Check local model availability and memory](#check-local-model-availability-and-memory)

---

## Guide

## Basic idea

Video Producer Agent is a local AI assistant for DaVinci Resolve. In this playbook, you will use a Hermes agent in DaVinci to identify important moments in lengthy footage, assemble editable timelines, and export videos in multiple aspect ratios, all while retaining personal control as you edit in Resolve.

We’ll first use Hermes Desktop’s recommended local **Qwen3.8 27B** model for initial setup in the default profile, before switching to local Devstral through Ollama to execute the workflow in the Video Producer profile. Before you start, make sure you install the official [Hermes Desktop Windows app](https://hermes-agent.nousresearch.com/desktop) by following [Set Up an AI Agent](https://build.nvidia.com/playbooks/start-with-agent). If you do not have your own videos to edit, you can download the sample footage we provide in [Step 6](#step-6-import-the-samples).

**Hardware:** RTX Spark with **128 GB unified memory**, **Windows 11 ARM64**, and a supported NVIDIA driver. Footage preparation runs Resolve alongside the agent, transcription, and vision models; their combined memory demand requires the 128 GB configuration. Allow **806 MB** for the sample download, plus space for extracted footage, local models, preparation caches, and rendered exports.

**Before you start:** You should know basic Resolve project and Media Pool navigation.

**Estimated time:** 1 hour, including initial model/sample downloads and footage preparation. Slower networks or larger footage can take longer.

## Step 1. Install and start Ollama

Install the [Ollama Windows app](https://ollama.com/download/windows) with ARM64 support, version 0.34.3 or later. Run **OllamaSetup.exe**, then make sure the **Ollama icon appears in the Windows system tray** in your task bar near the clock (check **Show hidden icons** if needed). Leave Ollama running while you use Video Producer.

Video Producer setup will download the required editing models and configure Hermes for you.

## Step 2. Prepare Resolve

**In Resolve:** Download and install [DaVinci Resolve Studio 21.1 or later for Windows ARM64](https://www.blackmagicdesign.com/products/davinciresolve), which requires a [Studio license](https://www.blackmagicdesign.com/products/davinciresolve/studio). Extract and run the installer, install the default components, then launch Resolve and activate your license.

If prompted to Optimize DaVinci Neural Engines, select **Optimize.** Then restart the application.

In the top toolbar, click on **DaVinci Resolve > Preferences > System > General > External scripting = Local** and save the setting. This lets Hermes connect to Resolve on your computer.

In Resolve's Project Manager, create a new project named **Video Producer Test**. Press **Ctrl+S** and leave Resolve open.

## Step 3. Add the setup instructions to Hermes

**Before opening Hermes:** Make sure **Git is installed and available on PATH**.

**In Hermes:** In the default/home profile, open the model dropdown located next to the chat bar and click the first option **“Run locally, free, private”** which will pick and install **Qwen3.8 27B** on your system.

![Select “Run locally, free, private” to set up Qwen3.8 27B.](https://assets.ngc.nvidia.com/products/api-catalog/rtx-spark/hermes-local-model-setup.png)

Wait for it to finish downloading and loading, then open a **New chat session**.

We'll use Qwen for setup, then switch to Devstral through Ollama for video editing tasks. Paste this prompt:

```prompt heading=Example+prompt
Use an existing checkout of the playbooks repository if available. Otherwise, clone it into a new folder using:

git clone https://github.com/NVIDIA/dgx-spark-playbooks
Set-Location dgx-spark-playbooks/nvidia/playbook-video-producer/assets

If reusing a checkout, use its nvidia/playbook-video-producer/assets folder as the working directory. Confirm deploy/add-to-hermes.ps1 exists there. Preserve my existing files. Check for an existing Video Producer registration in my active Hermes home before registering these files; do not replace a registration pointing to a different folder without asking me.

Read AGENTS.md, deploy/skills/video-producer-setup/SKILL.md, and docs/reviewer-installation.md. Register the setup instructions by running this command from the Video Producer assets folder:

powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\deploy\add-to-hermes.ps1

Use my active Hermes home and preserve my existing settings. Verify the registered skill matches this assets folder and Hermes can load video-producer-setup. Report the assets folder location and registration result. Do not start installation.
```

Watch Hermes for questions or errors and wait for confirmation that each step succeeded. If setup stalls or fails, ask it to check what finished and whether an installer is still running before retrying. If it cannot resolve the issue locally, you can switch to a cloud model with tool support and ask it to resume the existing setup.

## Step 4. Install Video Producer

Wait for Hermes to confirm that it has added the Video Producer setup instructions and can load the `video-producer-setup` skill.

Then open a **New session** in the same default profile and submit this prompt:

```prompt heading=Example+prompt
/video-producer-setup Set up Video Producer on this machine.
```

If Hermes cannot find the setup skill, try restarting the app and opening a new session in the default profile.

Hermes will check prerequisites and guide any missing installations. It then installs Video Producer's dependencies and local editing models. The installer reuses Hermes Desktop’s native ARM64 Python runtime and creates an isolated video environment. The source walkthrough estimates 10–20 minutes for first-install downloads. Keep Hermes open until installation finishes.

If setup pauses for an installation or an error, complete the requested action, then submit this prompt:

```prompt heading=Example+prompt
/video-producer-setup Continue setting up Video Producer. Check the existing installation and any running installer before resuming.
```

**Check:** Hermes reports successful installation and creation of the **Video Producer** profile.

## Step 5. Switch profiles and check the connection

Use the **Video Producer** profile for the rest of this walkthrough. It uses local **Devstral** (`devstral-small-2:hermes-static`) through Ollama and includes the skills and tools for editing in Resolve.

Qwen may remain loaded after you switch profiles. If Devstral cannot load, follow [Check local model availability and memory](#check-local-model-availability-and-memory) to check and free memory held by the setup model before retrying.

Click the **V profile button at the bottom of the left sidebar**, then open a **New session**. If the button is missing after successful installation, quit and reopen Hermes.

![The V button switches to the Video Producer profile in Hermes.](https://assets.ngc.nvidia.com/products/api-catalog/rtx-spark/hermes-video-producer-profile.png)

Paste this into Hermes (and make sure your **Video Producer Test** project is still open in Resolve):

```prompt heading=Example+prompt
Verify the Video Producer installation without reinstalling. Check the installed-state and agent-connection reports, confirm the MCP tools and profile skills are available, then call where_is_it and report the actual result. With a saved Resolve project open, run ./.venv/Scripts/python.exe resolve_bridge/mcp_client.py from the Video Producer assets folder and report the current project name separately.
```

**Check:** Hermes confirms that Video Producer is ready and identifies **Video Producer Test** as the project that’s currently open in Resolve. This means that Hermes can connect to Resolve and read your project. You can continue to Step 6.

If Hermes reports an error or cannot identify the open project, keep **Video Producer Test** open in Resolve and submit the troubleshooting prompt below.

```prompt heading=Example+prompt
Diagnose the failed Video Producer connection check. Explain the error and guide me through the specific correction before checking again.
```

If Hermes stays on loading or reports **Provider temporarily unavailable**, follow [Check local model availability and memory](#check-local-model-availability-and-memory) before retrying.

## Step 6. Import the samples

Open **SFArchive.zip** using the repository link below and select **Download raw file**. Save it to your **Videos** folder or another location you can find easily, then extract it before importing.

If you already have the full archive at `nvidia/playbook-video-producer/assets/SFArchive.zip` in your local checkout, you can extract that copy instead.

| Download | Size |
| --- | --- |
| [SFArchive.zip](https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/playbook-video-producer/assets/SFArchive.zip) | 806 MB |

**In Resolve:** Create a Media Pool bin named **Demo Footage**. Import **all videos from the extracted archive** into it. Then click inside the bin's clip list and select all the videos so Hermes can prepare the entire sample set.

## Step 7. Make the footage searchable

**In Hermes:** Submit this prompt:

```prompt heading=Example+prompt
Prep all these selected videos.
```

“Preparation” is a process where we analyze and annotate footage, making it easier for the agent to search through the content. Keep Hermes and Resolve open while it runs. To check progress, send:

```prompt heading=Example+prompt
Show prep status.
```

**Check:** All sample videos have completed preparation before continuing.

If progress appears stuck or clips fail, submit this prompt to Hermes:

```prompt heading=Example+prompt
Check the current preparation job and report its progress or errors. If it is still running, monitor that job instead of starting another. Check for model or memory errors and explain any blocker. Keep the shared Ollama server running; do not restart it or increase its parallelism.
```

## Step 8. Search for the Golden Gate Bridge

**In Hermes:** After preparation finishes, open **New session** in Video Producer. Keep using this session through export.

**In Resolve:** Keep the prepared **Demo Footage** bin open in the Media Pool.

**In Hermes:** Submit this prompt:

```prompt heading=Example+prompt
Search the whole bin for the golden gate bridge.
```

**Check in Resolve:** Open the new timeline Hermes reports and play the results. Confirm the clips show the bridge and retain their original framing. Resolve any reported skipped or unprepared videos before treating the search as complete.

If you get no matches or unrelated footage, send:

```prompt heading=Example+prompt
The Golden Gate Bridge search returned no matches or unrelated footage. Check which bin was searched, whether all its videos have completed preparation, and any reported skipped videos or search errors. Explain what you find before retrying or changing the timeline.
```

## Step 9. Create five versions of the bridge timeline

**In Resolve:** Make the Golden Gate Bridge search timeline Hermes reported in Step 8 the active timeline.

**In Hermes:** Submit this prompt:

```prompt heading=Example+prompt
Fast reframe this to all ratios.
```

**Check in Resolve:** Five new timelines appear: **9:16, 1:1, 16:9, 4:3, and 21:9**. Use the timeline names Hermes reports. Fast reframing tracks the assembled timeline as a whole. Review each version across cuts to check that the bridge stays in frame.

## Step 10. Save and review the media package

**In Hermes:** Continue in the same session and submit this prompt:

```prompt heading=Example+prompt
Save the media package.
```

Keep Resolve and Hermes open until rendering and packaging finish. Hermes reports the package location and opens it in File Explorer. If you cannot find the folder, send:

```prompt heading=Example+prompt
Where did you save it?
```

**Check:** The package contains five rendered versions of the bridge timeline, one per ratio. Play the videos, or use the folder's **index.html** to browse them, and check audio and framing. Each video contains the assembled Golden Gate Bridge edit, which remains editable in Resolve.

If export is interrupted or reports a failure, send:

```prompt heading=Example+prompt
Check the existing export jobs and media package. Report which versions finished, which are still running, and which failed. Inspect Resolve's render queue before retrying so we do not start duplicate exports.
```

Save the Resolve project with **Ctrl+S**. To return later, open Ollama and leave it running, reopen Resolve and Hermes, select Video Producer, and use your saved project.

## Cleanup

Save the Resolve project with **Ctrl+S** and wait for active preparation or export jobs to finish. Close the applications normally when finished. Keep the shared Ollama server available if another application uses it.

For optional removal, first inspect the plan from the Video Producer assets folder in PowerShell:

```powershell
.\review-tools\Remove-VideoProducer.ps1 -Repo . -Scope Unregister
```

This displays the unregistration plan without applying it. Read the removal guidance in `docs/reviewer-installation.md` before choosing a scope or applying it. Unregistering is intended to preserve footage, exports, models, and the installed environment.

## Optional next steps

You can ask Hermes to help build tools for your own editing tasks, just like the tools we've used in this playbook. A tool gives the agent a reusable action, such as reading clip information or exporting a video. We can have the agent interact with Resolve's MCP to carry out actions that you would otherwise do manually.

Instructions in a skill explain when and how to use it. You can start by describing one small task to your agent: describe what actions the tool should perform, the output it should produce, and how you will check the result.

We used a Devstral model in this playbook for calling tools and working with the Resolve MCP connection.  Creating the tools themselves is a different task and may benefit from using another model.

Before trying the prompt below, switch the session to **Qwen3.8 27B** as the local option. A stronger cloud-hosted model is optional for complex tool development. Increase the reasoning setting or the intelligence of the model if you need help with more complex logic.

For example, to build on the media package you saved in [Step 10](#step-10-save-and-review-the-media-package), start by asking Hermes to create a tool that sorts exported videos into folders by aspect ratio:

```prompt heading=Example+prompt
Help me build a reusable tool to organize my exported videos. Use the media package we just saved as the first example.

Create an Organized Exports folder beside the package, with subfolders for 9x16, 1x1, 16x9, 4x3, and 21x9. Copy each rendered video into the matching folder based on its dimensions. Put anything you cannot classify into a Needs Review folder and explain why. Leave the original package intact so its index.html still works.

Build the tool and add instructions so I can ask you to use it on future exports. Test it on this package, check that all five rendered versions were copied into the correct folders, and show me the results and how to run it again. Ask me any clarifying questions as needed.
```

You can open the organized folders and play the copied videos to check the results. Once the basic tool works, ask Hermes to extend it with your own naming rules or delivery folders.

Once the tool is built and tested, switch back to Devstral to use it and check the results. This keeps routine execution small, with the option for cloud or larger models available when you choose to use them for development.

## Troubleshooting

| Symptom | Possible cause | Check and recovery |
| --- | --- | --- |
| Sample download is unavailable or the downloaded file is too small to be the archive | The repository asset is unavailable or a Git LFS pointer was downloaded | Open the SFArchive.zip repository link and select Download raw file to download the full archive. If it remains unavailable, report the asset link to the guide owner. |
| Required Resolve ARM64 installer is unavailable | The required release is not available from the approved download route | Confirm Studio 21.1 or later for Windows ARM64 with the content owner. Do not substitute or use the x64 installer. |
| Setup skill is missing | Registration used another profile, checkout, or an older session | Confirm registration completed from the playbook assets folder in the active Hermes home. Otherwise, try opening a new session or restarting the Hermes Desktop application. |
| V profile button is missing | Installation has not completed or Desktop has not refreshed | Check the existing install process and its report before retrying. After successful profile creation, quit and reopen Hermes and start a new session. |
| Installation reports success but no editing tools are available | Wrong profile, missing connection, or stale session | Select Video Producer, open a new session, and inspect data/setup/agent-connection.json. Verify the live tool catalog and where_is_it before attempting edits. |
| Resolve connection fails | No saved project is open, or external scripting is disabled | Open the saved Video Producer Test project and set Preferences > System > General > External scripting to Local. Repeat the project-name bridge check in [Step 5](#step-5-switch-profiles-and-check-the-connection). |
| Hermes remains on loading or reports Provider temporarily unavailable | Ollama is stopped or cannot load Devstral, often because memory is occupied | Stop repeated requests with Esc, verify Ollama is running, and follow [Check local model availability and memory](#check-local-model-availability-and-memory) below. |
| Preparation stalls or a search returns unexpectedly few results | Incomplete preparation, wrong bin selection, or a model failure | Check the existing preparation job and Demo Footage bin. Keep Hermes Desktop open during the preparation step. Do not start duplicate jobs or change shared Ollama parallelism. |
| Search matches are unrelated | Search did not identify the expected content | Inspect the timeline segments and confirm the Demo Footage bin was searched. Use the diagnostic prompt in [Step 8](#step-8-search-for-the-golden-gate-bridge). |
| Dependency setup fails | Download, architecture, or runtime prerequisite mismatch | Inspect the failed command and installed-state report. Resume the existing setup after correcting the reported prerequisite. Do not install an x64 fallback. |

### Check local model availability and memory

Run in PowerShell with Ollama running:

```powershell
ollama ps
ollama run devstral-small-2:hermes-static "say hi"
```


From the Video Producer assets folder, collect diagnostics:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\review-tools\Check-VideoProducer.ps1 -Repo . -Json data/setup/check.json
```

This playbook uses ~24GB of unified memory for the loaded Devstral model, including its context. Other models and Resolve compete for memory. If you are experiencing performance issues, confirm memory is available before retrying the above tasks.

Hermes’s local Qwen setup model runs in its own `llama-server.exe`, so it will not appear in `ollama ps` and may still hold memory after switching profiles.
