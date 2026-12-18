# Build a twin-tower RFP proposal on DGX Station

**Intermediate · Windows 11 ARM64 · NVIDIA GB300**

Start here on a Windows desktop with **no demo software installed**. Download the kit, install the applications and models, configure Hermes with the NVIDIA OpenShell plugin, and issue a proposal from the supplied architectural brief. For your first installation, open **Station Quick Start** and begin at **Step 1**.

[Overview](#overview) · [Station Quick Start](#station-quick-start) · [RFP to Proposal Workflow](#rfp-to-proposal-workflow) · [Troubleshooting](#troubleshooting)

## Overview

### Basic idea

Build the UB-03 concept for two residential towers of 56 and 43 storeys above a common podium. The public kit includes the RFP, cleared design dimensions, two ComfyUI recipes and generators for the BIM and editable Blender scene. Your Station creates the buildings, drawings and exterior images during the workflow. Installation, inference and rendering run under Windows.

### What you'll accomplish

- Extract the architectural requirements with Hermes Agent, OpenShell and a locally served vision-language model.
- Watch Calc populate a three-sheet workbook, then see FreeCAD form 98 storeys, including two basements, with slabs, cores, 320 apartment allocations and the envelope.
- Export IFC4 and native FreeCAD files, issue three A2 TechDraw sheets (DW-01 ground floor, DW-02 West elevation and DW-03 tower section), and review the drawing PNGs.
- Render Hero and Southeast in Blender, finish both views in ComfyUI, and open the final HTML and PDF proposal in Edge. The scope is architectural concept design. Structural analysis is outside the RFP.

### Supported hardware and prerequisites

| Platform | Operating system | GPU | Storage and access |
| --- | --- | --- | --- |
| Single GB300 Station | Windows 11 ARM64, 24H2 or newer, with the September 2026 cumulative update or later and working MXC support | NVIDIA GB300 visible to the Windows driver. The earlier Station run used driver 621.24. | Allow about 150 GiB free on the Windows user volume for roughly 82 GiB of downloads, extracted applications, the model cache and run outputs. An internet connection and permission to install Windows software are required. |

The storage allowance is an estimate. First-install time depends on bandwidth, GPU driver updates and Windows restarts. Both visual profiles have issued a proposal on a GB300 Station with the applications installed. A first installation on another clean Station still needs independent verification.

## Station Quick Start

### Step 1. Prepare Windows and download the kit

1. Sign in on the Station. Open **Settings → Windows Update**, install available updates and restart if requested. Install the Windows ARM64 display/compute driver supplied for your GB300 Station by its manufacturer. Open **Start → Windows PowerShell** in your own Windows session.
2. Run the checks below. The first should report **ARM64-based PC**, the second should list **NVIDIA GB300** and a driver version, and the third should print a WinGet version. If WinGet is missing, install **App Installer**, then reopen PowerShell. [Microsoft App Installer](https://apps.microsoft.com/detail/9NBLGGH4NNS1) · [NVIDIA driver downloads](https://www.nvidia.com/en-us/drivers/)
3. Download **diyara-station-public-kit.zip** and its **.sha256** file to **Downloads**. This is the complete kit for the steps below. [Download the Station kit](https://github.com/cbnv3d/AEC-Agentic-GB300-Station/releases/download/station-review-2026-12-12.15/diyara-station-public-kit.zip) · [Download its SHA-256 checksum](https://github.com/cbnv3d/AEC-Agentic-GB300-Station/releases/download/station-review-2026-12-12.15/diyara-station-public-kit.zip.sha256)

```powershell
(Get-CimInstance Win32_ComputerSystem).SystemType
nvidia-smi.exe --query-gpu=name,driver_version --format=csv,noheader
winget.exe --version
```

Verify the download and extract it to a permanent local folder. The following commands assume the default Downloads folder. If your browser saved the files elsewhere, set `$zip` to that local file.

```powershell
$zip = Join-Path $env:USERPROFILE 'Downloads\diyara-station-public-kit.zip'
$expected = ((Get-Content -LiteralPath "$zip.sha256" -Raw).Trim() -split '\s+')[0]
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) { throw 'Kit checksum mismatch' }
Unblock-File -LiteralPath $zip
$installRoot = Join-Path $env:LOCALAPPDATA 'AEC-Playbook'
Expand-Archive -LiteralPath $zip -DestinationPath $installRoot
Set-Location (Join-Path $installRoot 'diyara-two-view')
.\Install-Station.ps1 -Stage Plan
```

**Expected result.** PowerShell lists the download filenames and publisher URLs. Plan makes no installations. If Windows blocks local scripts, run `Set-ExecutionPolicy -Scope Process RemoteSigned` in this PowerShell, subject to your organization's policy, and repeat Plan.

### Step 2. Install the desktop software

Run the Desktop stage from the extracted folder. It installs 7-Zip and Git as needed, downloads the FreeCAD and Blender ARM64 portable builds, installs Calc, and runs the pinned Hermes Windows installer. Approve Windows installer prompts. You can use the publisher links in the download table below to download the same files yourself. To reuse a manual download, save the listed filename in `%LOCALAPPDATA%\AecLite\cache`. The installer checks its SHA-256.

```powershell
.\Install-Station.ps1 -Stage Desktop
```

When it finishes, open a **new Windows PowerShell** to load the updated PATH. Return to the kit and verify the CLI version.

```powershell
Set-Location (Join-Path $env:LOCALAPPDATA 'AEC-Playbook\diyara-two-view')
hermes --version
```

**Expected result.** The installer verifies the v1.0.2 commit locally. Hermes displays **v1.0.2**. Its optional online update check can report a GitHub rate limit after printing the installed version. The Desktop stage prints the paths to FreeCAD and Blender. If you already use a different Hermes version, review the upstream release, save your profile and sessions, and rerun the Desktop stage with -UpgradeHermes to install the linked release. Check the resulting version before continuing. [Hermes v1.0.2 release](https://github.com/NousResearch/hermes-agent/releases/tag/v1.0.2) · [Native Windows installation](https://github.com/NousResearch/hermes-agent/blob/v1.0.2/website/docs/user-guide/windows-native.md)

### Step 3. Install the services, models and connectors

Open the portable **FreeCAD.exe** printed in Step 2 once. In **View → Panels → Python Console**, enter the following line. Make a note of the full path it prints, including the final `Mod` directory. Close FreeCAD.

```python
import FreeCAD, os; print(os.path.join(FreeCAD.getUserAppDataDir(), "Mod"))
```

In PowerShell, run the Services stage. At its prompt paste that path. The installer downloads the two Qwen files used by Hermes, llama.cpp and its matching CUDA runtime, ComfyUI with its own Python and PyTorch, the smoke-test checkpoint and the four production image weights. It also configures the Python MCP bridge, installs the FreeCAD workbench in the correct profile and installs or updates Photos and Edge. The ComfyUI MCP adapter ships with the kit. Blender uses the supplied Blender Python scripts. No extra Blender add-on is required.

```powershell
$mod = Read-Host 'Paste the FreeCAD Mod directory'
.\Install-Station.ps1 -Stage Services -FreeCADModDirectory $mod
```

Reopen FreeCAD. Choose **Macro → Macros → Execute** and select `support\Repair-FreeCADShapely.FCMacro` from the kit, or open the macro directly using **File → Open** and execute it. It installs the matching ARM64 wheel if necessary, creates a wall and reopens its IFC. Run `support\Check-WallDrawing.FCMacro` to create a dimensioned PDF. In the workbench selector choose **MCP Addon**, then choose **FreeCAD MCP → Start RPC Server**. The report should show `127.0.0.1:9875`. Turn off **View → Panels → Python Console** when finished.

**Expected result.** The IFC test reports a 2.400 m³ wall. The drawing measures 4,000 × 3,000 mm. Each completed production model is verified in its ComfyUI directory. Setup reuses an installed FreeCAD connector when its source checksum matches, including while the connector is running.

### Step 4. Configure the profile and prepare the images

```powershell
.\Install-Station.ps1 -Stage Profile
```

This creates the `aec-lite` Hermes profile, sets `aec-qwen` at `http://127.0.0.1:8080/v1` with a 65,536-token context, registers the FreeCAD and ComfyUI MCP servers and installs the presenter. It also fetches the CC0 sunset panorama. Health opens an empty Blender viewport and a ComfyUI graph waiting for Blender. The workflow generates the editable scene from the installed design data and renders both final images in the new run. If you supplied your own portable locations, pass `-FreeCADExe` and `-BlenderExe` with the full paths at both Desktop and Profile.

**Using the original studio compositions.** Teams with authorized access to the original UB-03 input pack can extract it locally and rerun the Profile step with `-OriginalVisualInputs` followed by the folder containing its `inputs.json`. Keep any portable application paths from the initial Profile command. Health verifies the pack and reports **Original Blender scene and Hero / Southeast ComfyUI compositions verified**. The studio graphs run one 40-step Hero edit and three 40-step Southeast edits. The included redistributable edition uses the two city plates and recipes shipped with this kit.

**Expected result.** The presenter is registered. Blender starts empty during Health. The workflow saves `presentation.blend` in the run directory after rendering both views. The two API graphs are in `inputs\visual\hero_qwen` and `inputs\visual\ext_se_qwen`.

### Step 5. Enable OpenShell for Hermes and verify it is running

Close Hermes Desktop if it is displaying the same profile. Run this in the same Windows account.

```powershell
.\Install-Station.ps1 -Stage OpenShell
.\Install-Station.ps1 -Stage CheckOpenShell
```

OpenShell installs its Windows ARM64 MXC runtime, probes the OS and enables the sandbox for this profile. The installer invokes the upstream commands below. They can also be run individually to diagnose a failed step.

```powershell
hermes -p aec-lite plugins install NousResearch/hermes-nvidia/openshell --ref 95c41a1f61527908da7b767be7229d8a54952d28 --enable
hermes -p aec-lite sandbox runtime install
hermes -p aec-lite sandbox check
hermes -p aec-lite sandbox on
hermes -p aec-lite sandbox status
```

**Expected result.** Status reports `profile: aec-lite`, `sandboxed: true` and `state: running`. Only then does the presenter print **Hermes with OpenShell is running (aec-lite).** Hermes handles the RFP reasoning in that profile. The Windows presenter controls the visible desktop applications. The plugin is beta. [OpenShell plugin and supported platforms](https://github.com/NousResearch/hermes-nvidia/tree/95c41a1f61527908da7b767be7229d8a54952d28/openshell) · [Windows MXC setup](https://github.com/NousResearch/hermes-nvidia/blob/95c41a1f61527908da7b767be7229d8a54952d28/openshell/docs/setup-windows.md)

### Publisher downloads and file locations

The installer reads these exact URLs and SHA-256 values from [the download manifest](assets/station-downloads.json). The desktop packages for FreeCAD, Blender and Calc are ARM64. The pinned ComfyUI portable package, bridge Python and CUDA llama.cpp binaries are Windows x64 applications used on the ARM64 host. The NVIDIA driver must expose the GB300 to them.

| Component | Download from the publisher | Installation or destination |
| --- | --- | --- |
| FreeCAD 26.3 portable with BIM and TechDraw | [FreeCAD_26.3-Windows-arm64-experimental.7z](https://github.com/FreeCAD/FreeCAD/releases/download/26.3/FreeCAD_26.3-Windows-arm64-experimental.7z) | Portable application, extract the entire archive |
| Blender 5.3.1 portable | [blender-5.3.1-windows-arm64.zip](https://download.blender.org/release/Blender5.3/blender-5.3.1-windows-arm64.zip) | Portable application, extract the entire archive |
| LibreOffice 26.8.3 with Calc | [LibreOffice_26.8.3_Win_aarch64.msi](https://download.documentfoundation.org/libreoffice/stable/26.8.3/win/aarch64/LibreOffice_26.8.3_Win_aarch64.msi) | Run the MSI, choose Typical installation |
| Hermes Agent v1.0.2 Windows installer | [hermes-install-v1.0.2.ps1](https://raw.githubusercontent.com/NousResearch/hermes-agent/v1.0.2/scripts/install.ps1) | Run the installer at release commit 750c82d8c6ea29fe0d431cd71d4baef86692eb64 |
| OpenShell plugin 0.1.1 | [Nous Research plugin](https://github.com/NousResearch/hermes-nvidia/tree/95c41a1f61527908da7b767be7229d8a54952d28/openshell) | OpenShell stage, scoped to the aec-lite profile |
| OpenShell runtime and Microsoft MXC | [Windows runtime instructions](https://github.com/NousResearch/hermes-nvidia/blob/95c41a1f61527908da7b767be7229d8a54952d28/openshell/docs/setup-windows.md) | sandbox runtime install selects the correct Windows architecture |
| Git for Windows | [Windows ARM64 installer](https://git-scm.com/downloads/win) | Desktop stage, required by the Hermes installer |
| 7-Zip | [Windows ARM64 installer](https://www.7-zip.org/download.html) | Desktop stage, archive extraction |
| Microsoft Edge | [Edge for Windows](https://www.microsoft.com/edge/download) | Services stage or update through Edge → Help and feedback → About |
| Microsoft Photos | [Microsoft Store](https://apps.microsoft.com/detail/9WZDNCRFJBH4) | Services stage or install through Store |
| Microsoft VC++ runtime if prompted | [Microsoft redistributables](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist) | Install the supported runtime for the architecture named by the failing application |
| MCP Python SDK 1.30.0 | [PyPI release](https://pypi.org/project/mcp/1.30.0/) | Installed with the FreeCAD connector in the bridge environment |
| Presenter Python packages | [prompt-toolkit 3.0.52](https://pypi.org/project/prompt-toolkit/3.0.52/) | Services also installs [websocket-client 1.9.0](https://pypi.org/project/websocket-client/1.9.0/) and [PyYAML 6.0.3](https://pypi.org/project/PyYAML/6.0.3/) |
| Hermes local reasoning / vision | [Qwen3.8-27B-Q8_0.gguf](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4ca720788d1e01f1bff70c033e0d0028fd02e502/Qwen3.8-27B-Q8_0.gguf) | Verified model cache for llama-server |
| Hermes local reasoning / vision | [mmproj-F16.gguf](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/4ca720788d1e01f1bff70c033e0d0028fd02e502/mmproj-F16.gguf) | Verified model cache for llama-server |
| ComfyUI health-test checkpoint | [v1-5-pruned-emaonly-fp16.safetensors](https://huggingface.co/Comfy-Org/stable-diffusion-v1-5-archive/resolve/9cfd069101959ca3828bf9c04a4419870832b74f/v1-5-pruned-emaonly-fp16.safetensors) | Extra checkpoint path configured by the kit |
| FreeCAD MCP server and workbench | [freecad-mcp.zip](https://github.com/neka-nat/freecad-mcp/archive/5dbfe2c80b53c3102bff0723951676e16edf2d84.zip) | Python server in bridge-py313 and FreeCADMCP in the active FreeCAD Mod folder |
| Bridge Python 3.13.15 x64 | [python-3.13.15-amd64.exe](https://www.python.org/ftp/python/3.13.15/python-3.13.15-amd64.exe) | Separate user-local x64 bridge interpreter |
| ComfyUI v0.35.0 | [ComfyUI_windows_portable_nvidia.7z](https://github.com/Comfy-Org/ComfyUI/releases/download/v0.35.0/ComfyUI_windows_portable_nvidia.7z) | Extract the portable distribution including its embedded Python |
| llama.cpp b13132 / CUDA 13.5 | [cudart-llama-bin-win-cuda-13.5-x64.zip](https://github.com/ggml-org/llama.cpp/releases/download/b13132/cudart-llama-bin-win-cuda-13.5-x64.zip) | Unpack the matching server and CUDA libraries |
| llama.cpp b13132 / CUDA 13.5 | [llama-b13132-bin-win-cuda-13.5-x64.zip](https://github.com/ggml-org/llama.cpp/releases/download/b13132/llama-b13132-bin-win-cuda-13.5-x64.zip) | Unpack the matching server and CUDA libraries |
| Shapely 2.2.0 for FreeCAD CPython 3.14 | [shapely-2.2.0-cp314-cp314-win_arm64.whl](https://files.pythonhosted.org/packages/53/12/3b4977cec6bbaee5d4538d8fbd8ffc75bf764fe3519aafb09d5eefb41daa/shapely-2.2.0-cp314-cp314-win_arm64.whl) | Installed by the FreeCAD repair macro |
| CC0 exterior lighting | [sunset_jhbcentral_4k.hdr](https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/4k/sunset_jhbcentral_4k.hdr) | Profile stage, embedded in the generated Blender scene |
| Production ComfyUI weight | [qwen_image_depth_diffsynth_controlnet.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image-DiffSynth-ControlNets/resolve/8071b02aac9b4e16c3c1927afacbaef70574e1b4/split_files/model_patches/qwen_image_depth_diffsynth_controlnet.safetensors) | ComfyUI/models/model_patches/ |
| Production ComfyUI weight | [qwen_image_edit_2511_bf16.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image-Edit_ComfyUI/resolve/7d41107b653d3039be20972fb82398b01b3213eb/split_files/diffusion_models/qwen_image_edit_2511_bf16.safetensors) | ComfyUI/models/diffusion_models/ |
| Production ComfyUI weight | [qwen_2.5_vl_7b_fp8_scaled.safetensors](https://huggingface.co/Comfy-Org/HunyuanVideo_1.5_repackaged/resolve/144e6ea259230936cdc6f140b3fe69c8529b5c47/split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors) | ComfyUI/models/text_encoders/ |
| Production ComfyUI weight | [qwen_image_vae.safetensors](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/resolve/7beb7b647f04469fbe64ba8adc2bb0d7e5e9f73f/split_files/vae/qwen_image_vae.safetensors) | ComfyUI/models/vae/ |

## RFP to Proposal Workflow

### Run the presentation

On a fresh installation, begin at step 1. If you have already run the demo and want to clear the previous session, save your work, choose **Start → Power → Restart**, then sign back into Windows. Open PowerShell and continue with step 1.

1. After installation, open Windows PowerShell in your signed-in desktop session and run this command from any folder. It starts the Hermes presenter and checks that OpenShell is running for your account.

   ```powershell
   & "$env:LOCALAPPDATA\AEC-Playbook\diyara-two-view\Start-Station.ps1"
   ```

2. At `aec-present ›`, enter **Initiate Health**. Watch for the RFP and Hero workflow tabs in Edge, an untitled Calc workbook with one empty sheet, a blank FreeCAD document, an empty Blender viewport and the schematic in Photos. Health warms both model services on the GB300. The presenter uses the available area on the monitor hosting Hermes, with room for the taskbar and Windows display scaling. Hermes stays at the upper right. The apps get separate tiles where space permits. On smaller screens, some windows overlap and the working app comes forward at each stage. Windows can enforce a minimum size for an individual app. Health brings the schematic forward and returns keyboard focus to Hermes where Windows permits. You can move or resize the windows during Health. The RFP, ComfyUI and proposal open in the same Edge window.
   **During the live run**  Arrange the windows during Health. After entering the workflow command, leave the demo apps untouched, especially FreeCAD while TechDraw generates sheets. Watch progress in Hermes. If a sheet stays on screen, check the last status message before clicking, closing, or restarting FreeCAD.

3. At the green **Study the schematic** prompt, enter **run AEC RFP workflow**. Calc fills the three RFP tabs and FreeCAD builds the BIM and drawings. Blender builds the scene and renders the Hero and Southeast cameras. Blender writes a tower beauty with a transparent background, a white building mask and a camera-depth pass for each view. ComfyUI supplies the city plate, adds the photographic finish and issues an 896 × 1,120 PNG for each view. If the ComfyUI canvas times out, Hermes retries the display and can continue rendering after verifying the graph inputs. Both fresh PNGs must pass their checks before the proposal opens in a third Edge tab.
4. Find `proposal.html`, `proposal.pdf`, `RFP.pdf`, `floor-register.ods`, `bim_live_01`, `drawings_live_01` and the two final PNGs under the run directory printed by Hermes. After a successful run, enter **clean slate**, wait for **Ready for another run**, and enter **run AEC RFP workflow** to repeat.

### Start with all demo apps closed

Use this optional check after installation to repeat the first-use experience from an idle Station. A cold rehearsal on an installed Windows ARM64 GB300 issued the studio-profile proposal. A clean installation on a separate Station remains to be verified.

1. If the presenter is open, enter `exit` at `aec-present ›`. Save your work and close the visible Calc, FreeCAD, Blender, Edge and Photos windows. Keep your signed-in Windows PowerShell open.
2. Run the command below. It checks for open apps and identifies the kit’s local model services. If Windows gives an ambiguous TCP result for a reachable service, the launcher opens a fresh loopback connection to verify the owning process. It checks the Qwen model identity and active requests, or the ComfyUI queue, and asks for confirmation when it can verify the service is idle. If the launcher reports a blocker, let active jobs finish, then close the named app or service and retry.

   ```powershell
   & "$env:LOCALAPPDATA\AEC-Playbook\diyara-two-view\Start-Station.ps1" -ColdStart
   ```

3. For a tracked demo process whose configured API port refuses connections, the launcher checks two Windows network snapshots for other clients. If the offline checks pass, it lists each process name and PID. Its queue cannot be checked while the API is offline.

   Whenever the launcher asks for confirmation, review every listed process. Type `STOP` only at the launcher’s confirmation prompt and only when work has finished for every PID shown. Press Enter to decline and leave them running. If you see the normal `PS C:\…>` prompt, the launcher has exited. To clear the session manually instead, save your work, restart Windows, sign in, and follow **Run the presentation**. An active client, a busy or unreadable live ComfyUI queue, or an unexpected service port owner still blocks launch.

4. When `aec-present ›` appears, enter `Initiate Health`. Wait for the green **Study the schematic** prompt, then enter `run AEC RFP workflow`.

For an automated rehearsal, use this PowerShell command in step 2. Once you have completed the cold checks, Hermes runs both presentation commands automatically.

```powershell
& "$env:LOCALAPPDATA\AEC-Playbook\diyara-two-view\Start-Station.ps1" -ColdRehearse
```

The cold-start check writes its receipt to the path printed in PowerShell under `%LOCALAPPDATA%\AEC-Playbook\cold-starts`. When Health starts, Hermes copies the receipt to `cold-start.json` in its run directory. Use `timings.jsonl` for Health and workflow durations and `status.json` for the final issue status.

### Verify the issue

To test the RFP turn on its own, run the following command in Windows PowerShell. It uses the installed Hermes profile and verifies the seven UB-03 requirements before printing PASS. The command writes its result in the diagnostics folder it prints.

```powershell
& "$env:LOCALAPPDATA\AEC-Playbook\diyara-two-view\Start-Station.ps1" -CheckRfp
```


Open the RFP and proposal PDFs. Confirm the three Calc tabs total 320 homes and 519,000 ft² across both basements and the above-ground program. Check the three A2 drawing PDFs (DW-01 through DW-03) and both 896 × 1,120 exterior PNGs. The run’s `openshell-status.json` records the sandbox profile and state used at RFP extraction. The `status.json` file records proposal issue only after the workflow finishes.

## Troubleshooting

| Symptom | Action |
| --- | --- |
| A download stops or a model checksum fails | Retry the same stage after an interrupted transfer. For a reported checksum mismatch, inspect the named partial or cached file and download the pinned version again. Keep completed weights. |
| WinGet or Photos is missing | Install App Installer from Microsoft Store. Open the Photos listing, select Install or Update, open Photos once, then retry Services. |
| The FreeCAD MCP workbench is absent | Verify the exact version-specific Mod directory from Step 3, repeat Services with that path, restart FreeCAD and select MCP Addon. |
| OpenShell check fails | Read its reported Windows update, MXC probe or provider error. Run Windows Update if requested, restart, then repeat the check and activation. Use the local model configuration from Step 4. |
| Hermes reports the profile runs elsewhere | Use Start-Station.ps1 for the attended workflow. It sends the RFP to the selected sandbox and uses the Windows desktop for CAD and rendering. |
| Models are present but Health reports a missing dependency | Check the four image file locations below ComfyUI/models and confirm that the active ComfyUI is the one installed by this kit. Read the run's service logs. |
| There is already an edited CAD or Blender document | Save the document before closing its window. Retry Health. Clean slate preserves completed proposal files. |

### The RFP disconnects while Hermes is reading it

Keep the presenter and demo apps open. Check the diagnostic for the failed RFP turn. If authentication reports that the token was issued in the future, check the Station’s date and time in Windows Settings and use **Sync now** if the clock is incorrect.

1. Open a second Windows PowerShell window in the same signed-in account. Close Hermes Desktop if it is displaying `aec-lite`. Run `hermes -p aec-lite sandbox off`. If it lists profile changes, inspect `hermes -p aec-lite sandbox handback`. Use `hermes -p aec-lite sandbox off --keep` only if you recognize those changes and want to keep them on the host.
2. After the profile reports `off`, run `hermes -p aec-lite sandbox on`, then `hermes -p aec-lite sandbox status`. Wait until the profile reports `running` and `sandboxed` is true.
3. Return to the original `aec-present ›` prompt and enter `run AEC RFP workflow` again. If authentication still fails, keep the diagnostic from this attempt for review.

To stop the OpenShell profile after a presentation, enter `exit` in the presenter, then run `hermes -p aec-lite sandbox off`. Review any changes Hermes offers at switch-off. To resume, use `hermes -p aec-lite sandbox on` and CheckOpenShell before restarting the presenter.

[OpenShell command reference](https://github.com/NousResearch/hermes-nvidia/blob/95c41a1f61527908da7b767be7229d8a54952d28/openshell/docs/cli.md) · [ComfyUI image model documentation](https://docs.comfy.org/tutorials/image/qwen/qwen-image-edit-2511) · [NVIDIA Station playbook format](https://build.nvidia.com/station/comfyui)
