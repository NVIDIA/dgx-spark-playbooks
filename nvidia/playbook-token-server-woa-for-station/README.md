# Set Up a shared Token Server on DGX Station

> A locally accessible model that is shared between users

## Table of Contents

- [Overview](#overview)
  - [Hardware requirements](#hardware-requirements)
  - [Software and access requirements](#software-and-access-requirements)
- [Setup WSL](#setup-wsl)
  - [Step 1. Install Ubuntu on WSL2](#step-1-install-ubuntu-on-wsl2)
  - [Step 2. Install Docker Engine in Ubuntu](#step-2-install-docker-engine-in-ubuntu)
  - [Step 3. Add nvidia-smi to your Bash path](#step-3-add-nvidia-smi-to-your-bash-path)
  - [Step 4. Install NVIDIA Container Toolkit](#step-4-install-nvidia-container-toolkit)
  - [Step 5. Forward Windows port 8008 to WSL2](#step-5-forward-windows-port-8008-to-wsl2)
  - [Step 6. Increase the memory available to WSL](#step-6-increase-the-memory-available-to-wsl)
- [Setup vLLM](#setup-vllm)
  - [Step 1. Check the Hugging Face CLI](#step-1-check-the-hugging-face-cli)
  - [Step 2. Choose a model and download its files](#step-2-choose-a-model-and-download-its-files)
  - [Step 3. Choose a web API key for the vLLM container](#step-3-choose-a-web-api-key-for-the-vllm-container)
  - [Step 4. Launch the vLLM container](#step-4-launch-the-vllm-container)
  - [Step 5. Follow the logs and wait for the model to be ready](#step-5-follow-the-logs-and-wait-for-the-model-to-be-ready)
  - [Step 6. Test the endpoint locally and from another computer](#step-6-test-the-endpoint-locally-and-from-another-computer)
  - [Step 7. Example: Test the local model with OpenCode Desktop](#step-7-example-test-the-local-model-with-opencode-desktop)

---

## Overview

## Basic Idea

[vLLM](https://vllm.ai/) is a high-performance inference engine that lets multiple users access large language models on a shared server. It batches requests from ongoing conversations to improve throughput and use GPU resources efficiently. This playbook shows you how to run a large model on the DGX Station’s GB300 GPU and share it across users and applications.

## What you’ll accomplish

You’ll be able to load a large model under WSL on the Windows on Arm machine and share it between users, serving a local model to different applications.

## Main architecture

We’ll set up a WSL2 Linux environment on the DGX Station and use standard vLLM recipes to serve models on the GB300 GPU. vLLM will run in a container, with the option to add other containers as the workflow grows. It exposes an OpenAI-compatible HTTP endpoint on the WSL server that applications can use to send prompts and receive responses, with a web API token required for access to the shared model. By batching requests from multiple conversations, vLLM improves throughput and lets users share the GPU efficiently.

## Limitations

The vLLM endpoint in this playbook uses HTTP without encryption, so conversations and web API tokens are sent in clear text over the network. A web API token controls access but does not encrypt traffic. Adding security layers is beyond the scope of this playbook, but two possible approaches are:

1. **SSH tunneling with NVIDIA Sync:** Use [NVIDIA Sync](https://docs.nvidia.com/sync/latest/index.html) to connect to the WSL machine over SSH and forward the model port to the client. Configure vLLM to listen only on `127.0.0.1` on the server, keeping the endpoint local to that machine. Applications connect through the forwarded local port, and SSH encrypts communication across the network. This approach requires an SSH server in WSL.
2. **HTTPS with a domain and certificate:** Deploy a reverse proxy in front of vLLM, configure a domain name and a valid SSL/TLS certificate, and expose an HTTPS endpoint to clients. Keep the underlying vLLM endpoint private so clients use the encrypted HTTPS connection. This requires additional proxy, certificate, and access-control configuration.

## What to know before starting

- How to read Docker and Hugging Face CLI commands.
- How to read and edit a Bash launch script.
- How to choose a model recipe and understand model size and precision.
- How to configure docker run and vllm serve arguments.

## Supported hardware platforms

Check the table below to confirm which path this playbook supports for your hardware.

| Hardware platform | OS | Memory | One device |
| --- | --- | --- | :---: |
| **DGX Station** | Windows on Arm | Large HBM + Grace DRAM | ✅ |

## Prerequisites

### Hardware requirements

- A single DGX Station with Windows on Arm.

### Software and access requirements

- Have access to the Windows on Arm machine either through remote desktop or direct physical access and have administrator permissions.
- [Install WSL2 with the default Ubuntu distribution](https://learn.microsoft.com/en-us/windows/wsl/install#install-wsl-command) on the Windows on Arm machine using `wsl --install` in PowerShell as administrator, then restart.

## Time & risk

- **Estimated time:** Allow 30-60 minutes for setting up vLLM container, depending on network speed. Larger models may take time to download and optimize on first startup.
- **Risk level:** Low.
- **Stop or rollback:** You can interrupt setup at any point and manually remove containers or downloaded models.
- **Source last updated:** December 7th 2026.

## Setup WSL

## Setup WSL

Prepare Ubuntu on the DGX Station for remote access and GPU-enabled Docker containers. Run Windows commands in an elevated PowerShell window under the Windows account that owns the WSL distribution. Run Linux commands in Ubuntu as your regular Linux user, using `sudo` where shown.

### Step 1. Install Ubuntu on WSL2

Follow [Microsoft’s WSL installation guide](https://learn.microsoft.com/en-us/windows/wsl/install). On a new setup, run this in PowerShell as administrator, then restart Windows when prompted. Ubuntu is the default distribution.

**Windows PowerShell**

```powershell
wsl --install
```

Open Ubuntu from the Start menu and finish creating your Linux account. **Remember the username and password:** you will use them to sign in to Ubuntu and run commands with `sudo`. The password is separate from your Windows sign-in, and the terminal displays no characters while you type it.

Back in PowerShell, check your distributions. If Ubuntu is missing, run `wsl --install -d Ubuntu`. Use its exact name from the list below if it differs from `Ubuntu`.

**Windows PowerShell**

```powershell
wsl --list --verbose
wsl --set-default Ubuntu
wsl
```

These instructions use systemd to start Docker. In Ubuntu, check that the following prints `systemd`:

**Ubuntu / WSL**

```bash
ps -p 1 -o comm=
```

If it does not, use `sudo nano /etc/wsl.conf` to add the following settings (or update the existing `[boot]` section). Preserve other settings. See [Microsoft’s systemd guide](https://learn.microsoft.com/en-us/windows/wsl/systemd).

**Configuration**

```ini
[boot]
systemd=true
```

Save your work in all WSL sessions, then run `wsl --shutdown` in PowerShell and reopen Ubuntu. Repeat the systemd check before continuing.

### Step 2. Install Docker Engine in Ubuntu

Use [Docker’s Ubuntu repository](https://docs.docker.com/engine/install/ubuntu/#install-using-the-apt-repository) for the native WSL engine. These commands select your distribution’s architecture automatically, including ARM64. They assume a clean Ubuntu install; if Docker packages are already present, follow the linked guide’s conflict-removal instructions first. Use this engine for the playbook rather than Docker Desktop’s WSL integration.

**Ubuntu / WSL**

```bash
bash <<'WSL_DOCKER'
set -euo pipefail
sudo apt-get update
sudo apt-get install -y ca-certificates curl
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg \
    -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc

sudo tee /etc/apt/sources.list.d/docker.sources >/dev/null <<EOF
Types: deb
URIs: https://download.docker.com/linux/ubuntu
Suites: $(. /etc/os-release && echo "${UBUNTU_CODENAME:-$VERSION_CODENAME}")
Components: stable
Architectures: $(dpkg --print-architecture)
Signed-By: /etc/apt/keyrings/docker.asc
EOF

sudo apt-get update
sudo apt-get install -y docker-ce docker-ce-cli containerd.io \
    docker-buildx-plugin docker-compose-plugin
sudo systemctl enable --now docker
sudo groupadd --force docker
sudo usermod -aG docker "$(id -un)"
sudo loginctl enable-linger "$(id -un)"
WSL_DOCKER
```

Run this as your default Ubuntu user so the group change applies to the account that launches containers. The [Docker group](https://docs.docker.com/engine/install/linux-postinstall/) grants root-level control of this Linux environment. **Close and reopen your Ubuntu terminal**, or activate the group in a new shell:

**Ubuntu / WSL**

```bash
newgrp docker
```

In the refreshed shell, confirm that containers run without `sudo`:

**Ubuntu / WSL**

```bash
id -nG
docker run --rm hello-world@sha256:5e22040d441e5fb3aed38368acbe8486b575d7018df38dbdfbc7311fbb2ef3a9
```

### Step 3. Add nvidia-smi to your Bash path

WSL receives its GPU driver from Windows. Make sure the Windows host has the appropriate NVIDIA driver with WSL support; **do not install a Linux NVIDIA GPU driver inside Ubuntu**. Add the WSL tools directory to your user’s `.bashrc`, as described in [NVIDIA’s CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).

**Ubuntu / WSL**

```bash
if ! grep -Fqx 'export PATH="/usr/lib/wsl/lib:$PATH"' ~/.bashrc; then
    printf '\n%s\n' 'export PATH="/usr/lib/wsl/lib:$PATH"' >> ~/.bashrc
fi
source ~/.bashrc
command -v nvidia-smi
nvidia-smi
```

Your GPU should appear in the output. If `/usr/lib/wsl/lib/nvidia-smi` is missing or fails, fix Windows driver access.

### Step 4. Install NVIDIA Container Toolkit

Next install the NVIDIA Container Toolkit, using NVIDIA’s stable DEB repository. See the [NVIDIA Container Toolkit installation guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Docker restarts at the end, so run this before launching workloads.

**Ubuntu / WSL**

```bash
bash <<'WSL_TOOLKIT'
set -euo pipefail
sudo apt-get update
sudo apt-get install -y --no-install-recommends ca-certificates curl gnupg2

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
    | sudo gpg --dearmor --yes \
        -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
    | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
    | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit nvidia-container-toolkit-base \
    libnvidia-container-tools libnvidia-container1
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
WSL_TOOLKIT
```

Verify GPU access from a container, without `sudo`. This uses Ubuntu’s multi-architecture image so Docker selects the host architecture:

**Ubuntu / WSL**

```bash
docker run --rm --runtime=nvidia --gpus all ubuntu:24.04 nvidia-smi
```

The container should report the same GPU as the WSL shell. This checks GPU visibility, needed for the vLLM workload. The runtime configuration above supports `--gpus all`.

### Step 5. Forward Windows port 8008 to WSL2

Keep WSL2's default NAT networking. Windows forwards TCP port 8008 to the Ubuntu distribution running vLLM, allowing access from both Windows and other computers on the local network. See [Microsoft's WSL2 port forwarding instructions](https://learn.microsoft.com/en-us/windows/wsl/networking#accessing-a-wsl-2-distribution-from-your-local-area-network-lan).

In Ubuntu, confirm that the active mode is `nat`:

**Ubuntu / WSL**

```bash
wslinfo --networking-mode
```

Open **PowerShell as administrator using the same Windows account that owns Ubuntu**. Run `wsl --list --verbose` and make sure your Ubuntu distribution is the default (marked with an asterisk) and uses version 2. If needed, run `wsl --set-default Ubuntu`, substituting its exact name.

Copy and paste the following script into that administrator PowerShell window. It identifies the default distribution, resolves its current WSL IPv4 address, starts the Windows IP Helper service, and creates a persistent forwarding rule. The Windows firewall rule allows TCP 8008 from the local subnet on all network profiles, including Public.

This script sets up port forwarding for TCP port 8008. To use a different port, change `$port` at the top of both the setup and cleanup scripts, and use the same port in the vLLM launch command, client URLs, health checks, and any UFW rules. Changing the port does not remove rules for the previously configured port.

**Windows PowerShell (administrator)**

```powershell
$port = 8008
$ErrorActionPreference = 'Stop'
if ($port -lt 1 -or $port -gt 65535) { throw 'Choose a port between 1 and 65535.' }
$distroRegistry = 'HKCU:\Software\Microsoft\Windows\CurrentVersion\Lxss'
$defaultId = (Get-ItemProperty -LiteralPath $distroRegistry).DefaultDistribution
if (-not $defaultId) { throw 'No default WSL distribution is configured.' }
$distro = Get-ItemProperty -LiteralPath "$distroRegistry\$defaultId"
if ($distro.Version -ne 2) { throw 'The default distribution must use WSL2.' }
$DistributionName = $distro.DistributionName

$modeOutput = & wsl.exe -d $DistributionName --exec wslinfo --networking-mode
if ($LASTEXITCODE -ne 0) { throw 'Unable to start WSL or determine its networking mode.' }
$mode = ($modeOutput -join '').Trim()
if ($mode -ne 'nat') { throw "Expected NAT networking; WSL reports: $mode" }

## A route lookup selects the WSL address, avoiding Docker bridge addresses.
## This does not send traffic to the destination.
$routeOutput = & wsl.exe -d $DistributionName --exec ip -4 route get 1.1.1.1
if ($LASTEXITCODE -ne 0) { throw 'Unable to resolve the WSL IPv4 address.' }
$route = $routeOutput -join ' '
if ($route -notmatch '\bsrc\s+(\d{1,3}(?:\.\d{1,3}){3})\b') {
    throw "No WSL source IPv4 address found in: $route"
}
$wslAddress = $Matches[1]

## Record the destination after a successful setup. The listener alone is not ownership.
$ownershipKey = "HKCU:\Software\NVIDIA\DGXStationTokenServer\Ports\$port"
$record = Get-ItemProperty -LiteralPath $ownershipKey -ErrorAction SilentlyContinue
$proxyOutput = & netsh.exe interface portproxy show v4tov4
if ($LASTEXITCODE -ne 0) { throw 'Unable to inspect existing port forwarding rules.' }
$existingDestination = $null
foreach ($line in $proxyOutput) {
    if ($line -match ('^\s*0\.0\.0\.0\s+{0}\s+(\S+)\s+(\d+)\s*$' -f $port)) {
        $existingDestination = "$($Matches[1])/$($Matches[2])"
    }
}
if ($existingDestination) {
    Write-Host "Existing 0.0.0.0:$port destination: $existingDestination (address/port)"
    if (-not $record -or $record.Destination -ne $existingDestination) {
        Write-Warning 'Ownership is unknown. Replacing this rule may redirect clients of another service.'
        $confirmation = Read-Host 'Type REPLACE to replace this destination, or press Enter to leave it unchanged'
        if ($confirmation -cne 'REPLACE') {
            throw 'Existing forwarding rule preserved; setup stopped.'
        }
    }
}

Set-Service -Name iphlpsvc -StartupType Automatic
Start-Service -Name iphlpsvc

## Update an inspected listener in place, avoiding a delete/add gap.
if ($existingDestination) {
    & netsh.exe interface portproxy set v4tov4 listenaddress=0.0.0.0 listenport=$port connectaddress=$wslAddress connectport=$port
} else {
    & netsh.exe interface portproxy add v4tov4 listenaddress=0.0.0.0 listenport=$port connectaddress=$wslAddress connectport=$port
}
if ($LASTEXITCODE -ne 0) { throw "Unable to configure the TCP $port forwarding rule." }
New-Item -Path $ownershipKey -Force | Out-Null
New-ItemProperty -LiteralPath $ownershipKey -Name Destination -Value "$wslAddress/$port" -PropertyType String -Force | Out-Null

$hostRule = "DGX-WSL-vLLM-$port-Host"
if (Get-NetFirewallRule -Name $hostRule -ErrorAction SilentlyContinue) {
    Remove-NetFirewallRule -Name $hostRule
}
New-NetFirewallRule -Name $hostRule -DisplayName "WSL vLLM HTTP ($port)" -Enabled True -Direction Inbound -Action Allow -Protocol TCP -LocalPort $port -Profile Any -RemoteAddress LocalSubnet | Out-Null

Write-Host "Forwarding Windows TCP $port to ${wslAddress}:$port ($DistributionName)"
netsh.exe interface portproxy show v4tov4
```

**Rerun this script after a Windows restart or `wsl --shutdown`, and whenever you change the default distribution.** The forwarding and firewall rules survive a reboot, but WSL's internal IP can change. The script refreshes the destination; it does not install an automatic refresh task. Keep Ubuntu running while serving requests. If Ubuntu uses UFW, also allow the port there with `sudo ufw allow 8008/tcp`.

The script records its last configured destination for each port under `HKCU:\Software\NVIDIA\DGXStationTokenServer\Ports`. A rerun refreshes an existing listener automatically only when its destination still matches that port's record. If the record is missing or the destination differs, inspect the displayed address and port and type `REPLACE` to confirm replacement. Any other response stops setup and preserves the existing rule. The record tracks prior setup; it is not a security boundary.

#### Undo port forwarding and firewall changes

Run these commands in PowerShell as administrator to remove this playbook's TCP 8008 forward and firewall rules. The Hyper-V rule cleanup also covers an earlier mirrored-mode setup.

**Windows PowerShell (administrator)**

```powershell
$port = 8008
$ErrorActionPreference = 'Stop'
if ($port -lt 1 -or $port -gt 65535) { throw 'Choose a port between 1 and 65535.' }
netsh.exe interface portproxy show v4tov4
if ($LASTEXITCODE -ne 0) { throw 'Unable to inspect existing port forwarding rules.' }
$confirmation = Read-Host "Inspect 0.0.0.0:$port above. Type REMOVE only if it belongs to this playbook"
if ($confirmation -cne 'REMOVE') { throw 'Forwarding and firewall rules preserved; cleanup stopped.' }
netsh.exe interface portproxy delete v4tov4 listenaddress=0.0.0.0 listenport=$port
if ($LASTEXITCODE -ne 0) {
    Write-Warning 'Unable to remove the forwarding rule. Continuing with firewall cleanup; inspect the forwarding rule manually.'
} else {
    Remove-ItemProperty -LiteralPath "HKCU:\Software\NVIDIA\DGXStationTokenServer\Ports\$port" -Name Destination -ErrorAction SilentlyContinue
}
if (Get-NetFirewallRule -Name "DGX-WSL-vLLM-$port-Host" -ErrorAction SilentlyContinue) {
    Remove-NetFirewallRule -Name "DGX-WSL-vLLM-$port-Host"
}
if (Get-Command Get-NetFirewallHyperVRule -ErrorAction SilentlyContinue) {
    if (Get-NetFirewallHyperVRule -Name "DGX-WSL-vLLM-$port" -ErrorAction SilentlyContinue) {
        Remove-NetFirewallHyperVRule -Name "DGX-WSL-vLLM-$port"
    }
}
```

If you added a UFW rule in Ubuntu, remove it with `sudo ufw delete allow 8008/tcp`.

**HTTP endpoint configuration**

On Windows, clients can use `http://127.0.0.1:8008/v1`. Other computers use `http://WINDOWS_HOST_IPV4:8008/v1`. The vLLM launch blocks bind to `0.0.0.0:8008` inside WSL so the Windows forward can reach them. Configure your web API key before serving clients. HTTP traffic remains unencrypted; see Limitations in the Overview tab.

### Step 6. Increase the memory available to WSL

Choose the Linux memory limit for the model you plan to run. Larger models require more memory, and models that exceed GPU memory may need CPU offloading. Increasing the amount offloaded to CPU increases the system RAM needed inside Linux. Leave additional room for model loading, caches, and the operating system. See vLLM’s [CPU offloading option](https://docs.vllm.ai/en/latest/cli/serve/#--cpu-offload-gb); raising the WSL limit does not enable offloading automatically or increase GPU memory.

By default, WSL2’s memory limit is **50% of the Windows host’s total RAM**. For larger models on a suitably equipped DGX Station, raise the limit to **400 GB**. This is an upper limit, not an immediate reservation. The host needs enough physical RAM for this limit plus Windows and other applications. See [Microsoft’s WSL memory settings](https://learn.microsoft.com/en-us/windows/wsl/wsl-config#main-wsl-settings).

In Windows PowerShell, open the configuration file for the Windows account that runs Ubuntu:

**Windows PowerShell**

```powershell
notepad "$env:USERPROFILE\.wslconfig"
```

Create the file if needed. Under the existing `[wsl2]` section, add or change `memory=400GB`. Preserve other settings and keep the default NAT networking. Do not create a second `[wsl2]` section. The relevant entries should read:

`%USERPROFILE%\.wslconfig`

```ini
[wsl2]
memory=400GB
```

Save it as `.wslconfig`, without a `.txt` extension. This setting applies across your WSL2 distributions.

Save work in every WSL session, then run the following in PowerShell. Shutdown stops all WSL distributions and their containers; reopening Ubuntu applies the new limit.

**Windows PowerShell**

```powershell
wsl --shutdown
wsl
```

In Ubuntu, verify that the total memory reflects the increased limit, allowing for Linux’s overhead. Check the `total` column, not the current `free` or `available` columns:

**Ubuntu / WSL**

```bash
free -h
grep MemTotal /proc/meminfo
```

After restarting WSL, rerun the port forwarding script in Step 5 to refresh its destination address. Continue to Setup vLLM container after verifying the new limit.

## Setup vLLM

## Setup vLLM container

Download a model and launch vLLM directly from Ubuntu. Complete Setup WSL first so Docker is set up and has access to the GPU.

### Step 1. Check the Hugging Face CLI

Open Ubuntu on the DGX Station as the user configured in Setup WSL and check whether the Hugging Face CLI is already installed:

**Ubuntu / WSL**

```bash
hf --help
```

If help is displayed, skip the installation commands below and continue with the cache configuration. If you see `command not found`, first install Python 3, pip, virtual-environment support, and curl using Ubuntu’s package manager. See [Ubuntu’s Python setup guide](https://ubuntu.com/developers/docs/howto/python-setup/).

**Ubuntu / WSL**

```bash
sudo apt-get update
sudo apt-get install -y python3 python3-pip python3-venv curl
python3 --version
python3 -m pip --version
```

Then install the Hugging Face CLI with the [official Linux installer](https://huggingface.co/docs/huggingface_hub/main/en/guides/cli#standalone-installer-recommended). The option below installs the CLI without adding an agent skill.

**Ubuntu / WSL**

```bash
curl -LsSf https://hf.co/cli/install.sh | bash -s -- --exclude-skill
export PATH="$HOME/.local/bin:$PATH"
hash -r
hf --help
```

If the command is still unavailable, reopen Ubuntu and follow the installer’s PATH instructions. Keep downloads and launches under this same Linux account so they share the cache. Set the cache location for this shell:

**Ubuntu / WSL**

```bash
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_HOME"
```

For gated or private repositories, accept any access requirements on Hugging Face and sign in when needed:

**Ubuntu / WSL**

```bash
hf auth login
```

### Step 2. Choose a model and download its files

Choose one configuration. Pull its image, then download its weights in the WSL shell. All four launch commands use `vllm/vllm-openai:v0.34.0`, the official vLLM 0.34.0 CUDA 13.0 / Ubuntu 24.04 image. Pulling it once is sufficient for all models.

| Model | Docker pull command | Model download command |
| --- | --- | --- |
| [Qwen3.8 27B (NVFP4)](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4) | `docker pull vllm/vllm-openai:v0.34.0` | `hf download nvidia/Qwen3.8-27B-NVFP4` |
| [Nemotron 3.5 Bolt 74B A9B (BF16)](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16) | `docker pull vllm/vllm-openai:v0.34.0` | `hf download nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16` |
| [Nemotron 3 Super 120B A12B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4) | `docker pull vllm/vllm-openai:v0.34.0` | `hf download nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` |
| [GLM-5.3 (NVFP4)](https://huggingface.co/Inferact/GLM-5.3-NVFP4) | `docker pull vllm/vllm-openai:v0.34.0` | `hf download Inferact/GLM-5.3-NVFP4` |

**Download note**

If downloads are slow, try `HF_HUB_DISABLE_XET=1` for one command. Performance depends on your network:

**Ubuntu / WSL**

```bash
HF_HUB_DISABLE_XET=1 hf download REPO_ID
```

Replace `REPO_ID` with the repository from your chosen row.

The Qwen3.8 27B recipe also uses draft weights for speculative decoding. Download them if you chose Qwen3.8 27B.

| Model | Draft download command |
| --- | --- |
| Qwen3.8 27B | `hf download z-lab/Qwen3.8-27B-DFlash2` |

**Storage note**

Images and weights require substantial disk space. Check free storage and let every download finish before launching.

### Step 3. Choose a web API key for the vLLM container

Without an API key, anyone who can reach the endpoint over the network could start conversations and use the model’s resources. An API key is essentially a shared password for the supported model APIs: clients must present it to access those routes. Choose a long, unique key and share it only with the users or applications that should have access. This playbook does not supply a default key.

Read [vLLM’s API Key Authentication Limitations](https://docs.vllm.ai/en/latest/usage/security/#api-key-authentication-limitations) before exposing the service. The key does not protect every server endpoint; some inference and operational routes may remain unauthenticated. It also does not encrypt HTTP traffic, so it is not a complete security layer.

In step 4, enter your chosen key in the first command box for your model, then run the launch box in the same WSL shell. The key is read without displaying it or placing its value in the command you type. It remains in that shell’s environment until you unset it or close the shell. The launch block refuses to start if the key is missing or empty.

Configure clients with the same key, sent as an `Authorization: Bearer` token. This web API key is separate from any Hugging Face token used to download model files.

### Step 4. Launch the vLLM container

Choose one of the model configurations below. Run the key-entry box first, then the launch box in the same WSL shell. Each container listens on `0.0.0.0:8008` for HTTP access through the Windows port forwarding configured in Setup WSL. Host networking uses port 8008 without a separate port mapping. Each launch command passes your chosen key to `vllm serve --api-key` to authenticate the supported API routes.

**One model at a time**

All four configurations use port 8008. Stop the running container before switching. If you change the port, update `--port`, the client configuration, and the Windows port forwarding together. First, run the cleanup script under “Undo port forwarding and firewall changes” in Setup WSL Step 5 with `$port` set to the old port to remove its forwarding and firewall rules. Then set `$port` to the new value in the setup script and rerun it to configure forwarding and the Windows firewall for that port.

Each launch block queries `nvidia-smi` again, selects the first GB300 in the returned list, and passes its UUID into the container as `CUDA_VISIBLE_DEVICES`. vLLM then uses that GPU as CUDA device 0. If no GB300 is found, the block stops before launching.

For WSL compatibility, Docker exposes GPUs with `--gpus all`; CUDA selects the GB300 by UUID inside the container. See [NVIDIA’s WSL GPU guidance](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) and [CUDA device selection](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html#cuda-visible-devices). This selects the GPU used by vLLM; it does not isolate the other GPUs from the container.

#### Qwen3.8 27B (NVFP4)

Container name: `vllm-qwen38-27b`.

**Set the web API key — Ubuntu / WSL**

```bash
read -r -s -p "Enter your chosen web API key: " VLLM_API_KEY
printf '\n'
export VLLM_API_KEY
```

**Launch the vLLM container — Ubuntu / WSL**

```bash
bash <<'VLLM_LAUNCH'
set -euo pipefail
: "${VLLM_API_KEY:?Enter and export your web API key in the first command box before launching.}"

## Select the first GB300 returned by nvidia-smi using its GPU UUID.
GPU_LIST="$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader)"
mapfile -t GB300_UUIDS < <(
    printf '%s\n' "$GPU_LIST" | awk -F, '
        tolower($2) ~ /gb300/ {
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", $1)
            print $1
        }'
)
if (( ${#GB300_UUIDS[@]} == 0 )); then
    echo "No GB300 found. Visible GPUs:" >&2
    printf '%s\n' "$GPU_LIST" >&2
    exit 1
fi
GPU_UUID="${GB300_UUIDS[0]}"
if [[ "$GPU_UUID" != GPU-* ]]; then
    echo "nvidia-smi did not return a usable GB300 UUID." >&2
    exit 1
fi
printf 'Using GB300 GPU: %s\n' "$GPU_UUID"

HF_CACHE_DIR="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_CACHE_DIR" "$HOME/.cache/vllm" "$HOME/.cache/flashinfer" "$HOME/.triton"

docker run -d --rm \
  --name vllm-qwen38-27b \
  --runtime=nvidia \
  --gpus all \
  -e "CUDA_VISIBLE_DEVICES=$GPU_UUID" \
  --ipc host \
  --network host \
  --shm-size=16g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --entrypoint "" \
  -e "HF_TOKEN=${HF_TOKEN:-}" \
  -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
  -v "$HOME/.cache/vllm:/root/.cache/vllm" \
  -v "$HOME/.cache/flashinfer:/root/.cache/flashinfer" \
  -v "$HOME/.triton:/root/.triton" \
  vllm/vllm-openai:v0.34.0 \
  vllm serve nvidia/Qwen3.8-27B-NVFP4 \
    --host 0.0.0.0 \
    --port 8008 \
    --api-key "$VLLM_API_KEY" \
    --trust-remote-code \
    --kv-cache-dtype fp8 \
    --gpu-memory-utilization 0.8 \
    --max-model-len 262144 \
    --max-num-seqs 8 \
    --max-num-batched-tokens 16384 \
    --enable-chunked-prefill \
    --async-scheduling \
    --enable-prefix-caching \
    --speculative-config '{"method":"dflash","model":"z-lab/Qwen3.8-27B-DFlash2","num_speculative_tokens":8}' \
    --load-format safetensors \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_xml \
    --enable-auto-tool-choice
VLLM_LAUNCH
```

#### Nemotron 3.5 Bolt 74B A9B (BF16)

Container name: `vllm-nemotron35-bolt`.

Allow roughly 148 GB of disk space for the BF16 weights, plus space for the container image and runtime caches. The launch command downloads NVIDIA’s `ultra_v3` reasoning parser from the model repository and mounts it in the container. See the [Bolt BF16 model card](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16).

**Set the web API key — Ubuntu / WSL**

```bash
read -r -s -p "Enter your chosen web API key: " VLLM_API_KEY
printf '\n'
export VLLM_API_KEY
```

**Launch the vLLM container — Ubuntu / WSL**

```bash
bash <<'VLLM_LAUNCH'
set -euo pipefail
: "${VLLM_API_KEY:?Enter and export your web API key in the first command box before launching.}"

## Select the first GB300 returned by nvidia-smi using its GPU UUID.
GPU_LIST="$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader)"
mapfile -t GB300_UUIDS < <(
    printf '%s\n' "$GPU_LIST" | awk -F, '
        tolower($2) ~ /gb300/ {
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", $1)
            print $1
        }'
)
if (( ${#GB300_UUIDS[@]} == 0 )); then
    echo "No GB300 found. Visible GPUs:" >&2
    printf '%s\n' "$GPU_LIST" >&2
    exit 1
fi
GPU_UUID="${GB300_UUIDS[0]}"
if [[ "$GPU_UUID" != GPU-* ]]; then
    echo "nvidia-smi did not return a usable GB300 UUID." >&2
    exit 1
fi
printf 'Using GB300 GPU: %s\n' "$GPU_UUID"

HF_CACHE_DIR="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_CACHE_DIR" "$HOME/.cache/vllm" "$HOME/.cache/flashinfer" "$HOME/.triton"

BOLT_MODEL="nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16"
BOLT_PARSER_DIR="$HOME/.cache/vllm/nemotron-bolt-bf16"
hf download "$BOLT_MODEL" ultra_v3_reasoning_parser.py --local-dir "$BOLT_PARSER_DIR"

docker run -d --rm \
  --name vllm-nemotron35-bolt \
  --runtime=nvidia \
  --gpus all \
  -e "CUDA_VISIBLE_DEVICES=$GPU_UUID" \
  --ipc host \
  --network host \
  --shm-size=16g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --entrypoint "" \
  -e "HF_TOKEN=${HF_TOKEN:-}" \
  -e VLLM_USE_V2_MODEL_RUNNER=1 \
  --mount "type=bind,source=${BOLT_PARSER_DIR}/ultra_v3_reasoning_parser.py,target=/tmp/ultra_v3_reasoning_parser.py,readonly" \
  -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
  -v "$HOME/.cache/vllm:/root/.cache/vllm" \
  -v "$HOME/.cache/flashinfer:/root/.cache/flashinfer" \
  -v "$HOME/.triton:/root/.triton" \
  vllm/vllm-openai:v0.34.0 \
  vllm serve "$BOLT_MODEL" \
    --host 0.0.0.0 \
    --port 8008 \
    --api-key "$VLLM_API_KEY" \
    --max-num-seqs 1 \
    --trust-remote-code \
    --max-model-len 262144 \
    --gpu-memory-utilization 0.8 \
    --max-num-batched-tokens 4096 \
    --enable-chunked-prefill \
    --load-format auto \
    --attention-backend FLASHINFER \
    --mamba-backend flashinfer \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_coder \
    --reasoning-parser-plugin /tmp/ultra_v3_reasoning_parser.py \
    --reasoning-parser ultra_v3
VLLM_LAUNCH
```

#### Nemotron 3 Super 120B A12B

Container name: `vllm-nemotron3-super`.

**Set the web API key — Ubuntu / WSL**

```bash
read -r -s -p "Enter your chosen web API key: " VLLM_API_KEY
printf '\n'
export VLLM_API_KEY
```

**Launch the vLLM container — Ubuntu / WSL**

```bash
bash <<'VLLM_LAUNCH'
set -euo pipefail
: "${VLLM_API_KEY:?Enter and export your web API key in the first command box before launching.}"

## Select the first GB300 returned by nvidia-smi using its GPU UUID.
GPU_LIST="$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader)"
mapfile -t GB300_UUIDS < <(
    printf '%s\n' "$GPU_LIST" | awk -F, '
        tolower($2) ~ /gb300/ {
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", $1)
            print $1
        }'
)
if (( ${#GB300_UUIDS[@]} == 0 )); then
    echo "No GB300 found. Visible GPUs:" >&2
    printf '%s\n' "$GPU_LIST" >&2
    exit 1
fi
GPU_UUID="${GB300_UUIDS[0]}"
if [[ "$GPU_UUID" != GPU-* ]]; then
    echo "nvidia-smi did not return a usable GB300 UUID." >&2
    exit 1
fi
printf 'Using GB300 GPU: %s\n' "$GPU_UUID"

HF_CACHE_DIR="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_CACHE_DIR" "$HOME/.cache/vllm" "$HOME/.cache/flashinfer" "$HOME/.triton"

docker run -d --rm \
  --name vllm-nemotron3-super \
  --runtime=nvidia \
  --gpus all \
  -e "CUDA_VISIBLE_DEVICES=$GPU_UUID" \
  --ipc host \
  --network host \
  --shm-size=16g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --entrypoint "" \
  -e "HF_TOKEN=${HF_TOKEN:-}" \
  -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
  -v "$HOME/.cache/vllm:/root/.cache/vllm" \
  -v "$HOME/.cache/flashinfer:/root/.cache/flashinfer" \
  -v "$HOME/.triton:/root/.triton" \
  -e VLLM_FLOAT32_MATMUL_PRECISION=high \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  vllm/vllm-openai:v0.34.0 \
  vllm serve nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 \
    --host 0.0.0.0 \
    --port 8008 \
    --api-key "$VLLM_API_KEY" \
    --max-model-len 262144 \
    --gpu-memory-utilization 0.92 \
    --max-num-seqs 8 \
    --load-format fastsafetensors \
    --attention-backend flashinfer \
    --max-num-batched-tokens 16384 \
    --kv-cache-dtype fp8 \
    --mamba-cache-mode align \
    --mamba_ssm_cache_dtype float32 \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --enable-prefix-caching \
    --reasoning-parser nemotron_v3 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_xml
VLLM_LAUNCH
```

#### GLM-5.3 NVFP4 with Extended GPU Memory

The `vllm-glm53-nvfp4` container uses only the full [Inferact GLM-5.3 NVFP4 checkpoint](https://huggingface.co/Inferact/GLM-5.3-NVFP4). Allow disk space for the approximately 465 GB checkpoint, the container image, and runtime caches.

**Before launching GLM-5.3, enable Extended GPU Memory (EGM) in the DGX Station BIOS.**

The model exceeds the GB300’s onboard GPU memory. When GPU memory fills, the Windows driver places additional CUDA device allocations in system RAM. With EGM enabled, the GB300 accesses those allocations over NVLink-C2C. See [NVIDIA’s DGX Station Windows memory guidance](https://docs.nvidia.com/dgx/dgx-station-windows-guide/latest/coherency.html#oversubscription).

The launch command below disables vLLM’s CPU weight offloading with `--cpu-offload-gb 0`, sets a 12 GiB KV cache with `--kv-cache-memory-bytes 12884901888`, and enables pinned memory support in WSL with `VLLM_WSL2_ENABLE_PIN_MEMORY=1`. Letting the Windows driver manage overflow can improve throughput for this workload.

**Set the web API key — Ubuntu / WSL**

```bash
read -r -s -p "Enter your chosen web API key: " VLLM_API_KEY
printf '\n'
export VLLM_API_KEY
```

**Launch the vLLM container — Ubuntu / WSL**

```bash
bash <<'VLLM_LAUNCH'
set -euo pipefail
: "${VLLM_API_KEY:?Enter and export your web API key in the first command box before launching.}"

## Select the first GB300 returned by nvidia-smi using its GPU UUID.
GPU_LIST="$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader)"
mapfile -t GB300_UUIDS < <(
    printf '%s\n' "$GPU_LIST" | awk -F, '
        tolower($2) ~ /gb300/ {
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", $1)
            print $1
        }'
)
if (( ${#GB300_UUIDS[@]} == 0 )); then
    echo "No GB300 found. Visible GPUs:" >&2
    printf '%s\n' "$GPU_LIST" >&2
    exit 1
fi
GPU_UUID="${GB300_UUIDS[0]}"
if [[ "$GPU_UUID" != GPU-* ]]; then
    echo "nvidia-smi did not return a usable GB300 UUID." >&2
    exit 1
fi
printf 'Using GB300 GPU: %s\n' "$GPU_UUID"

HF_CACHE_DIR="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$HF_CACHE_DIR" "$HOME/.cache/vllm"

docker run -d --rm \
  --name vllm-glm53-nvfp4 \
  --runtime=nvidia \
  --gpus all \
  -e "CUDA_VISIBLE_DEVICES=$GPU_UUID" \
  --ipc host \
  --network host \
  --shm-size=16g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --entrypoint "" \
  -e "HF_TOKEN=${HF_TOKEN:-}" \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY=1 \
  -e VLLM_WSL2_ENABLE_PIN_MEMORY=1 \
  -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
  -v "${HF_CACHE_DIR}:/root/.cache/huggingface" \
  -v "$HOME/.cache/vllm:/root/.cache/vllm" \
  vllm/vllm-openai:v0.34.0 \
  vllm serve Inferact/GLM-5.3-NVFP4 \
    --host 0.0.0.0 \
    --port 8008 \
    --api-key "$VLLM_API_KEY" \
    --served-model-name glm-5.3-nvfp4 \
    --tensor-parallel-size 1 \
    --tokenizer-mode auto \
    --trust-remote-code \
    --compilation-config '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --max-model-len 131072  \
    --max-num-seqs 8 \
    --max-num-batched-tokens 4096  \
    --enable-chunked-prefill \
    --kv-cache-dtype fp8_e4m3 \
    --kv-cache-memory-bytes 12884901888 \
    --cpu-offload-gb 0 \
    --load-format fastsafetensors \
    --no-enable-flashinfer-autotune \
    --moe-backend flashinfer_trtllm \
    --reasoning-parser glm47 \
    --tool-call-parser glm47 \
    --enable-auto-tool-choice
VLLM_LAUNCH
```

The command returns a container ID; loading and compilation continue in the background. To release port 8008, run `docker stop CONTAINER_NAME` with the name shown for your model. The container is removed on exit; downloaded weights and mounted caches remain.

### Step 5. Follow the logs and wait for the model to be ready

In the WSL shell, run the command for the model you launched. It displays the last 100 log lines and follows new output so you can watch model loading, kernel compilation, and server startup. The first launch may take several minutes.

#### Qwen3.8 27B

**Ubuntu / WSL**

```bash
docker logs --tail 100 --follow vllm-qwen38-27b
```

#### Nemotron 3.5 Bolt

**Ubuntu / WSL**

```bash
docker logs --tail 100 --follow vllm-nemotron35-bolt
```

#### Nemotron 3 Super

**Ubuntu / WSL**

```bash
docker logs --tail 100 --follow vllm-nemotron3-super
```

#### GLM-5.3 NVFP4

**Ubuntu / WSL**

```bash
docker logs --tail 100 --follow vllm-glm53-nvfp4
```

Wait for `Application startup complete.` in the API server logs. Model loading or compilation messages alone do not mean that the endpoint is ready. Once startup completes, vLLM can accept requests and process tokens.

Press `Ctrl`+`C` to stop following the logs; the container keeps running.

### Step 6. Test the endpoint locally and from another computer

First, run this health check inside Ubuntu/WSL2. The localhost address `127.0.0.1` connects directly to vLLM inside Linux. Expect HTTP `200 OK`; the response body can be empty.

**Ubuntu / WSL**

```bash
curl --noproxy '*' --connect-timeout 5 --max-time 10 --fail --show-error -i http://127.0.0.1:8008/health
```

Next, find the Windows host's LAN IPv4 address by running `ipconfig` in Windows PowerShell. Use the IPv4 address of the connected Ethernet or Wi-Fi adapter, rather than a WSL, Docker, or other virtual adapter.

Finally, run the following command in PowerShell on **another computer on the same local subnet**. Replace `WINDOWS_HOST_IPV4` with the Windows host's LAN address. Do not use localhost or WSL's internal IP for this test.

**Other computer / Windows PowerShell**

```powershell
curl.exe --noproxy "*" --connect-timeout 5 --max-time 10 --fail --show-error -i http://WINDOWS_HOST_IPV4:8008/health
```

Expect HTTP `200 OK` again. If the WSL localhost check succeeds but this remote check fails, rerun the port forwarding script in Setup WSL Step 5 to refresh WSL's destination IP, and check the Windows firewall and network policy. The server and WSL distribution must remain running. A successful health check confirms connectivity; model API requests still need your chosen web API key.

### Step 7. Example: Test the local model with OpenCode Desktop

This example shows how to connect to your model using OpenCode. You can also use your preferred AI tool if it supports custom local models through an OpenAI-compatible API. Follow that tool's setup instructions and provide your server's base URL, API key, and model ID.

Download and install the [OpenCode desktop app](https://opencode.ai/docs/#desktop) for your operating system and CPU architecture on the computer where your project lives. Use OpenCode 2 for the configuration below.

[Download the opencode.json template](https://raw.githubusercontent.com/NVIDIA/dgx-spark-playbooks/refs/heads/main/nvidia/playbook-token-server-woa-for-station/opencode.json) or copy the JSON below. **REPLACE THE THREE CAPITALIZED PLACEHOLDERS** before using it:

- **WINDOWS_MACHINE_IP_ADDRESS:** Enter the LAN IPv4 address of the Windows machine running WSL2. Find it with `ipconfig` on that machine, as in Step 6. Keep `http://`, port `8008`, and `/v1`, for example `http://192.168.1.100:8008/v1`.
- **YOUR_VLLM_API_KEY:** Enter the same API key you chose when launching the vLLM container.
- **MODEL_ID_FROM_TABLE_BELOW:** Copy the exact ID of the running model from the table below.

**opencode.json**

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "local/coder",
  "providers": {
    "local": {
      "name": "DGX Station vLLM",
      "package": "@opencode/ai/providers/openai-compatible",
      "settings": {
        "baseURL": "http://WINDOWS_MACHINE_IP_ADDRESS:8008/v1",
        "apiKey": "YOUR_VLLM_API_KEY"
      },
      "models": {
        "coder": {
          "name": "local/coder",
          "modelID": "MODEL_ID_FROM_TABLE_BELOW",
          "capabilities": {
            "tools": true,
            "input": [
              "text"
            ],
            "output": [
              "text"
            ]
          },
          "limit": {
            "context": 65536,
            "output": 8192
          }
        }
      }
    }
  }
}
```

| Running model | Model ID | Configured context length (tokens) |
| --- | --- | --- |
| Qwen3.8 27B | `nvidia/Qwen3.8-27B-NVFP4` | 262,144 |
| Nemotron 3.5 Bolt (BF16) | `nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16` | 262,144 |
| Nemotron 3 Super | `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4` | 262,144 |
| GLM-5.3 NVFP4 | `glm-5.3-nvfp4` | 131,072 |

These are the server context limits set by the launch commands in Step 4, including both input and output tokens. The OpenCode template uses a separate 65,536-token context limit; keep it at or below the server's limit.

Save the completed file as **opencode.json** in your project's root directory. Then open that project directory in the OpenCode desktop app, open the model picker, and look for **local/coder**. Select it and send a simple prompt, such as *Reply with LOCAL_VLLM_OK*, to test your model.

Keep WSL2 and the vLLM container running. If the connection fails, repeat Step 6 and check the IP address, API key, and model ID. The completed JSON contains your API key; keep it private and out of source control.
