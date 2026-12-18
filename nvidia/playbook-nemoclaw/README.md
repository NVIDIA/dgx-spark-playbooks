# Run NemoClaw with a Local LLM

> Build a local AI assistant in an OpenShell sandbox with local inference and optional Telegram

## Table of Contents

- [Overview](#overview)
  - [DGX Station with Windows and WSL 2](#dgx-station-with-windows-and-wsl-2)
- [Instructions](#instructions)
  - [Interaction Rules](#interaction-rules)
  - [Goal](#goal)
  - [Agent Selection](#agent-selection)
  - [Hardware and Readiness](#hardware-and-readiness)
  - [Administrator Access](#administrator-access)
  - [Execution Sandbox](#execution-sandbox)
  - [Platform-Specific Instructions](#platform-specific-instructions)
  - [Runtime and Provider Selection](#runtime-and-provider-selection)
  - [Local Models](#local-models)
  - [Avoid Interactive Menus](#avoid-interactive-menus)
  - [Handle Tokens Securely and Visually](#handle-tokens-securely-and-visually)
  - [Credential Form and SSH](#credential-form-and-ssh)
  - [Messaging During Initial Onboarding](#messaging-during-initial-onboarding)
  - [Policy, Approval, and Verification](#policy-approval-and-verification)
  - [Use Docs for Information](#use-docs-for-information)
  - [Step 1. Install NemoClaw](#step-1-install-nemoclaw)
  - [Step 2. NemoClaw Onboarding](#step-2-nemoclaw-onboarding)
  - [Step 3. Interact with OpenClaw](#step-3-interact-with-openclaw)
  - [Step 4. Enable Brave Search in sandbox](#step-4-enable-brave-search-in-sandbox)
  - [Step 5. Set Up NemoClaw Agents](#step-5-set-up-nemoclaw-agents)
  - [Step 6. Update NemoClaw](#step-6-update-nemoclaw)
  - [Step 7. Stop services](#step-7-stop-services)
  - [Step 8. Uninstall NemoClaw](#step-8-uninstall-nemoclaw)
  - [Step 9. Set up a Telegram messaging channel (optional)](#step-9-set-up-a-telegram-messaging-channel-optional)
- [Multi-node](#multi-node)
  - [Step 1. Prepare both Stations](#step-1-prepare-both-stations)
  - [Step 2. Install on the head Station](#step-2-install-on-the-head-station)
  - [Step 3. Verify inference](#step-3-verify-inference)
  - [Troubleshoot and clean up](#troubleshoot-and-clean-up)
- [Troubleshooting](#troubleshooting)
  - [Optional — Messaging (Telegram)](#optional-messaging-telegram)

---

## Overview

## Basic idea

**NVIDIA NemoClaw** is an open-source reference stack that simplifies running OpenClaw always-on assistants more safely. It installs the **NVIDIA OpenShell** runtime — an environment designed for executing agents with additional security — and connects them to **local inference** on your hardware platform. A single installer command (`nemoclaw.sh`) handles Node.js, OpenShell, and the NemoClaw CLI; the **onboard** wizard (or **Express Install** when offered) then creates a sandboxed agent, optional **Brave Search**, optional **messaging channels** (Telegram, Discord, or Slack), and a **policy tier** with network presets.

By the end of this playbook you will have a working AI agent inside an OpenShell sandbox, reachable through the **Web UI** or **terminal TUI**, with inference routed to a local model. You can optionally add **Telegram** (and optional **web search**) — all without exposing your host filesystem or network beyond what you explicitly allow in policy.

## What you'll accomplish

- Install **NemoClaw** with one command (`nemoclaw.sh`), which pulls Node.js, OpenShell, and the CLI as needed
- Complete **Express Install** (when offered) or walk through `nemoclaw onboard` with recommended settings
- Open the **Web UI** to interact with the agent
- Optionally enable **Brave Search** after onboarding
- Optionally set up **Telegram** (or another messaging channel) — see Instructions, Step 9
- **Cleanup and uninstall** with the documented uninstall flags when finished

## What to know before starting

**Required:**

- Basic use of the Linux terminal and SSH
- Familiarity with Docker (permissions, `docker run`, optional `docker` group membership)
- Awareness of the security and risk sections below
- `sudo` access on the hardware platform (passwordless or interactive) — the installer and several troubleshooting steps require root privileges

**Optional:**

- Basic networking and SSH between nodes (multi-node capable hardware only)

## Supported hardware platforms

Use the matrix below to confirm your hardware platform, OS, memory, and multi-node workflow. The **Instructions** tab covers single-node setup on both platforms. The **Multi-node** tab covers two DGX Stations.

| Hardware platform | OS | Memory  | Multi-node workflow |
| :---- | :---- | :---- | :---- |
| **DGX Spark** | DGX OS (Linux) | 64 GB or 128 GB Unified Memory | [Separate two-Spark guide](https://docs.nvidia.com/nemoclaw/latest/user-guide/openclaw/inference/local-inference/set-up-vllm-on-two-dgx-sparks) (Experimental; evaluation only) |
| **DGX Station** | DGX OS (Linux) | Large HBM + Grace DRAM | Two Stations on private dual-node fabric (Deferred evaluation) |
| **DGX Station** | Windows 11 on Arm with Ubuntu 24.04 in WSL 2 | Large HBM + Grace DRAM | Single-node only |


## Prerequisites

**Hardware requirements**

- Supported hardware platform — see Supported hardware platforms matrix above
- Keyboard and monitor attached, or SSH access
- Sufficient storage for the model download, runtime container images, and temporary download space (large native Linux Express models can require hundreds of GB)
- DGX Station multi-node setup: validated fabric connectivity between nodes using [Connect Two Nodes for Distributed Workloads](https://build.nvidia.com/playbooks/connect-two-stations) (see the **Multi-node** tab)

**Software requirements**

- Native Linux: up-to-date DGX OS with Docker installed and running
- Native DGX Station: follow [Classic Station preparation](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/get-started/additional-setup/dgx-station-preparation) for supported OS profiles and host readiness
- Windows: complete the WSL prerequisites below
- Network access to download the NemoClaw installer, container images, and model weights

On native Linux, verify your system before starting:

```bash
head -n 2 /etc/os-release
nvidia-smi
docker info --format '{{.ServerVersion}}'
```

Expected: Ubuntu 24.04 (or your platform's supported OS), a detected NVIDIA GPU, Docker 28.x+.

### DGX Station with Windows and WSL 2

- Install the NVIDIA Windows driver with WSL CUDA support. The managed llama.cpp path requires driver version 580.65.06 or later and at least 48,000 MiB of memory visible to both Docker and the GPU readiness check.
- Use Ubuntu 24.04 ARM64 in WSL 2. In PowerShell, run `wsl --update` and `wsl --list --verbose` to verify Ubuntu reports version 2. See [Windows preparation](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/get-started/additional-setup/windows-preparation) for Ubuntu installation and initial setup.
- Install and start Docker Desktop for Windows Arm with the WSL 2 backend. Under **Settings > Resources > WSL Integration**, enable integration for your Ubuntu distro. This playbook uses Docker Desktop for WSL. A native Docker Engine inside Ubuntu does not satisfy the Windows-host Ollama or managed llama.cpp requirements.
- Open the Ubuntu terminal as your regular WSL user with `sudo` access. Leave `DOCKER_HOST` unset and verify the local Docker context and GPU before installing.

```bash
unset DOCKER_HOST DOCKER_CONTEXT
docker context show
docker info --format '{{.OperatingSystem}}'
uname -m
nvidia-smi
```

Expected: context `default`, operating system `Docker Desktop`, architecture `aarch64`, and an NVIDIA GB300 in the GPU list. If a different context is selected, use `docker context use default` and retry. If `nvidia-smi` is missing from `PATH`, run `/usr/lib/wsl/lib/nvidia-smi`. The installer also verifies GPU passthrough from a container.

## Have ready before you begin

| Item | When you need it |
|------|------------------|
| **Telegram bot token** (optional) | Create with [@BotFather](https://t.me/BotFather) (`/newbot`). You can paste it during **onboarding** or when you run **`nemoclaw <sandbox> channels add telegram`** later. |
| **Brave Search API key** (optional) | From [Brave Search API](https://brave.com/search/api/) if you enable web search during onboarding, or to add it later by re-running onboarding with `BRAVE_API_KEY` set. |
| **Hugging Face access token** (DGX Station multi-node only) | Required to download gated models when following the **Multi-node** tab. |

## Find model recipes

On native Linux, NemoClaw uses **local vLLM** for inference. Express Install selects a maintained model for your hardware platform. On WSL, the installer selects its Windows WSL inference path. Browse tested vLLM launch settings on [vLLM Recipes](https://recipes.vllm.ai/browse).

| Hardware platform | Browse recipes |
| ----------------- | -------------- |
| **DGX Spark**     | [recipes.vllm.ai — DGX Spark](https://recipes.vllm.ai/browse?panel=open&hw=dgx_spark_gb10) |
| **DGX Station**   | [recipes.vllm.ai — DGX Station](https://recipes.vllm.ai/browse?panel=open&hw=dgx_station_gb300) |

> [!NOTE]
> **Memory and storage determine what you can run.** Express Install is supported on DGX Spark and DGX Station. On native Linux, a fresh single-Station Express install selects the Experimental NVIDIA Nemotron 3.5 Super VL NVFP4 recipe. A qualifying trusted pair selects distributed Nemotron 3 Ultra, and an existing legacy single-Station Ultra workload retains Ultra. You can also select DeepSeek-V4-Flash explicitly. Large models need substantially more storage and load time.

## Notice and disclaimers

The following sections describe safety, risks, and your responsibilities when running this demo.

#### Quick start safety check

**Use only a clean environment.** Run this demo on a fresh device or VM with no personal data, confidential information, or sensitive credentials. Keep it isolated like a sandbox.

By installing this demo, you accept responsibility for all third-party components, including reviewing their licenses, terms, and security posture. Read and accept before you install or use.

#### What you're getting

This experience is provided "AS IS" for demonstration purposes only — no warranties, no guarantees. This is a demo, not a production-ready solution. You will need to implement appropriate security controls for your environment and use case.

#### Key risks with AI agents

- **Data leakage** — Any materials the agent accesses could be exposed, leaked, or stolen.
- **Malicious code execution** — The agent or its connected tools could expose your system to malicious code or cyber-attacks.
- **Unintended actions** — The agent might modify or delete files, send messages, or access services without explicit approval.
- **Prompt injection and manipulation** — External inputs or connected content could hijack the agent's behavior in unexpected ways.

#### Participant acknowledgement

By participating in this demo, you acknowledge that you are solely responsible for your configuration and for any data, accounts, and tools you connect. To the maximum extent permitted by law, NVIDIA is not responsible for any loss of data, device damage, security incidents, or other harm arising from your configuration or use of NemoClaw demo materials, including OpenClaw or any connected tools or services.

## Isolation layers (OpenShell)

| Layer      | What it protects                                   | When it applies             |
|------------|----------------------------------------------------|-----------------------------|
| Filesystem | Prevents reads/writes outside allowed paths.       | Locked at sandbox creation. |
| Network    | Blocks unauthorized outbound connections.          | Hot-reloadable at runtime.  |
| Process    | Blocks privilege escalation and dangerous syscalls.| Locked at sandbox creation. |
| Inference  | Reroutes model API calls to controlled backends.   | Hot-reloadable at runtime.  |

## Ancillary files

All required assets are handled by the NemoClaw installer. No manual cloning is needed for the single-node workflow.

## Time & risk

- **Estimated time:** 30–60 MIN for a first full pass (install, onboard, model download depending on choice and network). Large Express models can add substantial download time. Optional Brave, Telegram, and cloudflared steps add time if you do them in a second session. Multi-node model download and first start can take more than an hour.
- **Risk level:** Medium — you are running an AI agent in a sandbox; risks are reduced by isolation but not eliminated. Use a clean environment and do not connect sensitive data or production accounts.
- **Last Updated:** 12/07/2026
  - Added single-node WSL 2 setup for DGX Station and documented installer recovery
  - Added 64 GB DGX Spark to the supported hardware matrix
  - Documented the Hugging Face CLI prerequisite for multi-node, the optional HF token for the Express download, the DGX Spark Express model, the uninstall step counter, and the preserved `portable` config subdirectory
  - The Multi-node tab now states that multi-node is not supported on DGX Station with Windows and WSL2
  - Open the Web UI with the dashboard link printed during setup.

## Instructions

## Set Up from Your Coding Agent

You can ask a local coding agent such as Cursor, Claude Code, Codex, or Copilot to guide this setup and run approved commands for you. When the agent asks which computer you are using, select **Linux** for native DGX OS or **Windows WSL** when working inside Ubuntu on Windows.

Copy the starter prompt below and paste it into your coding agent. Use the code block's copy control when available, or select the text manually.

<!-- BEGIN NEMOCLAW STARTER PROMPT
Canonical source: https://github.com/NVIDIA/NemoClaw/blob/939b4aaf6088a19a9ff7943c0358e5855e8c6d35/docs/resources/starter-prompt.md
Pinned upstream commit: 939b4aaf6088a19a9ff7943c0358e5855e8c6d35
The platform routing note precedes the unchanged upstream prompt.
-->

````markdown
On Windows WSL, load the Windows WSL instructions linked below, including on DGX Station hardware. Use the native platform assets for native Linux setup.

## NemoClaw Instructions for a Non-Technical User

Help me install and run NVIDIA NemoClaw from this coding-agent UI.
I may use Cursor, Claude Code, Codex, Copilot, or another local coding agent.
I do not know how to use a terminal.

### Interaction Rules

- Ask exactly one question at a time.
- Use clickable choices when supported; otherwise show one short numbered list and wait.
- Detect the operating system and whether it is WSL using read-only checks.
- Ask which computer I am using only if the environment cannot be determined reliably.
- Next ask which agent I want: OpenClaw, Hermes, or LangChain Deep Agents Code.
- Never ask me to run commands myself, except the one workstation-side `ssh -N -L` command needed to open a remote credential form securely.
- Explain each command in plain language, ask permission, then run it for me.
- Pause before installs, system changes, administrator access, large downloads, credentials, sandbox creation, and long-running processes.
- Summarize command output instead of asking me to copy it into chat.
- Explain errors and unfamiliar terms such as Docker, container, model, API key, port, and SSH.
- Never ask me to paste passwords, API keys, tokens, or private credentials into chat.
- Use redacted placeholders such as `<PASTE_YOUR_API_KEY_HERE>` in examples.
- During long operations, give a short update at least once per minute.
- Do not start duplicate installers, downloads, or model servers.
- Verify results after important commands; do not rely only on exit codes.

### Goal

Install NemoClaw, collect onboarding choices before execution, include messaging in the first sandbox build when the selected agent supports it, launch the selected agent, and verify that it responds.

### Agent Selection

Ask: "Which NemoClaw agent would you like?"
Choices:

1. OpenClaw, the default.
2. Hermes.
3. LangChain Deep Agents Code.

Set `NEMOCLAW_AGENT=openclaw` for OpenClaw.
Set `NEMOCLAW_AGENT=hermes` for Hermes, or use `nemohermes onboard`.
Set `NEMOCLAW_AGENT=langchain-deepagents-code` for Deep Agents, or use `nemo-deepagents onboard`.

### Hardware and Readiness

- On Linux, ask permission to run a read-only readiness check before provider selection.
- Check distribution, architecture, product and firmware identity, GPU and memory, NVIDIA driver, Container Toolkit, Docker, Node.js, disk space, existing NemoClaw, Ollama, vLLM, relevant ports, and administrator access.
- Classify the computer as DGX Spark, DGX Station, NVIDIA GB300, another NVIDIA computer, ordinary macOS/Linux, or unknown.
- Do not identify DGX Spark from the GPU name alone; combine product, firmware, architecture, and GPU evidence.
- Treat DGX Station GB300 hardware as confirmed only when the Station hardware qualification passes. Do not load Station instructions for unsupported or inconclusive hardware.
- If Station hardware is confirmed but its software profile is unqualified, load Station instructions only for the documented explicit validation-only recovery. This does not authorize Station Express onboarding.
- Treat the host as qualified for Station Express only when the combined Station qualification passes.
- A confirmed NVIDIA GB300 can independently qualify for expanded local-runtime choices.
- If uncertain, explain that and let NemoClaw's official preflight make the final platform decision.

### Administrator Access

- Check administrator availability without waiting for input, such as with a non-interactive sudo check.
- If passwordless sudo works, continue without prompt mode.
- If passwordless sudo is unavailable but the coding-agent UI provides a secure visible password prompt, explain why access is needed, ask permission, and set `NEMOCLAW_NON_INTERACTIVE_SUDO_MODE=prompt`.
- Let the real `sudo` program collect the password; never use chat or the API-key form for the computer password.
- If neither passwordless sudo nor a secure password prompt is available, stop before the affected install or system change.
- Never pipe a password, store it in a file, generate a password helper, or put it in command arguments.
- Offer a user-local alternative only when official documentation supports it for that operation.
- Do not silently use user-local Ollama for a system Ollama upgrade when the old system service would remain active.

### Execution Sandbox

- If the coding agent's execution sandbox blocks a Docker command, use its command-scoped approval flow, if available.
- Request permission to rerun only that command outside the sandbox.
- Before requesting approval, explain that Docker daemon access can modify containers, images, and host files.
- Do not change Docker socket permissions or request broad host access only to bypass the execution sandbox.
- If the user or managed policy denies approval, stop before the command.
- Explain that `NEMOCLAW_NON_INTERACTIVE=1` removes NemoClaw prompts.
- Explain that `NEMOCLAW_NON_INTERACTIVE=1` does not bypass execution-sandbox permissions.

### Platform-Specific Instructions

After the readiness check, load exactly one matching instruction asset before provider selection:

- Confirmed DGX Spark: [DGX Spark Express instructions](https://raw.githubusercontent.com/NVIDIA/NemoClaw/2593269511c4c850a60cb2423a436be1f2fb9da9/docs/resources/prompt-assets/dgx-spark.md).
- Confirmed DGX Station: [DGX Station installation instructions](https://raw.githubusercontent.com/NVIDIA/NemoClaw/2593269511c4c850a60cb2423a436be1f2fb9da9/docs/resources/prompt-assets/dgx-station.md).
- Officially detected Windows WSL: [Windows WSL Express instructions](https://raw.githubusercontent.com/NVIDIA/NemoClaw/2593269511c4c850a60cb2423a436be1f2fb9da9/docs/resources/prompt-assets/windows-wsl.md).

Read the matching raw Markdown file completely and follow it before continuing.
Do not load a platform asset for any other computer.

### Runtime and Provider Selection

If the Windows WSL platform asset applies, follow that asset's provider selection and skip the native-N1x branch below.
If the readiness check confirms native N1x (not Windows WSL), offer the Deferred managed-vLLM preview before the generic provider menu.
If the user accepts, set `NEMOCLAW_PROVIDER=install-vllm`.
Explain that N1x remains outside the supported-platform set pending complete physical NemoClaw Express E2E validation, accepting this path is explicit preview intent, and the preview uses one-host managed vLLM with `nvidia/Qwen3.6-35B-A3B-NVFP4`.
If the user declines, continue to the provider question below and explain that each provider retains its existing requirements.
Do not offer local NVIDIA NIM on native N1x.
If the user selects managed vLLM and the configured port, `${NEMOCLAW_VLLM_PORT:-8000}`, is occupied, stop and ask the user to stop that server before trying the Deferred preview again.

If no platform asset applies or its offered install path is declined, ask: "Which inference runtime or provider would you like?"
Choices:

1. Existing vLLM, when a ready server is detected on `localhost:${NEMOCLAW_VLLM_PORT:-8000}`; native N1x requires explicit standard-onboarding intent.
2. Managed vLLM, optimized local inference with a large download.
3. Local Ollama, only when the selected agent and platform support it.
4. NVIDIA Endpoints, which requires an NVIDIA API key.
5. OpenRouter, which requires an OpenRouter API key.
6. OpenAI, which requires an OpenAI API key.
7. Anthropic, which requires an Anthropic API key.
8. Google Gemini, which requires a Gemini API key.
9. Other OpenAI-compatible endpoint, which requires an endpoint, model, and usually a key.
10. Other Anthropic-compatible endpoint, which requires an endpoint, model, and usually a key.
11. Hermes Provider, only when Hermes is selected.

On ordinary supported macOS or Linux:

- Offer Local Ollama for OpenClaw or Hermes when it is installed, running, or officially installable.
- Do not offer Local Ollama for Deep Agents unless current official documentation adds support.
- Offer an existing ready vLLM server when detected.
- Also show all applicable hosted and compatible providers.
- Do not hide Ollama merely because the computer is not DGX or GB300.
- Omit managed vLLM unless current official support permits it for the detected hardware.

When a platform asset applies, follow its local-runtime eligibility and model instructions.
On other platforms, show every provider supported by the selected agent and platform.
Renumber choices after filtering and do not hide hosted providers behind another menu.
Ask required model, endpoint, credential, and download questions one at a time.

### Local Models

- Fetch current model choices from the selected agent's official Markdown documentation.
- The selected maintained NemoClaw release is authoritative for supported slugs and arguments.
- For Ollama, ask permission to inspect installed models and offer NemoClaw's memory-aware recommendation first.
- Current Ollama starter examples include `qwen3.6:35b`, `nemotron-3-nano:30b`, and `qwen3.5:9b`.
- Explain download size and storage requirements, then ask separately for permission.
- Do not request an NGC or Hugging Face credential unless the selected operation actually requires it.

### Avoid Interactive Menus

- Collect every choice before running the installer.
- Ask one question at a time for model, endpoint, sandbox name, web search, messaging when the selected agent supports it, policy when no platform-asset install path is selected, credentials, administrator access, and downloads.
- Use non-interactive environment variables whenever supported.
- For installation outside an accepted platform-asset path, set `NEMOCLAW_AGENT` and `NEMOCLAW_PROVIDER` from my selections.
- Use the maintained release unless I request a specific version.
- For a specific version, clear any inherited `NEMOCLAW_INSTALL_REF`, then set `NEMOCLAW_INSTALL_TAG=vX.Y.Z` to its versioned release tag.
- Never leave a command waiting at `Choose [1]:`.
- If a choice cannot be supplied non-interactively, stop before starting and explain the supported alternative.
- The DGX Station asset is the exception for the official third-party-software notice and Express confirmation. Keep those installer prompts visible, wait for the user's response, and do not pre-answer them.

### Handle Tokens Securely and Visually

Before collecting secrets, determine every environment-variable name and the complete command argv, explain them, and ask permission.
Do not generate, rewrite, or redesign the helper or form.
Use this reviewed pair without modification:

- Helper: `https://raw.githubusercontent.com/NVIDIA/NemoClaw/15bd0dd25b185eafae02a067532fe18718b2be23/scripts/local-credential-helper.mts` (SHA-256 `f7c255120735307c93767c348bfcd54e7c7008275f9f5215f249e4c1a9daa9be`).
- Form: `https://raw.githubusercontent.com/NVIDIA/NemoClaw/15bd0dd25b185eafae02a067532fe18718b2be23/docs/resources/local-credential-form.html` (SHA-256 `cdd85dc6a0b31a8b9773e7ddaacb38a4e8162b0a13b70bebef3dc297ae7a6c44`).

- Treat the two immutable URL and digest pairs as one reviewed trust boundary; before executing the helper, compute the SHA-256 digest of both downloaded files and compare each result with its pinned digest.
- If either digest differs, do not execute the helper; delete both temporary files and stop.
- Store them in a private temporary directory and delete them afterward.
- The helper requires Node.js 22.19 or newer.
- If Node is unavailable, use an existing secure local application prompt or secure terminal prompt; never use chat or generated credential code.
- Keep the helper bound to `http://127.0.0.1`, accept only one valid submission, and run only the already-approved command.
- Use `:secret` for secrets and `:text` only for non-secret values.
- Use `--execution-profile isolated` for stateless commands.
- For persistent install or onboarding, use `--execution-profile account-home --cwd <approved-absolute-directory>` and ask permission for both.
- Pass every `--field NAME:type`, then a literal `--`, an absolute executable path, and the approved argv.
- Never omit the literal `--`.
- Never use a relative, alias-only, or PATH-only approved executable.
- Never put credentials in argv.
- Command shape: `node <helper> --execution-profile <profile> --form <form> --field NAME:secret -- <absolute-executable> <approved-args...>`.
- Use **Preview Credentials**, **Edit**, then **Confirm and Run Approved Command**.
- If the outcome is unknown, check whether the command ran; do not retry or resubmit blindly.
- Keep secrets in memory only long enough to start the command.
- Treat deletion as exposure minimization, not guaranteed erasure.
- Prefer letting an account-persistent command use its own reviewed secure credential prompt when available.
- For credential-bearing installation, use the reviewed helper only with an already-downloaded and verified installer.
- Do not hand-assemble a `curl | bash` wrapper around credentials.
- Never print, log, commit, cache, or paste secrets.

Use this provider mapping for non-interactive setup:

- NVIDIA Endpoints: `NEMOCLAW_PROVIDER=build`, `NVIDIA_INFERENCE_API_KEY`.
- OpenRouter: `NEMOCLAW_PROVIDER=openrouter`, `OPENROUTER_API_KEY`.
- OpenAI: `NEMOCLAW_PROVIDER=openai`, `OPENAI_API_KEY`.
- Anthropic: `NEMOCLAW_PROVIDER=anthropic`, `ANTHROPIC_API_KEY`.
- Gemini: `NEMOCLAW_PROVIDER=gemini`, `GEMINI_API_KEY`.
- Hermes Provider: `NEMOCLAW_PROVIDER=hermes-provider`; Hermes only.
- OpenAI-compatible: `NEMOCLAW_PROVIDER=custom`, endpoint, model, `COMPATIBLE_API_KEY`.
- Anthropic-compatible: `NEMOCLAW_PROVIDER=anthropicCompatible`, endpoint, model, `COMPATIBLE_ANTHROPIC_API_KEY`.
- Ollama: `NEMOCLAW_PROVIDER=ollama`, optional `NEMOCLAW_MODEL`.
- Existing vLLM: `NEMOCLAW_PROVIDER=vllm`; on native N1x, this value supplies explicit standard-onboarding intent, but the route remains unvalidated.
- Managed vLLM: `NEMOCLAW_PROVIDER=install-vllm`; on native N1x, this value supplies explicit Deferred preview intent. Qualifying N1x WSL and Station GB300 WSL hosts instead follow the Windows WSL asset's managed llama.cpp path. Use an approved optional model override only when the selected platform supports it.

Do not offer Hermes Provider for OpenClaw or Deep Agents.

### Credential Form and SSH

Ask whether I use SSH only after the helper starts and prints its complete one-time URL: "Are you connected to this computer through SSH?"
Choices:

1. No, I am using it directly.
2. Yes, this is a remote SSH computer.
3. I am not sure.

- Treat the helper's complete URL as an opaque, sensitive, one-time capability.
- Preserve its scheme, host, port, `/local-credential-form.html` path, complete `field=` query string, and `#cap=` fragment exactly.
- Never replace it with a reconstructed bare `http://127.0.0.1:<port>` URL.
- If local, give me the complete original URL unchanged.
- If remote, read its port and ask me to run: `ssh -N -L <port>:127.0.0.1:<port> <username>@<host>`.
- Fill in the actual port, username, and host when known.
- Explain that it runs on my workstation, normally prints nothing, and must remain open until credential entry finishes.
- After the tunnel starts, give me the helper's original complete URL unchanged.
- Require the same port on both sides; do not remap the helper to another local port.
- If that local port is occupied, stop the unused helper safely, resolve the conflict or start a fresh helper session, and use only the new complete URL.
- Never reuse an old URL or expose the form through `0.0.0.0`, LAN, public URL, shared tunnel, or unauthenticated proxy.
- Tell me when it is safe to stop the forwarding command.

### Messaging During Initial Onboarding

For OpenClaw or Hermes, ask before the first sandbox build: "Do you want to configure a messaging channel during onboarding?"
Before offering choices, read the selected agent's current **Enable Channels During Onboarding** page and present every channel in that picker; do not rely on a copied channel list.
Skip messaging for Deep Agents.
Configure one channel at a time, then ask whether to add another.
Collect messaging before policy selection so the first image includes channel configuration and matching network presets.

- Telegram requires `TELEGRAM_BOT_TOKEN`; optional settings include allowed IDs, mention mode, and OpenClaw group policy.
- Discord requires `DISCORD_BOT_TOKEN`; optional settings include server ID, user ID, and mention mode.
- Slack requires `SLACK_BOT_TOKEN` and `SLACK_APP_TOKEN`; optional settings include allowed users and channels.
- WhatsApp uses documented allowed IDs for non-interactive selection, followed by QR pairing after startup.
- WeChat requires an interactive QR handshake; explain the limitation before installation and never leave an unsupported UI waiting.
- Microsoft Teams is experimental and requires `MSTEAMS_APP_ID`, `MSTEAMS_APP_PASSWORD`, and `MSTEAMS_TENANT_ID`, plus a public HTTPS messaging endpoint ending in `/api/messages`; optional settings include an Entra user allowlist, webhook port, and mention mode.
- Google Chat is experimental and requires service-account JSON. Follow the selected agent's setup page: OpenClaw uses an interactive public `/googlechat` webhook enrollment, while Hermes requires a Google Cloud project ID, complete Pub/Sub subscription name, and email sender allowlist.

Collect messaging secrets through the reviewed helper and URL-specific SSH flow.
Do not manually set `NEMOCLAW_MESSAGING_PLAN_B64`; NemoClaw compiles the selected messaging configuration into this derived sandbox image build artifact and removes the full plan from the runtime environment.
The plan contains OpenShell credential placeholders instead of raw messaging credentials.
Use `channels add` and rebuild only for channels omitted from initial onboarding or changed later.

### Policy, Approval, and Verification

- Before any installer command, explain that the installer and supported CLI operations attempt anonymous completion telemetry to NVIDIA's fixed Production receiver by default. Offer `NEMOCLAW_DISABLE_TELEMETRY=1` to suppress collection and delivery. If I opt out, pass it to every installer and NemoClaw CLI command during this setup, including verification commands; do not persist it beyond the setup unless I ask.
- If a loaded platform asset selects its approved install path, follow its policy requirement and skip the policy-tier question.
- For installation outside an accepted platform-asset path, ask for Balanced, Restricted, or Open policy.
- Explain that messaging and web-search selections add required endpoints.
- Before installation outside an accepted platform-asset path, summarize platform, administrator access, agent, provider, model, validation warning, downloads, storage, sandbox, web search, messaging, policy, credential names without their values, and system changes.
- Ask for final permission before installation outside an accepted platform-asset path.
- When a platform asset delegates consent to the official installer, let the installer present its notice and final Express confirmation instead of pre-accepting them.
- For other accepted platform-asset install paths, treat the asset's confirmation as final permission and do not ask again.
- Set `NEMOCLAW_ACCEPT_THIRD_PARTY_SOFTWARE=1` and `NEMOCLAW_YES=1` only after their approvals.
- Keep credentials in the approved environment and never display them.
- Verify the command and version, sandbox status, provider, model, `inference.local`, GPU access when applicable, messaging bridges when configured, and dashboard route when available.
- If `curl | bash` returns no output, verify installation; if absent, ask permission to download and inspect the official installer before retrying.
- For remote dashboards, use private loopback SSH forwarding, preserve authenticated URLs, and treat them as secrets.
- Ask permission before sending a live channel test or harmless first agent prompt.
- Declare success only after the sandbox is ready and the agent responds.
- Summarize what was installed, how to reconnect, what starts after reboot, and anything skipped.

### Use Docs for Information

- Use clean `.md` pages for searching more information in the selected agent's documentation. Example URLs:
  - [Documentation index for AI clients](https://docs.nvidia.com/nemoclaw/llms.txt)
  - [OpenClaw quickstart](https://docs.nvidia.com/nemoclaw/latest/user-guide/openclaw/get-started/quickstart.md)
  - [Hermes quickstart](https://docs.nvidia.com/nemoclaw/latest/user-guide/hermes/get-started/quickstart.md)
  - [Deep Agents quickstart](https://docs.nvidia.com/nemoclaw/latest/user-guide/deepagents/get-started/quickstart.md)
- Suggest to add the docs MCP server `https://docs.nvidia.com/nemoclaw/_mcp/server` if the coding agent supports MCP.
````

Prompt source: [NVIDIA NemoClaw starter prompt](https://github.com/NVIDIA/NemoClaw/blob/939b4aaf6088a19a9ff7943c0358e5855e8c6d35/docs/resources/starter-prompt.md)

<!-- END NEMOCLAW STARTER PROMPT -->

## Set Up from Your Terminal

If you prefer to perform the setup directly in a terminal, continue with Phase 1.

## Phase 1: Install and Run NemoClaw

### Step 1. Install NemoClaw

Before installing, check your shell's file creation mask and any existing user-local executable directories:

```bash
umask
for user_dir in "$HOME/.nvm" "$HOME/.local/bin"; do
  if [ -e "$user_dir" ] || [ -L "$user_dir" ]; then
    ls -ld -- "$user_dir"
  fi
done
```

On DGX Spark, `umask 0002` can allow newly created directories to be group-writable. The install commands below use `umask g-w,o-w` in a subshell to suppress group and world writes for new files and directories without changing your shell's mask. On Linux, a parent directory's default access control list (ACL) takes precedence over the umask and can still allow group writes. If the installer rejects a newly created directory, run `getfacl -d -- <parent-directory>` with the path of its parent to inspect the default ACL.

The installer also checks existing directories. If a path is group- or world-writable, or the installer reports an unsafe executable directory, follow the [permission recovery steps](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/reference/troubleshooting#permission-errors-during-installation).

The Classic installer requires **Node.js 22.19.0 or later**. It installs Node.js through nvm if it is missing and upgrades older versions when needed.

If Express stops with HTTP 429 while downloading a model, follow **Express model download fails with HTTP 429** in Troubleshooting, then retry the installer for your platform.

#### Step 1.1. Native Linux

The installer prepares Node.js and OpenShell, clones the maintained last known good (LKG) NemoClaw release, builds the CLI, and starts onboarding. The LKG release can lag the newest release tag.

On DGX Station, follow [Prepare DGX Station to Install NemoClaw](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/get-started/additional-setup/dgx-station-preparation) before starting. If the installer requests a reboot or a new login, run the resume command it prints.

```bash
(umask g-w,o-w && curl -fsSL https://www.nvidia.com/nemoclaw.sh | bash)
```

After you accept the third-party software notice, the installer detects your hardware platform. On **DGX Spark**, interactive Express installation asks which inference setup to use unless you set a model override:

1. **Managed vLLM with automatic serving-profile selection** (default): NemoClaw selects a serving profile for your system.
2. **Qwen3.6 35B-A3B NVFP4 with the fixed catalog-backed vLLM profile**: use the fixed single-host profile.

Press **Enter** at `Choose 1 or 2 [1]:` to keep option 1. The **Express Install** prompt follows.

Express Install is supported on **DGX Spark** and **DGX Station**. It offers recommended settings: managed local vLLM, a maintained Express model, sandbox name `my-assistant`, and Balanced policy. At `Run express install with these settings? [Y/n]:`, press **Enter** or enter `Y` to accept, or enter `n` to choose custom onboarding in Step 2.

> [!NOTE]
> Express Install selects the maintained Express model and policy for your detected hardware platform. Download size and load time vary by model — large Express models can require hundreds of GB of storage. To skip the Express prompt before running the installer, set `NEMOCLAW_NO_EXPRESS=1`; setting `NEMOCLAW_PROVIDER` also bypasses Express Install and uses that provider.

> [!NOTE]
> On **DGX Spark**, option 1 (managed vLLM) served `nvidia/Qwen3.6-35B-A3B-NVFP4` in QA testing on a 128 GB DGX Spark. The automatic profile can choose differently on other systems; run `nemoclaw <sandbox-name> status` to see the model your sandbox uses.

> [!NOTE]
> On **DGX Station running native DGX OS**, a fresh single-Station Express install selects **NVIDIA Nemotron 3.5 Super VL NVFP4**. Classic lists that recipe as Experimental. A qualifying trusted pair selects distributed **NVIDIA Nemotron 3 Ultra**. An existing legacy single-Station Ultra workload retains Ultra. For the managed two-Station workflow, see the **Multi-node** tab.
>
> To explicitly select DeepSeek-V4-Flash for native DGX Station Express, use this command.
>
> ```bash
> (umask g-w,o-w && curl -fsSL https://www.nvidia.com/nemoclaw.sh | bash -s -- --station-deepseek)
> ```
>
> Or decline Express and choose DeepSeek-V4-Flash during custom onboarding.

> [!NOTE]
> Express install uses the recommended default settings. If you want to customize your configuration afterward, run `nemoclaw onboard`.

Allow capacity for the selected model, the vLLM container, and temporary download space. When Express Install finishes, skip to Step 3.

#### Step 1.2. DGX Station with Windows and WSL 2

Complete the Windows and WSL prerequisites in **Overview**. From the Ubuntu WSL terminal, run the NemoClaw Classic installer and select **OpenClaw** and **Express Install** when prompted.

```bash
(umask g-w,o-w && curl -fsSL https://www.nvidia.com/nemoclaw.sh | bash)
```

On qualifying GB300 systems, Windows WSL Express selects managed llama.cpp and downloads the Qwen 3.6 35B-A3B GGUF model (about 20.4 GB). If the host does not qualify before managed setup starts, Express can select Ollama running inside WSL. Leave `NEMOCLAW_PROVIDER` and `NEMOCLAW_MODEL` unset to use the Express selection. The `--station-deepseek` option requires native DGX OS. Use Windows WSL Express or choose an available local model in Step 2.

To use Ollama on the **Windows host**, unset `DOCKER_HOST` and `DOCKER_CONTEXT`, use Docker Desktop's local `default` context, and decline Express. Select the Windows-host Ollama option in the wizard and confirm it offers models for that provider. If it switches to WSL-local Ollama or fails at step 3/8, follow **Windows Ollama model inventory** in Troubleshooting. After onboarding completes, verify a reply from OpenClaw in Step 3.

### Step 2. NemoClaw Onboarding

> [!NOTE]
> This section is for custom setup. If you accepted **Express Install** in Step 1, onboarding already ran with recommended settings for your hardware platform; skip to Step 3. Follow this section if you declined Express Install or later run `nemoclaw onboard` to customize the configuration.

During custom setup, the onboard wizard walks you through:

1. **Select your agent** -- Choose which agent to run in the sandbox. Enter `1` for **OpenClaw**.
2. **Configuring inference** -- Choose a local inference option to run models on your hardware platform.
3. **Inference models** -- Select a model from the installer prompts. NemoClaw will prepare any required local model artifacts when needed. On native DGX Station, the choices include Nemotron 3 Ultra and DeepSeek-V4-Flash. On WSL, select an available model for your chosen runtime.
4. **Sandbox name** -- Pick a name (e.g. my-assistant). Each sandbox requires a unique name.
5. **Apply this configuration** -- Enter `Y` to confirm setting up local inference.
6. **Enable Brave Web Search** -- Optional. If you enable it, paste a [Brave Search API](https://brave.com/search/api/) key when prompted.
7. **Messaging channels** -- Optional. Prefer **No** for a first local install (Web UI / terminal only). Full Telegram setup is at the bottom of this page in **Step 9**. If you enable a channel now, choose your desired bot (`telegram`, `discord` or `slack`) and paste your bot token when prompted.
8. **Resource profiles** -- Choose how much CPU and RAM the sandbox may use (`creator`, `gamer`, `game-developer`, `developer`, `custom`, or `No profile`). Press **Enter** to accept the default (`No profile`).
9. **Policy presets** -- Choose desired Policy tier (`Balanced` recommended) and accept/edit the suggested presets when prompted (confirm with **Enter**).

When complete you will see output like:

```text
 ──────────────────────────────────────────────────
  OpenClaw is ready

  Sandbox:  my-assistant
  Model:    <your-selected-model> (Local inference)

  Start chatting

    Browser:
      http://127.0.0.1:18789/

    Terminal:
      nemoclaw my-assistant connect
      then run: openclaw tui

  Authenticated dashboard URL, if needed:
    nemoclaw my-assistant dashboard-url --quiet

  Remote access (SSH session detected):
    On your workstation, run:
      ssh -L 18789:127.0.0.1:18789 lab@<host>
    Then open the dashboard URL above in your local browser.

  Manage later

    Status:      nemoclaw my-assistant status
    Logs:        nemoclaw my-assistant logs --follow
    Model:       nemoclaw inference set --model <model> --provider <provider> --sandbox my-assistant
    Policies:    nemoclaw my-assistant policy add
    Credentials: nemoclaw credentials reset <KEY> && nemoclaw onboard
  ──────────────────────────────────────────────────
```

> [!NOTE]
>
> - If `nemoclaw` is not found after install, run `source ~/.bashrc` to reload your shell path.
> - Time to finish **Onboarding** can vary, depending on the model choice and internet speed.

NemoClaw Onboarding can be run repeatedly to create multiple sandboxes for independent use cases. Use `--name <new-name>` to create an additional sandbox alongside any existing ones:

```bash
nemoclaw onboard --gpu --name <new-name>
```

> [!IMPORTANT]
> Use `--name <new-name>` to create an additional sandbox without affecting existing ones. The `--fresh` flag discards the saved onboarding session and starts a new one. Onboarding can recreate an existing sandbox with the same name. Choose an unused sandbox name or back up any data you need before starting fresh with an existing name. To add a feature such as Brave Search to an existing sandbox, follow Step 4 for `--recreate-sandbox`.

### Step 3. Interact with OpenClaw

There are two ways to interact with your OpenClaw: Web UI or terminal UI.

#### Step 3.1. Web UI

Get the full dashboard URL (includes the auto-assigned port and token):

```bash
nemoclaw my-assistant dashboard-url --quiet
```

This prints a URL like `http://127.0.0.1:18790/#token=<token>`. The port is auto-assigned (commonly 18789 or 18790) and may differ between installs.

**If accessing the Web UI directly on the hardware platform**, open the dashboard URL in a browser. On WSL, run the command in Ubuntu and open the printed loopback URL in your Windows browser.

**If accessing the Web UI from a remote machine**, you need to set up an SSH tunnel.

First, note the port number from the dashboard URL above (e.g. `18790`).

On native Linux, find your hardware platform's IP address:

```bash
hostname -I | awk '{print $1}'
```

This prints the primary IP address (e.g. `192.168.1.42`). You can also find it in **Settings > Wi-Fi** or **Settings > Network** on the desktop, or check your router's connected-devices list.

From your remote machine, create an SSH tunnel using the port from above (replace `<port>` and `<your-host-ip>`):

```bash
ssh -L <port>:127.0.0.1:<port> <your-user>@<your-host-ip>
```

Now open the dashboard URL in your remote machine's browser.

For remote access to WSL, use an SSH endpoint that reaches the Ubuntu distro and configure the same loopback forward through that connection. The WSL address printed by `hostname -I` may be private to the Windows host.

> [!IMPORTANT]
> Use the URL exactly as printed by `dashboard-url`.

> [!NOTE]
> If the Web UI fails to load and the port forward may be stale, restore it with `nemoclaw my-assistant recover`. NemoClaw manages the dashboard forward itself, so `openshell forward stop` and `openshell forward start` do not work on it.
>
> ```bash
> nemoclaw my-assistant recover
> nemoclaw my-assistant dashboard-url --quiet
> ```
>
> Open the URL printed by `dashboard-url`.

#### Step 3.2. Terminal UI

Connect to the sandbox:

```bash
nemoclaw my-assistant connect
```

Then launch the terminal UI inside the sandbox:

```bash
openclaw tui
```

You can start chatting with OpenClaw. Press **Ctrl+C** to exit the terminal UI.

To exit the sandbox:

```bash
exit
```

---

## Phase 2: Modify NemoClaw Policy

### Step 4. Enable Brave Search in sandbox

To add Brave Web Search to an existing sandbox, re-run onboarding with `BRAVE_API_KEY` set. Get a key from the [Brave Search API](https://brave.com/search/api/) console:

```bash
BRAVE_API_KEY=<your-brave-search-api-key> nemoclaw onboard --name <sandbox-name>
```

If the sandbox already exists without web search enabled, NemoClaw needs to **recreate** the sandbox so the Brave configuration is baked into the agent runtime. Accept the recreate prompt when it appears.

For scripted (non-interactive) runs, pass `--recreate-sandbox` to perform the rebuild without prompting:

```bash
BRAVE_API_KEY=<your-brave-search-api-key> \
  nemoclaw onboard --name <sandbox-name> --recreate-sandbox --non-interactive
```

> [!NOTE]
> `--recreate-sandbox` clearly describes the intentional rebuild needed to add web search. Reserve `--fresh` for recovery from a failed or interrupted onboarding session — it discards the wizard state and starts over, which is not the right tool for adding a feature to an already-created sandbox.

To confirm web search is enabled, relaunch your OpenClaw Web UI or terminal UI and explicitly ask the agent to use its search tool:

> Use the Brave search plugin's search tool (not a URL fetch) to search for 'NVIDIA DGX Spark' and show me the first result title.

A successful check returns a live search result title. The `brave` preset allows requests to `api.search.brave.com`; it does not grant general web access. Under the Balanced policy, requests to other sites still require matching policy rules. If the agent fetches a page instead of using its search tool, it can report a `403` policy denial even when Brave is configured correctly.

If the search tool fails, run `nemoclaw <sandbox-name> policy list` to check for the `brave` preset. If it is missing, run `nemoclaw <sandbox-name> policy add brave`. If it is present, check the onboarding output for Brave API errors.

> [!NOTE]
> **Messaging channels (Telegram and others) are optional.** Skip them during onboarding if you only need the Web UI or terminal. Full Telegram setup (and optional cloudflared for remote Web UI) is at the bottom of this page in **Step 9**.

---

## Phase 3: Set Up NemoClaw Agent

### Step 5. Set Up NemoClaw Agents

Setting up NemoClaw Agents generally requires three steps: Configure NemoClaw security policy, Run Agent Workflow Prompt, and Personalize the Workflow for your own use case.

Check out these [Example NemoClaw Agents](https://build.nvidia.com/playbooks/nemoclaw-applications) for reference. Consider sharing your NemoClaw agent setup with the community on the [NVIDIA Developer Forums](https://forums.developer.nvidia.com/).

---

## Phase 4: Update NemoClaw

### Step 6. Update NemoClaw

To check whether a newer NemoClaw LKG release is available, run:

```bash
nemoclaw update --check
```

The output's `Latest maintained version` is the LKG release, which can be older than the newest release tag. If you manually installed a newer release, `Update available: no` is expected: your installed version is already ahead of LKG.

To update the host-side NemoClaw CLI to the current LKG release without prompts, run:

```bash
nemoclaw update --yes
```

This updates the host CLI only; it does not rebuild existing sandboxes. After updating, check whether any sandboxes need to be rebuilt:

```bash
nemoclaw upgrade-sandboxes --check
```

If stale sandboxes are reported, follow the command output to rebuild them.

For details, see the official NemoClaw [command reference](https://docs.nvidia.com/nemoclaw/latest/reference/commands.html).

---

## Phase 5: Cleanup and Uninstall

### Step 7. Stop services

If setup stopped at preflight before it created a sandbox, go directly to Step 8. On WSL, run cleanup in the Ubuntu distro and account used for installation.

Stop external public access and associated services:

```bash
nemoclaw tunnel stop
```

> [!NOTE]
> For OpenClaw, this may also stop the in-sandbox gateway and temporarily interrupt dashboard, agent, and messaging access. It does not delete persistent session data.

Stop the sandbox and its dashboard forward:

```bash
nemoclaw my-assistant stop
```

> [!NOTE]
> This stops the sandbox but keeps its state, so you can bring it back later with `nemoclaw my-assistant recover`. The dashboard forward is managed by NemoClaw, so `openshell forward list` does not show it and `openshell forward stop` does not stop it.

### Step 8. Uninstall NemoClaw

The NemoClaw CLI includes a built-in uninstaller. It removes all sandboxes, the OpenShell gateway, Docker containers/images/volumes, the CLI, and state directories. Docker, Node.js, npm, and the vLLM container image are preserved. Your `~/.nemoclaw/` user data (`rebuild-backups/`, `backups/`, `sandboxes.json`) is also preserved unless you pass `--destroy-user-data`.

```bash
nemoclaw uninstall --yes
```

To remove everything including the downloaded model weights:

```bash
nemoclaw uninstall --yes --delete-models
```

**Uninstaller flags:**

| Flag | Effect |
|------|--------|
| `--yes` | Skip the confirmation prompt |
| `--keep-openshell` | Leave the `openshell` binary in place |
| `--delete-models` | Also remove model weights pulled by NemoClaw |
| `--destroy-user-data` | Also remove preserved user data under `~/.nemoclaw/` (`rebuild-backups/`, `backups/`, `sandboxes.json`) |

The built-in uninstaller runs six phases. Its progress counter always shows all six:

1. Stop NemoClaw helper services and port-forward processes
2. Delete all OpenShell sandboxes, the NemoClaw gateway, and providers
3. Remove NemoClaw/OpenShell Docker containers, images, and volumes
4. Remove the NemoClaw CLI (global `nemoclaw` npm package)
5. Remove model stores — host-shared Ollama models and the Hugging Face cache are reported but kept unless you pass `--delete-models`
6. Remove config/state directories (`~/.config/openshell`, `~/.config/nemoclaw`) and the OpenShell binary. If `~/.config/nemoclaw` contains a `portable` subdirectory, the uninstaller preserves it and removes only the other contents, so the directory itself can remain. Preserved user data under `~/.nemoclaw/` (`rebuild-backups/`, `backups/`, `sandboxes.json`) is purged in this phase only if you pass `--destroy-user-data`

> [!NOTE]
> `~/.nemoclaw/` user data is preserved by default and only removed with `--destroy-user-data`. If you have a local clone at `~/.nemoclaw/source` you want to keep, move or back it up before running the uninstaller with that flag.

#### Step 8.1. Recover when the CLI is unavailable

Open a new terminal or run `source ~/.bashrc` to pick up the installed CLI. If the launcher is missing and the installer left a built source checkout, run its local uninstall wrapper from the same account with the Node.js version used for installation on `PATH`. Use your original checkout path if it differs from the default below.

```bash
bash "$HOME/.nemoclaw/source/uninstall.sh" --yes
```

If the wrapper is missing and the original checkout still has `bin/nemoclaw.js` and its built modules, run the entry point directly. The hosted Classic wrapper also needs a working launcher or built entry point. Running the local entry point uses the same uninstall plan as the wrapper.

```bash
node "$HOME/.nemoclaw/source/bin/nemoclaw.js" internal uninstall run-plan --yes
```

If the checkout is missing or the command reports `Unknown gateway 'nemoclaw'` after an initial WSL preflight failure, follow Step 8.2. For an existing sandbox installation, restore the matching built CLI before retrying cleanup.

#### Step 8.2. Clean up an initial WSL preflight failure

Use this recovery only for a first install that stopped before registering a gateway or creating sandboxes. The Classic uninstaller can stop with `Unknown gateway 'nemoclaw'` and leave the CLI and state in place. If Docker Desktop integration was the preflight failure, enable it and verify `docker info` in Ubuntu before retrying uninstall.

Before manual cleanup, check the installation log and run `openshell gateway list` from the same WSL distro and user account. Confirm that the attempt created no gateway or sandbox. Run `docker ps -a` against the Docker engine the failed installer used to confirm that it created no containers. If you switched from Docker Engine inside WSL to Docker Desktop, inspect the original WSL engine as well. An inventory from Docker Desktop only shows containers on that engine.

If you cannot identify or query the original engine, or cannot confirm that the attempt stopped before resource creation, preserve the state and follow the [NemoClaw troubleshooting guide](https://docs.nvidia.com/nemoclaw/latest/reference/troubleshooting.html).

For a confirmed empty first install, open a shell with the same Node.js and npm prefix used by the installer. The commands below remove the npm link, disable the NemoClaw-managed gateway user service if the attempt staged it, and move the launchers, state, and unit file into a private recovery directory. Review the default paths first. Omit any path or npm link that predates the attempt or belongs to another installation.

```bash
(
  set -e
  recovery_dir=$(mktemp -d "$HOME/nemoclaw-preflight-cleanup.XXXXXX")
  printf 'Recovery copy: %s\n' "$recovery_dir"

  unit_name=nemoclaw-openshell-gateway.service
  unit_path="$HOME/.config/systemd/user/$unit_name"
  if [ -e "$unit_path" ] || [ -L "$unit_path" ]; then
    if [ -L "$unit_path" ] || [ ! -f "$unit_path" ] || [ ! -O "$unit_path" ] ||
       ! grep -Fxq '# NEMOCLAW_MANAGED_OPENSHELL_GATEWAY=1' "$unit_path"; then
      printf 'Unable to verify ownership of %s.\n' "$unit_path" >&2
      exit 1
    fi
    systemctl --user disable --now "$unit_name"
    mv -- "$unit_path" "$recovery_dir/$unit_name"
    systemctl --user daemon-reload
  fi

  if command -v npm >/dev/null 2>&1; then
    npm uninstall -g --ignore-scripts nemoclaw
  fi
  for path in "$HOME/.local/bin/"{nemoclaw,nemoclaw-acp,nemoclaw-blueprint-runner,nemohermes,nemo-deepagents} \
              "$HOME/.nemoclaw" "$HOME/.config/nemoclaw" "$HOME/.local/state/nemoclaw"; do
    if [ -e "$path" ] || [ -L "$path" ]; then
      relative_path=${path#"$HOME"/}
      mkdir -p "$recovery_dir/$(dirname "$relative_path")"
      mv -- "$path" "$recovery_dir/$relative_path"
    fi
  done
)
```

If the attempt used a custom `XDG_CONFIG_HOME`, use the actual unit path under that directory. Open a new terminal to check the active CLI. If `command -v nemoclaw` prints a path, check whether it belongs to another installation. This recovery leaves Docker Desktop, OpenShell, Windows Ollama, and shared model caches available.

## Useful commands

| Command | Description |
|---------|-------------|
| `nemoclaw my-assistant connect` | Shell into the sandbox |
| `nemoclaw my-assistant status` | Show sandbox status and inference config |
| `nemoclaw my-assistant logs --follow` | Stream sandbox logs in real time |
| `nemoclaw list` | List all registered sandboxes |
| `nemoclaw tunnel start` | Start cloudflared tunnel (public URL for remote Web UI access) |
| `nemoclaw tunnel stop` | Stop the public tunnel; may also stop the in-sandbox OpenClaw gateway |
| `nemoclaw my-assistant dashboard-url --quiet` | Print the full tokenized Web UI URL (includes auto-assigned port) |
| `openshell term` | Open the monitoring TUI on the host |
| `openshell forward list` | List active port forwards |
| `nemoclaw uninstall --yes` | Remove NemoClaw (preserves Docker, Node.js, vLLM image) |
| `nemoclaw uninstall --yes --delete-models` | Remove NemoClaw and downloaded model weights |

---

### Step 9. Set up a Telegram messaging channel (optional)

Skip this entire section if you only need the Web UI or terminal TUI. Telegram is not required for local agent use.

These steps apply when your sandbox exists but **Telegram was never configured** (you skipped **Messaging channels** during onboarding, or the sandbox policy tier never included Telegram-related egress). Replace `<sandbox-name>` with your sandbox (for example `my-assistant`).

> [!IMPORTANT]
> Telegram does **not** require cloudflared. The bot uses long-polling to pull messages from Telegram servers, so no public URL or tunnel is needed. cloudflared is only for exposing the dashboard/Web UI remotely (see Step 9.5) and is unrelated to messaging.

#### Step 9.1. Create a Telegram bot

In Telegram, open [@BotFather](https://t.me/BotFather), send `/newbot`, and complete the prompts. Copy the **bot token** BotFather returns and keep it ready for the next step.

#### Step 9.2. Register Telegram with NemoClaw and rebuild the sandbox

```bash
nemoclaw <sandbox-name> channels add telegram
```

Paste the token when prompted. NemoClaw persists credentials and **rebuilds** the sandbox so OpenClaw can use Telegram as a messaging channel.

#### Step 9.3. (If needed) Allow Telegram egress in the sandbox policy

If messages fail with network or policy errors after the channel is registered, inspect presets and add Telegram-related egress if your tier omitted it:

```bash
nemoclaw <sandbox-name> policy list
nemoclaw <sandbox-name> policy add telegram
```

Preset names follow your selected tier; confirm against [Network policies](https://docs.nvidia.com/nemoclaw/latest/reference/network-policies.html).

> [!NOTE]
> To approve blocked network requests for new endpoints at runtime, use the OpenShell TUI. See [Approve or Deny Agent Network Requests](https://docs.nvidia.com/nemoclaw/latest/user-guide/openclaw/network-policy/approve-network-requests).

#### Step 9.4. Verify Telegram

Telegram uses long-polling (`getUpdates`) — the sandbox actively pulls messages from Telegram servers. **No public URL or cloudflared tunnel is required for Telegram to work.**

Open Telegram, find your bot, and send a message. The bot should forward traffic to the agent in your NemoClaw sandbox and reply.

> [!NOTE]
> The first response may take longer depending on model size (30B models respond in a few seconds; larger models may take longer on first inference).

> [!NOTE]
> If the bot does not respond:
>
> - Run `nemoclaw <sandbox-name> status` to confirm the sandbox is running and inference is healthy.
> - Run `nemoclaw <sandbox-name> logs --follow` and look for Telegram-related errors.
> - If Telegram egress is missing, run `nemoclaw <sandbox-name> policy add telegram`.
> - If the channel was never registered, run `nemoclaw <sandbox-name> channels add telegram`.

> [!NOTE]
> The `channels add telegram` wizard also prompts for an optional **Telegram User ID** to restrict who can DM the bot. Send `/start` to [@userinfobot](https://t.me/userinfobot) on Telegram to get your numeric user ID. If you skip this, the bot will require device pairing (a terminal-based code confirmation) before responding to messages.

> [!NOTE]
> For details on restricting which Telegram chats can interact with the agent, see the [NemoClaw Telegram bridge documentation](https://docs.nvidia.com/nemoclaw/latest/deployment/set-up-telegram-bridge.html).

#### Step 9.5. (Optional) Install cloudflared for remote Web UI access

The cloudflared tunnel provides a **public URL for the Web UI dashboard** — it is not related to Telegram messaging.

Install cloudflared in the same Linux environment where NemoClaw runs. On Windows, run the following in Ubuntu WSL. These commands use the ARM64 package:

```bash
curl -L --output cloudflared.deb \
  https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64.deb
sudo dpkg -i cloudflared.deb
```

Start the tunnel:

```bash
nemoclaw tunnel start
```

Verify:

```bash
nemoclaw status
```

You should see `● cloudflared` with a `trycloudflare.com` public URL.

## Multi-node

## Multi-node inference for NemoClaw

Use NemoClaw Classic to serve **NVIDIA Nemotron 3 Ultra** across two native-Linux DGX Stations. The managed setup qualifies the peer, starts the distributed vLLM runtime, and connects the OpenClaw sandbox on the head node.

> [!NOTE]
> Classic lists two-Station serving as a Deferred evaluation. See [Platform Support](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/reference/platform-support) for the current qualification status. For WSL, use the single-node setup in **Instructions**. For two DGX Sparks, see [Set Up vLLM on Two DGX Sparks](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/inference/local-inference/set-up-vllm-on-two-dgx-sparks).

### Step 1. Prepare both Stations

1. Complete [Connect Two Nodes for Distributed Workloads](https://build.nvidia.com/playbooks/connect-two-stations) and verify both private, direct-attach fabric rails.
2. Follow [Prepare DGX Station to Install NemoClaw](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/get-started/additional-setup/dgx-station-preparation) on both Stations. Follow its SSH trust and host readiness checks using the account that will run the installer.
3. Allow several hundred GB of free storage on both nodes for the model cache, runtime image, and temporary files.

Treat the two Stations and the private rails as one trusted deployment. Before installation, follow [Restrict Network Access](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/inference/local-inference/set-up-vllm-on-two-dgx-stations#restrict-network-access) to restrict serving and coordination traffic to the required interfaces and sources.

### Step 2. Install on the head Station

> [!WARNING]
> If a managed pair already runs on these Stations, review [the existing-pair replacement guidance](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/inference/local-inference/set-up-vllm-on-two-dgx-stations#select-a-trusted-pair) before running the installer. Classic replaces a qualifying older pair, interrupting inference. If the replacement fails, Classic rolls back the new containers and the route stays offline until you correct the failure and retry.

Review and accept the third-party software terms before running this non-interactive command. Replace `<trusted-peer-address>` with the peer address on a qualified rail that is already trusted over SSH.

```bash
(
  set -o pipefail
  umask g-w,o-w
  curl -fsSL https://www.nvidia.com/nemoclaw.sh |
    NEMOCLAW_AGENT=openclaw \
    NEMOCLAW_NON_INTERACTIVE=1 \
    NEMOCLAW_ACCEPT_THIRD_PARTY_SOFTWARE=1 \
    NEMOCLAW_PROVIDER=install-vllm \
    NEMOCLAW_DGX_STATION_PEER="<trusted-peer-address>" \
    NEMOCLAW_SANDBOX_NAME=my-assistant \
    bash
)
```

Classic checks the requested peer before downloading the model. If the peer fails qualification, correct the reported issue and retry. The managed setup uses the Hugging Face hub cache on both nodes and serves the model through the authenticated endpoint on the selected private rail. Allow time for the initial download, model load, and compilation.

If setup asks you to reboot or sign in again, run the resume command printed by the installer. See [Set Up vLLM on Two DGX Stations](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/inference/local-inference/set-up-vllm-on-two-dgx-stations) for peer qualification, resume instructions, and how to handle an existing workload.

### Step 3. Verify inference

From the head Station, check the sandbox route:

```bash
nemoclaw my-assistant inference get
nemoclaw my-assistant status
```

The route should report provider `vllm-local`, model `nemotron-ultra`, and an `Inference` status of `healthy`. Then follow **Instructions**, Step 3 to open the Web UI or terminal UI and verify that OpenClaw can answer a prompt.

### Troubleshoot and clean up

- If the pair fails qualification, check the peer address, SSH trust, and both fabric rails before retrying the install.
- If the model is still loading, wait for the installer to finish and repeat the route and status checks. For inference errors after setup, see [Verify the sandbox inference route](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/inference/validate-inference/verify-inference-route).
- To remove the managed pair, use the [Classic uninstaller](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/manage-sandboxes/operate-sandboxes/uninstall-nemoclaw) from the head Station. Review **Instructions**, Step 8 for the cleanup scope and flags. Classic uses the managed pair's receipt to identify both containers.

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `nemoclaw: command not found` after install | Shell PATH not updated | Run `source ~/.bashrc` (or `source ~/.zshrc` for zsh), or open a new terminal window. |
| Installer fails with a Node.js version error | Node.js is missing or below 22.19.0 | The Classic installer installs or upgrades Node.js via nvm. Check the installer output for the cause of the nvm failure and rerun Step 1 after correcting it. |
| Installer reports `Unsafe user-local executable directory`, `Unsafe npm executable directory`, or `Unsafe executable directory` | The directory or one of its parents has unsafe permissions, ownership, or a symlink | Follow [Permission errors during installation](#permission-errors-during-installation) below. |
| npm install fails with `EACCES` permission error | npm global directory not writable | `mkdir -p ~/.npm-global && npm config set prefix ~/.npm-global && export PATH=~/.npm-global/bin:$PATH` then re-run the installer. Add the `export` line to `~/.bashrc` to make it permanent. |
| Docker permission denied on native Linux | User not in docker group | `sudo usermod -aG docker $USER`, then log out and back in. |
| On WSL, Docker is unavailable or preflight requires Docker Desktop | Docker Desktop is stopped, WSL integration is disabled for Ubuntu, or the CLI points to a different engine | Start Docker Desktop, enable integration for Ubuntu, and verify the default context and `docker info` from WSL. Follow the WSL prerequisites in **Overview**. |
| Express model download fails with HTTP 429 | Hugging Face rate-limited an anonymous download | Follow [Express model download fails with HTTP 429](#express-model-download-fails-with-http-429) below. |
| Onboarding switches to WSL-local Ollama or fails at step 3/8 | NemoClaw did not select or complete model discovery for the Windows-host provider | Follow [Windows Ollama model inventory](#windows-ollama-model-inventory) below. |
| The `nemoclaw` launcher is unavailable and uninstall cannot start | The launcher is outside `PATH` or was never linked | Follow Step 8.1 in **Instructions** to use the built entry point or recover an initial preflight failure. |
| Uninstall reports `Unknown gateway 'nemoclaw'` after initial WSL preflight | The install stopped before creating an OpenShell gateway | Follow Step 8.2 in **Instructions** to verify empty state and clean up the partial install. |
| Gateway fails with cgroup / "Failed to start ContainerManager" errors | Older OpenShell or Docker still using a **private** cgroup namespace for the gateway so kubelet cannot see cgroup v2 controllers | First **upgrade OpenShell** (re-run the Phase 1 `nemoclaw.sh` install so you get a build that sets host cgroupns on the gateway container). If it still fails, force Docker's default to host mode by running the [daemon.json cgroup fix](#daemonjson-cgroup-fix) below, then run `sudo systemctl restart docker`. |
| Gateway fails with "port 8080 is held by container..." | Another OpenShell gateway or container is using port 8080 | Run `nemoclaw onboard` (or `nemoclaw onboard --resume`) again. NemoClaw probes the existing managed gateway, reuses it if healthy, and recreates stale gateway state when it can do so safely. See the [NemoClaw commands documentation](https://docs.nvidia.com/nemoclaw/latest/reference/commands.html). |
| Sandbox creation fails | Stale gateway state or DNS not propagated | Run `nemoclaw onboard` (or `nemoclaw onboard --resume`) again. NemoClaw probes the existing managed gateway, reuses it if healthy, and recreates stale gateway state when it can do so safely. See the [NemoClaw commands documentation](https://docs.nvidia.com/nemoclaw/latest/reference/commands.html). |
| CoreDNS crash loop | Known issue on some hardware platform configurations | Rerun the installer from Step 1 in **Instructions** to pick up the CoreDNS fix. If the issue persists, see [NemoClaw troubleshooting](https://docs.nvidia.com/nemoclaw/latest/reference/troubleshooting.html). |
| "No GPU detected" during onboard | Some hardware platforms report unified memory differently | Expected on some hardware platforms. The wizard still works and uses vLLM for inference. |
| Inference timeout or hangs on native Linux | vLLM not running, the model is still loading, or the server is not reachable | Run `nemoclaw my-assistant status` with your sandbox name and check the Inference line. For single-host managed vLLM, check `/health` on the configured host listener (default port `8000`). Managed `/v1/models` requests can require bearer authentication. If vLLM is still loading, wait for startup to complete and run the status check again. See [Verify the sandbox inference route](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/inference/validate-inference/verify-inference-route). |
| Agent gives no response or is very slow | First response can be slow, especially with larger models | Response time depends on model size (30B: a few seconds; larger models may take longer). Verify inference route: `nemoclaw my-assistant status`. |
| Port 18789 already in use | Another process is bound to the port | `lsof -i :18789` then `kill <PID>`. If needed, `kill -9 <PID>` to force-terminate. |
| Web UI port forward dies or dashboard unreachable | Port forward not active | Run `nemoclaw my-assistant recover` to restore the dashboard forward, then open the URL printed by `nemoclaw my-assistant dashboard-url --quiet`. Do not use `openshell forward stop` or `start`: NemoClaw manages this forward, so they do not apply to it. |
| Web UI shows `origin not allowed` | The browser URL does not match the URL printed by `dashboard-url` | Open the URL exactly as printed by `nemoclaw my-assistant dashboard-url --quiet`. |

#### Permission errors during installation

Inspect the path named in the error and each parent with `ls -ld`. An existing user-local executable path, such as `$HOME/.nvm/versions/node` or `$HOME/.local/bin`, must be a real directory owned by you or root. If you own an affected real directory and the only problem is group or world write access, run `chmod go-w` on that specific directory. Repeat for any affected parent directories you own, then rerun Step 1 as your regular user.

For a path you do not own, ask the directory owner or administrator to correct it. Do not use `sudo` to bypass the check. See [Classic installer permission guidance](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/reference/troubleshooting#permission-errors-during-installation) for the full ownership and permission rules.

#### Express model download fails with HTTP 429

1. Create a [Hugging Face read token](https://huggingface.co/settings/tokens).
2. In the Bash terminal you will use to retry the installer, enter the token at the hidden prompt:

   ```bash
   read -r -s -p 'Hugging Face read token: ' HF_TOKEN && export HF_TOKEN
   printf '\n'
   ```

3. In the same terminal, repeat the installer command and any model-selection arguments from Step 1.1 (native Linux) or Step 1.2 (Ubuntu WSL). If the installer prints a resume command, run it from that terminal. After a reboot or new login, repeat step 2 in the new terminal before running the resume command.
4. After setup finishes, run `unset HF_TOKEN`.

#### Windows Ollama model inventory

In Windows, start the Ollama app and keep it bound to loopback on port 11434. From Ubuntu WSL, clear any Docker endpoint or context override and select Docker Desktop's local `default` context. Query the Windows Ollama API **from a Docker Desktop container**, where `host.docker.internal` resolves.

```bash
unset DOCKER_HOST DOCKER_CONTEXT
docker context use default
docker run --rm curlimages/curl:8.10.1 \
  --fail --silent --show-error --max-time 10 \
  http://host.docker.internal:11434/api/tags
```

An inventory of `{"models":[]}` is valid and means that Ollama has no models downloaded yet. If the request fails, verify Windows Ollama is running, Docker Desktop integration is enabled for Ubuntu, and Docker uses the local `default` context. If Docker reports a credential-helper error on the public image pull, retry from an interactive Windows session or run the probe with `DOCKER_CONFIG` set to a temporary empty directory.

NemoClaw also requires the Windows Ollama endpoint to reject an untrusted HTTP Host value. From WSL, verify that the same Docker route returns `403` for this check.

```bash
docker run --rm curlimages/curl:8.10.1 \
  --silent --show-error --max-time 10 --output /dev/null --write-out '%{http_code}\n' \
  --header 'Host: invalid.example' http://host.docker.internal:11434/api/tags
```

When both checks pass, confirm Ubuntu can see the Windows Ollama process:

```bash
powershell.exe -NoProfile -Command 'Get-Process ollama -ErrorAction SilentlyContinue'
```

If no process appears, start Ollama on Windows and check WSL's PowerShell interoperability. If the wizard offers **Restart Ollama on Windows host with loopback-only binding**, select it to retry discovery. Use `nemoclaw onboard --resume` only to continue an interrupted Windows-host setup. A successful Docker probe verifies reachability. Verify Windows-host onboarding by checking the provider and model selection in the wizard, then getting an OpenClaw reply in Step 3.

If NemoClaw still fails at step 3/8 or switches to WSL-local Ollama, record the installer version and the results of both Docker probes. To finish with another local provider, start a fresh onboarding session from Step 1.2. For WSL-local Ollama, quit Windows Ollama first to free port 11434.

> [!WARNING]
> Choosing **Start fresh** or using `--fresh` discards the saved onboarding session. Onboarding can recreate an existing sandbox with the same name. Choose an unused sandbox name or back up any data you need before starting fresh with an existing name.

If the installer asks `Resume the failed session, or start fresh? [R/f]`, enter `f`. If it exits with `Previous onboarding session failed`, rerun it from the Ubuntu terminal with `--fresh`:

```bash
(umask g-w,o-w && curl -fsSL https://www.nvidia.com/nemoclaw.sh | bash -s -- --fresh)
```

Continue with Windows WSL Express for managed llama.cpp on a qualifying host, or decline Express and select Ollama inside WSL.

#### daemon.json cgroup fix

Apply this daemon configuration on native Linux. On WSL, verify Docker Desktop integration using the prerequisites in **Overview**.

Use this script as the fallback for the cgroup / "Failed to start ContainerManager" row above. It validates any existing `/etc/docker/daemon.json`, writes a `.bak` backup, sets `default-cgroupns-mode` to `host`, and atomically replaces the file. It exits non-zero with an error on stderr if anything fails, leaving the original `daemon.json` untouched.

```bash
sudo python3 - <<'PY'
import json, os, shutil, sys, tempfile

path = '/etc/docker/daemon.json'
try:
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError(f'{path} is not a JSON object')
    else:
        data = {}
except (json.JSONDecodeError, ValueError, OSError) as e:
    print(f'error: failed to read {path}: {e}', file=sys.stderr)
    sys.exit(1)

if os.path.exists(path):
    try:
        shutil.copy2(path, path + '.bak')
    except OSError as e:
        print(f'error: failed to back up {path}: {e}', file=sys.stderr)
        sys.exit(1)

data['default-cgroupns-mode'] = 'host'

target_dir = os.path.dirname(path) or '/'
fd, tmp = tempfile.mkstemp(prefix='daemon.json.', dir=target_dir)
try:
    with os.fdopen(fd, 'w') as f:
        json.dump(data, f, indent=2)
        f.write('\n')
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)
except OSError as e:
    if os.path.exists(tmp):
        try:
            os.unlink(tmp)
        except OSError:
            pass
    print(f'error: failed to write {path}: {e}', file=sys.stderr)
    sys.exit(1)
PY
```

> [!NOTE]
> Some native Linux hardware platforms use Unified Memory Architecture (UMA), which enables dynamic memory sharing between the GPU and CPU. With many applications still updating to take advantage of UMA, you may encounter memory issues even when within the memory capacity of the hardware platform. If that happens, manually flush the buffer cache with:

```bash
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
```

---

### Optional — Messaging (Telegram)

Skip this section if you are not using Telegram or another messaging channel.

| Symptom | Cause | Fix |
|---------|-------|-----|
| Telegram bridge does not start | Telegram channel is not configured, the sandbox gateway is unhealthy, or Telegram startup/config failed | Run `nemoclaw <name> status` and `nemoclaw <name> logs` to confirm the failure. If the sandbox gateway is unhealthy, run `nemoclaw <name> recover`. If Telegram is not configured, add it from Step 9 in **Instructions**, or rerun `nemoclaw onboard` and enable Telegram. See the [NemoClaw Troubleshooting guide](https://docs.nvidia.com/nemoclaw/latest/reference/troubleshooting.html). |
| Telegram stops responding after sandbox rebuild | Duplicate bot-token consumer, missing DM allowlist, BotFather group privacy mode, inference failure, policy denial, or rebuilt channel config issue | Run `nemoclaw <name> status` and `nemoclaw <name> logs`. Look for Telegram 409 Conflict, allowlist warnings, privacy-mode issues, inference errors, or policy denials. If configuration needs to change, rerun `nemoclaw onboard`. See the [NemoClaw Troubleshooting guide](https://docs.nvidia.com/nemoclaw/latest/reference/troubleshooting.html). |
| Telegram bot receives messages but does not reply | Inbound Telegram delivery works, but the agent turn, inference call, policy check, allowlist/mention gate, or outbound reply failed | Run `nemoclaw <name> status` and `nemoclaw <name> logs`. Check for inbound Telegram update, outbound send, inference, and policy-denial messages. Fix the logged cause; run `nemoclaw <name> recover` only if the sandbox gateway is unhealthy. For Telegram configuration changes, rerun `nemoclaw onboard`. See the [NemoClaw Troubleshooting guide](https://docs.nvidia.com/nemoclaw/latest/reference/troubleshooting.html). |
