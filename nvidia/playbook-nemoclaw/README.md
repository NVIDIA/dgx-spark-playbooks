# Run NemoClaw with a Local LLM

> Build a local AI assistant in an OpenShell sandbox with vLLM inference and optional Telegram

## Table of Contents

- [Overview](#overview)
- [Instructions](#instructions)
  - [Interaction Rules](#interaction-rules)
  - [Goal](#goal)
  - [Agent Selection](#agent-selection)
  - [Hardware and Readiness](#hardware-and-readiness)
  - [Administrator Access](#administrator-access)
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
- [Multi-node](#multi-node)
  - [Step 1. Prerequisites](#step-1-prerequisites)
  - [Step 2. Verify the fabric](#step-2-verify-the-fabric)
  - [Step 3. Download and copy the model cache](#step-3-download-and-copy-the-model-cache)
  - [Step 4. Start the head container on node-1](#step-4-start-the-head-container-on-node-1)
  - [Step 5. Start the worker container on node-2](#step-5-start-the-worker-container-on-node-2)
  - [Step 6. Monitor startup without interrupting it](#step-6-monitor-startup-without-interrupting-it)
  - [Step 7. Validate the API, reasoning, and tool calls](#step-7-validate-the-api-reasoning-and-tool-calls)
  - [Step 8. Perform routine health checks](#step-8-perform-routine-health-checks)
  - [Step 9. Troubleshoot common failures](#step-9-troubleshoot-common-failures)
  - [Step 10. Stop or remove the deployment](#step-10-stop-or-remove-the-deployment)
  - [Related resources](#related-resources)
- [Troubleshooting](#troubleshooting)
  - [Optional — Messaging (Telegram)](#optional-messaging-telegram)

---

## Overview

## Basic idea

**NVIDIA NemoClaw** is an open-source reference stack that simplifies running OpenClaw always-on assistants more safely. It installs the **NVIDIA OpenShell** runtime — an environment designed for executing agents with additional security — and connects them to **local vLLM** inference on your hardware platform. A single installer command (`nemoclaw.sh`) handles Node.js, OpenShell, and the NemoClaw CLI; the **onboard** wizard (or **Express Install** when offered) then creates a sandboxed agent, optional **Brave Search**, optional **messaging channels** (Telegram, Discord, or Slack), and a **policy tier** with network presets.

By the end of this playbook you will have a working AI agent inside an OpenShell sandbox, reachable through the **Web UI** or **terminal TUI**, with inference routed to **local vLLM** on your hardware platform. You can optionally add **Telegram** (and optional **web search**) — all without exposing your host filesystem or network beyond what you explicitly allow in policy.

## What you'll accomplish

- Install **NemoClaw** with one command (`nemoclaw.sh`), which pulls Node.js, OpenShell, and the CLI as needed
- Complete **Express Install** (when offered) or walk through `nemoclaw onboard` with recommended settings
- Open the **Web UI** to interact with the agent
- Optionally enable **Brave Search** after onboarding
- Optionally set up **Telegram** (or another messaging channel) — see Instructions, optional section at the bottom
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
| **DGX Station** | DGX OS (Linux) | Large HBM + Grace DRAM | ✅ (dual-node fabric) |


## Prerequisites

**Hardware requirements**

- Supported hardware platform — see Supported hardware platforms matrix above
- Keyboard and monitor attached, or SSH access
- Sufficient storage for the model download, vLLM container, and temporary download space (large Express models can require hundreds of GB)
- DGX Station multi-node setup: validated fabric connectivity between nodes using [Connect Two Nodes for Distributed Workloads](https://build.nvidia.com/playbooks/connect-two-stations) (see the **Multi-node** tab)

**Software requirements**

- Fresh install of DGX OS with latest updates (or equivalent supported OS on your hardware platform)
- Docker installed and running
- Network access to download the NemoClaw installer, container images, and model weights

Verify your system before starting:

```bash
head -n 2 /etc/os-release
nvidia-smi
docker info --format '{{.ServerVersion}}'
```

Expected: Ubuntu 24.04 (or your platform's supported OS), a detected NVIDIA GPU, Docker 28.x+.

## Have ready before you begin

| Item | When you need it |
|------|------------------|
| **Telegram bot token** (optional) | Create with [@BotFather](https://t.me/BotFather) (`/newbot`). You can paste it during **onboarding** or when you run **`nemoclaw <sandbox> channels add telegram`** later. |
| **Brave Search API key** (optional) | From [Brave Search API](https://brave.com/search/api/) if you enable web search during onboarding, or to add it later by re-running onboarding with `BRAVE_API_KEY` set. |
| **Hugging Face access token** (DGX Station multi-node only) | Required to download gated models when following the **Multi-node** tab. |

## Find model recipes

NemoClaw uses **local vLLM** for inference. Express Install selects a maintained model for your hardware platform. Browse tested vLLM launch settings on [vLLM Recipes](https://recipes.vllm.ai/browse).

| Hardware platform | Browse recipes |
| ----------------- | -------------- |
| **DGX Spark**     | [recipes.vllm.ai — DGX Spark](https://recipes.vllm.ai/browse?panel=open&hw=dgx_spark_gb10) |
| **DGX Station**   | [recipes.vllm.ai — DGX Station](https://recipes.vllm.ai/browse?panel=open&hw=dgx_station_gb300) |

> [!NOTE]
> **Memory and storage determine what you can run.** Express Install is supported on DGX Spark and DGX Station. On DGX Station, Express recommends NVIDIA Nemotron 3 Ultra; DeepSeek-V4-Flash is also supported. Large models need substantially more storage and load time.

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
- **Last Updated:** 10/22/2026
  - Added 64 GB DGX Spark to the supported hardware matrix
  - Documented the Hugging Face CLI prerequisite for multi-node, the optional HF token for the Express download, the DGX Spark Express model, the uninstall step counter, and the preserved `portable` config subdirectory
  - The Multi-node tab now states that multi-node is not supported on DGX Station with Windows and WSL2
  - Open the Web UI with the dashboard link printed during setup.

## Instructions

## Set Up from Your Coding Agent

You can ask a local coding agent such as Cursor, Claude Code, Codex, or Copilot to guide this setup and run approved commands for you. When the agent asks which computer you are using, select **Linux**.

Copy the starter prompt below and paste it into your coding agent. Use the code block's copy control when available, or select the text manually.

<!-- BEGIN NEMOCLAW STARTER PROMPT
Canonical source: https://github.com/NVIDIA/NemoClaw/blob/522ad1ea9c479eb874e7a7eb33079de2be3919bd/docs/resources/starter-prompt.md
Pinned upstream commit: 522ad1ea9c479eb874e7a7eb33079de2be3919bd
Keep the prompt text unchanged when updating this synchronized block.
-->

````markdown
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

Use `NEMOCLAW_AGENT=hermes` or `nemohermes onboard` for Hermes.
Use `NEMOCLAW_AGENT=langchain-deepagents-code` or `nemo-deepagents onboard` for Deep Agents.

### Hardware and Readiness

- On Linux, ask permission to run a read-only readiness check before provider selection.
- Check distribution, architecture, product and firmware identity, GPU and memory, NVIDIA driver, Container Toolkit, Docker, Node.js, disk space, existing NemoClaw, Ollama, vLLM, relevant ports, and administrator access.
- Classify the computer as DGX Spark, DGX Station, NVIDIA GB300, another NVIDIA computer, ordinary macOS/Linux, or unknown.
- Do not identify DGX Spark from the GPU name alone; combine product, firmware, architecture, and GPU evidence.
- Classify a system as DGX Station when its firmware identifies a Station GB300 platform, or when its exact OEM model is documented by NVIDIA or the manufacturer as based on DGX Station architecture.
- A confirmed NVIDIA GB300 can independently qualify for expanded local-runtime choices.
- If uncertain, explain that and let NemoClaw's official preflight make the final platform decision.

### Administrator Access

- Check administrator availability without waiting for input, such as with a non-interactive sudo check.
- If passwordless sudo works, continue without prompt mode.
- If passwordless sudo is unavailable but the coding-agent UI provides a secure visible password prompt, explain why access is needed, ask permission, and set `NEMOCLAW_NON_INTERACTIVE_SUDO_MODE=prompt`.
- Let the real `sudo` program collect the password; never use chat or the API-key form for the computer password.
- If neither passwordless sudo nor a secure password prompt is available, stop before the affected install or system change.
- Never pipe a password, store it in a file, generate a password helper, or put it in command arguments.
- Offer a user-local alternative only when official documentation supports it for that exact operation.
- Do not silently use user-local Ollama for a system Ollama upgrade when the old system service would remain active.

### Platform-Specific Instructions

After the readiness check, load exactly one matching instruction asset before provider selection:

- Confirmed DGX Spark: [DGX Spark Express instructions](https://raw.githubusercontent.com/NVIDIA/NemoClaw/f3682a5be7069e58303d3345e682424d5c2453b2/docs/resources/prompt-assets/dgx-spark.md).
- Confirmed DGX Station: [DGX Station installation instructions](https://raw.githubusercontent.com/NVIDIA/NemoClaw/f3682a5be7069e58303d3345e682424d5c2453b2/docs/resources/prompt-assets/dgx-station.md).
- Officially detected Windows WSL: [Windows WSL Express instructions](https://raw.githubusercontent.com/NVIDIA/NemoClaw/f3682a5be7069e58303d3345e682424d5c2453b2/docs/resources/prompt-assets/windows-wsl.md).

Read the matching raw Markdown file completely and follow it before continuing.
Do not load a platform asset for any other computer.

### Runtime and Provider Selection

If no platform asset applies, or its offered install path is declined, ask: "Which inference runtime or provider would you like?"
Choices:

1. Existing vLLM, only when a ready server is detected on `localhost:8000`.
2. Managed vLLM, optimized local inference with a large download.
3. Local Ollama, only when the selected agent and platform support it.
4. NVIDIA Endpoints, which requires an NVIDIA API key.
5. OpenRouter, which requires an OpenRouter API key.
6. OpenAI, which requires an OpenAI API key.
7. Anthropic, which requires an Anthropic API key.
8. Google Gemini, which requires a Gemini API key.
9. Model Router, which requires an NVIDIA API key.
10. Other OpenAI-compatible endpoint, which requires an endpoint, model, and usually a key.
11. Other Anthropic-compatible endpoint, which requires an endpoint, model, and usually a key.
12. Hermes Provider, only when Hermes is selected.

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
- Never leave a command waiting at `Choose [1]:`.
- If a choice cannot be supplied non-interactively, stop before starting and explain the supported alternative.

### Handle Tokens Securely and Visually

Before collecting secrets, determine the exact environment-variable names and exact command argv, explain them, and ask permission.
Do not generate, rewrite, or redesign the helper or form.
Use this reviewed pair without modification:

- Helper: `https://raw.githubusercontent.com/NVIDIA/NemoClaw/dd61a307d7ddf7be99de8ff1e2678fb8ef42f8e6/scripts/local-credential-helper.mts` (SHA-256 `1a42bbe8dbc9003cb79d4e641b53760571aacd85293671aee97c09c0746fef33`).
- Form: `https://raw.githubusercontent.com/NVIDIA/NemoClaw/dd61a307d7ddf7be99de8ff1e2678fb8ef42f8e6/docs/resources/local-credential-form.html` (SHA-256 `5512a256e0ad7c63a26ab82cf4f5924e98652097172ab8a5dc9d9358dd4f6ae8`).

- Treat the two immutable URL and digest pairs as one reviewed trust boundary; before executing the helper, compute the SHA-256 digest of both downloaded files and compare each result with its pinned digest.
- If either digest differs, do not execute the helper; delete both temporary files and stop.
- Store them in a private temporary directory and delete them afterward.
- The helper requires Node.js 22.19 or newer.
- If Node is unavailable, use an existing secure local application prompt or secure terminal prompt; never use chat or generated credential code.
- Keep the helper bound to `http://127.0.0.1`, accept only one valid submission, and run only the already-approved command.
- Use `:secret` for secrets and `:text` only for non-secret values.
- Use `--execution-profile isolated` for stateless commands.
- For persistent install or onboarding, use `--execution-profile account-home --cwd <approved-absolute-directory>` and ask permission for both.
- Pass every `--field NAME:type`, then a literal `--`, an absolute executable path, and the exact approved argv.
- Never omit the literal `--`.
- Never use a relative, alias-only, or PATH-only approved executable.
- Never put credentials in argv.
- Command shape: `node --experimental-strip-types <helper> --execution-profile <profile> --form <form> --field NAME:secret -- <absolute-executable> <approved-args...>`.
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
- Model Router: `NEMOCLAW_PROVIDER=routed`, `NVIDIA_INFERENCE_API_KEY`.
- OpenAI-compatible: `NEMOCLAW_PROVIDER=custom`, endpoint, model, `COMPATIBLE_API_KEY`.
- Anthropic-compatible: `NEMOCLAW_PROVIDER=anthropicCompatible`, endpoint, model, `COMPATIBLE_ANTHROPIC_API_KEY`.
- Ollama: `NEMOCLAW_PROVIDER=ollama`, optional `NEMOCLAW_MODEL`.
- Existing vLLM: `NEMOCLAW_PROVIDER=vllm`.
- Managed vLLM: `NEMOCLAW_PROVIDER=install-vllm`; use an approved optional model override only when the selected platform supports it.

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
Choices: No, Telegram, Discord, Slack, WhatsApp, WeChat (experimental).
Skip messaging for Deep Agents.
Configure one channel at a time, then ask whether to add another.
Collect messaging before policy selection so the first image includes channel configuration and matching network presets.

- Telegram requires `TELEGRAM_BOT_TOKEN`; optional settings include allowed IDs, mention mode, and OpenClaw group policy.
- Discord requires `DISCORD_BOT_TOKEN`; optional settings include server ID, user ID, and mention mode.
- Slack requires `SLACK_BOT_TOKEN` and `SLACK_APP_TOKEN`; optional settings include allowed users and channels.
- WhatsApp uses documented allowed IDs for non-interactive selection, followed by QR pairing after startup.
- WeChat requires an interactive QR handshake; explain the limitation before installation and never leave an unsupported UI waiting.

Collect messaging secrets through the reviewed helper and exact-URL SSH flow.
Do not manually set `NEMOCLAW_MESSAGING_CHANNELS_B64`; let NemoClaw generate it.
Use `channels add` and rebuild only for channels omitted from initial onboarding or changed later.

### Policy, Approval, and Verification

- If a loaded platform asset selects its approved install path, follow its policy requirement and skip the policy-tier question.
- For installation outside an accepted platform-asset path, ask for Balanced, Restricted, or Open policy.
- Explain that messaging and web-search selections add required endpoints.
- Before installation outside an accepted platform-asset path, summarize platform, administrator access, agent, provider, exact model, validation warning, downloads, storage, sandbox, web search, messaging, policy, credential names without their values, and system changes.
- Ask for final permission before installation outside an accepted platform-asset path.
- For an accepted platform-asset install path, treat the asset's confirmation as final permission and do not ask again.
- Set `NEMOCLAW_ACCEPT_THIRD_PARTY_SOFTWARE=1` and `NEMOCLAW_YES=1` only after their approvals.
- Keep credentials in the approved environment and never display them.
- Verify the command and version, sandbox status, provider, model, `inference.local`, GPU access when applicable, messaging bridges when configured, and dashboard route when available.
- If `curl | bash` returns no output, verify installation; if absent, ask permission to download and inspect the official installer before retrying.
- For remote dashboards, use private loopback SSH forwarding, preserve authenticated URLs exactly, and treat them as secrets.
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

Prompt source: [NVIDIA NemoClaw starter prompt](https://github.com/NVIDIA/NemoClaw/blob/522ad1ea9c479eb874e7a7eb33079de2be3919bd/docs/resources/starter-prompt.md)

<!-- END NEMOCLAW STARTER PROMPT -->

## Set Up from Your Terminal

If you prefer to perform the setup directly in a terminal, continue with Phase 1.

## Phase 1: Install and Run NemoClaw

### Step 1. Install NemoClaw

This single command handles everything: installs Node.js (if needed), installs OpenShell, clones the last known good (LKG) NemoClaw release automatically, builds the CLI, and creates a sandbox. The LKG release can lag the newest release tag; the installer follows this maintained release by default.

> [!TIP]
> **Optional: set a Hugging Face token first.** Express downloads large model weights (about 352 GB on DGX Station), and anonymous downloads can be rate-limited with HTTP 429. If that happens you must restart the installer. To avoid that, export a read token before running it: `export HF_TOKEN=<read-token>`.

```bash
curl -fsSL https://www.nvidia.com/nemoclaw.sh | bash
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
> On **DGX Station**, Express Install recommends **NVIDIA Nemotron 3 Ultra**. DeepSeek-V4-Flash is also supported. To keep the one-confirmation Express flow but use DeepSeek-V4-Flash, run:
>
> ```bash
> curl -fsSL https://www.nvidia.com/nemoclaw.sh | bash -s -- --station-deepseek
> ```
>
> Or decline Express and choose DeepSeek-V4-Flash during custom onboarding.

> [!NOTE]
> Express install uses the recommended default settings. If you want to customize your configuration afterward, run `nemoclaw onboard`.

The installer requires **Node.js 22.16+** (installed automatically if missing). Allow capacity for the selected model, the vLLM container, and temporary download space. When Express Install finishes, skip to Step 3.

### Step 2. NemoClaw Onboarding

> [!NOTE]
> This section is for custom setup. If you accepted **Express Install** in Step 1, onboarding already ran with recommended settings for your hardware platform; skip to Step 3. Follow this section if you declined Express Install or later run `nemoclaw onboard` to customize the configuration.

During custom setup, the onboard wizard walks you through:

1. **Select your agent** -- Choose which agent to run in the sandbox. Enter `1` for **OpenClaw**.
2. **Configuring inference** -- Choose a local inference option to run models on your hardware platform.
3. **Inference models** -- Select a model from the installer prompts. NemoClaw will prepare any required local model artifacts when needed. On DGX Station, Nemotron 3 Ultra is the Express recommendation; DeepSeek-V4-Flash is also supported.
4. **Sandbox name** -- Pick a name (e.g. my-assistant). Each sandbox requires a unique name.
5. **Apply this configuration** -- Enter `Y` to confirm setting up local inference.
6. **Enable Brave Web Search** -- Optional. If you enable it, paste a [Brave Search API](https://brave.com/search/api/) key when prompted.
7. **Messaging channels** -- Optional. Prefer **No** for a first local install (Web UI / terminal only). Full Telegram setup is at the bottom of this page under **Optional — Set up Messaging Channel (Telegram)**. If you enable a channel now, choose your desired bot (`telegram`, `discord` or `slack`) and paste your bot token when prompted.
8. **Resource profiles** -- Choose how much CPU and RAM the sandbox may use (`creator`, `gamer`, `game-developer`, `developer`, `custom`, or `No profile`). Press **Enter** to accept the default (`No profile`).
9. **Policy presets** -- Choose desired Policy tier (`Balanced` recommended) and accept/edit the suggested presets when prompted (confirm with **Enter**).

When complete you will see output like:

```text
 ──────────────────────────────────────────────────
  OpenClaw is ready

  Sandbox:  my-assistant
  Model:    <your-selected-model> (Local vLLM)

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
    Policies:    nemoclaw my-assistant policy-add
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
> Use `--name <new-name>` to create an additional sandbox without affecting existing ones. The `--fresh` flag is a destructive option reserved for starting a completely new onboard session — if a sandbox with the same name already exists, `--fresh` will **destroy and recreate it**. Only use `--fresh` when you intend to wipe and re-onboard — for example, to recover from a failed or interrupted onboarding session. To add a feature such as Brave Search to an existing sandbox, use `--recreate-sandbox` instead (see Step 4).

### Step 3. Interact with OpenClaw

There are two ways to interact with your OpenClaw: Web UI or terminal UI.

#### Option 1. Web UI

Get the full dashboard URL (includes the auto-assigned port and token):

```bash
nemoclaw my-assistant dashboard-url --quiet
```

This prints a URL like `http://127.0.0.1:18790/#token=<token>`. The port is auto-assigned (commonly 18789 or 18790) and may differ between installs.

**If accessing the Web UI directly on the hardware platform** (keyboard and monitor attached), open the dashboard URL in a browser.

**If accessing the Web UI from a remote machine**, you need to set up an SSH tunnel.

First, note the port number from the dashboard URL above (e.g. `18790`).

Find your hardware platform's IP address:

```bash
hostname -I | awk '{print $1}'
```

This prints the primary IP address (e.g. `192.168.1.42`). You can also find it in **Settings > Wi-Fi** or **Settings > Network** on the desktop, or check your router's connected-devices list.

From your remote machine, create an SSH tunnel using the port from above (replace `<port>` and `<your-host-ip>`):

```bash
ssh -L <port>:127.0.0.1:<port> <your-user>@<your-host-ip>
```

Now open the dashboard URL in your remote machine's browser.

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

#### Option 2. Terminal UI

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

If the search tool itself fails, check `policy-list` for the `brave` preset and review the onboarding output for Brave API errors.

> [!NOTE]
> **Messaging channels (Telegram and others) are optional.** Skip them during onboarding if you only need the Web UI or terminal. Full Telegram setup (and optional cloudflared for remote Web UI) is at the bottom of this page under **Optional — Set up Messaging Channel (Telegram)**.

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

> [!NOTE]
> If the `nemoclaw` CLI is not available (e.g. install failed partway), use the remote uninstaller as a fallback:
>
> ```bash
> curl -fsSL https://raw.githubusercontent.com/NVIDIA/NemoClaw/refs/heads/main/uninstall.sh | bash -s -- --yes
> ```

The uninstaller runs six phases. Its progress counter always shows all six:

1. Stop NemoClaw helper services and port-forward processes
2. Delete all OpenShell sandboxes, the NemoClaw gateway, and providers
3. Remove NemoClaw/OpenShell Docker containers, images, and volumes
4. Remove the NemoClaw CLI (global `nemoclaw` npm package)
5. Remove model stores — host-shared Ollama models and the Hugging Face cache are reported but kept unless you pass `--delete-models`
6. Remove config/state directories (`~/.config/openshell`, `~/.config/nemoclaw`) and the OpenShell binary. If `~/.config/nemoclaw` contains a `portable` subdirectory, the uninstaller preserves it and removes only the other contents, so the directory itself can remain. Preserved user data under `~/.nemoclaw/` (`rebuild-backups/`, `backups/`, `sandboxes.json`) is purged in this phase only if you pass `--destroy-user-data`

> [!NOTE]
> `~/.nemoclaw/` user data is preserved by default and only removed with `--destroy-user-data`. If you have a local clone at `~/.nemoclaw/source` you want to keep, move or back it up before running the uninstaller with that flag.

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

## Optional — Set up Messaging Channel (Telegram)

Skip this entire section if you only need the Web UI or terminal TUI. Telegram is not required for local agent use.

These steps apply when your sandbox exists but **Telegram was never configured** (you skipped **Messaging channels** during onboarding, or the sandbox policy tier never included Telegram-related egress). Replace `<sandbox-name>` with your sandbox (for example `my-assistant`).

> [!IMPORTANT]
> Telegram does **not** require cloudflared. The bot uses long-polling to pull messages from Telegram servers, so no public URL or tunnel is needed. cloudflared is only for exposing the dashboard/Web UI remotely (see sub-step 5 below) and is unrelated to messaging.

#### 1. Create a Telegram bot

In Telegram, open [@BotFather](https://t.me/BotFather), send `/newbot`, and complete the prompts. Copy the **bot token** BotFather returns and keep it ready for the next step.

#### 2. Register Telegram with NemoClaw and rebuild the sandbox

```bash
nemoclaw <sandbox-name> channels add telegram
```

Paste the token when prompted. NemoClaw persists credentials and **rebuilds** the sandbox so OpenClaw can use Telegram as a messaging channel.

#### 3. (If needed) Allow Telegram egress in the sandbox policy

If messages fail with network or policy errors after the channel is registered, inspect presets and add Telegram-related egress if your tier omitted it:

```bash
nemoclaw <sandbox-name> policy-list
nemoclaw <sandbox-name> policy-add telegram
```

Preset names follow your selected tier; confirm against [Network policies](https://docs.nvidia.com/nemoclaw/latest/reference/network-policies.html).

> [!NOTE]
> To approve blocked network requests for new endpoints at runtime, use the OpenShell TUI. See [Approve or Deny Agent Network Requests](https://docs.nvidia.com/nemoclaw/latest/user-guide/openclaw/network-policy/approve-network-requests).

#### 4. Verify Telegram

Telegram uses long-polling (`getUpdates`) — the sandbox actively pulls messages from Telegram servers. **No public URL or cloudflared tunnel is required for Telegram to work.**

Open Telegram, find your bot, and send a message. The bot should forward traffic to the agent in your NemoClaw sandbox and reply.

> [!NOTE]
> The first response may take longer depending on model size (30B models respond in a few seconds; larger models may take longer on first inference).

> [!NOTE]
> If the bot does not respond:
>
> - Run `nemoclaw <sandbox-name> status` to confirm the sandbox is running and inference is healthy.
> - Run `nemoclaw <sandbox-name> logs --follow` and look for Telegram-related errors.
> - If Telegram egress is missing, run `nemoclaw <sandbox-name> policy-add` and select `telegram`.
> - If the channel was never registered, run `nemoclaw <sandbox-name> channels add telegram`.

> [!NOTE]
> The `channels add telegram` wizard also prompts for an optional **Telegram User ID** to restrict who can DM the bot. Send `/start` to [@userinfobot](https://t.me/userinfobot) on Telegram to get your numeric user ID. If you skip this, the bot will require device pairing (a terminal-based code confirmation) before responding to messages.

> [!NOTE]
> For details on restricting which Telegram chats can interact with the agent, see the [NemoClaw Telegram bridge documentation](https://docs.nvidia.com/nemoclaw/latest/deployment/set-up-telegram-bridge.html).

#### 5. (Optional) Install cloudflared for remote Web UI access

The cloudflared tunnel provides a **public URL for the Web UI dashboard** — it is not related to Telegram messaging.

Install cloudflared for your host architecture. On ARM64 hardware platforms:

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

> [!NOTE]
> **Multi-node is not supported on DGX Station running Windows with WSL2.** Two-node Windows/WSL testing is not supported at this time; use two DGX Stations running native DGX OS.
>
> **The instructions in this tab apply to DGX Station only.** Single-node setup for all supported hardware platforms is covered in the **Instructions** tab. For two DGX Sparks, see [Set Up vLLM on Two DGX Sparks](https://docs.nvidia.com/nemoclaw/latest/user-guide/openclaw/inference/local-inference/set-up-vllm-on-two-dgx-sparks). That profile is **Experimental** and intended for evaluation while physical two-node validation is pending; the Station commands below do not apply to Spark hardware.

Deploy **NVIDIA Nemotron 3 Ultra** across two DGX Station nodes, then point NemoClaw on the head node at that shared vLLM endpoint.

## Phase 1: Prepare both nodes

### Step 1. Prerequisites

- Complete [Connect Two Nodes for Distributed Workloads](https://build.nvidia.com/playbooks/connect-two-stations) for your DGX Station pair before starting this tab. Both high-speed fabric rails must be configured and validated.
- Hugging Face [Access Token](https://huggingface.co/docs/hub/en/security-tokens) for downloading the model.
- The Hugging Face CLI (`hf`) on both nodes. It is not preinstalled on DGX Station. If `command -v hf` prints nothing, install it with [the standalone installer](https://huggingface.co/docs/huggingface_hub/main/en/guides/cli#standalone-installer-recommended) before Phase 1 Step 3.
- Docker and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed on both nodes.
- Both nodes must be connected to each other via the validated fabric.

> [!NOTE]
> The initial model download, weight loading, kernel compilation, autotuning, and CUDA graph capture can take more than an hour. Later starts are faster when the model cache and the existing containers are retained. Recreating the containers can rebuild compilation artifacts.

### Step 2. Verify the fabric

On both nodes, confirm that the high-speed interfaces are active:

```bash
ibdev2netdev
ip -br link show
ip -br address show
show_gids
```

The examples in this guide use the following direct-attach network. Use your configured addresses if they differ.

| Rail | `node-1` | `node-2` |
| --- | --- | --- |
| 0 | `192.168.240.1/30` | `192.168.240.2/30` |
| 1 | `192.168.240.5/30` | `192.168.240.6/30` |

From `node-1`, verify both peers with jumbo packets:

```bash
ping -c 4 -M do -s 8972 192.168.240.2
ping -c 4 -M do -s 8972 192.168.240.6
```

Do not continue until both pings succeed and the two-node fabric playbook's RDMA and NCCL checks pass.

### Step 3. Download and copy the model cache

>[!NOTE]
> This step takes more than an hour depending on the internet speed and requires substantial storage (on the order of hundreds of GB) on both nodes.

Authenticate to Hugging Face on `node-1`. The model is gated, so the account must have access before the download starts.

```bash
ssh node-1
hf auth login
hf auth whoami

export HF_MODEL=nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4

hf download "${HF_MODEL}" --cache-dir "${HOME}/.cache/huggingface"
```

Copy the complete Hugging Face cache layout to `node-2`. Copying only the model shards is not sufficient.

```bash
ssh node-2 'mkdir -p ~/.cache/huggingface'

rsync -aH --info=progress2 "${HOME}/.cache/huggingface/" node-2:.cache/huggingface/
```

Confirm that the model snapshot exists on both nodes:

```bash
find "${HOME}/.cache/huggingface" -maxdepth 1 -type d \
  -name 'models--nvidia--NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4'
```

## Phase 2: Launch the multi-node inference server

### Step 4. Start the head container on node-1

Connect to `node-1` and set the deployment variables. Discover fabric devices and the first fabric interface from `ibdev2netdev` (use the values from your validated connectivity playbook if discovery differs):

```bash
ssh node-1

mapfile -t IB_LINES < <(ibdev2netdev)
export HEAD_HCA0=$(awk '{print $1; exit}' <<< "${IB_LINES[0]}")
export HEAD_HCA1=$(awk '{print $1; exit}' <<< "${IB_LINES[1]}")
export HEAD_IFACE=$(awk '{print $5; exit}' <<< "${IB_LINES[0]}")
export NCCL_IB_HCA="${HEAD_HCA0},${HEAD_HCA1}"
export UCX_NET_DEVICES="${HEAD_HCA0}:1,${HEAD_HCA1}:1"
export HEAD_IP=$(ip -4 -o address show dev "${HEAD_IFACE}" \
  | awk '{split($4, address, "/"); print address[1]; exit}')
export GPU_UUID_HEAD=$(nvidia-smi \
  --query-gpu=name,uuid --format=csv,noheader \
  | awk -F', ' '/GB300|B300/ {print $2; exit}')
export IMG=vllm/vllm-openai:v0.25.1-aarch64
export HF_MODEL=nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4
export SERVED_MODEL=nemotron-ultra
```

Review the discovered values before starting the container:

```bash
printf 'HEAD_IFACE=%s\nHEAD_IP=%s\nGPU_UUID_HEAD=%s\nNCCL_IB_HCA=%s\nUCX_NET_DEVICES=%s\n' \
  "${HEAD_IFACE}" "${HEAD_IP}" "${GPU_UUID_HEAD}" "${NCCL_IB_HCA}" "${UCX_NET_DEVICES}"
```

Start the head container. It creates the Ray cluster and waits up to one hour for the worker GPU before launching vLLM.

```bash
sudo docker rm -f nemotron-ultra-head 2>/dev/null || true

sudo docker run -d --name nemotron-ultra-head \
  --restart unless-stopped --init \
  --network host --shm-size 16g \
  --gpus "device=${GPU_UUID_HEAD}" \
  --device=/dev/infiniband/uverbs0 \
  --device=/dev/infiniband/uverbs1 \
  --ulimit memlock=-1 \
  -e HEAD_IP="${HEAD_IP}" \
  -e HF_MODEL="${HF_MODEL}" \
  -e SERVED_MODEL="${SERVED_MODEL}" \
  -e VLLM_HOST_IP="${HEAD_IP}" \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=7200 \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -e NCCL_IB_HCA="${NCCL_IB_HCA}" \
  -e NCCL_IB_DISABLE=0 \
  -e NCCL_IB_ADDR_FAMILY=AF_INET \
  -e NCCL_IB_ROCE_VERSION_NUM=2 \
  -e NCCL_IB_TC=106 \
  -e NCCL_NET_GDR_LEVEL=PHB \
  -e NCCL_SOCKET_IFNAME="${HEAD_IFACE}" \
  -e GLOO_SOCKET_IFNAME="${HEAD_IFACE}" \
  -e TP_SOCKET_IFNAME="${HEAD_IFACE}" \
  -e NCCL_IB_QPS_PER_CONNECTION=4 \
  -e NCCL_IB_PCI_RELAXED_ORDERING=1 \
  -e UCX_NET_DEVICES="${UCX_NET_DEVICES}" \
  -e HF_HOME=/models/huggingface \
  -v "${HOME}/.cache/huggingface:/models/huggingface" \
  --entrypoint bash "${IMG}" -lc '
    set -euo pipefail
    python3 -m pip install --break-system-packages "ray==2.56.0"
    python3 -m pip install --break-system-packages --ignore-installed "blinker==1.9.0" "aiperf==0.11.0"
    ray start --head --node-ip-address="${HEAD_IP}" --port=6379 --num-gpus=1

    python3 - <<"PY"
import time
import ray

ray.init(address="auto")
deadline = time.time() + 3600
while ray.cluster_resources().get("GPU", 0) < 2:
    if time.time() >= deadline:
        raise TimeoutError("node-2 GPU did not join Ray within 3600 seconds")
    time.sleep(5)
print(ray.cluster_resources())
PY

    exec vllm serve "${HF_MODEL}" \
      --served-model-name "${SERVED_MODEL}" \
      --host 0.0.0.0 --port 8000 \
      --trust-remote-code \
      --tensor-parallel-size 1 \
      --pipeline-parallel-size 2 \
      --distributed-executor-backend ray \
      --kv-cache-dtype fp8 \
      --max-model-len 262144 \
      --gpu-memory-utilization 0.9 \
      --max-num-seqs 256 \
      --distributed-timeout-seconds 7200 \
      --enable-prefix-caching \
      --enable-auto-tool-choice \
      --tool-call-parser qwen3_coder \
      --reasoning-parser nemotron_v3
  '
```

### Step 5. Start the worker container on node-2

Connect to `node-2` and set the worker variables:

>[!NOTE]
> HEAD_IP value should be fetched from node-1 [Step 4](#step-4-start-the-head-container-on-node-1)

```bash
ssh node-2

mapfile -t IB_LINES < <(ibdev2netdev)
export WORKER_HCA0=$(awk '{print $1; exit}' <<< "${IB_LINES[0]}")
export WORKER_HCA1=$(awk '{print $1; exit}' <<< "${IB_LINES[1]}")
export WORKER_IFACE=$(awk '{print $5; exit}' <<< "${IB_LINES[0]}")
export NCCL_IB_HCA="${WORKER_HCA0},${WORKER_HCA1}"
export UCX_NET_DEVICES="${WORKER_HCA0}:1,${WORKER_HCA1}:1"
export WORKER_IP=$(ip -4 -o address show dev "${WORKER_IFACE}" \
  | awk '{split($4, address, "/"); print address[1]; exit}')
export GPU_UUID_WORKER=$(nvidia-smi \
  --query-gpu=name,uuid --format=csv,noheader \
  | awk -F', ' '/GB300|B300/ {print $2; exit}')

export HEAD_IP="<node-1 fabric IP>" # e.g. 192.168.240.1
export IMG=vllm/vllm-openai:v0.25.1-aarch64
```

Review the values and then start the worker:

```bash
printf 'WORKER_IFACE=%s\nWORKER_IP=%s\nGPU_UUID_WORKER=%s\nHEAD_IP=%s\nNCCL_IB_HCA=%s\n' \
  "${WORKER_IFACE}" "${WORKER_IP}" "${GPU_UUID_WORKER}" "${HEAD_IP}" "${NCCL_IB_HCA}"

sudo docker rm -f nemotron-ultra-worker 2>/dev/null || true

sudo docker run -d --name nemotron-ultra-worker \
  --restart unless-stopped --init \
  --network host --shm-size 16g \
  --gpus "device=${GPU_UUID_WORKER}" \
  --device=/dev/infiniband/uverbs0 \
  --device=/dev/infiniband/uverbs1 \
  --ulimit memlock=-1 \
  -e HEAD_IP="${HEAD_IP}" \
  -e WORKER_IP="${WORKER_IP}" \
  -e VLLM_HOST_IP="${WORKER_IP}" \
  -e VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3600 \
  -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  -e NCCL_IB_HCA="${NCCL_IB_HCA}" \
  -e NCCL_IB_DISABLE=0 \
  -e NCCL_IB_ADDR_FAMILY=AF_INET \
  -e NCCL_IB_ROCE_VERSION_NUM=2 \
  -e NCCL_IB_TC=106 \
  -e NCCL_NET_GDR_LEVEL=PHB \
  -e NCCL_SOCKET_IFNAME="${WORKER_IFACE}" \
  -e GLOO_SOCKET_IFNAME="${WORKER_IFACE}" \
  -e TP_SOCKET_IFNAME="${WORKER_IFACE}" \
  -e NCCL_IB_QPS_PER_CONNECTION=4 \
  -e NCCL_IB_PCI_RELAXED_ORDERING=1 \
  -e UCX_NET_DEVICES="${UCX_NET_DEVICES}" \
  -e HF_HOME=/models/huggingface \
  -v "${HOME}/.cache/huggingface:/models/huggingface" \
  --entrypoint bash "${IMG}" -lc '
    set -euo pipefail
    python3 -m pip install --break-system-packages "ray==2.56.0"
    exec ray start --address="${HEAD_IP}:6379" --node-ip-address="${WORKER_IP}" --num-gpus=1 --block
  '
```

## Phase 3: Verify the multi-node inference server

### Step 6. Monitor startup without interrupting it

Open one terminal for each node to monitor the startup:

```bash
## node-1
sudo docker logs -f nemotron-ultra-head
```

```bash
## node-2
sudo docker logs -f nemotron-ultra-worker
```

During a first start, vLLM loads model shards, compiles kernels, builds the KV cache, autotunes FlashInfer/TRT-LLM kernels, and captures CUDA graphs. The containers can remain `Up` while port 8000 returns HTTP `000`. This is expected while the logs continue to advance.

Do not restart merely because the API is not yet listening. Investigate when a container exits, its restart count increases, an explicit error appears, or the worker logs stop advancing for an extended period.

### Step 7. Validate the API, reasoning, and tool calls

Wait for this message in the head logs:

```text
Application startup complete.
```

Then run all API checks on `node-1`.

Confirm the model alias:

```bash
curl -fsS http://127.0.0.1:8000/v1/models | jq
```

Send a short chat request:

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemotron-ultra",
    "messages": [
      {"role": "user", "content": "Reply with exactly: READY"}
    ],
    "max_tokens": 16,
    "temperature": 0
  }' | jq
```

### Step 8. Perform routine health checks

Run these checks from `node-1`:

```bash
sudo docker inspect \
  --format 'head={{.State.Status}} restarts={{.RestartCount}}' \
  nemotron-ultra-head

ssh node-2 sudo docker inspect \
  --format 'worker={{.State.Status}} restarts={{.RestartCount}}' \
  nemotron-ultra-worker

curl -fsS http://127.0.0.1:8000/v1/models \
  | jq -e '.data[] | select(.id == "nemotron-ultra")'
```

All three checks must succeed before treating the agent service as healthy.

When the endpoint is healthy, install NemoClaw on `node-1` (see the **Instructions** tab) and point it at this local vLLM endpoint with **NVIDIA Nemotron 3 Ultra** as the inference backend.

## Phase 4: Troubleshoot or remove the deployment

### Step 9. Troubleshoot common failures

| Symptom | Likely cause | Corrective action |
| --- | --- | --- |
| API responds, but tool calls appear as text | Tool parser flags are missing or NemoClaw is using the Responses API | Confirm `--enable-auto-tool-choice`, `--tool-call-parser qwen3_coder`, `--reasoning-parser nemotron_v3`, and Chat Completions. |
| Direct `curl` works, but NemoClaw inference is unhealthy | OpenShell cannot reach the host endpoint | Confirm vLLM listens on `0.0.0.0`, inspect the OpenShell subnet, review firewall rules, and rerun onboarding. |
| NemoClaw reports the wrong model | The provider route or served-model alias is stale | Verify `/v1/models`, then rerun onboarding or use `nemoclaw inference set` with `nemotron-ultra`. |

Useful diagnostics:

```bash
## node-1
sudo docker logs --tail 200 nemotron-ultra-head
sudo docker exec nemotron-ultra-head \
  ray status --address=${HEAD_IP}:6379
ss -ltnp | grep ':8000' || true
```

```bash
## node-2
sudo docker logs --tail 200 nemotron-ultra-worker
nvidia-smi
```

### Step 10. Stop or remove the deployment

Remove the inference containers in this order:

```bash
## node-1
sudo docker rm -f nemotron-ultra-head
```

```bash
## node-2
sudo docker rm -f nemotron-ultra-worker
```

Keep the Hugging Face caches unless reclaiming disk is intentional. Retaining the model cache makes a controlled relaunch substantially faster. Reusing the existing containers also preserves their compilation artifacts.

### Related resources

- [NemoClaw documentation](https://docs.nvidia.com/nemoclaw/latest/index.html)
- [Set up vLLM for NemoClaw](https://docs.nvidia.com/nemoclaw/latest/user-guide/openclaw/inference/local-inference/set-up-vllm)
- [Verify the sandbox inference route](https://docs.nvidia.com/nemoclaw/latest/user-guide/openclaw/inference/validate-inference/verify-inference-route)
- [NVIDIA Nemotron](https://github.com/NVIDIA-NeMo/Nemotron)

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `nemoclaw: command not found` after install | Shell PATH not updated | Run `source ~/.bashrc` (or `source ~/.zshrc` for zsh), or open a new terminal window. |
| Installer fails with Node.js version error | Node.js version below 22.16 | Install Node.js 22.16+: `curl -fsSL https://deb.nodesource.com/setup_22.x \| sudo -E bash - && sudo apt-get install -y nodejs` then re-run the installer. |
| npm install fails with `EACCES` permission error | npm global directory not writable | `mkdir -p ~/.npm-global && npm config set prefix ~/.npm-global && export PATH=~/.npm-global/bin:$PATH` then re-run the installer. Add the `export` line to `~/.bashrc` to make it permanent. |
| Docker permission denied | User not in docker group | `sudo usermod -aG docker $USER`, then log out and back in. |
| Gateway fails with cgroup / "Failed to start ContainerManager" errors | Older OpenShell or Docker still using a **private** cgroup namespace for the gateway so kubelet cannot see cgroup v2 controllers | First **upgrade OpenShell** (re-run the Phase 1 `nemoclaw.sh` install so you get a build that sets host cgroupns on the gateway container). If it still fails, force Docker's default to host mode by running the [daemon.json cgroup fix](#daemonjson-cgroup-fix) below, then run `sudo systemctl restart docker`. |
| Gateway fails with "port 8080 is held by container..." | Another OpenShell gateway or container is using port 8080 | Run `nemoclaw onboard` (or `nemoclaw onboard --resume`) again. NemoClaw probes the existing managed gateway, reuses it if healthy, and recreates stale gateway state when it can do so safely. See the [NemoClaw commands documentation](https://docs.nvidia.com/nemoclaw/latest/reference/commands.html). |
| Sandbox creation fails | Stale gateway state or DNS not propagated | Run `nemoclaw onboard` (or `nemoclaw onboard --resume`) again. NemoClaw probes the existing managed gateway, reuses it if healthy, and recreates stale gateway state when it can do so safely. See the [NemoClaw commands documentation](https://docs.nvidia.com/nemoclaw/latest/reference/commands.html). |
| CoreDNS crash loop | Known issue on some hardware platform configurations | Re-run the NemoClaw installer (`curl -fsSL https://www.nvidia.com/nemoclaw.sh \| bash`) which includes the CoreDNS fix. If the issue persists, see [NemoClaw troubleshooting](https://docs.nvidia.com/nemoclaw/latest/reference/troubleshooting.html). |
| "No GPU detected" during onboard | Some hardware platforms report unified memory differently | Expected on some hardware platforms. The wizard still works and uses vLLM for inference. |
| Inference timeout or hangs | vLLM not running, the model is still loading, or the server is not reachable | Check the vLLM server: `curl http://127.0.0.1:8000/v1/models` should list the model you selected during onboarding or Express Install. If the request hangs, wait for `Application startup complete`, then check `nemoclaw my-assistant status` for the Inference health line. |
| Agent gives no response or is very slow | First response can be slow, especially with larger models | Response time depends on model size (30B: a few seconds; larger models may take longer). Verify inference route: `nemoclaw my-assistant status`. |
| Port 18789 already in use | Another process is bound to the port | `lsof -i :18789` then `kill <PID>`. If needed, `kill -9 <PID>` to force-terminate. |
| Web UI port forward dies or dashboard unreachable | Port forward not active | Run `nemoclaw my-assistant recover` to restore the dashboard forward, then open the URL printed by `nemoclaw my-assistant dashboard-url --quiet`. Do not use `openshell forward stop` or `start`: NemoClaw manages this forward, so they do not apply to it. |
| Web UI shows `origin not allowed` | The browser URL does not match the URL printed by `dashboard-url` | Open the URL exactly as printed by `nemoclaw my-assistant dashboard-url --quiet`. |

#### daemon.json cgroup fix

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
> Some hardware platforms use Unified Memory Architecture (UMA), which enables dynamic memory sharing between the GPU and CPU. With many applications still updating to take advantage of UMA, you may encounter memory issues even when within the memory capacity of the hardware platform. If that happens, manually flush the buffer cache with:

```bash
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
```

---

### Optional — Messaging (Telegram)

Skip this section if you are not using Telegram or another messaging channel.

| Symptom | Cause | Fix |
|---------|-------|-----|
| Telegram bridge does not start | Telegram channel is not configured, the sandbox gateway is unhealthy, or Telegram startup/config failed | Run `nemoclaw <name> status` and `nemoclaw <name> logs` to confirm the failure. If the sandbox gateway is unhealthy, run `nemoclaw <name> recover`. If Telegram is not configured, add it from the optional Telegram section at the bottom of **Instructions**, or rerun `nemoclaw onboard` and enable Telegram. See the [NemoClaw Troubleshooting guide](https://docs.nvidia.com/nemoclaw/latest/reference/troubleshooting.html). |
| Telegram stops responding after sandbox rebuild | Duplicate bot-token consumer, missing DM allowlist, BotFather group privacy mode, inference failure, policy denial, or rebuilt channel config issue | Run `nemoclaw <name> status` and `nemoclaw <name> logs`. Look for Telegram 409 Conflict, allowlist warnings, privacy-mode issues, inference errors, or policy denials. If configuration needs to change, rerun `nemoclaw onboard`. See the [NemoClaw Troubleshooting guide](https://docs.nvidia.com/nemoclaw/latest/reference/troubleshooting.html). |
| Telegram bot receives messages but does not reply | Inbound Telegram delivery works, but the agent turn, inference call, policy check, allowlist/mention gate, or outbound reply failed | Run `nemoclaw <name> status` and `nemoclaw <name> logs`. Check for inbound Telegram update, outbound send, inference, and policy-denial messages. Fix the logged cause; run `nemoclaw <name> recover` only if the sandbox gateway is unhealthy. For Telegram configuration changes, rerun `nemoclaw onboard`. See the [NemoClaw Troubleshooting guide](https://docs.nvidia.com/nemoclaw/latest/reference/troubleshooting.html). |
