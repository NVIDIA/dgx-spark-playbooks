# Run OpenClaw with a Local LLM

> Install a local-first AI agent and connect it to a private OpenAI-compatible model endpoint

## Table of Contents

- [Overview](#overview)
- [Instructions](#instructions)
  - [Option A — vLLM (recommended on large-memory Linux hardware platforms)](#option-a-vllm-recommended-on-large-memory-linux-hardware-platforms)
  - [Option B — Ollama](#option-b-ollama)
  - [vLLM model registration](#vllm-model-registration)
  - [Ollama model registration](#ollama-model-registration)
  - [Select the model and start the Gateway](#select-the-model-and-start-the-gateway)
- [Troubleshooting](#troubleshooting)

---

## Overview

## Basic idea

OpenClaw is a **local-first** AI agent that runs on your machine. It remembers conversations, adapts to your usage, runs continuously, uses context from your files and apps, and can be extended with community **skills**.

Running OpenClaw with a **local LLM** keeps your data private and avoids ongoing cloud API costs. Your hardware platform provides the GPU acceleration that agent workflows need for responsive tool calling and multi-turn sessions.

## What you'll accomplish

You will install OpenClaw on your hardware platform, connect it to a local OpenAI-compatible model endpoint, and verify the agent in the OpenClaw web UI. Optionally, you can add communication channels and skills. The agent and models run on your hardware—no data leaves your machine unless you add cloud or external integrations.

## Popular use cases

- **Personal secretary**: With access to your inbox, calendar, and files, OpenClaw can help manage your schedule, draft replies, send reminders, and find meeting slots.
- **Proactive project management**: Check project status over email or messaging, send status updates, and follow up or send reminders.
- **Research agent**: Combine web search and your local files to produce reports with personalized context.
- **Install helper**: Search for apps/libraries, run installations, and debug errors using terminal access (larger models recommended).

## What to know before starting

**Required:**

- Basic use of the terminal and a text editor
- Awareness of the security considerations below

**Optional:**

- Familiarity with a local inference backend (vLLM or Ollama) if you plan to use a local model

## Important: security and risks

AI agents can introduce real risks. Read OpenClaw’s guidance: [OpenClaw Gateway Security](https://docs.openclaw.ai/gateway/security).

Main risks:

1. **Data exposure**: Personal information or files may be leaked or stolen.
2. **Malicious code**: The agent or connected tools may expose you to malware or attacks.

You cannot eliminate all risk; proceed at your own risk. **Critical security measures:**

- **STRONGLY RECOMMENDED:** Run OpenClaw on a dedicated or isolated system (for example, a clean hardware platform or VM) and only copy in the data the agent needs. Do not run this on your primary workstation with sensitive data.
- Use **dedicated accounts** for the agent instead of your main accounts; grant only the minimum access it needs.
- Enable only **skills you trust**, preferably those vetted by the community. Skills that provide terminal or file system access increase risk significantly.
- **CRITICAL:** Ensure the OpenClaw web UI and any messaging channels are **never exposed** to the public internet without strong authentication. Use SSH tunneling or VPN if accessing remotely.
- Where possible, **limit internet access** for the agent using firewall rules or network isolation.
- **Monitor activity**: Regularly review logs and commands executed by the agent.

## Supported hardware platforms

Use the matrix below to confirm your hardware platform, OS, memory, and whether multi-node applies.

| Hardware platform | OS | Memory  | Multi-node capable hardware |
| :---- | :---- | :---- | :---- |
| **DGX Spark** | DGX OS (Linux) | 64 GB or 128 GB Unified Memory | — |
| **GeForce RTX** | Linux, Windows, WSL | Dedicated VRAM (size varies) | — |


> [!NOTE]
> Only platforms listed in the Supported hardware platforms table above are covered by this playbook.

## Prerequisites

**Hardware requirements**

- Supported hardware platform — see Supported hardware platforms matrix above
- Enough memory for your chosen model (see the [vLLM playbook](https://build.nvidia.com/playbooks/vllm/intermediate) for single-device recipes or the [vLLM cluster playbook](https://build.nvidia.com/playbooks/vllm-cluster/intermediate) for clusters)

**Software requirements**

- Terminal access to the hardware platform (local or SSH)
- A local OpenAI-compatible inference backend, or willingness to install one during the Instructions tab
- Network access to download OpenClaw and your chosen model checkpoint

## Set up the inference backend

This playbook is an **agent** workflow, not a general inference-serving guide. Set up your inference backend with [Serve LLMs with vLLM](https://build.nvidia.com/playbooks/vllm/intermediate) for a single device, or [Serve LLMs with vLLM on a cluster](https://build.nvidia.com/playbooks/vllm-cluster/intermediate) for a cluster. Those playbooks cover model and recipe selection. For Ollama setup, see **Instructions**, Option B.

## Time & risk

- **Estimated time:** 30 MIN for install and first-time model setup; model download time depends on size and network
- **Risk level:** **Medium to High**—the agent has access to whatever files, tools, and channels you configure. Risk increases significantly if you enable terminal/command execution skills or connect external accounts. Without proper isolation, this setup could expose sensitive data or allow code execution. **Always follow the security measures above.**
- **Rollback:** Stop the OpenClaw gateway and uninstall via the same install script or by removing its directory; stop the local inference server separately if desired
- **Last Updated:** 10/22/2026
  - Updated the DGX Spark memory to "64 GB or 128 GB Unified Memory"
  - Removed the Agent-ready Models tab; set up the inference backend from the vLLM playbook (single device) or the vLLM cluster playbook (cluster)
  - Added supported hardware matrix for DGX Spark and RTX

## Instructions

> [!CAUTION]
> **Before proceeding, review the security risks in the Overview tab.** OpenClaw is an AI agent that can access your files, execute commands, and connect to external services. Data exposure and malicious code execution are real risks. **Strongly recommended:** Run OpenClaw on an isolated system or VM, use dedicated accounts (not your main accounts), and never expose the dashboard to the public internet without authentication.

## Step 1. Prepare your environment (Windows / WSL only)

> [!NOTE]
> Skip this step on Linux hardware platforms.

If you are on Windows, you can install OpenClaw on native Windows or in Windows Subsystem for Linux (WSL). WSL provides a Linux-style environment if your skills need it; native Windows is often simpler and can connect more easily to Windows apps.

If you choose WSL and it is not already installed:

1. Open **PowerShell as Administrator**.
2. Install WSL:

```powershell
wsl --install
```

3. Verify:

```powershell
wsl --version
```

4. Start WSL:

```powershell
wsl
```

## Step 2. Install OpenClaw

On your hardware platform, open a terminal and run the official install script:

```bash
curl -fsSL https://openclaw.ai/install.sh | bash
```

On native Windows, follow the install options documented at [openclaw.ai](https://openclaw.ai) if the curl install path does not apply.

The installer normally starts onboarding automatically. If it returns to the shell without starting onboarding, run `openclaw onboard`. Read the **security disclaimer** and accept any confirmation only if you agree to proceed.

Check your installed version with `openclaw --version`. The installer follows the current release, so its prompts can differ from the OpenClaw 2026.5.18 flow reported in bug 6195834.

## Step 3. Complete the OpenClaw onboarding

Use the local-model path below. Prompt labels and order depend on the installed version, existing configuration, and optional features you select. Refer to the [OpenClaw onboarding guide](https://docs.openclaw.ai/start/wizard) for your version's setup modes.

- **Setup mode:** Choose **Quick start** or **QuickStart (recommended)** when offered. If asked what to create, choose **One agent**.
- **Model/auth provider:** Choose **Skip for now** to configure the local backend in Steps 4–5. If a separate default-model picker offers **Enter model manually**, **Browse catalog**, or **Skip for now**, choose **Skip for now** there too.
- **Continue according to your wizard:** Newer guided onboarding can return to the shell after model setup is skipped. Older/full wizard flows, including the reported 2026.5.18 flow, can continue through the choices below. Skipping a model does not mean those remaining prompts should be abandoned.

For the remaining prompts, use these choices for a minimal local setup. Only answer prompts that your version displays; some entries are informational notices rather than questions.

| Prompt or notice | What to do |
| --- | --- |
| Security disclaimer or reminder | Read each notice, including a repeated notice near the end. Confirm only if you accept the risks. |
| How channels work / channel selection | Read the introduction, then skip channel setup for this local Control UI walkthrough. |
| Channel tokens, scopes, and access | These appear if you select a channel. Go back and skip it for this walkthrough, or follow that channel's [setup documentation](https://docs.openclaw.ai/channels) using your own credentials and access rules. |
| Web search provider | Skip for now; web search is optional. If asked again later, keep it skipped. |
| Skills and dependency installation | Skip optional skills and dependencies for the initial setup. |
| Hooks | Skip for now. The available hooks are discovered dynamically; do not select a fixed number. The reported wizard offered `boot-md`, `bootstrap-extra-files`, `command-logger`, `compaction-notifier`, and `session-memory`. Enable individual hooks later only as needed. |
| Systemd lingering (Linux) | Allow it if you want the Gateway user service to keep running after logout. The wizard may request `sudo` authorization. If unavailable, use a foreground Gateway in Step 5. |
| Install Gateway service / Gateway service runtime | Install the service if you want background operation. Choose **Node (recommended)** if offered a Node/Bun choice; QuickStart may select Node automatically. |
| Control UI | Note the local URL, normally `http://127.0.0.1:18789/`, and retain the access token privately if provided. A model reply is not expected until Steps 4–5 are complete. |
| Optional apps (macOS/iOS/Android nodes) | These companion apps are optional; continue without them for the Spark setup. |
| How do you want to hatch your agent? | Choose **Hatch later** while the local model remains unconfigured. |
| Workspace backup | Read the backup guidance; it does not require setting up a backup service to complete this walkthrough. |
| Shell completion | Optional. Decline for the minimal setup, or enable it for your shell if desired. |

Once onboarding returns to the shell, continue with **Step 4** to start the model server and **Step 5** to register the model and start the Gateway. Entering a model name in the wizard alone does not guarantee that a local provider's model entry is configured.

## Step 4. Serve a local model

OpenClaw connects to a local, OpenAI-compatible endpoint. Set up the inference backend with the vLLM playbooks (Option A), or use Ollama on a GeForce RTX hardware platform (Option B). Set the server context window to **at least 32K tokens**; **64K or higher** is recommended if your hardware platform has the memory headroom, so multi-turn agent sessions and skills have room to work.

### Option A — vLLM (recommended on large-memory Linux hardware platforms)

Set up the inference backend from the vLLM playbooks, which cover model and recipe selection:

- **Single device:** follow [Serve LLMs with vLLM](https://build.nvidia.com/playbooks/vllm/intermediate).
- **Cluster:** follow [Serve LLMs with vLLM on a cluster](https://build.nvidia.com/playbooks/vllm-cluster/intermediate).

1. Choose a model that supports tool calling, and keep the server running in a **separate terminal** (or as an NVIDIA Sync app).
2. Wait until the server reports that it is ready, then verify:

```bash
curl http://localhost:8000/v1/models
```

You should see your model handle in the returned list. The default OpenClaw `baseUrl` for this path is `http://localhost:8000/v1`.

### Option B — Ollama

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull qwen3.6:27b
ollama run qwen3.6:27b
```

Inside the Ollama session (or via your usual Ollama config), set context high enough for agent use—for example `/set parameter num_ctx 65536`. Use the exact Ollama model tag as the OpenClaw Model ID.

> [!NOTE]
> Free as much VRAM as possible before loading the model (close other GPU workloads; enable only the skills you need). Smaller GPUs should use smaller models that fit the available VRAM.

## Step 5. Configure OpenClaw to use the local server

If you already selected a provider during onboarding and chat works, you can skip to **Step 6**. Otherwise, complete the provider configuration below even if you entered a model name in the wizard.

Otherwise, open the OpenClaw config file:

```bash
~/.openclaw/openclaw.json
```

Example with nano:

```bash
nano ~/.openclaw/openclaw.json
```

Use the registration section for the backend you started in Step 4.

### vLLM model registration

Add or update the `models` section so it includes your vLLM provider (no API key required—any non-empty placeholder works):

```json
"models": {
  "mode": "merge",
  "providers": {
    "vllm": {
      "baseUrl": "http://localhost:8000/v1",
      "apiKey": "vllm",
      "api": "openai-responses",
      "models": [
        {
          "id": "nvidia/Qwen3.6-35B-A3B-NVFP4",
          "name": "nvidia/Qwen3.6-35B-A3B-NVFP4",
          "reasoning": true,
          "input": ["text"],
          "cost": {
            "input": 0,
            "output": 0,
            "cacheRead": 0,
            "cacheWrite": 0
          },
          "contextWindow": 262144,
          "maxTokens": 8192
        }
      ]
    }
  }
}
```

Replace `id`, `name`, `baseUrl`, and `contextWindow` to match the model and backend you launched. The `id` and `name` must match the handle served by the backend.

> [!NOTE]
> If OpenClaw reports an unsupported-endpoint error against the Responses API, change `"api": "openai-responses"` to the OpenAI chat-completions variant for your OpenClaw version — vLLM always exposes `/v1/chat/completions`.
>
> If OpenClaw runs in WSL and cannot reach a server on the Windows host, replace `127.0.0.1` / `localhost` with the Windows host IP as seen from WSL.

### Ollama model registration

For the Ollama option in Step 4, add or update `models.providers.ollama.models[]` explicitly. Merge this example into the existing configuration rather than replacing unrelated settings. The native Ollama API uses port 11434 without a `/v1` suffix:

```json
{
  "models": {
    "mode": "merge",
    "providers": {
      "ollama": {
        "baseUrl": "http://127.0.0.1:11434",
        "apiKey": "ollama-local",
        "api": "ollama",
        "models": [
          {
            "id": "qwen3.6:27b",
            "name": "qwen3.6:27b",
            "contextWindow": 65536,
            "maxTokens": 8192
          }
        ]
      }
    }
  }
}
```

Use the exact tag from `ollama list`, and match the context window to your model server settings. See the [OpenClaw Ollama configuration reference](https://docs.openclaw.ai/providers/ollama) for discovery and manual-registration options.

### Select the model and start the Gateway

Set the default model using the provider-qualified ID for your chosen backend. For vLLM, replace the model ID with the one returned by `/v1/models`:

```bash
openclaw models set vllm/nvidia/Qwen3.6-35B-A3B-NVFP4
```

For the Ollama example instead, use:

```bash
openclaw models set ollama/qwen3.6:27b
```

If the Gateway service is already running, run `openclaw gateway restart` to reload the configuration. If no service was installed, run `openclaw gateway` in a separate terminal and leave it running. Use `openclaw gateway status` to check a service installation before continuing.

## Step 6. Verify the setup

1. Run `openclaw dashboard --no-open` to display the **Control UI** URL. Open it in a browser on the Gateway host, or use an SSH tunnel when browsing from your client computer. Use the access token if required; keep tokenized URLs private. See [remote access](https://docs.openclaw.ai/gateway/remote) for tunneling instructions.
2. Start a **new** conversation and send a short message.
3. If you get a reply from the agent, the setup is working.

You can also ask OpenClaw which model it’s using. In the gateway chat UI you can switch models by typing: **`/model MODEL_NAME`**.

## Step 7. Optional: add skills and learn more

- **Skills** add capabilities but also risk; only enable skills you trust (for example, community-vetted ones). To add a skill:
  - Ask OpenClaw to configure a skill, or
  - Use the sidebar in the web UI to enable skills, or
  - Browse [Clawhub](https://docs.openclaw.ai/clawhub) for community skills.

- For more usage and configuration details, see the [OpenClaw documentation](https://docs.openclaw.ai).

## Troubleshooting

| Symptom | Cause | Fix |
|---------|--------|-----|
| OpenClaw dashboard URL not loading | Gateway not running or wrong host/port | **Restart the OpenClaw gateway** so it reloads `~/.openclaw/openclaw.json`. **Verify:** Check that the gateway process is running with `pgrep -f openclaw` or `ps aux \| grep openclaw`. **Find URL/token:** Check the original installer output (scroll up in your terminal) or look in gateway logs (typically `~/.openclaw/logs/`) for the dashboard URL and access token |
| "Connection refused" to model (for example localhost:8000) | Local inference server not running, still loading, or wrong port | Confirm the backend is up (`curl http://localhost:8000/v1/models` for vLLM, or your Ollama status checks) and that `baseUrl` in `openclaw.json` matches the server |
| OpenClaw says no model available | Provider not configured or model handle mismatch | Add the provider to `~/.openclaw/openclaw.json` and ensure `id`/`name` exactly match the served handle |
| Out-of-memory or very slow inference | Model too large for available GPU memory or other GPU workloads | Use a smaller model (see the [vLLM playbook](https://build.nvidia.com/playbooks/vllm/intermediate) recipes), lower context length / GPU memory utilization for vLLM, free GPU memory (close other apps), or check usage with `nvidia-smi` |
| WSL cannot reach model server on Windows host | `localhost` inside WSL is not the Windows host | Replace `127.0.0.1` / `localhost` in OpenClaw `baseUrl` with the Windows host IP as seen from WSL |
| Install script fails or dependencies missing | Missing system packages | Install curl and any required build tools; see [OpenClaw documentation](https://docs.openclaw.ai) for current requirements |
| Config changes not applied | Gateway not reloaded | Restart the OpenClaw gateway so it reloads `~/.openclaw/openclaw.json` |
