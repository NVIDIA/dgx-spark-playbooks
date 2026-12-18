# Run Hermes Agent with a Local LLM

> Chat from the terminal against local vLLM with the self-improving Nous Research agent (Telegram optional)

## Table of Contents

- [Overview](#overview)
- [Instructions](#instructions)
  - [3a. Installer basics](#3a-installer-basics)
  - [3b. Point Hermes at your local model](#3b-point-hermes-at-your-local-model)
  - [3c. Choose the terminal backend](#3c-choose-the-terminal-backend)
  - [3d. Finish the wizard and verify](#3d-finish-the-wizard-and-verify)
  - [O1. Verify outbound HTTPS to Telegram](#o1-verify-outbound-https-to-telegram)
  - [O2. Configure the Telegram gateway](#o2-configure-the-telegram-gateway)
- [Troubleshooting](#troubleshooting)
  - [Start over from scratch](#start-over-from-scratch)

---

## Overview

## Basic idea

[Hermes Agent](https://github.com/NousResearch/hermes-agent) is a **self-improving** AI agent built by [Nous Research](https://nousresearch.com). It runs as a terminal TUI on your machine and, through a built-in gateway, can also be reached from messaging platforms like Telegram, Discord, and Slack. It creates skills from experience, improves them during use, persists memory across sessions, and can run scheduled tasks via its built-in cron.

Running Hermes and its LLM **fully on your hardware platform** keeps conversations and data private and avoids ongoing cloud API costs. You can serve a large local model for stronger reasoning quality and chat from the terminal. An optional messaging gateway (for example Telegram) can reach the same agent from your phone while inference stays local.

## What you'll accomplish

Install Hermes on your hardware platform and connect it to a local LLM served by **vLLM**, which you set up with the [vLLM playbook](https://build.nvidia.com/playbooks/vllm/intermediate) for a single device or the [vLLM cluster playbook](https://build.nvidia.com/playbooks/vllm-cluster/intermediate) for a cluster. Chat with the agent from the terminal. Optionally set up a Telegram bot later if you want messaging access.

- Set up the inference backend with vLLM  
- Install Hermes and configure it against the local vLLM endpoint  
- Chat from the Hermes terminal (TUI)  
- Optionally set up Telegram messaging (see Instructions — optional section at the bottom)  
- Resume past sessions, switch models, update, and uninstall using the `hermes` CLI

## Popular use cases

- **Personal secretary**: With access to your inbox, calendar, and files, OpenClaw can help manage your schedule, draft replies, send reminders, and find meeting slots.  
- **Proactive project management**: Check project status over email or messaging, send status updates, and follow up or send reminders.  
- **Research agent**: Combine web search and your local files to produce reports with personalized context.  
- **Install helper**: Search for apps/libraries, run installations, and debug errors using terminal access (larger models recommended).

## What to know before starting

**Required:**

- Basic use of the Linux terminal and a text editor  
- Familiarity with Docker and vLLM, or willingness to follow the [Serve LLMs with vLLM](https://build.nvidia.com/playbooks/vllm/intermediate) playbook (single device) or the [vLLM cluster](https://build.nvidia.com/playbooks/vllm-cluster/intermediate) playbook (cluster) first
- Awareness of the security considerations below

**Optional:**

- A Telegram account if you want to use the messaging gateway

## Supported hardware platforms

Use the matrix below to confirm your hardware platform and the default local inference recipe used in this playbook.

| Hardware platform | OS | Memory  | Multi-node capable hardware |
| :---- | :---- | :---- | :---- |
| **DGX Spark** | DGX OS (Linux) | 64GB or 128GB Unified Memory  | — |
| **DGX Station** | DGX OS (Linux) | 748GB coherent memory | — |

> [!NOTE] Only platforms listed in the Supported hardware platforms table above are covered by this playbook.

## Important: security and risks

AI agents that can execute commands and reach external services introduce real risks. Read the upstream guidance, especially the dedicated security topics: [Hermes Agent — Security](https://hermes-agent.nousresearch.com/docs/user-guide/security).

Main risks:

1. **Data exposure**: Personal information or files on your hardware may be leaked through agent actions or optional messaging channels.  
2. **Unauthorized access**: A messaging bot left open to anyone who finds it can be misused; a model endpoint exposed beyond `localhost` can be abused.

You cannot eliminate all risk; proceed at your own risk. **Recommended security measures:**

- If you enable Telegram (optional), **restrict the bot** by entering one or more numeric Telegram user IDs at the *"Allowed user IDs"* prompt. Leaving this blank allows anyone who finds the bot to use it.  
- Keep the vLLM endpoint bound to the hardware platform; do not forward `http://<host-ip>:8000` to your LAN or the public internet without strong authentication.  
- Run Hermes on hardware dedicated to this purpose where possible, and only place files on it that the agent is allowed to access.  
- **Monitor activity**: Periodically review Hermes session history and, if you installed a gateway, its service logs (`sudo journalctl -u <hermes-gateway-unit> -e`).

## Prerequisites

**Hardware requirements**

- Supported hardware platform — see Supported hardware platforms matrix above  
- Sufficient memory for the model you serve with vLLM (see the [vLLM playbook](https://build.nvidia.com/playbooks/vllm/intermediate) for single-device recipes or the [vLLM cluster playbook](https://build.nvidia.com/playbooks/vllm-cluster/intermediate) for clusters)

**Software requirements**

- Linux with terminal (SSH or local) access  
- `curl` and `git` installed (verified in Step 1 of the instructions)  
- Interactive terminal access for the setup wizard and any `sudo` password prompts. Non-interactive SSH is supported with the config-command fallback in the Instructions tab.  
- Docker with the NVIDIA Container Toolkit, plus a HuggingFace token to download the model  
- (Optional but recommended) A supported messaging account (e.g. Telegram) to access the agent remotely

## Time & risk

- **Estimated time:** 30 MIN for install and first-time terminal setup; model download time depends on size and network speed. Optional Telegram setup adds time.  
- **Risk level:** **Medium** — the agent can execute commands and persist skills. Risk increases if you enable an optional messaging gateway without restricting allowed user IDs, or expose the local model endpoint beyond `localhost`. Always follow the security measures above.  
- **Rollback:** Run `hermes uninstall` as your normal user (without `sudo`) to remove Hermes, its user gateway service, and shell-profile entries. Optionally disable user linger (`loginctl disable-linger "$USER"`, only if no other user services rely on linger—disabling it stops user services after your last logout) and remove `~/.hermes` manually for a full reset (see Cleanup in Instructions and the Troubleshooting tab). Stop the vLLM container separately (`docker rm` / `docker rmi`) if desired.  
- **Last Updated:** 10/21/2026
  - Removed the Agent-ready Models tab; set up the inference backend from the vLLM playbook (single device) or the vLLM cluster playbook (cluster)
  - Aligned DGX Station guidance with DeepSeek V4 Flash 0731 in the vLLM Advanced tab; QA verified Hermes chat and tool use with `medium` reasoning
  - Telegram messaging moved to an optional section at the bottom of Instructions; core path is terminal-only

## Instructions

> [!NOTE] These instructions target **Linux** on a supported hardware platform. Keep a separate terminal running vLLM while you install and use Hermes. Telegram messaging is **optional** — complete Steps 1–8 for terminal use first; only then follow the optional Telegram section at the bottom if you want a messaging gateway.

## Step 1. Verify your environment

Before installing Hermes, confirm that your hardware platform is running Linux, has network access, and exposes the basic command-line tools used during install.

```shell
uname -a
curl --version
git --version
```

**What to look for:** A healthy system typically shows **Linux** in the `uname -a` output. Confirm that `curl --version` and `git --version` print version lines without errors.

## Step 2. Set up the inference backend with vLLM

Hermes will be configured against a local, OpenAI-compatible endpoint, so an inference backend must be running before you launch the Hermes installer. Set one up with the vLLM playbooks, which cover model and recipe selection for your hardware platform:

- **Single device:** follow [Serve LLMs with vLLM](https://build.nvidia.com/playbooks/vllm/intermediate).
- **DGX Station recommended model:** follow the [vLLM Advanced tab](https://build.nvidia.com/playbooks/vllm/advanced) for DeepSeek V4 Flash 0731 and its GB300 GPU selection instructions.
- **Cluster:** follow [Serve LLMs with vLLM on a cluster](https://build.nvidia.com/playbooks/vllm-cluster/intermediate).

Choose a model that supports tool calling, and keep the server running in a **separate terminal** (or as an NVIDIA Sync app) so it can run alongside Hermes. Note the model ID it serves. If Hermes runs on the same device as vLLM, the OpenAI-compatible API is at `http://localhost:8000/v1`; otherwise use the address of the node that serves the API.

Once the server reports that it is ready, verify the API on **8000** in another terminal. A healthy server returns **JSON** with a top-level **`"data"`** array listing the served model:

```shell
curl -sS http://localhost:8000/v1/models
```

You should see the model ID you served in the returned list.

> [!NOTE] Keep the vLLM endpoint bound to the hardware platform only. Do not forward `http://<host-ip>:8000` to your LAN or the public internet without strong authentication.

## Step 3. Install Hermes

The steps below were verified against **Hermes Agent v0.18.0 (2026.7.1) · upstream `676236bb`**. Newer installer versions may word prompts differently or reorder them; follow the closest matching prompt.

Run the installer from an **interactive terminal** on the hardware platform. If you are connected over SSH, use a normal SSH session where you can answer prompts and enter your `sudo` password when requested. If you run the installer from a non-interactive automation shell, Hermes can install but the setup wizard and optional system-package prompts may be skipped; use the **Non-interactive SSH fallback** below in that case.

```shell
curl -fsSL https://raw.githubusercontent.com/NousResearch/hermes-agent/main/scripts/install.sh | bash
```

The installer walks you through an interactive setup wizard. In a terminal session, it also registers a user-level systemd gateway service (`hermes-gateway.service`) and enables `loginctl` linger for your user so background services survive SSH logout (see Step 8 Cleanup to revert both). This playbook uses the **Blank Slate** path, which keeps the wizard short — basics, model endpoint, and terminal backend. Messaging gateways (including Telegram) are optional and configured later only if you want them. The subsections below follow the wizard's prompt order.

> [!IMPORTANT] **OpenClaw on the same machine (out of scope for this playbook):** If another tool such as **OpenClaw** was installed previously, the Hermes installer may ask whether you want to **import** or **migrate** from it. For the steps in *this* playbook, answer **`n`** (no) so Hermes does not pull in OpenClaw configuration. Mixing migrations can leave gateway or messaging state inconsistent; if you already migrated by mistake, prefer a clean reinstall (see **Start over from scratch** in the Troubleshooting tab) before continuing.

### 3a. Installer basics

1. **"Install ripgrep for faster file search ffmpeg for TTS voice messages? [Y/n]"** — Press **Enter** to accept the default and install both helpers. If `sudo` asks for your password, enter your Linux user password. If you skip this step or run without a terminal, Hermes still works, but file search falls back to slower tools and TTS voice-message support is limited. You can install the helpers later with `sudo apt install -y ripgrep ffmpeg`.  

2. **"How would you like to set up Hermes?"** — Choose **Blank Slate**. It starts with everything off except the bare minimum, still offers the provider prompts used in the rest of this step, and lets you opt in to individual capabilities later. For context on the other options: **Quick Setup** does not offer provider selection — it signs in through [**https://portal.nousresearch.com**](https://portal.nousresearch.com) (registration or login required) instead, so it won't point Hermes at the local model endpoint on your hardware — and **Full setup** walks through every provider, tool, and plugin option — this playbook uses Blank Slate to get users started quickly.

### 3b. Point Hermes at your local model

1. **"Select provider"** — The wizard lists many hosted providers; scroll past them and choose **Custom endpoint (enter URL manually)** so Hermes can be pointed at the model endpoint running on your hardware. (If the machine already has saved endpoints, entries like **Local (localhost:8000)** appear near the bottom of the list — selecting the matching saved entry works too.)  

2. **"API base URL [e.g. https://api.example.com/v1]:"** — *If this prompt appears*, enter the URL of your local model server. For the local vLLM endpoint from Step 2, use `http://localhost:8000/v1`. (Depending on installer version or prior config, this question is sometimes skipped when the endpoint is already inferred—continue with the prompts you do see.)  

3. **"API key [optional]"** — Leave blank and press **Enter**; vLLM does not require a key for a local model.  

4. **Model selection** — The installer lists the models served by your local endpoint (vLLM reports these via `/v1/models`). Select the model ID you served with vLLM in Step 2.  

5. **"Context length in tokens [leave blank for auto-detect]:"** — Press **Enter** to let Hermes auto-detect the context length from the served model.  

6. **"Display name [Local (localhost:8000)]"** — Press **Enter** to accept the suggested label, or type a custom name to identify this endpoint in the Hermes UI.

#### DGX Station: DeepSeek V4 Flash 0731 settings

On DGX Station, serve DeepSeek V4 Flash 0731 with the vLLM playbook's [Advanced tab](https://build.nvidia.com/playbooks/vllm/advanced), using the recommended [0731 recipe](https://nvidia.github.io/local-ai-inference-recipes/hardware/dgx-station/index.html?model=deepseek%2Fdeepseek-v4-flash-0731&os=linux&backend=vllm&memory=&precision=fp4-fp8-mixed&variant=&memoryConfig=748). Use the exact model ID returned by `/v1/models` in the prompts above.

Keep Hermes's `medium` reasoning setting. QA validated CLI chat, a terminal-tool round trip, and a multi-turn TUI session with this setting on 2026-10-21, using a DGX Station GB300, driver 610.43.02, and `vllm/vllm-openai:v0.31.0`. The vLLM API checks, including tool-result continuation, also passed. The installation walkthrough elsewhere on this page was verified with Hermes Agent v0.18.0.

If you previously set reasoning to `"none"` for the older V4.1 Flash path, update the existing setting in `~/.hermes/config.yaml` when switching to 0731:

```yaml
agent:
  reasoning_effort: "medium"
```

Then verify chat and a tool round trip:

```shell
hermes -z "Reply exactly HERMES_OK"
hermes -z "Use the terminal tool to run exactly: printf HERMES_TOOL_OK. Do not run any other command. Report the command output."
```

The second command should report `HERMES_TOOL_OK`. This validation covers the 0731 checkpoint and recipe; it does not establish a fix for the older V4.1 Flash startup or reasoning errors.

**Non-interactive SSH fallback:** If the installer prints **"Setup wizard skipped (no terminal available)"**, or if you are validating the playbook through non-interactive SSH, configure the local vLLM endpoint with Hermes' config command instead of the prompts above:

```shell
export PATH="$HOME/.local/bin:$PATH"
hermes config set model.provider custom
hermes config set model.base_url http://localhost:8000/v1
hermes config set model.default <served-model-id>
hermes -z "Reply exactly HERMES_OK"
```

Replace `<served-model-id>` with the model ID returned by `curl -sS http://localhost:8000/v1/models`. The last command should return `HERMES_OK`, confirming that Hermes can call the local vLLM model without opening the TUI.

### 3c. Choose the terminal backend

1. **"Select terminal backend:"** — Choose **Keep current (local)** (or **Local** if no current option is shown). This determines where Hermes executes shell commands when the agent uses its terminal tool; the local backend runs them directly on the hardware platform, which is what this playbook assumes. The other options (Docker, Modal, SSH, Daytona, Singularity/Apptainer) run commands in containers or off-box environments and are out of scope here.

### 3d. Finish the wizard and verify

1. **"Your minimal agent is ready. What next?"** — Choose **Start with everything disabled — finish now (most minimal)**. You can enable capabilities later at any time.  

2. **Reload your shell** to make the `hermes` command available, then verify the command resolves:

```shell
source ~/.bashrc
export PATH="$HOME/.local/bin:$PATH"
which hermes
```

3. **Verify the model wiring.** Run `hermes` to open the TUI, type `hello`, and press **Enter**; the agent should respond, confirming that the model endpoint and Hermes are wired up correctly. When you're done, type `/exit` to leave the chat and return to your shell. On exit, Hermes prints the exact command needed to resume this conversation later — `hermes --resume <sessionId>`. Save it if you want to pick up where you left off.

You now have a working Hermes install for terminal use. Steps 4–8 below are optional operational tasks. Messaging (Telegram) is covered only in the **optional** section at the end of this page.

## Step 4. Switch to a different model

You configured an initial model during the Hermes install. To switch to a different one later, restart vLLM serving the new model handle, then re-point Hermes at the same local endpoint.

1. Stop the current vLLM server, then use the recipe for the new model in the [Serve LLMs with vLLM](https://build.nvidia.com/playbooks/vllm/intermediate) playbook (or the [vLLM cluster](https://build.nvidia.com/playbooks/vllm-cluster/intermediate) playbook for a cluster). Do not reuse the previous model's settings for a different model unless that recipe documents them.

2. Launch the Hermes model picker:

```shell
hermes model
```

3. At the **"Select Provider"** prompt, choose **Custom endpoint (enter URL manually)**.  

4. **If you see the “API base URL” prompt**, enter the same local vLLM endpoint as before:

```text
http://localhost:8000/v1
```

5. When Hermes lists the models served by the endpoint, choose the one you just started serving. Hermes will use it for subsequent sessions.

If you are in a non-interactive SSH session, switch models with config commands instead:

```shell
hermes config set model.provider custom
hermes config set model.base_url http://localhost:8000/v1
hermes config set model.default <new-model-handle>
hermes -z "Reply exactly MODEL_OK"
```

## Step 5. Configure tools

The Blank Slate install from Step 3 starts with the agent's tools disabled. To enable more tools or modify the existing tool configuration, run:

```shell
hermes tools
```

This opens the same multi-select tool list as the setup wizard (web search, browser automation, terminal, file operations, code execution, and more). Toggle entries with **SPACE** and press **ENTER** to confirm.

## Step 6. Resume a previous Hermes session

To pick up a past conversation, launch Hermes with the `--resume` flag and the session ID printed when you exited that chat:

```shell
hermes --resume <sessionId>
```

The TUI will reopen with the prior conversation history restored, ready for follow-up prompts.

## Step 7. Update Hermes

To upgrade an existing Hermes installation to the latest release, run:

```shell
hermes update
```

The command pulls the latest Hermes version, applies any required dependency changes, and restarts the gateway service if one is installed so the new version takes effect.

## Step 8. Cleanup

> [!WARNING] This removes the Hermes installation and any gateway service you configured. By default, `~/.hermes/` (configuration, conversation history, and skills) is preserved unless you opt into a full uninstall at the on-screen prompt.

If you started vLLM in Step 2, stop the server. If you launched it as an NVIDIA Sync custom app from the [Serve LLMs with vLLM](https://build.nvidia.com/playbooks/vllm/intermediate) playbook, stop it from NVIDIA Sync.

Run cleanup from an **interactive terminal** as your normal user (**do not use `sudo`** — `sudo hermes uninstall` fails with a UID ownership error on a user install and creates a root-owned `/root/.hermes` directory). The uninstaller may refuse non-interactive subprocesses and asks whether to keep data or perform a full uninstall. For a full wipe, choose **Full uninstall** and type **`yes`** at the confirmation prompt.

```shell
export PATH="$HOME/.local/bin:$PATH"
hermes uninstall
```

Follow the on-screen prompts to confirm removal. The uninstaller typically:

- Stops and removes the user systemd gateway service (`hermes-gateway.service`, if present).
- Removes the `hermes` wrapper script and the PATH entries added to your shell profile.
- Deletes the Hermes application directory.

If you separately registered a **system-scope** gateway unit (via `gateway install --system`), stop and disable it before or after uninstalling (`sudo systemctl disable --now <hermes-gateway-unit>`), then remove its unit file under `/etc/systemd/system/` and run `sudo systemctl daemon-reload`.

**User linger:** The installer enables `loginctl` linger for your user so `hermes-gateway.service` survives SSH logout, and `hermes uninstall` leaves linger enabled. Disabling linger stops user services after your last logout — run this only if no other user services rely on linger:

```shell
loginctl disable-linger "$USER"
```

**Data directory:** The **`~/.hermes`** directory (configuration, sessions, skills) is **not always removed** by `uninstall`, depending on the options you choose at prompts. After uninstall, check whether it still exists:

```shell
ls -la ~/.hermes
```

If you intend a **full** removal, delete it manually (this is irreversible):

```shell
rm -rf ~/.hermes
```

## Step 9. Tips & Tricks

1. **Inspect the agent's reasoning for observability.** Inside the TUI, run `/reasoning show` to surface the model's intermediate reasoning alongside its responses. This is especially useful for following the agent's progress on multi-step or complex problems and for debugging unexpected answers.  
2. **Try a multi-step task to trigger skill creation.** For example, ask the agent how to set up email — Hermes will walk through the configuration with you and, on completing a non-trivial task like this, may autonomously persist a reusable skill so the next email-related request is faster.  
3. **Configure scheduled automations via the built-in cron**. For example, ask Hermes to check the price of a product online once a day. If you also set up the optional Telegram gateway below, Hermes can deliver each result through that channel.

---

## Optional — Set up messaging

Skip this entire section if you only need the Hermes terminal (TUI) or Desktop app. Setting up a messaging app requires an account. In this guide, we will walk through setting up Telegram as an example. Telegram requires outbound HTTPS to Telegram’s cloud API and is not required for local chat.

### O1. Verify outbound HTTPS to Telegram

> [!NOTE] On some corporate or lab networks, **outbound HTTPS to `api.telegram.org` is blocked**, which produces a working local install but a **bot that never responds**. Before gateway setup, run this check from your PC

```shell
curl -sS --connect-timeout 10 -o /dev/null -w "HTTP %{http_code}\n" https://api.telegram.org/
```

You should see an **HTTP status line** such as **`HTTP 404`**, **`HTTP 200`**, or **`HTTP 302`**. The important part is that the request **completes over TLS** without hanging. **Timeouts**, **“Could not resolve host”**, or **connection refused** mean the gateway will not reach Telegram from this network—try a path that allows that traffic (for example a personal hotspot) or ask your network administrator to allow **HTTPS to `api.telegram.org`**.

### O2. Configure the Telegram gateway

The Blank Slate install skips messaging setup. Configure Telegram with:

```shell
hermes gateway setup
```

1. **"Select platforms to configure:"** — The command shows a multi-select list of messaging platforms. Navigate to **Telegram**, press **SPACE** to select it, then press **ENTER** to confirm. The remaining steps use Telegram as the example; the same flow applies to other supported gateways.  

   > [!TIP] **If Telegram questions are skipped:** Some users see **“Setup complete”** or **“Messaging Platforms (Gateway) configuration complete!”** immediately after choosing Telegram, without token or user-ID prompts. That usually means a prior partial Telegram state exists. Re-run **`hermes gateway setup`** and select Telegram again to supply the bot token and allowed user IDs. (If the CLI suggests `hermes setup gateway` but that flow still skips prompts, use **`hermes gateway setup`**. If it keeps skipping, see **Start over from scratch** in the Troubleshooting tab.) Follow the printed **`sudo`** lines to register the gateway service (if a printed `sudo hermes …` command fails with `command not found`, see the Troubleshooting tab).  

2. **"Telegram bot token:"** — Open Telegram and start a chat with [@BotFather](https://t.me/BotFather), follow its guided flow to create a new bot, then paste the token BotFather returns into this prompt. **Tip:** Installing [Telegram Desktop](https://desktop.telegram.org/) on the same machine as your SSH session lets you **copy the token from Telegram and paste into the terminal** without retyping it from your phone. The terminal will not echo any characters as the token is pasted — this is expected. Press **Enter** to submit; the installer should respond with `Telegram token saved`.  

3. **"Allowed user IDs (comma-separated, leave empty for open access):"** — To restrict the bot to specific Telegram accounts, follow the on-screen instructions to look up your numeric Telegram user ID, then enter one or more IDs separated by commas. Leaving this field blank allows anyone who can reach the bot to use it, which is generally not recommended.  

4. **"Use your user ID (<your-id>) as the home channel? [Y/n]:"** — Press **Enter** to accept. This designates your own Telegram account as the default channel Hermes will use for proactive messages and scheduled deliveries.  

5. **"Install the gateway as a systemd service? (runs in background, starts on boot) [Y/n]:"** — Press **Enter** to accept. The gateway will run as a background service.  

6. **"Choose how the gateway should run in the background:"** — Choose **System service** if you want Hermes to start at boot without requiring an interactive login. The service will still run under your user account so it can read your Hermes configuration; only installation requires `sudo`. If this prompt doesn't appear or you need to (re)install the service manually, run `sudo "$(which hermes)" gateway install --system --run-as-user "$USER"`.  

7. **Verify the gateway.** After configuration, confirm the gateway unit is active and recent logs look healthy (replace `<hermes-gateway-unit>` with the **exact** `*.service` name the installer printed—often something containing `hermes` and `gateway`):

```shell
systemctl list-units --type=service --all | grep -i hermes
systemctl --user list-units --type=service --all | grep -i hermes
sudo systemctl status <hermes-gateway-unit>
sudo journalctl -u <hermes-gateway-unit> -e --no-pager -n 50
```

   If `systemctl status` or `systemctl --user status` shows **active (running)** and logs are not repeating connection errors to Telegram, the service side is in good shape. If logs show TLS timeouts or “connection refused” to Telegram hosts, re-run the **outbound HTTPS** check in **O1** above.



8. **Talk to Hermes from Telegram.** The gateway is now running as a background service, so you can reach Hermes from any Telegram client without a terminal session:  

   - Open Telegram (mobile or desktop) and search for your bot by the username you assigned through @BotFather.  
   - Open the chat with the bot and tap **Start** (or send `/start`) on first contact.  
   - Send the message **`hello`**. Hermes will reply through the bot, confirming the gateway is wired to your hardware and the underlying model.

   > [!NOTE] After **`/start`**, Telegram may show a generic **“Unknown command”**-style message from the bot. That can be normal for bots that only implement free-form chat. **Ignore that message and send `hello` anyway**—Hermes should respond to normal text once the gateway and model are healthy.



   From here you can send any prompt you would normally type in the TUI — Hermes will run on your hardware platform and stream the response back to Telegram.

## Troubleshooting

## Common issues

| Symptom | Cause | Fix |
| :---- | :---- | :---- |
| `hermes: command not found` after install | Shell profile not reloaded in the current session | Run `source ~/.bashrc` (or `source ~/.zshrc`) and retry. Open a new terminal if the issue persists. |
| `source ~/.bashrc` works in an interactive terminal, but `hermes` is still missing from a scripted SSH command | Many Ubuntu `.bashrc` files return early for non-interactive shells before the installer-added PATH lines run | In automation, run `export PATH="$HOME/.local/bin:$PATH"` before `hermes`, or call `~/.local/bin/hermes` directly. |
| `sudo: hermes: command not found` during system gateway install or printed `sudo hermes …` steps | `sudo` resets `PATH` and does not see the user-level `hermes` shim | Run `which hermes` as your normal user, then invoke that path with sudo for system-scope gateway commands, e.g. `sudo "$(which hermes)" gateway …`. For uninstall, run plain `hermes uninstall` as your normal user (without `sudo`). |
| `HTTP 400: DeepSeek V4.1 reasoning_effort must be low, high, xhigh, max, or an integer…` on the first chat (older DGX Station V4.1 Flash path) | The older V4.1 Flash configuration did not accept `medium`; this error was not observed in QA's recommended 0731 test | Follow the vLLM Advanced tab for DeepSeek V4 Flash 0731 and the Instructions section “DGX Station: DeepSeek V4 Flash 0731 settings”; `medium` passed with 0731. For the older V4.1 path only, the documented workaround was `agent.reasoning_effort: "none"` (quoted) in `~/.hermes/config.yaml`. |
| `duplicate field \`reasoning\`` after a tool call (older DGX Station V4.1 Flash path) | In the older tested configuration, follow-up requests carried both `reasoning` and `reasoning_content`, which vLLM's Rust frontend rejected | The recommended 0731 path passed tool-result continuation and Hermes tool use with `medium`. For the older V4.1 path only, the documented workaround was `hermes --reasoning none` or the quoted config setting above; `hermes config set agent.reasoning_effort none` wrote an empty value. These 0731 results do not establish a V4.1 fix. |
| Installer prints **"Setup wizard skipped (no terminal available)"** | The installer was launched from a non-interactive shell, CI job, or SSH command without a usable TTY | Either re-run `hermes setup` in an interactive terminal, or configure the endpoint directly: `hermes config set model.provider custom`, `hermes config set model.base_url http://localhost:8000/v1`, and `hermes config set model.default <served-model-id>` (the ID returned by `curl http://localhost:8000/v1/models`). |
| Installer cannot install `ripgrep` / `ffmpeg`, or prints `Non-interactive mode and no terminal available` | Optional helper install needs `sudo`, but the current shell cannot prompt for a password | Install manually in an interactive terminal with `sudo apt install -y ripgrep ffmpeg`. Hermes still runs without them, but file search is slower and TTS voice-message support is limited. |
| Browser tools show `system dependency not met`, or Playwright Chromium install fails | Playwright needs Linux shared libraries installed through `sudo`, and the installer could not obtain sudo access | Core chat still works. To enable browser tools, run `cd ~/.hermes/hermes-agent && npx playwright install --with-deps chromium` in an interactive terminal and enter your sudo password. |
| You want the gateway to start at boot, but `hermes gateway install` creates a user service | Current Hermes installs a user service by default unless `--system` is supplied | Use `sudo "$(which hermes)" gateway install --system --run-as-user "$USER"` (or replace `$(which hermes)` with `~/.local/bin/hermes` if needed). |
| `hermes uninstall --yes` says it requires an interactive terminal, or still prompts for uninstall options | The uninstaller protects data deletion and expects a real TTY for confirmation | Run it directly in your terminal, or allocate a TTY over SSH (`ssh -t <host> 'hermes uninstall'`). For a full wipe, select **Full uninstall** and type `yes` when prompted. |
| Installer asks about **OpenClaw import / migration** | Another agent framework was previously installed | For this playbook, answer **`n`**. OpenClaw migration is **out of scope** here and can leave gateway or messaging state confusing. If you already migrated by mistake, use **Start over from scratch** below. |
| `~/.hermes` still exists after `uninstall` | Uninstaller preserves data unless you explicitly remove it | This is expected in some flows. Remove manually only if you want a full wipe: `rm -rf ~/.hermes` (see **Start over from scratch**). |
| Hermes installer can't list any models at the model-selection prompt | vLLM is not running yet or is still loading the checkpoint | Sanity-check the endpoint in another terminal: `curl http://localhost:8000/v1/models` should return a `"data"` array containing your served model ID. If it is empty or unreachable, confirm the vLLM container is up and has finished loading (watch its terminal for the ready message), then re-run the Hermes installer. |
| `Connection refused` to `http://localhost:8000/v1` from Hermes | vLLM server not running, still loading, or wrong port | Confirm the vLLM container is up and listening on `8000` (`docker ps`, then `curl http://localhost:8000/v1/models`). If it exited, relaunch it (see Instructions — Step 2). |
| Out-of-memory or very slow inference | Served model is too large for available GPU memory, or other GPU workloads are competing | Check usage with `nvidia-smi`, free GPU memory by closing other workloads, or relaunch vLLM with a lower `--gpu-memory-utilization` / `--max-model-len` (or a smaller model handle) and re-point Hermes via `hermes model`. |
| `hermes update` fails or the gateway does not restart | Gateway service still bound to the previous version, or insufficient permissions on a system-service install | Re-run `sudo "$(which hermes)" update` if the gateway was installed as a **System service** and plain `hermes update` cannot restart it. If the service is stuck, restart it manually: `sudo systemctl restart <hermes-gateway-unit>`. |
| Cannot resume a previous session | The `<sessionId>` value is missing or wrong | Use `hermes --resume <sessionId>` with the exact ID Hermes printed when you `/exit` that chat. If the ID is lost, start a new session with `hermes` (omit `--resume`). |

### Start over from scratch

If gateway or messaging state is inconsistent (for example after an accidental OpenClaw migration), first stop and disable any optional system-scope gateway unit you registered (as in Instructions — Step 8), then uninstall Hermes as your normal user (without `sudo`), remove leftover data, and re-run Instructions from Step 3:

```shell
export PATH="$HOME/.local/bin:$PATH"
hermes uninstall
rm -rf ~/.hermes
```

Then reinstall with the installer command in Instructions — Step 3. (The interactive installer enables user `loginctl` linger; if you prefer linger disabled afterward and no other user services rely on it, run `loginctl disable-linger "$USER"` after reinstalling, noting that the user gateway will stop on logout.)

> [!NOTE] Some hardware platforms use Unified Memory Architecture (UMA), which shares memory dynamically between the GPU and CPU. If you hit memory errors even when within total capacity, flush the buffer cache:

```shell
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
```

---

## Optional — Telegram messaging issues

Only relevant if you followed the optional Telegram section at the bottom of Instructions.

| Symptom | Cause | Fix |
| :---- | :---- | :---- |
| Telegram bot never answers; gateway logs show timeouts or TLS errors to `api.telegram.org` | Outbound **HTTPS to Telegram is blocked** on the current network (common on locked-down corporate LANs) | From the hardware platform, run the HTTPS check in Instructions — **Optional — Set up Telegram messaging**. If it hangs or fails, move to a network that allows Telegram **or** ask IT to allow HTTPS to **`api.telegram.org`**. Terminal Hermes can still work without Telegram. |
| Choosing **Telegram** during gateway setup immediately shows “setup complete” without token / user ID prompts | Stale or partial Hermes gateway config; installer short-circuit | After `source ~/.bashrc`, run **`hermes gateway setup`**, select Telegram, and complete token and allowed-user steps. Install or restart the systemd service using the printed commands (with `sudo "$(which hermes)"` if needed). |
| `/start` shows “Unknown command” (or similar) in Telegram | Bot does not define a custom `/start` handler | Send a normal text message such as **`hello`** after `/start`. Hermes responds to conversational text, not necessarily slash commands. |
| Pasting the Telegram bot token shows nothing on the screen | Expected — the installer hides token characters as a security measure | Paste the token, then press **Enter**. The installer should respond with `Telegram token saved`. |
| Telegram bot does not reply when you send `hello` | Gateway service not running, your account is not in the allowed user IDs list, **or outbound HTTPS to Telegram is blocked** | (1) Confirm Telegram HTTPS from the hardware (Instructions — optional Telegram section). (2) List Hermes units with `systemctl list-units --type=service --all`, locate the gateway unit by name, then `sudo systemctl status <hermes-gateway-unit>` and `sudo journalctl -u <hermes-gateway-unit> -e --no-pager -n 80`. (3) If logs show reachability to Telegram but messages are ignored, verify your numeric user ID is in the allowed list via `hermes gateway setup` or the [Hermes messaging gateway docs](https://hermes-agent.nousresearch.com/docs/user-guide/messaging). |
