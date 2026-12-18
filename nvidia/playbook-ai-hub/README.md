# Set Up RTX Spark as Your Always-On AI Hub

> Accelerate AI and productivity with a remote, always available RTX Spark compact desktop

## Table of Contents

- [Remote Access](#remote-access)
  - [Microsoft Remote Desktop](#microsoft-remote-desktop)
  - [Chrome Remote Desktop](#chrome-remote-desktop)
  - [RealVNC Connect](#realvnc-connect)
  - [Check your connection](#check-your-connection)
- [Agents](#agents)
  - [Use the agent app on another PC (advanced)](#use-the-agent-app-on-another-pc-advanced)
- [Inference](#inference)
  - [Route A: NVIDIA PAIR](#route-a-nvidia-pair)
  - [Route B: Tailscale](#route-b-tailscale)
- [Creators](#creators)
- [Troubleshooting](#troubleshooting)
  - [RTX Spark or a service is offline](#rtx-spark-or-a-service-is-offline)
  - [After a restart](#after-a-restart)
  - [Sign-in and access](#sign-in-and-access)
  - [Endpoints and models](#endpoints-and-models)
  - [Apps and devices that cannot connect](#apps-and-devices-that-cannot-connect)

---

## Remote Access

## Basic idea

[RTX Spark compact desktops](https://www.nvidia.com/en-us/products/rtx-spark/#compact-desktop) are power-efficient PCs, which makes them well suited to staying on around the clock. This playbook shows you how to set up your RTX Spark as an always-on AI hub that you reach from your other devices. It is written for the compact desktop, but the steps apply to any RTX Spark.

The playbook has two parts:

1. **Set up remote access (this tab).** Keep RTX Spark awake and control it from another PC.
2. **Unlock a use case.** This playbook highlights different use cases where you can run agents and creator workflows differently across your hardware units, taking advantage of the “always on” nature of RTX Spark.

If something does not work, open the **Troubleshooting** tab.

## Step 1. Set up Windows on RTX Spark

For the first setup, connect a monitor, keyboard, and mouse to RTX Spark. You can remove them in Step 5.

1. **Connect power, network, and peripherals.** Use an Ethernet cable to your router if you can. For Wi-Fi, have your network name and password ready.
2. **Turn on RTX Spark** and wait for the Windows setup screen.
3. **Complete Windows setup.** Follow the on-screen prompts, and allow any updates and restarts to finish. When you see **Your PC is ready**, select **Go to Desktop**, or select **Show optional setup** for a head start on installing an agent.

## Step 2. Keep RTX Spark awake

A PC that is asleep cannot be reached remotely, so turn off sleep and hibernate.

1. On RTX Spark, open **Settings > System > Power**.
2. Expand **Screen, sleep & hibernate timeouts**.
3. Set **Make my device sleep after** and **Make my device hibernate after** to **Never**.

   ![Windows Settings Power page with the sleep and hibernate timeouts set to Never](https://assets.ngc.nvidia.com/products/api-catalog/rtx-spark/ai-hub-power-sleep-settings.png)

Three more settings are worth a look on an always-on device:

- **Device name.** You will use this name to connect from your other devices. Go to **Settings > System > About**, select **Rename this PC**, enter a name such as `rtx-spark`, and restart.
- **Windows Update.** Windows restarts on its own to install updates. To keep those restarts away from the hours you rely on RTX Spark, set your active hours in **Settings > Windows Update > Advanced options**.
- **Power mode.** On the **Power** page, **Power mode** sets the balance between performance and power draw. **Best Performance** favors performance and can use more power.

## Step 3. Set up remote desktop

Remote desktop lets you control RTX Spark from another PC, as though you were sitting in front of it. Choose one option:

- **Microsoft Remote Desktop** if RTX Spark runs Windows Pro. It is built in to Windows.
- **Chrome Remote Desktop** if RTX Spark runs Windows Home, or if you want a free option that works away from home with no extra setup.
- **RealVNC Connect** as another option that works on Windows Home.

To check your Windows edition, open **Settings > System > About**.

|   | Microsoft Remote Desktop | Chrome Remote Desktop | RealVNC Connect |
| :--- | :--- | :--- | :--- |
| Windows edition on RTX Spark | Pro, Enterprise, or Education | Home or Pro | Home or Pro |
| Cost | Included with Windows | Free | Free Lite plan for personal use |
| Account | Windows account with a password | Google account | RealVNC account |
| Use away from home | With Tailscale (Step 4) | Yes | Yes |
| Use with no monitor attached | Yes | May need a dummy display plug | May need a dummy display plug |
| Frame rate | 30 FPS, or 60 FPS with a [registry setting](https://learn.microsoft.com/en-us/troubleshoot/windows-server/remote/frame-rate-limited-to-30-fps) | 30 FPS | Not published |

All three let you sign in to Windows again after RTX Spark restarts. Follow the section for the option you chose.

### Microsoft Remote Desktop

1. On RTX Spark, open **Settings > System > Remote Desktop** and turn on **Remote Desktop**.

   ![Windows Settings Remote Desktop page with Remote Desktop turned on](https://assets.ngc.nvidia.com/products/api-catalog/rtx-spark/ai-hub-remote-desktop-settings.png)

2. On your other PC, open **Remote Desktop Connection**, enter RTX Spark’s device name, and select **Connect**.

   ![Remote Desktop Connection dialog with rtx-spark in the Computer field](https://assets.ngc.nvidia.com/products/api-catalog/rtx-spark/ai-hub-remote-desktop-connection.png)

3. Sign in with your Windows account password. A PIN or other Windows Hello sign-in does not work over Remote Desktop.

For other devices and more detail, see Microsoft’s guide, [How to use Remote Desktop](https://support.microsoft.com/en-us/windows/experience/connectivity-networking/how-to-use-remote-desktop).

### Chrome Remote Desktop

1. On RTX Spark, install [Google Chrome](https://www.google.com/chrome/) and sign in with your Google account. Chrome is not installed by default.
2. In Chrome, open [remotedesktop.google.com/access](https://remotedesktop.google.com/access). Under **Set up remote access**, download and install the host software, then choose a name and a PIN. Use **Remote Access**, not **Remote Support**.
3. On your other device, open the same page in Chrome, or open the Chrome Remote Desktop mobile app. Sign in with the same Google account, select RTX Spark, and enter the PIN.

For more detail, see Google’s guide, [Access another computer with Chrome Remote Desktop](https://support.google.com/chrome/answer/1649523).

### RealVNC Connect

1. Create a RealVNC account and choose the free [Lite plan](https://www.realvnc.com/en/connect/plan/lite/). It covers personal, non-commercial use for one user and up to three devices.
2. On RTX Spark, install [RealVNC Server](https://www.realvnc.com/en/connect/download/vnc/) and sign in with your RealVNC account.
3. On your other device, install [RealVNC Viewer](https://www.realvnc.com/en/connect/download/viewer/), sign in with the same account, and select RTX Spark.

### Check your connection

From your other PC, connect to RTX Spark. You should see its Windows desktop and be able to open apps.

## Step 4. Add Tailscale for access away from home (optional)

[Tailscale](https://tailscale.com) creates a private network between your own devices, so you can reach RTX Spark from outside your home without opening ports on your router. It is free for personal use.

You need Tailscale to use Microsoft Remote Desktop away from home, or to follow the Tailscale route in the **Inference** tab. Otherwise, skip to Step 5.

1. [Install Tailscale](https://tailscale.com/download) on RTX Spark and on each device you will connect from. Sign in with the same account on every device.
2. On RTX Spark, right-click the Tailscale icon in the system tray and select **Preferences > Run unattended**. Tailscale then stays connected after a restart, before anyone signs in to Windows.
3. In the [Tailscale admin console](https://login.tailscale.com/admin/machines), open the menu next to RTX Spark and select **Disable key expiry**. Otherwise, RTX Spark leaves your Tailscale network after 180 days until you sign in again.
4. On another device, run `tailscale status` to find RTX Spark’s Tailscale name, then check that you can reach it:

   ```powershell
   tailscale ping rtx-spark
   ```

You can now use RTX Spark’s Tailscale name wherever this playbook asks for its address, at home or away. To limit which users and devices can connect, see [Tailscale access controls](https://tailscale.com/docs/features/access-control).

## Step 5. Go headless (optional)

With remote desktop working, RTX Spark no longer needs its own monitor, keyboard, and mouse. You can also leave them connected and use RTX Spark at a desk.

1. **Test a restart first.** With the monitor still connected, restart RTX Spark and wait a few minutes. Then connect and sign in through remote desktop, without touching RTX Spark’s keyboard.
2. **Unplug.** Shut down RTX Spark and unplug the monitor, keyboard, and mouse. Leave power and the network cable connected.
3. **Reconnect.** Move RTX Spark to its permanent spot, leave room for airflow, and turn it on. Connect with remote desktop and sign in.

> [!NOTE]
> Chrome Remote Desktop and RealVNC show RTX Spark’s own display. If the screen is black or low resolution once the monitor is unplugged, connect a dummy display plug to RTX Spark or leave a monitor connected. A dummy display plug is a small adapter that you buy separately, often sold as an HDMI dummy plug or a headless display adapter. Choose one that fits a display output on your RTX Spark. Once it is plugged in, Windows acts as though a monitor is connected. Microsoft Remote Desktop creates its own display, so it is not affected.

## Step 6. Choose your use case

Remote access is ready. Now choose what RTX Spark will do, and open the matching tab.

| Tab | Agent runs on | Model runs on | Choose it if |
| :--- | :--- | :--- | :--- |
| **Agents** | RTX Spark | RTX Spark | You want one always-on agent that you reach from your phone or any PC. |
| **Inference** | Your laptop | RTX Spark | You want to keep your agent on your laptop, close to your files, and use RTX Spark to power the model. |
| **Creators** | No agent needed | RTX Spark, in ComfyUI | You want to generate images and video from any PC in your home. |

Agents can be lightweight, but running AI models can use a lot of computational power. RTX Spark is perfectly suited for running AI models optimally. Follow the **Agents** tab or the **Inference** tab based on where you want your agent or model to run. The diagram below shows the different approaches available to you.

![Where the agent and the model run. Agents tab: the agent and the model both run on RTX Spark, and your phone or other PC reaches the agent through a chat app or remote desktop, over your home network or cellular. Inference tab, Route A: the agent runs on your laptop and sends requests to PAIR on the laptop, which routes them over your home network to PAIR on RTX Spark and the model. Inference tab, Route B: the agent runs on your laptop and sends requests over a Tailscale private network, with access from anywhere, to the model on RTX Spark.](https://assets.ngc.nvidia.com/products/api-catalog/rtx-spark/ai-hub-connection-paths.png)

You can set up more than one use case. Models from different use cases share RTX Spark’s memory, so check that they fit together before you run them at the same time.

## Agents

## Run your agent on RTX Spark

Your agent and its model both run on RTX Spark, so the agent stays available when your other devices are off. You talk to it from your desk, your phone, or another PC. If you want to keep the agent on your laptop and use RTX Spark only for the model, use the **Inference** tab instead.

![Where the agent and the model run in the Agents tab. The agent and the model both run on RTX Spark, and your phone or other PC reaches the agent through a chat app or remote desktop, over your home network or cellular.](https://assets.ngc.nvidia.com/products/api-catalog/rtx-spark/ai-hub-agents-path.png)

**Before you start:** complete the **Remote Access** tab.

## Step 1. Install your agent on RTX Spark

On RTX Spark, follow these steps of [Set Up Your First AI Agent](https://build.nvidia.com/rtx-spark/start-with-agent#:~:text=Choose%20%26%20install%20your%20agent), then return here:

- **Step 1. Choose & install your agent.**
- **Step 2. Choose your model.** Pick a model under **LOCAL** so that it runs on RTX Spark.
- **Step 4. Talk to your agent.** Send one message to confirm that the agent answers.

Steps 3 and 5 of that playbook are optional. You can come back to them later.

## Step 2. Keep your agent running

Your agent answers only while its app is running on RTX Spark.

- **Leave the agent app open.** When you finish a remote desktop session, close the remote desktop window. Do not sign out of Windows, because that closes the agent.
- **Start the agent when you sign in.** Turn on your agent app in **Settings > Apps > Startup** if it is listed there, or use the agent’s own setting to start at sign-in. If neither option is available for your app (for example, some Microsoft Store installs such as Hermes Desktop), press **Win+R**, open `shell:startup`, and add a shortcut to the app—or reopen the agent app manually after signing in.
- **After a restart, sign in once.** Apps start only after someone signs in to Windows. Connect with remote desktop, sign in, and check that the agent app is open.

## Step 3. Connect from your other devices

- **From your phone.** Connect a messaging app, such as Telegram or Discord, to your agent. Follow [Channels](https://build.nvidia.com/rtx-spark/start-with-agent#:~:text=Channels%20%2D%20Connect%20to%20your%20agent%20from%20anywhere) in the agent playbook, then return here. Some agents also have a mobile app, such as [OpenClaw for iOS](https://docs.openclaw.ai/platforms/ios).
- **From another PC.** Connect with remote desktop (**Remote Access** tab, Step 3) and use the agent app on RTX Spark’s desktop.
- **At your desk.** Connect a monitor, keyboard, and mouse to RTX Spark and use it like any other PC.

### Use the agent app on another PC (advanced)

Some agent apps can run on another PC as a window into the agent on RTX Spark. The agent, its tools, and its memory stay on RTX Spark. Each agent calls the part that runs on RTX Spark its gateway or backend.

Setup differs for each agent and changes between releases, so follow the agent’s own guide:

- Hermes: [Connecting to a remote backend](https://hermes-agent.nousresearch.com/docs/user-guide/desktop#connecting-to-a-remote-backend)
- OpenClaw: [Remote access](https://docs.openclaw.ai/gateway/remote)

Two details are specific to RTX Spark:

- **Address.** Where the guide asks for the remote address, use RTX Spark’s device name on your home network. To connect from anywhere, use its Tailscale name (**Remote Access** tab, Step 4).
- **Restarts.** Other PCs can connect only while the gateway is running on RTX Spark. After a restart, check that it is running before you connect.

> [!NOTE]
> This connection can run commands on RTX Spark and read your agent’s API keys. Keep it on your home network or behind Tailscale, and never expose it directly to the internet.

## Step 4. Check your setup

1. From your phone or another PC, send your agent a message. It should answer.
2. Restart RTX Spark, sign in through remote desktop, and send another message. The agent should answer again.

## Inference

## Use RTX Spark as your inference server

Your agent stays on your laptop, close to your files and apps, and RTX Spark runs the AI model that powers it. Other PCs and apps in your home can share the same model. If you want the agent itself to run on RTX Spark, use the **Agents** tab instead.

![Where the agent and the model run in the Inference tab. Route A: the agent runs on your laptop and sends requests to PAIR on the laptop, which routes them over your home network to PAIR on RTX Spark and the model. Route B: the agent runs on your laptop and sends requests over a Tailscale private network, with access from anywhere, to the model on RTX Spark.](https://assets.ngc.nvidia.com/products/api-catalog/rtx-spark/ai-hub-inference-paths.png)

**Before you start:** complete the **Remote Access** tab, and install your agent app on your laptop.

## Step 1. Choose a route

| Route | Where it works | What you install |
| :--- | :--- | :--- |
| **A: NVIDIA PAIR** | On your home network | PAIR on RTX Spark and on your laptop |
| **B: Tailscale** | At home and away, over a private connection | llama.cpp on RTX Spark, and Tailscale on both devices |

Start with PAIR if your laptop stays at home. Your agent sends requests to PAIR on your laptop, and PAIR routes each request to a paired computer that has the model. With the model only on RTX Spark, every request runs there. Choose Tailscale if you also want to use RTX Spark away from home, or if a device cannot run PAIR. You can set up both routes.

## Step 2. Set up your route

### Route A: NVIDIA PAIR

1. Follow Steps 1 to 5 of [Set Up the PAIR App](https://build.nvidia.com/rtx-spark/pair/app-setup), then return here. In those steps, you install PAIR on RTX Spark and on your laptop, pair the two, add a model on RTX Spark, and copy the llama.cpp endpoint from PAIR on your laptop.
2. Add `/v1` to the end of the endpoint you copied. This is your server URL. It looks like `http://127.0.0.1:8080/v1`. The address is on your laptop because your agent talks to PAIR there, and PAIR passes each request on to RTX Spark.

### Route B: Tailscale

1. On RTX Spark, follow [Option 1: llama.cpp](https://build.nvidia.com/rtx-spark/running-llamacpp#:~:text=Option%201%3A%20llama.cpp) in Run LLMs on Your NVIDIA Device, from **Download** through **Test**, then return here. Leave the server on `127.0.0.1:9931`.
2. Set up Tailscale on RTX Spark and on your laptop (**Remote Access** tab, Step 4).
3. In PowerShell on RTX Spark, share the server with your Tailscale devices:

   ```powershell
   tailscale serve --bg --https=443 http://127.0.0.1:9931
   ```

   If Tailscale prompts you to enable HTTPS, follow the link it shows, then run the command again.

4. Check that the server is shared, and copy the HTTPS address:

   ```powershell
   tailscale serve status
   ```

5. Add `/v1` to the end of that address. This is your server URL. It looks like `https://rtx-spark.your-tailnet.ts.net/v1`.

Only devices on your Tailscale network can reach this address, and Tailscale keeps sharing it after a restart. To stop sharing, run `tailscale serve reset`. For more detail, see [Tailscale Serve](https://tailscale.com/docs/features/tailscale-serve) and [Tailscale access controls](https://tailscale.com/docs/features/access-control).

## Step 3. Connect your agent and apps

1. On your laptop, open your agent’s model or provider settings and add a custom endpoint.
2. Enter these settings:
   - **Base URL:** your server URL, including `/v1`.
   - **Model:** the model that RTX Spark serves.
   - **API key:** any placeholder text, if the app requires a key.
3. Save the endpoint and select the model.

Any other app that works with an OpenAI-compatible endpoint, such as a chat app or a coding assistant, can use the same settings.

## Step 4. Check your setup

1. In PowerShell on your laptop, list the models that RTX Spark serves. Use your own server URL:

   ```powershell
   curl.exe https://rtx-spark.your-tailnet.ts.net/v1/models
   ```

   The response should include your model.

2. Send your agent a message. It should answer.
3. For the Tailscale route, connect your laptop to a phone hotspot and repeat both checks to confirm that it works away from home.

After RTX Spark restarts, sign in through remote desktop and check that the model server is running. With PAIR, open PAIR and check that the engine is running. With llama.cpp, run the server command again.

## Creators

## Run ComfyUI on RTX Spark

ComfyUI runs generative AI models for images and video. With ComfyUI on RTX Spark, you build and run workflows from any PC in your home while RTX Spark runs the models.

**Before you start:** complete the **Remote Access** tab.

## Step 1. Install ComfyUI on RTX Spark

On RTX Spark, follow Steps 1 and 2 of [How to Use Creative AI Models Locally](https://build.nvidia.com/rtx-spark/agents-for-creators/local-creative-models) in the Create with an AI Agent playbook, then return here:

- **Step 1** installs Comfy Desktop.
- **Step 2** downloads a model and generates a first image, which confirms that ComfyUI works on RTX Spark.

You do not need Step 3 of that tab for this setup.

## Step 2. Let other PCs connect

By default, ComfyUI accepts connections only from RTX Spark itself.

1. In Comfy Desktop on RTX Spark, go to the home screen that lists your instances. On the **ComfyUI** card, highlighted in the image below, select **⋮**, then **Manage**.

   ![Comfy Desktop home screen with the ComfyUI instance card highlighted](https://assets.ngc.nvidia.com/products/api-catalog/rtx-spark/comfy-desktop-instance.png)

2. On the **Startup Args** tab, add `--listen` to **Startup Arguments**, then start the instance again.
3. If Windows Firewall asks, allow ComfyUI on private networks.

ComfyUI is now available to your other devices at `http://<rtx-spark-address>:8188`. In place of `<rtx-spark-address>`, use RTX Spark’s device name. To connect away from home, use its Tailscale name (**Remote Access** tab, Step 4).

> [!NOTE]
> ComfyUI has no sign-in of its own, so anyone who can reach the address can use it. Keep it on your home network or behind Tailscale. Do not forward the port on your router.

## Step 3. Connect from another PC

Use any of these:

- **A browser.** Open `http://<rtx-spark-address>:8188`. You get the full ComfyUI interface, and your workflows run on RTX Spark.
- **Comfy Desktop.** Install [Comfy Desktop](https://comfy.org/download) on the other PC. Select **New Instance**, then **Remote Connection**, and enter RTX Spark’s address and port `8188`.
- **An agent.** Connect the official [ComfyUI MCP server](https://docs.comfy.org/agent-tools/mcp) to an agent on the other PC, with `COMFYUI_URL` set to `http://<rtx-spark-address>:8188`.

## Step 4. Check your setup

1. On another PC, open `http://<rtx-spark-address>:8188` in a browser.
2. Run a template workflow. The generated image should appear on the other PC.

Comfy Desktop does not run in the background. After RTX Spark restarts, sign in through remote desktop and open Comfy Desktop again.

## Troubleshooting

## Troubleshooting

Find your symptom in the tables below. Step numbers refer to the **Remote Access** tab unless another tab is named.

### RTX Spark or a service is offline

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| RTX Spark stops responding after it has been idle | It went to sleep or hibernated. | Set the sleep and hibernate timeouts to **Never** (Step 2). |
| Remote desktop cannot find RTX Spark | RTX Spark is off or offline, or its name is not found on the network. | Check that RTX Spark is on and connected to your network. Try its IP address in place of its name. Away from home, check that Tailscale is connected on both devices. |
| Your agent does not answer | The agent app is not running on RTX Spark. | Connect with remote desktop and open the agent app (**Agents** tab, Step 2). |
| An app cannot reach the inference server | The model server is not running on RTX Spark. | With PAIR, check that both devices show as connected and that the engine is running. With Tailscale, run `tailscale serve status` on RTX Spark and check that the llama.cpp server is still running. |
| ComfyUI does not open from another PC | Comfy Desktop is closed, or ComfyUI is not accepting connections from other PCs. | Open Comfy Desktop on RTX Spark. Check that `--listen` is in **Startup Arguments** and that Windows Firewall allows ComfyUI on private networks (**Creators** tab, Step 2). |

### After a restart

RTX Spark restarts for some Windows updates. Remote desktop comes back on its own. Most apps start only after someone signs in to Windows, so sign in through remote desktop first, then check what you use.

| What you use | After a restart | How to check or restart it |
| :--- | :--- | :--- |
| Tailscale | Reconnects on its own when **Run unattended** is on. | Run `tailscale ping rtx-spark` on another device. If it fails, sign in through remote desktop on your home network and turn on **Run unattended** (Step 4). |
| Agent | Starts after you sign in, if you set it to start at sign-in. | Send the agent a message. If it does not answer, open the agent app on RTX Spark (**Agents** tab, Step 2). |
| PAIR | Check it after you sign in. | Open PAIR on RTX Spark and check that the engine is running and the model is listed. |
| llama.cpp server | Does not start on its own. | Run the server command again on RTX Spark (**Inference** tab, Route B). The Tailscale address is shared again on its own. |
| ComfyUI | Does not start on its own. | Open Comfy Desktop on RTX Spark and start the instance (**Creators** tab, Step 4). |

### Sign-in and access

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| Microsoft Remote Desktop rejects your sign-in | Remote Desktop accepts your account password, not a PIN or other Windows Hello sign-in. | Sign in with your Windows account password. If your account has no password, add one first. |
| Remote desktop works at home but not away from home | Microsoft Remote Desktop reaches RTX Spark only on your home network unless you add Tailscale. | Set up Tailscale (Step 4) and connect to RTX Spark’s Tailscale name. |
| RTX Spark drops off your Tailscale network after several months | Its Tailscale sign-in expired. | Sign in to Tailscale again on RTX Spark, then select **Disable key expiry** in the admin console (Step 4). |
| A device cannot open RTX Spark’s Tailscale address | The device is not on your Tailscale network, or your access controls block it. | Sign in to Tailscale on that device with the same account. Review your [Tailscale access controls](https://tailscale.com/docs/features/access-control). |
| The agent app on another PC is refused, or asks you to sign in again | The sign-in details or token set on RTX Spark are wrong, changed, or expired. | Sign in again with the details you set on RTX Spark. See your agent’s guide (**Agents** tab, Step 3). |
| ComfyUI Manager will not install custom nodes | ComfyUI Manager blocks installs while ComfyUI accepts connections from other PCs. | In the instance’s **Manage** panel, set **Manager Network Mode** to **Personal cloud**. See [Manage instances](https://docs.comfy.org/installation/desktop/usage/manage) in the Comfy Desktop documentation. |

### Endpoints and models

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| An app reports a connection error or “not found” | The server URL is wrong. | Check that the URL ends in `/v1`. With PAIR, copy the URL from **Endpoints** in PAIR on the PC where the app runs. With Tailscale, use the `https://` address from `tailscale serve status`, not `127.0.0.1:9931`. |
| An app connects but shows no models, or reports that the model is not found | The model is not available on RTX Spark, or the model name in the app does not match. | Run `curl.exe <server-url>/models`, where `<server-url>` ends in `/v1`, and enter the exact model ID it returns. With PAIR, add the model on RTX Spark (Step 4 of Set Up the PAIR App). |
| The Tailscale address works at home but not away from home | Tailscale is disconnected on your laptop. | Connect Tailscale on your laptop, then run `tailscale ping rtx-spark`. |

### Apps and devices that cannot connect

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| An app has no setting for a custom endpoint | The app does not support OpenAI-compatible endpoints. | Use an agent or app that lets you add a custom endpoint (**Inference** tab, Step 3). |
| A device cannot run PAIR | PAIR runs on Windows, Linux, and macOS computers. | Use the Tailscale route, which works with any device that can run Tailscale (**Inference** tab, Route B). |
| Microsoft Remote Desktop cannot be turned on | Windows Home cannot host Microsoft Remote Desktop. | Use Chrome Remote Desktop or RealVNC Connect (Step 3). |
| Black or low-resolution screen after you unplug the monitor | Chrome Remote Desktop and RealVNC show RTX Spark’s own display. | Connect a dummy display plug to RTX Spark (Step 5), leave a monitor connected, or use Microsoft Remote Desktop. |
| The remote desktop picture is laggy | Microsoft Remote Desktop is limited to 30 FPS by default, or the network is slow. | Raise the limit to 60 FPS with [Microsoft’s guide](https://learn.microsoft.com/en-us/troubleshoot/windows-server/remote/frame-rate-limited-to-30-fps). Use a wired network connection on both PCs. |
