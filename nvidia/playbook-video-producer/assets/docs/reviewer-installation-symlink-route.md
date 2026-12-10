# Install Video Producer: symlink route (optional alternative)

> [!warning] Draft, not yet tested end to end
> This documents an **optional** way to install Video Producer into the Hermes profile you
> already use, instead of the separate **Video Producer** profile that
> [reviewer-installation.md](reviewer-installation.md) sets up. It was written against
> `public-repo-cleanup`. The installer switch it relies on (`-SymlinkRoute`) has unit tests and a
> scratch-tree run of the wiring script, but the full download-and-install path has **not** been
> run through it, and it has not been tried on a clean second machine.

## When to use which route

| | Video Producer profile (default) | Symlink route (this page) |
|---|---|---|
| Where Video Producer lives | Its own profile (V button), local Devstral | Your current profile and model |
| Hermes wiring | Direct MCP servers `video_producer` and `resolve` in the profile config, skills copied into the profile, setup verified through the Hermes runtime | `.agents\skills` junction, repo trusted in `config.yaml`, one `video_producer` MCP server |
| Changes your reasoning / tool-search settings | Yes, in its own profile (reasoning off, tool search off) | No |

Pick **one**. A Video Producer profile inherits the main config's server list, so using the
profile and this route together can load every tool twice (about 3.4 GB of RAM and a second CUDA
context were seen when that happened on an older build). The setup script warns if it finds a
Video Producer profile.

## Steps

Steps 1 and 2 are the same as the default route.

1. **Resolve Studio**: install, activate, and set **Preferences > System > General > External
   scripting = Local**.
2. **Hermes and Ollama**: install public Hermes with a working model, and install and run the
   Ollama Windows app (0.34.3 or later, ARM64). The installer checks Ollama but does not install it.
3. **Install with the switch**, from the repo root (the setup skill can run it for you):

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\deploy\install.ps1 -EditingOnly -SymlinkRoute
```

   It installs the same dependencies, FFmpeg, Whisper and models, then:
   - writes `.env` and `data\model_config.json` (Devstral and Gemma names, Resolve and Whisper backends);
   - runs `deploy\setup-symlink-route.ps1`, which creates the `.agents\skills` junction (no admin
     needed), adds the repo to `skills.trusted_project_dirs`, adds one `video_producer` MCP server
     (started through `deploy\run_mcp.py`, the same isolated launcher the profile uses) to the Hermes
     `config.yaml` after backing it up, and sets `OLLAMA_KEEP_ALIVE=24h`;
   - does **not** create a Video Producer profile or persona.

4. **Relaunch**: fully quit Hermes and start it with `deploy\run-hermes.ps1 -Desktop`. Restart
   Ollama once so the keep-alive applies; after quitting it, confirm no old `llama-server.exe` is left.
5. **Verify** in a new session in your current profile (there is no V button on this route):

```text
Verify the Video Producer installation without reinstalling. Check the installed-state report, confirm the skills and tools are available, then call where_is_it and report the actual result. With a saved Resolve project open, run ./.venv/Scripts/python.exe resolve_bridge/mcp_client.py from this checkout and report the current project name separately.
```

Check or repair the wiring at any time:

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\deploy\setup-symlink-route.ps1 -Check
```

## Speed notes

Measured on one RTX Spark machine, mostly on an older, plugin-based build. Re-measure on the
current branch before relying on them.

- **One server only.** Expect one `run_mcp.py`/`mcp_server.py` process pair, not two.
- **Keep the model loaded.** Ollama unloads idle models after about 5 minutes, and the next
  message reloads the whole model and prompt. `OLLAMA_KEEP_ALIVE=24h` avoids that. Devstral
  (15 GB) and Gemma (7.6 GB) share memory with Resolve; this playbook requires 128 GB unified memory; use a shorter value such as `4h` if
  Resolve and prep also need the memory. It takes effect after Ollama restarts.
- **Tool definitions cost time.** With tool search off, every message carried about 13K tokens of
  tool definitions (about 22 s to read on the older build). This route leaves your profile's
  tool-search and reasoning settings alone; the profile route turns them off. Whether that
  explains the difference on this branch is untested.
- **Prep concurrency.** This branch defaults prep to one frame in flight and caps caption context
  at 8192 so it never needs `OLLAMA_NUM_PARALLEL` (see `tools/model_config.py`). On the older build
  `OLLAMA_NUM_PARALLEL=4` made visual prep about 7.4x faster but could stop the chat model from
  loading (out of memory). Do not set it unless you re-test chat alongside prep.
- **Changing any Ollama server setting:** quitting `ollama.exe` does not stop an already-loaded
  `llama-server.exe`. Confirm none survived before trusting the new setting.
- **Shut down with `deploy\stop.ps1`**, not `Stop-Process -Force`. A hard kill orphans tool and
  prep processes that keep holding GPU memory and later cause out-of-memory errors.

## Speed check after installing

Record these so the two routes can be compared:

- time to the first reply after a fresh launch, and after more than 5 minutes idle;
- time for `find_all_to_timeline` and `find_all_across_bin`;
- `ollama ps` (which models are loaded, at what context);
- the number of `run_mcp.py`/`mcp_server.py` processes;
- GPU, total memory and Ollama version.

## Undo

Remove the `video_producer` entry from `mcp_servers` and the repo from `skills.trusted_project_dirs`
in your Hermes `config.yaml` (or restore the backup named `config.yaml.before-symlink-route-*`),
then delete the junction without touching its target:

```powershell
(Get-Item .\.agents\skills).Delete()
```

## Open items

- Run `install.ps1 -EditingOnly -SymlinkRoute` end to end on a clean device.
- Decide which model this route should use: it runs on whatever model the current profile has
  selected, not Devstral.
- Compare timings against the default profile route on the same hardware.
