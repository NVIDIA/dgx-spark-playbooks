# Development

## Runtime structure

Hermes Desktop connects directly to `surfaces/mcp_server.py` through `deploy/run_mcp.py`.
The existing skills are copied into the Video Producer profile for automatic discovery.
The plugin in `.hermes/plugins/video_producer/` remains an optional alternative; never
enable both routes in the same profile. Schemas live in `surfaces/agent_core.py` as
`TOOLS`; `DISPATCH` maps each name to its implementation. Preparation and search
helpers live in `tools/`; Resolve editing operations live in `resolve_bridge/`.

The supported Hermes setup selects the vendor MCP transport with `VP_RESOLVE_BACKEND=mcp`. Preserve the bridge directory: it contains active editing logic and Python operation bodies loaded at runtime. The private native scripting package and legacy x64 Python shim are not requirements of this setup.

Preparation creates transcript, visual, and audio indexes under ignored `data/`. Search scope is resolved by `tools/scope.py`; output categories are defined by `tools/output_paths.py`. Conversation state and ordinary session artifacts remain in memory. Deferred reframe exports are persisted in `data/index/delivery.sqlite3`, keyed by Resolve project ID and timeline. Completed renders remain recorded until packaging succeeds. Running jobs are polled on retry; failed jobs remain queued. An interrupted start without a recorded job ID requires inspection of Resolve's queue before recovery, to avoid duplicate renders.

## Changing tools

1. Update the schema and dispatch implementation together. Preserve actionable errors and distinguish no results from failed preparation or Resolve operations.
2. Update the relevant recipe in `skills/` when behavior changes.
3. Run `./.venv/Scripts/python.exe tools/gen_skills.py` and inspect `skills/`. The plugin registers one generated skill per tool alongside the authored recipes. Live tool discovery may expose a filtered subset; a skill file does not establish tool availability.
   Run `./.venv/Scripts/python.exe tools/gen_agents_md.py` after changing the shared
   `ROUTING_RULE`, `HARD_ROUTING_RULES`, catalog size, or `tools/agents_template.txt`. The template keeps
   public setup, recovery, and contribution instructions in the generated root file.
4. Run regression checks relevant to the change. The complete local suite is `./.venv/Scripts/python.exe -m pytest -q`.
5. For editing changes, run the exact prompt through Hermes and inspect source selection, timeline edits, and rendered media. Unit tests do not prove these outcomes.

Keep protocol stdout free of diagnostic output. Use stderr for MCP diagnostics. A tool hidden by `VP_MCP_TOOLS` may still share import or subprocess dependencies with visible tools.

Run `./.venv/Scripts/python.exe -m pytest tests/test_skill_catalog.py tests/test_hermes_plugin.py -q` after changing skills or plugin registration. Check strict YAML metadata, complete descriptions, generated-catalog parity, and plugin transport behavior. In Hermes, use `skills_list` and `skill_view` with a qualified name such as `video_producer:find-something-in-a-clip`. Plugin skills are loaded on demand, not added to the automatic skill prompt index. Metadata checks do not establish successful model routing or editing.

## Setup and validation

The supported path uses the official public Hermes Desktop app. `add-to-hermes.ps1`
registers the independent setup skill in its existing profile. `install.ps1` adds
video dependencies and creates the named Video Producer profile without rebuilding Hermes.
Ollama is a [user-installed prerequisite](adr/0004-ollama-prerequisite.md): link to
its official Windows download and check ARM64 plus the running minimum version.
Setup does not install or replace Ollama.
The direct MCP command uses absolute paths to the project interpreter and launcher.
Setup also registers the vendor Resolve MCP server, preserving an existing `resolve`
connection. Home selection uses an explicit `-HermesHome`, then `HERMES_HOME`,
otherwise the public Hermes default at `%LOCALAPPDATA%\hermes`.
Setup stages configuration and verifies both catalogs, skill discovery, enabled
toolsets, and a harmless help call using the installed Hermes loader before publication.
Skill checks resolve each name as Hermes will load it, including legacy nested
copies, and reject ambiguous names. Customized skill content is preserved and
reported separately from the repository catalog; no new editing skills are required.
`data/setup/agent-connection.json` records that result separately from live editing.
Configuration preserves existing defaults and unrelated plugins and servers.
Use `-HermesHome` when the active profile differs from the default.

Video Producer discovers native ARM64 Python 3.14 from the public Hermes
installation and creates an isolated video `.venv` using NVIDIA's ARM64 CUDA
PyTorch wheels. It preserves older environments during migration. Public-release
runtime discovery replaces the internal MSIX-copy path described in the historical
[runtime decision](adr/0003-hermes-bundled-python.md). See
[installation](reviewer-installation.md) for the current setup and validation gates.
Assets are pinned in `deploy/native-assets.json`, Python dependencies in
`deploy/requirements.txt`.

Before claiming a tested release, record the source revision, dependency versions, hardware, model configuration, and approved sample. Validate visual search, spoken search, and subject-tracked export through Hermes, including absent matches and failure recovery. Repeat setup and workflows on a clean second device with the targeted 128 GB configuration and 4K footage. Record cold preparation separately from cached searches. Record demo results using Ollama CUDA DLLs separately from editor/playbook results using Whisper's bundled runtime, including the DLL paths actually loaded.

Keep footage, credentials, local environments, caches, and machine reports out of Git. Use media cleared for the intended distribution. Report security concerns through [SECURITY.md](../SECURITY.md).
