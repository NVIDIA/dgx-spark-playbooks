# Set Up Agent Skills for DGX Station

> Inspect, search, diagnose, and run qualified recipes with approval

## Table of Contents

- [Overview](#overview)
- [Instructions](#instructions)
  - [4.1. Install into a project](#41-install-into-a-project)
  - [4.2. Install only the CLI for the current user](#42-install-only-the-cli-for-the-current-user)
  - [13.1. Keep an installation current](#131-keep-an-installation-current)
  - [13.2. Automate with the JSON envelope](#132-automate-with-the-json-envelope)
  - [13.3. Branch on stable exit classes](#133-branch-on-stable-exit-classes)
  - [13.4. Relocate configuration and state](#134-relocate-configuration-and-state)
  - [13.5. Point at a live content endpoint](#135-point-at-a-live-content-endpoint)
  - [13.6. Tune inference with sourced guidance](#136-tune-inference-with-sourced-guidance)
- [Troubleshooting](#troubleshooting)

---

## Overview

## Basic idea

This playbook installs four native Agent Skills plus a dependency-free `dgx-assist` command-line tool into a project you choose. Asking your AI coding agent to serve a model or explain why a GPU is unavailable produces answers grounded in your actual hardware instead of recalled generic advice.

The skills route the agent through a fixed workflow: inspect the real hardware, search a pinned snapshot of NVIDIA guidance, resolve an exact named model to a qualified recipe, run preflight, ask you to approve, then act and verify. Every mutation requires your confirmation, and `dgx-assist` only ever stops services it started and labelled as its own.

The same CLI works without an agent. Add `--json` and it emits a stable versioned envelope for scripts and CI; omit it and you get readable headings, tables, and action previews for terminal use.

## What you'll accomplish

You'll install the four skills and the `dgx-assist` CLI into a project, then drive a qualified vLLM inference workload from a plain-language request through preflight, approval, launch, and verification on your **hardware platform**.

You'll also be able to:

- Inspect your software profile and see exactly which actions its release qualifies it for
- Search pinned NVIDIA Development Guide and Bring-Up Guide content with revision and source-digest provenance on every result
- Plan MIG layouts and run read-only diagnostics that produce redacted support bundles

## What to know before starting

**Required:**

- Experience with the Linux command line and running shell scripts
- Familiarity with an AI coding agent — Claude Code, Codex, Gemini CLI, or Cursor — and how it loads project-level context
- Basic understanding of Docker containers and GPU device selection

**Optional:**

- Familiarity with vLLM or SGLang inference serving

Two safety rules matter more than the rest, and the skills enforce them for you: select GPUs by UUID rather than by `nvidia-smi` index, which is not a CUDA ordinal on this hardware platform; and treat an unrecognized software build as unknown rather than assuming it behaves like a qualified one.

## Supported hardware platforms

Use the matrix below to confirm your hardware platform, recommended default local settings, and whether multi-node applies.

| Hardware platform | OS | Memory | Recommended default local settings | Multi-node capable hardware |
| :---- | :---- | :---- | :---- | :---- |
| **DGX Station** | DGX OS (Linux) | Large HBM + Grace DRAM | Four Agent Skills + `dgx-assist`; GB300 compute capability `10.3`; smoke recipe `Qwen/Qwen2.5-Coder-1.5B-Instruct` on vLLM | — |

## Prerequisites

**Hardware requirements**

- Supported hardware platform — see Supported hardware platforms matrix above
- GB300 compute capability `10.3`, confirmed by `nvidia-smi --query-gpu=compute_cap --format=csv`
- At least 20 GB available storage for the qualified model weights and container image

**Software requirements**

- Python 3.11 or newer: `python3 --version` (on native Windows, a native ARM64 build: `python --version`)
- Docker with the NVIDIA Container Toolkit: `docker info | grep -i runtime`
- One supported AI coding agent installed: `claude --version`, `codex --version`, `gemini --version`, or Cursor
- Network access to download model weights and container images on first run
- No inbound port access is required; inference binds to localhost by default

## Ancillary files

All required assets can be found [in the playbook repository](https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/playbook-dgx-station-ai-skills/).

- `assets/install.sh` — Thin wrapper that runs the Python installer
- `assets/installer.py` — Installs, updates, migrates, and uninstalls the skills; writes `.dgx-station/install-manifest.json` and manages the delimited NVIDIA block in your agent context file
- `assets/dgx-assist.pyz` — The standalone zipapp CLI providing host inspection, guidance search, recipe resolution, preflight, service lifecycle, MIG planning, and diagnostics
- `assets/skills/dgx-station/` — Platform compatibility, coherency, GPU selection, container, CDI, and power guidance
- `assets/skills/dgx-station-inference/` — Exact-model recipe resolution, preflight, approved launch, verification, and owned service lifecycle
- `assets/skills/dgx-station-mig/` — Driver-discovered MIG inspection, planning, approved apply, and restoration evidence
- `assets/skills/dgx-station-diagnose/` — Read-only diagnostics, playbook correlation, redacted bundles, and one allowlisted fix at a time
- `assets/AGENTS.md` — The managed context block written into your agent's project context file

## Time & risk

- **Estimated time:** 15 MIN to install and verify, plus 20–40 minutes if you run the qualified inference recipe (most of that is the first model and container download)
- **Risk level:** Low
  - The installer refuses unmanaged file collisions and symlink destinations rather than overwriting anything it does not own
  - First-run model and container downloads require network bandwidth and may fail on a slow or interrupted connection
  - Only one model is qualified to launch in v1; larger bundled candidates are reported as non-runnable by design
  - MIG changes are disruptive and are blocked unless your release profile enables them and you explicitly approve the plan
- **Rollback:** Run `assets/install.sh uninstall --target /path/to/project` to remove every manifest-owned file and the delimited context block. The installer preserves any managed file you modified and leaves unrelated context untouched. A user-scope CLI installed with `install-cli` is removed by deleting `~/.local/bin/dgx-assist`. Cached state lives under `~/.cache/dgx-assist/` and `~/.local/state/dgx-assist/` and can be deleted.
- **Last Updated:** 12/15/2026
  - The bundled `dgx-assist` catalog is refreshed from a new physical qualification run on DGX Station Software 2.0, so `catalog status` reports one published recipe again. The vLLM smoke recipe is now published for the Software 2.0 profile instead of Software 1.0
  - `recipe run` is no longer refused with `PREFLIGHT_BLOCKED` on the bundled snapshot: a bundled snapshot stays current until its manifest expires, and on Software 2.0 an inactive `vsloshd` no longer blocks a launch while the observed GPU power caps are inside the 1600 W budget
  - On native Windows, `playbook status` and `playbook search` no longer need an `openssl` executable, `system inspect` recognizes `ARM64` and reports `Compatibility: WINDOWS` with read-only diagnostics, and the instructions give the PowerShell form of the install, verification, and cleanup commands
  - Step 2 now clones the repository URL, Step 4 and Step 13 use numbered sub-steps, and `dgx-assist` no longer fails at startup on native Windows, and it runs directly again as `.dgx-station/bin/dgx-assist`
  - `dgx-assist` now recognizes a WSL2 guest and reports `Compatibility: WSL2` with read-only diagnostics instead of an untrusted release marker
  - Install Agent Skills and `dgx-assist`, inspect the release profile, search pinned guidance, and run the qualified vLLM smoke recipe with approval on supported hardware platforms

## Instructions

## Step 1. Verify your environment

Confirm the hardware platform has the software the skills expect. Python 3.11 or newer is required by the installer.

```bash
python3 --version
nvidia-smi --query-gpu=name,compute_cap,uuid --format=csv
docker info --format '{{.ServerVersion}}'
```

Expected output should show Python 3.11 or newer, a GB300 GPU reporting compute capability `10.3`, and a running Docker daemon. Note the GPU UUIDs rather than the row order — the `nvidia-smi` index is not a CUDA ordinal on this hardware platform, and the skills always select GPUs by UUID.

The installer and `dgx-assist` also run on native Windows from PowerShell, with a native ARM64 Python 3.11 or newer. Windows has no DGX release marker, so `dgx-assist` provides host inspection, guidance search, and read-only diagnostics there (Steps 5, 6, 8, and 11). Recipe and MIG workflows (Steps 9 and 10) run from the bare-metal DGX OS host. Wherever a step shows the Linux form of a command, use the PowerShell form with the same arguments:

| Linux shell | Native Windows PowerShell |
|---|---|
| `python3` | `python` |
| `assets/install.sh ARGUMENTS` | `python assets\installer.py ARGUMENTS` |
| `.dgx-station/bin/dgx-assist ARGUMENTS` | `python .dgx-station\bin\dgx-assist ARGUMENTS` |

```powershell
python --version
python -c "import platform; print(platform.machine())"
nvidia-smi --query-gpu=name,compute_cap,uuid --format=csv
```

Expected output on native Windows should show Python 3.11 or newer, `ARM64`, and a GB300 GPU reporting compute capability `10.3`. `AMD64` means an x64 Python is running under emulation; install the ARM64 build of Python instead.

## Step 2. Clone the playbook

Clone the playbook repository so the installer and bundled skills are available locally.

```bash
git clone https://github.com/NVIDIA/dgx-spark-playbooks
cd dgx-spark-playbooks/nvidia/playbook-dgx-station-ai-skills
```

Everything the installer needs lives under `assets/`: the installer itself, the `dgx-assist.pyz` CLI, and the four skill directories.

## Step 3. Preview the installation

Preview the exact changes before writing anything. The target is the project that should receive the skills — not this playbook directory.

```bash
assets/install.sh install \
  --harness codex \
  --target /path/to/project \
  --dry-run
```

On native Windows (PowerShell):

```powershell
python assets\installer.py install --harness codex --target C:\path\to\project --dry-run
```

Expected output should show a `WOULD WRITE` line for each skill file, one for `.dgx-station/bin/dgx-assist`, a diff of the managed NVIDIA block that will be added to your context file, and a closing `DRY-RUN: no files changed`.

Choose the `--harness` value that matches your agent:

| Harness | Skill directory | Context file |
|---|---|---|
| `claude` | `.claude/skills/` | `CLAUDE.md` |
| `codex` | `.agents/skills/` | `AGENTS.md` |
| `gemini` | `.gemini/skills/` | `GEMINI.md` |
| `cursor` | `.cursor/skills/` | `AGENTS.md` |
| `all` | every supported harness | managed blocks as applicable |

Each harness receives complete native skill directories with their references, scripts, and UI metadata — never a lossy transformed command or rule.

## Step 4. Install the skills and CLI

Choose **one** installation. Step 4.1 is the normal path and the one the remaining steps assume. Use Step 4.2 only when a project-local installation is not appropriate.

### 4.1. Install into a project

If the preview is correct, run the same command without `--dry-run`.

```bash
assets/install.sh install \
  --harness codex \
  --target /path/to/project
```

On native Windows (PowerShell):

```powershell
python assets\installer.py install --harness codex --target C:\path\to\project
```

The installer backs up an existing context file before its first managed edit, refuses unmanaged skill collisions and symlink destinations, and records every installed hash in `.dgx-station/install-manifest.json`.

Restart your AI coding agent in the target project so it picks up the new skills and context block.

### 4.2. Install only the CLI for the current user

This alternative installs `dgx-assist` into `~/.local/bin` and does not install the skills or the context block.

```bash
assets/install.sh install-cli --scope user
```

On native Windows, run `python assets\installer.py install-cli --scope user`, then start the CLI as `python $HOME\.local\bin\dgx-assist`.

## Step 5. Verify the installation

Confirm the CLI is present and the bundled content is intact.

```bash
cd /path/to/project
.dgx-station/bin/dgx-assist version
.dgx-station/bin/dgx-assist catalog status
.dgx-station/bin/dgx-assist playbook status
```

On native Windows (PowerShell):

```powershell
cd C:\path\to\project
python .dgx-station\bin\dgx-assist version
python .dgx-station\bin\dgx-assist catalog status
python .dgx-station\bin\dgx-assist playbook status
```

Expected output should show the CLI version, a valid bundled catalog, and a healthy playbook search index. `playbook status` verifies the Ed25519 signature of the bundled guidance snapshot; it uses OpenSSL when an `openssl` executable is on your `PATH` and a built-in verifier otherwise, so native Windows needs no extra software. You can check the installation itself at any time. The installer lives in the playbook directory from Step 2, so return there before you run any `assets/install.sh` or `assets\installer.py` command:

```bash
assets/install.sh status --target /path/to/project
```

Then change back to the target project (`cd /path/to/project`), because the `dgx-assist` commands in the remaining steps run from there.

The remaining steps show the Linux form only. On native Windows, keep the `python .dgx-station\bin\dgx-assist` prefix from this step.

## Step 6. Confirm your platform support profile

The skills refuse to guess what your hardware can do. Inspect it and read the resolved profile.

```bash
.dgx-station/bin/dgx-assist system inspect
```

Expected output should show an exact compatibility profile and per-feature
capabilities. The trusted release marker selects a profile. A profile is
selected only when every field of the release identity matches one recognized
identity exactly:

| Profile | Exact release identity | Behavior |
|---|---|---|
| Software 1.0 | `DGX_SWBUILD_VERSION` `7.4.1` or `7.4.1-GB300ws`; `DGX_SWBUILD_DATE` `2026-02-20-05-22-42`; `DGX_PRETTY_NAME` `NVIDIA DGX GB300WS` | Guidance, diagnostics, read-only MIG inspection, and explicitly qualified recipes |
| Software 2.0 | `DGX_SWBUILD_VERSION` `7.5.0`; `DGX_SWBUILD_DATE` `2026-06-16-11-48-10`; `DGX_PRETTY_NAME` `NVIDIA DGX GB300WS` | Capability-scoped qualified workflows |
| Unknown | Any other exact identity | General read-only evidence only |
| Native Windows | No release marker is present and `dgx-assist` runs on Windows itself rather than in a WSL2 guest | Host inspection and read-only diagnostics only. `system inspect` reports `Compatibility: WINDOWS` and the `WINDOWS_HOST` reason. Run platform, MIG, and recipe workflows from the bare-metal DGX OS host |
| WSL2 guest | No release marker is present and the kernel or environment identifies WSL2 (`microsoft` or `WSL2` in the kernel release, or `WSL_DISTRO_NAME` / `WSL_INTEROP` set). A marker that exists but fails the integrity checks is never treated as WSL2 | Host inspection and read-only diagnostics only. `system inspect` reports `Compatibility: WSL2` and the `WSL2_GUEST` reason. Run platform, MIG, and recipe workflows from the bare-metal DGX OS host |

`DGX_PRETTY_NAME` belongs to the identity of both profiles, not to Software 2.0
alone. A host whose version and build match a profile but whose release name
differs — for example `NVIDIA DGX Server` instead of `NVIDIA DGX GB300WS` — is
reported as unknown, because the shipped validation evidence is recorded
against the complete identity rather than against the build string alone.

Both recognized profiles additionally require this hardware evidence, and the
release marker must pass ownership, file-type, symlink, and mode checks:

| Requirement | Required value |
|---|---|
| Architecture | `aarch64`. Windows reports the same architecture as `ARM64`, which `dgx-assist` accepts and displays as `aarch64` |
| GB300 compute capability | `10.3` |
| Release marker file | root-owned regular file, not a symlink, not group- or world-writable |

Software 1.0 does not inherit Software 2.0 CDMM, ordering-service, or `vsloshd` expectations. It permits only recipes explicitly validated for its exact profile; MIG mutation and platform fixes remain blocked. A different build is reported as unknown rather than assumed compatible.

## Step 7. Ask your agent for a task

This is the normal way to use the playbook. Open your agent in the target project and make a plain-language request:

```text
Inspect this hardware and explain its compatibility profile and restrictions.
```

```text
Serve Qwen/Qwen2.5-Coder-1.5B-Instruct with vLLM. Show the preflight and wait
for my approval before starting anything.
```

The activated skill runs `dgx-assist --json`, interprets the evidence, carries resolution, report, and plan IDs between commands, and presents the result and approval boundary to you. You never need to read or copy raw JSON in this mode.

The remaining steps show the equivalent direct CLI commands, which are useful for terminal work and for understanding what the agent is doing on your behalf.

## Step 8. Search the pinned NVIDIA guidance

Guidance comes from a bundled multi-source snapshot, not model memory.

```bash
.dgx-station/bin/dgx-assist playbook search "mixed coherency containers"
.dgx-station/bin/dgx-assist playbook search "CPU weight offload HBM forward pass"
.dgx-station/bin/dgx-assist playbook search "ISL KV cache maximum concurrency"
.dgx-station/bin/dgx-assist playbook show RESULT_ID
```

Every retrieved record carries its repository revision, source-file SHA-256, heading, lines, role, and authority class. The snapshot pins the Development Guide at `76a1f6adf1a740699c2efff201377947d90f7fd8`, the GB300 Bring-Up Guide at `2f2d22b2fee4b6a2964045a97b786b86b366b65b`, upstream vLLM `v0.22.1` at `0decac0d96c42b49572498019f0a0e3600f50398` matching NVIDIA vLLM container 26.06, and the NVIDIA vLLM release notes.

Where sources conflict, the current Development Guide overrides older bring-up statements about mixed GPU contexts and device indices; those passages and any credential examples are excluded from retrieval. Retrieval abstains when query terms do not overlap the pinned content — do not fill an abstention with remembered platform commands.

## Step 9. Run the qualified inference recipe

Resolve an exact model ID to a recipe, inspect it, run preflight, then preview the launch. Recipes run only on a recognized bare-metal profile from Step 6. On a WSL2 guest or native Windows, `recipe resolve` stops with `UNQUALIFIED_PLATFORM` and exit code `3`; that is the expected result there, not a fault.

```bash
.dgx-station/bin/dgx-assist recipe models
.dgx-station/bin/dgx-assist recipe resolve --model Qwen/Qwen2.5-Coder-1.5B-Instruct
.dgx-station/bin/dgx-assist recipe show --recipe-id RECIPE_ID
.dgx-station/bin/dgx-assist recipe preflight --resolution-id RESOLUTION_ID
.dgx-station/bin/dgx-assist recipe run --resolution-id RESOLUTION_ID --dry-run
```

Copy the labeled recipe and resolution IDs from one command to the next; in agent use the skill does this for you. Without `--dry-run` or `--yes`, an interactive terminal shows the action preview and asks for confirmation. A non-interactive caller repeats the command with `--yes` only after showing that preview and obtaining approval. Add `--allow-download` only after every required model and image download is disclosed and approved. If you set a non-local `--bind-host` on `recipe resolve`, the matching `recipe run` also requires an explicit `--allow-external-bind`.

The bundled v1 catalog contains one published Software 2.0 smoke recipe — `Qwen/Qwen2.5-Coder-1.5B-Instruct` on vLLM — bound to its exact model revision, immutable NGC image digest, backend version, release profile, and checksummed qualification evidence. This is a functional smoke claim, not a performance benchmark. The recipe resolves only on the Software 2.0 profile it was qualified on; this snapshot publishes no recipe for Software 1.0. Qualification evidence is valid for 90 days, and `catalog status` prints the `Expires At` date of the bundled snapshot.

These candidates are bundled but deliberately non-runnable, and will refuse to resolve:

- `nvidia/nemotron-3.5-nano` on vLLM
- `qwen/qwen3.6-27b` on vLLM
- `nvidia/nemotron-3-super-120b-a12b` on vLLM
- `qwen/qwen3.6-27b` on SGLang

Verify and manage a running service, then stop it when finished:

```bash
.dgx-station/bin/dgx-assist recipe status
.dgx-station/bin/dgx-assist recipe stop --service-id SERVICE_ID
```

`recipe stop` revalidates ownership labels and sends SIGTERM only. It never force-kills, and it only ever stops resources recorded as owned by `dgx-assist`.

For additional vLLM launch settings beyond this smoke recipe, see [Serve LLMs with vLLM on One Device](https://build.nvidia.com/playbooks/vllm).

## Step 10. Plan a MIG layout

Inspection is available on recognized Software 1.0 and Software 2.0 profiles. Planning and apply additionally require `mig_mutation=true` and your approval.

```bash
.dgx-station/bin/dgx-assist mig inspect
.dgx-station/bin/dgx-assist mig profiles
.dgx-station/bin/dgx-assist mig plan --layout "DRIVER_PROFILE_IDS_OR_NAMES"
.dgx-station/bin/dgx-assist mig apply --plan-id PLAN_ID --dry-run
```

Expected output should show driver-discovered profiles, the disruption and restoration information for the plan, and — under `--dry-run` — no change to the GPUs. `dgx-assist` never stops active GPU clients to apply a layout.

## Step 11. Run diagnostics

Diagnosis is read-only. Each allowlisted fix is separately previewed, confirmed, verified, and recorded.

```bash
.dgx-station/bin/dgx-assist diagnose run
.dgx-station/bin/dgx-assist diagnose bundle --report-id REPORT_ID
.dgx-station/bin/dgx-assist diagnose fix --report-id REPORT_ID --finding FINDING_ID --dry-run
```

Expected output should show findings correlated to pinned playbook content, and a redacted support bundle path. Bundles and receipts persist redacted argv and credential variable names only, never secret values.

## Step 12. Cleanup

Remove the skills, the CLI, and the managed context block from a project. Run the installer commands from the playbook directory you cloned in Step 2, not from the target project.

> [!WARNING]
> This deletes every file recorded in `.dgx-station/install-manifest.json` and removes the delimited NVIDIA block from your context file. Managed files you modified are preserved, and unrelated context is left untouched.

```bash
assets/install.sh uninstall --target /path/to/project --dry-run
assets/install.sh uninstall --target /path/to/project
```

To remove a user-scope CLI and the local caches as well:

```bash
rm -f ~/.local/bin/dgx-assist
rm -rf ~/.cache/dgx-assist ~/.local/state/dgx-assist
```

On native Windows (PowerShell), the same cleanup is:

```powershell
python assets\installer.py uninstall --target C:\path\to\project --dry-run
python assets\installer.py uninstall --target C:\path\to\project
Remove-Item -Force "$HOME\.local\bin\dgx-assist"
Remove-Item -Recurse -Force "$HOME\.cache\dgx-assist", "$HOME\.local\state\dgx-assist"
```

## Step 13. Next steps

A successful end state is an agent in your project that inspects the real hardware before advising, cites pinned NVIDIA guidance with provenance, and stops for your approval before every mutation. From there, the sub-steps below are independent; use the ones you need.

### 13.1. Keep an installation current

Update an installation, or migrate one made by an older release:

```bash
assets/install.sh update --target /path/to/project --dry-run
assets/install.sh update --target /path/to/project
assets/install.sh migrate --target /path/to/project --dry-run
assets/install.sh migrate --target /path/to/project
```

Migration removes a released legacy skill only when its exact artifact hash is known; modified legacy skills remain with a warning. Update and uninstall operate only on manifest-owned files and delimited context blocks.

### 13.2. Automate with the JSON envelope

Every command accepts `--json` anywhere in its arguments and returns `schema_version`, `command`, `ok`, `data`, `warnings`, and `provenance`. Errors use the same envelope with an `error` object. Never parse the human display in automation.

```bash
.dgx-station/bin/dgx-assist system inspect --json |
  jq '.data.compatibility | {profile_id, support_level, capabilities}'
```

### 13.3. Branch on stable exit classes

Inspect both the process exit code and the JSON `error.code`.

| Exit code | Meaning |
|---:|---|
| `0` | Success |
| `2` | Invalid command, configuration, or input |
| `3` | Unsupported platform or operation |
| `4` | No eligible exact recipe |
| `5` | Safety, approval, staleness, conflict, or policy block |
| `6` | Authorized action or internal operation failed |

### 13.4. Relocate configuration and state

Unless XDG environment variables override them, configuration lives at `~/.config/dgx-assist/config.json`, caches at `~/.cache/dgx-assist/`, and resolutions, diagnostics, service ownership, receipts, and MIG plans at `~/.local/state/dgx-assist/`.

### 13.5. Point at a live content endpoint

The public package uses its bundled snapshot and is entirely offline by default. You can optionally supply endpoint configuration in the XDG config file or via `--config PATH`:

```json
{
  "catalog": {
    "manifest_url": "https://approved.example/catalog/manifest.json",
    "allowed_hosts": ["approved.example"]
  },
  "playbook": {
    "manifest_url": "https://approved.example/playbook/manifest.json",
    "allowed_hosts": ["approved.example"]
  }
}
```

Refresh accepts HTTPS from explicit hosts, validates schema, key ID, Ed25519 signature (through OpenSSL when it is installed, otherwise with the built-in verifier), digest, generation time, and expiry, then atomically activates the artifact. A failed refresh retains the last-known-good content. Use `--offline` to suppress the 24-hour bounded refresh attempt, or `catalog refresh --dry-run` and `playbook refresh --dry-run` to inspect the configured host and cache impact without network access.

### 13.6. Tune inference with sourced guidance

Name the exact model and describe the workload's ISL, generated-output distribution, target concurrency, latency and throughput goals, and repeated-prefix rate. The inference skill explains NGC versus upstream containers, GPU-memory headroom, weight and KV offload, HBM placement, KV-cache sizing, prefix caching, and chunked prefill — without turning those recommendations into launch flags. Changed parameters stay non-executable until an exact recipe is physically validated.

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `system inspect` reports restricted or unknown actions | Untrusted or unknown release identity, missing GB300 `10.3` compute capability, or an observed power-budget violation | Run `.dgx-station/bin/dgx-assist system inspect` and read the compatibility profile, capabilities, and restrictions. With `--json`, inspect `data.compatibility` and `data.rejection_reasons`. Do not bypass qualification or rely on product-name strings alone — a different build is not automatically compatible |
| `system inspect` on a DGX Station under WSL2 reports `Compatibility: WSL2`, `Action scope: BLOCKED`, and the `WSL2_GUEST` reason | A WSL2 guest does not expose the bare-metal `/etc/dgx-release` marker, so no release profile can be matched and mutating capabilities stay off | This is expected. Use `system inspect` and `diagnose` for read-only evidence in WSL2. Run platform, MIG, and recipe workflows from the bare-metal DGX OS host. If the host is not WSL2 and still shows `UNKNOWN`, see the next rows |
| `system inspect` on native Windows reports `Compatibility: WINDOWS`, `Action scope: BLOCKED`, and the `WINDOWS_HOST` reason, and `recipe resolve` exits `3` with `UNQUALIFIED_PLATFORM` | Windows has no `/etc/dgx-release` marker, so no release profile can be matched and mutating capabilities stay off | This is expected. Use `system inspect`, `playbook search`, and `diagnose` for read-only evidence on native Windows. Run platform, MIG, and recipe workflows from the bare-metal DGX OS host |
| `system inspect` on a Windows on Arm host reports `ARM64_REQUIRED` | An x64 Python is running under emulation, so it reports `AMD64` instead of `ARM64`. An older `dgx-assist` also reported this for a native ARM64 Python | Run `python -c "import platform; print(platform.machine())"`. If it prints `AMD64`, install the ARM64 build of Python 3.11 or newer and use it to run the installer and `dgx-assist`. If it prints `ARM64`, pull the latest playbook and run `python assets\installer.py update --target C:\path\to\project` |
| `playbook status` or `playbook search` exits `5` with `SIGNATURE_VERIFICATION_FAILED: OpenSSL could not verify the signed content manifest` | An older `dgx-assist` needed an `openssl` executable on `PATH` to verify the bundled guidance snapshot. Native Windows does not ship one, and OpenSSL older than 3.0 cannot verify Ed25519 from raw input | Pull the latest playbook and run the installer's `update` command for the project (Step 13.1). The current CLI verifies the signature itself when OpenSSL is unavailable. If the error persists and reads `failed Ed25519 verification`, the snapshot or its signature was altered; reinstall from a fresh clone |
| `catalog status` reports `Published: 0` and `Runnable: 0`, or a recipe is rejected with `EXPIRED_VALIDATION` | Each published recipe carries physical qualification evidence that is valid for 90 days. Once the evidence in the bundled catalog snapshot passes its `Expires At` date, the recipe stops resolving | A recipe becomes runnable again only with a refreshed catalog. Pull the latest playbook, run the installer's `update` command (Step 13.1), and repeat `catalog status`. If it still reports `Published: 0`, the playbook does not yet ship a refreshed snapshot and `update` cannot restore the recipe; the only other source is a signed live endpoint (Step 13.5). Inspection, guidance search, and diagnostics keep working meanwhile. Do not change the system clock or edit the bundle to bypass the expiry |
| `system inspect` reports `UNQUALIFIED_RELEASE` on a host whose software build matches | The release identity is matched as a whole: `DGX_SWBUILD_VERSION`, `DGX_SWBUILD_DATE`, and `DGX_PRETTY_NAME` together. A matching version and build carrying a different release name — for example `NVIDIA DGX Server` instead of `NVIDIA DGX GB300WS` — is not a recognized profile | Compare all three trusted fields against the Step 6 table. `system inspect` prints them under `Release marker` as `Software version`, `Build date`, and `Release name`; with `--json` they are in `data.release_marker.trusted`. Qualified recipe execution stays blocked until the full identity matches a published profile, because the shipped validation evidence names the exact identity it was qualified on. Do not edit `/etc/dgx-release` to force a match |
| Software 1.0 profile blocks MIG mutation and platform fixes | Expected behavior: the Software 1.0 profile is capability-scoped to guidance, diagnostics, read-only MIG inspection, and explicitly validated recipes | No action. MIG mutation and platform fixes require a profile that enables them. Recipe execution on Software 1.0 needs a recipe validated for that exact profile, and the bundled snapshot currently publishes none |
| No recipe resolves for your model | The bundled v1 catalog has one runnable smoke model, `Qwen/Qwen2.5-Coder-1.5B-Instruct`, qualified for the Software 2.0 profile only, so it does not resolve on Software 1.0; larger candidates are deliberately non-runnable | Run `.dgx-station/bin/dgx-assist recipe models` and `catalog status` to list exact IDs. Other stable reasons: experimental lifecycle, missing LaunchSpec, mutable model or image references, stale recipe hash, expired evidence, wrong release or hardware, ambiguity, or a hard preflight conflict. No error path substitutes a different model |
| `playbook search` returns nothing, with `retrieval_trace.abstained=true` | Query terms did not overlap the pinned content | Narrow the query using hardware-specific terms from the Development Guide. Do not invent a command to fill the abstention |
| `playbook status` reports a missing or corrupt index | Damaged bundled search index | Run `.dgx-station/bin/dgx-assist diagnose run`, then `diagnose fix --report-id REPORT --finding content.playbook.index --dry-run`. Approve the fix before repeating it with `--yes` |
| Mixed-coherency GPU ordering looks wrong in a container | Containers do not automatically inherit host device exposure or ordinals from `/etc/mixed-coherency-gpu-select/env` | Inspect `compatibility.capabilities` first and report observed NVML addressing modes and UUIDs. Check the ordering service only when `mixed_coherency_service` is true. Pass explicit UUIDs; never assume `nvidia-smi` index `0` or `1` is the GB300 CUDA ordinal. See the [mixed-coherency guide](https://docs.nvidia.com/dgx/dgx-station-development-guide/coherency.html) |
| A superseded bring-up passage says one CUDA context cannot use both GPUs | Bring-up content that predates the current Development Guide | Do not follow that guidance on a qualified Software 2.0 profile. The signed retrieval snapshot excludes that passage and records the current Development Guide as the superseding source. Software 2.0 can access ATS and HMM devices; do not import that behavior into Software 1.0 |
| A power check fails or `vsloshd` is missing | `dynamic_power_sloshing` is not enabled on this profile, the `vsloshd` service is not active, or a real budget violation was observed | When the capability is true, report the `vsloshd` service and mode. On Software 1.0 its absence is not a fault. On Software 2.0, `recipe preflight` reports an inactive `vsloshd` as a failed `power.vsloshd` warning that does not block a launch while the observed GPU power caps are inside the 1600 W budget; caps above the budget, or unknown caps with an inactive service, do block it. Report observed caps and violations; never attempt an ad hoc power-cap fix. See the [power-sloshing guide](https://docs.nvidia.com/dgx/dgx-station-development-guide/dynamic-power-sloshing.html) |
| vLLM tuning advice seems too generic | The request lacked an exact model and workload shape | Name the model and give ISL, generated-output distribution, target concurrency, TTFT/inter-token-latency/throughput goals, and repeated-prefix rate, then run `playbook search "gpu_memory_utilization KV cache preemption"` or `playbook search "prefix caching chunked prefill concurrency"`. Do not maximize `gpu_memory_utilization` blindly, treat CPU memory as HBM-equivalent, promise concurrency from ISL alone, or claim a prefix-cache speedup for decode-heavy workloads |
| `recipe preflight` reports `Ready: no` with a failed `playbook.freshness` or `catalog.freshness` check, and `recipe run` stops with `PREFLIGHT_BLOCKED` | Starting a service is a mutation and needs current content. A bundled snapshot stays current until the `Expires At` date of its manifest; after that the check reports `bundled snapshot manifest has expired`. Content fetched from a live endpoint must have been generated within the last 30 days; otherwise the check reports `signed content is older than 30 days`. An older `dgx-assist` applied the 30-day limit to the bundled snapshot too | Pull the latest playbook and run the installer's `update` command (Step 13.1), then create a fresh resolution and repeat `recipe preflight`. For content from a live endpoint (Step 13.5), run `.dgx-station/bin/dgx-assist playbook refresh` and `.dgx-station/bin/dgx-assist catalog refresh`. Do not change the system clock or edit the bundle to bypass the check |
| Preflight reports a port or GPU conflict | Another listener or GPU client owns the resource | Resolve the conflict yourself — `dgx-assist` never stops, kills, or takes over an unknown resource. Create a fresh resolution afterwards if any input changed |
| `recipe stop` leaves the service running | The graceful SIGTERM timeout expired; `dgx-assist` does not implicitly send SIGKILL | The receipt reports a degraded stop and leaves the resource for explicit operator review. Stop it manually after confirming what it is |
| A MIG plan is rejected as stale | Clients, mode, instances, installed profiles, release identity, or the driver changed after planning | Run `mig inspect` and `mig profiles`, then create a new plan. Do not replay or edit the old commands |
| Skills are not discovered by the agent | Incomplete skill folder, wrong directory, or a harness without native skill support | Verify the native path contains the full folder and the exact uppercase filename — `.claude/skills/dgx-station/SKILL.md`, `.agents/skills/…`, `.gemini/skills/…`, or `.cursor/skills/…` — then restart the agent in that project. Upgrade a harness that lacks native skill support rather than transforming the bundle |
| `install.sh status` reports `MODIFIED` files | You edited a managed file after installation | Expected and safe: the installer preserves a modified managed file during update and uninstall. Review it manually, or delete it and re-run `install` to restore the shipped version |
| Install fails with `unmanaged skill collision` or `unmanaged CLI collision` | A same-name file exists that the installer does not own | The installer never overwrites unmanaged files. Move or delete the existing file, then re-run `install` |
| Install fails partway with an OS error | A write failed mid-installation | The installer records a recovery manifest covering the files that landed. Re-run `install` to finish, or `uninstall` to remove them |
| `install-cli --scope user` refuses to write | `~/.local/bin/dgx-assist` already exists or is a symlink | Remove or rename the existing destination, then re-run. The installer refuses to replace a symlink destination or an existing user CLI |
| Context file changes look unexpected | Only the delimited NVIDIA block is managed | Unrelated content is never touched, and the original file is backed up under `.dgx-station/backups/` before the first managed edit. Restore from that backup if needed |

For latest known issues, see the documentation linked under **Resources** for your hardware platform.
