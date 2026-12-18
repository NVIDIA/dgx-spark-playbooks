# Example Test Playbook

> Example/template playbook used to validate the client-hw-playbooks pipeline.

## Table of Contents

- [Overview](#overview)
- [Instructions](#instructions)
- [Overview](#overview)
- [Instructions](#instructions)
- [Overview](#overview)

---

## Overview

## Basic idea

This is an **example playbook** that demonstrates the folder layout and the
metadata files required to publish a playbook in the API Catalog. Copy this
folder and replace the values to bootstrap a new playbook.

## What you'll accomplish

- Understand the required files: `conf.yaml`, `ux-conf.yaml`, and `ux/`.
- See how `tabs`, `resources`, and `cta` render in the Catalog UI.

## What to know before starting

- Basic familiarity with YAML.
- How the CI `.models` list maps each folder to a pipeline job.

## Prerequisites

- A folder under `nvidia/<playbook-name>/` matching the entry in `.gitlab-ci.yml`.

## Instructions

## Step 1. Copy this example

Duplicate `nvidia/playbook-test-station/` and rename it to your playbook name
(keep the `playbook-` prefix).

```bash
cp -r nvidia/playbook-test-station nvidia/playbook-<your-name>
```

## Step 2. Update metadata

Edit `conf.yaml` and `ux-conf.yaml` so `catalog_name`, `name`, and
`artifactName` match the new folder name.

## Step 3. Register in CI

Add `nvidia/playbook-<your-name>` to the `.models` list in `.gitlab-ci.yml`
so the pipeline picks it up.

## Overview

## Basic idea

This is the **Windows** variant of the example playbook. Tabs tagged with
`os` are shown only for the matching option of the OS switch above the tabs;
tabs without `os` are shown for every option.

## What you'll accomplish

- Run the example workflow from PowerShell instead of a Linux shell.
- Confirm the Windows-specific tooling is installed and on your `PATH`.

## What to know before starting

- Basic familiarity with PowerShell.
- Windows 11 with WSL 2 enabled for the GPU passthrough steps.

## Prerequisites

- Windows 11 23H2 or later with the latest NVIDIA driver.
- Administrator access to install packages with `winget`.

## Instructions

## Step 1. Install the tooling

Open PowerShell as Administrator and install Git and Python.

```powershell
winget install --id Git.Git -e
winget install --id Python.Python.3.12 -e
```

## Step 2. Copy this example

Duplicate the folder and rename it to your playbook name (keep the
`playbook-` prefix).

```powershell
Copy-Item -Recurse nvidia\playbook-test-station nvidia\playbook-<your-name>
```

## Step 3. Register in CI

Add `nvidia/playbook-<your-name>` to the `.models` list in `.gitlab-ci.yml`
so the pipeline picks it up.

## Overview

## Basic idea

Random text
