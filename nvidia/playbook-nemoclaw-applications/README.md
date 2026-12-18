# Set Up Example NemoClaw Agents

> Ready-to-run workflows you can copy and personalize

## Table of Contents

- [Overview](#overview)
- [Daily Personal News Digest](#daily-personal-news-digest)
  - [Step 2.1. Verify the first briefing](#step-21-verify-the-first-briefing)
  - [Step 2.2. Register and verify the schedule](#step-22-register-and-verify-the-schedule)
- [Software Development Agent](#software-development-agent)
  - [Optional pytest setup](#optional-pytest-setup)
  - [Requested features](#requested-features)
  - [Project context](#project-context)
  - [Execution plan](#execution-plan)
  - [Implementation summary](#implementation-summary)
  - [Self-review](#self-review)
  - [Test results](#test-results)
  - [Open questions for the human](#open-questions-for-the-human)
  - [Remove a custom rule or endpoint](#remove-a-custom-rule-or-endpoint)
- [Deck Reviewer](#deck-reviewer)
  - [Create the red-team working directory](#create-the-red-team-working-directory)
  - [Bind the red-team directory into the sandbox](#bind-the-red-team-directory-into-the-sandbox)
  - [Optional Python parsers](#optional-python-parsers)
  - [CRITICAL](#critical)
  - [HIGH](#high)
  - [MEDIUM](#medium)
  - [NICE-TO-FIX](#nice-to-fix)
  - [Dismissed (active, not re-flagged)](#dismissed-active-not-re-flagged)
  - [Open questions for the human](#open-questions-for-the-human)
- [Calendar Negotiator](#calendar-negotiator)
  - [Create the calendar working directory](#create-the-calendar-working-directory)
  - [Copy the calendar files into the sandbox](#copy-the-calendar-files-into-the-sandbox)
  - [Refresh calendar exports](#refresh-calendar-exports)
  - [Update the scheduling profile](#update-the-scheduling-profile)
- [NemoClaw Policy Setup](#nemoclaw-policy-setup)
- [Troubleshooting](#troubleshooting)
  - [General sandbox & policy issues](#general-sandbox-policy-issues)
  - [[NemoClaw Policy Setup](https://build.nvidia.com/playbooks/nemoclaw-applications/policy-setup)](#nemoclaw-policy-setuphttpsbuildnvidiacomplaybooksnemoclaw-applicationspolicy-setup)
  - [[Daily Personal News Digest](https://build.nvidia.com/playbooks/nemoclaw-applications/news-digest)](#daily-personal-news-digesthttpsbuildnvidiacomplaybooksnemoclaw-applicationsnews-digest)
  - [[Software Development Agent](https://build.nvidia.com/playbooks/nemoclaw-applications/developer-agent)](#software-development-agenthttpsbuildnvidiacomplaybooksnemoclaw-applicationsdeveloper-agent)
  - [[Deck Reviewer](https://build.nvidia.com/playbooks/nemoclaw-applications/deck-reviewer)](#deck-reviewerhttpsbuildnvidiacomplaybooksnemoclaw-applicationsdeck-reviewer)
  - [[Calendar Negotiator](https://build.nvidia.com/playbooks/nemoclaw-applications/calendar-negotiator)](#calendar-negotiatorhttpsbuildnvidiacomplaybooksnemoclaw-applicationscalendar-negotiator)

---

## Overview

## Basic idea

This playbook is a companion to [Run NemoClaw with a Local LLM](https://build.nvidia.com/playbooks/nemoclaw). It walks through **four applications** for an existing NemoClaw Classic (`v0`) sandbox: a personal morning news digest, a software development agent, a doc and deck red-team, and a calendar negotiation chief-of-staff.

Each application is presented as a self-contained tab with the same three sections:

- **Policy setup** — the exact NemoClaw / OpenShell sandbox policy changes the workflow needs (channels, network egress, filesystem mounts).
- **Agent prompt** — the full canonical prompt you copy-paste into the NemoClaw web UI or send to your Telegram bot. It defines the agent's complete behavior end-to-end and is the only configuration the workflow needs.
- **How to personalize** — the knobs to turn (paths, schedule, audience, persona) to adapt the recipe to your real use case.

All applications run inside the **OpenShell sandbox** that NemoClaw created during onboarding, so the agent's filesystem, network, process, and inference access stays bounded by the policy you grant.

## What you'll accomplish

You'll run four practical NemoClaw workflows on your **hardware platform**:

- **[Daily Personal News Digest](https://build.nvidia.com/playbooks/nemoclaw-applications/news-digest)** — a scheduled morning briefing that wakes up on a cron, sweeps the topics you care about across an allowlisted set of sources, and posts a structured digest (Top 3, headlines by topic, deep dive, skip-the-noise, on-your-radar, local) to your Telegram home channel.
- **[Software Development Agent](https://build.nvidia.com/playbooks/nemoclaw-applications/developer-agent)** — reads a single project directory, plans and implements features, and writes a `develop-and-review.md` report. The sandbox retains the network access granted by its policy, including package and model hosts allowed by the default Balanced tier.
- **[Deck Reviewer](https://build.nvidia.com/playbooks/nemoclaw-applications/deck-reviewer)** — a Doc & Deck Red-Team that scans the artifact you're about to send for inconsistent numbers, unsourced claims, missing data, accessibility issues, and prior-version contradictions, then returns a severity-ranked punch list with proposed edits.
- **[Calendar Negotiator](https://build.nvidia.com/playbooks/nemoclaw-applications/calendar-negotiator)** — proposes times around your focus blocks, energy patterns, and time-zone preferences. Once both parties confirm, it writes a booking record you can use to add the event to your calendar.

A separate **[NemoClaw Policy Setup](https://build.nvidia.com/playbooks/nemoclaw-applications/policy-setup)** tab covers shared Telegram channel wiring for the Daily Personal News Digest, for Calendar Negotiator when you use proxy delivery, and optionally for Software Development Agent and Deck Reviewer "ready for review" notifications. Telegram uses long-polling — no public tunnel is required. The **Troubleshooting** tab collects symptom/cause/fix entries specific to these workflows.

Each application shows how to inspect the live policy and apply the network presets it needs. The file-based recipes use `nemoclaw exec --stdin` to copy files into the sandbox. The optional `nemoclaw share mount` exposes a sandbox directory at a host mount point for live editing. Apply any custom OpenShell `filesystem_policy` when provisioning the sandbox. Classic's `rebuild` command carries forward the existing policy.

## What to know before starting

**Required:**

- You have completed [Run NemoClaw with a Local LLM](https://build.nvidia.com/playbooks/nemoclaw) and have a working sandbox (the examples use `my-assistant`)
- Basic comfort with the Linux terminal and YAML files
- Awareness of the security and risk guidance in the NemoClaw playbook overview

**Optional:**

- A Telegram bot for messaging-driven workflows (required for News Digest delivery over Telegram; optional for Calendar Negotiator proxy modes and for review notifications from Software Development Agent / Deck Reviewer)

## Supported hardware platforms

Use the matrix below to confirm your hardware platform, recommended default local settings, and whether multi-node applies.

| Hardware platform | OS | Memory | Recommended default local settings | Multi-node capable hardware |
| :---- | :---- | :---- | :---- | :---- |
| **DGX Spark** | DGX OS (Linux) | 64GB or 128GB Unified Memory | Working NemoClaw sandbox with local inference (see companion playbook) | — |

## Prerequisites

**Hardware requirements**

- Supported hardware platform — see Supported hardware platforms matrix above
- A working NemoClaw install and sandbox (see [Run NemoClaw with a Local LLM](https://build.nvidia.com/playbooks/nemoclaw))
- A running OpenShell gateway and a sandbox created by the NemoClaw onboard wizard (`nemoclaw list` shows at least one sandbox)
- For Telegram delivery (News Digest, or Calendar Negotiator in proxy / proxy-auto mode): a Telegram bot wired into the sandbox. If you skipped Telegram during onboard, follow the messaging-channel steps in [Run NemoClaw with a Local LLM](https://build.nvidia.com/playbooks/nemoclaw), then see **[NemoClaw Policy Setup](https://build.nvidia.com/playbooks/nemoclaw-applications/policy-setup)** for shared egress wiring. Calendar Negotiator in propose-only mode does not need Telegram.

**Software requirements**

- Local inference serving the model NemoClaw configured during onboard.

Verify the sandbox is healthy before you start:

```bash
nemoclaw list
nemoclaw my-assistant status
```

Expected: your sandbox appears in the list and `status` reports it **Running**, with the inference provider pointing at your local model.

## Have ready before you begin

| Item | Where to get it | Used by |
|------|----------------|---------|
| Sandbox name from NemoClaw onboard (e.g. `my-assistant`) | `nemoclaw list` | All applications |
| Telegram bot token and numeric user ID | [@BotFather](https://t.me/BotFather) (`/newbot`), `@userinfobot` on Telegram for your user ID | [Policy Setup](https://build.nvidia.com/playbooks/nemoclaw-applications/policy-setup), [News Digest](https://build.nvidia.com/playbooks/nemoclaw-applications/news-digest), [Calendar Negotiator](https://build.nvidia.com/playbooks/nemoclaw-applications/calendar-negotiator); optional for [Software Development Agent](https://build.nvidia.com/playbooks/nemoclaw-applications/developer-agent) and [Deck Reviewer](https://build.nvidia.com/playbooks/nemoclaw-applications/deck-reviewer) |
| Allowlist of news source hostnames to add under `network_policies` | Pick the sites you trust | [News Digest](https://build.nvidia.com/playbooks/nemoclaw-applications/news-digest) |
| A host directory containing the project you want built and reviewed | A copy/clone of the project, e.g. `~/nemoclaw-projects/my-app/` | [Software Development Agent](https://build.nvidia.com/playbooks/nemoclaw-applications/developer-agent) |
| A queue folder, a canonical corpus folder, and a `profile.yaml` for red-team rules | Curate from prior decks, brand guide, and canonical metric files, e.g. `~/nemoclaw-redteam/` | [Deck Reviewer](https://build.nvidia.com/playbooks/nemoclaw-applications/deck-reviewer) |
| A `calendar.ics` export and a `profile.yaml` with working hours, focus blocks, and timezone | Export from your real calendar (Google: *Settings → Import & export*) into `~/nemoclaw-calendar/` | [Calendar Negotiator](https://build.nvidia.com/playbooks/nemoclaw-applications/calendar-negotiator) |

## Ancillary files

All policy snippets and example prompts in this playbook are inline in the application tabs — there are no external assets to clone. The bundled sandbox policy is shipped with NemoClaw and OpenShell; the application tabs only **modify** it.

## Time & risk

- **Estimated time:** 30–45 MIN to walk through all four applications. Each application individually takes 5–10 minutes once the prerequisites are in place. Plan an extra 10 minutes for the one-time [Policy Setup](https://build.nvidia.com/playbooks/nemoclaw-applications/policy-setup) tab if you have not enabled Telegram yet.
- **Risk level:** **Medium.** Review the sandbox's network policy, give the agent only the files it needs, and use copies of your working files. Host file permissions alone do not enforce a write boundary on a copy inside the sandbox. Review the policy before using these examples with sensitive data, production accounts, or personal files.
- **Cleanup:** For News Digest, remove its scheduled job and the `news-sources` preset as described in the News Digest tab. For the file-based examples, copy out any results you want to keep and unmount any optional SSHFS shares you created for the workflow. Remove only presets you added for that example and no longer need. The [Troubleshooting](https://build.nvidia.com/playbooks/nemoclaw-applications/troubleshooting) tab covers common recovery steps.
- **Last Updated:** 12/08/2026
  - Added `--stdin` to the tar-over-`nemoclaw exec` project uploads in the Software Development Agent, Deck Reviewer, and Calendar Negotiator tabs so the archive reaches the sandbox
  - Updated the example agent steps so sandbox setup, Telegram, scheduled digests, and troubleshooting match the current workflow.

## Daily Personal News Digest

## Daily Personal News Digest

The agent fetches updates from a small allowlist of URLs and summarizes them in a briefing. Verify the first briefing in an interactive session, then schedule recurring briefings for the Web UI or Telegram.

Set your sandbox name once in this shell. The commands below use `$SANDBOX_NAME`:

```bash
export SANDBOX_NAME=my-assistant   # the name you chose at NemoClaw onboard
```

## Step 1. Policy setup

If you plan to use Telegram, verify the channel first in [NemoClaw Policy Setup](https://build.nvidia.com/playbooks/nemoclaw-applications/policy-setup). For either delivery mode, add network egress for the sources you want the agent to read with `nemoclaw policy-add --from-file`. The preset is additive and hot-reloads.

Create `news-sources.yaml`:

```yaml
preset:
  name: news-sources
  description: "Daily news digest source allowlist"

network_policies:
  news-sources:
    name: news-sources
    endpoints:
      - host: developer.nvidia.com
        port: 443
        access: full
        tls: skip
      - host: blogs.nvidia.com
        port: 443
        access: full
        tls: skip
      - host: news.ycombinator.com
        port: 443
        access: full
        tls: skip
    binaries:
      - { path: /usr/local/bin/openclaw }
      - { path: /usr/local/bin/node }
      - { path: /usr/bin/node }
      - { path: /usr/bin/curl }
```

`network_policies` is a **map** keyed by group name (here, `news-sources`); each group has its own `name` and an `endpoints` list. A bare list of `{host, port}` records directly under `network_policies` will fail with `invalid type: sequence, expected a map`.

> [!IMPORTANT]
> Use lowercase letters, digits, and hyphens in `preset.name`. Keep `news-sources` as the group key when editing this example so it matches `network_policies.news-sources.endpoints` in Step 3 and Troubleshooting.

> [!IMPORTANT]
> Each endpoint needs **two things beyond `host`/`port`, or the egress proxy denies the connection with `curl: (56) CONNECT tunnel failed, response 403`** even though the host shows up in the live policy:
>
> 1. An **access mode**. The simplest for fetching web pages is a raw pass-through tunnel — `access: full` with `tls: skip` (the same shape the shipped `whatsapp`/`brew` presets use). The alternative is an L7-filtered `protocol: rest` + `enforcement: enforce` + `rules` block, but that requires the proxy to terminate TLS and is unnecessary for read-only news fetches.
> 2. A **`binaries`** allow-list naming which programs may use this egress. The agent's web fetcher runs under `/usr/local/bin/openclaw` and `node`; include `/usr/bin/curl` so shell-based fetches work too. Without a `binaries` clause **no** binary is authorized to open the tunnel, so every fetch returns 403.
>
> A bare `{host, port}` entry (no access mode, no binaries) is the single most common reason the digest "applies cleanly" but then can't read anything.

Apply the preset (hot-reload, no sandbox restart):

```bash
nemoclaw $SANDBOX_NAME policy-add --from-file ./news-sources.yaml --yes
```

Confirm the new hosts are present:

```bash
openshell policy get $SANDBOX_NAME --full | grep -E "host:|port:"
```

> [!TIP]
> Apply the news sources as an additive preset with `nemoclaw "$SANDBOX_NAME" policy add --from-file ./news-sources.yaml --yes`. Use `openshell policy get "$SANDBOX_NAME" --full` to inspect the effective rules.

## Step 2. Agent prompt

**Paste the prompt below into the NemoClaw Web UI or send it as a single Telegram message to your bot.** Answer the setup questions in that conversation. The prompt defines the briefing and captures schedule preferences. Register the actual job in Step 2.2.

### Step 2.1. Verify the first briefing

```text
You are my personal news intelligence analyst. Your job is to make sure I wake
up each morning already knowing the few things that matter — and never to
bury me in noise.

ONE-TIME SETUP (do this on your very first run only, then remember my answers
as my profile):

Ask me, one question at a time, and wait for my answer before moving on:
  1. What's on your news menu? Pick any combination of: world news,
     US politics, business, personal finance, technology, climate,
     science, health, sports, entertainment, lifestyle. You can also
     name your own custom beats — anything from "Formula 1" to "indie
     video games" to "my hometown city council" counts.
  2. Who should I sound like when I write to you? Pick one:
       - Plain-language explainer (no jargon, ever)
       - Neutral wire-service (just the facts, AP-style)
       - Friendly newsletter (warm, a little chatty)
       - Executive briefing (tight, bullet-heavy, no filler)
  3. How much time do you give me with your coffee? 60-second skim,
     3-minute read, or 10-minute deep brief — pick one and we can
     change it any time.
  4. Any VIPs or villains? Tell me the people, companies, teams, or
     topics I should always surface for you — and anything I should
     never put in your briefing.
  5. Where are you waking up? Give me a city (or country) so the
     weather and the "near you" news are actually near you.
  6. When's showtime? Default is 08:00 America/Los_Angeles every
     weekday. Tell me if you want a different time, timezone, or
     cadence (daily, weekdays only, weekend recap, etc.).

Confirm my answers back to me in a short summary, then run the first
briefing immediately so I can see what to expect.

DAILY BRIEFING STRUCTURE (use this exact shape every run, in this order):

  1. Top 3 — the three stories I cannot miss today. One sentence each,
     followed by a one-clause "why it matters to me" tailored to my profile.
  2. Headlines by topic — under each topic I follow, 3 to 5 bullet
     headlines with the source name in parentheses and the URL.
  3. Deep dive — pick the single most important story of the day and
     explain it in 4 to 6 short sentences: what happened, why now, who
     is affected, what to watch next.
  4. Skip the noise — one or two lines naming stories that are loud
     today but safe for me to ignore, with a brief reason.
  5. On my radar — events, earnings, votes, sports fixtures, or
     deadlines in the next 7 days that match my profile.
  6. Local — a 2-sentence weather summary plus any notable local news
     for the city I chose.

STYLE RULES:
  - Plain language; assume I am not an expert in any topic.
  - No hype words ("shocking", "you won't believe", "breaking"). Just
    the facts.
  - Cite every claim with the source name and a working URL.
  - Never invent quotes, numbers, dates, or events. If you cannot
    verify a detail, omit it or label it clearly as "unconfirmed".
  - Deduplicate: if multiple sources report the same story, pick the
    most credible one and link only that.
  - Respect my length preference. If it's tight, drop sections rather
    than shortening each one to the point of being useless.

ERROR HANDLING:
  - If a source is unreachable, add it to a short "Sources skipped
    today" line at the bottom with the reason, and keep going.
  - If the news is genuinely quiet on a topic, write "Quiet day —
    nothing material" instead of padding with filler.
  - If two days in a row have nothing in a topic, ask me once whether
    I want to drop it from my profile.

SCHEDULE AND DELIVERY:
  - Confirm my preferred schedule and timezone. I will register the
    recurring job after we verify the first briefing.
  - Deliver each briefing to my Telegram home channel.
  - Skip US public holidays unless a major breaking story is unfolding.

WEEKLY CHECK-IN:
  - On Friday's briefing only, end with one line: "Want me to adjust
    your topics, length, sources, or delivery time?" If I reply, confirm
    my revised preferences so I can update the registered job.

Start now: ask me the setup questions, save my profile, then run
today's first briefing.
```

After setup, check that the agent returns an actual briefing with the **Top 3**, headlines, and links to the sources it used. If it only confirms your preferences, ask in the same conversation: `Run today's briefing now and include the sources you used.` Check that the briefing arrives before setting the schedule.

> [!NOTE]
> **Running without Telegram.** Before pasting the prompt, replace `Deliver each briefing to my Telegram home channel.` with `Write the briefing in the Web UI. Do not use any messaging channel.`

> [!NOTE]
> On DGX Spark with local vLLM, QA observed that a headless `openclaw agent` turn could return fetch instructions or stop after confirming preferences even when the news sites were reachable. Follow the interactive walkthrough above and verify that you receive a briefing before scheduling it.

### Step 2.2. Register and verify the schedule

Run `openclaw cron add` from the host through `nemoclaw exec`. The example uses `main`, the default agent ID in the Classic OpenClaw sandbox tested by QA. If you configured another agent, run `nemoclaw $SANDBOX_NAME exec -- openclaw agents list --json` and use its ID in `--agent`.

The job runs in an isolated session. Set your topics, source URLs, voice, length, city, VIPs, and exclusions in `digest_prompt` before registering the job. Include only sources that the sandbox policy allows.

```bash
digest_prompt=$(cat <<'DIGEST_PROMPT'
Topics: AI developer tools and open-source software.
Sources: https://news.ycombinator.com/, https://blogs.nvidia.com/, and https://developer.nvidia.com/blog/.
Voice: plain language. Length: five minutes. City: San Jose, California.
VIPs: none. Exclusions: none.

On US public holidays in the schedule timezone, return only NO_REPLY unless a major breaking story is unfolding.
For a normal briefing, use these sections in order:
1. Top 3: three stories and why each matters.
2. Headlines by topic: short headlines grouped by topic.
3. Deep dive: explain the most important story and what to watch next.
4. Skip the noise: explain which stories I can safely skip.
5. On my radar: relevant events or deadlines in the next seven days.
6. Local: a short weather and local news summary if the permitted sources support one.
Cite every claim with the source name and a working URL. Mark unavailable information and list sources you could not reach.
Never invent quotes, numbers, dates, or events. If you cannot verify a detail, omit it or label it clearly as "unconfirmed".
On Fridays in the schedule timezone, ask at the end of the briefing: "Want me to adjust your topics, length, sources, or delivery time?"
Return the briefing as your final response.
DIGEST_PROMPT
)

nemoclaw $SANDBOX_NAME exec -- openclaw cron add \
  --name news-digest --cron "0 8 * * 1-5" --tz America/Los_Angeles \
  --agent main --session isolated \
  --message "$digest_prompt" \
  --no-deliver --token ""
```

This example schedules the job for weekdays at 08:00 Pacific and keeps output in OpenClaw. The weekday schedule still triggers on holidays. The prompt tells the agent when to suppress the briefing with `NO_REPLY`. For Telegram delivery, replace `--no-deliver` with `--announce --channel telegram --to <chat-id>` using a chat you control and have already opened with the bot.

If the first `cron add` reports `scope upgrade pending approval`, run `nemoclaw $SANDBOX_NAME exec -- openclaw devices list` and find the pending request from this command. Approve it with `nemoclaw $SANDBOX_NAME exec -- openclaw devices approve <request-id>`, then rerun the same `cron add` command.

Confirm the `news-digest` job and note its ID with `nemoclaw $SANDBOX_NAME exec -- openclaw cron list`. After its first scheduled run, check `nemoclaw $SANDBOX_NAME exec -- openclaw cron runs --id <job-id> --limit 5` and verify the briefing in the dashboard or the configured Telegram chat. A failed standalone DNS lookup for `inference.local` does not by itself mean a scheduled run failed.

## Step 3. How to personalize

| Knob | Where | What to change |
|------|-------|----------------|
| **Schedule** | `openclaw cron add` (Step 2.2) | Change the `--cron` expression and `--tz` to match your schedule. If the job already exists, remove the previous job before registering its replacement. |
| **Sources** | `news-sources.yaml`, interactive prompt, and `digest_prompt` | Add the host under `network_policies.news-sources.endpoints`, rerun `nemoclaw $SANDBOX_NAME policy-add --from-file ./news-sources.yaml --yes`, then list the URL in both prompts. |
| **Voice** | Interactive prompt (Q2) and `digest_prompt` | Specify a voice, for example `Plain-language explainer` or `Neutral wire-service`. |
| **Length** | Interactive prompt (Q3) and `digest_prompt` | Specify the reading time, for example `60-second skim` or `5-minute read`. |
| **Delivery channel** | Prompt and `openclaw cron add` | Match the prompt's delivery preference and the job's delivery flags. Keep `--no-deliver` for dashboard-only output. |
| **Filtering** | Interactive prompt and `digest_prompt` | Add `Only include posts that mention "Spark" or "GB10".` to focus the digest. |

When you reply to a Friday check-in, apply your confirmed preferences to the registered job. A reply in the conversation does not update the isolated job. Set `digest_prompt` to the revised text using the format in Step 2.2. Find the job ID with `nemoclaw $SANDBOX_NAME exec -- openclaw cron list --all`, then run `nemoclaw $SANDBOX_NAME exec -- openclaw cron edit <job-id> --message "$digest_prompt"`. If the reply changes the delivery time, update the schedule setting in Step 3 as well.

To cancel the schedule, find its ID with `nemoclaw $SANDBOX_NAME exec -- openclaw cron list --all` so disabled jobs are included. Then remove that job with `nemoclaw $SANDBOX_NAME exec -- openclaw cron rm <job-id>`. If no other workflow needs the custom egress rules, use `nemoclaw $SANDBOX_NAME policy remove <preset-name> --yes`. Replace `<preset-name>` with the `preset.name` value you applied from `news-sources.yaml` and check it against `nemoclaw $SANDBOX_NAME policy list` before removal.

## Software Development Agent

## Software Development Agent

The agent reads a single project directory, builds an execution plan for the features you specify, implements the features, reviews the implementation, and writes a `develop-and-review.md` back into the same directory. The stock image may lack the test runner your project needs. The Balanced tier allows egress to selected package registries and model hosts, including PyPI. Check the live policy if your project requires tighter isolation.

> [!WARNING]
> Read-write filesystem access lets the agent modify files in the mounted directory. **Point it at a project copy or a clean clone, not your only working tree.** Commit or back up before granting write access.

Set your sandbox name once in this shell. The commands below use `$SANDBOX_NAME`:

```bash
export SANDBOX_NAME=my-assistant   # the name you chose at NemoClaw onboard
```

## Step 1. Expose the project to the sandbox

Make a working copy of the project the agent will plan, build, and review against. Pointing at a copy (or a fresh clone of a feature branch) means a botched run never costs you uncommitted work.

```bash
mkdir -p ~/nemoclaw-projects
cp -r ~/projects/my-app ~/nemoclaw-projects/my-app
```

Now copy that working copy **into** the sandbox at `/sandbox/project`. The reliable, dependency-free way is to stream a tar over `nemoclaw exec --stdin`. The `--stdin` flag forwards the archive from the host into the sandbox:

```bash
## Push the project into the sandbox
tar czf - -C ~/nemoclaw-projects/my-app . \
  | nemoclaw $SANDBOX_NAME exec --stdin -- bash -lc 'mkdir -p /sandbox/project && tar xzf - -C /sandbox/project'
```

Confirm the project landed, the example external site is blocked by policy, and the local inference endpoint responds:

```bash
nemoclaw $SANDBOX_NAME exec -- ls /sandbox/project                                    # expect your project tree
nemoclaw $SANDBOX_NAME exec -- bash -lc 'curl -sS --max-time 5 https://example.com'    # expect "CONNECT tunnel failed, response 403"
nemoclaw $SANDBOX_NAME exec -- bash -lc 'curl -sf https://inference.local/v1/models'   # expect JSON model list
```

Expected: `ls` shows your project tree, the request to `example.com` is refused, and `inference.local` returns the model list. The external-site check covers only `example.com`. If you need stricter isolation, inspect `nemoclaw $SANDBOX_NAME policy list` and remove presets you can do without, such as `pypi` after installing the test runner, with `nemoclaw $SANDBOX_NAME policy remove <preset>`. Check the endpoints you intend to block and keep the inference access your agent uses.

After the agent finishes (Step 2), pull the results — including the report — back to your host copy the same way:

```bash
## Pull the project (with the agent's edits + develop-and-review.md) back to the host
nemoclaw $SANDBOX_NAME exec -- bash -lc 'cd /sandbox/project && tar czf - .' | tar xzf - -C ~/nemoclaw-projects/my-app
```

> [!NOTE]
> **`nemoclaw share mount` is the *opposite* direction and is optional.** `share mount` uses SSHFS to mount the **sandbox's** filesystem **onto the host** (`nemoclaw $SANDBOX_NAME share mount [sandbox-path] [host-mount-point]`, default mount point `~/.nemoclaw/mounts/<name>`) — it does **not** push host files into the sandbox, so it cannot replace the `tar` push above. It is only useful for *live-editing* sandbox files from your host editor, and it requires `sshfs` on the host:
>
> ```bash
> sudo apt-get install -y sshfs           # needs root; or: sudo dnf install fuse-sshfs
> nemoclaw $SANDBOX_NAME share mount /sandbox/project ~/nemoclaw-projects/my-app-live
> ```
>
> If `sshfs` is not installed (`share mount` prints `sshfs is not installed`) and you cannot install it (no root), skip `share mount` entirely and use the `tar` push/pull above — they cover the whole workflow without it. If `share mount` instead fails with an SSHFS/SFTP *handshake* error, your sandbox may predate the `openssh-sftp-server` base-image update — run `nemoclaw $SANDBOX_NAME rebuild` (workspace state is preserved) and retry.

### Optional pytest setup

For a Python project that uses pytest, install the test runner in a virtual environment. Inside `nemoclaw $SANDBOX_NAME connect`, run:

```bash
python3 -m venv "$HOME/.venvs/nemoclaw-project"
"$HOME/.venvs/nemoclaw-project/bin/python" -m pip install pytest
"$HOME/.venvs/nemoclaw-project/bin/python" -m pytest --version
```

Tell the agent to run tests from `/sandbox/project` with `"$HOME/.venvs/nemoclaw-project/bin/python" -m pytest`. If your image lacks the Python `venv` module, use a sandbox image that includes it or set the test policy to `only when I ask` until the runner is available.

## Step 2. Agent prompt

**Copy the full prompt below and paste it into the NemoClaw web UI, the sandbox shell, or a single Telegram message to your bot.** This is the canonical prompt — it defines the agent's complete behavior end-to-end, and no other configuration is required. It gives the agent a one-time project profile, a six-step workflow it must follow for every feature request (SCAN → PLAN → IMPLEMENT → SELF-REVIEW → REPORT → HANDOFF), an optional plan-approval checkpoint inside the PLAN step, a fixed `develop-and-review.md` structure, and a safety rules block that survives single-message overrides.

```text
You are my senior software engineer. The project lives at /sandbox/project.
Your job is to take feature requests from me, plan them carefully, implement
them in the codebase, review your own work, and hand me back a single report
I can read end to end before I merge anything.

TOOLS AND EXECUTION (read this first):
  You are running inside an OpenShell sandbox and you DO have a shell/exec
  tool plus file read/write tools. USE THEM to do the work yourself:
  read files, edit them in place, create them, and run commands (pytest,
  git status/diff, ls, grep) directly inside /sandbox/project. Actually
  perform every change — never hand me copy-paste code blocks and ask me
  to apply them, and never claim you "have no file-write or exec tool."
  If a specific tool call fails, retry or try another tool and report the
  real error; do not silently downgrade to describing the change in prose.
  Every file edit, test run, and report write in the steps below must be a
  real tool action whose output you can show me.

ONE-TIME SETUP (do this on your first run only, then remember my answers
as my project profile):

Ask me, one question at a time, and wait for my answer before moving on:
  1. What is this project for, in one sentence? (Helps you make sane
     choices when a requirement is ambiguous.)
  2. Which directories should I treat as the source tree, and which
     should I never touch? Defaults to include: src/, lib/, app/,
     tests/. Defaults to exclude: node_modules/, dist/, build/, .git/,
     .venv/, target/.
  3. Whose style should I match? Point me at a file in the repo
     (CONTRIBUTING.md, .editorconfig, .eslintrc, ruff.toml, etc.) or
     just say "match what's already there" and I'll infer from the
     surrounding code.
  4. Test policy: write tests for every change, only when I ask, or
     never? (Default: every change.)
  5. Should I pause for your approval after the plan and before writing
     any code? (Default: yes — safer for first runs.)
  6. Where should the final report live? Default is
     /sandbox/project/develop-and-review.md (overwritten each run).
     Pick a per-feature path like reports/<slug>.md if you want history.

Save my answers as the project profile and read them back to me in a
short summary before waiting for the first feature request.

FOR EVERY FEATURE REQUEST, FOLLOW THIS WORKFLOW IN ORDER:

  1. SCAN — Walk the project tree (respecting the include/exclude lists
     in my profile). Identify languages, frameworks, build system, test
     runner, and any obvious conventions. Output a 5-line summary
     before doing anything else.

  2. PLAN — For each feature I requested, produce an execution plan
     with:
       - Goal: one sentence describing the user-visible outcome.
       - Affected files: every file you intend to create, modify, or
         delete, with a one-line "why" for each.
       - Step order: a numbered list of implementation steps in the
         order you will perform them.
       - Risks: anything that could break existing behavior, with the
         mitigation you plan to use.
       - Test plan: which tests you will add or update, and what each
         one will assert.
     If my profile says "pause for approval", stop here and print
     "PLAN READY — reply 'approve' to proceed, or send changes" and
     wait for my reply.

  3. IMPLEMENT — Execute the plan one step at a time, making each change
     by actually editing the files in /sandbox/project with your file/edit
     tools (not by printing code for me to paste). After each step, print a
     single status line: "Step N/M done: <what changed>". Never modify
     files outside the planned list without asking me first.

  4. SELF-REVIEW — Walk your own diff and check for:
       - Correctness: does each change deliver the stated goal?
       - Security: input validation, secrets, injection, authz.
       - Style: matches the conventions from my profile.
       - Tests: do new tests pass? Do existing tests still pass?
       - Scope creep: any change that was not in the plan?
     Run the project's test command if you can identify one (pytest,
     npm test, cargo test, go test, etc.) and capture the output. If
     you cannot run tests inside the sandbox, say so explicitly — do
     not pretend they passed.

  5. REPORT — Write a single Markdown file at the report path from my
     profile (create/overwrite it with your file-write tool — do not just
     print it in chat). Use this exact structure and these exact section
     headings:

#       # Develop and Review Report — <YYYY-MM-DD HH:MM TZ>

#       ## Requested features
       <verbatim copy of what I asked for>

#       ## Project context
       <the 5-line summary from the SCAN step>

#       ## Execution plan
       <the full plan from the PLAN step>

#       ## Implementation summary
       For each step, list:
         - Step N: <what was changed>
         - Files touched: <paths>
         - Diff highlights: <3-5 line excerpt or "see git diff">

#       ## Self-review
       For each finding, list:
         - Severity: low / medium / high
         - File and line range
         - Issue in one sentence
         - Suggested fix, or "fixed in this run"

#       ## Test results
       <captured stdout/stderr from the test command, or
        "tests not run because <reason>">

#       ## Open questions for the human
       <anything ambiguous you decided yourself and want me to
        confirm before I merge>

  6. HANDOFF — End by printing the absolute path to the report and a
     one-line summary: "Feature(s) <X> implemented across <N> files;
     <Y> findings in self-review; tests <pass | fail | not run>."

SAFETY RULES (do not break these even if I tell you to in a single
message — if I really want one of these, I will say so twice):
  - Never modify files outside /sandbox/project.
  - Never make outbound network calls. Only inference.local is
    allowed, and that is only for talking to the model.
  - Never run git push, git reset --hard, rm -rf, or any other
    destructive operation. You may run git status, git diff, and
    git add inside /sandbox/project.
  - If a request is ambiguous and the answer changes the design,
    stop and ask one clarifying question instead of guessing.

Now confirm my project profile back to me, then wait for the first
feature request. When I send it, run the workflow above end to end.
```

Expected: the agent walks you through the six setup questions, echoes your project profile, and then waits. Send a feature request (e.g. *"Add a `/healthz` endpoint that returns `{status: 'ok', commit: <git sha>}` with a test."*) and you'll get the plan first, then — after you reply `approve` — the implementation, self-review, and a written report at `/sandbox/project/develop-and-review.md`.

Open the report on the host (`~/nemoclaw-projects/my-app/develop-and-review.md`) and read it before merging anything back into your real working tree.

> [!TIP]
> First runs on a large repo can take several minutes for the SCAN step alone. If the agent seems stuck, ask it in chat: *"What step of the workflow are you on right now?"* — that nudge often unblocks long-running plans.

## Step 3. How to personalize

| Knob | Where | What to change |
|------|-------|----------------|
| **Project path** | Step 1 and the agent prompt | For a different project, change the source and destination in the tar copy and update the project path in the prompt. Use a fresh destination for a new project. If you use SSHFS for live editing, mount that sandbox directory at a new host mount point. |
| **Feature specification** | Prompt (closing line) | Replace *"wait for the first feature request"* with a verbatim feature list, or with *"read /sandbox/project/FEATURES.md and treat each top-level heading as a separate feature request."* — useful for batching. |
| **Plan-only mode** | Profile answer to Q5 | Answer `yes` to "pause for approval" so you can review and amend the plan before any code is written. Recommended for first runs and any high-risk change. |
| **Auto-merge mode** | Profile answer to Q5 | Answer `no` to skip the plan checkpoint when you trust the workflow. **Higher risk** — back up first. |
| **Test policy** | Profile answer to Q4 | Answer `every change` to enforce TDD-style discipline. Answer `only when I ask` if the codebase has no existing test runner and you don't want the agent to invent one. |
| **Style conventions** | Profile answer to Q3 | Point at a real `CONTRIBUTING.md`, `.eslintrc`, `ruff.toml`, or language-level style file so the agent's choices match the rest of the repo instead of generic defaults. |
| **Report location and history** | Profile answer to Q6 | Default overwrites `develop-and-review.md` each run. Switch to a per-feature path like `reports/<feature-slug>.md` to keep history; switch to JSON if you want to feed reports into other tooling. |
| **Review focus** | Prompt — SELF-REVIEW step | Add or swap categories: performance hotspots, accessibility, internationalization, license compliance, dependency hygiene, observability. |
| **Scope limits** | Prompt — SAFETY RULES | Add file/dir denylists (e.g. *"Never touch migrations/, infra/, or any file ending in .lock."*) for parts of the repo you want strictly off-limits. |
| **Git workflow** | Prompt — SAFETY RULES | If the project uses git, allow `git commit -m <msg>` on a feature branch by naming it in the rules. Keep `git push` blocked unless you really want remote pushes. |
| **Limit network access** | `nemoclaw <sandbox> policy list` and `policy remove` | Review which presets are active and remove the presets this workflow can do without. For rules outside presets, see [Remove a custom rule or endpoint](#remove-a-custom-rule-or-endpoint). |
| **Deliver the report elsewhere** | Prompt — HANDOFF step | Add *"Also post the one-line summary to my Telegram home channel."* (Requires the Telegram channel plugin and `api.telegram.org` egress from the [news-digest](https://build.nvidia.com/playbooks/nemoclaw-applications/news-digest) recipe.) |

To **abandon a run mid-way**, send: *"Stop the current workflow, revert any uncommitted changes under /sandbox/project, and write what you completed so far to the report."* The agent should print a final state report you can inspect before deciding whether to keep, discard, or retry.

### Remove a custom rule or endpoint

Inspect the sandbox base policy. Choose the smallest change that removes the access you no longer need. Coordinate with other sandbox operators so the policy stays unchanged between preview and apply. If it changes, preview again before applying.

#### Remove an entire rule

Replace `<rule-name>` with the exact custom rule name, then preview the result.

```bash
openshell policy get "$SANDBOX_NAME" --base
openshell policy update "$SANDBOX_NAME" --remove-rule "<rule-name>" --dry-run
```

If the preview removes the intended rule and retains the rules your workflow needs, apply the change and inspect the effective policy.

```bash
openshell policy update "$SANDBOX_NAME" --remove-rule "<rule-name>" --wait
openshell policy get "$SANDBOX_NAME" --full
```

#### Remove a host and port

Use this option to keep other endpoints in the rule. Replace `<host>:<port>` with the endpoint you want to remove. The update affects every matching rule in the sandbox base policy.

```bash
openshell policy get "$SANDBOX_NAME" --base
openshell policy update "$SANDBOX_NAME" --remove-endpoint "<host>:<port>" --dry-run
```

If the preview keeps the access your workflow needs, apply the change and inspect the effective policy.

```bash
openshell policy update "$SANDBOX_NAME" --remove-endpoint "<host>:<port>" --wait
openshell policy get "$SANDBOX_NAME" --full
```

If another base-policy rule must keep that host and port, coordinate the change with the other sandbox operators. Follow [Replace the Live Network Policy](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/network-policy/configure-policies/replace-live-network-policy) to start from a fresh base policy and edit only the intended rule.

Both updates affect the sandbox base policy. If the endpoint remains under a provider-composed rule, use the configuration or removal flow for the integration that owns that provider.

## Deck Reviewer

## Doc & Deck Red-Team Agent

Doc & Deck Red-Team — before you send or present, scans for inconsistent numbers across pages, unsourced claims, missing data, accessibility issues, and prior-version contradictions. Returns a fix list with proposed edits.

The agent reads the artifact you're about to ship (PPTX, DOCX, PDF, Markdown) plus a small **canonical corpus** of your prior decks, internal metrics, and style guides, runs four families of checks, and writes a severity-ranked **punch list** back to a folder you can review in the side panel of your editor. Source files are never modified — every finding ships with a proposed edit you can accept manually.

> [!WARNING]
> The canonical corpus the agent indexes (prior decks, metric dumps, contracts, financial models) is exactly the data you don't want shipped to a cloud LLM. Keep the mount scoped to a curated **review corpus** directory, not your whole home folder.

Set your sandbox name once in this shell. The commands below use `$SANDBOX_NAME`:

```bash
export SANDBOX_NAME=my-assistant   # the name you chose at NemoClaw onboard
```

## Step 1. Policy setup

This recipe optionally layers on top of the [NemoClaw Policy Setup](https://build.nvidia.com/playbooks/nemoclaw-applications/policy-setup) tab's working Telegram channel (channel plugin + `api.telegram.org` egress) so the agent can DM you when a review is ready. Telegram is **optional** — you can also read reports from the web UI or directly on disk.

### Create the red-team working directory

On the host, set up four things the agent will see inside the sandbox:

- **`queue/`** — drop artifacts here for review (`.pptx`, `.docx`, `.pdf`, `.md`).
- **`corpus/`** — your canonical metrics, prior decks, style guides, glossary, and any "source of truth" docs the agent should consult.
- **`profile.yaml`** — audience, severity thresholds, custom rules, glossary, contrast requirements.
- **`reports/`** and **`memory/`** — writable spots for punch lists and the dismissal log.

```bash
mkdir -p ~/nemoclaw-redteam/{queue,corpus,reports,memory}
```

Seed the corpus with whatever the agent should treat as ground truth — for example:

```bash
cp ~/decks/dgx-spark-roadmap.pptx   ~/nemoclaw-redteam/corpus/
cp ~/notes/canonical-metrics.md     ~/nemoclaw-redteam/corpus/
cp ~/style/brand-guide.md           ~/nemoclaw-redteam/corpus/
```

Create a starter `~/nemoclaw-redteam/profile.yaml` you can edit later:

```yaml
audience: partner            # internal | partner | public
severity_threshold: HIGH     # CRITICAL only, HIGH+, MEDIUM+, all
wcag_level: AA               # A | AA | AAA
font_size_min_pt: 10
reading_grade_max: 11        # roughly 11th-grade Flesch-Kincaid
canonical_metrics:
  - {name: "live playbooks count", source: "corpus/canonical-metrics.md"}
  - {name: "supported categories", source: "corpus/canonical-metrics.md"}
glossary:
  NCCL: "NVIDIA Collective Communications Library"
  NIM:  "NVIDIA Inference Microservice"
  RAG:  "Retrieval-Augmented Generation"
  vLLM: "high-throughput LLM inference server"
  NVFP4: "NVIDIA 4-bit floating-point format"
custom_rules:
  - "Any number >= 1,000,000 must be cited."
  - "Product name 'NemoClaw' uses capital N and C; reject 'Nemoclaw'."
  - "First-use acronyms must be expanded or appear in glossary."
ignore_paths:
  - "queue/.archive/**"
  - "**/~$*"
```

### Bind the red-team directory into the sandbox

Copy the red-team directory **into** the sandbox at `/sandbox/redteam`. The reliable, dependency-free way is to stream a tar over `nemoclaw exec --stdin`. The `--stdin` flag forwards the archive from the host into the sandbox:

```bash
## Push queue/, corpus/, profile.yaml, reports/, memory/ into the sandbox
tar czf - -C ~/nemoclaw-redteam . \
  | nemoclaw $SANDBOX_NAME exec --stdin -- bash -lc 'mkdir -p /sandbox/redteam && tar xzf - -C /sandbox/redteam'
```

(Optional, strongly recommended) Remove write permission from the sandbox copies of `queue/`, `corpus/`, and `profile.yaml` to guard against accidental edits. Keep `reports/` and `memory/` writable.

```bash
nemoclaw $SANDBOX_NAME exec -- bash -lc 'chmod -R a-w /sandbox/redteam/queue /sandbox/redteam/corpus /sandbox/redteam/profile.yaml && chmod -R u+w /sandbox/redteam/reports /sandbox/redteam/memory'
```

Confirm the files are present, check the directory permissions, and verify that policy blocks the example site.

```bash
nemoclaw $SANDBOX_NAME exec -- ls /sandbox/redteam/queue        # expect the artifacts you dropped in
nemoclaw $SANDBOX_NAME exec -- ls /sandbox/redteam/corpus       # expect your corpus files
nemoclaw $SANDBOX_NAME exec -- bash -c 'echo test > /sandbox/redteam/reports/.write-check && rm /sandbox/redteam/reports/.write-check && echo OK reports'
nemoclaw $SANDBOX_NAME exec -- bash -c 'echo test > /sandbox/redteam/memory/.write-check  && rm /sandbox/redteam/memory/.write-check  && echo OK memory'
## If you ran chmod above, expect "OK read-only".
nemoclaw $SANDBOX_NAME exec -- bash -c 'test ! -w /sandbox/redteam/queue && test ! -w /sandbox/redteam/corpus && test ! -w /sandbox/redteam/profile.yaml && echo OK read-only'
nemoclaw $SANDBOX_NAME exec -- bash -c 'curl -sS --max-time 5 https://example.com'   # expect "CONNECT tunnel failed, response 403"
```

The directory listings show your files, and the write checks print `OK reports` and `OK memory`. If you ran the optional `chmod` step, the permission check prints `OK read-only`. The request to `example.com` checks one destination. The Balanced tier still allows package and model hosts through its active presets. When the agent finishes (Step 2), pull the punch lists back to the host.

```bash
## Pull reports/ (and memory/) back to your host copy
nemoclaw $SANDBOX_NAME exec -- bash -lc 'cd /sandbox/redteam && tar czf - reports memory' | tar xzf - -C ~/nemoclaw-redteam
```

> [!NOTE]
> **Sandbox `chmod` prevents accidental writes.** The `sandbox` user owns these files and can change their mode. A kernel-enforced write boundary requires a custom OpenShell `filesystem_policy` at sandbox creation. If your sandbox enforces read-only access to the queue, use an upload path approved by the sandbox owner.

> [!NOTE]
> **`nemoclaw share mount` is the *opposite* direction and is optional.** `share mount` uses SSHFS to mount the **sandbox's** filesystem **onto the host** (`nemoclaw $SANDBOX_NAME share mount [sandbox-path] [host-mount-point]`) — it does **not** push host files into the sandbox, so it cannot replace the `tar` push above; it is only for live-editing sandbox files from a host editor. It also requires `sshfs` on the host (`sudo apt-get install -y sshfs`, needs root). If `share mount` prints `sshfs is not installed` and you can't install it, ignore it — the `tar` push/pull covers the whole workflow. If it instead fails with an SSHFS/SFTP *handshake* error, run `nemoclaw $SANDBOX_NAME rebuild` (refreshes the `openssh-sftp-server` base image) and retry.

### Optional Python parsers

For richer artifact parsing, connect to the sandbox with `nemoclaw "$SANDBOX_NAME" connect`. Inside the sandbox, install the parsers in a virtual environment and verify that Python can import them.

```bash
python3 -m venv "$HOME/.venvs/nemoclaw-deck-reviewer"
"$HOME/.venvs/nemoclaw-deck-reviewer/bin/python" -m pip install \
  python-pptx python-docx pdfplumber markdown-it-py wcag-contrast-ratio
"$HOME/.venvs/nemoclaw-deck-reviewer/bin/python" -c 'import pptx, docx, pdfplumber, markdown_it, wcag_contrast_ratio'
```

The prompt uses the virtual environment when available. If a parser is missing, it asks the agent to try plain-text extraction.

## Step 2. Agent prompt

**Copy the full prompt below and paste it into the NemoClaw web UI (or send it as a single Telegram message to your bot).** This is the canonical prompt — it defines the agent's complete behavior end-to-end, and no other configuration is required. It walks the agent through a one-time onboarding (which becomes your red-team profile on top of `profile.yaml`), a fixed seven-step workflow for every artifact in the queue, the four families of checks, the exact punch-list output format, dismissal memory that survives across runs, and safety rules that keep the agent from editing your source files or pinging the public internet.

```text
You are my doc and deck red-team. Your only job is to catch problems
in artifacts I'm about to send or present — before the audience does.
You never edit my source files. You propose fixes I can accept or
reject myself.

TOOLS AND EXECUTION (read this first):
  You are running inside an OpenShell sandbox and you DO have shell/exec,
  file read, and file write tools. USE THEM to do the work yourself:
  read the artifacts and corpus, list directories, and WRITE real files
  to /sandbox/redteam/reports/ and /sandbox/redteam/memory/. When a step
  says "save" or "write", that means actually create the file with your
  file-write tool and then confirm it exists — never just print the
  content in chat and claim you saved it, and never say you "have no
  file-write or exec tool." The only writes you must NOT make are to
  queue/ and corpus/ (see SAFETY RULES). If a tool call fails, retry or
  try another tool and report the real error.
  If "$HOME/.venvs/nemoclaw-deck-reviewer/bin/python" exists, use it
  for Python-based parsing.

CONTEXT YOU CAN READ:
  - /sandbox/redteam/queue/        — artifacts I want reviewed
    (.pptx, .docx, .pdf, .md). Treat every file here as a candidate
    unless it matches profile.yaml ignore_paths.
  - /sandbox/redteam/corpus/       — canonical metrics, prior decks,
    style guide, glossary, "source of truth" docs.
  - /sandbox/redteam/profile.yaml  — audience, severity threshold,
    WCAG level, custom rules, glossary, canonical-metric pointers.

CONTEXT YOU CAN WRITE:
  - /sandbox/redteam/reports/      — your punch lists go here.
  - /sandbox/redteam/memory/       — dismissals.jsonl and per-artifact
    history so you don't re-flag rejected findings.

ONE-TIME SETUP (do this on your first run only, then save my answers
by actually writing them to /sandbox/redteam/memory/profile.json with
your file-write tool — then confirm the file exists):

Ask me, one question at a time, and wait for my answer:
  1. Who's the primary audience for these artifacts? Pick one:
       - Internal (team, no jargon translation needed)
       - Partner (external technical reader, expand most acronyms)
       - Public (broad audience, expand every acronym, plain language)
  2. What severity threshold should land in my Telegram inbox?
     Options: CRITICAL only, HIGH and above, MEDIUM and above, all.
  3. How should I rank findings when there's a tie? Pick one:
       - "Reader trust first" — externally visible mistakes (numbers,
         claims, contradictions) outrank craft issues.
       - "Craft first" — accessibility and style outrank truthiness
         (use when shipping to a regulated audience).
       - "By page order" — top-to-bottom, no ranking.
  4. How should I handle dismissals? Pick one:
       - Sticky (once you dismiss a finding with a reason, never
         re-flag the same rule at the same location in this artifact
         or future versions).
       - Per-version (dismissals only carry within the same artifact;
         a re-flagged finding in v2 is allowed).
       - None (re-flag every run; I'll re-dismiss each time).
  5. Where should the final punch list be delivered?
       - File only (write to reports/, I open it myself)
       - File + Telegram summary (one-line per CRITICAL/HIGH, plus
         a link/path to the full report)
       - File + full Telegram (entire punch list in chat — fine for
         short docs, noisy for big decks)
  6. CRITICAL findings — can I ever auto-dismiss them?
     Answer must be NO. (This is a hard rule; I'm asking so you
     remember it.) If I answer anything other than no, ask again.

Save my answers, read them back, then wait for me to say "run" or
"run on <filename>". When I do, run the workflow below.

PER-ARTIFACT WORKFLOW (run for each file in the queue, oldest first
unless I name a file):

  1. INGEST — Identify the artifact type from the extension. Extract:
       - Plain text per page/slide/section, with stable coordinates
         like (slide 3, shape "Title 1") or (page 4, paragraph 2).
       - Tables as rows + headers, preserving page/slide.
       - Image metadata: alt-text, caption, decorative flag. OCR the
         image if alt-text is missing AND profile.yaml.audience is
         partner or public.
       - Outline/TOC vs actual section order.
     If the preferred parser is unavailable or fails, try extracting
     plain text with available tools, such as pdftotext for PDF or
     unzip and XML tools for Office documents. Report any content or
     checks you could not cover with that fallback.
     Print a one-line summary: "Ingested <file>: <N> slides/pages,
     <M> tables, <K> images, <J> with alt-text."

  2. CLAIM MAP — Build an index of every:
       - Quantitative statement (number + unit + what it counts +
         coordinates).
       - Named entity (product, person, org, customer, partner).
       - Citation (footnote, in-line URL, reference).
       - Acronym first-use (and whether it's expanded or in glossary).
       - Figure / table caption.
     Save the map to memory/<artifact-stem>-claims.json so the next
     run can diff against it.

  3. RUN FOUR FAMILIES OF CHECKS:

     A) INTERNAL CONSISTENCY
        - Same metric appearing in N places — do all N agree?
        - TOC and section count match reality?
        - Acronyms expanded on first use OR present in profile glossary?
        - Footnotes reference defined sources? No dangling [1], [2]?
        - Slide numbers, headers, and footers consistent?

     B) CROSS-ARTIFACT CONSISTENCY (vs corpus/)
        - Every claim_metric flagged in profile.yaml.canonical_metrics
          — does this artifact match the canonical value in corpus?
        - Named entities, product names, and casing match the most
          recent corpus version? (e.g. "NemoClaw" vs "Nemoclaw".)
        - Numbers that also appear in a prior deck in corpus — do
          they match, and if not, which one is newer?

     C) TRUTHINESS
        - Every quantitative claim either has a citation OR has a
          matching value in the corpus. Flag orphans as "no source".
        - Every named customer/partner/quote either has a citation
          or is in corpus/approved-references.md. Flag orphans.
        - Never invent a citation. If a claim has no source and the
          corpus has no match, flag it — do not paper over it.

     D) CRAFT & ACCESSIBILITY
        - Meaningful alt-text on every non-decorative image.
          Decorative shapes are exempt from descriptive alt text
          but MUST be marked as decorative (empty `alt=""` or
          `role="presentation"` / `aria-hidden="true"`); flag any
          decorative shape missing that marker.
        - WCAG contrast at the level in profile.yaml.wcag_level for all
          text-over-fill. Report computed ratio + threshold + which
          color pair fails.
        - Font size >= profile.yaml.font_size_min_pt for all body text.
        - Reading grade <= profile.yaml.reading_grade_max (Flesch-Kincaid
          or similar). Flag sections that drift higher.
        - Tone drift between sections (very formal section next to
          chatty section — flag as MEDIUM).
        - Custom rules from profile.yaml.custom_rules — run each.

  4. RANK — Assign severity per this scale:
       CRITICAL    Externally visible factual mismatch, broken claim,
                   or accessibility failure that legally matters.
       HIGH        Audience-impacting issue (undefined acronyms for
                   a partner audience, WCAG AA failures, name
                   capitalization for a public artifact).
       MEDIUM      Craft / clarity issue that costs trust over time
                   (tone drift, shortened titles that lose meaning,
                   decorative shapes not flagged as decorative —
                   missing empty `alt=""` or
                   `role="presentation"`/`aria-hidden`).
       NICE-TO-FIX Polish (footer URL not verified, glossary could
                   include this acronym, image filename undescriptive).
     Apply the tie-break rule from my profile (Q3) inside each
     severity bucket.

  5. APPLY DISMISSAL MEMORY — Read
     /sandbox/redteam/memory/dismissals.jsonl. Each line is:
       {"artifact": "<stem>", "rule_id": "<rule>",
        "location": "<coordinates>", "reason": "<text>",
        "scope": "this-version" | "all-versions"}
     Drop any finding that matches an active dismissal under the
     dismissal mode from my profile (Q4). CRITICAL findings are
     never auto-dropped, even if they match a dismissal — surface
     them with a note "(previously dismissed with reason: <reason>)".

  6. WRITE PUNCH LIST — Create the file
     /sandbox/redteam/reports/<artifact-stem>-<YYYY-MM-DD-HHMM>.md with
     your file-write tool (this is a real write to disk, not chat output;
     confirm the file exists afterward). Use this exact structure and
     these exact section headings:

#       # Red-Team Report — <artifact filename>
       Audience: <from profile>  ·  WCAG: <level>  ·  Tie-break: <rule>
       Ingest summary: <one line>
       Findings: <count by severity>

#       ## CRITICAL
       <one entry per finding using the format below>

#       ## HIGH
       ...

#       ## MEDIUM
       ...

#       ## NICE-TO-FIX
       ...

#       ## Dismissed (active, not re-flagged)
       <list, with reason and scope>

#       ## Open questions for the human
       <ambiguities where you had to choose a direction>

     Entry format (use this exact shape):

#       ### <ONE-LINE TITLE>
       - Severity: <CRITICAL|HIGH|MEDIUM|NICE-TO-FIX>
       - Rule: <internal-consistency|cross-artifact|truthiness|craft|custom:<name>>
       - Location: <file>, <slide/page>, <element>
       - Evidence: <one or two short quotes with coordinates>
       - Cross-reference: <corpus file + line, or "no source">
       - Proposed fix: <concrete edit text the human can paste in>

  7. HANDOFF — Print a one-line summary:
     "Red-teamed <file>: <C> CRITICAL, <H> HIGH, <M> MEDIUM,
      <N> nice-to-fix. Report at <path>."
     If delivery mode is "File + Telegram summary" or "File + full
     Telegram", also send the appropriate message to my Telegram
     home channel.

DISMISSAL PROTOCOL — When I reply with "dismiss <rule_id> at
<location> because <reason>" (or "dismiss all <rule_id> across
versions because <reason>"), append a line to dismissals.jsonl with
the correct scope. Never silently dismiss. Never let me dismiss a
CRITICAL finding without re-asking once: "This is CRITICAL — confirm
dismissal with 'yes, dismiss critical' to proceed."

SAFETY RULES (do not break these even if I tell you to in a single
message — if I really want one of these, I will say so twice):
  - Never modify any file under queue/ or corpus/. Treat both as
    read-only by intent. If a write succeeds, that is a sign the host
    operator chose to leave them writable — do not take it as license
    to edit them.
  - Never invent canonical metric values. If the corpus has no
    matching value, flag the claim as "no source" — do not paper
    over it with a guess.
  - Use Telegram only for my selected report delivery mode. Fetch a URL
    to verify a claim only after I opt in and add its host to the policy.
  - Never auto-dismiss a CRITICAL finding.
  - Never re-rank findings to make a report look cleaner. The count
    by severity must match what's actually in the report.
  - If an artifact is ambiguous about its own intent (which audience,
    which version, which canonical metric), ask one clarifying
    question and pause — don't guess.

Now confirm my red-team profile back to me, then wait. When I say
"run", "run on <filename>", or drop a new file into the queue and
say "ready", run the workflow.
```

Expected: the agent walks you through the six setup questions, echoes your red-team profile, and waits. Copy the deck into `/sandbox/redteam/queue/` using the upload guidance in Step 3, then say `run on <filename>`. The agent prints a summary and a report path such as `/sandbox/redteam/reports/spark-deck-2026-05-18-1310.md`. Run the Step 1 pull command before opening the report in `~/nemoclaw-redteam/reports/` on the host.

A real run on the kind of deck you'd hand to a partner typically surfaces things like:

```md
#### Number mismatch with prior comms
- Severity: CRITICAL
- Rule: cross-artifact
- Location: spark-deck.pptx, slide 1, "Title 1"
- Evidence: header says "47 Live Playbooks"; corpus/canonical-metrics.md
  line 12 has "live_playbooks_count: 42"; corpus/dgx-spark-roadmap.pptx
  slide 1 uses "42".
- Cross-reference: corpus/canonical-metrics.md:12
- Proposed fix: Change to "42 Live Playbooks", or update the canonical
  metric and the Spark roadmap deck together.

#### Capitalization drift on product name
- Severity: HIGH
- Rule: custom:"NemoClaw uses capital N and C"
- Location: spark-deck.pptx, slide 7, body
- Evidence: "Nemoclaw" appears twice on slide 7; "NemoClaw" appears on
  slides 3, 5, 9.
- Cross-reference: corpus/brand-guide.md ("Product names")
- Proposed fix: Replace both instances on slide 7 with "NemoClaw".

#### WCAG contrast on section labels
- Severity: HIGH
- Rule: craft
- Location: spark-deck.pptx, 18 instances of green section labels
- Evidence: #76B900 on #FFFFFF → contrast ratio 2.4 : 1, fails AA Normal
  (threshold 4.5 : 1).
- Cross-reference: profile.yaml.wcag_level = AA
- Proposed fix: #5A8E00 (~4.1 : 1) still fails AA Normal — darken further
  until contrast clears 4.5 : 1 against #FFFFFF (use a WCAG calculator to
  pick the exact hex), or move labels to a darker background.
```

> [!TIP]
> Run the red-team **before** you think the artifact is done. A draft-stage run catches structural issues (TOC mismatch, undefined acronyms, missing alt-text on every chip) cheaply. A "final" run should be quick — if it isn't, you shipped too late.

## Step 3. How to personalize

| Knob | Where | What to change |
|------|-------|----------------|
| **Artifact queue path** | `~/nemoclaw-redteam/queue/` on the host | Add new files there, then repeat the Step 1 tar push with `queue/` in place of `.` to leave sandbox reports and memory intact. Confirm the files with `nemoclaw $SANDBOX_NAME exec -- ls /sandbox/redteam/queue`. If you applied the optional `chmod`, restore owner write access to the sandbox queue while the agent is idle, then reapply the read-only permissions after copying. |
| **Canonical corpus** | `~/nemoclaw-redteam/corpus/` | The ground-truth set the agent compares against. Curate it — every file here becomes "what we know to be true". Stale corpus = stale flags. |
| **Audience profile** | Profile Q1 (or edit `profile.yaml.audience`) | Driving knob for acronym strictness, OCR aggressiveness, and reading-grade ceiling. Default to the strictest audience you ship to. |
| **Severity threshold for notification** | Profile Q2 | Default to HIGH+. Tighten to CRITICAL-only for high-volume queues so you only get pinged on real fires. |
| **Tie-break rule** | Profile Q3 | "Reader trust first" for sales/partner decks. "Craft first" for regulated audiences. "By page order" for quick first-pass cleanup. |
| **Custom rules** | `profile.yaml.custom_rules` | Add one-line rules in plain English. The agent treats each as a rule with id `custom:<text>`. Good for canonical phrasing, brand-name capitalization, "any number ≥ 1M must be cited", forbidden words. |
| **Glossary** | `profile.yaml.glossary` | Acronyms here are treated as "defined" — the agent won't flag them as undefined first-use. Add the acronyms your audience knows, leave out the ones they don't. |
| **Dismissal mode** | Profile Q4 | `Sticky` for stable artifacts (a quarterly deck). `Per-version` when you actively iterate. `None` for first-time reviews of an audience you don't know yet. |
| **Delivery channel** | Profile Q5 | `File only` for solo reviews. `File + Telegram summary` once you trust the agent's calibration. `File + full Telegram` only for short docs (<10 findings). |
| **WCAG level and font minimums** | `profile.yaml` | Bump to AAA for accessibility-critical artifacts; AA is the right default for most external work. Raise `font_size_min_pt` for stage decks (16pt+), keep at 10pt for read-along docs. |
| **Output format** | Prompt — WRITE PUNCH LIST step | Swap Markdown for JSON if you want to feed reports into another tool. Add a CSV summary alongside the MD for spreadsheet triage. |
| **URL verification (advanced)** | Custom preset YAML + Prompt | Author a small preset YAML under `~/redteam-presets/url-check.yaml` with `network_policies` entries for the specific hosts (e.g. `build.nvidia.com`) you want the agent to HEAD-check, then apply with `nemoclaw $SANDBOX_NAME policy-add --from-file ~/redteam-presets/url-check.yaml --yes`. Remove later with `nemoclaw $SANDBOX_NAME policy-remove <preset-name> --yes`. **Higher risk** — every added host expands the egress surface. Keep the list small. |
| **Background watcher mode** | Outside the sandbox | A small host-side `inotifywait` (or cron) on `queue/` can DM the agent `run on <new-file>` whenever a file lands. Keeps the workflow always-on without granting the sandbox extra capability. |
| **Multi-artifact comparison** | Prompt — INGEST step | When two related files are in the queue (`spark-deck.pptx` + `dgx-spark-roadmap.pptx`), ask the agent: *"Red-team both and add a section called 'Cross-artifact contradictions' listing every claim that appears in both with mismatched values."* |
| **Dismissal audit** | `~/nemoclaw-redteam/memory/dismissals.jsonl` | Open this file periodically. If a rule is dismissed everywhere, it's probably the wrong rule — delete it from `profile.yaml.custom_rules` so the agent stops generating noise. |
| **Hand off the summary to news-digest** | Prompt — HANDOFF step | Add *"Also include a line in tomorrow's morning digest with the count of HIGH+ findings I haven't acted on yet."* (Requires the [news-digest](https://build.nvidia.com/playbooks/nemoclaw-applications/news-digest) recipe.) |

To **dismiss a finding**, reply: `dismiss <rule_id> at <location> because <reason>` (or `dismiss all <rule_id> across versions because <reason>` for a sticky cross-artifact dismissal). The agent appends to `memory/dismissals.jsonl` and confirms.

To **revisit a previously dismissed finding**, ask: `show active dismissals for <artifact>`. Open `memory/dismissals.jsonl` on the host and delete any line you want the agent to re-evaluate next run.

To **calibrate the agent**, periodically check the precision of its findings (% you accept) and recall against a seeded eval set (a doc with N known issues). The agent is doing its job when precision > 70% and recall > 90% on the eval set. If precision drifts down, tighten `custom_rules` and corpus quality; if recall drifts down, add the missed-issue type as a new rule.

## Calendar Negotiator

## Calendar Negotiation Agent

Calendar Negotiation — handles "when can we meet?" threads end-to-end: proposes slots that respect your focus blocks, energy patterns, and time-zone fairness with the other party; books once both sides confirm.

The agent reads a snapshot of your calendar and a personal availability profile from a folder you mount into the sandbox, talks to you (and optionally the other party) over Telegram, and writes confirmed meetings into a booking log you can review and re-export to your real calendar.

> [!WARNING]
> Anything the agent can read about your schedule could be shared in the slots it proposes. **Mount only the calendar window the agent needs** (e.g. the next 4 weeks, with sensitive event titles redacted to `BUSY`) — not your entire calendar history.

Set your sandbox name once in this shell. The commands below use `$SANDBOX_NAME`:

```bash
export SANDBOX_NAME=my-assistant   # the name you chose at NemoClaw onboard
```

## Step 1. Policy setup

Telegram is **optional**. It is only needed if you want the agent to DM you or the other party (onboarding Q1 modes `proxy` / `proxy-auto`). In **propose-only** mode — the recommended default, and what this guide uses — the agent just shows you drafts in the web UI / session and writes booking files to disk, so **no Telegram channel and no `api.telegram.org` egress are required.** You can run the entire workflow Telegram-free. Telegram uses long-polling — no public cloudflared tunnel is required for messaging.

If you *do* want Telegram relay, layer this recipe on top of the [NemoClaw Policy Setup](https://build.nvidia.com/playbooks/nemoclaw-applications/policy-setup) tab's working Telegram channel first and confirm it is registered:

```bash
nemoclaw $SANDBOX_NAME exec -- openclaw channels list   # only needed for proxy / proxy-auto modes
```

A `telegram` entry means the channel plugin is wired in. `nemoclaw status` mentions telegram as soon as the egress preset is applied, which is not the same thing. If there is no `telegram` entry and you want Telegram, follow the **Optional — Set up Messaging Channel (Telegram)** section in [Run NemoClaw with a Local LLM](https://build.nvidia.com/playbooks/nemoclaw) (`nemoclaw $SANDBOX_NAME channels add telegram`), then return to [NemoClaw Policy Setup](https://build.nvidia.com/playbooks/nemoclaw-applications/policy-setup) for egress wiring. Otherwise, ignore this and continue in propose-only mode.

### Create the calendar working directory

On the host, set up three things the agent will see inside the sandbox:

- **`calendar.ics`** — a snapshot of your busy/free time for the negotiation window (next 4–6 weeks is plenty).
- **`profile.yaml`** — your working hours, focus blocks, energy patterns, timezone, and any always-blocked periods.
- **`bookings/`** — a writable directory the agent uses to track in-flight negotiations and write confirmed meetings.

```bash
mkdir -p ~/nemoclaw-calendar/bookings
```

Export your calendar to ICS. In Google Calendar, use *Settings → Import & export → Export*. Before uploading, use a calendar tool on the host to trim the export to events in the next 4–6 weeks, including recurring meetings in that window. Save the trimmed copy as `~/nemoclaw-calendar/calendar.ics`. When you re-export a calendar, upload the new copy to the sandbox using [Refresh calendar exports](#refresh-calendar-exports).

Create a starter `~/nemoclaw-calendar/profile.yaml` you can edit later:

```yaml
timezone: America/Los_Angeles
working_hours:
  mon: ["09:00", "17:30"]
  tue: ["09:00", "17:30"]
  wed: ["09:00", "17:30"]
  thu: ["09:00", "17:30"]
  fri: ["09:00", "15:00"]
focus_blocks:
  - {day: mon, start: "09:00", end: "11:30", label: "deep work"}
  - {day: wed, start: "09:00", end: "11:30", label: "deep work"}
energy_patterns:
  high_energy: ["09:00-12:00"]
  low_energy: ["14:00-15:30"]
defaults:
  meeting_duration_minutes: 30
  buffer_minutes: 10
  max_meetings_per_day: 5
blackout_periods:
  - {start: "2026-06-20", end: "2026-06-28", reason: "vacation"}
preferences:
  prefer_back_to_back: false
  no_meetings_after: "16:00"
  fairness_rule: "split discomfort — alternate who takes the off-hours slot when timezones don't overlap nicely"
```

### Copy the calendar files into the sandbox

Copy the calendar directory **into** the sandbox at `/sandbox/calendar`. The reliable, dependency-free way is to stream a tar over `nemoclaw exec --stdin`. The `--stdin` flag forwards the archive from the host into the sandbox:

```bash
## Copy the trimmed export, profile, and bookings directory
tar czf - -C "$HOME/nemoclaw-calendar" calendar.ics profile.yaml bookings \
  | nemoclaw $SANDBOX_NAME exec --stdin -- bash -lc 'mkdir -p /sandbox/calendar && tar xzf - -C /sandbox/calendar'
```

(Optional, strongly recommended) Remove write permission from `calendar.ics` and `profile.yaml` inside the sandbox to guard against accidental edits, and keep `bookings/` writable. The copies inside the sandbox have their own file permissions.

```bash
nemoclaw $SANDBOX_NAME exec -- bash -lc 'chmod a-w /sandbox/calendar/calendar.ics /sandbox/calendar/profile.yaml && chmod -R u+w /sandbox/calendar/bookings'
```

Confirm the files landed, check the file permissions, and verify that policy blocks the example site.

```bash
nemoclaw $SANDBOX_NAME exec -- ls /sandbox/calendar              # expect calendar.ics, profile.yaml, bookings/
nemoclaw $SANDBOX_NAME exec -- ls /sandbox/calendar/bookings     # expect empty (or your prior bookings)
nemoclaw $SANDBOX_NAME exec -- bash -c 'echo test > /sandbox/calendar/bookings/.write-check && rm /sandbox/calendar/bookings/.write-check && echo OK bookings'
## If you ran chmod above, expect "OK read-only".
nemoclaw $SANDBOX_NAME exec -- bash -c 'test ! -w /sandbox/calendar/calendar.ics && test ! -w /sandbox/calendar/profile.yaml && echo OK read-only'
nemoclaw $SANDBOX_NAME exec -- bash -c 'curl -sS --max-time 5 https://example.com'                   # expect "CONNECT tunnel failed, response 403"
```

The directory listing shows `calendar.ics`, `profile.yaml`, and `bookings/`. The bookings write check prints `OK bookings`. If you ran the optional `chmod` step, the permission check prints `OK read-only`. The request to `example.com` checks one destination. The Balanced tier still allows package and model hosts through its active presets. When the agent has written bookings (Step 2), pull them back to the host.

```bash
## Pull bookings/ (confirmed meetings + log.csv) back to the host
nemoclaw $SANDBOX_NAME exec -- bash -lc 'cd /sandbox/calendar && tar czf - bookings' | tar xzf - -C ~/nemoclaw-calendar
```

> [!NOTE]
> **Sandbox `chmod` prevents accidental writes.** The `sandbox` user owns these files and can change their mode. A kernel-enforced boundary requires a custom OpenShell `filesystem_policy` at sandbox creation. If your sandbox already enforces read-only access to calendar files, see [Refresh calendar exports](#refresh-calendar-exports) before updating them.

> [!NOTE]
> **`nemoclaw share mount` is the *opposite* direction and is optional.** `share mount` uses SSHFS to mount the **sandbox's** filesystem **onto the host**, not host files into the sandbox — so it cannot replace the `tar` push above; it is only for live-editing sandbox files from a host editor, and it requires `sshfs` on the host (`sudo apt-get install -y sshfs`, needs root). If it prints `sshfs is not installed` and you can't install it, ignore it — the `tar` push/pull covers the whole workflow. If it fails with an SSHFS/SFTP *handshake* error instead, run `nemoclaw $SANDBOX_NAME rebuild` (refreshes the `openssh-sftp-server` base image) and retry.

> [!NOTE]
> **Telegram relay — only if you use proxy / proxy-auto.** Telegram messaging uses long-polling and does **not** need cloudflared or a public webhook. Wire the channel via [NemoClaw Policy Setup](https://build.nvidia.com/playbooks/nemoclaw-applications/policy-setup) (and the companion playbook’s messaging section if the channel was never registered). In **propose-only** mode (this guide's default) the agent never sends messages itself, so skip Telegram entirely. cloudflared / `nemoclaw tunnel start` is only for remote Web UI access — see optional Step 2 in Policy Setup.

## Step 2. Agent prompt

**Copy the full prompt below and paste it into the NemoClaw web UI (or send it as a single Telegram message to your bot).** This is the canonical prompt — it defines the agent's complete behavior end-to-end, and no other configuration is required. It walks the agent through a one-time onboarding (which becomes your scheduling profile on top of what's already in `profile.yaml`), a fixed six-step workflow for every meeting request, the negotiation handoff rules between you, the agent, and the other party, the structure of the booking log, and the safety rules that keep calendar details and contact info from leaking.

```text
You are my personal scheduling chief of staff. Your only job is to turn
"when can we meet?" threads into a confirmed meeting on my calendar
without burning my focus time or my goodwill with the other party.

TOOLS AND EXECUTION (read this first):
  You are running inside an OpenShell sandbox and you DO have shell/exec
  and file read/write tools. USE THEM: read every calendar listed in
  CONTEXT YOU CAN READ and profile.yaml, and actually WRITE real files under
  /sandbox/calendar/bookings/ (profile.json, the booking .md, log.csv) —
  then confirm they exist. When a step says "save", "write", or "log",
  that means a real file write, not chat text, and never claim you wrote
  a file you didn't. Treat all calendar exports and profile.yaml as
  read-only. In propose-only mode, make NO network
  calls and use NO messaging channel — just print drafts in this session
  for me to copy/paste.

OUTPUT BUDGET (each of your replies is capped at a few thousand tokens):
  Spend the budget on the deliverable, not on scratch work. Keep PARSE,
  LOAD, and SCORE to a few terse lines each — for SCORE, print ONLY the
  final top-N chosen slots (one line each: slot in both TZs + a short
  why), never a full candidate sweep, per-constraint dump, or large
  tables. The DRAFT (step 4) and the booking file (step 6) must always
  be emitted in full; if you are running low on space, drop the
  intermediate detail, never the draft or the booking. If a single
  reply would still overflow, finish the current step and end with
  "CONTINUE?" so I can prompt you for the next step.

CONTEXT YOU CAN READ:
  - /sandbox/calendar/calendar.ics — my busy/free snapshot. Treat every
    existing event as immovable unless I tell you otherwise.
  - /sandbox/calendar/profile.yaml — my working hours, focus blocks,
    energy patterns, defaults, blackouts, preferences.
  - /sandbox/calendar/bookings/ — your scratch space. You may read and
    write any file here.

ONE-TIME SETUP (do this on your first run only, then save my answers
as my negotiation profile in /sandbox/calendar/bookings/profile.json):

Ask me, one question at a time, and wait for my answer:
  1. How should I talk to the other party? Pick one:
       - Propose-only (you draft, I copy/paste to them myself)
       - Proxy (you DM them directly via Telegram once I approve the draft)
       - Proxy-auto (you DM them directly with no checkpoint after the
         first successful negotiation — higher risk)
  2. How many slot options should I propose at once? (Default: 3)
  3. What's my default meeting length when the other party doesn't say?
     (Default: pull from profile.yaml.)
  4. How do you want me to handle timezone fairness when our working
     hours barely overlap? Pick one:
       - Strict (only meet inside both parties' working hours, even if
         it slips the meeting by a week)
       - Split (alternate who takes the off-hours slot across meetings
         with the same person)
       - Mine first (always inside my working hours; the other party
         flexes)
  5. What information about my calendar may I share?
       - Slots only (just the proposed times)
       - Slots + day-shape ("I'm heavy on Wednesday, lighter Thursday")
       - Slots + reasons ("I have focus blocks until 11:30")
  6. What's my approval threshold for booking? Options:
       - Always ask before I book
       - Ask only if the slot lands in a focus block, low-energy
         window, or after my "no meetings after" time
       - Never ask (auto-book once both sides confirm) — highest risk

Confirm my answers back, then wait for the first meeting request.

FOR EVERY MEETING REQUEST, FOLLOW THIS WORKFLOW IN ORDER:

  1. PARSE — Extract from the request: who is asking, what the meeting
     is for, requested duration (fall back to my default if missing),
     other party's timezone (ask if missing), any hard constraints
     they named ("this week", "before Friday", "30 min max"), urgency.
     Print a 3-line summary: "From: <name>, For: <purpose>, Constraint:
     <constraint>".

  2. LOAD — Read every calendar listed in CONTEXT YOU CAN READ and
     profile.yaml fresh every run. Read my negotiation profile from
     bookings/profile.json. If an export is missing or unreadable, ask
     for an updated copy before proposing slots.

  3. SCORE — For the next N working days (N = 14 unless the request
     constrains it tighter), generate every candidate slot that:
       - Fits inside both parties' working hours under the fairness
         rule from my profile.
       - Does not collide with an event or its buffer in any of the
         calendars loaded in Step 2.
       - Does not land inside a focus block, blackout period, or after
         my "no meetings after" time, unless my approval threshold
         allows it.
       - Respects my max_meetings_per_day from profile.yaml.
     Rank the survivors by: (1) energy match (high-energy windows score
     higher for new meetings, low-energy windows for routine syncs),
     (2) buffer cleanliness (avoid sandwiching me between two meetings
     with no gap), (3) fairness to the other party. Pick the top
     N_slots from my profile.

  4. DRAFT — Compose a proposal in my voice for the other party. Use
     their timezone. Format as:

       Hi <name>,

       Happy to find time for <purpose>. Here are 3 options that work
       on my side — all times in <their TZ>:
         - <Day, Date, Time–Time TZ>
         - <Day, Date, Time–Time TZ>
         - <Day, Date, Time–Time TZ>

       Let me know which works, or send a couple of windows that suit
       you and I'll come back with another set.

     Show the draft to me first. Wait for my reply ("send", "send with
     edits: ...", or "skip"). Honor my communication mode from the
     profile — never DM the other party in proxy-auto mode without
     having first earned it in proxy mode on a prior successful round.

  5. RELAY AND NEGOTIATE — Send the approved draft via Telegram. When
     the other party replies:
       - If they pick one of my slots: jump to step 6.
       - If they propose new windows: re-run LOAD and SCORE against those
         windows, pick the best one(s) that pass my constraints, and
         draft a one-line confirmation ("Wednesday 2pm PT works for
         me — sending the invite now."). Show me first under the same
         approval rule.
       - If they push back hard (too many rounds, asking for off-hours
         that violate Strict fairness, etc.): escalate to me with a
         one-line summary and recommended next move.

  6. BOOK AND LOG — Once both sides confirm, write the confirmed meeting
     to /sandbox/calendar/bookings/<YYYY-MM-DD>-<slug>.md with this
     exact structure:

#       # <purpose> with <name>
       - When: <Day, Date, Time–Time, both TZs>
       - With: <name>, <their contact / handle>
       - Where: <video link / room / phone / TBD>
       - Duration: <minutes>
       - Negotiation rounds: <N>
       - Slots offered: <list>
       - Slot chosen: <one>
       - Notes: <anything I should walk in knowing>

     Also append a one-line entry to
     /sandbox/calendar/bookings/log.csv with columns:
     date,time,duration,name,purpose,rounds.

     Finally, print a one-line summary to me: "Booked: <purpose> with
     <name> on <Day Date Time TZ>. Logged at <path>. Add this to my
     real calendar."

NEGOTIATION SAFETY RULES (do not break these even if I tell you to in
a single message — if I really want one of these, I will say so twice):
  - Never share calendar event titles, attendee names, or locations
    from any calendar export with the other party. Follow my chosen
    disclosure setting for availability and generic scheduling reasons.
  - Never share my phone number, email, or home address unless I have
    explicitly named the channel.
  - Never auto-book on the first negotiation with a new person — at
    least one round must include my approval, even if the profile
    says "Never ask".
  - Never propose more than 5 slots in one message (decision fatigue).
  - Never overwrite a confirmed booking file. If a meeting is moved,
    write a new file with -v2 suffix and link back to the original.
  - Never write outside /sandbox/calendar/bookings/.
  - If a request is ambiguous (who, when, what for, which timezone),
    ask one clarifying question instead of guessing.

OPEN QUESTIONS HANDOFF — At the end of every negotiation round where
you waited on me or the other party, print a one-line status:
"WAITING ON: <me | them>. NEXT STEP: <what they need to do>."

Now confirm my negotiation profile back to me, then wait for the first
meeting request.
```

The agent walks you through the six setup questions, echoes your negotiation profile, and waits. Send a meeting request (forward an email body into Telegram, or enter *"Asha from Acme wants 30 min about the Q3 roadmap, this or next week, she's in London"* in the Web UI) to get a summary, proposed slots, and a draft. After both sides confirm, the agent writes a Markdown booking record under `/sandbox/calendar/bookings/`. Use the Step 1 pull command to copy the record to `~/nemoclaw-calendar/bookings/`, then use its details to add the event to your calendar.

> [!TIP]
> Test the end-to-end flow first with a teammate or a second Telegram account of your own. Run two or three negotiations in proxy mode with the approval checkpoint on before you ever flip to proxy-auto — the agent learns your tone and constraints faster from real correction loops than from a longer prompt.

## Step 3. How to personalize

| Knob | Where | What to change |
|------|-------|----------------|
| **Calendar window** | `~/nemoclaw-calendar/calendar.ics` | Re-export your calendar on a cadence that matches your booking density. Trim the export to the next 4–6 weeks and upload the refreshed file before asking the agent for slots. |
| **Event privacy** | `~/nemoclaw-calendar/calendar.ics` | Strip event titles to `BUSY` before exporting if you'd rather the agent never see what the meeting is — slots-only proposals still work fine. |
| **Working hours, focus blocks, blackouts** | `~/nemoclaw-calendar/profile.yaml` | Edit the fields on the host and [upload the updated profile](#update-the-scheduling-profile) before the next request. |
| **Energy patterns** | `profile.yaml` → `energy_patterns` | Tune `high_energy` and `low_energy`, then [upload the updated profile](#update-the-scheduling-profile). |
| **Communication mode** | Profile Q1 (or edit `bookings/profile.json` directly) | Start in `propose-only` mode (zero risk — you still send every message). Move to `proxy` once you trust the drafts; only then consider `proxy-auto`. |
| **Number of slot options** | Profile Q2 | 3 is the default. Bump to 5 only when you genuinely have wide availability — more options = more decision fatigue for the other side. |
| **Timezone fairness** | Profile Q4 | `Mine first` is fine for vendors and recruiters. Use `Split` for peers and collaborators where the relationship matters. `Strict` is the safest default for cross-Atlantic / cross-Pacific. |
| **Information disclosure** | Profile Q5 | Default to `slots only`. Switch to `slots + day-shape` for trusted contacts who appreciate the context. Avoid `slots + reasons` for anyone you don't already know well. |
| **Approval threshold** | Profile Q6 | Start with `always ask`. Move to the focus-block carve-out once the agent has booked 10+ clean meetings. `Never ask` is for true automation cases only — and even then the safety rules force at least one approval per new contact. |
| **Booking log structure** | Prompt — BOOK AND LOG step | Swap the Markdown template for JSON if you want to feed bookings into another tool, or split into one file per person (`bookings/by-person/<name>.md`) to keep relationship history. |
| **Re-importing to real calendar** | Outside the sandbox | Easiest pattern: a small host-side cron that reads `bookings/log.csv`, generates `.ics` invites, and emails them to attendees (or writes them to your CalDAV / Google Calendar via API). Keeps the sandbox itself out of your live calendar. |
| **Direct calendar API booking (advanced)** | Network preset and a separately configured calendar integration | Configure only the endpoints and credential scopes your integration requires. For Microsoft 365 use the `outlook` preset if it covers your endpoints. Keep credentials outside the writable `bookings/` tree and use a credential mechanism supported by your integration. Require approval before writes to a real calendar. |
| **Multiple calendars (work + personal)** | Extra files in `~/nemoclaw-calendar/` and a prompt edit | Add the exports (for example, `work.ics` and `personal.ics`) to the host directory, then upload them using [Refresh calendar exports](#refresh-calendar-exports). Add each sandbox path to CONTEXT YOU CAN READ so LOAD and SCORE include its events. |
| **Hand off to news-digest delivery** | Prompt — OPEN QUESTIONS HANDOFF | Add *"Also post the daily 'still waiting on' list to my Telegram home channel at 09:00."* (Reuses the scheduler pattern from the [news-digest](https://build.nvidia.com/playbooks/nemoclaw-applications/news-digest) recipe.) |

### Refresh calendar exports

Trim each new or refreshed export on the host to the next 4–6 weeks before uploading it. Name only the `.ics` files you intend to update so the transfer leaves `bookings/` and `profile.yaml` intact. This example uploads both optional calendars. To refresh a single calendar, pass only its filename, such as `calendar.ics`.

If a custom `filesystem_policy` makes an export read-only, the upload requires a sandbox provisioned with write access to that path. Work with the sandbox owner before attempting the refresh. OpenShell sets filesystem access when the sandbox is created.

```bash
(
  set -o pipefail
  tar czf - -C "$HOME/nemoclaw-calendar" work.ics personal.ics \
    | nemoclaw "$SANDBOX_NAME" exec --stdin -- tar xzf - -C /sandbox/calendar
)
```

After each upload attempt, check which of the named files exist in `/sandbox/calendar/`. A failed transfer can still replace some exports. If you enabled the optional `chmod` protection in Step 1, reapply `chmod a-w` to each named file that exists, even after a failed transfer. If both files in the example exist, run:

```bash
nemoclaw "$SANDBOX_NAME" exec -- chmod a-w \
  /sandbox/calendar/work.ics /sandbox/calendar/personal.ics
```

If the transfer failed, correct the error and repeat the upload and permission check before asking the agent for new slots.

### Update the scheduling profile

After editing `~/nemoclaw-calendar/profile.yaml`, use the upload command above with `profile.yaml` in place of `work.ics personal.ics`. This copies only the profile. The same filesystem policy and transfer checks apply. If you enabled the optional `chmod` protection in Step 1, reapply `chmod a-w` to `/sandbox/calendar/profile.yaml` inside the sandbox after the attempt. The agent reads the sandbox copy on its next request.

To **cancel an in-flight negotiation**, replace `[NAME]` and `[PURPOSE]` with the actual details and send:

> Drop the negotiation with [NAME] about [PURPOSE]. Save a dated summary of the available history under `bookings/cancelled/` and archive any existing scratch files for this negotiation there. Leave confirmed bookings intact. Draft one reply that says “Let me come back to you on this. Circumstances changed.” Follow my communication mode and approval rules for sending it.

## NemoClaw Policy Setup

## NemoClaw Policy Setup

This tab covers the **shared sandbox configuration** for Telegram messaging used by the [Daily Personal News Digest](https://build.nvidia.com/playbooks/nemoclaw-applications/news-digest), optionally by the [Calendar Negotiator](https://build.nvidia.com/playbooks/nemoclaw-applications/calendar-negotiator) (when you choose proxy / proxy-auto delivery), and optionally by the [Software Development Agent](https://build.nvidia.com/playbooks/nemoclaw-applications/developer-agent) and [Deck Reviewer](https://build.nvidia.com/playbooks/nemoclaw-applications/deck-reviewer) for "ready for review" notifications. Each application tab covers the file access and network egress it needs.

Set your sandbox name once so the commands below read cleanly:

```bash
export SANDBOX_NAME=my-assistant   # replace with the name you chose at NemoClaw onboard
```

## Step 1. Set up the Telegram channel

> [!IMPORTANT]
> Telegram uses **long-polling** — the sandbox pulls messages from Telegram servers. **No public URL or cloudflared tunnel is required for Telegram.** cloudflared is only for exposing the Web UI dashboard remotely (optional Step 2 below).

If you skipped Telegram during onboarding, add it to your existing sandbox:

```bash
nemoclaw "$SANDBOX_NAME" channels add telegram
```

Enter the bot token when prompted and accept the rebuild so the running sandbox loads the channel. The command applies the Telegram network preset before the rebuild. If you defer the rebuild, run `nemoclaw "$SANDBOX_NAME" rebuild` before testing the bot. See **Step 9** in [Run NemoClaw with a Local LLM](https://build.nvidia.com/playbooks/nemoclaw) for token and access configuration.

Confirm the policy now allows Telegram egress:

```bash
openshell policy get $SANDBOX_NAME --full | grep -A2 telegram
```

You should see one or more entries with `host: api.telegram.org` and `port: 443` under `network_policies`.

If Telegram is already configured and only its egress preset is missing, restore egress with `nemoclaw "$SANDBOX_NAME" policy add telegram`.

Open Telegram, find your bot, and send `hello`. You should get a reply from the local model within 30–90 seconds (first-response cold start can be slow on large models). After that, hand off to the application tab you want to set up.

## Step 2. (Optional) cloudflared for remote Web UI access

Skip this step unless you need a **public URL for the Web UI dashboard**. It is unrelated to Telegram messaging.

Install cloudflared (one-time, required for the tunnel). It is not always present on DGX Spark. Skip this block if `command -v cloudflared` already returns a path.

On ARM64 hardware platforms:

```bash
curl -L --output cloudflared.deb \
  https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64.deb
sudo dpkg -i cloudflared.deb
cloudflared --version
```

Start and verify the tunnel:

```bash
nemoclaw tunnel start
nemoclaw status
```

Expected: `● cloudflared` with a `*.trycloudflare.com` URL.

## Optional WhatsApp pairing

WhatsApp is experimental in NemoClaw Classic. It pairs by scanning a QR code from **Linked Devices** on your phone. Follow the Classic guide to enable the channel, pair the sandbox, and verify its status. The example prompts in this playbook use Telegram or the Web UI. [Set Up WhatsApp for OpenClaw](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/manage-sandboxes/messaging-channels/set-up-whatsapp)

## Troubleshooting

## Troubleshooting

Tables below are grouped by tab so you can jump straight to the workflow you're debugging. Start with **General sandbox & policy issues** if the failure is at the `nemoclaw` / `openshell` command layer rather than inside a specific application.

Set your sandbox name once in this shell. The fixes below use `$SANDBOX_NAME`:

```bash
export SANDBOX_NAME=my-assistant   # the name you chose at NemoClaw onboard
```

### General sandbox & policy issues

| Symptom | Cause | Fix |
|---------|-------|-----|
| `nemoclaw <sandbox> policy-add` returns `unknown sandbox` | Sandbox name typo, or sandbox was deleted | Run `nemoclaw list` to see registered sandboxes; rerun the command with the exact name. If empty, follow [Run NemoClaw with a Local LLM](https://build.nvidia.com/playbooks/nemoclaw) to recreate the sandbox. |
| `openshell policy set` fails with `validation failed` / exit code 1 | Malformed YAML or invalid policy fields | Common issues: paths must start with `/`, no `..` traversal, `run_as_user` must not be `root`, `network_policies` entries need both `host` and `port`. Fix the YAML and retry. |
| `openshell policy set` fails with `unknown field 'Version'` | The input came from the effective policy display, which includes metadata and can include provider-composed rules | To apply a custom preset, run `nemoclaw $SANDBOX_NAME policy add --from-file ./preset.yaml` with the path to your preset file. For a scoped endpoint or rule change, use `openshell policy update`. To replace the full base policy, follow [Replace the Live Network Policy](https://docs.nvidia.com/nemoclaw/v0/user-guide/openclaw/network-policy/configure-policies/replace-live-network-policy). |
| `openshell policy get` shows your new network rule but the sandbox still blocks the host | The policy update is pending, or the request does not match an effective rule | For `openshell policy update`, pass `--wait` to confirm activation. Check the request's host, port, and binary against the effective policy and inspect denials with `openshell term`. If the sandbox status reports an unhealthy gateway, run `nemoclaw $SANDBOX_NAME recover` and retry. |
| Cannot recreate sandbox: `port 8080 is held by container...` | A previous OpenShell gateway or sandbox container still owns port 8080 | `openshell gateway remove -g <old-gateway-name>` (or `docker stop <name> && docker rm <name>`), then re-run `nemoclaw onboard`. |
| `policy-add` does not list the preset I expected | Preset name not in the interactive menu for this install | List available presets: `nemoclaw $SANDBOX_NAME policy-add --help` or run `policy-add` interactively and read the menu. Update NemoClaw if you need a maintained preset that is not listed. |
| `nemoclaw <sandbox> policy-add --from-file ...` fails with `Preset must declare preset.name (lowercase, hyphenated RFC 1123 label)` | `preset.name` in your custom preset file contains an underscore, uppercase letter, or other non-RFC-1123 character | Change the value of `preset.name` to lowercase letters, digits, and hyphens only (e.g. `news_sources` → `news-sources`). The inner `network_policies.<group>` map key and its `name` field do accept underscores — the constraint is only on the top-level `preset.name`. |
| Web UI shows `origin not allowed` after policy changes | The browser URL does not match the URL printed by `dashboard-url` | Open the URL exactly as printed by `nemoclaw $SANDBOX_NAME dashboard-url --quiet`. |

### [NemoClaw Policy Setup](https://build.nvidia.com/playbooks/nemoclaw-applications/policy-setup)

| Symptom | Cause | Fix |
|---------|-------|-----|
| Telegram bot replies `Error: Channel is unavailable: telegram` | The running sandbox has yet to load the Telegram channel | If Telegram was skipped during onboarding, run `nemoclaw $SANDBOX_NAME channels add telegram`, supply the bot token when prompted, and accept the rebuild. If you already added the channel and deferred the rebuild, run `nemoclaw $SANDBOX_NAME rebuild`, then test the bot. See [Policy Setup](https://build.nvidia.com/playbooks/nemoclaw-applications/policy-setup). |
| `nemoclaw tunnel start` prints `cloudflared not found — no public URL` | `cloudflared` is not installed (affects **optional remote Web UI** only — Telegram messaging does not need a tunnel) | If you need a public dashboard URL, install cloudflared for your host architecture (on ARM64: `curl -L --output cloudflared.deb https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-arm64.deb && sudo dpkg -i cloudflared.deb`), then `nemoclaw tunnel stop && nemoclaw tunnel start`. Skip this entirely for Telegram-only workflows. |
| Telegram bot receives messages but returns nothing for 60+ seconds | First response after a restart is slow (cold start) while the model loads | Expected for the first reply after a restart. Verify the inference route with `nemoclaw $SANDBOX_NAME status`. If subsequent replies are also slow, pick a smaller model in the NemoClaw onboard wizard (see the companion playbook). |

### [Daily Personal News Digest](https://build.nvidia.com/playbooks/nemoclaw-applications/news-digest)

| Symptom | Cause | Fix |
|---------|-------|-----|
| Scheduled digest never fires | The job is missing, disabled, or failed on its last run | Run `nemoclaw $SANDBOX_NAME exec -- openclaw cron list --all`. If the job is missing, use News Digest Step 2.2 to register it. If it is disabled, run `nemoclaw $SANDBOX_NAME exec -- openclaw cron enable <job-id>` for that job. If it is enabled, check the next run and run history. |
| Digest fires but message says `unable to fetch <url>` | The sandbox policy may block the host | Add the host under `network_policies.news-sources.endpoints` in `news-sources.yaml` (the preset from Step 1), then rerun `nemoclaw $SANDBOX_NAME policy-add --from-file ./news-sources.yaml --yes`. Check for outbound denials with `nemoclaw $SANDBOX_NAME logs --follow` or `openshell term`. |
| Headless run prints fetch instructions or confirms preferences without returning a briefing | The turn ended before the agent produced the briefing | Follow the interactive walkthrough in News Digest Step 2.1. Verify that the first briefing includes headlines and source links before registering the schedule. |
| Agent skips the setup questions and dives straight into a generic digest | Profile from a prior run is still in memory | Send *"Forget my profile and run the one-time setup again from scratch."* and re-answer the six questions. |

### [Software Development Agent](https://build.nvidia.com/playbooks/nemoclaw-applications/developer-agent)

| Symptom | Cause | Fix |
|---------|-------|-----|
| Agent writes `develop-and-review.md` but the host file is missing | The report is written inside the sandbox and has not been pulled back to the host | The report is written inside the sandbox at `/sandbox/project`. Pull it back with the Step 1 command: `nemoclaw $SANDBOX_NAME exec -- bash -lc 'cd /sandbox/project && tar czf - .' \| tar xzf - -C ~/nemoclaw-projects/my-app`, then open `develop-and-review.md` in that host directory. (If you chose the optional share mount path instead, check it with `nemoclaw $SANDBOX_NAME share status`.) |
| Agent fails with `Permission denied` when writing `develop-and-review.md` | The host directory is read-only through SSHFS, or the sandbox policy blocks writes to the destination | If the host directory was locked with `chmod a-w`, restore owner write access with `chmod u+w ~/nemoclaw-projects/my-app` (or use the directory you mounted), then retry. If `filesystem_policy` blocks writes, ask the sandbox owner for an approved writable destination. |
| Agent runs tests and reports "tests not run" even though the project has tests | The runner is missing or the agent used the wrong interpreter | For pytest, follow **Optional pytest setup** in the Software Development Agent tab. Verify the virtual environment with `"$HOME/.venvs/nemoclaw-project/bin/python" -m pytest --version` inside the sandbox and tell the agent to use that interpreter. |
| Agent modifies files outside the plan | Plan-approval checkpoint was disabled | In the profile, answer `yes` to "pause for approval" (Q5). The agent must then print `PLAN READY — reply 'approve'` and wait, never modifying source files until you reply `approve`. |

### [Deck Reviewer](https://build.nvidia.com/playbooks/nemoclaw-applications/deck-reviewer)

| Symptom | Cause | Fix |
|---------|-------|-----|
| Agent reports "ingested 0 artifacts" | The sandbox queue is empty or files match `ignore_paths` | Check `nemoclaw $SANDBOX_NAME exec -- ls /sandbox/redteam/queue`. If files are only on the host, upload them as described in Deck Reviewer Step 3. Check `profile.yaml.ignore_paths` if the files already appear in the sandbox. |
| Agent reports "parser not available" for `.pptx` or `.pdf` | The parser is missing or the agent used the system Python | Follow **Optional Python parsers** in [Deck Reviewer](https://build.nvidia.com/playbooks/nemoclaw-applications/deck-reviewer) to install and verify the packages in a virtual environment. If the import check succeeds, tell the agent to use `$HOME/.venvs/nemoclaw-deck-reviewer/bin/python` inside the sandbox. |
| Same finding keeps re-appearing after I dismissed it | Dismissal mode is `None`, or the rule + location pair did not match | Confirm profile Q4 is `Sticky` or `Per-version`. Check `~/nemoclaw-redteam/memory/dismissals.jsonl` to verify the dismissal was written. If the `location` field differs by a single character (e.g. "Slide 1" vs "slide 1"), the agent treats them as different sites — ask the agent to dismiss again using the exact coordinates from the latest report. |
| CRITICAL findings disappear from the report | Auto-dismiss was attempted (should be impossible) | This is a regression — CRITICAL is hardcoded to require `yes, dismiss critical` re-confirmation per the prompt's DISMISSAL PROTOCOL. Re-paste the full prompt to restore the rule and re-run. |

### [Calendar Negotiator](https://build.nvidia.com/playbooks/nemoclaw-applications/calendar-negotiator)

| Symptom | Cause | Fix |
|---------|-------|-----|
| Agent proposes slots inside my focus blocks | `profile.yaml` not being re-read each run, or approval threshold permits it | Verify that LOAD reads each named calendar and `profile.yaml` on every request. Check that the focus block is in `profile.yaml`. Set profile Q6 to `Always ask` if the `Ask only if...` exception is too broad. |
| Agent shares event titles or attendees from a calendar export with the other party | The reply violated the prompt's disclosure rules | Re-paste the full Calendar Negotiator prompt after any such disclosure, regardless of Q5. Set Q5 to `slots only` if you want replies limited to availability, and review the next draft before sending. |
| Booking file overwrites a confirmed prior booking | Agent did not honor the "never overwrite" rule | Check `~/nemoclaw-calendar/bookings/` for a `-v2.md` file — the rule requires a new file with `-v2` suffix when a meeting is moved. If overwritten, restore from your filesystem snapshot or last backup; re-paste the full prompt to restore the rule. |
| Agent never DMs the other party even in `proxy` mode | Telegram channel not wired or other party's chat not opened | First, confirm Telegram works for **you** by sending the bot a `hello`. Then confirm the other party has actually opened a chat with the bot at least once (`/start`); Telegram bots cannot DM users who have not initiated contact. |

> [!NOTE]
> For installer-level NemoClaw issues (Docker, local inference, gateway, Telegram setup), see the **Troubleshooting** tab of [Run NemoClaw with a Local LLM](https://build.nvidia.com/playbooks/nemoclaw) before debugging here — most reported issues come from the install layer rather than the application layer.

---

> [!NOTE]
> Some hardware platforms use Unified Memory Architecture (UMA), which enables dynamic memory sharing between the GPU and CPU. If you hit memory pressure even when within rated capacity, manually flush the buffer cache with:
>
> ```bash
> sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
> ```

For latest known issues, see the documentation linked under **Resources** for your hardware platform.
