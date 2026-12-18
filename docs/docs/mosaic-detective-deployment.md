---
icon: fontawesome/solid/box-open
title: Deployment
---

<!--
SPDX-FileCopyrightText: 2025 Delos Data Inc
SPDX-License-Identifier: Apache-2.0
-->

# Deployment

Installing, verifying and tuning the Fault Detective. What it is and why it is built this way is
covered in [Diagnostic Agent](mosaic-detective.md).

## Deployment

Six steps and one measured number. Everything after them is optional.

### Before you start

A running profiler stack with Prometheus scraping, and a live workload — with nothing running,
every check reads as a fault. Docker on the head node. A Discord server you can add applications
to. A Claude plan supporting headless use (Pro, Max, Team or Enterprise), and outbound access
from the head node to the Claude API and to Discord.

### 1. Discord credentials

The bot token is how Kowalski listens; the webhook is how it posts.

At [discord.com/developers/applications](https://discord.com/developers/applications), create an
application, then under **Bot** reset and copy the token. That is `DISCORD_BOT_TOKEN`, shown
once. On the same page enable **Message Content Intent** — without it the bot connects, appears
online, never sees a message, and reports no error. Invite it via **OAuth2 → URL Generator**,
scope `bot`, permissions View Channels, Send Messages, Read Message History.

For `DISCORD_WEBHOOK`, in the channel diagnoses should land in: **Edit Channel → Integrations →
Webhooks → New Webhook**. Diagnoses post there regardless of where the trigger phrase was typed.

### 2. Claude token

Interactive login does not work in a container and a Keychain session cannot be copied into
Linux. Run this on a machine with a browser, not over SSH on the head node:

```bash
claude setup-token
```

Same browser flow as `/login`, prints a token valid for one year, saved nowhere. Copy it
straight across and write the expiry somewhere a human will see it — when it lapses the receiver
posts the failure to the channel, which only helps if someone is reading.

### 3. Configure

Everything runs from `tests/mosaic-detective/`:

```bash
cd tests/mosaic-detective
cp .env.local.example .env.local
```

| Variable | What it is |
|---|---|
| `DISCORD_BOT_TOKEN` | Bot token, for the interactive chat commands |
| `DISCORD_WEBHOOK` | Webhook URL, for posting diagnoses |
| `PROMETHEUS_HOST` | For running outside the container. Compose overrides it |
| `PROMETHEUS_PORT` | As above |
| `CLAUDE_CODE_OAUTH_TOKEN` | Headless authentication for Claude Code |
| `TZ` | Timezone for timestamps in reports |

The file is gitignored and holds live credentials. Keep it that way.

### 4. Set one number

`fault-signatures.md` holds a healthy per-rank throughput figure from the reference cluster.
Replace it with yours. With your normal workload running and no faults injected:

```promql
rate(nccl_profiler_collective_bytes_total[5m])
```

One series per rank. Divide by a million for MB/s and take the median. That is the only value
you have to change, and the agent is materially worse without it. See [Concrete numbers beat
abstract procedures](mosaic-detective-best-practices.md#concrete-numbers-beat-abstract-procedures).

### 5. Build and run

The compose file expects the profiler stack's network to already exist. Check the name with
`docker network ls` before building.

```bash
docker compose up -d --build
docker compose logs -f
```

`restart: unless-stopped` is set, so the system survives a host reboot. You should see a boot
greeting in Discord.

### 6. Alerting

Follow [Grafana Alerting](alerting.md) for the three rules, then create a webhook contact point
pointing at the container by name on port 8500 and hit **Test**.

Between the boot greeting, a status command in chat, and a successful **Test**, you have proved
the container is up, the credentials work, and Grafana can reach it. That is deployed.

## Going further

None of this is needed to run the system. In rough order of what pays back fastest.

### Prove the whole loop with an injected fault

The steps above stop short of the agent actually running. An injected fault is the only thing
that exercises alert evaluation, invocation, authentication and diagnosis together. Killing the
collector is the fastest unambiguous check: inject, leave it alone, then restore. Have a deadman
timer and a tested restore path first.

### Finish the calibration

Beyond the single throughput figure, add healthy GPU clock ranges and a note of any recurring
oscillation in steady state. The reference cluster swings by about a third between two values in
normal operation, a batching artifact of the collective, and the agent reports it as a fault
unless told otherwise. Yours will have its own. See [Write down what normal looks
like](mosaic-detective-best-practices.md#write-down-what-normal-looks-like).

### Run the skill interactively

For development, or to try the skill without the bot in the way:

```bash
./sync-skill.sh
```

Copies the skill files, `mosaic_queries.py`, the query scripts and the permissions file into
`~/.claude/skills/mosaic-detective/`. Set `PROMETHEUS_HOST` to reach your cluster, then ask for
an analysis in Claude Code.

The container builds its own copy at image build time, so this is for local use only. Either way
the agent reads the installed copy: an edit you have not synced or rebuilt has not taken effect.

### Tune the knowledge base against your own faults

Once the loop runs, accuracy is a knowledge base problem rather than a code one. [Best
practices](mosaic-detective-best-practices.md) is what came out of building it, and [Design the evaluation before
tuning](mosaic-detective-best-practices.md#design-the-evaluation-before-tuning) is the part to read first.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| Posts `Detective failed (exit ...)` | Usually an expired token. Regenerate with `claude setup-token` |
| Posts `Could not run claude` | The `claude` binary is not on `PATH` in the container |
| A second alert during a fault produces nothing | Global three minute cooldown, not per-rule |
| Bot is online but ignores the trigger phrase | Message Content Intent not enabled |
| Agent replies but does not use the skill | Skill not discovered. `SKILL.md` must open with its YAML front matter on line 1 |
| Skill edits have no effect | Not synced, or the image not rebuilt |
| `docker compose up` fails on the network | Profiler network absent or named differently |
| Alerts never arrive | Contact point pointing at the wrong host, or the container not on the profiler network |
| Alerts arrive minutes late | Group wait left at the Grafana default |
| Duplicate diagnoses for one fault | Cooldown shorter than the alert's repeat interval |
| Reports truncated mid sentence | Message chunking not splitting at newlines |
| Discord rejects posts with error 1010 | Missing `User-Agent` header on webhook requests |
| Timestamps wrong | `TZ` not set in `.env.local` |
| Everything reads as an anomaly | Detection threshold overridden, or no workload running |

After every rebuild, check the mode. It lives in memory and resets to `ARMED`, so a container
that restarts while you were deliberately disarmed comes back diagnosing on its own.
