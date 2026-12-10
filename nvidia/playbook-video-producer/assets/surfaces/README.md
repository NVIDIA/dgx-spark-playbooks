# Hermes tool interface

Use [Hermes Desktop](../../overview.md) for the playbook workflow.

`mcp_server.py` exposes the tool schemas and dispatch functions from
`agent_core.py` to Hermes over stdio. Hermes handles the conversation; this
server performs tool calls using `tools/` and `resolve_bridge/`.

`library_server.py` supports the `open_clip_library` tool. It starts on demand
to browse prepared clips and edit their transcripts and visual descriptions.

See [development guidance](../docs/development.md) before changing tool schemas
or dispatch behavior, and [configuration and outputs](../docs/configuration.md)
for settings and saved-file locations.
