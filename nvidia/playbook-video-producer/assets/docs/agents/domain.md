# Domain docs

This repository uses a single context: a root `CONTEXT.md` for domain vocabulary and `docs/adr/` for standalone decision records, created when needed.

## Before exploring

- Read root `CONTEXT.md` when present.
- Read relevant standalone ADRs in `docs/adr/` when present.

If optional context files or directories do not exist, proceed silently. Keep existing ADRs in their current location and reference them rather than duplicating them. Current architecture and contribution guidance is in `docs/development.md`.

## Vocabulary and decisions

Use the glossary's terms in issues, specifications, refactor proposals, hypotheses, and test names. If a needed concept is missing, check the project's existing language before noting a gap for `domain-modeling`.

If a proposal conflicts with an existing ADR, identify the ADR and explain why it should be revisited. Record a superseding decision instead of silently overriding the original.
