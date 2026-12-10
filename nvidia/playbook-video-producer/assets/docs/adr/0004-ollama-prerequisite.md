# User-installed Ollama prerequisite

Accepted 2026-09-30. Supersedes the exact Ollama 0.34.2 pin in
[the public runtime baseline](0001-public-runtime-delivery.md) and its preservation
in [the editor baseline](0002-editor-and-demo-runtimes.md). The Whisper runtime,
Python, and hardware decisions remain unchanged.

Treat Ollama as a user-installed prerequisite, linked from the playbook and setup
skill to the [official Windows download](https://ollama.com/download/windows).
Ollama 0.34.3 was confirmed working in manual testing. Require native ARM64 and a
running stable version of at least 0.34.3. Reuse newer
versions instead of stopping the server and installing a pinned older archive.
Video Producer setup checks prerequisites before dependency downloads and does
not install, replace, downgrade, or stop Ollama.

This avoids approval delays and automatic replacement of a shared application
during onboarding. Record the actual Ollama version in prerequisite and installed
reports. Passing the minimum-version check is not evidence that every newer
release has passed model inference or editing validation; those release checks
remain required.
