# Public runtime baseline for demo and reviewer delivery

Superseded by [Editor baseline and demo runtime option](0002-editor-and-demo-runtimes.md) on 2026-09-19. The original decision below is retained as history.

Accepted 2026-09-18. The agreed delivery scope requires publicly obtainable dependencies: use public Ollama 0.34.2 ARM64 and the pinned public Whisper bundle with its own CUDA libraries. Do not prepend Ollama's CUDA directory to Whisper's runtime search path in the supported demo or reviewer configuration.

The bundled runtime keeps installation reproducible and avoids coupling transcription to another application's CUDA libraries. Controlled runtime-comparison experiments may use an explicit override, but that is outside the supported delivery configuration.

See the [installation guide](../reviewer-installation.md) for setup and current validation limits. Native asset versions and checksums are recorded in `deploy/native-assets.json`.
