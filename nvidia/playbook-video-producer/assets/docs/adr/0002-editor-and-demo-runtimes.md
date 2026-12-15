# Editor baseline and demo runtime option

The Python 3.13 requirement below is superseded by
[Hermes bundled Python](0003-hermes-bundled-python.md). The Whisper runtime decision remains in effect.
The exact Ollama pin is superseded by [User-installed Ollama prerequisite](0004-ollama-prerequisite.md).

Accepted 2026-09-19. Supersedes [the shared demo/reviewer baseline](0001-public-runtime-delivery.md): editor delivery and the public playbook use the pinned public Whisper bundle with its own CUDA runtime, accepting the transcription slowdown. Demos may explicitly use Ollama's CUDA DLLs to preserve performance; do not enable that choice automatically for editor installations. Both use native ARM64 Python 3.13, with 128 GB RTX Spark hardware as the release target for 4K editing.

Keep the public dependency pins and checksum verification. Record the actual loaded DLL paths and dependency versions for demo results separately from editor/playbook validation. The existing `VP_CUDA_DIR` search-path setting alone does not prove runtime replacement when the public bundle has its own DLLs; the clean demo configuration still requires validation. See the [demo runtime option](../configuration.md#demo-runtime-option).
