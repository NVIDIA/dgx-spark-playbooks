# Reuse Hermes bundled Python for Video Producer

Accepted 2026-09-21. Supersedes the Python 3.13 requirement in
[the editor baseline](0002-editor-and-demo-runtimes.md); its Whisper/CUDA choices
and hardware target remain unchanged.

Use Python 3.14 shipped with the official Hermes ARM64 MSIX. Windows prevents
ordinary terminals from executing its packaged interpreter directly, so setup
copies that runtime into ignored `vendor/hermes-python` and creates the project's
isolated `.venv`. No separate Python installer or changes to Hermes's dependencies
are required. Preserve older video environments before migration.

Use NVIDIA's `nvtorch_oot` index with torch 2.14.0+cu134, torchvision 0.29.0+cu134
and torchaudio 2.11.0+cu134. These Python 3.14 Windows ARM64 wheels passed imports,
CUDA tensor computation, MiniLM embedding inference on RTX Spark, and pip check
in an isolated environment created from the shipped interpreter. PyTorch's CPU
index lacking these wheels does not imply they are unavailable from NVIDIA.

Keep host Python package paths out of subprocesses. The CUDA wheel adds about
1.9 GB of download; clean-device setup and complete live editing remain separate
release checks.
