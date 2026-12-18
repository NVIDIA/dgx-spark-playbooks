FROM nvcr.io/nvidia/pytorch:26.02-py3

WORKDIR /opt/ComfyUI

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Clone ComfyUI, pinned so rebuilds don't drift onto untested upstream changes.
RUN git clone --branch v0.33.2 https://github.com/comfyanonymous/ComfyUI.git .

# Install ComfyUI dependencies WITHOUT overwriting NGC-optimized PyTorch.
# Strip torch/torchvision/torchaudio lines from ComfyUI requirements (pip must not replace NGC wheels).
RUN sed -i '/^torch\b/d; /^torchvision\b/d; /^torchaudio\b/d; /^nvidia/d' requirements.txt && \
    pip install --no-cache-dir -r requirements.txt

# Provide an import-only torchaudio stub. NGC PyTorch 26.02 exports custom
# ABI symbols (e.g. torch_dtype_float4_e2m1fn_x2) that PyPI's torchaudio
# wheel does not export, so `pip install torchaudio` produces an
# unloadable libtorchaudio.abi3.so. ComfyUI imports torchaudio
# unconditionally on two paths that no workflow here exercises:
# comfy/sd.py -> comfy.ldm.lightricks.vae.audio_vae, and
# comfy/sd.py -> comfy.text_encoders.gemma4 (`import torchaudio.functional`).
# The submodules must be real files, not attributes on the package:
# `import torchaudio.functional as AF` goes through the import system and
# is not satisfied by a package-level attribute. Attribute access on the
# stubbed submodules raises, so any real audio use fails loudly.
RUN SITE=$(python -c "import site; print(site.getsitepackages()[0])") && \
    mkdir -p "$SITE/torchaudio" && \
    printf '%s\n' \
        '# Audio stub for NGC PyTorch images. See assets/Dockerfile for context.' \
        '__version__ = "0.0.0+ngc-stub"' \
        '' \
        'from . import functional, transforms  # noqa: F401' \
        > "$SITE/torchaudio/__init__.py" && \
    for mod in functional transforms; do \
        printf '%s\n' \
            '# Audio stub submodule for NGC PyTorch images.' \
            'def __getattr__(name):' \
            '    raise RuntimeError(' \
            '        "torchaudio is stubbed in this NGC image; audio workflows are not supported."' \
            '    )' \
            > "$SITE/torchaudio/$mod.py"; \
    done && \
    python -c "import torchaudio, torchaudio.functional, torchaudio.transforms; assert torchaudio.__version__.endswith('ngc-stub')"

# Install custom nodes
RUN cd custom_nodes && \
    git clone https://github.com/Comfy-Org/ComfyUI-Manager.git && \
    git clone https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git && \
    git clone https://github.com/kijai/ComfyUI-KJNodes.git && \
    git clone https://github.com/Fannovel16/comfyui_controlnet_aux.git && \
    git clone https://github.com/cubiq/ComfyUI_IPAdapter_plus.git && \
    git clone https://github.com/lum3on/comfyui_HiDream-Sampler.git && \
    git clone https://github.com/Fannovel16/ComfyUI-Frame-Interpolation.git

# Install custom node dependencies.
#
# Four pre-processing / base-image fixes before the install loop:
#  1. onnxruntime-gpu has no aarch64 wheel on PyPI (and upstream adds an
#     x86_64/AMD64 platform marker). Replace the whole line with plain
#     `onnxruntime` (CPU) so aarch64 installs it and controlnet_aux
#     preprocessors do not crash with "No module named onnxruntime".
#  2. On aarch64, `mediapipe` has no Linux ARM64 wheel on PyPI; letting pip
#     fail on mediapipe aborts the entire controlnet_aux requirements.txt
#     (dropping scikit-image and breaking DWPose). Strip mediapipe on aarch64.
#  3. Drop torch/torchvision/torchaudio lines so pip does not overwrite NGC wheels.
#  4. The NGC base image ships Debian-installed PyYAML 6.0.1 (no pip RECORD);
#     albumentationsx requires pyyaml>=6.0.3, which fails with
#     uninstall-no-record-file unless a pip-managed PyYAML is installed first
#     with --ignore-installed --no-deps (avoiding --ignore-installed on -r).
RUN pip install --no-cache-dir --ignore-installed --no-deps "pyyaml>=6.0.3" && \
    ARCH=$(uname -m) && \
    for req in custom_nodes/*/requirements.txt; do \
      [ -f "$req" ] || continue; \
      sed -i 's/^onnxruntime-gpu.*/onnxruntime/' "$req"; \
      if [ "$ARCH" = "aarch64" ] || [ "$ARCH" = "arm64" ]; then \
        sed -i '/^mediapipe\b/d' "$req"; \
      fi; \
      sed -i '/^torch\b/d; /^torchvision\b/d; /^torchaudio\b/d' "$req"; \
    done && \
    for req in custom_nodes/*/requirements.txt; do \
      [ -f "$req" ] && pip install --no-cache-dir -r "$req" || true; \
    done && \
    python -c "import skimage, onnxruntime"

EXPOSE 8188

CMD ["python", "main.py", "--listen", "0.0.0.0", "--port", "8188"]
