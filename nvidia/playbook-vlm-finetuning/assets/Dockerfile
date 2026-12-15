#
# SPDX-FileCopyrightText: Copyright (c) 1993-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

# Dockerfile stage to build GPU-accelerated ffmpeg
FROM nvcr.io/nvidia/pytorch:26.11-py3 AS ffmpeg-builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        yasm \
        libx264-dev \
        libfaac-dev \
        libmp3lame-dev \
        libtheora-dev \
        libvorbis-dev \
        libxvidcore-dev \
        libxext-dev \
        libxfixes-dev \
        build-essential \
        git \
        pkg-config && \
    apt-get update && \
    apt-get install -y --no-install-recommends gcc-11 g++-11

ENV PATH=/usr/local/cuda/bin:${PATH} \
    CUDA_HOME=/usr/local/cuda \
    NVCC=/usr/local/cuda/bin/nvcc \
    CC=/usr/bin/gcc-11 \
    CXX=/usr/bin/g++-11 \
    CUDAHOSTCXX=/usr/bin/g++-11 \
    FFMPEG_VERSION=4.4.6 \
    LD_LIBRARY_PATH=/usr/local/lib:/usr/local/cuda/lib64:$LD_LIBRARY_PATH

RUN mkdir -p /deps && \
    cd /deps && \
    wget -q https://ffmpeg.org/releases/ffmpeg-${FFMPEG_VERSION}.tar.xz && \
    tar -xf ffmpeg-${FFMPEG_VERSION}.tar.xz && \
    rm ffmpeg-${FFMPEG_VERSION}.tar.xz && \
    cd /deps/ffmpeg-${FFMPEG_VERSION} && \
    apt-get update && \
    apt-get install -y libdrm-dev && \
    ./configure \
        --prefix=/opt/ffmpeg \
        --enable-nonfree \
        --enable-shared \
        --disable-static \
        --enable-libdrm \
        --enable-v4l2-m2m \
        --enable-gpl \
        --enable-libx264 \
        --extra-cflags="-I/usr/include/aarch64-linux-gnu" \
        --extra-ldflags="-L/usr/lib/aarch64-linux-gnu/tegra" \
        --nvccflags="-ccbin=/usr/bin/g++-11" \
        || (echo "---- tail ffbuild/config.log ----" && tail -n 200 ffbuild/config.log && exit 1) && \
    make -j"$(nproc)" && \
    make install && \
    ldconfig && \
    echo "✅ FFmpeg installed:" && \
    LD_LIBRARY_PATH=/opt/ffmpeg/lib /opt/ffmpeg/bin/ffmpeg -hide_banner -version | head -n 8 && \
    rm -rf /var/lib/apt/lists/*

# Dockerfile stage to compile decord from source
FROM nvcr.io/nvidia/pytorch:26.11-py3 AS decord-builder
COPY --from=ffmpeg-builder /opt/ffmpeg /opt/ffmpeg

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
      build-essential \
      git \
      cmake \
      ninja-build \
      pkg-config \
      python3-dev \
      python3-pip \
      gcc-11 \
      g++-11 \
    && rm -rf /var/lib/apt/lists/*

ENV CC=/usr/bin/gcc-11 \
    CXX=/usr/bin/g++-11 \
    PATH=/usr/local/bin:/lib/aarch64-linux-gnu:${PATH} \
    LD_LIBRARY_PATH=/opt/ffmpeg/lib:/usr/lib/aarch64-linux-gnu/:/lib/aarch64-linux-gnu/:/usr/local/lib:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} \
    PKG_CONFIG_PATH=/opt/ffmpeg/lib/pkgconfig:/usr/local/lib/pkgconfig:/usr/lib/aarch64-linux-gnu/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}

RUN ln -sf /usr/lib/aarch64-linux-gnu/libnvcuvid.so.1 /usr/lib/aarch64-linux-gnu/libnvcuvid.so && \
    cp /usr/lib/aarch64-linux-gnu/libnvcuvid.so* /usr/local/cuda/lib64/ || true && \
    ln -sf /usr/lib/aarch64-linux-gnu/libnvcuvid.so.1 /usr/local/cuda/lib64/libnvcuvid.so && \
    echo "/usr/lib/aarch64-linux-gnu" > /etc/ld.so.conf.d/nvidia.conf && \
    ldconfig && \
    python3 -m pip install --no-cache-dir --upgrade pip wheel build numpy && \
    python3 -m pip install --no-cache-dir --upgrade pip ninja && \
    apt-get update && \
    apt-get install -y --no-install-recommends libnvidia-decode-575 libnvidia-encode-575

RUN cd /workspace && \
    git clone --recursive https://github.com/dmlc/decord && \
    cmake -S /workspace/decord -B /workspace/decord/build \
        -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DUSE_CUDA=ON \
        -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-11 \
        -DCMAKE_C_COMPILER=/usr/bin/gcc-11 \
        -DCMAKE_CXX_COMPILER=/usr/bin/g++-11 \
        -DFFMPEG_ROOT=/opt/ffmpeg \
        -DUSE_VIDEO_CODEC=OFF && \
    cd /workspace/decord/build && \
    ninja -j"$(nproc)" && \
    cd /workspace/decord/python && \
    python3 -m pip install --no-cache-dir --upgrade pip setuptools wheel build && \
    python3 -m build --wheel

# Dockerfile for demo
FROM nvcr.io/nvidia/pytorch:26.11-py3
COPY --from=ffmpeg-builder /opt/ffmpeg /opt/ffmpeg
COPY --from=decord-builder /workspace/decord/python/dist/*.whl /tmp/wheels/

RUN pip install --no-cache-dir /tmp/wheels/*.whl && \
    rm -rf /tmp/wheels && \
    apt-get update && \
    apt-get install -y libdrm2 libdrm-dev libx264-dev && \
    pip install streamlit timm wandb

# Set CUDA environment variables
ENV CUDA_HOME=/usr/local/cuda
ENV CUDA_PATH=$CUDA_HOME
ENV PATH=/opt/ffmpeg/bin:$CUDA_HOME/bin:$PATH
ENV LD_LIBRARY_PATH=/opt/ffmpeg/lib:$CUDA_HOME/lib64:$LD_LIBRARY_PATH
ENV C_INCLUDE_PATH=$CUDA_HOME/include:$C_INCLUDE_PATH
ENV CPLUS_INCLUDE_PATH=$CUDA_HOME/include:$CPLUS_INCLUDE_PATH

# Use the Triton and attention kernels supplied by the NVIDIA PyTorch image.
# Keep the container's CUDA-enabled PyTorch when installing Unsloth.
RUN PIP_CONSTRAINT=/dev/null pip install --no-cache-dir \
        transformers==5.6.0 trl==0.23.0 peft==0.18.1 bitsandbytes==0.50.0 torchao==0.18.0 \
        datasets==4.8.4 accelerate diffusers tyro 'typer>=0.19,<0.29' hf_transfer \
        json5 structlog cut_cross_entropy einops msgspec 'certifi>=2026.10.19' && \
    pip install --no-cache-dir --no-deps unsloth==2026.12.5 unsloth_zoo==2026.12.4

CMD ["/bin/bash"]


# docker run \
#     --rm \
#     --gpus=all \
#     --ipc=host \
#     --net=host \
#     --ulimit memlock=-1 \
#     --ulimit stack=67108864 \
#     -w $(pwd) \
#     -v $(pwd):$(pwd) \
#     -v $HOME/.cache/huggingface:/root/.cache/huggingface \
#     nvcr.io/nvidia/vllm:26.11-py3 \
#     vllm serve "Qwen/Qwen3.5-9B" --port "8000" --served-model-name "base-model" --max-model-len 16384 --gpu-memory-utilization 0.3 --async-scheduling --enable_prefix_caching
