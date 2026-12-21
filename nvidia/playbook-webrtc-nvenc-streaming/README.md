# Zero-Copy WebRTC NVENC Streaming on Arm64

> Hardware-accelerated zero-copy CUDA to NVENC H.264/WebRTC streaming on NVIDIA DGX Spark (Docker & k3s)

## Table of Contents

- [Overview](#overview)
- [Instructions](#instructions)
- [Troubleshooting](#troubleshooting)

---

## Overview

## Basic idea

This playbook shows how to build and run a zero-copy GPU-to-NVENC H.264/WebRTC streaming pipeline on **NVIDIA DGX Spark (Arm64 / GB10)** using the public-domain [DGX-spark-streaming](https://github.com/mohanramanujam/DGX-spark-streaming) repository.

Frame buffers stay entirely in CUDA device memory (`NV_ENC_BUFFER_FORMAT_ABGR` matching `uchar4`) and are passed directly into NVENC without CPU copies. In containerized and k3s environments where `nvEncGetEncodePresetConfig` can fail due to driver/API restrictions, the encoder automatically falls back to a manually populated low-latency CBR `NV_ENC_CONFIG` with VUI timing metadata and monotonic timestamps for smooth 60 fps playback.

## What you'll accomplish

You will build and validate a zero-copy hardware video encoder on your **DGX Spark** that can:

- Encode 1080p60 H.264 frames directly from CUDA device memory via NVENC (`libnvidia-encode.so.1`) with zero host-memory frame copies
- Run cleanly inside **Docker** or **k3s / Kubernetes** using `NVIDIA_DRIVER_CAPABILITIES=compute,video,utility`
- Produce a reusable shared library (`libwebrtc_adapter.so`) and standalone test streamer (`webrtc_streamer`) released into the Public Domain under The Unlicense

## What to know before starting

**Required:**

- Basic Linux command-line experience
- Familiarity with Docker (or k3s / `kubectl` if deploying on Kubernetes)

**Optional:**

- Familiarity with CUDA, NVENC, or WebRTC signaling/RTP pipelines

## Supported hardware platforms

| Hardware platform | OS | Memory | Recommended default local settings | Multi-node capable hardware |
| :---- | :---- | :---- | :---- | :---- |
| **DGX Spark** | DGX OS (Linux `aarch64`) | 64 GB or 128 GB unified memory | Docker with `--gpus all` and `NVIDIA_DRIVER_CAPABILITIES=compute,video,utility` | — |

## Prerequisites

**Hardware requirements**

- NVIDIA DGX Spark (GB10 / `aarch64`) or compatible Arm64 NVIDIA GPU host

**Software requirements**

- Docker with the NVIDIA Container Toolkit (`docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi`)
- *(Optional, for k3s deployment)* k3s configured with `runtimeClassName: nvidia` and NVIDIA GPU Operator or `k8s-device-plugin`
- *(Optional, for native build)* CUDA Toolkit 11.0+, CMake 3.18+, and FFmpeg

## Ancillary files

All source code, `Dockerfile`, and k3s manifests are hosted in the public-domain repository:
- GitHub mirror: [mohanramanujam/DGX-spark-streaming](https://github.com/mohanramanujam/DGX-spark-streaming)
- GitLab primary: [mekdojo/DGX-spark-streaming](https://gitlab.com/mekdojo/DGX-spark-streaming)

## Time & risk

- **Estimated time:** 10 MIN
- **Risk level:** Low
  - Runs as an isolated container or k3s Job and writes only a 5-second test bitstream (`output.h264`) to a mounted output directory
- **Rollback:** Remove the container image (`docker rmi dgx-spark-streaming:v1.0.0`) or delete the k3s Job (`kubectl delete -f deploy/k3s-job.yaml`).
- **Last Updated:** 12/21/2026
  - Initial playbook for DGX Spark (`aarch64`) Docker, k3s, and native zero-copy NVENC WebRTC streaming (`v1.0.0`)

---

## Instructions

### Step 1: Clone the repository

```bash
git clone https://github.com/mohanramanujam/DGX-spark-streaming.git
cd DGX-spark-streaming
```

### Step 2: Build and run with Docker (Recommended)

Build the multi-stage Arm64 CUDA image and run the 300-frame (5-second, 1080p60) zero-copy NVENC test:

```bash
docker build -t dgx-spark-streaming:v1.0.0 .

mkdir -p output
docker run --rm --gpus all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,video,utility \
  -v "$(pwd)/output:/output" \
  dgx-spark-streaming:v1.0.0
```

### Step 3: Deploy on k3s / Kubernetes (Optional)

If your DGX Spark runs **k3s** with the NVIDIA Container Runtime:

```bash
# Import the built image into k3s containerd (or push to your registry)
docker save dgx-spark-streaming:v1.0.0 | sudo k3s ctr images import -

# Run the GPU-accelerated validation Job
kubectl apply -f deploy/k3s-job.yaml
kubectl logs -f job/dgx-spark-streaming-test
```

The encoded bitstream is written to `/tmp/dgx-spark-streaming/output.h264` on the node.

### Step 4: Verify playback

Wrap the raw H.264 bitstream into an MP4 container and verify stream metadata:

```bash
ffmpeg -r 60 -i output/output.h264 -c copy output/output.mp4
ffprobe -hide_banner output/output.mp4
```

You should see a `1920x1080`, `60 fps`, H.264 stream playable in VLC, QuickTime, or `ffplay`.

### Step 5: Cleanup & Rollback

```bash
# Docker cleanup
rm -rf output
docker rmi dgx-spark-streaming:v1.0.0

# k3s cleanup (if used)
kubectl delete -f deploy/k3s-job.yaml
```

---

## Troubleshooting

### `Failed to load libnvidia-encode.so.1` inside Docker or k3s
- **Cause:** By default, the NVIDIA Container Toolkit only mounts `compute` and `utility` driver libraries, omitting NVENC (`video`).
- **Fix:** Ensure `NVIDIA_DRIVER_CAPABILITIES=compute,video,utility` is set in both `docker run` and your k3s Pod spec (already configured in `Dockerfile` and `deploy/k3s-job.yaml`).

### `nvEncGetEncodePresetConfig` fails in containerized environments
- **Behavior:** Some containerized driver contexts restrict the NVENC preset query API. `NVENCEncoder` automatically detects this and falls back to `PopulateManualConfig()` (5 Mbps CBR, low-latency, `zeroReorderDelay=1`, VUI timing enabled), so encoding continues without manual intervention.

### CMake cannot find `nvcc` during native builds
- **Fix:** Export `CUDACXX=/usr/local/cuda/bin/nvcc` before running `cmake ..`.
