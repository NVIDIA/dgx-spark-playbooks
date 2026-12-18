# Serve LLMs with SGLang

> High-throughput serving with RadixAttention, structured output, and an OpenAI-compatible API

## Table of Contents

- [Overview](#overview)
  - [DGX Spark](#dgx-spark)
  - [DGX Station](#dgx-station)
- [Instructions](#instructions)
  - [Example model IDs (`MODEL_HANDLE`)](#example-model-ids-modelhandle)
  - [Hardware platform launch notes](#hardware-platform-launch-notes)
  - [Select the GPU](#select-the-gpu)
  - [Base configuration (most models)](#base-configuration-most-models)
  - [Watch startup](#watch-startup)
  - [Run the offline-inference example](#run-the-offline-inference-example)
  - [Serve a larger model on DGX Station](#serve-a-larger-model-on-dgx-station)
- [Troubleshooting](#troubleshooting)

---

## Overview

## Basic idea

SGLang is a high-performance serving framework for large language models and vision-language models. It co-designs the backend runtime and frontend language so interactions are faster and more controllable — especially for workloads that share prefixes.

- **RadixAttention** automatically caches and reuses KV cache entries across requests that share common prefixes (multi-turn chat, RAG, agents), reducing redundant prefill work.
- **Structured output** uses compressed finite-state machine decoding (xGrammar) for JSON, regex, and grammar-constrained generation with low overhead.
- An **OpenAI-compatible API** supports `/v1/chat/completions`, `/v1/completions`, and related endpoints so existing clients can switch backends with little or no change.

## What you'll accomplish

Serve a **model** with SGLang on your **supported hardware platform** using a pre-built CUDA 13 container and an OpenAI-compatible endpoint. You will also exercise prefix-cached multi-turn chat and structured JSON output. The workflow runs on DGX Spark and on a DGX Station running Linux or Windows (WSL).

## What to know before starting

**Required:**

- Basic Docker container usage
- Familiarity with REST APIs

**Optional:**

- Python for client scripts and the optional multi-turn benchmark

## Supported hardware platforms

Use the matrix below to confirm your hardware platform, OS, memory, and whether multi-node applies. The same base workflow applies across supported hardware platforms.

| Hardware platform | OS | Memory  | Multi-node capable hardware |
| :---- | :---- | :---- | :---- |
| **DGX Spark** | DGX OS (Linux) | 64GB or 128GB Unified Memory | — |
| **DGX Station** | DGX OS (Linux) | Large HBM + Grace DRAM | — |
| **DGX Station** | Windows (WSL) | Large HBM + Grace DRAM | — |


## Prerequisites

**Hardware requirements**

- Supported hardware platform — see Supported hardware platforms matrix above
- Sufficient memory for your chosen model (see Supported models below)
- At least 80 GB of free disk space for the default model: the container image takes about 56 GB, and `Qwen/Qwen3-8B` adds about 16 GB of weights. Larger models need more: the two large models in Instructions → Next steps → **Serve a larger model on DGX Station** add about 133 GB and 205 GB of weights

**Software requirements**

- Docker installed: `docker --version`
- NVIDIA Container Toolkit configured (`nvidia-smi` works inside a GPU container)
- HuggingFace account with an access token (for gated / private model downloads)
- Network access to Docker Hub and HuggingFace
- SGLang container image — see Instructions
- `git` — only for the optional benchmark and offline-inference scripts (see Ancillary files below); Steps 1–7 need no local files
- **DGX Station on Windows (WSL):** follow the [WSL2 prerequisites](https://nvidia.github.io/local-ai-inference-recipes/guides/container-prerequisites) guide first. It covers the Windows NVIDIA driver, Ubuntu on WSL2, Docker Engine, the NVIDIA Container Toolkit, and the `.wslconfig` memory and idle-timeout settings that WSL2 needs for large models

## Ancillary files

Steps 1–7 of the **Instructions** tab run entirely against the container and need nothing on the host. The two optional Python scripts live under `assets/` in this playbook and require cloning the repository (Instructions → Step 8):

| File | Purpose |
|------|---------|
| `assets/benchmark_multiturn.py` | Multi-turn throughput and prefix-cache benchmark (Instructions → Step 8) |
| `assets/offline-inference.py` | In-process SGLang Engine example, no server required; runs in the SGLang container (Instructions → Next steps) |

## Supported models

Use the matrices below to pick a model for your hardware platform. Full serve workflow is in the **Instructions** tab.

> [!NOTE]
> **Memory determines what you can run.** Large models need substantially more memory. If a model is not listed for your hardware platform, check whether it fits in available memory and try the base configuration in **Instructions**.

### DGX Spark

Models validated with SGLang on DGX Spark:

| Model | Quantization | HF Handle |
|-------|-------------|---------|
| **Nemotron-3-Nano-Omni-30B-A3B-Reasoning** | BF16 | [`nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`](https://huggingface.co/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16) |
| **GPT-OSS-20B** | MXFP4 | `openai/gpt-oss-20b` |
| **GPT-OSS-120B** | MXFP4 | `openai/gpt-oss-120b` |
| **Llama-3.1-8B-Instruct** | FP8 | `nvidia/Llama-3.1-8B-Instruct-FP8` |
| **Llama-3.1-8B-Instruct** | NVFP4 | `nvidia/Llama-3.1-8B-Instruct-FP4` |
| **Llama-3.3-70B-Instruct** | NVFP4 | `nvidia/Llama-3.3-70B-Instruct-FP4` |
| **Qwen3-8B** | FP8 / NVFP4 | `nvidia/Qwen3-8B-FP8` / `nvidia/Qwen3-8B-FP4` |
| **Qwen3-14B** | FP8 / NVFP4 | `nvidia/Qwen3-14B-FP8` / `nvidia/Qwen3-14B-FP4` |
| **Qwen3-32B** | NVFP4 | `nvidia/Qwen3-32B-FP4` |
| **Phi-4-multimodal-instruct** | FP8 / NVFP4 | `nvidia/Phi-4-multimodal-instruct-FP8` / `nvidia/Phi-4-multimodal-instruct-FP4` |
| **Phi-4-reasoning-plus** | FP8 / NVFP4 | `nvidia/Phi-4-reasoning-plus-FP8` / `nvidia/Phi-4-reasoning-plus-FP4` |

For NVFP4 models, add `--quantization modelopt_fp4` to the serve command. Certain models (for example Nemotron-3-Nano-Omni) may require extra flags from their HuggingFace model card.

### DGX Station

Starting points documented for SGLang on DGX Station (confirm memory headroom and SGLang build support before large downloads):

| Model | Role | HF Handle |
|-------|------|---------|
| **Qwen3-8B** | Default first-run (fast validation) | `Qwen/Qwen3-8B` |
| **Qwen3.6-35B-A3B** | MoE (~3B active); hybrid mamba/SSM — prefix-cache check in Instructions does not apply | `Qwen/Qwen3.6-35B-A3B` |
| **Qwen3.6-27B** | Dense Qwen3.6 | `Qwen/Qwen3.6-27B` |
| **Llama-3.3-70B-Instruct** | Gated on Hugging Face — accept license before download | `meta-llama/Llama-3.3-70B-Instruct` |
| **Qwen3.8-Flash-Next** | Large multimodal MoE, NVFP4, 133 GB of weights. Run on one GB300 at 262,144 context — see Instructions → Next steps → **Serve a larger model on DGX Station** | [`nvidia/Qwen3.8-Flash-Next-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) |
| **GLM-5.3-Flash** | Large multimodal MoE, NVFP4, 205 GB of weights. Run on one GB300 at 262,144 context — see the same section | [`nvidia/GLM-5.3-Flash-NVFP4`](https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4) |
| **DeepSeek-V4-Flash** | Large local MoE when memory allows | `deepseek-ai/DeepSeek-V4-Flash` |
| **DeepSeek-V4-Pro** | Larger V4 variant — only with sufficient memory and a supported SGLang build | `deepseek-ai/DeepSeek-V4-Pro` |

You may also use other Hugging Face text-generation or chat checkpoints that your SGLang build supports.

## Time & risk

- **Estimated time:** 30 MIN (longer on first run due to model download and CUDA-graph capture; larger MoE models can take 45–60 MIN)
- **Risk level:** Low
  - Model download may require HuggingFace authentication for gated models
- **Rollback:** Stop and remove the container to restore state (non-destructive)
- **Last Updated:** 12/12/2026
  - Added a larger-model walkthrough for DGX Station: Qwen3.8 Flash Next and GLM 5.3 Flash (NVFP4) on one GB300, with launch commands and measured startup time, memory, and throughput
  - The structured-output request in Step 7 and the benchmark's structured-output check now allow 2048 output tokens, so reasoning models finish the JSON
  - Added DGX Station on Windows (WSL): prerequisites, PowerShell request example, and WSL2 troubleshooting
  - The launch command selects the GB300 by UUID on multi-GPU Stations, keeps kernel-tuning results between runs, and enables `/metrics`; chat requests now report HTTP errors
  - Added expected output, disk-space requirements, a runnable offline-inference example, and a cleanup command that frees the cached weights; the benchmark no longer cuts reasoning models off at 128 tokens
  - Chat examples in Steps 5 and 6 now allow 2048 output tokens so reasoning models return an answer after their `<think>` text; Step 6 explains why `deepseek-ai/DeepSeek-V4-*` models report 0 cached tokens for the short example; the Supported Models resource opens the rendered page
  - Documented how to obtain the `assets/` scripts and defined the playbook root; cached-model cleanup now uses `sudo`
  - Replaced recipe-portal links with Supported models matrices (Spark + Station); removed Agent-ready Models tab

## Instructions

> [!NOTE]
> These instructions run SGLang in a container on **Linux** (DGX Spark and DGX Station) and on **DGX Station on Windows (WSL)**. Running SGLang on Windows without WSL is not covered.

> [!NOTE]
> **DGX Station on Windows (WSL).** Complete the [WSL2 prerequisites](https://nvidia.github.io/local-ai-inference-recipes/guides/container-prerequisites) first. They cover the Windows NVIDIA driver, Ubuntu on WSL2, Docker Engine, the NVIDIA Container Toolkit, and the WSL2 settings in `.wslconfig`. Then:
>
> - Run every command in this tab in your Ubuntu WSL2 terminal, not in PowerShell.
> - Keep that terminal open while the server runs. If WSL2 shuts down after its last session closes, `sglang-server` stops and its log ends with `SIGTERM received`. The prerequisites guide sets `vmIdleTimeout=-1` so that WSL2 does not stop the VM while the server is idle.
> - Apply the `.wslconfig` memory settings from the prerequisites guide before you load a large model. WSL2 uses only part of the system memory by default, and the guide's optional backing-page setting affects throughput.
> - Keep the model cache on the Ubuntu filesystem (the default `$HOME/.cache/huggingface`), not under `/mnt/c`. Loading weights from a Windows-mounted path is slow.
> - Windows forwards `localhost:30000` to WSL2, so Windows applications can call the API. Step 5 shows the request in PowerShell.

## Step 1. Set up Docker permissions

To manage containers without `sudo`, add your user to the `docker` group. Open a terminal and test Docker access:

```bash
docker ps
```

If you see a permission-denied error, add your user to the docker group (skip if it already works):

```bash
sudo usermod -aG docker $USER
newgrp docker
```

## Step 2. Set up environment variables

Pick a model for your hardware platform (see Overview → Supported models). Set these so the SGLang container can download and serve your model:

```bash
## HuggingFace token (required for gated / private models)
## Get a token from https://huggingface.co/settings/tokens
## Leave empty for public models such as Qwen/Qwen3-8B
export HF_TOKEN=""

## Model to serve (HuggingFace handle)
## Fast first-run validation default:
export MODEL_HANDLE="Qwen/Qwen3-8B"

## Maximum context length (prompt + output). Size to your workload and memory.
export MAX_MODEL_LEN=8192

## SGLang container image (CUDA 13.0 — required for Blackwell)
export SGLANG_IMAGE="lmsysorg/sglang:latest-cu130"
```

### Example model IDs (`MODEL_HANDLE`)

Use any Hugging Face text-generation or chat checkpoint your SGLang build supports. Common starting points:

| Model ID | Notes |
|----------|--------|
| `Qwen/Qwen3-8B` | **Default.** Dense 8B; fast warmup for validating the workflow end-to-end. |
| `Qwen/Qwen3.6-35B-A3B` | Qwen3.6 MoE (~3B active); strong quality per GPU hour. Hybrid mamba/SSM — prefix-cache validation in Step 6 does not apply (see note there). |
| `Qwen/Qwen3.6-27B` | Dense Qwen3.6; higher memory than the MoE row at equal batch settings. |
| `google/gemma-3-12b-it` / `google/gemma-3-27b-it` | Gemma 3 instruct variants. |
| `meta-llama/Llama-3.3-70B-Instruct` | Gated on Hugging Face — accept the license before download. |
| `deepseek-ai/DeepSeek-V2-Lite` | Small DeepSeek path used in Spark validation examples. |
| Spark NVFP4 / FP8 handles | See Overview → Supported models → DGX Spark (for example `nvidia/Qwen3-32B-FP4`); add `--quantization modelopt_fp4` for NVFP4. |

Heavyweight MoE (confirm SGLang version + memory before serving):

| Model ID | Notes |
|----------|--------|
| `nvidia/Qwen3.8-Flash-Next-NVFP4` | DGX Station. 133 GB download; run on one GB300 with the command in Next steps → **Serve a larger model on DGX Station**. |
| `nvidia/GLM-5.3-Flash-NVFP4` | DGX Station. 205 GB download; run on one GB300 with the command in the same section. |
| `deepseek-ai/DeepSeek-V4-Flash` | Large local MoE for high-memory hardware platforms; long download; may need lower `--mem-fraction-static` / `--context-length`. |
| `deepseek-ai/DeepSeek-V4-Pro` | Larger V4 variant — only with sufficient memory and a supported SGLang build. |

## Step 3. Pull the SGLang container image

The image takes about 56 GB on disk, and the default `Qwen/Qwen3-8B` model adds about 16 GB of weights in Step 4. Make sure at least 80 GB of disk space is free before you pull, so that the download has some headroom.

```bash
docker pull "$SGLANG_IMAGE"

## Optional: verify GPU access inside the image
docker run --rm --gpus all "$SGLANG_IMAGE" nvidia-smi
```

## Step 4. Start the SGLang server

### Hardware platform launch notes

Container flags differ slightly by hardware platform. `--gpus all` is correct on all supported hardware platforms. Apply the note for your hardware platform:

| Hardware platform | Launch notes |
|-------------------|--------------|
| **DGX Station** (Linux or Windows WSL) | Add `--ipc host` and `--cap-add SYS_NICE`. If the Station has more than one GPU, select the GB300 by UUID as shown below. Use `--attention-backend flashinfer` (required on GB300 / SM103). |
| **DGX Spark** | Unified memory (UMA). Prefer a slightly lower `--mem-fraction-static` (for example `0.75`) under memory pressure. If you hit memory issues even within capacity, flush the buffer cache (see Troubleshooting). |

### Select the GPU

The launch command exposes every GPU to the container with `--gpus all` and tells SGLang which one to use through `CUDA_VISIBLE_DEVICES`, which it reads from `SGLANG_CUDA_DEVICE`. This works on Linux and under WSL2, where Docker supports only `--gpus all` and cannot filter GPUs per device (see the [NVIDIA CUDA on WSL User Guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)).

On DGX Spark, or on a DGX Station whose only GPU is the GB300, use the first GPU:

```bash
export SGLANG_CUDA_DEVICE="0"
```

On a DGX Station with more than one GPU (for example an RTX PRO 6000 next to the GB300), select the GB300 by its UUID instead. GPU index numbers can differ between `nvidia-smi` and CUDA, so an index is not reliable there:

```bash
GB300_UUID="$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader |
  awk -F', *' '$2 ~ /GB300/ {print $1; exit}')"
: "${GB300_UUID:?GB300 not found}"
export SGLANG_CUDA_DEVICE="$GB300_UUID"
```

If the command reports `GB300 not found`, stop here. Run `nvidia-smi` to confirm the GB300 is visible, fix the problem, and rerun the command until `echo "$GB300_UUID"` prints a UUID. The other GPUs stay visible to tools such as `nvidia-smi` inside the container, but SGLang uses only the selected one.

### Base configuration (most models)

Recommended starting point for any model that fits in memory on a single node:

```bash
docker run -d \
  --name sglang-server \
  --gpus all \
  -e CUDA_VISIBLE_DEVICES="${SGLANG_CUDA_DEVICE:-0}" \
  --ipc host \
  --cap-add SYS_NICE \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p 30000:30000 \
  -e HF_TOKEN="$HF_TOKEN" \
  -v "$HOME/.cache/huggingface/hub:/root/.cache/huggingface/hub" \
  -v "$HOME/.cache/sglang:/root/.cache/sglang" \
  "$SGLANG_IMAGE" \
  sglang serve --model-path "$MODEL_HANDLE" \
    --host 0.0.0.0 \
    --port 30000 \
    --context-length $MAX_MODEL_LEN \
    --mem-fraction-static 0.85 \
    --attention-backend flashinfer \
    --enable-cache-report \
    --enable-metrics \
    --trust-remote-code
```

Settings used:

- `-e CUDA_VISIBLE_DEVICES="${SGLANG_CUDA_DEVICE:-0}"` — the GPU selection from **Select the GPU** above; it falls back to the first GPU when `SGLANG_CUDA_DEVICE` is not set.
- `-v "$HOME/.cache/huggingface/hub:..."` — keeps downloaded weights on the host so that later starts do not download them again.
- `-v "$HOME/.cache/sglang:..."` — keeps SGLang's kernel-tuning results (FlashInfer autotune) on the host. Without it, every new container repeats the tuning pass, which takes about three minutes on GB300.
- `--context-length` — maximum context length per request; larger values reserve more memory for the KV cache.
- `--mem-fraction-static` — fraction of GPU memory reserved for weights and KV cache. Use `0.85` as a starting point; lower toward `0.7–0.75` on unified-memory hardware or when hitting OOM.
- `--attention-backend flashinfer` — validated attention backend for Blackwell. Prefer this over auto-selected backends that fail CUDA-graph capture on GB300.
- `--enable-cache-report` — populates `usage.prompt_tokens_details.cached_tokens` in OpenAI-style responses for prefix-cache checks.
- `--enable-metrics` — serves Prometheus metrics at `/metrics`, which the optional benchmark in Step 8 reads for cache statistics.
- `--cap-add SYS_NICE` — allows NUMA affinity; avoids repeated permission warnings in logs.
- `--trust-remote-code` — required for some model families with custom modeling code.

**NVFP4 models (Spark-validated NVIDIA FP4 checkpoints):** add `--quantization modelopt_fp4` to the `sglang serve` arguments.

### Watch startup

```bash
docker logs -f sglang-server
```

Expected output includes model download (first run), kernel tuning (first run), CUDA-graph capture, then readiness messages. The server is ready when the log shows lines like these (timestamps and sizes vary):

```text
[2026-12-13 03:06:17 PID177] Load weight end. elapsed=135.62 s, type=Qwen3ForCausalLM, avail mem=228.61 GB, mem usage=15.27 GB.
[2026-12-13 03:09:15 PID177] FlashInfer autotune completed.
[2026-12-13 03:09:40] INFO:     Uvicorn running on http://0.0.0.0:30000 (Press CTRL+C to quit)
[2026-12-13 03:09:56] The server is fired up and ready to roll!
```

Press `Ctrl+C` to stop following the log; the server keeps running.

Or wait for the health endpoint:

```bash
timeout 7200 bash -c 'until curl -sf http://localhost:30000/health > /dev/null 2>&1; do sleep 10; done' \
  || { echo "Server failed to start within 7200s"; docker logs sglang-server | tail -50; exit 1; }
```

> [!NOTE]
> First launch downloads weights, tunes kernels, and captures CUDA graphs. Plan for ~10–15 min for `Qwen/Qwen3-8B` on high-bandwidth hardware and up to 45–60+ min on unified-memory platforms (or longer for large MoE models) before `/health` responds. Later starts reuse the cached weights and tuning results and take about one to two minutes for `Qwen/Qwen3-8B`.

## Step 5. Test the API

Send a chat completion request:

```bash
curl --fail-with-body -sS http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$MODEL_HANDLE"'",
    "messages": [{"role": "user", "content": "Explain quantum computing in simple terms."}],
    "max_tokens": 2048
  }'
```

The response should contain a `choices` array with the model's answer and `"finish_reason": "stop"`. Shortened example for `Qwen/Qwen3-8B` (the text and token counts vary):

```text
{"id":"...","object":"chat.completion","model":"Qwen/Qwen3-8B","choices":[{"index":0,"message":{"role":"assistant","content":"<think>\nOkay, so I need to explain quantum computing in simple terms. ...\n</think>\n\nQuantum computing is ..."},"finish_reason":"stop"}],"usage":{"prompt_tokens":16,"total_tokens":1411,"completion_tokens":1395,"prompt_tokens_details":{"cached_tokens":0}}}
```

With `--fail-with-body`, an HTTP error from the server is reported by `curl` (for example `curl: (22) The requested URL returned error: 400`) together with the server's error message, instead of passing silently. The chat requests in Steps 5–7 all use it.

**From Windows PowerShell (DGX Station on Windows).** In PowerShell, `curl` is an alias for `Invoke-WebRequest`, so the command above fails there with `Cannot bind parameter 'Headers'`. Run the `curl` commands in your Ubuntu WSL2 terminal, or send the request from PowerShell with `Invoke-RestMethod` (replace the model with your `MODEL_HANDLE` value):

```powershell
(Invoke-RestMethod -Uri http://localhost:30000/v1/chat/completions -Method Post -ContentType "application/json" -Body '{"model":"Qwen/Qwen3-8B","messages":[{"role":"user","content":"Explain quantum computing in simple terms."}],"max_tokens":2048}').choices[0].message.content
```

For a quick check from PowerShell, `curl.exe -sf http://localhost:30000/health` calls the real `curl` program instead of the alias.

Reasoning models, such as the Qwen3 and Qwen3.6 families and `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16`, write their reasoning inside `<think>` tags before the answer, and that text counts toward `max_tokens`. The chat examples in Steps 5 and 6 allow 2048 output tokens so that the answer follows the reasoning. If a response ends with `"finish_reason": "length"` before the answer appears, raise `max_tokens`. With a model whose chat template supports it, such as `Qwen/Qwen3-8B`, you can skip the reasoning instead by adding `"chat_template_kwargs": {"enable_thinking": false}` to the request body.

Optional native `/generate` check:

```bash
curl -f -X POST http://localhost:30000/generate \
  -H "Content-Type: application/json" \
  -d '{
      "text": "What does NVIDIA love?",
      "sampling_params": {
          "temperature": 0.7,
          "max_new_tokens": 100
      }
  }'
```

## Step 6. Multi-turn conversation with prefix caching

SGLang's RadixAttention caches KV entries for processed tokens. Follow-up messages that share the same conversation prefix reuse those entries and skip repeated prefill for previously seen tokens.

```bash
## Turn 1
curl --fail-with-body -sS http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$MODEL_HANDLE"'",
    "messages": [
      {"role": "system", "content": "You are an expert physics tutor who explains concepts clearly and concisely. You use real-world analogies and everyday examples to make abstract ideas concrete. When answering, first state the key concept in one sentence, then give a short explanation with an example."},
      {"role": "user", "content": "What is the difference between speed and velocity?"}
    ],
    "max_tokens": 2048
  }' | python3 -m json.tool

## Turn 2 — extends the same conversation
curl --fail-with-body -sS http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$MODEL_HANDLE"'",
    "messages": [
      {"role": "system", "content": "You are an expert physics tutor who explains concepts clearly and concisely. You use real-world analogies and everyday examples to make abstract ideas concrete. When answering, first state the key concept in one sentence, then give a short explanation with an example."},
      {"role": "user", "content": "What is the difference between speed and velocity?"},
      {"role": "assistant", "content": "Speed is a scalar quantity that measures how fast an object moves, while velocity is a vector quantity that includes both speed and direction. For example, a car driving at 60 km/h has a speed of 60 km/h regardless of where it is headed. But if that car is driving 60 km/h north, that is its velocity — change direction to south and the velocity changes even though the speed stays the same."},
      {"role": "user", "content": "Can you give me another example that shows why the distinction matters in real physics problems?"}
    ],
    "max_tokens": 2048
  }' | python3 -m json.tool
```

Check cache reuse in the server logs:

```bash
docker logs sglang-server 2>&1 | grep "cached-token" | tail -10
```

Look for `#cached-token` values greater than 0 on later turns. Treat that as the primary signal of prefix caching; wall-clock `curl` latency alone can be misleading. For `Qwen/Qwen3-8B`, the last two lines look like this: Turn 2 reuses the 73 prompt tokens of Turn 1 and prefills only the 115 new ones.

```text
[2026-12-13 03:10:42 PID177] Prefill batch, #new-seq: 1, #new-token: 72, #cached-token: 1, token usage: 0.00, #running-req: 0, #queue-req: 0, #pending-token: 0, cuda graph: True, input throughput (token/s): 3.45
[2026-12-13 03:10:44 PID177] Prefill batch, #new-seq: 1, #new-token: 115, #cached-token: 73, token usage: 0.00, #running-req: 0, #queue-req: 0, #pending-token: 0, cuda graph: True, input throughput (token/s): 54.68
```

> [!NOTE]
> **This prefix-cache check does not apply to hybrid mamba/SSM models** such as `Qwen/Qwen3.6-35B-A3B`. Cross-request prefix reuse is skipped for these architectures and `#cached-token` / `cached_tokens` stay **0** even when radix cache is enabled. To validate prefix caching, use a standard-attention model such as `Qwen/Qwen3-8B`.

> [!NOTE]
> **`deepseek-ai/DeepSeek-V4-*` models reuse prefixes in whole 256-token pages.** SGLang serves these hybrid sliding-window models with a 256-token cache page, and the conversation above shares fewer than 256 prompt tokens, so `#cached-token` and `cached_tokens` stay **0** for it. That is expected, not a caching fault. To see reuse on these models, share a prefix longer than 256 tokens (for example a long system prompt) and expect `#cached-token` in multiples of 256, or validate with a standard-attention model such as `Qwen/Qwen3-8B`.

## Step 7. Structured JSON output

Generate a schema-constrained response:

```bash
curl --fail-with-body -sS http://localhost:30000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "'"$MODEL_HANDLE"'",
    "messages": [
      {"role": "user", "content": "List three programming languages with their primary use case and year created."}
    ],
    "max_tokens": 2048,
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "languages",
        "schema": {
          "type": "object",
          "properties": {
            "languages": {
              "type": "array",
              "items": {
                "type": "object",
                "properties": {
                  "name": {"type": "string"},
                  "primary_use": {"type": "string"},
                  "year_created": {"type": "integer"}
                },
                "required": ["name", "primary_use", "year_created"]
              }
            }
          },
          "required": ["languages"]
        }
      }
    }
  }' | python3 -m json.tool
```

Parse `choices[0].message.content` — it should be well-formed JSON matching the schema. Example content (the languages the model picks vary):

```text
{"languages": [{"name": "Python", "primary_use": "Data analysis, machine learning, and web development", "year_created": 1991}, {"name": "Java", "primary_use": "Enterprise applications, Android app development", "year_created": 1995}, {"name": "JavaScript", "primary_use": "Web development (front-end and back-end)", "year_created": 1995}]}
```

## Step 8. (Optional) Benchmark multi-turn throughput

This step uses `assets/benchmark_multiturn.py`, which ships with this playbook. Steps 1–7 run entirely in the container, so clone the playbook repository now if you have not already:

```bash
git clone https://github.com/NVIDIA/dgx-spark-playbooks
cd dgx-spark-playbooks/nvidia/playbook-sglang
```

That directory — the one containing `assets/` — is the **playbook root** for the commands below. Run them from there, in a shell where `MODEL_HANDLE` is exported (re-export it as in Step 2 if you opened a new terminal):

```bash
sudo apt update && sudo apt install -y python3-venv
python3 -m venv .venv && source .venv/bin/activate
pip install requests

python3 assets/benchmark_multiturn.py \
  --base-url http://localhost:30000 \
  --model "$MODEL_HANDLE" \
  --num-conversations 20 \
  --turns-per-conversation 5 \
  --cache-detail-file ./sglang_benchmark_cache_details.log
```

Each turn allows 1024 output tokens by default, and the script sends only the answer, not the `<think>` text, back in later turns. A reply that stops at the limit with no `<think>` tag, on a server without `--reasoning-parser`, cannot be told apart from unfinished reasoning, so the script sends `(no answer)` for that turn instead and counts the turn in its warning. With `--reasoning-parser`, the script keeps the partial answer. If the summary warns that turns stopped at the limit, raise `--max-tokens`; later prompt and cache figures then describe complete answers. To measure throughput without reasoning text on a model whose chat template supports it, such as `Qwen/Qwen3-8B`, add `--disable-thinking`.

Example result for `Qwen/Qwen3-8B` on a DGX Station (your numbers vary with hardware, model, and load). `Med cached prefill` rises with each turn because every turn reuses the conversation so far:

```text
--- Results (36.2s total) ---

Total tokens: 101,883 (42,075 prompt + 59,808 completion)
Throughput: 2813 tok/s

Turn   Median wall    P90 wall       Med prompt tok   Med cached prefill   N
----------------------------------------------------------------------------------
  1         1.648s        1.942s   28               27                   20
  2         2.096s        2.466s   176              80                   20
  3         2.694s        3.252s   345              176                  20
  4         2.718s        3.702s   626              345                  20
  5         2.701s        3.881s   915              626                  20
```

The run ends with a structured-output check and a short list of cache metrics read from `/metrics`, such as `sglang:cache_hit_rate` and `sglang:cached_tokens_total`. The full `/server_info` and `/metrics` responses are in the `--cache-detail-file`. The metrics are present only when the server runs with `--enable-metrics`, as in Step 4.

To isolate prefix-cache behavior from multi-client contention, rerun with `--num-conversations 1`. Always correlate with `docker logs` (`#cached-token` lines).

## Step 9. Stop the container

```bash
docker stop sglang-server
docker rm sglang-server
```

Optionally remove the cached model, the kernel-tuning cache, and the image. If you plan to run the offline-inference example in **Next steps**, do that first, because it needs the image and the cached model.

Remove the model with the Hugging Face CLI from the container, before you remove the image. The weights are stored in `$HOME/.cache/huggingface/hub/blobs`, and the `models--<org>--<model>` folder holds only links to them, so deleting that folder by hand does not free the disk space:

```bash
docker run --rm \
  -v "$HOME/.cache/huggingface/hub:/root/.cache/huggingface/hub" \
  "$SGLANG_IMAGE" \
  hf cache rm "model/$MODEL_HANDLE" --yes
```

The command reports how much space it freed (about 16 GB for `Qwen/Qwen3-8B`). Then remove the tuning cache, which the container created as root, and the image:

```bash
sudo rm -rf "$HOME/.cache/sglang"
docker rmi "$SGLANG_IMAGE"
```

## Next steps

- **More models:** see Overview → Supported models
- **Larger models on DGX Station:** serve Qwen3.8 Flash Next or GLM 5.3 Flash on one GB300. See below.
- **Production:** tune `--mem-fraction-static`, `--context-length`, and concurrency for your workload
- **Offline inference:** `assets/offline-inference.py` loads a model with the in-process SGLang Engine and answers one prompt, with no HTTP server. See below.

### Run the offline-inference example

The script needs the `sglang` package, so run it in the SGLang container, not on the host. Stop the server first (Step 9), because it holds most of the GPU memory. Run the command from the playbook root (clone the repository as shown in Step 8), in a shell where the Step 2 variables and `SGLANG_CUDA_DEVICE` are set:

```bash
docker run --rm \
  --gpus all \
  -e CUDA_VISIBLE_DEVICES="${SGLANG_CUDA_DEVICE:-0}" \
  --ipc host \
  --cap-add SYS_NICE \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -e HF_TOKEN="$HF_TOKEN" \
  -v "$HOME/.cache/huggingface/hub:/root/.cache/huggingface/hub" \
  -v "$HOME/.cache/sglang:/root/.cache/sglang" \
  -v "$PWD/assets:/playbook-assets:ro" \
  "$SGLANG_IMAGE" \
  python3 /playbook-assets/offline-inference.py --model "$MODEL_HANDLE"
```

With the weights and tuning results already cached, the run takes one to two minutes and prints log output while the model loads. It ends with the prompt and the model's answer:

```text
Prompt: Explain in two sentences what a KV cache does in LLM inference.
Output: A KV cache in LLM inference stores the keys and values of attention mechanisms from previous time steps to avoid redundant computation. This allows the model to efficiently generate the next token by reusing previously computed information, improving both speed and memory efficiency.
```

The script uses `--attention-backend flashinfer` and `--mem-fraction-static 0.85` by default, as in Step 4. On DGX Spark under memory pressure, add `--mem-fraction-static 0.75`. Use `--prompt` and `--max-new-tokens` to change the request.

### Serve a larger model on DGX Station

The default `Qwen/Qwen3-8B` confirms the workflow in a few minutes, but its weights take only about 15 GB of the GB300's 256 GB. This section serves two current large open models whose weights alone need 74 GB and 177 GB of GPU memory. Both are NVFP4 checkpoints published by NVIDIA, and both ran on one GB300 with the container image from Step 2:

| Model | `MODEL_HANDLE` | Download | Weights in GPU memory |
|-------|----------------|----------|-----------------------|
| **Qwen3.8 Flash Next** | [`nvidia/Qwen3.8-Flash-Next-NVFP4`](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | 133 GB | 74 GB |
| **GLM 5.3 Flash** | [`nvidia/GLM-5.3-Flash-NVFP4`](https://huggingface.co/nvidia/GLM-5.3-Flash-NVFP4) | 205 GB | 177 GB |

Before you start:

- Run the commands in a shell where `HF_TOKEN` and `SGLANG_IMAGE` (Step 2) and `SGLANG_CUDA_DEVICE` (Step 4 → **Select the GPU**) are set. On a Station with more than one GPU, select the GB300 by UUID as shown there; these commands were run on the GB300 only.
- Only one of these servers fits on the GPU at a time. Stop and remove the running server first (Step 9, first command).
- Check the free disk space with `df -h "$HOME"`. Besides the image, you need about 135 GB for Qwen3.8 Flash Next or about 210 GB for GLM 5.3 Flash.
- Use the `-NVFP4` handles above. The `-FP4-Local` builds of these models are made for the vLLM containers named on their model cards, and `nvidia/GLM-5.3-Flash-FP4-Local` does not load in this SGLang image.

Set the model, then download its weights before you start the server. A separate download keeps the long transfer apart from the server start, and you can rerun the command to resume an interrupted download:

```bash
## Choose one model
export MODEL_HANDLE="nvidia/Qwen3.8-Flash-Next-NVFP4"
## export MODEL_HANDLE="nvidia/GLM-5.3-Flash-NVFP4"
export MAX_MODEL_LEN=262144

docker run --rm \
  -e HF_TOKEN="$HF_TOKEN" \
  -v "$HOME/.cache/huggingface/hub:/root/.cache/huggingface/hub" \
  "$SGLANG_IMAGE" \
  hf download "$MODEL_HANDLE"
```

The download time depends on your connection: at 130 MB/s, expect about 17 minutes for Qwen3.8 Flash Next and 26 minutes for GLM 5.3 Flash. Then start the server with the command for your model.

**Qwen3.8 Flash Next**

```bash
docker run -d \
  --name sglang-server \
  --gpus all \
  -e CUDA_VISIBLE_DEVICES="${SGLANG_CUDA_DEVICE:-0}" \
  --ipc host \
  --cap-add SYS_NICE \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p 30000:30000 \
  -e HF_TOKEN="$HF_TOKEN" \
  -v "$HOME/.cache/huggingface/hub:/root/.cache/huggingface/hub" \
  -v "$HOME/.cache/sglang:/root/.cache/sglang" \
  "$SGLANG_IMAGE" \
  sglang serve --model-path "$MODEL_HANDLE" \
    --host 0.0.0.0 \
    --port 30000 \
    --quantization modelopt_fp4 \
    --context-length $MAX_MODEL_LEN \
    --mem-fraction-static 0.85 \
    --reasoning-parser qwen3 \
    --enable-cache-report \
    --enable-metrics \
    --trust-remote-code
```

**GLM 5.3 Flash**

```bash
docker run -d \
  --name sglang-server \
  --gpus all \
  -e CUDA_VISIBLE_DEVICES="${SGLANG_CUDA_DEVICE:-0}" \
  --ipc host \
  --cap-add SYS_NICE \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p 30000:30000 \
  -e HF_TOKEN="$HF_TOKEN" \
  -v "$HOME/.cache/huggingface/hub:/root/.cache/huggingface/hub" \
  -v "$HOME/.cache/sglang:/root/.cache/sglang" \
  "$SGLANG_IMAGE" \
  sglang serve --model-path "$MODEL_HANDLE" \
    --host 0.0.0.0 \
    --port 30000 \
    --quantization modelopt_fp4 \
    --kv-cache-dtype fp8_e4m3 \
    --context-length $MAX_MODEL_LEN \
    --mem-fraction-static 0.85 \
    --reasoning-parser glm45 \
    --tool-call-parser glm47 \
    --enable-cache-report \
    --enable-metrics \
    --trust-remote-code
```

How these commands differ from the base configuration in Step 4:

- `--quantization modelopt_fp4` — loads the NVFP4 weights.
- No `--attention-backend` — SGLang selects the attention kernels these architectures need (`triton` for Qwen3.8 Flash Next, `dsa` for GLM 5.3 Flash).
- `--reasoning-parser` — returns the model's reasoning in `reasoning_content` and the answer in `content`.
- `--kv-cache-dtype fp8_e4m3` and `--tool-call-parser glm47` (GLM 5.3 Flash) — from the SGLang command on the model card. The FP8 KV cache holds 3.2 million tokens in 18 GB.
- `--context-length 262144` — both models accept longer prompts than the 8,192 tokens used for the default model. GLM 5.3 Flash supports up to 1 million tokens; a longer context reserves more memory.

The first start is much longer than for the default model, so wait with a longer timeout:

```bash
timeout 3600 bash -c 'until curl -sf http://localhost:30000/health > /dev/null 2>&1; do sleep 10; done' \
  || { echo "Server not ready after 3600s"; docker logs sglang-server | tail -50; false; }
```

With the weights downloaded, the first start took 22 minutes for Qwen3.8 Flash Next and 19 minutes for GLM 5.3 Flash. Most of that time is kernel tuning and CUDA-graph capture, and `docker logs -f sglang-server` shows the progress.

Then run Steps 5 to 8 unchanged; they read the model name from `MODEL_HANDLE`. Two results differ from the default model:

- **Step 6:** the short conversation reports `#cached-token: 0` for both models. They are hybrid architectures that reuse prefixes in whole pages of 64 tokens (Qwen3.8 Flash Next) or 256 tokens (GLM 5.3 Flash), so a prefix this short is not reused. The Step 8 benchmark builds longer conversations and shows the reuse in its `Med cached prefill` column.
- **Step 8:** `--disable-thinking` works for Qwen3.8 Flash Next. The GLM 5.3 Flash chat template has no such switch, so the option has no effect there.

Results measured on a DGX Station (one GB300, Linux) with SGLang 1.0.0. Your numbers vary with load, prompts, and SGLang version:

| Measurement | Qwen3.8 Flash Next | GLM 5.3 Flash | `Qwen/Qwen3-8B` (default) |
|-------------|--------------------|---------------|---------------------------|
| Weights in GPU memory | 74 GB | 177 GB | 15 GB |
| GPU memory in use while serving (`nvidia-smi`, of 256,703 MiB) | 232,234 MiB | 226,944 MiB | — |
| KV cache capacity at `--mem-fraction-static 0.85` | 2.58 million tokens | 3.25 million tokens | — |
| First start | 22 min after the download | 19 min after the download | 7 min including the download |
| One request: time to first token | 0.10 s | 0.06 s | — |
| One request: output speed | 255 tokens/s | 172 tokens/s | — |
| Step 8 benchmark, 20 conversations × 5 turns | 1,584 tokens/s | 1,335 tokens/s | 2,813 tokens/s |
| Step 8 benchmark with `--disable-thinking` | 2,568 tokens/s | no effect | 4,183 tokens/s |
| Step 8 benchmark, 64 conversations (`--num-conversations 64 --max-workers 64 --disable-thinking`) | 5,644 tokens/s | — | — |

How to read the table:

- The weights row is the `mem usage` value in the `Load weight end` log line. `nvidia-smi` shows most of the GPU in use for both models because `--mem-fraction-static 0.85` reserves the memory that the weights do not need for the KV cache. That cache is what lets one GB300 hold millions of tokens of conversation history next to the model.
- The one-request rows come from a single streaming chat request that generated up to 1,024 tokens. The benchmark rows count prompt and completion tokens together, as the Step 8 script reports them.
- For GLM 5.3 Flash at this context length, SGLang runs up to 7 requests at a time (`max_running_requests=7` in the startup log) and queues the rest, so adding conversations beyond that does not raise its throughput.

When you are done, stop the server and free the disk space with the Step 9 commands. `hf cache rm "model/$MODEL_HANDLE" --yes` removes the model that `MODEL_HANDLE` currently names.

## Troubleshooting

## Common issues

The **Hardware platform** column shows where an issue is most relevant. "All hardware platforms" applies to every platform listed in this playbook.

| Symptom | Hardware platform | Cause | Fix |
|---------|-------------------|-------|-----|
| "permission denied" when running docker | All hardware platforms | User not in docker group | Run `sudo usermod -aG docker $USER && newgrp docker` |
| Container fails to start with GPU error | All hardware platforms | NVIDIA Container Toolkit not configured | Run `nvidia-ctk runtime configure --runtime=docker` and restart Docker |
| HuggingFace authentication failure, gated model access denied, or model download hangs/fails | All hardware platforms | Missing/invalid token, restricted model access, or network issue | Export `HF_TOKEN` before running docker; regenerate your [HuggingFace token](https://huggingface.co/docs/hub/en/security-tokens) and request access to the [gated model](https://huggingface.co/docs/hub/en/models-gated) if needed |
| CUDA out of memory / server exits with OOM | All hardware platforms | Model or context too large for available memory | Lower `--mem-fraction-static` (for example `0.7`) and/or reduce `--context-length` |
| Server not responding on port 30000 / connection refused | All hardware platforms | Server still loading, or port already in use | Check `docker logs sglang-server`; wait for readiness; or use `-p 30001:30000` if the port is busy |
| `json_schema` response_format returns error | All hardware platforms | Container image missing schema-constrained decoding support | Use `lmsysorg/sglang:latest-cu130` |
| Slow first request after server start | All hardware platforms | Kernel JIT + CUDA-graph capture | Wait for the ready message in logs; subsequent requests are fast |
| Chat response contains only `<think>` text, or stops with `"finish_reason": "length"` before the answer | All hardware platforms | A reasoning model spent the whole `max_tokens` budget on its reasoning | Raise `max_tokens` (Steps 5 and 6 use 2048). With a chat template that supports it, such as Qwen3, add `"chat_template_kwargs": {"enable_thinking": false}` to the request to skip reasoning |
| `#cached-token` stays 0 for the Step 6 conversation on `deepseek-ai/DeepSeek-V4-*` | All hardware platforms | SGLang caches prefixes for these hybrid sliding-window models in whole 256-token pages, and the Step 6 conversation shares fewer than 256 prompt tokens | Expected. Share a prefix longer than 256 tokens to see `#cached-token` rise in multiples of 256, or validate prefix caching with a standard-attention model such as `Qwen/Qwen3-8B` |
| `Med cached prefill` / `cached_tokens` is `n/a` or 0 unexpectedly | All hardware platforms | Cache report not enabled, or hybrid mamba/SSM model | Add `--enable-cache-report`; for mamba/SSM models (for example Qwen3.6-35B-A3B), zero cached tokens across requests is expected — validate with a standard-attention model |
| `python3: can't open file 'assets/benchmark_multiturn.py': [Errno 2] No such file or directory` | All hardware platforms | Playbook repository not cloned, or command not run from the playbook root | Clone the repository and `cd` into `nvidia/playbook-sglang` (the directory containing `assets/`) as shown in Instructions → Step 8 |
| Disk space is not freed after deleting a `models--<org>--<model>` folder from `$HOME/.cache/huggingface/hub` | All hardware platforms | The weights are stored in `hub/blobs`; the model folder holds only links to them | Remove a model with `hf cache rm "model/$MODEL_HANDLE" --yes` in the container, as shown in Instructions → Step 9. If the model folder is already deleted, the weights are left unreferenced. `hf cache prune` deletes them, but it works on the whole cache: it also removes unreferenced weights, detached revisions, and incomplete downloads of every other model. Run the same `docker run` command with `hf cache prune --dry-run` to review what it would delete, then with `hf cache prune --yes` |
| `rm: cannot remove '.../.cache/huggingface/hub/...': Permission denied`, or the same for `.cache/sglang` | All hardware platforms | The container writes to the mounted cache folders as root, so the files are root-owned | Remove models with the `hf cache rm` command in Instructions → Step 9, which runs as root in the container. Remove the tuning cache with `sudo rm -rf "$HOME/.cache/sglang"` |
| `/metrics` returns HTTP 404, or the Step 8 benchmark prints `/metrics returned HTTP 404` | All hardware platforms | The server was started without `--enable-metrics` | Stop and remove the container (Step 9), then start it again with the Step 4 command, which includes `--enable-metrics` |
| Server exits while loading weights with `AssertionError` in `load_row_parallel_weight`, or `ValueError: Unable to find matching target ... in the compressed-tensors config` | DGX Station | The checkpoint is a build that this SGLang image does not load, such as `nvidia/GLM-5.3-Flash-FP4-Local` (made for the vLLM containers on its model card) or a `compressed-tensors` NVFP4 build | Use the `-NVFP4` handles in Instructions → Next steps → **Serve a larger model on DGX Station**, for example `nvidia/GLM-5.3-Flash-NVFP4`, with `--quantization modelopt_fp4` |
| The Step 8 benchmark prints `Valid JSON: No` in its structured-output test and exits with status 1 | All hardware platforms | The model's reply was not complete JSON. For a reasoning model, the usual cause is that it used the output-token limit before it finished | If the next line says the reply stopped at the token limit, rerun with a higher `--max-tokens`, for example `--max-tokens 4096`. Otherwise the next line shows the reply the model returned; check it and the server log |
| The Step 8 benchmark warns that turns stopped at `--max-tokens` | All hardware platforms | A reasoning model spent the turn's output-token limit on its reasoning | Rerun with a higher `--max-tokens`, or add `--disable-thinking` for a chat template that supports it, such as Qwen3 |
| `ModuleNotFoundError: No module named 'sglang'` when running `assets/offline-inference.py` | All hardware platforms | The script was run on the host; the `sglang` package is installed in the container | Run it with the `docker run` command in Instructions → Next steps |
| `device >= 0 && device < num_gpus INTERNAL ASSERT FAILED` | DGX Station | The GPU selected with `CUDA_VISIBLE_DEVICES` does not exist | Set `SGLANG_CUDA_DEVICE` again as shown in Instructions → Step 4 (Select the GPU): the GB300 UUID if there is more than one GPU, or `0` if there is only one |
| PowerShell reports `Cannot bind parameter 'Headers'` for a `curl` command | DGX Station (Windows WSL) | `curl` is a PowerShell alias for `Invoke-WebRequest` | Run the command in the Ubuntu WSL2 terminal, or use `Invoke-RestMethod` or `curl.exe` as shown in Instructions → Step 5 |
| The server stops shortly after you close the Ubuntu WSL2 terminal, and `docker logs sglang-server` ends with `SIGTERM received` | DGX Station (Windows WSL) | WSL2 shut down after its last session closed | Keep an Ubuntu WSL2 terminal open while the server runs, and set `vmIdleTimeout=-1` in `.wslconfig` as described in the [WSL2 prerequisites](https://nvidia.github.io/local-ai-inference-recipes/guides/container-prerequisites). Then start the server again with `docker start sglang-server` |
| Model loading is unusually slow, or WSL2 runs out of memory with a large model | DGX Station (Windows WSL) | The model cache is on a Windows-mounted path such as `/mnt/c`, or WSL2 is using its default memory limit | Keep `$HOME/.cache/huggingface` on the Ubuntu filesystem and raise `memory` in `.wslconfig` as described in the [WSL2 prerequisites](https://nvidia.github.io/local-ai-inference-recipes/guides/container-prerequisites), then run `wsl --shutdown` in PowerShell and reopen Ubuntu. `wsl --shutdown` also stops the server, so start it again with `docker start sglang-server` and wait for the health check in Instructions → Step 4 |
| `RuntimeError: ... buildNdTmaDescriptor ... Check failed: false` during CUDA-graph capture | DGX Station | Default `trtllm_mha` attention backend incompatible with GB300 / SM103 | Pass `--attention-backend flashinfer` |
| `AssertionError: FlashAttention v3 Backend requires SM>=80 and SM<=90` | DGX Station | `--attention-backend fa3` on Blackwell SM103 | Use `--attention-backend flashinfer` |
| `User lacks permission to set NUMA affinity` warning | DGX Station | Docker dropped `SYS_NICE` | Add `--cap-add SYS_NICE` to `docker run` |
| Memory pressure within capacity | DGX Spark | UMA buffer cache not released | See UMA note below |
| `deepseek-ai/DeepSeek-V4-*` fails to load | DGX Station | Unsupported in this SGLang build or insufficient memory | Check [SGLang docs](https://docs.sglang.io/) for model support; try Flash before Pro; lower `--mem-fraction-static` and `--context-length` |

> [!NOTE]
> **Unified memory (UMA).** On hardware platforms with unified memory, GPU and CPU share memory dynamically. Some applications have not yet been updated for UMA, so you may hit memory issues even within capacity. If that happens, manually flush the buffer cache:
>
> ```bash
> sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
> ```

> [!NOTE]
> **Monitoring GPU memory with UMA.** Because of unified memory, `nvidia-smi --query-gpu` memory fields may report `N/A`. Use plain `nvidia-smi` instead.

> [!NOTE]
> On DGX Station the GB300 may be at device `0` or `1` depending on configuration, so the Instructions select it by UUID rather than by index. List the GPUs with `nvidia-smi --query-gpu=index,uuid,name --format=csv,noheader`.
