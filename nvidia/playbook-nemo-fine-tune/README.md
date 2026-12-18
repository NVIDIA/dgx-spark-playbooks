# Fine-Tune with NVIDIA NeMo

> Hugging Face model training from single-GPU to multi-node jobs

## Table of Contents

- [Overview](#overview)
- [Instructions](#instructions)
  - [6.1. Llama 3.1 8B LoRA fine-tuning example](#61-llama-31-8b-lora-fine-tuning-example)
  - [6.2. Llama 3.3 70B QLoRA fine-tuning example](#62-llama-33-70b-qlora-fine-tuning-example)
  - [6.3. Qwen3 8B LoRA fine-tuning example](#63-qwen3-8b-lora-fine-tuning-example)
- [Troubleshooting](#troubleshooting)

---

## Overview

## Basic idea

NVIDIA NeMo AutoModel provides GPU-accelerated, end-to-end fine-tuning for Hugging Face large language models and vision-language models with native PyTorch support. You can start training without conversion delays, using optimized kernels and memory-efficient recipes from a single GPU through distributed setups.

## What you'll accomplish

You'll set up a fine-tuning environment for large language models (about 1–70B parameters) and vision-language models using NeMo AutoModel on your hardware platform. By the end, you'll have a working Docker-based installation that supports parameter-efficient fine-tuning (PEFT), supervised fine-tuning (SFT), and related training workflows with FP8 precision options, while staying compatible with the Hugging Face ecosystem.

## What to know before starting

**Required:**

- Working in Linux terminal environments and SSH connections
- Basic understanding of Python virtual environments and package management
- Familiarity with GPU computing concepts and CUDA toolkit usage
- Experience with containerized workflows and Docker operations
- Understanding of machine learning model training and fine-tuning concepts

**Optional:**

- Experience with distributed training configurations on multi-node capable hardware

## Supported hardware platforms

Use the matrix below to confirm your hardware platform, recommended default local settings, and whether multi-node applies.

| Hardware platform | OS | Memory | Recommended default local settings | Multi-node capable hardware |
| :---- | :---- | :---- | :---- | :---- |
| **DGX Spark** | DGX OS (Linux) | 64GB or 128GB Unified Memory | `nvcr.io/nvidia/nemo-automodel:26.08` with pinned GitHub source | — |

## Prerequisites

**Hardware requirements**

- Supported hardware platform — see Supported hardware platforms matrix above
- Minimum 32 GB system memory for efficient model loading and training
- Active internet connection for downloading models and packages
- SSH access to your hardware platform configured

**Software requirements**

- CUDA toolkit 12.0+ installed and configured: `nvcc --version`
- Python 3.10+ environment available: `python3 --version`
- Docker installed and usable: `docker ps`
- Git installed for repository cloning: `git --version`
- Hugging Face account and access token (for gated models)

## Ancillary files

All necessary files for this playbook are in the [NeMo AutoModel GitHub repository](https://github.com/NVIDIA-NeMo/Automodel).

## Time & risk

- **Estimated time:** 45–90 MIN for complete setup and an initial fine-tuning run (longer on first run due to model download)
- **Risk level:** Medium
  - Model downloads can be large (several GB)
  - Package or architecture compatibility issues may require troubleshooting
  - Distributed training complexity increases if you extend beyond the single-node examples in this playbook
- **Rollback:** The container was launched with `--rm`, so exiting removes it. The pinned source checkout and checkpoints remain in `$HOME/Automodel`; see Cleanup in the **Instructions** tab before removing them or the Docker image.
- **Last Updated:** 09/04/2026
  - NeMo AutoModel 26.08 workflow using pinned GitHub source and Spark-specific LoRA and QLoRA recipes

## Instructions

## Step 1. Verify system requirements

Confirm your hardware platform meets the prerequisites for [NeMo AutoModel](https://github.com/NVIDIA-NeMo/Automodel). Run these checks on the host to confirm CUDA, Python, GPU access, memory, and Docker.

```bash
## Verify CUDA installation
nvcc --version

## Check Python version (3.10+ required)
python3 --version

## Verify GPU accessibility
nvidia-smi

## Check available system memory
free -h

## Docker access
docker ps
```

If `docker ps` returns a permission denied error (for example, permission denied while trying to connect to the Docker daemon socket), complete Step 2. Otherwise continue to Step 3.

## Step 2. Configure Docker permissions

To manage containers without `sudo`, add your user to the `docker` group. If you skip this step, run Docker commands with `sudo`.

```bash
sudo usermod -aG docker $USER
newgrp docker
```

Open a new terminal (or continue after `newgrp`) and confirm access:

```bash
docker ps
```

## Step 3. Get the container image and pinned NeMo AutoModel source

Pull the 26.08 container for the runtime dependencies. The Spark-specific recipes and memory fixes landed after the image was built, so clone NeMo AutoModel and pin it to the merge commit for [PR 3766](https://github.com/NVIDIA-NeMo/Automodel/pull/3766).

```bash
docker pull nvcr.io/nvidia/nemo-automodel:26.08

AUTOMODEL_COMMIT=3b5663a6fdf0fee03abbe82e431ca3a7ba6dd8e2
git clone https://github.com/NVIDIA-NeMo/Automodel.git "$HOME/Automodel"
git -C "$HOME/Automodel" checkout --detach "$AUTOMODEL_COMMIT"
git -C "$HOME/Automodel" rev-parse HEAD
```

The last command should print `3b5663a6fdf0fee03abbe82e431ca3a7ba6dd8e2`.

## Step 4. Launch Docker

Launch an interactive container with GPU access and the 64 GB limit used for the lower-memory Spark validation. Mount the pinned checkout over the source included in the image; this also keeps checkpoints on the host after the container exits. The `--rm` flag removes the container when you exit.

```bash
docker run \
  --gpus all \
  --ipc=host \
  --memory=64g \
  --memory-swap=64g \
  --ulimit memlock=-1 \
  -it --ulimit stack=67108864 \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -v "$HOME/Automodel:/opt/Automodel" \
  -w /opt/Automodel \
  --entrypoint /usr/bin/bash \
  --rm nvcr.io/nvidia/nemo-automodel:26.08
```

## Step 5. Explore available examples

Review the pre-configured training recipes for different model types and training scenarios.

```bash
## Navigate to /opt/Automodel
cd /opt/Automodel

## List RTX Spark fine-tuning recipes
find examples/llm_finetune -name '*_rtx_spark.yaml' -print

## View example recipe configuration
sed -n '1,40p' examples/llm_finetune/llama3_1/llama3_1_8b_squad_peft_rtx_spark.yaml
```

## Step 6. Run sample fine-tuning

The following commands show parameter-efficient fine-tuning (PEFT) with the LoRA and QLoRA recipes validated for Spark unified memory.

First, export your Hugging Face token so gated models can be downloaded.

```bash
export HF_TOKEN=<your_huggingface_token>
```

> [!NOTE]
> Replace `<your_huggingface_token>` with your personal Hugging Face access token. A valid token is required to download any gated model. License acceptance and access approval must belong to the same Hugging Face account that issued the token; exporting the token does not request or grant gated-model access.
>
> - Generate a token: [Hugging Face tokens](https://huggingface.co/settings/tokens); guide available [here](https://huggingface.co/docs/hub/en/security-tokens).
> - Request and receive access on each model's page (and accept license/terms) before attempting downloads.
>   - Llama-3.1-8B: [meta-llama/Llama-3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B)
>   - Qwen3-8B: [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)
>   - Llama-3.3-70B-Instruct: [meta-llama/Llama-3.3-70B-Instruct](https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct)
>
> The same steps apply for any other gated model you use: visit its model card on Hugging Face, request access, accept the license, and wait for approval.

> [!IMPORTANT]
> Keep the batch size, packed sequence size, attention, activation checkpointing, and checkpoint-loading settings from these `_rtx_spark` recipes unless you have validated different settings on your hardware.

Each example saves its checkpoints in its own directory under `checkpoints/`, set by `--checkpoint.checkpoint_dir`. NeMo AutoModel does not overwrite a completed checkpoint. If two runs share a checkpoint directory, the later run fails when it saves a step that the earlier run already saved; for these 20-step examples, that happens after training finishes. Give every run its own directory. To repeat an example from the start, remove its directory first.

### 6.1. Llama 3.1 8B LoRA fine-tuning example

Run a basic fine-tuning example to validate the setup. This demonstrates parameter-efficient fine-tuning with a model suitable for testing. The examples below use YAML for configuration; parameter overrides are passed as command-line arguments.

```bash
cd /opt/Automodel
automodel examples/llm_finetune/llama3_1/llama3_1_8b_squad_peft_rtx_spark.yaml \
--nproc-per-node 1 \
--step_scheduler.max_steps 20 \
--checkpoint.checkpoint_dir checkpoints/llama3_1_8b_lora
```

The recipe selects `meta-llama/Llama-3.1-8B` and the validated Spark memory settings. The command-line arguments run it on one GPU for 20 training steps and save its checkpoints in `checkpoints/llama3_1_8b_lora`.

### 6.2. Llama 3.3 70B QLoRA fine-tuning example

Use QLoRA to fine-tune large models in a memory-efficient manner.

```bash
cd /opt/Automodel
automodel examples/llm_finetune/llama3_3/llama_3_3_70b_instruct_squad_peft_qlora_rtx_spark.yaml \
--nproc-per-node 1 \
--step_scheduler.max_steps 20 \
--checkpoint.checkpoint_dir checkpoints/llama3_3_70b_qlora
```

The recipe selects `meta-llama/Llama-3.3-70B-Instruct`, loads it in 4-bit mode, and uses the validated Spark memory settings. The command-line arguments run it on one GPU for 20 training steps and save its checkpoints in `checkpoints/llama3_3_70b_qlora`.

### 6.3. Qwen3 8B LoRA fine-tuning example

Run the following command to fine-tune Qwen3-8B with LoRA:

```bash
cd /opt/Automodel
automodel examples/llm_finetune/qwen/qwen3_8b_squad_rtx_spark.yaml \
--nproc-per-node 1 \
--step_scheduler.max_steps 20 \
--checkpoint.checkpoint_dir checkpoints/qwen3_8b_lora
```

The recipe selects `Qwen/Qwen3-8B` and the validated Spark memory settings. The command-line arguments run it on one GPU for 20 training steps and save its checkpoints in `checkpoints/qwen3_8b_lora`.

## Step 7. Validate successful training completion

Validate the fine-tuned model by inspecting artifacts in the example's checkpoint directory.

```bash
## Inspect logs and checkpoint output for the Llama 3.1 8B example.
## For another example, replace llama3_1_8b_lora with its checkpoint directory from Step 6.
## LATEST is a symlink pointing to the run's latest checkpoint.
## Below is an example of expected output (username and domain-users are placeholders).
ls -lah checkpoints/llama3_1_8b_lora/LATEST/

## $ ls -lah checkpoints/llama3_1_8b_lora/LATEST/
## total 32K
## drwxr-xr-x 6 username domain-users 4.0K Oct 16 22:33 .
## drwxr-xr-x 4 username domain-users 4.0K Oct 16 22:33 ..
## -rw-r--r-- 1 username domain-users 1.6K Oct 16 22:33 config.yaml
## drwxr-xr-x 2 username domain-users 4.0K Oct 16 22:33 dataloader
## drwxr-xr-x 2 username domain-users 4.0K Oct 16 22:33 model
## drwxr-xr-x 2 username domain-users 4.0K Oct 16 22:33 optim
## drwxr-xr-x 2 username domain-users 4.0K Oct 16 22:33 rng
## -rw-r--r-- 1 username domain-users 1.3K Oct 16 22:33 step_scheduler.pt
```

## Step 8. Optional: Publish your fine-tuned model checkpoint on Hugging Face Hub

Publish your fine-tuned model checkpoint on Hugging Face Hub.

> [!NOTE]
> This is an optional step and is not required for using the fine-tuned model.
> It is useful if you want to share your fine-tuned model with others or use it in other projects.
> To use the Hugging Face CLI, install it with `pip install huggingface_hub`.
> For more information, see the [Hugging Face CLI documentation](https://huggingface.co/docs/huggingface_hub/en/guides/cli).

> [!TIP]
> You can use the `hf` command to upload the fine-tuned model checkpoint to Hugging Face Hub.
> For more information, see the [Hugging Face CLI documentation](https://huggingface.co/docs/huggingface_hub/en/guides/cli).

```bash
## Publish under the namespace <your_huggingface_username>/my-cool-model; adjust the name as needed.
## Replace llama3_1_8b_lora with the checkpoint directory of the example you want to publish.
hf upload my-cool-model checkpoints/llama3_1_8b_lora/LATEST/model
```

> [!TIP]
> The above command can fail if you don't have write permissions to the Hugging Face Hub with the `HF_TOKEN` you used.
> Sample error message:
>
> ```bash
> user@host:/opt/Automodel$ hf upload my-cool-model checkpoints/llama3_1_8b_lora/LATEST/model
> Traceback (most recent call last):
>   File "/home/user/.local/lib/python3.10/site-packages/huggingface_hub/utils/_http.py", line 409, in hf_raise_for_status
>     response.raise_for_status()
>   File "/home/user/.local/lib/python3.10/site-packages/requests/models.py", line 1024, in raise_for_status
>     raise HTTPError(http_error_msg, response=self)
> requests.exceptions.HTTPError: 403 Client Error: Forbidden for url: https://huggingface.co/api/repos/create
> ```
>
> To fix this, create an access token with *write* permissions. See the Hugging Face guide [here](https://huggingface.co/docs/hub/en/security-tokens).

## Step 9. Next steps

Begin using NeMo AutoModel for your specific fine-tuning tasks. Start with the provided recipes and customize them for your model and dataset.

```bash
## Copy a Spark recipe for customization
cp examples/llm_finetune/llama3_1/llama3_1_8b_squad_peft_rtx_spark.yaml my_custom_recipe.yaml

## Edit configuration for your specific model and data, then run it with its own checkpoint directory:
automodel my_custom_recipe.yaml --nproc-per-node 1 --checkpoint.checkpoint_dir checkpoints/my_custom_recipe
```

Explore the [NeMo AutoModel GitHub repository](https://github.com/NVIDIA-NeMo/Automodel) for more recipes, documentation, and community examples. Consider setting up custom datasets and experimenting with different model architectures.

## Step 10. Cleanup (Optional)

When you're done working in the container, exit it to return to the host shell. Docker removes the container because it was launched with `--rm`. The mounted source and checkpoints remain in `$HOME/Automodel`. Remove the image from the host shell to reclaim disk space.

> [!WARNING]
> This will remove the NeMo AutoModel image. You will need to pull it again if you want to use it later.

```bash
docker rmi nvcr.io/nvidia/nemo-automodel:26.08
```

Remove `$HOME/Automodel` only after copying any checkpoints you want to keep.

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `nvcc: command not found` | CUDA toolkit not in PATH | Add CUDA toolkit to PATH: `export PATH=/usr/local/cuda/bin:$PATH` |
| `pip install uv` permission denied | System-level pip restrictions | Use `pip3 install --user uv` and update PATH |
| GPU not detected in training | CUDA driver/runtime mismatch | Verify driver compatibility with `nvidia-smi` and reinstall CUDA if needed |
| Out of memory during training | A generic recipe or custom overrides exceed unified memory | Start with the matching `_rtx_spark.yaml` recipe from the pinned source checkout and retain its batch size, packed sequence size, and activation checkpointing settings |
| `FileExistsError: Checkpoint directory checkpoints/epoch_0_step_19 already holds a published checkpoint` after training finishes | The run saves to a checkpoint directory where an earlier run already saved the same step, for example a Step 6 command run without `--checkpoint.checkpoint_dir` | Give every run its own `--checkpoint.checkpoint_dir`, as in Step 6. To keep the earlier checkpoint, leave it in place and choose a new directory; otherwise remove the earlier directory before you rerun |
| Package compatibility issues on your architecture | Package not available for the host architecture | Use source installation or build from source with architecture-appropriate flags |
| Cannot access gated repo for URL | Certain Hugging Face models have restricted access | Regenerate your [Hugging Face token](https://huggingface.co/docs/hub/en/security-tokens); request access to the [gated model](https://huggingface.co/docs/hub/en/models-gated#customize-requested-information) in your browser |
| `403 Client Error: Forbidden` when publishing to Hugging Face Hub (Step 8) | Hugging Face token lacks write permissions for creating or pushing repositories | Create a [Hugging Face access token](https://huggingface.co/settings/tokens) with **Write** permissions (see Step 8 tip), export it as `HF_TOKEN`, and rerun the upload |
| Memory pressure within capacity | Unified memory buffer cache not released | See UMA note below |

> [!NOTE]
> Some hardware platforms use Unified Memory Architecture (UMA), which enables dynamic memory sharing between the GPU and CPU. If you hit memory pressure even when within rated capacity, manually flush the buffer cache with:
>
> ```bash
> sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
> ```

For latest known issues, see the documentation linked under **Resources** for your hardware platform.
