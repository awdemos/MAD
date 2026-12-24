# MAD - Model Automation and Dashboarding

MAD is a collection of model definitions, Dockerfiles, and run scripts for executing AI training and inference workloads on AMD Instinct GPUs and collecting performance results. Workloads are described in `models.json`, and each one is normally launched with the separate `madengine` command line tool, which builds a container per model and writes performance output.

## Overview

MAD keeps a curated list of AI models that can be run across GPU architectures in a consistent way, while tracking performance and feeding the results into dashboards. Each entry pairs a Dockerfile with a script directory so the same workload can be built and executed the same way on any host.

## Blueprints

Each blueprint is a documented workload recipe. The `benchmark/` entries have their own README with setup and run details.

| Blueprint | Description | Models |
|-----------|-------------|--------|
| [Kimi-K3 inference](benchmark/kimi_k3/README.md) | Kimi-K3 (2.8T) inference on MI350X/MI355X with vLLM, SGLang, and ATOM | [moonshotai/Kimi-K3](https://huggingface.co/moonshotai/Kimi-K3) |
| [xDiT diffusion inference](benchmark/xdit/README.md) | Diffusion Transformer inference using xDiT | FLUX.1, FLUX.1 Kontext, FLUX.2, FLUX.2 Klein, HunyuanVideo, HunyuanVideo 1.5, LTX-2, Stable Diffusion 3.5, Wan 2.1, Wan 2.2, Z-Image Turbo |
| [JAX MaxText training](benchmark/jax_maxtext/README.md) | Train LLMs on AMD Instinct GPUs using JAX MaxText | Llama 2 7B/70B, Llama 3/3.1 8B/70B, Llama 3.1 405B, Llama 3.3 70B, DeepSeek-V2-lite 16B, Mixtral-8x7B |
| [Primus training](benchmark/primus/README.md) | Train LLMs on AMD Instinct GPUs using AMD's Primus | Llama 2/3/3.1/3.2/3.3/4, GPT-OSS 20B/120B, Qwen2/2.5/3, Flux, SDXL, DLRM, and others |
| [vLLM inference](benchmark/vllm/README.md) | LLM inference with vLLM on AMD Instinct GPUs | DeepSeek-R1, gpt-oss-20b/120b, Kimi-K3, Llama-2-70b, Llama-3.1-8b/405b, Llama-3.3-70b, Llama-4-Scout/Maverick, Mixtral-8x7b/8x22b, Phi-4, Qwen3-8b/32b/30b-a3b/235b-a22b |
| [SGLang inference](benchmark/sglang/README.md) | LLM inference with SGLang on AMD Instinct GPUs | DeepSeek-R1-Distill-Qwen-32B, Kimi-K3 |
| [PyTorch inference](benchmark/pytorch_inference/README.md) | Inference recipes for multimodal, video, and vision transformer models | Mochi video, Chai-1, CLIP (ViT-B-32), Wan2.1, Janus-Pro-7B, HunyuanVideo |

### Supporting scripts

These directories hold run scripts and, where noted, their own documentation. They are not full benchmark write-ups.

| Script directory | Description |
|------------------|-------------|
| `scripts/pytorch_train` | PyTorch training runs, benchmark setup and report helpers |
| `scripts/large-ep-benchmark` | Expert parallelism (EP) microbenchmarks for mixture-of-experts (MoE) models using MoRI-EP and DeepEP communication backends. See its `README.md`. |
| `scripts/kvcache_transfer_bench` | Inter-node key-value (KV) cache transfer benchmark. See its `README.md`. |
| `scripts/sglang_disagg` | SGLang prefill/decode (P/D) disaggregation, including MoRI IO and Mooncake backends, and WideEP/LargeEP variants |
| `scripts/vllm_dissag` | vLLM prefill/decode disaggregation (default, MoRI EP, DeepEP) |
| `scripts/atom` | ATOM quantized inference runs |
| `scripts/huggingface_bert`, `scripts/huggingface_gpt2` | Hugging Face BERT and GPT-2 runs |
| `scripts/pyt_huggingface_diffusers`, `scripts/pyt_xdit`, `scripts/mochi`, `scripts/pyt_hy_video`, `scripts/pyt_wan2.1_inference`, `scripts/pyt_janus_pro_inference`, `scripts/pyt_clip_inference`, `scripts/pyt_chai1_inference` | Diffusion, video, and vision model runs |
| `scripts/ncf`, `scripts/Primus`, `scripts/primus_train`, `scripts/dummy` | Additional training and example workloads |

## Table of Contents

- [Prerequisites](#prerequisites)
- [Quick Start](#quick-start)
- [Usage Guide](#usage-guide)
  - [Running Models](#running-models)
  - [Tag Functionality](#tag-functionality)
  - [Timeout Configuration](#timeout-configuration)
  - [Debugging Options](#debugging-options)
- [Contributing](#contributing)
  - [Adding New Models](#adding-new-models)
  - [Model Configuration](#model-configuration)
  - [Docker Setup](#docker-setup)
  - [Script Implementation](#script-implementation)
  - [Performance Reporting](#performance-reporting)
- [Environment Variables](#environment-variables)
- [Disclaimer](#disclaimer)

## Prerequisites

- Docker installed and running, with GPU access from inside containers on the host
- An AMD Instinct GPU host with ROCm drivers installed
- Python available on the host for the helper scripts in this repository
- `madengine` installed separately (see below); `madengine run` does not work without it

## Quick Start

1. Clone the repository. The default branch is `develop`:

   ```bash
   git clone https://github.com/awdemos/MAD.git
   cd MAD
   git checkout develop
   ```

2. Install the Python dependencies used by the helper scripts:

   ```bash
   pip install -r requirements.txt
   ```

3. Install the `madengine` command line tool from its own repository, [ROCm/madengine](https://github.com/ROCm/madengine/), and follow the install instructions there.

4. Run a model:

   ```bash
   madengine run --tags pyt_huggingface_bert
   ```

## Usage Guide

### Running Models

The `madengine` CLI provides a simple interface for running models locally. All models defined in `models.json` can be executed on a Docker host to collect performance results.

Running models through `tools/run_models.py` is no longer recommended; use `madengine` instead.

#### Basic Usage

```bash
madengine run [OPTIONS]
```

#### Available Options

| Option | Description | Default |
|--------|-------------|---------|
| `--tags TAGS` | Tags to filter models (space-separated) | - |
| `--timeout TIMEOUT` | Timeout in seconds | 7200 (2 hours) |
| `--live-output` | Show real-time output | False |
| `--clean-docker-cache` | Rebuild Docker images without cache | False |
| `--keep-alive` | Keep container running after completion | False |
| `--keep-model-dir` | Preserve model directory after run | False |
| `-o OUTPUT, --output OUTPUT` | Output file for results | - |
| `--log-level LOG_LEVEL` | Set logging level | INFO |

#### Execution Process

For each model, MAD performs the following steps:

1. Build: creates a Docker image named `ci-$(model_name)`
2. Start: launches a container named `container_$(model_name)`
3. Clone: downloads the model repository from the specified URL
4. Execute: runs the model script
5. Report: generates `perf.csv` and `perf.html`

### Tag Functionality

Tags let you run a subset of models based on their characteristics:

- Framework tags: `pyt`, `tf2`, `ort`
- Model tags: `bert`, `gpt2`, `resnet50`
- Precision tags: `fp16`, `fp32`
- Custom tags: any tag defined in `models.json`

Examples:

```bash
# Run a specific model
madengine run --tags pyt_huggingface_bert

# Run all PyTorch models
madengine run --tags pyt

# Run multiple tag combinations
madengine run --tags tf2 bert fp32
```

### Timeout Configuration

Timeouts can be set at three levels:

1. Default: 2 hours (7200 seconds)
2. Model-specific: set the `timeout` field in `models.json`
3. Runtime override: use the `--timeout` command line option

Setting the timeout to `0` disables it entirely.

### Debugging Options

```bash
# See real-time logs
madengine run --tags model_name --live-output

# Keep the container running for inspection
madengine run --tags model_name --keep-alive

# Rebuild Docker images from scratch
madengine run --tags model_name --clean-docker-cache
```

When using `--keep-alive`, stop and remove the container manually before running the same model again.

## Contributing

### Adding New Models

#### Step 1: Create a Workload Name

Follow the naming convention `{framework}_{project}_{workload}`.

Examples: `tf2_huggingface_gpt2`, `pyt_torchvision_resnet50`, `ort_onnx_bert`.

#### Step 2: Model Configuration

Add an entry to `models.json`:

```json
{
  "name": "tf2_bert_large",
  "url": "https://github.com/ROCmSoftwarePlatform/bert",
  "dockerfile": "docker/tf2_bert_large",
  "scripts": "scripts/tf2_bert_large",
  "n_gpus": "4",
  "owner": "john.doe@amd.com",
  "training_precision": "fp32",
  "tags": [
    "per_commit",
    "tf2",
    "bert",
    "fp32"
  ],
  "args": ""
}
```

Configuration fields:

| Field | Required | Description |
|-------|----------|-------------|
| `name` | Yes | Unique model identifier |
| `url` | Yes | Repository URL to clone |
| `dockerfile` | Yes | Path to Dockerfile |
| `scripts` | Yes | Path to script directory |
| `n_gpus` | Yes | Number of GPUs (`-1` for all available) |
| `owner` | Yes | Contact email |
| `training_precision` | Yes | Precision level (fp16, fp32, and so on) |
| `tags` | Yes | List of tags for categorization |
| `data` | No | Optional data path |
| `timeout` | No | Model-specific timeout override |
| `multiple_results` | No | CSV file for multiple results |
| `args` | No | Additional script arguments |

Check the existing entries in `models.json` when in doubt; they are the working reference for what each field takes.

#### Step 3: Docker Setup

Create a Dockerfile in the `docker/` directory:

```dockerfile
# CONTEXT {'gpu_vendor': 'AMD', 'guest_os': 'UBUNTU'}
FROM rocm/tensorflow:latest

# Install system dependencies
RUN apt update && apt install -y \
    wget \
    unzip \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip install --no-cache-dir \
    pandas \
    numpy

# Download model data
RUN URL=https://example.com/model-data.zip && \
    wget --directory-prefix=/data -c $URL && \
    ZIP_NAME=$(basename $URL) && \
    unzip /data/$ZIP_NAME -d /data && \
    rm /data/$ZIP_NAME

# Set working directory
WORKDIR /workspace
```

#### Step 4: Script Implementation

Create a script directory in `scripts/` with a `run.sh` file:

```bash
#!/bin/bash
set -e

# Model configuration
MODEL_CONFIG_DIR=/data/model_config
BATCH_SIZE=2
SEQUENCE_LENGTH=512
TRAIN_STEPS=100
WARMUP_STEPS=10
LEARNING_RATE=1e-4

# Prepare data
echo "Preparing training data..."
python3 prepare_data.py \
    --config_dir=$MODEL_CONFIG_DIR \
    --batch_size=$BATCH_SIZE \
    --seq_length=$SEQUENCE_LENGTH

# Train model
echo "Starting model training..."
python3 train_model.py \
    --config_dir=$MODEL_CONFIG_DIR \
    --batch_size=$BATCH_SIZE \
    --max_seq_length=$SEQUENCE_LENGTH \
    --num_train_steps=$TRAIN_STEPS \
    --num_warmup_steps=$WARMUP_STEPS \
    --learning_rate=$LEARNING_RATE \
    2>&1 | tee training.log

# Report performance
echo "Generating performance metrics..."
python3 report_metrics.py
```

### Performance Reporting

Single result:

```python
print(f"performance: {throughput} examples/sec")
```

Multiple results: write a CSV file with the columns `models,performance,metric`.

```csv
models,performance,metric
model_1,156.7,examples/sec
model_2,89.3,tokens/sec
```

## Environment Variables

### System Variables

| Variable | Description |
|----------|-------------|
| `MAD_SYSTEM_GPU_ARCHITECTURE` | Host GPU architecture |
| `MAD_RUNTIME_NGPUS` | Available GPU count |

### Model Variables

| Variable | Description |
|----------|-------------|
| `MAD_MODEL_NAME` | Model name from `models.json` |
| `MAD_MODEL_NUM_EPOCHS` | Training epochs |
| `MAD_MODEL_BATCH_SIZE` | Batch size |

## Disclaimer

The information presented in this document is for informational purposes only and may contain technical inaccuracies, omissions, and typographical errors. The information contained herein is subject to change and may be rendered inaccurate for many reasons, including but not limited to product and roadmap changes, component and motherboard version changes, new model and/or product releases, product differences between differing manufacturers, software changes, BIOS flashes, firmware upgrades, or the like. Any computer system has risks of security vulnerabilities that cannot be completely prevented or mitigated. AMD assumes no obligation to update or otherwise correct or revise this information. However, AMD reserves the right to revise this information and to make changes from time to time to the content hereof without obligation of AMD to notify any person of such revisions or changes.

THIS INFORMATION IS PROVIDED "AS IS." AMD MAKES NO REPRESENTATIONS OR WARRANTIES WITH RESPECT TO THE CONTENTS HEREOF AND ASSUMES NO RESPONSIBILITY FOR ANY INACCURACIES, ERRORS, OR OMISSIONS THAT MAY APPEAR IN THIS INFORMATION. AMD SPECIFICALLY DISCLAIMS ANY IMPLIED WARRANTIES OF NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR ANY PARTICULAR PURPOSE. IN NO EVENT WILL AMD BE LIABLE TO ANY PERSON FOR ANY RELIANCE, DIRECT, INDIRECT, SPECIAL, OR OTHER CONSEQUENTIAL DAMAGES ARISING FROM THE USE OF ANY INFORMATION CONTAINED HEREIN, EVEN IF AMD IS EXPRESSLY ADVISED OF THE POSSIBILITY OF SUCH DAMAGES. AMD, the AMD Arrow logo, and combinations thereof are trademarks of Advanced Micro Devices, Inc. Other product names used in this publication are for identification purposes only and may be trademarks of their respective companies.

(c) 2025 Advanced Micro Devices, Inc. All Rights Reserved.
