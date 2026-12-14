# MAD Agent Guide

**Project:** MAD — Model Automation and Dashboarding for AMD Instinct GPUs
**Language:** Python 3.9+
**License:** Proprietary / AMD

## Overview

MAD collects curated AI model recipes (training, inference, dashboards) for
AMD Instinct GPUs. Recipes live under `benchmark/` and `scripts/` and are
containerized via Dockerfiles in `docker/`.

## Repository Layout

| Path | Purpose |
|------|---------|
| `benchmark/` | End-to-end model blueprints (vLLM, SGLang, JAX MaxText, PyTorch, xDiT, etc.) |
| `scripts/` | Per-framework launch scripts |
| `docker/` | Per-recipe Dockerfiles |
| `tools/` | Shared helpers: `logger.py`, `run_models.py`, `utils.py`, `version.py` |
| `data.json` / `models.json` | Model metadata and configuration catalog |
| `requirements.txt` | Python dependencies (pulls `madengine`) |

## Build / Test Commands

```bash
# Install Python deps
pip install -r requirements.txt

# Run the model orchestrator (see run_models.py --help)
python tools/run_models.py --help

# Run a dummy recipe
python scripts/dummy/run_model.py
```

## Docker Build Pattern

Most recipes provide a matching Dockerfile:

```bash
docker build -f docker/pyt_vllm.ubuntu.amd.Dockerfile -t mad-vllm .
```

## Key Conventions

- Recipe scripts are grouped by framework under `scripts/<framework>/`.
- Dockerfiles follow the naming pattern `<recipe>.ubuntu.amd.Dockerfile`.
- `tools/run_models.py` is the main entry point for orchestration.

## Gotchas

- Requires Docker and AMD ROCm (or compatible) GPU drivers.
- Large model downloads and container images; first build is slow.
- Some recipes use experimental frameworks (SGLang disaggregation, etc.).

## CI policy

Never use GitHub Actions in this project. Do not create or commit `.github/workflows/` files, ever. If automation is needed, run it locally.
