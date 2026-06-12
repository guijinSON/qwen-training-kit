# Qwen Training Kit

Standalone copy of the TRL/FSDP training code used for Qwen supervised fine-tuning runs. This repository is intentionally source-only: it excludes datasets, checkpoints, model outputs, logs, caches, tokens, kubeconfigs, and other machine-specific artifacts.

## Layout

- `train/trl/train.py` - YAML-driven TRL SFT training entrypoint.
- `train/trl/prepare_dataset.py` - dataset preparation/cache helper.
- `train/trl/config.py` - config loading, defaults, path resolution, and training hyperparameter helpers.
- `train/trl/runtime.py` - distributed/FSDP runtime checks and local CUDA binding.
- `train/trl/data_processors/` - dataset processors, including boxed-after-think and superior-reasoning formats.
- `train/trl/configs/` - example production configs. Review paths before use.
- `train/trl/fsdp_config.yaml` - Accelerate FSDP launch config.
- `FUTURE_AGENT_TRAINING_EVAL_GUIDE.md` - operational guide for future agents.

## Install

Use an isolated Python environment. The production runs used Python 3.11 with PyTorch, Transformers, Datasets, TRL, Accelerate, PEFT, PyYAML, and W&B when reporting was enabled.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch transformers datasets trl accelerate peft pyyaml wandb
```

For cluster/FSDP usage, configure Accelerate and launch with the included FSDP config.

## Dry Run

Use a copied config and change all paths, reporting settings, model IDs, and data locations before running. Keep `report_to: none` unless W&B is intentionally configured in the shell environment.

```bash
cd train/trl
accelerate launch --config_file fsdp_config.yaml train.py --config configs/boxed_after_think_77k_qwen3_8b_full_wandb.yaml --dry_run
```

## Safety

Never commit secrets or generated artifacts. Keep tokens in environment variables only. Do not commit `runs/`, `outputs/`, `wandb/`, Hugging Face caches, datasets, checkpoints, kubeconfigs, or `.env` files.
