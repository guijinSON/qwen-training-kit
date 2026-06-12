# Agent Guide

This repo is a source-only duplicate of production training code. Preserve that boundary.

## Rules

- Do not add tokens, kubeconfigs, credentials, private datasets, checkpoints, model weights, W&B logs, HF caches, eval outputs, or generated CSVs.
- Do not edit configs to contain real secrets or machine-specific absolute paths unless they are documented examples.
- Before running training, inspect the config and verify output paths point to an ignored runtime directory.
- Use `--dry_run` first when changing configs or environment.
- If pushing to GitHub, confirm owner, repo name, and visibility first.

## Main Entry Points

- Training: `train/trl/train.py`
- Dataset preparation: `train/trl/prepare_dataset.py`
- Operational guide: `FUTURE_AGENT_TRAINING_EVAL_GUIDE.md`
