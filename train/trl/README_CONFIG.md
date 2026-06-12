# YAML-driven TRL training

This directory now has a config-first training path for distillation SFT:

```bash
python train/trl/train.py --config train/trl/configs/superior_reasoning_5k_lora.yaml --dry-run
```

The YAML controls the model, tokenizer, data source, sample cap, trainer settings, LoRA settings, and merged export path. The default sample config trains the first 5k Superior-Reasoning stage1 rows with LoRA enabled.

## Data processors

Dataset-specific code lives under `train/trl/data_processors/`. The sample config uses:

```yaml
data:
  processor: superior_reasoning
```

To plug in another dataset, add a new processor module that returns `(train_dataset, eval_dataset)` with a `text` column, register it in `train/trl/data_processors/__init__.py`, then switch `data.processor` in YAML.

## Download data

`data/download.ipynb` downloads `Alibaba-Apsara/Superior-Reasoning-SFT-gpt-oss-120b` stage1 to:

```text
data/Superior-Reasoning-SFT-gpt-oss-120b.jsonl
```

The processor uses that file when present; otherwise it falls back to Hugging Face `load_dataset`.

## LoRA and export

Set `lora.enabled: true` to train adapters. If both `lora.merge_after_train` and `export.enabled` are true, `train.py` calls `train/trl/export_model.py` logic after training and saves a merged base+adapter model to `export.merged_output_dir`.

Set `lora.enabled: false` for full fine-tuning. In that mode the merge step is skipped.

## Production example

```bash
cd /root/work/Research-Math-Collection
source /root/work/envs/evalkit-vllm-py311/bin/activate
python train/trl/train.py --config train/trl/configs/superior_reasoning_5k_lora.yaml --dry-run
accelerate launch --config_file train/trl/fsdp_config.yaml --num_processes 2 train/trl/train.py --config train/trl/configs/superior_reasoning_5k_lora.yaml
```

Outputs are DDN-backed under `/root/work/Research-Math-Collection/runs/`.
