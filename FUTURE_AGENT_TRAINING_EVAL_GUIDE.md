# Future Agent Guide: Training, Publishing, Eval, and Scoring

This guide records the production workflow used to create and evaluate `amphora/qwen3-4b-superior-reasoning-50k`.

## Production Context

- Kubeconfig: `/home/gson/production-kubeconfig.yaml`
- Namespace: `p-production`
- Pod used: `prod-rsv-gson-20260529-cf0fa7`
- Reconnect:

```bash
kubectl --kubeconfig /home/gson/production-kubeconfig.yaml -n p-production exec -it pod/prod-rsv-gson-20260529-cf0fa7 -- bash
```

- Main repo: `/root/work/Research-Math-Collection`
- Python env: `/root/work/envs/evalkit-vllm-py311`
- Evalkit: `/root/work/evalkit`
- DDN persistent root: `/root/work` -> `/mnt/ddn/prod-runs/gson`
- Node-local NVMe: `/root/nvme` -> `/mnt/nvme`

Use DDN for durable outputs. Use NVMe only for caches or scratch that can be regenerated.

## Secret Handling

Never write Hugging Face or W&B tokens into repo files, notebooks, markdown, shell scripts, or logs. Use existing login state or temporary environment variables only, then unset them.

## Produced Model

- Base model: `Qwen/Qwen3-4B-Base`
- Published model: `https://huggingface.co/amphora/qwen3-4b-superior-reasoning-50k`
- Local final model: `/root/work/Research-Math-Collection/runs/superior-reasoning-50k-full-wandb-tokenized-gc/model`
- Upload commit: `https://huggingface.co/amphora/qwen3-4b-superior-reasoning-50k/commit/df2c3ccecaae39ffe9a45f661ccf762e813ebc20`

This was a no-LoRA full fine-tune on 50k Superior-Reasoning examples with 32k context and effective global batch size 128.

## Training Files

- Config: `/root/work/Research-Math-Collection/train/trl/configs/superior_reasoning_50k_full_wandb.yaml`
- Training entrypoint: `/root/work/Research-Math-Collection/train/trl/train.py`
- Tokenization entrypoint: `/root/work/Research-Math-Collection/train/trl/prepare_dataset.py`
- Accelerate/FSDP config: `/root/work/Research-Math-Collection/train/trl/fsdp_config.yaml`
- Training log: `/root/work/Research-Math-Collection/runs/superior-reasoning-50k-full-wandb-tokenized-gc/train.log`

Key config values:

```yaml
model.name_or_path: Qwen/Qwen3-4B-Base
data.dataset_name: Alibaba-Apsara/Superior-Reasoning-SFT-gpt-oss-120b
data.max_samples: 50000
data.use_tokenized: true
data.tokenized_path: data/cache/superior_reasoning_50k_full_32k
training.max_seq_length: 32768
training.per_device_train_batch_size: 1
training.global_batch_size: 128
training.num_train_epochs: 5.0
training.learning_rate: 4e-5
training.gradient_checkpointing: true
training.report_to: wandb
lora.enabled: false
export.enabled: false
```

FSDP config used `FULL_SHARD`, `Qwen3DecoderLayer`, bf16 mixed precision, and `fsdp_activation_checkpointing: false`. Model-level gradient checkpointing was necessary; without it, the 32k full fine-tune OOMed on H200.

## Training Commands

```bash
cd /root/work/Research-Math-Collection
source /root/work/envs/evalkit-vllm-py311/bin/activate
export HF_HOME=/root/nvme/cache/research-math/hf
export HF_DATASETS_CACHE=/root/nvme/cache/research-math/datasets
export XDG_CACHE_HOME=/root/nvme/cache/research-math/xdg
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Prepare tokenized data:

```bash
python train/trl/prepare_dataset.py --config train/trl/configs/superior_reasoning_50k_full_wandb.yaml
```

Dry-run:

```bash
python train/trl/train.py --config train/trl/configs/superior_reasoning_50k_full_wandb.yaml --dry-run
```

Launch on 2 GPUs:

```bash
export WANDB_PROJECT=research-math-collection
export WANDB_NAME=superior-reasoning-50k-full-wandb-tokenized-gc
export WANDB_DIR=/root/work/Research-Math-Collection/runs/superior-reasoning-50k-full-wandb-tokenized-gc/wandb
mkdir -p runs/superior-reasoning-50k-full-wandb-tokenized-gc "$WANDB_DIR"
nohup accelerate launch \
  --config_file train/trl/fsdp_config.yaml \
  --num_processes 2 \
  train/trl/train.py \
  --config train/trl/configs/superior_reasoning_50k_full_wandb.yaml \
  > runs/superior-reasoning-50k-full-wandb-tokenized-gc/train.log 2>&1 &
echo $! > runs/superior-reasoning-50k-full-wandb-tokenized-gc/train.pid
```

Expected dry-run/run metadata:

- `train_rows`: 50000
- `world_size`: 2
- `gradient_accumulation_steps`: 64
- `effective_global_batch`: 128
- `lora_enabled`: false

Successful completion observed:

- Steps: `1955/1955`
- Runtime: about `150.1h`
- Final train loss: `0.38933314024030097`
- Epoch: `5.0`

## Training Monitoring

```bash
pgrep -af "[t]rain.py|[a]ccelerate" || true
nvidia-smi
nvidia-smi dmon -s pucvmet -d 1
tail -f /root/work/Research-Math-Collection/runs/superior-reasoning-50k-full-wandb-tokenized-gc/train.log
df -h /root/work /root/nvme
```

Final model files should include `config.json`, `generation_config.json`, `tokenizer.json`, `model.safetensors.index.json`, and four `model-0000*-of-00004.safetensors` shards.

## Hugging Face Upload

Target repo: `https://huggingface.co/amphora/qwen3-4b-superior-reasoning-50k`

Upload only final model/tokenizer files. Exclude `checkpoint-*` directories to avoid publishing optimizer/checkpoint clutter.

```python
import os
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(
    repo_id="amphora/qwen3-4b-superior-reasoning-50k",
    repo_type="model",
    private=False,
    exist_ok=True,
)
api.upload_folder(
    repo_id="amphora/qwen3-4b-superior-reasoning-50k",
    repo_type="model",
    folder_path="/root/work/Research-Math-Collection/runs/superior-reasoning-50k-full-wandb-tokenized-gc/model",
    path_in_repo=".",
    commit_message="Upload superior reasoning 50k full checkpoint",
    ignore_patterns=["checkpoint-*", "checkpoint-*/*"],
)
```

Do not pass tokens as CLI arguments if avoidable. Do not persist tokens with `huggingface-cli login` unless the user explicitly asks.

## Evalkit Generation

Evalkit lives at `/root/work/evalkit`.

`run.py` arguments:

```bash
python run.py --input_csv INPUT.csv --output_csv OUTPUT.csv --model_path MODEL --tokenizer_path TOKENIZER
```

`run.py` behavior:

- Reads input CSV with pandas.
- Uses the `question` column.
- Builds a chat prompt: `Solve the following question and return your answer in \boxed{N} format.`
- Uses vLLM with `tensor_parallel_size=2`, `max_model_len=32768`, `enforce_eager=True`.
- Sampling: `temperature=0.6`, `max_tokens=30000`.
- Writes the output CSV only after each full dataset finishes.

The original `run.sh` uses old model `amphora/Qwen3-4B-32K-PLZPLZ` and writes `plz-*.csv`. Do not overwrite those unless asked.

Successful run output dir:

`/root/work/evalkit/outputs/superior-reasoning-50k-20260604-200247`

Wrapper shape used:

```bash
cd /root/work/evalkit
source /root/work/envs/evalkit-vllm-py311/bin/activate
export HF_HOME=/root/nvme/cache/research-math/hf
export HF_DATASETS_CACHE=/root/nvme/cache/research-math/datasets
export XDG_CACHE_HOME=/root/nvme/cache/research-math/xdg
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn
MODEL_PATH=/root/work/Research-Math-Collection/runs/superior-reasoning-50k-full-wandb-tokenized-gc/model
python run.py --input_csv suhak-int.csv --output_csv /root/work/evalkit/outputs/superior-reasoning-50k-20260604-200247/superior-suhak-int.csv --model_path "$MODEL_PATH" --tokenizer_path "$MODEL_PATH"
python run.py --input_csv aime.csv --output_csv /root/work/evalkit/outputs/superior-reasoning-50k-20260604-200247/superior-aime.csv --model_path "$MODEL_PATH" --tokenizer_path "$MODEL_PATH"
python run.py --input_csv hlev-m.csv --output_csv /root/work/evalkit/outputs/superior-reasoning-50k-20260604-200247/superior-hle.csv --model_path "$MODEL_PATH" --tokenizer_path "$MODEL_PATH"
```

Eval outputs produced:

- `superior-suhak-int.csv`: 501 rows
- `superior-aime.csv`: 90 rows
- `superior-hle.csv`: 315 rows

## Eval Monitoring

```bash
pgrep -af "[r]un.py|[v]llm" || true
nvidia-smi
tail -f /root/work/evalkit/outputs/superior-reasoning-50k-20260604-200247/eval.log
ls -lh /root/work/evalkit/outputs/superior-reasoning-50k-20260604-200247
```

No CSV appears until each `run.py` invocation completes.

## Eval Scoring

`/root/work/evalkit/score.py` is hardcoded and mutates its input by adding `parsed` and `correct` columns, then writing the CSV back.

Important: score copies, not raw eval CSVs.

Safe pattern:

1. Create `/root/work/evalkit/outputs/<run-id>/scored-copies`.
2. Copy each raw CSV into `scored-copies`.
3. Run the same `score.py` logic with `INPUT_CSV` redirected to each copy.
4. Write a `score_summary.json`.

This run's summary:

```json
{
  "suhak-int": {"correct": 165, "total": 501, "accuracy": 0.32934131736526945},
  "aime": {"correct": 27, "total": 90, "accuracy": 0.3},
  "hle": {"correct": 24, "total": 315, "accuracy": 0.0761904761904762}
}
```

Summary path:

`/root/work/evalkit/outputs/superior-reasoning-50k-20260604-200247/scored-copies/score_summary.json`

## Downloaded 30B Reasoning Dataset

Snapshot path:

`/root/work/hf-snapshots/pi-research-qwen3-30b-a3b-reasoning`

Main JSONL:

`/root/work/hf-snapshots/pi-research-qwen3-30b-a3b-reasoning/qwen3-30b-a3b-260517-1920.jsonl`

Inspection summary:

`/root/work/hf-snapshots/pi-research-qwen3-30b-a3b-reasoning/inspection_summary.json`

Notebook:

`/mnt/ddn/prod-runs/gson/qwen3_30b_reasoning_dataset_browser.ipynb`

Key stats:

- Bytes: `8298135108`
- Records: `100512`
- Invalid JSON lines: `0`
- Unique question hashes: `12561`
- Model field: `Qwen/Qwen3-30B-A3B`
- Mean generated tokens: about `10473.8`

## Common Gotchas

- Do not train from raw text when the tokenized 50k artifact already exists.
- Do not accidentally enable LoRA for this reproduction; this model is a full no-LoRA checkpoint.
- Keep model gradient checkpointing enabled for 32k full fine-tuning unless memory is revalidated.
- `fsdp_activation_checkpointing` was disabled after an earlier checkpoint recomputation issue.
- `run.py` writes output only after each dataset finishes.
- `score.py` overwrites `INPUT_CSV`; use copied CSVs.
- Keep durable outputs on `/root/work` or `/mnt/ddn/prod-runs/gson`, not only on `/root/nvme`.
- Never store W&B or Hugging Face tokens in files.
