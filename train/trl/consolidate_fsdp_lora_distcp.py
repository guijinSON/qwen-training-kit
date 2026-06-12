#!/usr/bin/env python3
"""Merge FSDP SHARDED_STATE_DICT LoRA shards into standard PEFT files (CPU, single process)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.distributed.checkpoint as dist_cp
from peft import LoraConfig, TaskType
from safetensors.torch import save_file

from train_distill import QWEN3_LORA_TARGETS

PREFIX = "model."  # Trainer / Accelerator wrapper on checkpoint keys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Consolidate FSDP distcp LoRA checkpoint for the Hub.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("qwen3-4b-instruct-distill-lora/checkpoint-45/pytorch_model_fsdp_0"),
        help="Directory with __*_0.distcp shards.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("qwen3-4b-instruct-distill-lora/hub_export"),
    )
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    return parser.parse_args()


def load_distcp_adapter_state(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    reader = dist_cp.FileSystemReader(str(checkpoint_dir.resolve()))
    metadata = reader.read_metadata()
    state_dict: dict[str, torch.Tensor] = {}
    for key, tensor_md in metadata.state_dict_metadata.items():
        props = tensor_md.properties
        state_dict[key] = torch.empty(tensor_md.size, dtype=props.dtype, device="cpu")
    dist_cp.load(state_dict=state_dict, storage_reader=reader)
    return state_dict


def to_peft_state_dict(fsdp_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, tensor in fsdp_state.items():
        if not key.startswith(PREFIX):
            raise ValueError(f"Unexpected checkpoint key (expected {PREFIX!r} prefix): {key}")
        out[key[len(PREFIX) :]] = tensor
    return out


def main() -> None:
    args = parse_args()
    if not args.checkpoint.is_dir():
        raise SystemExit(f"Missing checkpoint directory: {args.checkpoint}")

    fsdp_state = load_distcp_adapter_state(args.checkpoint)
    peft_state = to_peft_state_dict(fsdp_state)

    args.output.mkdir(parents=True, exist_ok=True)
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=list(QWEN3_LORA_TARGETS),
    )
    peft_config.save_pretrained(args.output)
    # LoraConfig.save_pretrained does not set the base model id.
    import json

    adapter_cfg_path = args.output / "adapter_config.json"
    adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
    adapter_cfg["base_model_name_or_path"] = args.model
    adapter_cfg_path.write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")
    save_file(peft_state, args.output / "adapter_model.safetensors")

    readme = args.output / "README.md"
    readme.write_text(
        f"""---
base_model: {args.model}
library_name: peft
pipeline_tag: text-generation
tags:
- lora
- distillation
---

# Qwen3-4B Instruct distill LoRA

LoRA adapter from offline distillation (teacher reasoning traces) on [{args.model}](https://huggingface.co/{args.model}).

## Load

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = "{args.model}"
adapter = "talzoomanzoo/qwen3-4b-instruct-distill-lora"

tokenizer = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(model, adapter)
```
""",
        encoding="utf-8",
    )

    print(f"Saved {len(peft_state)} tensors to {args.output.resolve()}")
    print(f"  adapter_config.json, adapter_model.safetensors, README.md")


if __name__ == "__main__":
    main()
