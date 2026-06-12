#!/usr/bin/env python3
"""Consolidate an FSDP training checkpoint into standard PEFT files for the Hub."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.state import DistributedType
from accelerate.utils.fsdp_utils import load_fsdp_model
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM

from train_distill import (  # noqa: E402
    QWEN3_LORA_TARGETS,
    bind_local_cuda_device,
    patch_accelerate_barrier,
)

patch_accelerate_barrier()
bind_local_cuda_device()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export FSDP LoRA checkpoint to PEFT format.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("qwen3-4b-instruct-distill-lora/checkpoint-45"),
        help="FSDP checkpoint directory (contains pytorch_model_fsdp_0/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("qwen3-4b-instruct-distill-lora/hub_export"),
        help="Directory for adapter_config.json + adapter weights.",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-4B-Instruct-2507",
        help="Base model id (must match training).",
    )
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bind_local_cuda_device()

    if not args.checkpoint.is_dir():
        raise SystemExit(f"Missing checkpoint directory: {args.checkpoint}")

    accelerator = Accelerator()
    if accelerator.distributed_type != DistributedType.FSDP:
        raise SystemExit(
            "FSDP checkpoint export requires:\n"
            "  accelerate launch --config_file fsdp_config.yaml --num_processes 4 export_fsdp_lora.py"
        )

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=list(QWEN3_LORA_TARGETS),
    )

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model = get_peft_model(model, peft_config)
    model = model.to(torch.bfloat16)
    model = accelerator.prepare(model)

    load_fsdp_model(
        accelerator.state.fsdp_plugin,
        accelerator,
        model,
        str(args.checkpoint.resolve()),
        adapter_only=True,
    )
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        args.output.mkdir(parents=True, exist_ok=True)
        accelerator.unwrap_model(model).save_pretrained(args.output)
        print(f"Exported PEFT adapter to {args.output.resolve()}")

    accelerator.wait_for_everyone()


if __name__ == "__main__":
    main()
