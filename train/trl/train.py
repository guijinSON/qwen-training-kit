#!/usr/bin/env python3
from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TRL_DIR = Path(__file__).resolve().parent
for path in (ROOT, TRL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from config import gradient_accumulation_steps, load_config, report_to_value, resolve_learning_rate
from data_processors import build_datasets
from runtime import bind_local_cuda_device, check_gpu_allocation, patch_accelerate_barrier, using_fsdp, world_size

import torch
from datasets import Dataset, DatasetDict, load_from_disk
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling, Trainer, TrainingArguments
from trl import SFTConfig, SFTTrainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YAML-driven TRL SFT training.")
    parser.add_argument("--config", "--yaml", required=True, help="YAML config path.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config/data plumbing without training.")
    parser.add_argument("--skip-export", action="store_true", help="Skip post-training export even if YAML enables it.")
    return parser.parse_args()


def configure_tokenizer(config: dict[str, Any]) -> AutoTokenizer:
    model_cfg = config["model"]
    tokenizer_name = model_cfg.get("tokenizer_name_or_path") or model_cfg["name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", True)),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def build_peft_config(config: dict[str, Any]) -> LoraConfig | None:
    lora = config["lora"]
    if not lora.get("enabled"):
        return None
    targets = [str(item) for item in lora.get("target_modules") or []]
    if "lm_head" in targets:
        raise SystemExit("Do not include lm_head in LoRA target_modules for chunked_nll training.")
    return LoraConfig(
        r=int(lora["r"]),
        lora_alpha=int(lora["alpha"]),
        lora_dropout=float(lora["dropout"]),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=targets,
    )


def model_init_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    model = config["model"]
    return {
        "attn_implementation": model.get("attn_implementation"),
        "device_map": None,
        "torch_dtype": getattr(torch, str(model.get("dtype", "bfloat16"))),
        "trust_remote_code": bool(model.get("trust_remote_code", True)),
    }


def use_tokenized_dataset(config: dict[str, Any]) -> bool:
    return bool(config["data"].get("use_tokenized") and config["data"].get("tokenized_path"))


def load_tokenized_datasets(config: dict[str, Any]) -> tuple[Dataset, Dataset | None]:
    path = Path(config["data"]["tokenized_path"])
    if not path.exists():
        raise SystemExit(f"Tokenized dataset path does not exist: {path}")
    dataset = load_from_disk(str(path))
    if isinstance(dataset, DatasetDict):
        if "train" not in dataset:
            raise SystemExit(f"Tokenized DatasetDict at {path} must contain a train split.")
        eval_dataset = None
        for split_name in ("eval", "validation", "test"):
            if split_name in dataset:
                eval_dataset = dataset[split_name]
                break
        return dataset["train"], eval_dataset
    return dataset, None


def build_model(config: dict[str, Any]) -> AutoModelForCausalLM:
    model = AutoModelForCausalLM.from_pretrained(config["model"]["name_or_path"], **model_init_kwargs(config))
    if config["training"].get("gradient_checkpointing"):
        model.config.use_cache = False
    peft_config = build_peft_config(config)
    if peft_config is not None:
        model = get_peft_model(model, peft_config)
    return model


def trainer_kwargs(config: dict[str, Any], grad_accum: int) -> dict[str, Any]:
    run = config["run"]
    model = config["model"]
    training = config["training"]
    kwargs: dict[str, Any] = {
        "output_dir": run["output_dir"],
        "logging_dir": run["logging_dir"],
        "dataset_text_field": "text",
        "max_seq_length": int(training["max_seq_length"]),
        "packing": bool(training["packing"]),
        "dataset_num_proc": int(config["data"].get("num_proc") or 1),
        "per_device_train_batch_size": int(training["per_device_train_batch_size"]),
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": resolve_learning_rate(config),
        "warmup_ratio": float(training["warmup_ratio"]),
        "lr_scheduler_type": training["lr_scheduler_type"],
        "optim": training["optim"],
        "gradient_checkpointing": bool(training["gradient_checkpointing"] if training["gradient_checkpointing"] is not None else not using_fsdp()),
        "bf16": bool(training["bf16"]),
        "dataloader_num_workers": int(training["dataloader_num_workers"]),
        "logging_steps": int(training["logging_steps"]),
        "save_strategy": "steps",
        "save_steps": int(training["save_steps"]),
        "save_total_limit": int(training["save_total_limit"]),
        "ddp_find_unused_parameters": False,
        "report_to": report_to_value(training.get("report_to")),
        "run_name": run.get("name"),
        "seed": int(run.get("seed", 42)),
        "model_init_kwargs": model_init_kwargs(config),
        "use_liger": bool(training.get("use_liger", False)),
        "loss_type": training.get("loss_type", "chunked_nll"),
        "activation_offloading": bool(training.get("activation_offloading", False)),
    }
    if training.get("max_steps") is not None:
        kwargs["max_steps"] = int(training["max_steps"])
    else:
        kwargs["num_train_epochs"] = float(training["num_train_epochs"])

    supported = set(inspect.signature(SFTConfig.__init__).parameters) - {"self"}
    skipped = sorted(key for key in kwargs if key not in supported)
    if skipped and os.environ.get("LOCAL_RANK", "0") == "0":
        print("Skipping unsupported SFTConfig keys for this TRL version: " + ", ".join(skipped))
    return {key: value for key, value in kwargs.items() if key in supported}




def training_arguments_kwargs(config: dict[str, Any], grad_accum: int) -> dict[str, Any]:
    kwargs = trainer_kwargs(config, grad_accum)
    for key in (
        "dataset_text_field",
        "max_seq_length",
        "packing",
        "dataset_num_proc",
        "model_init_kwargs",
        "use_liger",
        "loss_type",
        "activation_offloading",
    ):
        kwargs.pop(key, None)

    supported = set(inspect.signature(TrainingArguments.__init__).parameters) - {"self"}
    skipped = sorted(key for key in kwargs if key not in supported)
    if skipped and os.environ.get("LOCAL_RANK", "0") == "0":
        print("Skipping unsupported TrainingArguments keys for this transformers version: " + ", ".join(skipped))
    return {key: value for key, value in kwargs.items() if key in supported}

def print_summary(config: dict[str, Any], train_len: int | None = None, eval_len: int | None = None) -> None:
    grad_accum = gradient_accumulation_steps(config, world_size())
    effective_batch = int(config["training"]["per_device_train_batch_size"]) * world_size() * grad_accum
    summary = {
        "config": config.get("_config_path"),
        "output_dir": config["run"]["output_dir"],
        "logging_dir": config["run"]["logging_dir"],
        "model": config["model"]["name_or_path"],
        "processor": config["data"]["processor"],
        "max_samples": config["data"].get("max_samples"),
        "use_tokenized": use_tokenized_dataset(config),
        "tokenized_path": config["data"].get("tokenized_path"),
        "train_rows": train_len,
        "eval_rows": eval_len,
        "world_size": world_size(),
        "gradient_accumulation_steps": grad_accum,
        "effective_global_batch": effective_batch,
        "learning_rate": resolve_learning_rate(config),
        "lora_enabled": bool(config["lora"].get("enabled")),
        "merge_after_train": bool(config["lora"].get("merge_after_train")),
        "export_enabled": bool(config["export"].get("enabled")),
        "merged_output_dir": config["export"].get("merged_output_dir"),
    }
    print(json.dumps(summary, indent=2))


def maybe_export(config: dict[str, Any], *, skip_export: bool) -> None:
    if os.environ.get("LOCAL_RANK", "0") != "0":
        return
    if skip_export:
        return
    if not config["lora"].get("enabled"):
        return
    if not config["lora"].get("merge_after_train"):
        return
    if not config["export"].get("enabled"):
        return
    from export_model import merge_lora_adapter

    merge_lora_adapter(config)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    patch_accelerate_barrier()
    bind_local_cuda_device()
    visible = check_gpu_allocation(expect_fsdp=using_fsdp() or world_size() > 1)

    if config["training"].get("use_liger") and config["training"].get("loss_type") == "chunked_nll":
        raise SystemExit("use_liger is incompatible with loss_type=chunked_nll.")

    tokenizer = configure_tokenizer(config)
    if use_tokenized_dataset(config):
        train_dataset, eval_dataset = load_tokenized_datasets(config)
    else:
        train_dataset, eval_dataset = build_datasets(config, tokenizer)
    print_summary(config, len(train_dataset), len(eval_dataset) if eval_dataset is not None else 0)

    if args.dry_run:
        print("Dry run complete; no training launched.")
        return

    Path(config["run"]["output_dir"]).mkdir(parents=True, exist_ok=True)
    Path(config["run"]["logging_dir"]).mkdir(parents=True, exist_ok=True)
    grad_accum = gradient_accumulation_steps(config, world_size())
    if visible < world_size() and world_size() > 1:
        raise SystemExit(f"WORLD_SIZE={world_size()} but only {visible} visible GPUs.")

    if use_tokenized_dataset(config):
        training_args = TrainingArguments(**training_arguments_kwargs(config, grad_accum))
        trainer = Trainer(
            model=build_model(config),
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
            data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        )
    else:
        sft_config = SFTConfig(**trainer_kwargs(config, grad_accum))
        trainer = SFTTrainer(
            model=config["model"]["name_or_path"],
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            args=sft_config,
            peft_config=build_peft_config(config),
        )
    trainer.train(resume_from_checkpoint=config["training"].get("resume_from_checkpoint"))

    if getattr(trainer, "is_fsdp_enabled", False):
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
    trainer.save_model(config["run"]["output_dir"])
    tokenizer.save_pretrained(config["run"]["output_dir"])
    maybe_export(config, skip_export=args.skip_export)


if __name__ == "__main__":
    main()
