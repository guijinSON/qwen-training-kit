from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CONFIG: dict[str, Any] = {
    "run": {
        "name": "superior-reasoning-5k-lora",
        "output_dir": "runs/superior-reasoning-5k-lora/model",
        "logging_dir": "runs/superior-reasoning-5k-lora/logs",
        "seed": 42,
    },
    "model": {
        "name_or_path": "Qwen/Qwen3-4B-Base",
        "tokenizer_name_or_path": None,
        "trust_remote_code": True,
        "attn_implementation": "sdpa",
        "dtype": "bfloat16",
    },
    "data": {
        "processor": "superior_reasoning",
        "dataset_name": "Alibaba-Apsara/Superior-Reasoning-SFT-gpt-oss-120b",
        "config": "stage1",
        "split": "train",
        "data_path": "data/Superior-Reasoning-SFT-gpt-oss-120b.jsonl",
        "max_samples": 5000,
        "num_proc": 4,
        "validation_size": 0,
        "validation_seed": 42,
        "cache_dir": "data/cache",
        "use_tokenized": False,
        "tokenized_path": None,
    },
    "training": {
        "max_seq_length": 4096,
        "packing": False,
        "per_device_train_batch_size": 1,
        "global_batch_size": 32,
        "gradient_accumulation_steps": None,
        "num_train_epochs": 1.0,
        "max_steps": None,
        "learning_rate": None,
        "warmup_ratio": 0.03,
        "save_steps": 500,
        "logging_steps": 10,
        "save_total_limit": 2,
        "bf16": True,
        "gradient_checkpointing": None,
        "dataloader_num_workers": 4,
        "report_to": "none",
        "lr_scheduler_type": "cosine",
        "optim": "adamw_torch_fused",
        "loss_type": "chunked_nll",
        "use_liger": False,
        "activation_offloading": False,
        "resume_from_checkpoint": None,
    },
    "lora": {
        "enabled": True,
        "r": 64,
        "alpha": 128,
        "dropout": 0.05,
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "merge_after_train": True,
    },
    "export": {
        "enabled": True,
        "merged_output_dir": "runs/superior-reasoning-5k-lora/merged",
        "max_shard_size": "5GB",
        "safe_merge": True,
    },
}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    with config_path.open(encoding="utf-8") as handle:
        user_config = yaml.safe_load(handle) or {}
    config = deep_merge(DEFAULT_CONFIG, user_config)
    config["_config_path"] = str(config_path)
    return resolve_paths(config)


def repo_path(value: str | Path | None) -> str | None:
    if value is None:
        return None
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str((ROOT / path).resolve())


def resolve_paths(config: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(config)
    config["run"]["output_dir"] = repo_path(config["run"]["output_dir"])
    config["run"]["logging_dir"] = repo_path(config["run"]["logging_dir"])
    config["data"]["data_path"] = repo_path(config["data"].get("data_path"))
    config["data"]["cache_dir"] = repo_path(config["data"].get("cache_dir"))
    config["data"]["tokenized_path"] = repo_path(config["data"].get("tokenized_path"))
    config["export"]["merged_output_dir"] = repo_path(config["export"].get("merged_output_dir"))
    return config


def report_to_value(raw: Any) -> str | list[str] | None:
    if raw is None:
        return None
    if isinstance(raw, list):
        return raw
    if str(raw).lower() in {"none", "null", "false", "off"}:
        return "none"
    return str(raw)


def resolve_learning_rate(config: dict[str, Any]) -> float:
    value = config["training"].get("learning_rate")
    if value is not None:
        return float(value)
    return 1e-4 if config["lora"].get("enabled") else 2e-5


def gradient_accumulation_steps(config: dict[str, Any], world_size: int) -> int:
    explicit = config["training"].get("gradient_accumulation_steps")
    if explicit is not None:
        return int(explicit)
    per_device = int(config["training"]["per_device_train_batch_size"])
    global_batch = int(config["training"]["global_batch_size"])
    return max(1, global_batch // max(1, per_device * world_size))
