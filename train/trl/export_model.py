#!/usr/bin/env python3
from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
TRL_DIR = Path(__file__).resolve().parent
for path in (ROOT, TRL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import load_config


def _save_pretrained(model: Any, output_dir: str, max_shard_size: str) -> None:
    kwargs: dict[str, Any] = {"max_shard_size": max_shard_size}
    if "safe_serialization" in inspect.signature(model.save_pretrained).parameters:
        kwargs["safe_serialization"] = True
    model.save_pretrained(output_dir, **kwargs)


def merge_lora_adapter(config: dict[str, Any]) -> None:
    if not config["lora"].get("enabled"):
        print("LoRA disabled; merged export skipped.")
        return

    output_dir = Path(config["run"]["output_dir"])
    merged_dir = Path(config["export"]["merged_output_dir"])
    if not output_dir.exists():
        raise SystemExit(f"Missing adapter/training output: {output_dir}")

    model_cfg = config["model"]
    dtype_name = str(model_cfg.get("dtype", "bfloat16"))
    dtype = getattr(torch, dtype_name)
    print("Loading base model " + str(model_cfg["name_or_path"]) + " on CPU for LoRA merge...")
    base = AutoModelForCausalLM.from_pretrained(
        model_cfg["name_or_path"],
        torch_dtype=dtype,
        device_map="cpu",
        trust_remote_code=bool(model_cfg.get("trust_remote_code", True)),
        attn_implementation=model_cfg.get("attn_implementation"),
    )
    peft_model = PeftModel.from_pretrained(base, str(output_dir))
    peft_model.eval()
    print(f"Merging adapter from {output_dir} -> {merged_dir}")
    merged = peft_model.merge_and_unload(safe_merge=bool(config["export"].get("safe_merge", True)))
    merged_dir.mkdir(parents=True, exist_ok=True)
    _save_pretrained(merged, str(merged_dir), str(config["export"].get("max_shard_size", "5GB")))

    tokenizer_name = model_cfg.get("tokenizer_name_or_path") or model_cfg["name_or_path"]
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", True)),
    )
    tokenizer.save_pretrained(merged_dir)
    print(f"Saved merged model to {merged_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge YAML-trained LoRA adapter into the base model.")
    parser.add_argument("--config", "--yaml", required=True, help="Training YAML config.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merge_lora_adapter(load_config(args.config))


if __name__ == "__main__":
    main()
