#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
TRL_DIR = Path(__file__).resolve().parent
for path in (ROOT, TRL_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from config import load_config
from data_processors import build_datasets
from train import configure_tokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build and save a tokenized dataset for Trainer-based SFT.")
    parser.add_argument("--config", "--yaml", required=True, help="YAML config path.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing tokenized dataset path.")
    parser.add_argument("--dry-run", action="store_true", help="Build text data and tokenize a tiny sample without saving.")
    return parser.parse_args()


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: AutoTokenizer,
    *,
    max_length: int,
    num_proc: int,
    desc: str,
) -> Dataset:
    if "text" not in dataset.column_names:
        raise SystemExit(f"Expected a text column before tokenization; got {dataset.column_names}.")

    def tokenize_batch(batch: dict[str, list[Any]]) -> dict[str, list[Any]]:
        tokenized = tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        tokenized["labels"] = [list(input_ids) for input_ids in tokenized["input_ids"]]
        return tokenized

    return dataset.map(
        tokenize_batch,
        batched=True,
        num_proc=num_proc,
        remove_columns=list(dataset.column_names),
        desc=f"tokenize {desc}",
    )


def maybe_sample(dataset: Dataset, rows: int = 2) -> Dataset:
    return dataset.select(range(min(rows, len(dataset))))


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    data = config["data"]
    output_path_value = data.get("tokenized_path")
    if not output_path_value:
        raise SystemExit("Config must set data.tokenized_path for prepare_dataset.py.")
    output_path = Path(output_path_value)

    tokenizer = configure_tokenizer(config)
    train_text, eval_text = build_datasets(config, tokenizer)
    max_length = int(config["training"]["max_seq_length"])
    num_proc = int(data.get("num_proc") or 1)

    if args.dry_run:
        train_tokenized = tokenize_dataset(maybe_sample(train_text), tokenizer, max_length=max_length, num_proc=1, desc="train dry-run")
        eval_tokenized = (
            tokenize_dataset(maybe_sample(eval_text), tokenizer, max_length=max_length, num_proc=1, desc="eval dry-run")
            if eval_text is not None
            else None
        )
        summary = {
            "config": config.get("_config_path"),
            "tokenized_path": str(output_path),
            "train_rows": len(train_text),
            "eval_rows": len(eval_text) if eval_text is not None else 0,
            "dry_run_train_rows_tokenized": len(train_tokenized),
            "dry_run_eval_rows_tokenized": len(eval_tokenized) if eval_tokenized is not None else 0,
            "columns": train_tokenized.column_names,
            "max_seq_length": max_length,
        }
        print(json.dumps(summary, indent=2))
        print("Dry run complete; tokenized dataset was not saved.")
        return

    if output_path.exists():
        if not args.overwrite:
            raise SystemExit(f"Tokenized dataset already exists: {output_path}. Use --overwrite to replace it.")
        shutil.rmtree(output_path)

    train_tokenized = tokenize_dataset(train_text, tokenizer, max_length=max_length, num_proc=num_proc, desc="train")
    if eval_text is not None:
        eval_tokenized = tokenize_dataset(eval_text, tokenizer, max_length=max_length, num_proc=num_proc, desc="eval")
        dataset: Dataset | DatasetDict = DatasetDict({"train": train_tokenized, "eval": eval_tokenized})
    else:
        dataset = train_tokenized

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output_path))
    summary = {
        "config": config.get("_config_path"),
        "tokenized_path": str(output_path),
        "train_rows": len(train_tokenized),
        "eval_rows": len(eval_tokenized) if eval_text is not None else 0,
        "columns": train_tokenized.column_names,
        "max_seq_length": max_length,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
