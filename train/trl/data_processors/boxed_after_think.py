from __future__ import annotations

from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset
from transformers import AutoTokenizer


THINK_CLOSE = "</think>"
BOXED_MARKER = "\\boxed"


def _cap_dataset(dataset: Dataset, max_samples: int | None) -> Dataset:
    if max_samples is None or max_samples <= 0:
        return dataset
    return dataset.select(range(min(max_samples, len(dataset))))


def _load_raw(config: dict[str, Any]) -> Dataset:
    data = config["data"]
    path_value = data.get("data_path")
    if not path_value:
        raise SystemExit("boxed_after_think processor requires data.data_path.")
    path = Path(path_value)
    if not path.exists():
        raise SystemExit(f"boxed_after_think data_path does not exist: {path}")
    return load_dataset("json", data_files=str(path), split="train", cache_dir=data.get("cache_dir"))


def _has_boxed_after_think(row: dict[str, Any]) -> bool:
    question = row.get("question")
    raw_response = row.get("raw_response")
    if not isinstance(question, str) or not question.strip():
        return False
    if not isinstance(raw_response, str) or not raw_response.strip():
        return False
    think_pos = raw_response.rfind(THINK_CLOSE)
    if think_pos == -1:
        return False
    return BOXED_MARKER in raw_response[think_pos + len(THINK_CLOSE):]


def _to_text_dataset(dataset: Dataset, tokenizer: AutoTokenizer, desc: str) -> Dataset:
    def to_text_batch(batch: dict[str, list[Any]]) -> dict[str, list[str]]:
        texts: list[str] = []
        for question, raw_response in zip(batch["question"], batch["raw_response"], strict=True):
            conversation = [
                {"role": "user", "content": question},
                {"role": "assistant", "content": raw_response},
            ]
            texts.append(
                tokenizer.apply_chat_template(
                    conversation,
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        return {"text": texts}

    return dataset.map(
        to_text_batch,
        batched=True,
        batch_size=64,
        remove_columns=list(dataset.column_names),
        desc=f"chat template ({desc})",
    )


def build_dataset(config: dict[str, Any], tokenizer: AutoTokenizer) -> tuple[Dataset, Dataset | None]:
    data = config["data"]
    num_proc = int(data.get("num_proc") or 1)
    raw = _load_raw(config)
    raw = raw.filter(_has_boxed_after_think, num_proc=num_proc, desc="filter boxed after think")
    raw = _cap_dataset(raw, data.get("max_samples"))

    val_size = int(data.get("validation_size") or 0)
    if val_size > 0:
        if len(raw) <= val_size:
            raise SystemExit(f"validation_size={val_size} requires more than {val_size} rows; got {len(raw)}")
        split = raw.train_test_split(test_size=val_size, seed=int(data.get("validation_seed") or 42), shuffle=True)
        train_raw, eval_raw = split["train"], split["test"]
    else:
        train_raw, eval_raw = raw, None

    train_text = _to_text_dataset(train_raw, tokenizer, desc="train")
    eval_text = _to_text_dataset(eval_raw, tokenizer, desc="eval") if eval_raw is not None else None
    return train_text.shuffle(seed=int(config["run"].get("seed", 42))), eval_text
