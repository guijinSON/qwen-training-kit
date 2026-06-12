from __future__ import annotations

from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

from utils import generate_conversation_teacher, normalize_superior_reasoning_row


def _cap_dataset(dataset: Dataset, max_samples: int | None) -> Dataset:
    if max_samples is None or max_samples <= 0:
        return dataset
    return dataset.select(range(min(max_samples, len(dataset))))


def _load_raw(config: dict[str, Any]) -> Dataset:
    data = config["data"]
    path_value = data.get("data_path")
    path = Path(path_value) if path_value else None
    if path is not None and path.exists():
        return load_dataset("json", data_files=str(path), split="train", cache_dir=data.get("cache_dir"))
    return load_dataset(
        data["dataset_name"],
        data.get("config") or None,
        split=data.get("split", "train"),
        cache_dir=data.get("cache_dir"),
    )


def _normalize(raw: Dataset, num_proc: int) -> Dataset:
    if "teacher_reasoning" in raw.column_names and "question" in raw.column_names:
        return raw
    if "input" not in raw.column_names or "output" not in raw.column_names:
        raise SystemExit(
            "Superior-Reasoning processor expects question/teacher_reasoning/answer "
            "or input/output columns."
        )
    return raw.map(
        lambda row: normalize_superior_reasoning_row({"input": row["input"], "output": row["output"]}),
        num_proc=num_proc,
        desc="normalize superior reasoning",
    )


def _to_text_dataset(dataset: Dataset, tokenizer: AutoTokenizer, num_proc: int, desc: str) -> Dataset:
    mapped = dataset.map(generate_conversation_teacher, num_proc=num_proc, desc=f"conversations ({desc})")
    texts: list[str] = []
    for conversation in tqdm(mapped["conversations"], desc=f"chat template ({desc})"):
        texts.append(
            tokenizer.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=False,
            )
        )
    return Dataset.from_dict({"text": texts})


def build_dataset(config: dict[str, Any], tokenizer: AutoTokenizer) -> tuple[Dataset, Dataset | None]:
    data = config["data"]
    num_proc = int(data.get("num_proc") or 1)
    raw = _normalize(_load_raw(config), num_proc=num_proc)
    raw = raw.filter(lambda row: bool(row.get("teacher_reasoning")), num_proc=num_proc, desc="filter reasoning")
    raw = _cap_dataset(raw, data.get("max_samples"))

    val_size = int(data.get("validation_size") or 0)
    if val_size > 0:
        if len(raw) <= val_size:
            raise SystemExit(f"validation_size={val_size} requires more than {val_size} rows; got {len(raw)}")
        split = raw.train_test_split(test_size=val_size, seed=int(data.get("validation_seed") or 42), shuffle=True)
        train_raw, eval_raw = split["train"], split["test"]
    else:
        train_raw, eval_raw = raw, None

    train_text = _to_text_dataset(train_raw, tokenizer, num_proc=num_proc, desc="train")
    eval_text = _to_text_dataset(eval_raw, tokenizer, num_proc=num_proc, desc="eval") if eval_raw is not None else None
    return train_text.shuffle(seed=int(config["run"].get("seed", 42))), eval_text
