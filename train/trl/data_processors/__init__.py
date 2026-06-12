from __future__ import annotations

from collections.abc import Callable
from typing import Any

from datasets import Dataset
from transformers import AutoTokenizer

from .boxed_after_think import build_dataset as build_boxed_after_think_dataset
from .superior_reasoning import build_dataset as build_superior_reasoning_dataset

Processor = Callable[[dict[str, Any], AutoTokenizer], tuple[Dataset, Dataset | None]]

PROCESSORS: dict[str, Processor] = {
    "boxed_after_think": build_boxed_after_think_dataset,
    "superior_reasoning": build_superior_reasoning_dataset,
}


def build_datasets(config: dict[str, Any], tokenizer: AutoTokenizer) -> tuple[Dataset, Dataset | None]:
    name = config["data"].get("processor", "superior_reasoning")
    try:
        processor = PROCESSORS[name]
    except KeyError as exc:
        known = ", ".join(sorted(PROCESSORS))
        raise SystemExit(f"Unknown data processor {name!r}. Known processors: {known}") from exc
    return processor(config, tokenizer)
