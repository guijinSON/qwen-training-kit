#!/usr/bin/env python3
"""SFT on small-model rewritten reasoning traces (same config as train_distill.py)."""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def using_fsdp() -> bool:
    return os.environ.get("ACCELERATE_USE_FSDP", "false").lower() == "true"


def cuda_env_gpu_count() -> int | None:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw or raw.lower() == "all":
        return None
    return len([x for x in raw.split(",") if x.strip() != ""])


def check_gpu_allocation(*, expect_fsdp: bool = False) -> int:
    """Return torch-visible GPU count; warn when Slurm lists more GPUs than are bound."""
    if not torch.cuda.is_available():
        return 0
    visible = torch.cuda.device_count()
    listed = cuda_env_gpu_count()
    slurm_n = os.environ.get("SLURM_GPUS_ON_NODE") or os.environ.get("SLURM_JOB_NUM_GPUS")
    if listed is not None and listed > visible:
        print(
            "=" * 80,
            file=sys.stderr,
        )
        print(
            f"GPU mismatch: CUDA_VISIBLE_DEVICES lists {listed} GPU(s), "
            f"but PyTorch only sees {visible} ({torch.cuda.get_device_name(0)}).",
            file=sys.stderr,
        )
        if slurm_n:
            print(f"  SLURM_GPUS_ON_NODE / JOB_NUM_GPUS = {slurm_n}", file=sys.stderr)
        print(
            "Your shell is not bound to all listed GPUs. FSDP with --num_processes 4 "
            "will fail (duplicate GPU / invalid device ordinal).\n"
            "Fix: start an interactive job that binds every GPU, e.g.\n"
            "  salloc --partition=dell_rtx3090 --gres=gpu:4 --cpus-per-task=8\n"
            "Then verify:\n"
            "  python -c \"import torch; print(torch.cuda.device_count())\"  # must be 4\n"
            "  accelerate launch --config_file fsdp_config.yaml --num_processes 4 ...",
            file=sys.stderr,
        )
        print("=" * 80, file=sys.stderr)
    if expect_fsdp and visible < 4 and world_size() <= 1:
        print(
            f"NOTE: FSDP 4B @ 4k expects ~4 GPUs; this process sees {visible}.",
            file=sys.stderr,
        )
    return visible


def bind_local_cuda_device() -> None:
    """Assign one distinct GPU per rank (required for NCCL / FSDP)."""
    import torch

    if world_size() > 1 and not torch.cuda.is_available():
        raise SystemExit("Distributed run requested but CUDA is not available.")
    if not torch.cuda.is_available():
        return
    visible = torch.cuda.device_count()
    if visible == 0:
        raise SystemExit(
            "No CUDA devices visible. Check Slurm/CUDA_VISIBLE_DEVICES before launching."
        )
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ws = world_size()
    if visible >= ws:
        torch.cuda.set_device(local_rank)
    else:
        torch.cuda.set_device(0)


def patch_accelerate_barrier() -> None:
    """Avoid accelerate using local_process_index as a CUDA ordinal (breaks on Slurm)."""
    from accelerate.state import DistributedType, PartialState

    _distributed_barrier_types = (
        DistributedType.MULTI_GPU,
        DistributedType.MULTI_MLU,
        DistributedType.MULTI_SDAA,
        DistributedType.MULTI_MUSA,
        DistributedType.MULTI_NPU,
        DistributedType.MULTI_XPU,
        DistributedType.MULTI_CPU,
        DistributedType.MULTI_HPU,
        DistributedType.DEEPSPEED,
        DistributedType.FSDP,
    )

    def wait_for_everyone(self: PartialState) -> None:
        if self.distributed_type in _distributed_barrier_types:
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
        elif self.distributed_type == DistributedType.XLA:
            import torch_xla.core.xla_model as xm

            xm.rendezvous("accelerate.utils.wait_for_everyone")

    PartialState.wait_for_everyone = wait_for_everyone  # type: ignore[method-assign]


import torch  # noqa: E402

patch_accelerate_barrier()
bind_local_cuda_device()

from datasets import Dataset, load_dataset  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SFT on rewritten_reasoning + answer from rewrite_dataset.py JSONL.",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "rewritten_dataset.jsonl",
        help="JSONL from rewrite_dataset.py (question, rewritten_reasoning, answer).",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-4B-Base",
        help="Student checkpoint to fine-tune.",
    )
    parser.add_argument("--output-dir", default="qwen3-4b-base-rewrite-sft")
    parser.add_argument(
        "--max-length",
        type=int,
        default=24512,
        help="Max sequence length; longer examples are truncated, not dropped.",
    )
    parser.add_argument("--num-proc", type=int, default=4)
    parser.add_argument(
        "--per-device-train-batch-size",
        type=int,
        default=1,
        help="Per-GPU micro-batch (keep at 1 for 0.6B-4B @ 4k+ on RTX 3090).",
    )
    parser.add_argument(
        "--global-batch-size",
        type=int,
        default=32,
        help="Target global batch = per_device * world_size * grad_accum.",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=None,
        help="If omitted, computed from --global-batch-size and GPU count.",
    )
    parser.add_argument(
        "--num-train-epochs",
        type=float,
        default=2.0,
        help="Full passes over the training JSONL (use this instead of a small max_steps).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional cap; default trains for --num-train-epochs.",
    )
    parser.add_argument(
        "--sample-train",
        type=int,
        default=5000,
        help="Max training rows (default: 2000). Pass 0 or a negative value for no cap.",
    )
    parser.add_argument(
        "--val-size",
        type=int,
        default=0,
        help="Hold out this many rows from --data for validation (0 = disabled).",
    )
    parser.add_argument(
        "--val-seed",
        type=int,
        default=42,
        help="Seed for train/val split (applied after --sample-train cap).",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        default=None,
        help="Run validation every N steps (default: same as --save-steps).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help="Default: 1e-4 with --lora, else 2e-5 for full fine-tune.",
    )
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument(
        "--use-liger",
        action="store_true",
        help="Liger fused CE saves forward memory but backward grad_weight can OOM at 4k on 24GB GPUs.",
    )
    parser.add_argument(
        "--loss-type",
        choices=("chunked_nll", "nll", "dft"),
        default="chunked_nll",
        help="chunked_nll (default) chunks lm_head CE for 4k+ on RTX 3090; incompatible with --use-liger.",
    )
    parser.add_argument(
        "--activation-offloading",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Offload activations to CPU. Unstable with chunked_nll on 24GB; prefer FSDP launch.",
    )
    parser.add_argument(
        "--packing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pack short examples to max_length (higher throughput, much higher VRAM on 4k). Default: off.",
    )
    lora = parser.add_argument_group("LoRA (PEFT)")
    lora.add_argument(
        "--lora",
        action="store_true",
        help="Train LoRA adapters only (fits 4k on 4x3090 with FSDP; much lower VRAM than full SFT).",
    )
    lora.add_argument("--lora-r", type=int, default=64, help="LoRA rank.")
    lora.add_argument("--lora-alpha", type=int, default=128, help="LoRA alpha (often 2*r).")
    lora.add_argument("--lora-dropout", type=float, default=0.05)
    lora.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
        help="Comma-separated module names (do not include lm_head with chunked_nll).",
    )
    return parser.parse_args()


QWEN3_LORA_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def resolve_learning_rate(args: argparse.Namespace) -> float:
    if args.learning_rate is not None:
        return args.learning_rate
    return 1e-4 if args.lora else 2e-5


def build_peft_config(args: argparse.Namespace):
    if not args.lora:
        return None
    from peft import LoraConfig, TaskType

    targets = [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
    if "lm_head" in targets:
        raise SystemExit(
            "Do not put lm_head in --lora-target-modules when using chunked_nll loss."
        )
    return LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=targets or list(QWEN3_LORA_TARGETS),
    )


from trl import SFTConfig, SFTTrainer  # noqa: E402

from utils import generate_conversation  # noqa: E402


def configure_tokenizer(tokenizer: AutoTokenizer) -> AutoTokenizer:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def sample_train_limit(args: argparse.Namespace) -> int | None:
    if args.sample_train is None or args.sample_train <= 0:
        return None
    return args.sample_train


def load_rewrite_dataset(args: argparse.Namespace) -> Dataset:
    if not args.data.exists():
        raise SystemExit(
            f"Missing {args.data}. Run rewrite first:\n"
            f"  ./run_rewrite_train.sh --rewrite-only --resume"
        )

    print(f"Loading rewritten JSONL: {args.data}")
    dataset = load_dataset("json", data_files=str(args.data), split="train")
    required = {"question", "rewritten_reasoning", "answer"}
    missing = required - set(dataset.column_names)
    if missing:
        raise SystemExit(f"JSONL missing columns {missing}; got {dataset.column_names}")

    cap = sample_train_limit(args)
    if cap is not None:
        dataset = dataset.select(range(min(cap, len(dataset))))
    return dataset


def split_train_val(
    dataset: Dataset,
    *,
    val_size: int,
    val_seed: int,
) -> tuple[Dataset, Dataset | None]:
    if val_size <= 0:
        return dataset, None
    if len(dataset) <= val_size:
        raise SystemExit(
            f"--val-size {val_size} requires more than {val_size} rows; got {len(dataset)}."
        )
    split = dataset.train_test_split(test_size=val_size, seed=val_seed, shuffle=True)
    return split["train"], split["test"]


def build_text_dataset(
    dataset: Dataset,
    tokenizer: AutoTokenizer,
    *,
    num_proc: int,
    desc: str,
) -> Dataset:
    mapped = dataset.map(
        generate_conversation,
        num_proc=num_proc,
        desc=f"conversations ({desc})",
    )
    texts = []
    for conversation in tqdm(mapped["conversations"], desc=f"chat template ({desc})"):
        texts.append(
            tokenizer.apply_chat_template(
                conversation,
                tokenize=False,
                add_generation_prompt=False,
            )
        )
    return Dataset.from_dict({"text": texts})


def main() -> None:
    args = parse_args()
    bind_local_cuda_device()  # re-bind after torchrun sets LOCAL_RANK
    visible_gpus = check_gpu_allocation(expect_fsdp=using_fsdp() or world_size() > 1)

    if args.use_liger and args.loss_type == "chunked_nll":
        raise SystemExit("--use-liger is incompatible with --loss-type chunked_nll; use nll or dft.")

    if not args.lora and args.max_length >= 4096:
        print(
            "WARNING: full fine-tune @ max_length>=4096 often OOMs on 24GB GPUs during chunked_nll backward. "
            "Use --lora (recommended) or lower --max-length (e.g. 2048).",
            file=sys.stderr,
        )

    learning_rate = resolve_learning_rate(args)
    peft_config = build_peft_config(args)

    gpus = world_size()
    grad_accum = args.gradient_accumulation_steps
    if grad_accum is None:
        denom = args.per_device_train_batch_size * gpus
        grad_accum = max(1, args.global_batch_size // denom)

    effective_global_batch = args.per_device_train_batch_size * gpus * grad_accum

    tokenizer = configure_tokenizer(AutoTokenizer.from_pretrained(args.model))

    if visible_gpus < gpus and world_size() > 1:
        raise SystemExit(
            f"Each rank must see at least one distinct GPU (WORLD_SIZE={gpus}, "
            f"torch.cuda.device_count()={visible_gpus}). Re-request the Slurm job or "
            "set --num_processes to the number of GPUs PyTorch can access."
        )

    if gpus == 1 and visible_gpus < 4 and not using_fsdp():
        print(
            "WARNING: full 4B SFT on RTX 3090 needs FSDP across ~4 GPUs. "
            "PyTorch must see 4 devices before launch:\n"
            "  python -c \"import torch; print(torch.cuda.device_count())\"\n"
            "Then:\n"
            "  accelerate launch --config_file fsdp_config.yaml "
            f"--num_processes {max(visible_gpus, 1)} train_rewrite.py [args...]",
            file=sys.stderr,
        )

    print("=" * 80)
    print("Loading rewritten traces for SFT (rewritten_reasoning + answer)")
    print("=" * 80)

    dataset = load_rewrite_dataset(args)
    train_raw, eval_raw = split_train_val(
        dataset,
        val_size=args.val_size,
        val_seed=args.val_seed,
    )

    num_train_rows = len(train_raw)
    num_val_rows = len(eval_raw) if eval_raw is not None else 0
    steps_per_epoch = math.ceil(num_train_rows / effective_global_batch)
    total_steps = (
        args.max_steps
        if args.max_steps is not None
        else math.ceil(steps_per_epoch * args.num_train_epochs)
    )

    print("=" * 80)
    print("Training schedule")
    print(f"  train_rows:        {num_train_rows:,}")
    print(f"  val_rows:          {num_val_rows:,}")
    print(f"  gpus:              {gpus}")
    print(f"  per_device_batch:  {args.per_device_train_batch_size}")
    print(f"  grad_accum:        {grad_accum}")
    print(f"  global_batch:      {effective_global_batch}")
    print(f"  steps/epoch:       {steps_per_epoch:,}")
    print(f"  num_train_epochs:  {args.num_train_epochs}")
    print(f"  total_steps:       {total_steps:,}" + (" (capped)" if args.max_steps else ""))
    print(f"  learning_rate:     {learning_rate}")
    print(f"  lora:              {args.lora}")
    if args.lora:
        print(f"  lora_r/alpha:      {args.lora_r}/{args.lora_alpha}")
    print(f"  loss_type:         {args.loss_type}")
    print(f"  packing:           {args.packing}")
    print(f"  use_liger:         {args.use_liger}")
    print(f"  act_offloading:    {args.activation_offloading}")
    print(f"  fsdp:              {using_fsdp()}")
    print("=" * 80)

    print("=" * 80)
    print("Formatting conversations (rewritten reasoning + answer)...")
    print("=" * 80)

    train_text = build_text_dataset(
        train_raw, tokenizer, num_proc=args.num_proc, desc="train"
    )
    print(
        f"Prepared {len(train_text):,} train examples "
        f"(truncation at {args.max_length} via SFTTrainer)"
    )
    train_text = train_text.shuffle(seed=42)

    eval_text = None
    if eval_raw is not None:
        eval_text = build_text_dataset(
            eval_raw, tokenizer, num_proc=args.num_proc, desc="val"
        )
        print(f"Prepared {len(eval_text):,} val examples")

    eval_steps = args.eval_steps if args.eval_steps is not None else args.save_steps

    sft_kwargs: dict = dict(
        output_dir=args.output_dir,
        dataset_text_field="text",
        max_length=args.max_length,
        packing=args.packing,
        dataset_num_proc=args.num_proc,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        optim="adamw_torch_fused",
        # FSDP config sets fsdp_activation_checkpointing; Trainer rejects both enabled.
        gradient_checkpointing=not using_fsdp(),
        bf16=True,
        dataloader_num_workers=4,
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        ddp_find_unused_parameters=False,
        report_to="wandb",
        # device_map must be None: trl's create_model_from_path defaults to "auto", which
        # shards across GPUs and leaves CPU tensors that break Liger Triton kernels.
        model_init_kwargs={
            "attn_implementation": "sdpa",
            "device_map": None,
            "dtype": "bfloat16",
        },
        use_liger_kernel=args.use_liger,
        loss_type=args.loss_type,
        activation_offloading=args.activation_offloading,
    )
    if args.max_steps is not None:
        sft_kwargs["max_steps"] = args.max_steps
    else:
        sft_kwargs["num_train_epochs"] = args.num_train_epochs

    if eval_text is not None:
        sft_kwargs.update(
            eval_strategy="steps",
            eval_steps=eval_steps,
            per_device_eval_batch_size=1,
        )

    trainer = SFTTrainer(
        model=args.model,
        train_dataset=train_text,
        eval_dataset=eval_text,
        processing_class=tokenizer,
        args=SFTConfig(**sft_kwargs),
        peft_config=peft_config,
    )

    print("=" * 80)
    print("Starting training...")
    print("=" * 80)

    trainer.train()
    trainer.save_model(args.output_dir)

    print("=" * 80)
    print(f"Saved to {args.output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
