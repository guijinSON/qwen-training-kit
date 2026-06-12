from __future__ import annotations

import os
import sys

import torch


def world_size() -> int:
    return int(os.environ.get("WORLD_SIZE", "1"))


def using_fsdp() -> bool:
    return os.environ.get("ACCELERATE_USE_FSDP", "false").lower() == "true"


def cuda_env_gpu_count() -> int | None:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not raw or raw.lower() == "all":
        return None
    return len([item for item in raw.split(",") if item.strip()])


def bind_local_cuda_device() -> None:
    if world_size() > 1 and not torch.cuda.is_available():
        raise SystemExit("Distributed run requested but CUDA is not available.")
    if not torch.cuda.is_available():
        return
    visible = torch.cuda.device_count()
    if visible == 0:
        raise SystemExit("No CUDA devices visible. Check CUDA_VISIBLE_DEVICES before launching.")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank if visible >= world_size() else 0)


def check_gpu_allocation(*, expect_fsdp: bool = False) -> int:
    if not torch.cuda.is_available():
        return 0
    visible = torch.cuda.device_count()
    listed = cuda_env_gpu_count()
    if listed is not None and listed > visible:
        print("=" * 80, file=sys.stderr)
        print(
            f"GPU mismatch: CUDA_VISIBLE_DEVICES lists {listed} GPU(s), "
            f"but PyTorch sees {visible}.",
            file=sys.stderr,
        )
        print("Use a shell/job that binds every requested GPU before FSDP launch.", file=sys.stderr)
        print("=" * 80, file=sys.stderr)
    if expect_fsdp and visible < world_size() and world_size() > 1:
        raise SystemExit(
            f"WORLD_SIZE={world_size()} requires at least that many visible GPUs; got {visible}."
        )
    return visible


def patch_accelerate_barrier() -> None:
    from accelerate.state import DistributedType, PartialState

    barrier_types = {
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
    }

    def wait_for_everyone(self: PartialState) -> None:
        if self.distributed_type in barrier_types:
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
        elif self.distributed_type == DistributedType.XLA:
            import torch_xla.core.xla_model as xm

            xm.rendezvous("accelerate.utils.wait_for_everyone")

    PartialState.wait_for_everyone = wait_for_everyone  # type: ignore[method-assign]
