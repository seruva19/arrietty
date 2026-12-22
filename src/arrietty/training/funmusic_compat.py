from __future__ import annotations

import sys
import os
from importlib.util import find_spec
from types import ModuleType
from typing import Any, Iterator, Mapping


class _ReplayLoader:
    def __init__(self, first: Any, remainder: Iterator[Any]) -> None:
        self._first = first
        self._remainder = remainder

    def __iter__(self) -> Iterator[Any]:
        yield self._first
        yield from self._remainder


def compatible_attention_kwargs(
    kwargs: Mapping[str, Any], *, flash_attention_available: bool
) -> dict[str, Any]:
    """Use native SDPA when upstream hard-codes unavailable FlashAttention 2."""
    result = dict(kwargs)
    if (
        result.get("attn_implementation") == "flash_attention_2"
        and not flash_attention_available
    ):
        result["attn_implementation"] = "sdpa"
    return result


def install_attention_compat() -> bool:
    try:
        available = find_spec("flash_attn") is not None
    except (ImportError, ValueError):
        available = False
    if available:
        return False

    from transformers import Qwen2ForCausalLM

    original_from_pretrained = Qwen2ForCausalLM.from_pretrained
    original_from_config = Qwen2ForCausalLM._from_config

    def from_pretrained(_cls: type[Any], *args: Any, **kwargs: Any) -> Any:
        return original_from_pretrained(
            *args,
            **compatible_attention_kwargs(kwargs, flash_attention_available=False),
        )

    def from_config(_cls: type[Any], *args: Any, **kwargs: Any) -> Any:
        return original_from_config(
            *args,
            **compatible_attention_kwargs(kwargs, flash_attention_available=False),
        )

    Qwen2ForCausalLM.from_pretrained = classmethod(from_pretrained)
    Qwen2ForCausalLM._from_config = classmethod(from_config)
    return True


def install_single_rank_dataset_compat() -> bool:
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        return False
    from inspiremusic.dataset import dataset as dataset_module

    original = dataset_module.Dataset

    def dataset(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("mode", "train") == "train" and kwargs.get("partition") is True:
            kwargs = dict(kwargs)
            kwargs["shuffle"] = False
            kwargs["partition"] = False
        return original(*args, **kwargs)

    dataset_module.Dataset = dataset
    return True


def install_dataset_preflight() -> None:
    from inspiremusic.utils import train_utils

    original = train_utils.init_dataset_and_dataloader

    def init(*args: Any, **kwargs: Any) -> Any:
        result = original(*args, **kwargs)
        train_loader = result[2]
        iterator = iter(train_loader)
        try:
            batch = next(iterator)
        except StopIteration as exc:
            raise RuntimeError("FunMusic training dataset produced no batches") from exc
        print(f"[dataset] FunMusic train preflight batch has {len(batch['utts'])} examples", flush=True)
        return result[:2] + (_ReplayLoader(batch, iterator),) + result[3:]

    train_utils.init_dataset_and_dataloader = init


def install_deepspeed_ddp_compat() -> bool:
    """Provide symbols FunMusic imports unconditionally in torch-DDP mode."""
    try:
        import deepspeed  # noqa: F401
    except ImportError:
        pass
    else:
        return False

    def unavailable(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("DeepSpeed functions are unavailable in FunMusic torch-DDP mode")

    root = ModuleType("deepspeed")
    runtime = ModuleType("deepspeed.runtime")
    zero = ModuleType("deepspeed.runtime.zero")
    stage = ModuleType("deepspeed.runtime.zero.stage_1_and_2")
    root.add_config_arguments = lambda parser: parser  # type: ignore[attr-defined]
    root.init_distributed = unavailable  # type: ignore[attr-defined]
    root.initialize = unavailable  # type: ignore[attr-defined]
    stage.estimate_zero2_model_states_mem_needs_all_live = unavailable  # type: ignore[attr-defined]
    root.runtime = runtime  # type: ignore[attr-defined]
    runtime.zero = zero  # type: ignore[attr-defined]
    zero.stage_1_and_2 = stage  # type: ignore[attr-defined]
    sys.modules.update({
        "deepspeed": root,
        "deepspeed.runtime": runtime,
        "deepspeed.runtime.zero": zero,
        "deepspeed.runtime.zero.stage_1_and_2": stage,
    })
    return True
