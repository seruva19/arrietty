"""Sequential transformer block CPU/GPU swapping with async CUDA prefetch and ring buffers.

The implementation patches block ``forward`` methods instead of wrapping the
modules.  This deliberately leaves state-dict names unchanged.  During
training, a small autograd function recomputes a swapped block in backward;
therefore its parameters can return to CPU immediately after forward without
invalidating autograd's saved tensors.
"""
from __future__ import annotations

from contextvars import ContextVar
from copy import copy
from dataclasses import dataclass
from types import MethodType
from typing import Any, Callable, Iterable, Sequence

import torch
from torch import nn
from torch.utils._pytree import tree_map

from arrietty.block_swap_config import (  # noqa: F401
    DEFAULT_BLOCK_SWAP_ASYNC_PREFETCH,
    DEFAULT_BLOCK_SWAP_RING_SIZE,
    block_swap_requested,
)


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]

# A per-call adapter scale belongs to the forward graph, even if the block's
# native signature has no argument for it.
active_adapter_gate = ContextVar("active_adapter_gate", default=None)


@dataclass(frozen=True, slots=True)
class BlockSwapPlan:
    total_blocks: int
    resident_blocks: int
    swapped_indices: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class _TensorSlot:
    index: int


@dataclass(slots=True)
class _RingSlot:
    slot_id: int
    param_tensors: tuple[torch.Tensor, ...]
    buffer_tensors: tuple[torch.Tensor, ...]
    ready_event: Any = None
    compute_done_event: Any = None
    owner_index: int | None = None
    in_use: bool = False


@dataclass(slots=True)
class _PrefetchedBlock:
    index: int
    param_versions: tuple[tuple[int, int | None], ...]
    buffer_versions: tuple[tuple[int, int | None], ...]
    ready_event: Any
    slot: _RingSlot | None = None
    param_tensors: tuple[torch.Tensor, ...] = ()
    buffer_tensors: tuple[torch.Tensor, ...] = ()
    quant_states: list[tuple[nn.Module, nn.Parameter, Any]] | None = None


def find_sequential_blocks(model: nn.Module) -> tuple[nn.Module, ...]:
    """Find the largest homogeneous stack with distinct block instances."""
    candidates = (
        candidate for candidate in model.modules()
        if isinstance(candidate, nn.ModuleList) and len(candidate) >= 2
        and len({id(block) for block in candidate}) == len(candidate)
        and all(type(block) is type(candidate[0]) for block in candidate)
    )
    return tuple(max(candidates, key=len, default=()))


def find_spatial_transformer_blocks(model: nn.Module) -> tuple[nn.Module, ...] | None:
    """Collect the transformer stacks nested in a diffusion UNet."""
    if not isinstance(model, nn.Module):
        return None
    blocks = tuple(
        block for name, stack in model.named_modules()
        if name.rsplit(".", 1)[-1] == "transformer_blocks" and isinstance(stack, nn.ModuleList)
        for block in stack
    )
    return blocks or None


def resolve_block_swap_plan(config: Any, total_blocks: int) -> BlockSwapPlan:
    """Resolve count/residency controls, in their documented precedence order."""
    if total_blocks < 0:
        raise ValueError("total_blocks must not be negative")
    trainer = config.trainer
    swap_count = int(getattr(trainer, "block_swap_count", 0))
    resident_count = int(getattr(trainer, "block_swap_resident_blocks", -1))
    resident_fraction = float(getattr(trainer, "block_swap_resident_fraction", 1.0))
    if swap_count > 0:
        swapped = min(swap_count, total_blocks)
    elif resident_count >= 0:
        swapped = max(total_blocks - min(resident_count, total_blocks), 0)
    else:
        resident = min(int(total_blocks * resident_fraction), total_blocks)
        swapped = total_blocks - resident
    # Keep the leading blocks resident. A backend can provide a differently
    # ordered sequence if another residency policy is more useful.
    first_swapped = total_blocks - swapped
    return BlockSwapPlan(total_blocks, first_swapped, tuple(range(first_swapped, total_blocks)))


def _pack_tensors(value: Any, tensors: list[torch.Tensor]) -> Any:
    def pack(item: Any) -> Any:
        if torch.is_tensor(item):
            slot = _TensorSlot(len(tensors))
            tensors.append(item)
            return slot
        return item

    return tree_map(pack, value)


def _unpack_tensors(value: Any, tensors: Sequence[torch.Tensor]) -> Any:
    return tree_map(lambda item: tensors[item.index] if isinstance(item, _TensorSlot) else item, value)


def _unique_trainable_parameters(block: nn.Module) -> tuple[nn.Parameter, ...]:
    result: list[nn.Parameter] = []
    seen: set[int] = set()
    for parameter in block.parameters():
        if parameter.requires_grad and id(parameter) not in seen:
            seen.add(id(parameter))
            result.append(parameter)
    return tuple(result)


def _copy_quant_state(state: Any, device: torch.device | str) -> Any:
    # Keep the canonical CUDA packing while the packed bytes are staged on CPU.
    result = copy(state)
    if state.state2 is not None:
        result.state2 = copy(state.state2)
    result.to(device)
    return result


def _set_quant_state(owner: nn.Module, parameter: nn.Parameter, state: Any) -> None:
    parameter.quant_state = state
    owner.quant_state = state


def _is_cuda_device(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_available()


def _safe_tensor_version(tensor: torch.Tensor) -> int | None:
    if tensor.is_inference():
        return None
    try:
        return int(tensor._version)
    except RuntimeError:
        return None


class _SwappedBlockFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, controller, index, args_spec, kwargs_spec, output_spec, input_count, *values):
        inputs = values[:input_count]
        parameters = values[input_count:]
        ctx.controller = controller
        ctx.index = index
        ctx.args_spec = args_spec
        ctx.kwargs_spec = kwargs_spec
        ctx.input_requires_grad = tuple(value.requires_grad for value in inputs)
        ctx.inputs = inputs
        ctx.parameters = parameters
        ctx.autocast_enabled = torch.is_autocast_enabled(controller.device.type)
        ctx.autocast_dtype = torch.get_autocast_dtype(controller.device.type)
        ctx.cpu_rng_state = torch.get_rng_state()
        ctx.cuda_devices = [controller.device] if controller.device.type == "cuda" else []
        ctx.cuda_rng_states = [torch.cuda.get_rng_state(device) for device in ctx.cuda_devices]
        generator = _unpack_tensors(kwargs_spec, inputs).get("generator")
        ctx.generator = generator if isinstance(generator, torch.Generator) else None
        ctx.generator_state = ctx.generator.get_state() if ctx.generator is not None else None
        ctx.set_materialize_grads(False)
        controller._acquire(index, prefetch_next=controller._next_forward_index(index))
        try:
            output = controller._call_original(
                index,
                _unpack_tensors(args_spec, inputs),
                _unpack_tensors(kwargs_spec, inputs),
            )
            tensors: list[torch.Tensor] = []
            output_spec.append(_pack_tensors(output, tensors))
            return tuple(tensors)
        finally:
            controller._release(index)

    @staticmethod
    def backward(ctx, *grad_outputs):
        from arrietty.training.model_optimization import replay_generator

        detached: list[torch.Tensor] = []
        for value, requires_grad in zip(ctx.inputs, ctx.input_requires_grad):
            copied = value.detach()
            if requires_grad:
                copied.requires_grad_(True)
            detached.append(copied)
        controller = ctx.controller
        controller._acquire(ctx.index, prefetch_next=controller._next_backward_index(ctx.index))
        try:
            # The original forward may have run under BF16/FP16 autocast.
            # Autograd invokes this recomputation outside that user context;
            # restoring it is required when activations and stored weights
            # have different dtypes (and preserves the forward calculation).
            with replay_generator(ctx.generator, ctx.generator_state), torch.random.fork_rng(
                devices=ctx.cuda_devices
            ), torch.enable_grad(), torch.autocast(
                controller.device.type,
                dtype=ctx.autocast_dtype,
                enabled=ctx.autocast_enabled,
            ):
                torch.set_rng_state(ctx.cpu_rng_state)
                for device, state in zip(ctx.cuda_devices, ctx.cuda_rng_states):
                    torch.cuda.set_rng_state(state, device)
                output = controller._call_original(
                    ctx.index,
                    _unpack_tensors(ctx.args_spec, detached),
                    _unpack_tensors(ctx.kwargs_spec, detached),
                )
            targets = [value for value in detached if value.requires_grad]
            targets.extend(ctx.parameters)
            tensors: list[torch.Tensor] = []
            _pack_tensors(output, tensors)
            differentiable = [
                (value, gradient) for value, gradient in zip(tensors, grad_outputs)
                if value.requires_grad and gradient is not None
            ]
            gradients = torch.autograd.grad(
                [value for value, _ in differentiable],
                targets,
                [gradient for _, gradient in differentiable],
                allow_unused=True,
            ) if targets and differentiable else (None,) * len(targets)
            input_gradients: list[torch.Tensor | None] = []
            cursor = 0
            for value, requires_grad in zip(ctx.inputs, ctx.input_requires_grad):
                if requires_grad:
                    gradient = gradients[cursor]
                    cursor += 1
                    if gradient is not None and gradient.device != value.device:
                        gradient = gradient.to(value.device)
                    input_gradients.append(gradient)
                else:
                    input_gradients.append(None)
            parameter_gradients = list(gradients[cursor:])
        finally:
            controller._release(ctx.index)
        # Parameters were CPU inputs to this Function. Return their gradients
        # to the current storage device so the ordinary optimizer owns all
        # accumulation and state updates.
        for offset, (parameter, gradient) in enumerate(zip(ctx.parameters, parameter_gradients)):
            if gradient is not None and gradient.device != parameter.device:
                parameter_gradients[offset] = gradient.to(parameter.device)
        return (None, None, None, None, None, None, *input_gradients, *parameter_gradients)


class TransformerBlockSwap:
    """Lifecycle owner for a sequential set of patched transformer blocks."""

    def __init__(
        self,
        blocks: Sequence[nn.Module],
        plan: BlockSwapPlan,
        *,
        device: torch.device | str,
        pin_memory: bool = True,
        async_prefetch: bool = DEFAULT_BLOCK_SWAP_ASYNC_PREFETCH,
        ring_size: int = DEFAULT_BLOCK_SWAP_RING_SIZE,
    ) -> None:
        if int(ring_size) < 0:
            raise ValueError("ring_size must not be negative")
        self.blocks = tuple(blocks)
        self.plan = plan
        self.device = torch.device(device)
        self._cuda_enabled = _is_cuda_device(self.device)
        self.pin_memory = bool(pin_memory and self._cuda_enabled)
        self.async_prefetch = bool(async_prefetch and self._cuda_enabled)
        self.ring_size = int(ring_size)
        self.ring_buffer_enabled = False
        self.closed = False
        self.prefetch_hits = 0
        self.prefetch_misses = 0

        self._active: set[int] = set()
        self._active_slots: dict[int, _RingSlot] = {}
        self._active_buffer_versions: dict[int, dict[str, int | None]] = {}
        self._original_forwards: dict[int, Any] = {}
        self._had_instance_forward: dict[int, bool] = {}
        self._block_parameters: dict[int, tuple[nn.Parameter, ...]] = {}
        self._parameter_hosts: dict[int, dict[int, torch.Tensor]] = {}
        self._buffer_hosts: dict[int, dict[str, torch.Tensor]] = {}
        self._unique_buffer_hosts: dict[int, tuple[torch.Tensor, ...]] = {}
        self._buffer_name_to_slot_idx: dict[int, dict[str, int]] = {}
        self._quant_state_hosts: dict[int, list[tuple[nn.Module, nn.Parameter, Any]]] = {}

        self._swapped_order = tuple(plan.swapped_indices)
        self._swapped_pos = {idx: pos for pos, idx in enumerate(self._swapped_order)}
        self._transfer_stream = torch.cuda.Stream(device=self.device) if self.async_prefetch else None
        self._ring_slots: list[_RingSlot] = []
        self._ring_cursor = 0
        self._prefetched: dict[int, _PrefetchedBlock] = {}

        staged_parameters: list[tuple[nn.Parameter, torch.Tensor, torch.Tensor | None]] = []
        for index in plan.swapped_indices:
            block = self.blocks[index]
            states = [
                (owner, owner.weight, _copy_quant_state(owner.weight.quant_state, "cpu"))
                for owner in block.modules()
                if getattr(getattr(owner, "weight", None), "bnb_quantized", False)
            ]
            self._quant_state_hosts[index] = states
            ordered_params: list[nn.Parameter] = []
            parameter_hosts: dict[int, torch.Tensor] = {}
            for parameter in block.parameters():
                ordered_params.append(parameter)
                with torch.inference_mode(False):
                    host = parameter.detach().to("cpu").clone()
                    if self.pin_memory:
                        try:
                            host = host.pin_memory()
                        except RuntimeError:
                            self.pin_memory = False
                grad = parameter.grad.to("cpu") if parameter.grad is not None else None
                staged_parameters.append((parameter, host, grad))
                parameter_hosts[id(parameter)] = host
            self._block_parameters[index] = tuple(ordered_params)

            buffer_hosts: dict[str, torch.Tensor] = {}
            shared_hosts: dict[int, tuple[int, torch.Tensor]] = {}
            unique_buffers: list[torch.Tensor] = []
            name_to_idx: dict[str, int] = {}
            for name, buffer in tuple(block.named_buffers(remove_duplicate=False)):
                existing = shared_hosts.get(id(buffer))
                if existing is None:
                    with torch.inference_mode(False):
                        host = buffer.detach().to("cpu").clone()
                        if self.pin_memory:
                            try:
                                host = host.pin_memory()
                            except RuntimeError:
                                self.pin_memory = False
                    slot_idx = len(unique_buffers)
                    unique_buffers.append(host)
                    shared_hosts[id(buffer)] = (slot_idx, host)
                else:
                    slot_idx, host = existing
                buffer_hosts[name] = host
                name_to_idx[name] = slot_idx
            self._parameter_hosts[index] = parameter_hosts
            self._buffer_hosts[index] = buffer_hosts
            self._unique_buffer_hosts[index] = tuple(unique_buffers)
            self._buffer_name_to_slot_idx[index] = name_to_idx

        for parameter, host, grad in staged_parameters:
            parameter.data = host
            parameter.grad = grad
        for index in plan.swapped_indices:
            block = self.blocks[index]
            for owner, parameter, state in self._quant_state_hosts[index]:
                _set_quant_state(owner, parameter, state)
            for name, host in self._buffer_hosts[index].items():
                _set_buffer(block, name, host)
            self._original_forwards[index] = block.forward
            self._had_instance_forward[index] = "forward" in block.__dict__
            block.forward = MethodType(self._patched_forward(index), block)
            block._arrietty_block_swapped = True

        self._init_ring_buffer()

    def _init_ring_buffer(self) -> None:
        if not self._cuda_enabled or self.ring_size <= 0 or not self._swapped_order:
            return
        if any(self._quant_state_hosts[index] for index in self._swapped_order):
            return
        first_idx = self._swapped_order[0]
        ref_param_sig = tuple(
            (self._parameter_hosts[first_idx][id(param)].shape, self._parameter_hosts[first_idx][id(param)].dtype)
            for param in self._block_parameters[first_idx]
        )
        ref_buf_sig = tuple((buf.shape, buf.dtype) for buf in self._unique_buffer_hosts[first_idx])
        for index in self._swapped_order[1:]:
            param_sig = tuple(
                (self._parameter_hosts[index][id(param)].shape, self._parameter_hosts[index][id(param)].dtype)
                for param in self._block_parameters[index]
            )
            buf_sig = tuple((buf.shape, buf.dtype) for buf in self._unique_buffer_hosts[index])
            if param_sig != ref_param_sig or buf_sig != ref_buf_sig:
                return

        slot_count = min(self.ring_size, len(self._swapped_order))
        slots: list[_RingSlot] = []
        try:
            with torch.inference_mode(False):
                for slot_id in range(slot_count):
                    param_tensors = tuple(
                        torch.empty(shape, dtype=dtype, device=self.device)
                        for shape, dtype in ref_param_sig
                    )
                    buffer_tensors = tuple(
                        torch.empty(shape, dtype=dtype, device=self.device)
                        for shape, dtype in ref_buf_sig
                    )
                    slots.append(
                        _RingSlot(
                            slot_id=slot_id,
                            param_tensors=param_tensors,
                            buffer_tensors=buffer_tensors,
                        )
                    )
        except RuntimeError:
            slots.clear()
            return

        self._ring_slots = slots
        self.ring_buffer_enabled = bool(slots)
        if self.ring_buffer_enabled and self._transfer_stream is not None:
            self._transfer_stream.wait_stream(torch.cuda.current_stream(self.device))

    def _next_forward_index(self, index: int) -> int | None:
        pos = self._swapped_pos.get(index)
        if pos is None or pos + 1 >= len(self._swapped_order):
            return None
        return self._swapped_order[pos + 1]

    def _next_backward_index(self, index: int) -> int | None:
        pos = self._swapped_pos.get(index)
        if pos is None or pos - 1 < 0:
            return None
        return self._swapped_order[pos - 1]

    def _host_versions(
        self, index: int
    ) -> tuple[tuple[tuple[int, int | None], ...], tuple[tuple[int, int | None], ...]]:
        param_versions = tuple(
            (param.data_ptr(), _safe_tensor_version(param))
            for param in self._block_parameters[index]
        )
        buffer_versions = tuple(
            (host.data_ptr(), _safe_tensor_version(host))
            for host in self._unique_buffer_hosts[index]
        )
        return param_versions, buffer_versions

    def _select_free_ring_slot(self, *, prefer_empty: bool = True) -> _RingSlot | None:
        if not self._ring_slots:
            return None
        total = len(self._ring_slots)
        if prefer_empty:
            for offset in range(total):
                idx = (self._ring_cursor + offset) % total
                slot = self._ring_slots[idx]
                if not slot.in_use and slot.owner_index not in self._prefetched:
                    self._ring_cursor = (idx + 1) % total
                    return slot
        for offset in range(total):
            idx = (self._ring_cursor + offset) % total
            slot = self._ring_slots[idx]
            if not slot.in_use:
                self._ring_cursor = (idx + 1) % total
                return slot
        return None

    def _prefetch(self, target_index: int | None) -> None:
        if (
            target_index is None
            or not self.async_prefetch
            or self._transfer_stream is None
            or self.closed
            or target_index in self._active
            or target_index not in self._parameter_hosts
        ):
            return
        param_versions, buffer_versions = self._host_versions(target_index)
        existing = self._prefetched.get(target_index)
        if (
            existing is not None
            and existing.param_versions == param_versions
            and existing.buffer_versions == buffer_versions
        ):
            return
        if existing is not None:
            self._evict_prefetched(target_index)

        if self.ring_buffer_enabled:
            slot = self._select_free_ring_slot(prefer_empty=True)
            if slot is None:
                return
            if slot.owner_index is not None and slot.owner_index in self._prefetched:
                self._prefetched.pop(slot.owner_index, None)
            stream = self._transfer_stream
            with torch.cuda.stream(stream):
                if slot.compute_done_event is not None:
                    stream.wait_event(slot.compute_done_event)
                    slot.compute_done_event = None
                param_hosts = self._parameter_hosts[target_index]
                for dst, param in zip(slot.param_tensors, self._block_parameters[target_index]):
                    dst.copy_(param_hosts[id(param)], non_blocking=self.pin_memory)
                for dst, host in zip(slot.buffer_tensors, self._unique_buffer_hosts[target_index]):
                    dst.copy_(host, non_blocking=self.pin_memory)
                ready_event = torch.cuda.Event()
                ready_event.record(stream)
            slot.owner_index = target_index
            slot.ready_event = ready_event
            self._prefetched[target_index] = _PrefetchedBlock(
                index=target_index,
                param_versions=param_versions,
                buffer_versions=buffer_versions,
                ready_event=ready_event,
                slot=slot,
            )
            return

        stream = self._transfer_stream
        with torch.cuda.stream(stream):
            param_hosts = self._parameter_hosts[target_index]
            param_tensors = tuple(
                param_hosts[id(param)].to(self.device, non_blocking=self.pin_memory)
                for param in self._block_parameters[target_index]
            )
            buffer_tensors = tuple(
                host.to(self.device, non_blocking=self.pin_memory)
                for host in self._unique_buffer_hosts[target_index]
            )
            quant_states = [
                (owner, parameter, _copy_quant_state(state, self.device))
                for owner, parameter, state in self._quant_state_hosts[target_index]
            ]
            ready_event = torch.cuda.Event()
            ready_event.record(stream)
        self._prefetched[target_index] = _PrefetchedBlock(
            index=target_index,
            param_versions=param_versions,
            buffer_versions=buffer_versions,
            ready_event=ready_event,
            param_tensors=param_tensors,
            buffer_tensors=buffer_tensors,
            quant_states=quant_states,
        )

    def _evict_prefetched(self, index: int) -> None:
        entry = self._prefetched.pop(index, None)
        if entry is None:
            return
        if self._cuda_enabled and entry.ready_event is not None:
            compute_stream = torch.cuda.current_stream(self.device)
            compute_stream.wait_event(entry.ready_event)
        if entry.slot is not None:
            if entry.slot.owner_index == index:
                entry.slot.owner_index = None
            entry.slot.ready_event = None

    def _patched_forward(self, index: int):
        def forward(_block, *args, **kwargs):
            if self.closed:
                raise RuntimeError("transformer block swap controller is closed")
            tensors: list[torch.Tensor] = []
            args_spec = _pack_tensors((args, active_adapter_gate.get()), tensors)
            kwargs_spec = _pack_tensors(kwargs, tensors)
            moved = [value.to(self.device, non_blocking=self.pin_memory) for value in tensors]
            parameters = _unique_trainable_parameters(self.blocks[index])
            if torch.is_grad_enabled() and (parameters or any(value.requires_grad for value in moved)):
                output_spec: list[Any] = []
                outputs = _SwappedBlockFunction.apply(
                    self, index, args_spec, kwargs_spec, output_spec, len(moved), *moved, *parameters
                )
                return _unpack_tensors(output_spec[0], outputs)
            self._acquire(index, prefetch_next=self._next_forward_index(index))
            try:
                return self._call_original(
                    index,
                    _unpack_tensors(args_spec, moved),
                    _unpack_tensors(kwargs_spec, moved),
                )
            finally:
                self._release(index)
        return forward

    def _call_original(self, index: int, inputs: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
        args, gate = inputs
        token = active_adapter_gate.set(gate)
        try:
            return self._original_forwards[index](*args, **kwargs)
        finally:
            active_adapter_gate.reset(token)

    def _acquire(self, index: int, *, prefetch_next: int | None = None) -> None:
        if index in self._active:
            raise RuntimeError("reentrant execution of one swapped block is unsupported")
        block = self.blocks[index]
        ordered_params = self._block_parameters[index]
        param_hosts = self._parameter_hosts[index]
        unique_buffers = self._unique_buffer_hosts[index]
        name_to_idx = self._buffer_name_to_slot_idx[index]

        prefetched = self._prefetched.pop(index, None)
        if prefetched is not None:
            param_versions, buffer_versions = self._host_versions(index)
            if prefetched.param_versions != param_versions or prefetched.buffer_versions != buffer_versions:
                if self._cuda_enabled and prefetched.ready_event is not None:
                    torch.cuda.current_stream(self.device).wait_event(prefetched.ready_event)
                if prefetched.slot is not None:
                    prefetched.slot.owner_index = None
                    prefetched.slot.ready_event = None
                prefetched = None

        if prefetched is not None:
            self.prefetch_hits += 1
            compute_stream = torch.cuda.current_stream(self.device) if self._cuda_enabled else None
            if compute_stream is not None and prefetched.ready_event is not None:
                compute_stream.wait_event(prefetched.ready_event)
            if prefetched.slot is not None:
                slot = prefetched.slot
                slot.in_use = True
                slot.ready_event = None
                self._active_slots[index] = slot
                dev_params = slot.param_tensors
                dev_buffers = slot.buffer_tensors
                quant_states: list[tuple[nn.Module, nn.Parameter, Any]] = []
            else:
                dev_params = prefetched.param_tensors
                dev_buffers = prefetched.buffer_tensors
                quant_states = prefetched.quant_states or []
                if compute_stream is not None:
                    for tensor in dev_params:
                        tensor.record_stream(compute_stream)
                    for tensor in dev_buffers:
                        tensor.record_stream(compute_stream)
        else:
            self.prefetch_misses += 1
            slot = self._select_free_ring_slot(prefer_empty=True) if self.ring_buffer_enabled else None
            if slot is not None:
                if slot.owner_index is not None and slot.owner_index in self._prefetched:
                    self._evict_prefetched(slot.owner_index)
                compute_stream = torch.cuda.current_stream(self.device)
                if slot.ready_event is not None:
                    compute_stream.wait_event(slot.ready_event)
                    slot.ready_event = None
                if slot.compute_done_event is not None:
                    compute_stream.wait_event(slot.compute_done_event)
                    slot.compute_done_event = None
                for dst, param in zip(slot.param_tensors, ordered_params):
                    dst.copy_(param_hosts[id(param)], non_blocking=self.pin_memory)
                for dst, host in zip(slot.buffer_tensors, unique_buffers):
                    dst.copy_(host, non_blocking=self.pin_memory)
                slot.owner_index = index
                slot.in_use = True
                self._active_slots[index] = slot
                dev_params = slot.param_tensors
                dev_buffers = slot.buffer_tensors
                quant_states = []
            else:
                dev_params = tuple(
                    param_hosts[id(param)].to(self.device, non_blocking=self.pin_memory)
                    for param in ordered_params
                )
                dev_buffers = tuple(
                    host.to(self.device, non_blocking=self.pin_memory)
                    for host in unique_buffers
                )
                quant_states = [
                    (owner, parameter, _copy_quant_state(state, self.device))
                    for owner, parameter, state in self._quant_state_hosts[index]
                ]

        for parameter, value in zip(ordered_params, dev_params):
            parameter.data = value
        for owner, parameter, state in quant_states:
            _set_quant_state(owner, parameter, state)
        buffer_versions_on_device: dict[str, int | None] = {}
        for name, slot_idx in name_to_idx.items():
            dev_buf = dev_buffers[slot_idx]
            _set_buffer(block, name, dev_buf)
            buffer_versions_on_device[name] = _safe_tensor_version(dev_buf)
        self._active_buffer_versions[index] = buffer_versions_on_device
        self._active.add(index)

        if prefetch_next is not None and self.async_prefetch:
            self._prefetch(prefetch_next)

    def _release(self, index: int) -> None:
        block = self.blocks[index]
        param_hosts = self._parameter_hosts[index]
        acquired_versions = self._active_buffer_versions.pop(index, {})

        for name, buffer in block.named_buffers():
            host = self._buffer_hosts[index].get(name)
            if host is not None and buffer.device.type != "cpu":
                cur_ver = _safe_tensor_version(buffer)
                acq_ver = acquired_versions.get(name, -1)
                if cur_ver is not None and (acq_ver is None or cur_ver != acq_ver):
                    host.copy_(buffer, non_blocking=False)

        slot = self._active_slots.pop(index, None)
        if slot is not None:
            if self._cuda_enabled:
                compute_done = torch.cuda.Event()
                compute_done.record(torch.cuda.current_stream(self.device))
                slot.compute_done_event = compute_done
            slot.in_use = False

        for parameter in self._block_parameters[index]:
            parameter.data = param_hosts[id(parameter)]
        for owner, parameter, state in self._quant_state_hosts[index]:
            _set_quant_state(owner, parameter, state)
        for name, host in self._buffer_hosts[index].items():
            _set_buffer(block, name, host)
        self._active.discard(index)

    def close(self, *, restore_device: torch.device | str | None = None) -> None:
        if self.closed:
            return
        if self._active:
            raise RuntimeError("cannot close block swapping while a block is executing")
        if self._transfer_stream is not None:
            self._transfer_stream.synchronize()
        self._prefetched.clear()
        for slot in self._ring_slots:
            slot.owner_index = None
            slot.in_use = False
            slot.ready_event = None
            slot.compute_done_event = None
        self._ring_slots.clear()
        self._active_slots.clear()
        self._active_buffer_versions.clear()
        self._transfer_stream = None
        self.ring_buffer_enabled = False

        target = torch.device(restore_device) if restore_device is not None else None
        for index in self.plan.swapped_indices:
            block = self.blocks[index]
            if self._had_instance_forward[index]:
                block.forward = self._original_forwards[index]
            else:
                del block.forward
            if hasattr(block, "_arrietty_block_swapped"):
                del block._arrietty_block_swapped
            if target is not None:
                block.to(target)
        self.closed = True

    def __enter__(self) -> "TransformerBlockSwap":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class StreamingModuleOffload:
    """Layer-by-layer streaming wrapper for frozen text/audio encoders."""

    def __init__(
        self,
        module: nn.Module,
        device: torch.device | str,
        *,
        blocks: Sequence[nn.Module] | None = None,
        pin_memory: bool = True,
        async_prefetch: bool = DEFAULT_BLOCK_SWAP_ASYNC_PREFETCH,
        ring_size: int = DEFAULT_BLOCK_SWAP_RING_SIZE,
        restore_device: torch.device | str = "cpu",
    ) -> None:
        self.module = module
        self.device = torch.device(device)
        self.restore_device = torch.device(restore_device)
        self.closed = False
        self.controller: TransformerBlockSwap | None = None
        self._resident_modules: list[nn.Module] = []
        self._whole_module_moved = False

        sequence = tuple(blocks) if blocks is not None else find_sequential_blocks(module)
        if len(sequence) >= 2 and _can_swap_blocks_cleanly(module, sequence):
            plan = BlockSwapPlan(
                total_blocks=len(sequence),
                resident_blocks=0,
                swapped_indices=tuple(range(len(sequence))),
            )
            swapped_set = set(sequence)
            swapped_descendants = {child for block in swapped_set for child in block.modules()}
            resident = [
                child for child in module.modules()
                if child not in swapped_descendants
                and (any(True for _ in child.parameters(recurse=False)) or any(True for _ in child.buffers(recurse=False)))
            ]
            self.controller = TransformerBlockSwap(
                sequence,
                plan,
                device=self.device,
                pin_memory=pin_memory,
                async_prefetch=async_prefetch,
                ring_size=ring_size,
            )
            try:
                for child in resident:
                    nn.Module._apply(child, lambda tensor: tensor.to(self.device), recurse=False)
                self._resident_modules = resident
            except Exception:
                self.controller.close(restore_device=self.restore_device)
                self.controller = None
                raise
        else:
            module.to(self.device)
            self._whole_module_moved = True

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self.closed:
            raise RuntimeError("streaming module controller is closed")
        return self.module(*args, **kwargs)

    def close(self) -> None:
        if self.closed:
            return
        if self.controller is not None:
            self.controller.close(restore_device=self.restore_device)
            self.controller = None
            for child in self._resident_modules:
                nn.Module._apply(child, lambda tensor: tensor.to(self.restore_device), recurse=False)
            self._resident_modules.clear()
        elif self._whole_module_moved:
            self.module.to(self.restore_device)
            self._whole_module_moved = False
        self.closed = True

    def __enter__(self) -> "StreamingModuleOffload":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def stream_module(
    module: nn.Module,
    device: torch.device | str,
    *,
    blocks: Sequence[nn.Module] | None = None,
    pin_memory: bool = True,
    async_prefetch: bool = DEFAULT_BLOCK_SWAP_ASYNC_PREFETCH,
    ring_size: int = DEFAULT_BLOCK_SWAP_RING_SIZE,
    restore_device: torch.device | str = "cpu",
) -> StreamingModuleOffload:
    """Stream a frozen encoder layer-by-layer on GPU and restore it to CPU on exit."""
    return StreamingModuleOffload(
        module,
        device,
        blocks=blocks,
        pin_memory=pin_memory,
        async_prefetch=async_prefetch,
        ring_size=ring_size,
        restore_device=restore_device,
    )


def _can_swap_blocks_cleanly(model: nn.Module, sequence: tuple[nn.Module, ...]) -> bool:
    model_modules = set(model.modules())
    if len(set(sequence)) != len(sequence) or not set(sequence) <= model_modules:
        return False
    swapped = set(sequence)
    swapped_descendants = {child for block in swapped for child in block.modules()}
    resident = [child for child in model.modules() if child not in swapped_descendants]
    swapped_tensors: set[int] = set()
    for block in swapped:
        owned = {id(tensor) for tensor in (*block.parameters(), *block.buffers())}
        if swapped_tensors & owned:
            return False
        swapped_tensors.update(owned)
    resident_tensors = {
        id(tensor) for child in resident
        for tensor in (*child.parameters(recurse=False), *child.buffers(recurse=False))
    }
    return not (swapped_tensors & resident_tensors)


def _set_buffer(module: nn.Module, dotted_name: str, value: torch.Tensor) -> None:
    path = dotted_name.split(".")
    owner = module
    for part in path[:-1]:
        owner = getattr(owner, part)
    owner._buffers[path[-1]] = value


def install_transformer_block_swap(
    model: nn.Module,
    blocks: Iterable[nn.Module],
    config: Any,
    *,
    device: torch.device | str,
    log_event: LogFn,
) -> TransformerBlockSwap | None:
    """Install the generic runtime for a backend-declared sequential block list."""
    if not block_swap_requested(config):
        return None
    if getattr(model, "_arrietty_block_swap", None) is not None:
        raise ValueError("Transformer block swapping is already installed on this model")
    device = torch.device(device)
    sequence = tuple(blocks)
    model_modules = set(model.modules())
    if len(set(sequence)) != len(sequence) or not set(sequence) <= model_modules:
        raise ValueError("Transformer block swapping requires distinct blocks belonging to the loaded model")
    plan = resolve_block_swap_plan(config, len(sequence))
    if not plan.swapped_indices:
        return None
    if device.type != "cuda" or not torch.cuda.is_available():
        message = "Transformer block swapping requires an available CUDA device."
        if getattr(config.trainer, "block_swap_fail_if_unsupported", False):
            raise ValueError(message)
        log_event("warning", "model", message, {"device": str(device)})
        return None
    swapped = {sequence[index] for index in plan.swapped_indices}
    swapped_descendants = {child for block in swapped for child in block.modules()}
    resident = [child for child in model.modules() if child not in swapped_descendants]
    swapped_tensors: set[int] = set()
    for block in swapped:
        owned = {id(tensor) for tensor in (*block.parameters(), *block.buffers())}
        if swapped_tensors & owned:
            raise ValueError("Transformer block swapping cannot move tensors shared across swapped blocks")
        swapped_tensors.update(owned)
    resident_tensors = {
        id(tensor) for child in resident
        for tensor in (*child.parameters(recurse=False), *child.buffers(recurse=False))
    }
    if swapped_tensors & resident_tensors:
        raise ValueError("Transformer block swapping cannot move tensors shared with resident modules")
    controller = TransformerBlockSwap(
        sequence,
        plan,
        device=device,
        pin_memory=bool(getattr(config.trainer, "block_swap_pin_memory", True)),
        async_prefetch=bool(getattr(config.trainer, "block_swap_async_prefetch", DEFAULT_BLOCK_SWAP_ASYNC_PREFETCH)),
        ring_size=int(getattr(config.trainer, "block_swap_ring_size", DEFAULT_BLOCK_SWAP_RING_SIZE)),
    )
    try:
        for child in resident:
            if any(True for _ in child.parameters(recurse=False)) or any(True for _ in child.buffers(recurse=False)):
                nn.Module._apply(child, lambda tensor: tensor.to(device), recurse=False)
    except Exception:
        controller.close()
        raise
    model._arrietty_block_swap = controller
    try:
        log_event("info", "model", "Enabled sequential transformer block CPU/GPU swapping.", {
            "total_blocks": plan.total_blocks,
            "resident_blocks": plan.resident_blocks,
            "swapped_blocks": len(plan.swapped_indices),
            "pinned_cpu_memory": controller.pin_memory,
            "nonblocking_h2d": controller.pin_memory,
            "async_prefetch": controller.async_prefetch,
            "ring_size": controller.ring_size,
            "ring_buffer_enabled": controller.ring_buffer_enabled,
        })
    except BaseException:
        remove_transformer_block_swap(model)
        raise
    return controller


def remove_transformer_block_swap(model: nn.Module, *, restore_device: Any = None) -> None:
    controller = getattr(model, "_arrietty_block_swap", None)
    if controller is None:
        return
    controller.close(restore_device=restore_device)
    del model._arrietty_block_swap
