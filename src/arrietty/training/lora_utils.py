from __future__ import annotations

import json
import math
from pathlib import Path
from contextlib import contextmanager
from typing import Any, Iterator

import torch
from torch import nn

from arrietty.config_base import ConfigError


def json_ready(value: Any) -> Any:
    """Normalize adapter metadata to deterministic JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (set, tuple, list)):
        items = [json_ready(item) for item in value]
        return sorted(items, key=str) if isinstance(value, set) else items
    if isinstance(value, Path):
        return str(value)
    return value


class LoRALinear(nn.Module):
    def __init__(
        self,
        base: nn.Linear,
        *,
        rank: int,
        alpha: int,
        dropout: float,
        bias_mode: str,
        use_rslora: bool = False,
        init_mode: str = "default",
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError("LoRA rank must be positive.")
        self.base = base
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / (math.sqrt(rank) if use_rslora else rank)
        self.adapters_enabled = True
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        # Adapters can be injected after an upstream pipeline has already
        # dispatched its base model.  Allocate them beside the wrapped weight
        # so inference does not silently leave newly-created LoRA tensors on
        # CPU (and training preserves the model's selected precision).
        # Keep FP32 master weights when base is FP16 so torch.amp.GradScaler can
        # unscale gradients safely on FP16 GPUs (e.g. T4/V100).
        lora_dtype = torch.float32 if base.weight.dtype == torch.float16 else base.weight.dtype
        parameter_options = {"device": base.weight.device, "dtype": lora_dtype}
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, **parameter_options))
        self.lora_B = nn.Parameter(torch.empty(base.out_features, rank, **parameter_options))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

        if init_mode == "pissa":
            if rank > min(base.weight.shape) or self.scaling <= 0:
                raise ConfigError("PiSSA requires a positive scale and rank within the weight dimensions")
            u, values, vh = torch.linalg.svd(base.weight.detach().float(), full_matrices=False)
            root = (values[:rank] / self.scaling).sqrt()
            with torch.no_grad():
                self.lora_A.copy_(root[:, None] * vh[:rank])
                self.lora_B.copy_(u[:, :rank] * root)
            # Represent the residual implicitly. The original checkpoint stays intact
            # for tied weights, disabled adapters and merges on a fresh base.
            self.register_buffer("initial_A", self.lora_A.detach().clone())
            self.register_buffer("initial_B", self.lora_B.detach().clone())
        elif init_mode != "default":
            raise ConfigError(f"Unknown LoRA initialization: {init_mode}")

        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = bias_mode in {"all", "lora_only"}
            if self.base.bias.requires_grad and type(self) is LoRALinear:
                self.register_buffer("original_bias", self.base.bias.detach().clone(), persistent=False)

    @property
    def weight(self) -> nn.Parameter:
        """Preserve the ``nn.Linear`` attribute contract for wrapped runtimes."""
        return self.base.weight

    @property
    def bias(self) -> nn.Parameter | None:
        return self.base.bias

    def compute_delta_weight(self):
        delta = self.lora_B.float() @ self.lora_A.float()
        if hasattr(self, "initial_A"):
            delta = delta - self.initial_B.float() @ self.initial_A.float()
        return delta * self.scaling

    def compute_merged_weight(self):
        return self.weight.float() + self.compute_delta_weight()

    def _base_forward(self, x):
        return self.base(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self._base_forward(x)
        if not self.adapters_enabled:
            return base
        lora_in = self.dropout(x)
        if lora_in.dtype != self.lora_A.dtype:
            lora_in = lora_in.to(dtype=self.lora_A.dtype)
        update = lora_in @ self.lora_A.t()
        update = update @ self.lora_B.t()
        if hasattr(self, "initial_A"):
            update = update - (lora_in @ self.initial_A.t()) @ self.initial_B.t()
        update = update * self.scaling
        return base + update.to(dtype=base.dtype)


def _matches_target(name: str, target_modules: list[str]) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    return any(name.endswith(target) or leaf == target for target in target_modules)


def _resolve_parent(model: nn.Module, path: str) -> tuple[nn.Module, str]:
    parent = model
    parts = path.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def freeze_module(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False


def apply_lora_adapters(
    model: nn.Module,
    *,
    target_modules: list[str],
    rank: int,
    alpha: int,
    dropout: float,
    bias_mode: str,
    adapter_kind: str = "lora",
    use_rslora: bool = False,
    init_mode: str = "default",
    block_scope: str = "all",
    fisher_ppx_enabled: bool = False,
    rank_map: dict[str, int] | None = None,
    fisher_batches=None,
    fisher_loss_fn=None,
) -> list[str]:
    if adapter_kind != "lora" or use_rslora or init_mode != "default" or block_scope != "all" or fisher_ppx_enabled or rank_map:
        from arrietty.configs.training import LoraConfig
        from arrietty.training import peft_native as native

        lora = LoraConfig(rank=rank, alpha=alpha, dropout=dropout, bias=bias_mode, adapter_kind=adapter_kind,
                          use_rslora=use_rslora, init_mode=init_mode, block_scope=block_scope)
        policy = native.AdapterPolicy(
            adapter_type="dora_rows" if adapter_kind == "dora" else adapter_kind,
            use_rslora=use_rslora, init_mode=init_mode,
            b_lora_preset="full" if block_scope == "all" else block_scope,
        )
        if fisher_ppx_enabled and not rank_map:
            if fisher_batches is None:
                raise ConfigError("Fisher PP++ needs calibration via fisher_batches or a precomputed lora.fisher_rank_map")
            rank_map = native.compute_fisher_rank_map(
                model, fisher_batches, base_rank=rank, min_rank=max(1, rank // 2), max_rank=2 * rank,
                target_modules=target_modules, loss_fn=fisher_loss_fn, section=policy,
            )
        return native.apply_adapters(model, lora, policy, target_modules, rank_map)
    replaced: list[str] = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if isinstance(module, LoRALinear) or not _matches_target(name, target_modules):
            continue
        parent, attr = _resolve_parent(model, name)
        setattr(
            parent,
            attr,
            LoRALinear(
                module,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                bias_mode=bias_mode,
            ),
        )
        replaced.append(name)
    return replaced


def iter_trainable_parameters(model: nn.Module) -> Iterator[nn.Parameter]:
    for parameter in model.parameters():
        if parameter.requires_grad:
            yield parameter


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    from arrietty.training.peft_native import ADAPTER_TYPES, adapter_parts

    return {f"{name}.{key}": value.detach().cpu().contiguous()
            for name, layer in model.named_modules() if isinstance(layer, ADAPTER_TYPES)
            for key, value in adapter_parts(layer).items()}


def build_sota_optimizer(
    model: nn.Module, optimizer_type: str = "adamw", *, learning_rate: float = 1e-4,
    weight_decay: float = 0.01, loraplus_lr_ratio: float = 1.0,
    loraplus_scope="lora_ab", loraplus_lr_embedding=None, loraplus_fail_if_unsupported=True,
    role_overrides=None, **kwargs,
):
    """Build an optimizer over trainable parameters, optionally accelerating the B factors."""
    from arrietty.training import peft_native as native

    learning_rate = kwargs.pop("lr", learning_rate)
    groups = native.optimizer_groups(
        model, learning_rate, loraplus_lr_ratio, scope=loraplus_scope, lr_embedding=loraplus_lr_embedding,
        fail_if_unsupported=loraplus_fail_if_unsupported, role_overrides=role_overrides,
    )
    if optimizer_type == "adafactor":
        try:
            from arrietty.transformers_compat import Adafactor
        except ImportError as exc:
            raise ConfigError("Install transformers to use Adafactor") from exc
        factory = Adafactor
        kwargs.update(relative_step=False, scale_parameter=False, warmup_init=False)
    elif optimizer_type == "adamw8bit":
        try:
            factory = native.bitsandbytes().optim.AdamW8bit
        except AttributeError as exc:
            raise ConfigError("Install bitsandbytes with AdamW8bit support") from exc
    else:
        factory = {
            "adam": torch.optim.Adam,
            "adamw": torch.optim.AdamW,
            "muon": native.MuonOptimizer,
            "came": native.CAMEOptimizer,
            "prodigy": native.ProdigyOptimizer,
        }.get(optimizer_type)
        if factory is None:
            raise ConfigError(f"Unknown optimizer_type: {optimizer_type}")
    optimizer = factory(groups, lr=learning_rate, weight_decay=weight_decay, **kwargs)
    optimizer._arrietty_loraplus_summary = native.summarize_optimizer_groups(
        groups, learning_rate=learning_rate, loraplus_ratio=loraplus_lr_ratio,
        loraplus_scope=loraplus_scope, loraplus_lr_embedding=loraplus_lr_embedding,
    )
    return optimizer


def adapter_options(config, metadata=None):
    if metadata is not None and "adapter_options" in metadata:
        return metadata["adapter_options"]
    return config.lora.adapter_options() if hasattr(config.lora, "adapter_options") else {}


def resume_options(config, metadata):
    """Only calibration results may be inherited from the saved recipe."""
    requested = adapter_options(config)
    saved = metadata.get("adapter_options", {})
    if not isinstance(saved, dict):
        raise ConfigError("Invalid checkpoint adapter_options")
    if requested.get("fisher_ppx_enabled") and not requested.get("rank_map") and saved.get("rank_map"):
        requested = {**requested, "rank_map": saved["rank_map"]}
    defaults = dict(adapter_kind="lora", use_rslora=False, init_mode="default", block_scope="all",
                    fisher_ppx_enabled=False, rank_map={})
    if defaults | requested != defaults | saved:
        raise ConfigError("Checkpoint adapter_options differ from the requested adapter recipe")
    return requested


def adapter_metadata(config):
    options = adapter_options(config)
    return {"adapter_options": options} if options else {}


@contextmanager
def inference_stack(model, config, target, *, base_hash=None):
    """Attach extra native adapters for the lifetime of a single generation call."""
    policy = getattr(config, "multilora_stack", None)
    if not policy or not policy.multilora_slots:
        yield
        return
    from arrietty.training.multilora import export_single_file_safetensors

    controller = policy.controller()
    if any(s.step_interval_start or s.step_interval_end != 1 for s in controller.slots):
        raise ConfigError("Adapter intervals require a sampler with per-step controls")
    entries = controller.native_entries(config.trainer.backend, getattr(config.trainer, "model_variant", None), base_hash)
    export = {} if policy.multilora_export_path else None
    with controller.attach(model, target, entries, export=export):
        if export is not None:
            if not export:
                raise ConfigError("No active adapters to export")
            export_single_file_safetensors(
                policy.multilora_export_path,
                export,
                {"backend": config.trainer.backend},
                export_format=getattr(policy, "multilora_export_format", "arrietty"),
            )
        yield


def configured_optimizer(model, config, *, role_overrides=None, loraplus_scope=None,
                         loraplus_lr_embedding=None, loraplus_fail_if_unsupported=None, **options):
    trainer = config.trainer
    lora = getattr(config, "lora", None)
    kind = getattr(trainer, "optimizer_type", "adamw")
    lr = options.pop("lr", options.pop("learning_rate", getattr(trainer, "learning_rate", None)))
    decay = options.pop("weight_decay", getattr(trainer, "weight_decay", 0.01))
    ratio = options.pop("loraplus_lr_ratio", getattr(lora, "loraplus_lr_ratio", 1.0))
    if loraplus_lr_embedding is None:
        loraplus_lr_embedding = getattr(lora, "loraplus_lr_embedding", 0) or None
    if loraplus_fail_if_unsupported is None:
        loraplus_fail_if_unsupported = getattr(lora, "loraplus_fail_if_unsupported", True)
    pro = getattr(lora, "lora_pro_enabled", False)
    if pro and ratio != 1 and not getattr(lora, "lora_pro_allow_loraplus_compose", False):
        raise ConfigError("Combining LoRA-Pro with LoRA+ requires lora_pro_allow_loraplus_compose")
    optimizer = build_sota_optimizer(
        model, kind, learning_rate=lr, weight_decay=decay, role_overrides=role_overrides,
        loraplus_lr_ratio=ratio, loraplus_lr_embedding=loraplus_lr_embedding,
        loraplus_scope=getattr(lora, "loraplus_scope", "lora_ab") if loraplus_scope is None else loraplus_scope,
        loraplus_fail_if_unsupported=loraplus_fail_if_unsupported,
        **(options if kind == "adamw" else {}),
    )
    if pro:
        from arrietty.training.lora_pro import LoRAProOptimizer

        return LoRAProOptimizer(optimizer, model, eps=lora.lora_pro_eps)
    return optimizer


def save_lora_checkpoint(
    *,
    run_dir: Path,
    model: nn.Module,
    step: int,
    metadata: dict[str, Any],
) -> Path:
    checkpoint_dir = run_dir / "checkpoints" / f"step-{step:06d}"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    torch.save(lora_state_dict(model), checkpoint_dir / "lora.pt")
    (checkpoint_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return checkpoint_dir


def save_final_lora_adapter(
    *,
    run_dir: Path,
    model: nn.Module,
    metadata: dict[str, Any],
) -> Path:
    adapter_dir = run_dir / "final_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    torch.save(lora_state_dict(model), adapter_dir / "lora.pt")
    (adapter_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return adapter_dir


def load_lora_metadata(path: Path) -> dict[str, Any]:
    root = path if path.is_dir() else path.parent
    metadata_file = root / "metadata.json"
    if not metadata_file.is_file():
        return {}
    try:
        payload = json.loads(metadata_file.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise ConfigError(f"Invalid LoRA metadata file: {metadata_file}") from exc
    if not isinstance(payload, dict):
        raise ConfigError(f"LoRA metadata must be an object: {metadata_file}")
    return payload


def load_lora_state(module: nn.Module, path: Path) -> list[str]:
    lora_file = path if path.is_file() else path / "lora.pt"
    if not lora_file.exists():
        raise ConfigError(f"LoRA checkpoint file not found: {lora_file}")
    state: dict[str, torch.Tensor] = torch.load(lora_file, map_location="cpu", weights_only=True)
    from arrietty.training.peft_native import ADAPTER_TYPES, adapter_parts

    modules = {name: layer for name, layer in module.named_modules() if isinstance(layer, ADAPTER_TYPES)}
    expected = {f"{name}.{key}": value for name, layer in modules.items() for key, value in adapter_parts(layer).items()}
    identity = state.pop("__frozen_base__", False)
    # Older checkpoints sometimes included a bias even when the inference shell froze it.
    for name, layer in modules.items():
        key = f"{name}.base_bias"
        if key in state and layer.bias is not None:
            expected[key] = layer.bias
        elif type(layer) is LoRALinear and key not in state:
            # Loading a bias-free checkpoint into a trainable-bias shell is supported.
            expected.pop(key, None)
    if not modules or not expected.keys() & state.keys():
        raise ConfigError(f"load_lora_state: no LoRALinear modules matched keys in {lora_file}.")
    missing = sorted(expected.keys() - state.keys())
    unexpected = sorted(state.keys() - expected.keys())
    mismatched = [key for key in expected.keys() & state.keys() if expected[key].shape != state[key].shape]
    if missing or unexpected or mismatched:
        raise ConfigError(
            "LoRA checkpoint does not exactly match the injected modules. "
            f"Missing={missing[:8]}, unexpected={unexpected[:8]}, shape mismatch={mismatched[:8]}."
        )
    with torch.no_grad():
        if identity:
            for layer in modules.values():
                if hasattr(layer, "original_bias"):
                    layer.bias.copy_(layer.original_bias)
                layer.adapters_enabled = False
            return list(modules)
        for key, value in expected.items():
            value.copy_(state[key])
        for layer in modules.values():
            layer.adapters_enabled = True
    return list(modules)
