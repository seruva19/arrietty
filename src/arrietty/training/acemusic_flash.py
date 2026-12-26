from __future__ import annotations

import csv
import json
import math
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

from arrietty.assets.acemusic_flash import TOKEN_SOURCE_HELP
from arrietty.config_base import ConfigError
from arrietty.configs.music_policies import _is_instrumental_lyric as _is_instrumental_lyric


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]

INSTALL_INSTRUCTIONS = (
    "From a wheel installation, run `arrietty environments prepare --backend acemusic_flash` "
    "to install the isolated Python 3.12 runtime with uv."
)
SYSTEM_PROMPT = "# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n"


class MissingDependencyError(RuntimeError):
    """Raised when ACE Music Flash's optional runtime dependencies are absent."""


def _dependency_error(package: str, exc: BaseException | None) -> MissingDependencyError:
    error = MissingDependencyError(f"ACE Music Flash requires the {package!r} package. {INSTALL_INSTRUCTIONS}")
    if exc is not None:
        error.__cause__ = exc
    return error


def _training_dependencies():
    try:
        import torch
    except ImportError as exc:
        raise _dependency_error("torch", exc)
    try:
        import transformers
    except ImportError as exc:
        raise _dependency_error("transformers>=5.20", exc)
    try:
        import safetensors.torch
    except ImportError as exc:
        raise _dependency_error("safetensors>=0.8", exc)
    return torch, transformers, safetensors.torch


def prepare_user_prompt(caption: str, lyrics: str) -> str:
    """Serialize the text condition exactly as ACE Music's LM contract does."""
    caption = caption.strip()
    if not caption:
        raise ConfigError("ACE Music Flash training captions must be non-empty")
    normalized = lyrics.replace("\r\n", "\n").replace("\r", "\n")
    normalized = "\n".join(line.strip() for line in normalized.splitlines())
    if _is_instrumental_lyric(normalized):
        normalized = "[Instrumental]"
    return f"# Caption\n{caption}\n\n# Lyric\n{normalized}\n"[:4096]


def build_chat_prompt(user_prompt: str) -> str:
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT.rstrip()}<|im_end|>\n"
        f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
        "<|im_start|>assistant\n"
    )


def build_lm_training_prompt(caption: str, lyrics: str, *, reference: str = "none", use_abc: bool = False) -> str:
    return build_chat_prompt(
        prepare_user_prompt(caption, lyrics) + f"\n\n# Reference\n{reference}\nuse_abc: {str(use_abc).lower()}"
    )


@dataclass(slots=True)
class AceMusicFlashRow:
    caption: str
    lyrics: str
    audio_path: Path | None
    music_tokens_path: Path | None = None
    seconds_start: float = 0.0
    seconds_total: float | None = None
    teacher_features_path: Path | None = None


def _resolve_text(value: str, manifest_dir: Path) -> str:
    from arrietty.data.manifest_paths import ace_text_sidecar

    candidate = ace_text_sidecar(value, manifest_dir)
    try:
        if candidate is not None:
            return candidate.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return value
    return value


def read_acemusic_flash_rows(config: Any) -> list[AceMusicFlashRow]:
    if config.dataset.manifest_csv is None:
        raise ConfigError("dataset.manifest_csv is required for ACE Music Flash training")
    section = config.acemusic_flash
    manifest = config.dataset.manifest_csv.resolve()
    sidecar_dir = (section._source_manifest or manifest).parent
    rows: list[AceMusicFlashRow] = []
    has_audio = False
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        missing_columns = [name for name in (section.caption_column, section.lyrics_column) if name not in fieldnames]
        if missing_columns:
            raise ConfigError("ACE Music Flash manifest is missing column(s): " + ", ".join(missing_columns))
        for row in reader:
            audio_value = (row.get("audio_path") or "").strip()
            value = (row.get(section.music_tokens_column) or "").strip()
            has_audio |= bool(audio_value or value)
            if (row.get("split") or "train").strip() != "train":
                continue
            caption = _resolve_text(str(row.get(section.caption_column) or "").strip(), manifest.parent)
            lyrics = _resolve_text(str(row.get(section.lyrics_column) or "").strip(), manifest.parent)
            if not caption.strip():
                continue
            audio_path = None
            if audio_value:
                if section.preference_rl_enabled:
                    from arrietty.training.acemusic_flash_preference_io import media_path

                    roots = (section._project_root,) if section._project_root else ()
                    audio_path = media_path(audio_value, manifest.parent, (*roots, sidecar_dir))
                else:
                    audio_path = (manifest.parent / audio_value).resolve()
                if not audio_path.is_file():
                    raise ConfigError(f"ACE Music Flash manifest audio_path does not exist: {audio_path}")
            tokens_path = None
            if value:
                tokens_path = (manifest.parent / value).resolve()
                if not tokens_path.is_file():
                    raise ConfigError(f"ACE Music Flash manifest {section.music_tokens_column} does not exist: {tokens_path}. {TOKEN_SOURCE_HELP}")
            item = AceMusicFlashRow(caption, lyrics, audio_path, tokens_path)
            if section.use_timing_context:
                try:
                    item.seconds_start = float(row.get("seconds_start") or 0)
                    if row.get("seconds_total"):
                        item.seconds_total = float(row["seconds_total"])
                except ValueError as exc:
                    raise ConfigError("Invalid manifest timing context") from exc
                if not 0 <= item.seconds_start < (item.seconds_total or math.inf) or (
                    item.seconds_total is not None and not 0 < item.seconds_total < math.inf
                ):
                    raise ConfigError("Invalid manifest timing context")
            if section.ag_repa_weight and row.get("teacher_features_path"):
                item.teacher_features_path = (manifest.parent / row["teacher_features_path"]).resolve()
            rows.append(item)
    if not rows:
        raise ConfigError("ACE Music Flash manifest has no train rows with a non-empty caption")
    if has_audio and not any(row.audio_path or row.music_tokens_path for row in rows):
        raise ConfigError(f"Manifest contains audio but no usable audio training rows. {TOKEN_SOURCE_HELP}")
    return rows


def _validate_training_assets(config: Any) -> Path:
    from arrietty.assets.acemusic_flash import resolved_acemusic_flash_assets

    paths = resolved_acemusic_flash_assets(config)
    lm_dir = paths["language model"]
    if not (lm_dir / "config.json").is_file():
        raise ConfigError(f"ACE Music Flash language-model config is missing: {lm_dir / 'config.json'}")
    if not any(lm_dir.glob("*.safetensors")):
        raise ConfigError(f"ACE Music Flash language-model safetensors are missing in {lm_dir}")
    loop_weights = lm_dir / "loop" / "weights.safetensors"
    if config.acemusic_flash.lm_use_loop and not loop_weights.is_file():
        raise ConfigError(f"lm_use_loop=True requires {loop_weights}")
    return lm_dir


def _cuda_supports_native_bf16(torch: Any, device: Any = None) -> bool:
    """Return True only when the CUDA GPU has native BF16 Tensor Cores (sm_80+)."""
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not callable(getattr(cuda, "is_available", None)) or not cuda.is_available():
        return False
    get_cap = getattr(cuda, "get_device_capability", None)
    if not callable(get_cap):
        return bool(getattr(cuda, "is_bf16_supported", lambda: False)())
    try:
        if device is not None and getattr(device, "type", None) == "cuda":
            try:
                major, _minor = get_cap(device)
            except TypeError:
                major, _minor = get_cap()
        else:
            major, _minor = get_cap()
        return int(major) >= 8
    except Exception:
        return False


def _cuda_supports_bf16(torch: Any, device: Any = None) -> bool:
    """Return True when the CUDA runtime supports BF16 training (native sm_80+ or PyTorch emulated sm_75+)."""
    cuda = getattr(torch, "cuda", None)
    if cuda is None or not callable(getattr(cuda, "is_available", None)) or not cuda.is_available():
        return False
    is_bf16_supported = getattr(cuda, "is_bf16_supported", None)
    if callable(is_bf16_supported):
        try:
            return bool(is_bf16_supported())
        except Exception:
            pass
    return _cuda_supports_native_bf16(torch, device)


def _dtype(torch: Any, precision: str, device: Any = None) -> Any:
    if precision == "bf16":
        if (
            device is not None
            and getattr(device, "type", None) == "cuda"
            and not _cuda_supports_bf16(torch, device)
        ):
            return torch.float16
        return torch.bfloat16
    if precision == "fp16":
        return torch.float16
    return torch.float32


def _grad_scaler(torch: Any, device: Any, dtype: Any) -> Any:
    enabled = getattr(device, "type", None) == "cuda" and dtype == getattr(torch, "float16", None)
    # Start below FP16 max (65504) so deep models on sm_75 GPUs (e.g. T4) do not overflow
    # and skip early optimizer updates when using default init_scale=65536.0.
    kwargs = {"enabled": enabled, "init_scale": 256.0, "growth_interval": 200}
    amp = getattr(torch, "amp", None)
    scaler_cls = getattr(amp, "GradScaler", None) if amp is not None else None
    if scaler_cls is not None:
        try:
            return scaler_cls("cuda", **kwargs)
        except TypeError:
            return scaler_cls(**kwargs)
    cuda_amp = getattr(getattr(torch, "cuda", None), "amp", None)
    if cuda_amp is not None and hasattr(cuda_amp, "GradScaler"):
        return cuda_amp.GradScaler(**kwargs)
    return None


def _scaler_enabled(scaler: Any) -> bool:
    return scaler is not None and bool(getattr(scaler, "is_enabled", lambda: False)())


def _ensure_fp32_master_params_for_fp16(
    torch: Any,
    model: Any,
    parameters: list[Any],
    *,
    lora_linear_type: type[Any] | None = None,
) -> list[Any]:
    """Ensure all trainable parameters are FP32 master weights when GradScaler is active."""
    fp16 = getattr(torch, "float16", None)
    fp32 = getattr(torch, "float32", None)
    if fp16 is None or fp32 is None:
        return parameters
    if lora_linear_type is None:
        from arrietty.training.lora_utils import LoRALinear

        lora_linear_type = LoRALinear
    if model is not None and hasattr(model, "modules"):
        for module in model.modules():
            if isinstance(module, lora_linear_type):
                for attr in ("lora_A", "lora_B"):
                    param = getattr(module, attr, None)
                    if param is not None and getattr(param, "dtype", None) == fp16:
                        param.data = param.data.to(dtype=fp32)
    fp16_trainable = [param for param in parameters if getattr(param, "dtype", None) == fp16]
    if fp16_trainable:
        raise ConfigError(
            "ACE Music Flash FP16 GradScaler training requires FP32 trainable parameters; "
            "set lora.bias='none' or trainer.precision='fp32'."
        )
    return parameters


def _uses_released_text_tower_layout(lm_dir: Path) -> bool:
    config_path = Path(lm_dir) / "config.json"
    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(payload, dict) and isinstance(payload.get("text_config"), dict)


def _load_released_text_tower(torch: Any, transformers: Any, safetensors_torch: Any, lm_dir: Path, *, device: Any, dtype: Any) -> Any:
    """Load the published multimodal wrapper's 24-layer text tower for training.

    The released inference runtime repeats core layers in its Flash loop. Those
    visits alias the same physical weights, so adapter training owns the
    physical text tower and merging writes the adapted weights back to the
    released checkpoint layout. This helper intentionally does not use
    AutoModelForCausalLM: the checkpoint keys carry the wrapper's
    ``model.language_model`` prefix and its config is the wrapper config.
    """
    try:
        causal_type = transformers.Qwen3_5ForCausalLM
        config_type = transformers.Qwen3_5TextConfig
    except AttributeError as exc:
        raise ConfigError(
            "ACE Music Flash released checkpoints require transformers>=5.20 with Qwen3_5ForCausalLM. "
            + INSTALL_INSTRUCTIONS
        ) from exc

    lm_dir = Path(lm_dir)
    try:
        raw = json.loads((lm_dir / "config.json").read_text(encoding="utf-8"))
        options = dict(raw["text_config"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ConfigError(f"Invalid ACE Music Flash language-model config in {lm_dir}: {exc}") from exc
    if raw.get("quantization_config") or options.get("quantization_config"):
        raise ConfigError("ACE Music Flash LoRA training requires an unquantized BF16 language-model checkpoint")
    if len(options.get("layer_types") or ()) != 24 or int(options.get("num_hidden_layers", 0)) != 24:
        raise ConfigError("ACE Music Flash training requires the released 24-layer Qwen3.5 text tower")
    options["dtype"] = dtype
    try:
        model_config = config_type(**options)
        with torch.device("meta"):
            model = causal_type(model_config)
    except Exception as exc:
        raise ConfigError(f"Unable to construct the ACE Music Flash Qwen3.5 text tower: {exc}") from exc

    prefix = "model.language_model."
    state: dict[str, Any] = {}
    dropped: list[str] = []
    try:
        for shard in sorted(lm_dir.glob("*.safetensors")):
            for name, value in safetensors_torch.load_file(str(shard), device=str(device)).items():
                if name.startswith("model.visual."):
                    continue
                if not name.startswith(prefix):
                    dropped.append(name)
                    continue
                state[f"model.{name[len(prefix):]}"] = value.to(dtype)
    except Exception as exc:
        raise ConfigError(f"Unable to read ACE Music Flash language-model weights from {lm_dir}: {exc}") from exc
    if dropped:
        raise ConfigError("ACE Music Flash checkpoint contains weights outside the text tower: " + ", ".join(sorted(dropped)[:4]))
    if not state:
        raise ConfigError(f"ACE Music Flash checkpoint contains no text-tower weights in {lm_dir}")

    result = model.load_state_dict(state, strict=False, assign=True)
    if result.unexpected_keys:
        raise ConfigError("ACE Music Flash checkpoint keys do not match Qwen3.5: " + ", ".join(sorted(result.unexpected_keys)[:4]))
    model.lm_head.weight = model.model.embed_tokens.weight
    try:
        model.model.rotary_emb = type(model.model.rotary_emb)(model_config)
    except Exception:
        pass
    stray = [
        name for name, tensor in list(model.named_parameters()) + list(model.named_buffers())
        if getattr(tensor, "is_meta", False)
    ]
    if stray:
        raise ConfigError("ACE Music Flash checkpoint left tensors uninitialized: " + ", ".join(stray[:4]))
    return model


def _load_training_model(torch: Any, transformers: Any, safetensors_torch: Any, lm_dir: Path, *, device: Any, dtype: Any) -> Any:
    if _uses_released_text_tower_layout(lm_dir):
        return _load_released_text_tower(torch, transformers, safetensors_torch, lm_dir, device=device, dtype=dtype)
    config_path = Path(lm_dir) / "config.json"
    if config_path.is_file():
        try:
            raw = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise ConfigError(f"Invalid language-model config in {lm_dir}") from exc
        if isinstance(raw, dict) and raw.get("quantization_config"):
            raise ConfigError("ACE Music Flash training requires an unquantized BF16 language-model checkpoint")
    try:
        try:
            return transformers.AutoModelForCausalLM.from_pretrained(str(lm_dir), local_files_only=True, dtype=dtype)
        except TypeError:
            return transformers.AutoModelForCausalLM.from_pretrained(str(lm_dir), local_files_only=True, torch_dtype=dtype)
    except Exception as exc:
        raise ConfigError(f"Unable to load ACE Music Flash language model from {lm_dir}: {exc}") from exc


def _read_lm_loop_config(directory: Path):
    path = directory / "config.json"
    try:
        options = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        layout = options.get("layout", [8, 8, 8])
        depth = options.get("depth", 2)
    except (OSError, ValueError, AttributeError) as exc:
        raise ConfigError(f"Invalid LM loop config in {path}") from exc
    if (not isinstance(layout, list) or len(layout) != 3 or any(type(n) is not int or n < 0 for n in layout)
            or not layout[1] or type(depth) is not int or depth < 1):
        raise ConfigError(f"Invalid LM loop layout or depth in {path}")
    return options, layout, depth


def _install_lm_loop(model, directory: Path, max_seq_length: int, gradient_checkpointing: bool):
    """Replace only the text forward and keep physical parameter paths intact."""
    from types import MethodType

    import torch
    from safetensors.torch import load_file

    tower = model.model
    width = tower.config.hidden_size
    dtype = tower.embed_tokens.weight.dtype
    path = directory / "config.json"
    options, layout, depth = _read_lm_loop_config(directory)
    try:
        epsilon = float(options["ortho_eps"]) if options.get("injection") == "orthoinj" else None
        context = options.get("context", max(24576 if len(tower.layers) == 24 else 1, max_seq_length))
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ConfigError(f"Invalid LM loop config in {path}") from exc
    if sum(layout) != len(tower.layers):
        raise ConfigError(f"Invalid LM loop layout or depth for {len(tower.layers)} layers in {path}")
    if epsilon is not None and (not math.isfinite(epsilon) or epsilon <= 0):
        raise ConfigError("LM loop ortho_eps must be finite and positive")
    if type(context) is not int or context < max_seq_length:
        raise ConfigError("LM loop context must cover max_seq_length")

    weights = load_file(directory / "weights.safetensors")
    shapes = {"projection.weight": (width, width), "log_a": (width,), "dt_bias": (width,)}
    if weights.keys() != shapes.keys() or any(
        value.shape != shapes[key] or not torch.isfinite(value).all() for key, value in weights.items()
    ):
        raise ConfigError(f"Invalid LM loop weights in {directory}")
    step = torch.nn.functional.softplus(weights["dt_bias"].float())
    loop = torch.nn.Module()
    loop.register_buffer("projection", weights["projection.weight"].to(dtype).contiguous())
    loop.register_buffer("scale", step.to(dtype))
    loop.register_buffer("decay", torch.exp(-step * weights["log_a"].float().exp()).to(dtype))
    table = directory / "initial_state.safetensors"
    if table.is_file():
        initial = load_file(table).get("initial_state")
        if initial is None or initial.shape != (context, width):
            raise ConfigError(f"Expected initial_state of shape ({context}, {width}) in {table}")
    else:
        generator = torch.Generator(device="cpu").manual_seed(42)
        initial = torch.randn(context, width, generator=generator) / math.sqrt(width)
    loop.register_buffer("initial_state", initial.to(dtype).contiguous())
    loop.layout = layout
    loop.depth = depth
    loop.ortho_eps = epsilon
    loop.checkpoint_layers = gradient_checkpointing
    model.config.use_cache = False
    tower.loop = loop
    tower.forward = MethodType(_looped_text_forward, tower)


def _prepare_lm_calibration(model, directory, section, checkpointing, load_device):
    tower = model.model
    if hasattr(tower, "rotary_emb"):
        tower.rotary_emb.to(load_device)
    if section.lm_use_loop:
        _install_lm_loop(model, directory, section.max_seq_length, checkpointing)
        loop = tower.loop.to(load_device)
        if section.loop_residual_scaling:
            prefix, core, suffix = loop.layout
            loop.residual_scale = (prefix + loop.depth * core + suffix) ** -0.5


def _fallback_recurrent_attention_mask(inputs_embeds, attention_mask):
    import torch

    if attention_mask is None or attention_mask.ndim != 2:
        return None
    if inputs_embeds.shape[1] == 1:
        return None
    if not torch.compiler.is_compiling() and torch.all(attention_mask == 1):
        return None
    return attention_mask[:, -inputs_embeds.shape[1] :].contiguous()


def _looped_text_forward(tower, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None,
                         past_key_values=None, use_cache=False, **kwargs):
    import torch
    from torch.utils.checkpoint import checkpoint
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen3_5_mod

    Qwen3_5ModelOutputWithPast = qwen3_5_mod.Qwen3_5ModelOutputWithPast
    create_causal_mask = qwen3_5_mod.create_causal_mask
    create_recurrent_attention_mask = getattr(
        qwen3_5_mod, "create_recurrent_attention_mask", None
    )

    if past_key_values is not None or use_cache:
        raise ConfigError("LM loop training requires use_cache=False")
    hidden = tower.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
    batch, length, _ = hidden.shape
    if position_ids is None:
        position_ids = torch.arange(length, device=hidden.device).expand(batch, -1)
    if position_ids.ndim == 2:
        position_ids = position_ids.unsqueeze(0).expand(4, -1, -1)
    positions = position_ids[0]
    rotary = tower.rotary_emb(hidden, position_ids[1:])
    mask_args = dict(config=tower.config, inputs_embeds=hidden, attention_mask=attention_mask,
                     past_key_values=None, position_ids=positions)
    if create_recurrent_attention_mask is not None:
        linear_mask = create_recurrent_attention_mask(**mask_args)
    else:
        linear_mask = _fallback_recurrent_attention_mask(hidden, attention_mask)
    masks = {"full_attention": create_causal_mask(**mask_args),
             "linear_attention": linear_mask}
    loop = tower.loop

    def run_layers(x, start, end, gate=None):
        from arrietty.training.acemusic_flash_peft import loop_layer
        for index in range(start, end):
            layer = tower.layers[index]
            args = dict(position_embeddings=rotary, position_ids=positions, past_key_values=None,
                        use_cache=False, attention_mask=masks[tower.config.layer_types[index]], **kwargs)
            if loop.checkpoint_layers and tower.training:
                x = checkpoint(loop_layer, layer, x, gate, use_reentrant=False, **args)
            else:
                x = loop_layer(layer, x, gate, **args)
        return x

    prefix, core, suffix = loop.layout
    hidden = run_layers(hidden, 0, prefix)
    # ACE Music Flash Boundary (Apache-2.0). Keep the write local across recurrent visits.
    write = (hidden @ loop.projection.T) * loop.scale
    for visit in range(loop.depth):
        state = hidden if visit else loop.initial_state[positions].to(hidden.dtype)
        retained = state * loop.decay
        if loop.ortho_eps is not None:
            value, anchor = retained.float(), write.float()
            coefficient = (value * anchor).sum(-1, keepdim=True) / (anchor.square().sum(-1, keepdim=True) + loop.ortho_eps)
            retained = (value - coefficient * anchor).to(retained.dtype)
        gate = loop.visit_gates[visit] if hasattr(loop, "visit_gates") else None
        hidden = run_layers(retained * getattr(loop, "residual_scale", 1.0) + write, prefix, prefix + core, gate)
    hidden = run_layers(hidden, prefix + core, prefix + core + suffix)
    return Qwen3_5ModelOutputWithPast(last_hidden_state=tower.norm(hidden))


def _flatten_token_ids(encoded: Any) -> list[int]:
    ids = encoded["input_ids"] if isinstance(encoded, Mapping) else encoded
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(value) for value in ids]


def _release_training_memory(torch, device):
    import gc

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _resolve_lm_tokens(config, rows, torch, device, log_event, *, return_truncated=False):
    from arrietty.assets.acemusic_flash import ensure_training_audio_assets
    from arrietty.acemusic_flash_tokenizer import AceMusicFlashAudioTokenizer, resolve_row_music_tokens

    if not any(row.audio_path or row.music_tokens_path for row in rows):
        log_event("warning", "text_only_fallback", "No audio sources. Training on text prompts only.", {"rows": len(rows)})
        empty = [None] * len(rows)
        return (empty, [False] * len(rows)) if return_truncated else empty
    paths = ensure_training_audio_assets(config, rows)
    audio_tokenizer = None
    if any(row.audio_path and not row.music_tokens_path for row in rows):
        try:
            audio_tokenizer = AceMusicFlashAudioTokenizer(paths["audio tokenizer"], device=str(device))
        except (OSError, RuntimeError, ValueError) as exc:
            raise ConfigError(f"Unable to load audio tokenizer. {TOKEN_SOURCE_HELP}") from exc
    try:
        resolved = [
            resolve_row_music_tokens(
                music_tokens_path=row.music_tokens_path, audio_path=row.audio_path,
                tokenizer=audio_tokenizer, max_seconds=config.dataset.max_duration, required=False,
                return_truncated=True,
            )
            for row in rows
        ]
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise ConfigError(f"Unable to obtain 25 Hz music tokens. {TOKEN_SOURCE_HELP} {exc}") from exc
    finally:
        if audio_tokenizer is not None:
            if config.acemusic_flash.two_pass_offload:
                from arrietty.training.acemusic_flash_peft import offload_encoders

                offload_encoders(audio_tokenizer)
            del audio_tokenizer
            _release_training_memory(torch, device)
    tokens = [item[0] for item in resolved]
    clipped = [bool(item[1]) for item in resolved]
    missing = sum(value is None for value in tokens)
    if missing:
        raise ConfigError(f"Missing music tokens for {missing} of {len(rows)} rows. {TOKEN_SOURCE_HELP}")
    return (tokens, clipped) if return_truncated else tokens


@dataclass
class _LMExample:
    ids: list[int]
    prompt_len: int


def _music_vocab(tokenizer, sequences):
    """Check special tokens before encoding any labels, including small local vocabularies."""
    def exact(token):
        ids = _flatten_token_ids(tokenizer(token, add_special_tokens=False))
        convert = getattr(tokenizer, "convert_tokens_to_ids", None)
        if (len(ids) != 1 or ids[0] < 0 or ids[0] == getattr(tokenizer, "unk_token_id", None)
                or (convert and convert(token) != ids[0])):
            raise ConfigError(f"ACE Music tokenizer must encode {token} as one exact token ID")
        return ids[0]

    think = exact("</think>")
    used = {int(code) for seq in sequences if seq is not None for code in seq}
    try:
        size = len(tokenizer)
    except TypeError:
        size = getattr(tokenizer, "vocab_size", None)
    if size is not None and size < 32768:
        ids = {code: exact(f"<|{code:05d}|>") for code in used}
    else:
        first = exact("<|00000|>")
        for code in (1, 17, 1024, 16384, 32767):
            if exact(f"<|{code:05d}|>") != first + code:
                raise ConfigError("ACE Music tokenizer must expose 32768 contiguous music token IDs")
        if hasattr(tokenizer, "get_vocab"):
            vocab = tokenizer.get_vocab()
            if any(vocab.get(f"<|{code:05d}|>") != first + code for code in range(32768)):
                raise ConfigError("ACE Music tokenizer must expose 32768 contiguous music token IDs")
        ids = {code: first + code for code in used}
    if think in ids.values() or len(set(ids.values())) != len(ids):
        raise ConfigError("ACE Music tokenizer has conflicting music or </think> token IDs")
    return ids


def _encode_rows(
    tokenizer, rows, music_tokens, max_seq_length, log_event=None, *, source_truncated=None
) -> list[_LMExample]:
    from arrietty.acemusic_flash_tokenizer import format_music_tokens_text

    def encode(text):
        return _flatten_token_ids(tokenizer(text, add_special_tokens=False))

    music_ids = _music_vocab(tokenizer, music_tokens) if any(t is not None for t in music_tokens) else {}
    clipped_flags = [False] * len(rows) if source_truncated is None else list(source_truncated)
    examples = []
    truncated = 0
    for row, tokens, clipped in zip(rows, music_tokens, clipped_flags, strict=True):
        if tokens is None:
            prompt = build_chat_prompt(prepare_user_prompt(row.caption, row.lyrics))
            ids = _flatten_token_ids(tokenizer(prompt, add_special_tokens=False, truncation=True, max_length=max_seq_length))
            if len(ids) >= 2:
                examples.append(_LMExample(ids, 0))
            continue
        prefix = encode(build_lm_training_prompt(row.caption, row.lyrics))
        available = max_seq_length - len(prefix)
        # Duration tokenization can shrink at whole seconds. Search down from the
        # absolute upper bound, encoding only the short wrapper until it fits.
        for count in range(min(len(tokens), available), 0, -1):
            duration = round(count / 25.0, 2)
            plan = f"<think>\nduration: {duration:.15g}\n</think>\n\n"
            wrapper = encode(plan)
            if len(wrapper) + count <= available:
                break
        else:
            raise ConfigError(f"Increase max_seq_length={max_seq_length} to fit the prompt, plan and at least one music token")
        kept = tokens[:count]
        target = encode(plan + format_music_tokens_text(kept))
        if target != wrapper + [music_ids[int(code)] for code in kept]:
            raise ConfigError("ACE Music tokenizer must encode each music token as one exact token ID after the plan")
        end = encode("<|im_end|>")
        if not clipped and count == len(tokens) and len(target) + len(end) <= available:
            target.extend(end)
        else:
            truncated += 1
        examples.append(_LMExample(prefix + target, len(prefix)))
    if not examples:
        raise ConfigError("ACE Music Flash examples are empty after tokenization/truncation")
    if truncated and log_event:
        log_event("warning", "lm_truncation", "LM examples truncated without an end marker.",
                  {"truncated": truncated, "examples": len(examples), "fraction": truncated / len(examples)})
    return examples


def _collate(torch, tokenizer, sequences: list[_LMExample], device, *, mask_prompt_loss=True, padding_free=False):
    if padding_free:
        ids, labels, offsets = [], [], [0]
        for sequence in sequences:
            ids.extend(sequence.ids)
            # Never predict the first token of the next song.
            start = max(1, sequence.prompt_len if mask_prompt_loss else 0)
            labels.extend([-100] * start + list(sequence.ids[start:]))
            offsets.append(len(ids))
        return dict(input_ids=torch.tensor([ids], device=device), labels=torch.tensor([labels], device=device),
                    attention_mask=None, cu_seqlens=torch.tensor(offsets, dtype=torch.int32))

    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0) or 0
    width = max(len(sequence.ids) for sequence in sequences)
    input_ids = torch.full((len(sequences), width), int(pad_id), dtype=torch.long)
    attention_mask = torch.zeros((len(sequences), width), dtype=torch.long)
    labels = torch.full((len(sequences), width), -100, dtype=torch.long)
    for row, sequence in enumerate(sequences):
        length = len(sequence.ids)
        input_ids[row, :length] = torch.tensor(sequence.ids, dtype=torch.long)
        attention_mask[row, :length] = 1
        start = sequence.prompt_len if mask_prompt_loss else 0
        labels[row, start:length] = input_ids[row, start:length]
    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attention_mask.to(device),
        "labels": labels.to(device),
    }


def _chunked_causal_loss(hidden, labels, lm_head, *, chunk_size=512, z_loss_weight=0.0, label_smoothing=0.0,
                         use_liger_flce=False, reference=None, dop_weight=0.0, anchor_alpha=0.0):
    """Project only supervised positions and recompute each chunk during backward."""
    import torch
    from torch.utils.checkpoint import checkpoint

    def chunk_loss(features, targets, ref):
        logits = lm_head(features).float()
        loss = torch.nn.functional.cross_entropy(logits, targets, reduction="sum", label_smoothing=label_smoothing)
        if ref is not None:
            from arrietty.training.acemusic_flash_peft import adapters_disabled

            with adapters_disabled(lm_head):
                base = lm_head(ref.to(features.device)).float().softmax(-1)
            log_probs = logits.log_softmax(-1)
            if anchor_alpha:
                loss = loss * (1 - anchor_alpha) - anchor_alpha * (base * log_probs).sum()
            if dop_weight:
                loss = loss + dop_weight * torch.nn.functional.kl_div(log_probs, base, reduction="sum")
        if z_loss_weight:
            loss = loss + z_loss_weight * logits.logsumexp(-1).square().sum()
        return loss

    shifted = labels[:, 1:]
    active = shifted != -100
    targets = shifted[active]
    if not targets.numel():
        raise ConfigError("ACE Music Flash LM batch has no shifted targets")
    features = hidden[:, :-1][active]
    if use_liger_flce and reference is None and isinstance(lm_head, torch.nn.Linear):
        try:
            from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

            fused = LigerFusedLinearCrossEntropyLoss(label_smoothing=label_smoothing, lse_square_scale=z_loss_weight)
            args = (lm_head.weight, features, targets)
            return fused(*args) if lm_head.bias is None else fused(*args, lm_head.bias)
        except (ImportError, OSError, TypeError, AttributeError, RuntimeError, ValueError, AssertionError):
            # Kernel builds and supported loss options vary across devices and releases.
            pass
    if reference is not None:
        reference = reference[:, :-1][active.to(reference.device)]
    total = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, targets.numel(), chunk_size):
        span = slice(start, start + chunk_size)
        total = total + checkpoint(chunk_loss, features[span], targets[span],
                                   None if reference is None else reference[span], use_reentrant=False)
    return total / targets.numel()


def _lm_training_loss(model, input_ids, attention_mask, labels, *, cu_seqlens=None, section=None):
    import torch

    from arrietty.training.acemusic_flash_peft import adapters_disabled

    def encode(ids, mask):
        return model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state

    def forward():
        if cu_seqlens is None:
            return encode(input_ids, attention_mask)
        # Recurrent GDN and the causal convolution also need a hard reset. Run each
        # packed segment through all loop visits, then share the supervised projection.
        offsets = cu_seqlens.tolist()
        return torch.cat([encode(input_ids[:, a:b], None) for a, b in zip(offsets, offsets[1:])], dim=1)

    options = {}
    if section is not None:
        options = {k: getattr(section, k) for k in
                   ("z_loss_weight", "label_smoothing", "use_liger_flce", "dop_weight", "anchor_alpha")}
        if section.dop_weight or section.anchor_alpha:
            with adapters_disabled(model):
                options["reference"] = forward().detach().cpu()
                options["chunk_size"] = 128
    return _chunked_causal_loss(forward(), labels, model.lm_head, **options)


def _optimizer_type(config):
    override = config.acemusic_flash.optimizer_type
    return config.trainer.optimizer_type if override == "inherit" else override


def _optimizer(torch: Any, config: Any, parameters: list[Any]):
    kind = _optimizer_type(config)
    if kind == "adamw8bit":
        from arrietty.training.peft_native import bitsandbytes

        return bitsandbytes().optim.AdamW8bit(parameters, lr=config.trainer.learning_rate,
                                               weight_decay=config.trainer.weight_decay)
    if kind == "paged_adamw_8bit":
        from arrietty.training.acemusic_flash_peft import bitsandbytes

        for group in parameters:
            params = group["params"] if isinstance(group, dict) else (group,)
            if any(p.requires_grad and p.device.type != "cuda" for p in params):
                raise ConfigError("bitsandbytes paged_adamw_8bit requires all trainable parameters on CUDA. "
                                  "Disable block_swap or use AdamW for CPU-resident parameters.")
        bnb = bitsandbytes()
        if torch.device(config.trainer.device).type != "cuda" or not torch.cuda.is_available():
            raise ConfigError("paged_adamw_8bit requires bitsandbytes with CUDA support")
        try:
            return bnb.optim.PagedAdamW8bit(parameters, lr=config.trainer.learning_rate,
                                            weight_decay=config.trainer.weight_decay)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            raise ConfigError("Unable to initialize bitsandbytes PagedAdamW8bit") from exc
    if kind in ("muon", "came", "prodigy"):
        from arrietty.training.acemusic_flash_peft import CAMEOptimizer, MuonOptimizer, ProdigyOptimizer

        if kind == "prodigy":
            try:
                from prodigyopt import Prodigy as optimizer
            except ImportError:
                optimizer = ProdigyOptimizer
        else:
            optimizer = MuonOptimizer if kind == "muon" else CAMEOptimizer
        return optimizer(parameters, lr=config.trainer.learning_rate, weight_decay=config.trainer.weight_decay)
    if kind == "adamw":
        return torch.optim.AdamW(
            parameters,
            lr=config.trainer.learning_rate,
            weight_decay=config.trainer.weight_decay,
        )
    if kind == "adafactor":
        from arrietty.transformers_compat import Adafactor

        return Adafactor(
            parameters,
            lr=config.trainer.learning_rate,
            weight_decay=config.trainer.weight_decay,
            relative_step=False,
            scale_parameter=False,
            warmup_init=False,
        )
    raise ConfigError(f"Unsupported ACE Music Flash optimizer_type: {kind}")


def _objective_metadata(config):
    section = config.acemusic_flash
    return {name: getattr(section, name) for name in (
        "preference_rl_enabled", "lm_preference_algo", "dit_preference_algo"
    )}


def _check_resume_objective(metadata, config):
    expected = _objective_metadata(config)
    if metadata.get("preference_rl_enabled", False) is not expected["preference_rl_enabled"]:
        raise ConfigError("ACE Music Flash resume preference_rl_enabled mismatch")
    if expected["preference_rl_enabled"]:
        for target in ("lm", "dit"):
            key = f"{target}_preference_algo"
            if metadata["target"] in (target, "both") and metadata.get(key) != expected[key]:
                raise ConfigError(f"ACE Music Flash resume {key} mismatch")


def _metadata(config: Any, *, epoch: int, step: int, target_modules: list[str]) -> dict[str, Any]:
    return {
        "backend": "acemusic_flash",
        "target": "lm",
        **_objective_metadata(config),
        "model_variant": config.trainer.model_variant,
        "rank": config.lora.rank,
        "alpha": config.lora.alpha,
        "dropout": config.lora.dropout,
        "bias": config.lora.bias,
        "target_modules": list(target_modules),
        "lm_use_loop": config.acemusic_flash.lm_use_loop,
        "optimizer_type": _optimizer_type(config),
        **{key: getattr(config.acemusic_flash, key) for key in RESUME_FIELDS
           if getattr(config.acemusic_flash, key) != RESUME_FIELDS[key]},
        **{key: getattr(config.acemusic_flash, key) for key in
           ("adapter_type", "use_rslora", "init_mode", "lokr_dora", "quantize_base", "lora_plus_lr_ratio")},
        "epoch": epoch,
        "step": step,
    }


def _validate_adapter_state(torch: Any, state: dict[str, Any], *, source: str, allow_zero=False) -> None:
    if not isinstance(state, dict) or not state:
        raise ConfigError(f"ACE Music Flash adapter has no LoRA tensors: {source}")
    for name, tensor in state.items():
        if not isinstance(name, str) or not torch.is_tensor(tensor):
            raise ConfigError(f"Invalid ACE Music Flash adapter tensor in {source}")
        if not bool(torch.isfinite(tensor).all()):
            raise ConfigError(f"ACE Music Flash adapter tensor is non-finite: {name}")
    # A DoRA adapter can train only the magnitudes while its B matrix stays zero.
    outputs = [tensor for name, tensor in state.items() if name.endswith((".lora_B", ".magnitude"))]
    check_tensors = outputs or list(state.values())
    if not allow_zero and not any(bool((tensor != 0).any()) for tensor in check_tensors):
        raise ConfigError(f"ACE Music Flash adapter weights are all zero: {source}")


def _save_final_adapter(torch: Any, safetensors_torch: Any, *, run_dir: Path, model: Any, metadata: dict[str, Any], trainer_state: dict[str, Any], adapter_dir: Path | None = None, intermediate=False, resume_step=0) -> Path:
    from arrietty.training.acemusic_flash_peft import adapter_state_dict, validate_effective_update

    if not intermediate:
        step = trainer_state.get("step", metadata.get("step"))
        if step is not None and step <= resume_step:
            raise ConfigError("ACE Music Flash final export requires a successful optimizer step")
        validate_effective_update(model)
    adapter_dir = adapter_dir or run_dir / "final_adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    if hasattr(model, "fisher_rank_map"):
        metadata = {**metadata, "rank_map": model.fisher_rank_map}
    if hasattr(model, "ag_projector"):
        trainer_state["ag_projector"] = model.ag_projector.state_dict()
    state = adapter_state_dict(model)
    _validate_adapter_state(torch, state, source=str(adapter_dir), allow_zero=intermediate)
    if intermediate:
        metadata = {**metadata, "intermediate": True}
    safetensors_torch.save_file(state, str(adapter_dir / "adapter_model.safetensors"))
    (adapter_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    _save_training_state(torch, safetensors_torch, trainer_state, adapter_dir, state, metadata)
    return adapter_dir


def _save_training_state(torch, st, trainer_state, directory, weights, metadata):
    torch.save(trainer_state, directory / "trainer_state.pt")
    if "ema" in trainer_state:
        ema = directory / "ema"
        ema.mkdir(exist_ok=True)
        profile = trainer_state["ema"]
        st.save_file({**weights, **profile["shadow"]}, str(ema / "adapter_model.safetensors"))
        info = {**metadata, "edm2_ema_sigma": profile["sigma"], "ema_step": profile["step"]}
        (ema / "metadata.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


RESUME_FIELDS = dict(loop_pass_aware=False, loop_pass_lr_ratio=1.0, loop_residual_scaling=False,
                     b_lora_preset="full", ag_repa_teacher="none", ag_repa_weight=0.0,
                     lora_plus_scope="lora_ab", lora_plus_lr_embedding=0.0, ag_repa_schedule="constant",
                     ag_repa_stop_fraction=0.5, ag_repa_min_weight=0.0)


def _check_resume_options(metadata, config):
    from arrietty.configs.acemusic_flash import PEFT_FIELDS

    section = config.acemusic_flash
    _check_resume_objective(metadata, config)
    if "optimizer_type" in metadata and metadata["optimizer_type"] != _optimizer_type(config):
        raise ConfigError("ACE Music Flash resume optimizer_type mismatch")

    for key in (*RESUME_FIELDS, "adapter_type", "use_rslora", "init_mode", "lokr_dora", "quantize_base", "lora_plus_lr_ratio"):
        if metadata.get(key, PEFT_FIELDS[key].default) != getattr(section, key):
            raise ConfigError(f"ACE Music Flash resume {key} mismatch")


def _load_adapter_parameters(
    torch: Any,
    safetensors_torch: Any,
    model: Any,
    path: Path,
    *,
    lora_linear_type: type[Any],
) -> list[str]:
    """Load adapter tensors saved either as safetensors or as legacy ``lora.pt``."""
    from arrietty.training.acemusic_flash_peft import ADAPTER_TYPES, adapter_parts

    root = _adapter_root(Path(path))
    intermediate = (root / "trainer_state.pt").is_file() and load_acemusic_flash_adapter_metadata(root).get("intermediate") is True
    state = _load_adapter_state(torch, safetensors_torch, root, allow_zero=intermediate)
    modules = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, (lora_linear_type, *ADAPTER_TYPES))
    }
    if not modules:
        raise ConfigError(f"ACE Music Flash resume adapter matches no injected LoRA modules: {root}")
    plan = []
    for key, param in model.named_parameters():
        if key.endswith(".visit_gates"):
            gates = state.pop(key, None)
            if gates is None or gates.shape != param.shape or not gates.is_floating_point():
                raise ConfigError("Incompatible loop visit gates")
            plan.append((param, gates))
    parsed = _adapter_modules(state, "resume")
    missing = sorted(set(modules) - set(parsed))
    if missing:
        raise ConfigError("ACE Music Flash resume adapter is missing injected modules: " + ", ".join(missing[:8]))
    extra = sorted(set(parsed) - set(modules))
    if extra:
        raise ConfigError("ACE Music Flash resume adapter has unexpected modules: " + ", ".join(extra[:8]))
    for name, module in modules.items():
        parts = parsed[name]
        expected = adapter_parts(module)
        if "base_bias" in parts and module.bias is not None:
            expected["base_bias"] = module.bias
        if "base_bias" in expected and "base_bias" not in parts:
            raise ConfigError(f"ACE Music Flash resume adapter is missing trained bias: {name}")
        if expected.keys() != parts.keys():
            raise ConfigError(f"ACE Music Flash resume adapter tensor mismatch: {name}")
        for key, value in parts.items():
            dest = expected[key]
            if not value.is_floating_point() or value.shape != dest.shape:
                raise ConfigError(f"ACE Music Flash resume adapter shape mismatch: {name}.{key}")
            plan.append((dest, value))
    with torch.no_grad():
        for dest, value in plan:
            dest.copy_(value)
    return list(modules)


def _training_ema(config, model):
    from arrietty.training.acemusic_flash_losses import PowerEMA

    mode = getattr(config.lora, "ema_mode", "none")
    if mode == "exp":
        return PowerEMA(model, config.lora.ema_power, mode="exp")
    sigma = config.acemusic_flash.edm2_ema_sigma or (config.lora.ema_power if mode == "power" else 0)
    return PowerEMA(model, sigma) if sigma else None


def _trainer_state_payload(
    torch: Any, optimizer: Any, scheduler: Any, *, epoch: int, step: int, device, ema=None,
    scaler: Any = None, preference=None,
) -> dict[str, Any]:
    baseline = preference.kto_baseline.value if preference is not None else None
    return {
        **({"kto_baseline": baseline.detach().cpu().clone()} if baseline is not None else {}),
        **({"ema": ema.state_dict()} if ema is not None else {}),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "step": step,
        "rng": torch.get_rng_state(),
        **({"cuda_rng": torch.cuda.get_rng_state(device)} if device.type == "cuda" else {}),
        **({"scaler": scaler.state_dict()} if _scaler_enabled(scaler) else {}),
    }


def _optimizer_step(torch, optimizer, scheduler, scaler, parameters, max_norm, *, strict=False):
    if _scaler_enabled(scaler):
        from arrietty.training import acemusic_flash_peft as peft

        return peft.optimizer_step(optimizer, scheduler, scaler, parameters, max_norm, strict=strict)
    torch.nn.utils.clip_grad_norm_(parameters, max_norm, error_if_nonfinite=strict)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()
    return True


def _restore_rng(torch, state, device):
    if state.get("rng") is not None:
        torch.set_rng_state(state["rng"])
    if device.type == "cuda" and "cuda_rng" in state:
        torch.cuda.set_rng_state(state["cuda_rng"], device)


def _restore_scheduler(scheduler, saved, step):
    scheduler.load_state_dict(saved)
    if hasattr(scheduler, "lr_lambdas"):
        # The optimizer saved the old curve's LR. The new lambdas use this run's total steps.
        scheduler.last_epoch = step
        rates = [base * scale(step) for base, scale in zip(scheduler.base_lrs, scheduler.lr_lambdas, strict=True)]
        for group, rate in zip(scheduler.optimizer.param_groups, rates, strict=True):
            group["lr"] = rate
        scheduler._last_lr = rates


def _latest_lm_checkpoint(config, bundle: Path) -> Path | None:
    import pickle

    import torch
    from safetensors import SafetensorError
    from safetensors import torch as st

    checkpoints = bundle.parent / "lm" / "checkpoints"
    candidates = [(int(p.name[5:]), p) for p in checkpoints.glob("step-*") if p.name[5:].isdecimal()]
    for step, path in sorted(candidates, reverse=True):
        try:
            meta = validate_acemusic_flash_adapter(config, path)
            if meta["target"] != "lm" or meta.get("intermediate") is not True or meta.get("step") != step:
                continue
            # trainer_state.pt is written last and may itself have been interrupted.
            state = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=True)
            if (
                not isinstance(state, dict)
                or state.get("step") != step
                or not isinstance(state.get("epoch"), int)
                or state["epoch"] != meta.get("epoch")
                or not isinstance(state.get("optimizer"), dict)
                or not isinstance(state.get("scheduler"), dict)
            ):
                continue
            _load_adapter_state(torch, st, path, allow_zero=True)
            return path.resolve()
        except torch.OutOfMemoryError:
            raise
        except (OSError, EOFError, ValueError, RuntimeError, pickle.UnpicklingError, SafetensorError):
            continue
    return None


def sample_preview(config, run_dir, step, model, metadata, log_event, callback=None, metrics=None):
    """Render a fixed-seed preview. A custom callback writes its WAV to output_path."""
    interval = config.acemusic_flash.sample_every_n_steps
    if not interval or step % interval:
        return
    from copy import deepcopy

    import torch

    from arrietty.training.acemusic_flash_peft import adapter_state_dict

    directory = Path(run_dir) / "samples" / f"step-{step:06d}"
    output = directory / "preview.wav"
    seed = max(0, int(config.eval.seed or 0))
    info = dict(step=step, seed=seed, target=metadata["target"], metrics=dict(metrics or {}))
    training = [(module, module.training) for module in model.modules()]
    device = torch.device(config.trainer.device)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []), torch.no_grad():
            torch.random.default_generator.manual_seed(seed)
            if device.type == "cuda":
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            model.eval()
            if callback is not None:
                result = callback(model=model, step=step, seed=seed, output_path=output)
                if result:
                    info["metrics"].update(result)
            else:
                import safetensors.torch as st

                preview = deepcopy(config)
                preview.run_mode = "generate"
                preview.eval.seed = seed
                preview.eval.audio_output = output
                preview.acemusic_flash.dit_adapter_path = None
                _validate_generation_assets(preview)
                with tempfile.TemporaryDirectory(dir=directory) as tmp:
                    preview.eval.adapter_path = Path(tmp)
                    if hasattr(model, "fisher_rank_map"):
                        metadata = {**metadata, "rank_map": model.fisher_rank_map}
                    st.save_file(adapter_state_dict(model), str(Path(tmp) / "adapter_model.safetensors"))
                    (Path(tmp) / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
                    generate_acemusic_flash(preview, run_dir=directory, log_event=log_event,
                                            update_metrics=lambda e, s, m: info["metrics"].update(m))
            if not output.is_file():
                raise ConfigError("Preview produced no audio")
            info["output"] = output.name
            (directory / "metadata.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        log_event("info", "preview", "Saved ACE Music preview.", info)
    except Exception as exc:
        log_event("warning", "preview_skipped", f"Could not render ACE Music preview. {exc}", info)
    finally:
        for module, enabled in training:
            module.training = enabled


def train_acemusic_flash(config: Any, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn,
                         sample_callback=None, teacher_callback=None, decoder=None) -> None:
    from copy import deepcopy

    from arrietty.configs.acemusic_flash import validate_acemusic_flash_config

    validate_acemusic_flash_config(config)
    run_dir = Path(run_dir)
    if config.acemusic_flash.dataset_prep_enabled:
        from arrietty.training.acemusic_flash_dataset_prep import prepare_acemusic_flash_dataset
        config = deepcopy(config)
        config.dataset.manifest_csv = prepare_acemusic_flash_dataset(config, run_dir=run_dir)
        config.acemusic_flash._source_manifest = None
        config.acemusic_flash.caption_column = "caption"
        config.acemusic_flash.lyrics_column = "lyrics"
    if config.acemusic_flash.preference_rl_enabled:
        from arrietty.training.acemusic_flash_preference import train_acemusic_flash_preference
        return train_acemusic_flash_preference(config, run_dir=run_dir, log_event=log_event,
            update_metrics=update_metrics, sample_callback=sample_callback, teacher_callback=teacher_callback, decoder=decoder)
    return _train_targets(config, run_dir, log_event, update_metrics, sample_callback, teacher_callback, decoder)


def _train_targets(config, run_dir, log_event, update_metrics, sample_callback, teacher_callback, decoder,
                   lm_train=None, dit_train=None):
    from copy import deepcopy

    lm_train = lm_train or _train_lm
    if dit_train is None and config.acemusic_flash.training_target != "lm":
        from arrietty.training.acemusic_flash_dit import train_acemusic_flash_dit
        dit_train = train_acemusic_flash_dit
    target = config.acemusic_flash.training_target
    callbacks = dict(log_event=log_event, update_metrics=update_metrics)
    if sample_callback is not None:
        callbacks["sample_callback"] = sample_callback
    if target == "lm":
        return lm_train(config, run_dir=run_dir, **callbacks)

    if decoder is not None:
        callbacks["decoder"] = decoder
    if teacher_callback is not None:
        callbacks["teacher_callback"] = teacher_callback
    if target == "dit":
        return dit_train(config, run_dir=run_dir, **callbacks)
    if config.trainer.model_variant != "acemusic_flash_bf16":
        raise ConfigError("ACE Music Flash joint training requires the BF16 language model")
    _validate_training_assets(config)
    bundle = run_dir / "final_adapter"
    resume = _adapter_root(Path(config.trainer.resume_from)) if config.trainer.resume_from else None
    lm_resume: Path | None = None
    if resume and resume.match("lm/checkpoints/step-*"):
        lm_resume = resume.resolve()
        resume = lm_resume.parents[2] / "final_adapter"
    elif resume and (resume / "final_adapter" / "metadata.json").is_file():
        resume = resume / "final_adapter"
    previous = validate_acemusic_flash_adapter(config, resume) if resume else {}
    if resume and previous["target"] != "both":
        raise ConfigError("Joint training requires a both adapter bundle for resume")
    if resume:
        _check_resume_objective(previous, config)
    interrupted = previous.get("phases_done") == ["dit"]
    if lm_resume is not None:
        if not interrupted or not (lm_resume / "trainer_state.pt").is_file():
            raise ConfigError("Joint LM checkpoint resume requires an interrupted bundle and trainer state")
    elif resume and not interrupted:
        lm_resume = (resume / "lm_adapter").resolve()
    elif interrupted:
        recorded_lm = _latest_lm_checkpoint(config, resume) or previous.get("lm_resume_from")
        if recorded_lm:
            lm_resume = Path(recorded_lm)
        elif (resume / "lm_adapter" / "metadata.json").is_file():
            lm_resume = (resume / "lm_adapter").resolve()
    meta: dict[str, Any] = {
        "backend": "acemusic_flash",
        "target": "both",
        **_objective_metadata(config),
        "model_variant": config.trainer.model_variant,
        "dit_adapter": "dit_adapter",
        "lm_adapter": "lm_adapter",
        "phases_done": [],
    }
    offset = 0
    for name, train in (("dit", dit_train), ("lm", lm_train)):
        directory = bundle / f"{name}_adapter"
        if interrupted and name == "dit":
            saved = resume / "dit_adapter"
            completed = validate_acemusic_flash_adapter(config, saved)
            _check_resume_objective(completed, config)
            if completed["target"] != "dit":
                raise ConfigError("Invalid completed DiT phase in joint adapter")
            if saved.resolve() != directory.resolve():
                shutil.copytree(saved, directory)
            log_event("info", "resume", "Reusing completed DiT phase.", {"path": str(saved)})
        else:
            child = deepcopy(config)
            child.acemusic_flash.training_target = name
            if name == "lm" and child.acemusic_flash.quantize_base == "fp8_scaled":
                child.acemusic_flash.quantize_base = "none"
            child.trainer.resume_from = (resume / "dit_adapter") if name == "dit" and resume else (lm_resume if name == "lm" else None)

            def phase_metrics(epoch, step, payload, phase=name, base=offset):
                update_metrics(epoch, base + step, {**payload, "phase": phase, "phase_step": step})

            if name == "lm":
                callbacks.pop("teacher_callback", None)
                callbacks.pop("decoder", None)
            train(child, run_dir=run_dir / name, adapter_dir=directory,
                  **{**callbacks, "update_metrics": phase_metrics})
        offset += load_acemusic_flash_adapter_metadata(directory)["step"]
        meta["phases_done"].append(name)
        if name == "dit" and lm_resume is not None:
            meta["lm_resume_from"] = str(lm_resume)
        elif name == "lm":
            meta.pop("lm_resume_from", None)
        temporary = bundle / "metadata.json.partial"
        temporary.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        temporary.replace(bundle / "metadata.json")
        if name == "dit":
            import torch

            _release_training_memory(torch, torch.device(config.trainer.device))
    update_metrics(config.trainer.epochs, offset, {"phase": "lm", "adapter_path": str(bundle)})


def _train_lm(config, *, run_dir, log_event, update_metrics, adapter_dir=None, sample_callback=None, preference=None):
    """Train the released causal language model on serialized prompts."""
    if config.trainer.model_variant != "acemusic_flash_bf16":
        raise ConfigError("ACE Music Flash LoRA training requires the BF16 language model (acemusic_flash_bf16)")
    torch, transformers, safetensors_torch = _training_dependencies()
    from arrietty.training import acemusic_flash_peft as peft
    from arrietty.training.lora_utils import LoRALinear, freeze_module, iter_trainable_parameters
    from arrietty.transformers_compat import get_scheduler

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    lm_dir = _validate_training_assets(config)
    rows = preference.rows if preference else read_acemusic_flash_rows(config)
    section = config.acemusic_flash

    device = torch.device(config.trainer.device)
    dtype = _dtype(torch, config.trainer.precision, device=device)
    if config.trainer.precision == "bf16" and dtype == getattr(torch, "float16", None):
        log_event(
            "warning",
            "precision_fallback",
            "CUDA device does not support BF16; falling back to FP16 with GradScaler.",
            {"requested": "bf16", "effective": "fp16"},
        )
    loop_dir = lm_dir / "loop"
    tokens, source_truncated = _resolve_lm_tokens(config, rows, torch, device, log_event, return_truncated=True)
    try:
        try:
            tokenizer = transformers.AutoTokenizer.from_pretrained(str(lm_dir), local_files_only=True, extra_special_tokens={})
        except TypeError as exc:
            if "extra_special_tokens" not in str(exc):
                raise
            tokenizer = transformers.AutoTokenizer.from_pretrained(str(lm_dir), local_files_only=True)
    except Exception as exc:
        raise ConfigError(f"Unable to load ACE Music Flash tokenizer from {lm_dir}: {exc}") from exc
    sequences = _encode_rows(
        tokenizer, rows, tokens, section.max_seq_length, log_event, source_truncated=source_truncated
    )
    if section.two_pass_offload or config.trainer.offload_encoder or getattr(config.trainer, "phase_offload_mode", "none") != "none":
        tokenizer = SimpleNamespace(pad_token_id=getattr(tokenizer, "pad_token_id", None),
                                    eos_token_id=getattr(tokenizer, "eos_token_id", None))
        _release_training_memory(torch, device)
    raw_quant = section.quantize_base if section.quantize_base != "none" else getattr(config.trainer, "quantization_mode", "none")
    if raw_quant == "fp8_scaled":
        if getattr(config.trainer, "quantization_fail_if_unsupported", True):
            raise ConfigError(
                "ACE Music Flash LM does not support fp8_scaled quantization; "
                "use int8, convrot8, or nf4 for LM, or set acemusic_flash.training_target=dit."
            )
        log_event(
            "warning",
            "optimization",
            "ACE Music Flash LM does not support fp8_scaled quantization; falling back to quantization_mode=none because quantization_fail_if_unsupported=False.",
            {"requested": "fp8_scaled", "effective": "none", "target": "lm"},
        )
        mode = "none"
    else:
        mode = raw_quant
    load_device = torch.device("cpu") if mode != "none" or peft.swap_requested(config) else device
    model = _load_training_model(torch, transformers, safetensors_torch, lm_dir, device=load_device, dtype=dtype)

    torch.manual_seed(int(config.eval.seed or 0))
    freeze_module(model)
    target_modules = list(config.lora.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"])
    looped = section.lm_use_loop
    _prepare_lm_calibration(model, loop_dir, section, config.trainer.gradient_checkpointing, load_device)

    def lm_metadata(**kwargs):
        meta = _metadata(config, target_modules=target_modules, **kwargs)
        meta["matched_modules"] = replaced
        if looped:
            meta.update(loop_layout=model.model.loop.layout, loop_depth=model.model.loop.depth)
        return meta

    width = max(1, config.trainer.batch_size)
    batches = (_collate(torch, tokenizer, sequences[i:i + width], load_device,
                        mask_prompt_loss=section.lm_mask_prompt_loss) for i in range(0, len(sequences), width))
    ranks = peft.training_ranks(model, config, target_modules, batches,
                                lambda net, batch: _lm_training_loss(net, **batch), run_dir, "lm")
    replaced = peft.apply_adapters(model, config.lora, section, target_modules, ranks)
    if mode in ("int8", "nf4", "convrot8"):
        from arrietty.training.frozen_quantization import quantize_frozen_linears_with_policy

        quantize_frozen_linears_with_policy(
            model,
            mode=mode,
            frozen_only=config.trainer.quantize_frozen_only,
            fail_if_unsupported=config.trainer.quantization_fail_if_unsupported,
            device=device,
            log_event=log_event,
        )
    else:
        peft.quantize_frozen(model, mode, device)
    if not replaced:
        raise ConfigError("ACE Music Flash LoRA injection matched no target modules")
    if looped and section.loop_pass_aware:
        loop = model.model.loop
        loop.visit_gates = torch.nn.Parameter(torch.ones(loop.depth, device=load_device))
    placement = peft.place_model(model, model.model, config, device, log_event)
    with placement:
        model.train()
        if not looped and config.trainer.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            try:
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                model.gradient_checkpointing_enable()
        if hasattr(model, "config") and hasattr(model.config, "use_cache"):
            model.config.use_cache = False

        parameters = list(iter_trainable_parameters(model))
        if not parameters:
            raise ConfigError("ACE Music Flash LoRA injection produced no trainable parameters")
        scaler = _grad_scaler(torch, device, dtype)
        use_scaler = _scaler_enabled(scaler)
        if use_scaler:
            parameters = _ensure_fp32_master_params_for_fp16(
                torch, model, parameters, lora_linear_type=LoRALinear
            )
        groups = peft.optimizer_groups(
            model, config.trainer.learning_rate, section.lora_plus_lr_ratio, section.loop_pass_lr_ratio,
            scope=section.lora_plus_scope, lr_embedding=section.lora_plus_lr_embedding or None,
            fail_if_unsupported=section.lora_plus_fail_if_unsupported,
        )
        optimizer = _optimizer(torch, config, groups)
        ema = _training_ema(config, model)
        batch_size = max(config.trainer.batch_size, 1)
        accumulation = max(config.trainer.gradient_accumulation, 1)
        if preference:
            sequences = preference.group(sequences)
        batches_per_epoch = math.ceil(len(sequences) / batch_size)
        updates_per_epoch = math.ceil(batches_per_epoch / accumulation)
        total_steps = max(updates_per_epoch * max(config.trainer.epochs, 1), 1)
        effective_warmup = min(max(int(config.trainer.warmup_steps), 0), max(total_steps - 1, 0))
        scheduler = get_scheduler(
            "cosine_with_restarts" if config.trainer.scheduler_type == "cosine_restarts" else config.trainer.scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=effective_warmup,
            num_training_steps=total_steps,
        )

        start_epoch = 0
        resume_step = 0
        if config.trainer.resume_from is not None:
            resume_path = Path(config.trainer.resume_from)
            metadata = validate_acemusic_flash_adapter(config, resume_path)
            if metadata["target"] != "lm":
                raise ConfigError("LM resume requires an LM adapter")
            _check_resume_options(metadata, config)
            expected = lm_metadata(epoch=0, step=0)
            for key in ("loop_layout", "loop_depth"):
                if key in metadata and metadata[key] != expected.get(key):
                    raise ConfigError(f"Incompatible LM adapter {key}")
            for key in ("rank", "alpha", "bias", "dropout", "target_modules", "lm_use_loop"):
                if metadata.get(key) != expected[key]:
                    raise ConfigError(f"ACE Music Flash LM resume {key} mismatch")
            loaded = _load_adapter_parameters(
                torch,
                safetensors_torch,
                model,
                resume_path,
                lora_linear_type=LoRALinear,
            )
            if use_scaler:
                _ensure_fp32_master_params_for_fp16(
                    torch, model, parameters, lora_linear_type=LoRALinear
                )
            state_file = _adapter_root(resume_path) / "trainer_state.pt"
            state = torch.load(state_file, map_location="cpu", weights_only=True) if state_file.is_file() else None
            if state is not None:
                if preference is not None and "kto_baseline" in state:
                    baseline = state["kto_baseline"]
                    if not torch.is_tensor(baseline) or baseline.ndim or not baseline.isfinite():
                        raise ConfigError("Invalid ACE Music Flash KTO baseline")
                    preference.kto_baseline.value = baseline.detach().float()
                optimizer.load_state_dict(state["optimizer"])
                for parameter, parameter_state in optimizer.state.items():
                    for key, value in parameter_state.items():
                        if torch.is_tensor(value):
                            parameter_state[key] = value.to(parameter.device)
                if ema and "ema" in state:
                    ema.load_state_dict(state["ema"])
                if use_scaler and "scaler" in state:
                    scaler.load_state_dict(state["scaler"])
                _restore_rng(torch, state, device)
                start_epoch = int(state.get("epoch", metadata.get("epoch", 0)))
                resume_step = int(state.get("step", metadata.get("step", 0)))
                _restore_scheduler(scheduler, state["scheduler"], resume_step)
                state_kind = "optimizer/scheduler state"
            else:
                start_epoch = int(metadata.get("epoch", 0))
                resume_step = int(metadata.get("step", 0))
                state_kind = "adapter weights only"
            # A joint run may stop after its last checkpoint but before publishing the LM adapter.
            finalize_checkpoint = (
                adapter_dir is not None and metadata.get("intermediate") is True
                and state is not None and start_epoch == config.trainer.epochs
            )
            if start_epoch >= max(config.trainer.epochs, 1) and not finalize_checkpoint:
                raise ConfigError("ACE Music Flash resume requires trainer.epochs greater than the saved epoch")
            log_event(
                "info",
                "resume",
                "ACE Music Flash adapter resume loaded.",
                {"path": str(resume_path), "modules": len(loaded), "epoch": start_epoch, "step": resume_step, "state": state_kind},
            )

            if finalize_checkpoint:
                _save_final_adapter(
                    torch, safetensors_torch, run_dir=run_dir, model=model, adapter_dir=adapter_dir,
                    metadata=lm_metadata(epoch=start_epoch, step=resume_step),
                    trainer_state=state,
                )
                return

        order = list(range(len(sequences)))
        global_step = resume_step
        applied_steps = skipped_steps = 0
        batch_cursor = 0
        last_loss = 0.0
        log_event(
            "info",
            "start",
            "ACE Music Flash language-model LoRA training started.",
            {"examples": len(sequences), "target_modules": target_modules, "replaced_modules": len(replaced)},
        )
        for epoch in range(start_epoch + 1, max(config.trainer.epochs, 1) + 1):
            shuffled = order[:]
            if hasattr(torch, "randperm"):
                permutation = torch.randperm(len(sequences)).tolist()
                shuffled = [int(index) for index in permutation]
            optimizer.zero_grad(set_to_none=True)
            total_batches = (len(shuffled) + batch_size - 1) // batch_size
            for batch_index, start in enumerate(range(0, len(shuffled), batch_size), start=1):
                batch_rows = [sequences[index] for index in shuffled[start : start + batch_size]]
                if preference:
                    with peft.activation_context(section, device):
                        loss = preference.lm_loss(model, tokenizer, batch_rows, device, section)
                else:
                    batch = _collate(torch, tokenizer, batch_rows, device, mask_prompt_loss=section.lm_mask_prompt_loss,
                                     padding_free=section.padding_free)
                    if section.z_loss_weight or section.label_smoothing or section.use_liger_flce or section.dop_weight or section.anchor_alpha:
                        batch["section"] = section
                    with peft.activation_context(section, device):
                        loss = _lm_training_loss(model, **batch)
                if not bool(torch.isfinite(loss.detach())):
                    raise ConfigError("ACE Music Flash training produced a non-finite loss")
                group_start = ((batch_index - 1) // accumulation) * accumulation
                group_size = max(1, min(accumulation, total_batches - group_start))
                scaled_loss = loss / group_size
                (scaler.scale(scaled_loss) if use_scaler else scaled_loss).backward()
                batch_cursor += 1
                last_loss = float(loss.detach().float().cpu())
                if batch_index % accumulation == 0 or start + batch_size >= len(shuffled):
                    scale_before = scaler.get_scale() if use_scaler else None
                    if not _optimizer_step(torch, optimizer, scheduler, scaler, parameters, config.trainer.max_grad_norm):
                        skipped_steps += 1
                        log_event(
                            "warning", "grad_overflow",
                            "ACE Music Flash FP16 gradient overflow; skipping optimizer step.",
                            {"epoch": epoch, "step": global_step, "loss": last_loss, "scale_before": float(scale_before),
                             "scale_after": float(scaler.get_scale()), "skipped_steps": skipped_steps},
                        )
                        continue
                    applied_steps += 1
                    global_step += 1
                    if ema:
                        ema.update()
                    if section.sample_every_n_steps:
                        sample_preview(config, run_dir, global_step, model,
                                       lm_metadata(epoch=epoch, step=global_step),
                                       log_event, sample_callback, {"loss": last_loss})
                    if global_step % max(config.trainer.log_every, 1) == 0 or global_step == 1:
                        update_metrics(epoch, global_step, {"loss": last_loss, "learning_rate": float(scheduler.get_last_lr()[0])})
                        log_event("info", "train_step", "ACE Music Flash training step complete.", {"epoch": epoch, "step": global_step, "loss": last_loss})
            if config.trainer.save_every > 0 and epoch % config.trainer.save_every == 0:
                checkpoint_dir = run_dir / "checkpoints" / f"step-{global_step:06d}"
                checkpoint_dir.mkdir(parents=True, exist_ok=True)
                weights = peft.adapter_state_dict(model)
                meta = lm_metadata(epoch=epoch, step=global_step)
                if hasattr(model, "fisher_rank_map"):
                    meta["rank_map"] = model.fisher_rank_map
                meta["intermediate"] = True
                torch.save(weights, checkpoint_dir / "lora.pt")
                (checkpoint_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
                state = _trainer_state_payload(torch, optimizer, scheduler, epoch=epoch, step=global_step,
                                               device=device, ema=ema, scaler=scaler, preference=preference)
                _save_training_state(torch, safetensors_torch, state, checkpoint_dir, weights, meta)
                del weights, state

        if applied_steps == 0:
            raise ConfigError(
                f"ACE Music Flash training completed zero optimizer updates (skipped_steps={skipped_steps}); "
                "gradients overflowed on every step."
            )

        metadata = lm_metadata(epoch=max(config.trainer.epochs, 1), step=global_step)
        trainer_state = _trainer_state_payload(torch, optimizer, scheduler, epoch=metadata["epoch"], step=global_step, device=device, ema=ema, scaler=scaler, preference=preference)
        trainer_state.update(batches_per_epoch=batches_per_epoch, batch_cursor=batch_cursor)
        adapter_dir = _save_final_adapter(
            torch,
            safetensors_torch,
            run_dir=run_dir,
            model=model,
            metadata=metadata,
            trainer_state=trainer_state,
            adapter_dir=adapter_dir,
            resume_step=resume_step,
        )
        update_metrics(max(config.trainer.epochs, 1), global_step, {"final_loss": last_loss, "adapter_path": str(adapter_dir)})
        log_event("info", "complete", "ACE Music Flash final adapter saved.", {"path": str(adapter_dir), "loss": last_loss})


def _adapter_root(path: Path) -> Path:
    if not path.exists():
        raise ConfigError(f"ACE Music Flash adapter path does not exist: {path}")
    return path if path.is_dir() else path.parent


def load_acemusic_flash_adapter_metadata(path: Path) -> dict[str, Any]:
    root = _adapter_root(Path(path))
    metadata_path = root / "metadata.json"
    if not metadata_path.is_file():
        raise ConfigError(f"ACE Music Flash adapter metadata is missing: {metadata_path}")
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Invalid ACE Music Flash adapter metadata: {metadata_path}") from exc
    if not isinstance(payload, dict):
        raise ConfigError("ACE Music Flash adapter metadata must be a JSON object")
    payload.setdefault("target", "lm")
    if payload["target"] not in ("lm", "dit", "both"):
        raise ConfigError("Unknown ACE Music Flash adapter target")
    return payload


def validate_acemusic_flash_adapter(config: Any, path: Path) -> dict[str, Any]:
    metadata = load_acemusic_flash_adapter_metadata(path)
    if metadata.get("backend") != "acemusic_flash":
        raise ConfigError("eval.adapter_path is not an ACE Music Flash adapter")
    if metadata["target"] != "dit" and metadata.get("model_variant") != config.trainer.model_variant:
        raise ConfigError(
            "ACE Music Flash adapter model_variant mismatch: "
            f"adapter={metadata.get('model_variant')!r} config={config.trainer.model_variant!r}"
        )
    return metadata


def _load_adapter_state(torch: Any, safetensors_torch: Any, root: Path, *, allow_zero=False) -> dict[str, Any]:
    safetensors_path = root / "adapter_model.safetensors"
    if safetensors_path.is_file():
        state = safetensors_torch.load_file(str(safetensors_path), device="cpu")
    else:
        legacy = root / "lora.pt"
        if not legacy.is_file():
            raise ConfigError(f"ACE Music Flash adapter weights are missing in {root}")
        state = torch.load(legacy, map_location="cpu", weights_only=True)
    _validate_adapter_state(torch, state, source=str(root), allow_zero=allow_zero)
    return state


def _header(path):
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= 100_000_000:
            raise ConfigError(f"Invalid ACE Music Flash safetensors header: {path}")
        header = json.loads(stream.read(length))
    header.pop("__metadata__", None)
    cursor = 0
    for start, end in sorted(entry["data_offsets"] for entry in header.values()):
        if start != cursor or end < start:
            raise ConfigError(f"Invalid ACE Music Flash tensor ranges: {path}")
        cursor = end
    if 8 + length + cursor != path.stat().st_size:
        raise ConfigError(f"Invalid ACE Music Flash checkpoint size: {path}")
    return 8 + length, header


def _legacy_target_families(metadata, target, available):
    from arrietty.training.multilora import declared_names
    from arrietty.training.peft_native import AdapterPolicy, selected_layer_names

    targets = declared_names(metadata["target_modules"])
    names = tuple(available)
    options = {**metadata, **metadata.get("adapter_options", {})}
    scope = options.get("block_scope", options.get("b_lora_preset", "full"))
    if scope not in ("all", "full", "style", "timbre"):
        raise ConfigError("Invalid ACE Music Flash adapter block scope")
    # Native ACE presets apply to the DiT tower in joint training.
    if ("block_scope" not in options and target.lower() == "lm"
            and not any(name.startswith(("transformer.", "blocks.")) for name in names)):
        scope = "full"
    policy = AdapterPolicy(b_lora_preset="full" if scope == "all" else scope,
                           attention_scope=options.get("attention_scope", "both"),
                           exclude_patterns=options.get("exclude_patterns", ()))
    return list({suffix for name in selected_layer_names(names, policy, targets)
                 for suffix in targets if name.endswith(suffix)})


def _adapter_modules(state, target, metadata=None, *, available=None):
    from arrietty.training.multilora import (
        _adapter_modules as group_modules, declared_names, validate_rank_map, validate_target_families,
    )

    modules = group_modules(state, target)
    if metadata is not None:
        validate_rank_map(metadata, modules)
        # A preset or joint LM/DiT run can select only a subset of the requested families.
        exact = "matched_modules" in metadata
        if exact and declared_names(metadata["matched_modules"]) != modules.keys():
            raise ConfigError("ACE Music Flash tensors differ from declared targets")
        if "target_modules" in metadata:
            targets = metadata["target_modules"]
            if not exact and available is not None:
                targets = _legacy_target_families(metadata, target, available)
            validate_target_families(modules, targets, require_all=not exact, partial_suffix=True)
    return modules


def module_metadata(metadata, name):
    from arrietty.training.multilora import module_metadata as resolve_metadata

    return resolve_metadata(metadata, name)


def _merge_adapter(source, adapter_path, destination, metadata, *, target):
    """Validate all targets, then patch one tensor at a time without reserializing the shards."""
    from arrietty.training.acemusic_flash_peft import merged_weight, validate_shapes

    loop_error = "Loop-dependent LM adapters require logical-layer hook inference and cannot be physically merged"
    if target == "LM" and (metadata.get("loop_pass_aware") or metadata.get("loop_residual_scaling")):
        raise ConfigError(loop_error)
    source = Path(source).resolve()
    if target == "LM" and metadata.keys() & {"loop_layout", "loop_depth", "loop_core_start", "loop_core_end"}:
        directory = source / "loop"
        if not directory.is_dir():
            raise ConfigError(f"Missing LM loop configuration in {directory}")
        _, layout, depth = _read_lm_loop_config(directory)
        expected = dict(loop_layout=layout, loop_depth=depth, loop_core_start=layout[0],
                        loop_core_end=layout[0] + layout[1])
        for key, value in expected.items():
            if key in metadata and metadata[key] != value:
                raise ConfigError(f"LM loop layout or depth mismatch for {key} in {directory}")
    root = _adapter_root(Path(adapter_path).resolve())
    destination = Path(destination).resolve()
    for left, right in ((source, root), (source, destination), (root, destination)):
        if left.is_relative_to(right) or right.is_relative_to(left):
            raise ConfigError(f"{target} merge paths must not overlap: {left}, {right}")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ConfigError(f"{target} merge destination must be empty: {destination}")
    rank, alpha = metadata.get("rank"), metadata.get("alpha")
    if (type(rank) is not int or rank <= 0 or type(alpha) not in (int, float)
            or not math.isfinite(alpha) or not alpha):
        raise ConfigError(f"Invalid {target} adapter rank or alpha")
    torch, _, st = _training_dependencies()
    state = _load_adapter_state(torch, st, root)
    if target == "LM" and "model.loop.visit_gates" in state:
        raise ConfigError(loop_error)
    shards = [source / "weights.safetensors"] if target == "DiT" else sorted(source.glob("*.safetensors"))
    index = {}
    for shard in shards:
        offset, header = _header(shard)
        for key, entry in header.items():
            if key in index:
                raise ConfigError(f"Duplicate {target} checkpoint tensor: {key}")
            index[key] = shard.name, offset, entry

    def projections():
        for key, (_, _, entry) in index.items():
            if not key.endswith(".weight") or len(entry["shape"]) != 2:
                continue
            name = key.removesuffix(".weight")
            if target == "DiT":
                name = name.removeprefix("model.")
                if name.startswith(("prompt_encoder.", "lyrics_encoder.")):
                    continue
            elif name.startswith("model.language_model."):
                name = "model." + name.removeprefix("model.language_model.")
            yield name

    modules = _adapter_modules(state, target, metadata, available=projections())
    types = {"F16": torch.float16, "BF16": torch.bfloat16, "F32": torch.float32, "F64": torch.float64}
    edits = {}

    def schedule(key, shape, parts, local=None):
        filename, offset, entry = index[key]
        start, end = entry["data_offsets"]
        dtype = types.get(entry["dtype"])
        if (key in edits or dtype is None or tuple(entry["shape"]) != shape
                or end - start != math.prod(shape) * dtype.itemsize):
            raise ConfigError(f"Duplicate or invalid {target} tensor shape or dtype: {key}")
        edits[key] = filename, offset + start, end - start, dtype, shape, parts, local

    for name, parts in modules.items():
        candidates = [name]
        if target == "DiT":
            bare = name.removeprefix("model.")
            if bare.startswith(("prompt_encoder.", "lyrics_encoder.")):
                raise ConfigError(f"DiT adapter cannot edit text encoders: {name}")
            candidates = ["model." + bare, bare]
        elif name.startswith("model."):
            candidates.append("model.language_model." + name[len("model."):])
        matches = [p for p in candidates if p + ".weight" in index]
        if len(matches) != 1:
            raise ConfigError(f"Missing or ambiguous {target} adapter module: {name}")
        prefix = matches[0]
        shape = tuple(index[prefix + ".weight"][2]["shape"])
        local = module_metadata(metadata, name)
        validate_shapes(shape, parts, local, target)
        schedule(prefix + ".weight", shape, parts, local)
        bias = parts.get("base_bias")
        key = prefix + ".bias"
        if bias is not None:
            if key not in index or bias.shape != (shape[0],):
                raise ConfigError(f"Missing or invalid {target} checkpoint bias: {name}")
            schedule(key, tuple(bias.shape), (bias,))
        elif metadata.get("bias") in ("all", "lora_only") and key in index:
            raise ConfigError(f"Missing trained {target} bias: {name}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.partial-", dir=str(destination.parent)))
    try:
        shutil.copytree(source, staging, dirs_exist_ok=True)
        for key, (filename, position, size, dtype, shape, parts, local) in edits.items():
            with (staging / filename).open("r+b") as output:
                output.seek(position)
                if isinstance(parts, dict):
                    data = bytearray(size)
                    if output.readinto(data) != size:
                        raise ConfigError(f"Truncated {target} weight: {key}")
                    base = torch.frombuffer(data, dtype=dtype).reshape(shape)
                    merged = merged_weight(base, parts, local)
                    del base, data
                else:
                    merged = parts[0]
                merged = merged.to(dtype).contiguous()
                if not torch.isfinite(merged).all():
                    raise ConfigError(f"Non-finite merged {target} tensor: {key}")
                output.seek(position)
                output.write(merged.view(torch.uint8).numpy())
        if destination.exists():
            destination.rmdir()
        staging.replace(destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def merge_acemusic_flash_adapter(lm_dir: Path, adapter_path: Path, destination: Path, metadata: dict[str, Any]) -> None:
    _merge_adapter(lm_dir, adapter_path, destination, metadata, target="LM")


def _require_acemusic_runtime():
    try:
        from acemusic.audio_output import committed_pcm, write_wav
        from acemusic.backend import worker_commands
        from acemusic.options import validate_options
        from acemusic.pipeline import Pipeline
        from acemusic.session import Session
    except ImportError as exc:
        raise _dependency_error("acemusic", exc)
    return committed_pcm, write_wav, worker_commands, validate_options, Pipeline, Session


def _generation_output_path(config: Any, run_dir: Path) -> Path:
    output = Path(config.eval.audio_output) if config.eval.audio_output is not None else Path(run_dir) / "acemusic-flash.wav"
    if output.exists() and output.is_dir():
        return output / "acemusic-flash.wav"
    if output.suffix.lower() != ".wav":
        return output / "acemusic-flash.wav"
    return output


def _validate_generation_assets(config: Any) -> dict[str, Path]:
    from arrietty.assets.acemusic_flash import resolved_acemusic_flash_assets

    paths = resolved_acemusic_flash_assets(config)
    encoder = paths["spec encoder"]
    if config.acemusic_flash.edit_mode != "none" and (not encoder.is_file() or not encoder.stat().st_size):
        raise ConfigError(f"Editing requires a local AceSpecEncoderV2 at spec_encoder_path: {encoder}")
    for name in ("language model", "DiT", "audio decoder"):
        path = paths[name]
        if not (path / "config.json").is_file():
            raise ConfigError(f"ACE Music Flash {name} config is missing: {path / 'config.json'}")
    return paths


def _worker_args(config: Any, paths: dict[str, Path], lm_dir: Path, *, dit_dir: Path | None = None) -> SimpleNamespace:
    section = config.acemusic_flash
    drafter = Path(paths["drafter"])
    return SimpleNamespace(
        models=Path(paths["root"]),
        target=Path(lm_dir),
        drafter=drafter if section.use_drafter_dspark and (drafter / "config.json").is_file() else None,
        dit=dit_dir or Path(paths["DiT"]),
        decoder=Path(paths["audio decoder"]),
        backend="pytorch",
        lm_backend=section.lm_backend,
        bits=None,
        draft_text=None,
        draft_music=None,
        kv_cache_memory_bytes=None,
        gpu_memory_utilization=None,
        lm_device=None,
        ar_python=sys.executable,
        audio_python=sys.executable,
        audio_device=None,
    )


def resolve_generation_adapters(config):
    adapters = {}
    if config.eval.adapter_path is not None:
        root = _adapter_root(Path(config.eval.adapter_path))
        metadata = validate_acemusic_flash_adapter(config, root)
        target = metadata["target"]
        if target == "both":
            if metadata.get("phases_done") == ["dit"]:
                raise ConfigError("Incomplete ACE Music Flash bundle. Resume LM training before generation.")
            for name in ("lm", "dit"):
                child = root / f"{name}_adapter"
                meta = validate_acemusic_flash_adapter(config, child)
                if meta["target"] != name:
                    raise ConfigError(f"Expected {name} adapter in {child}")
                adapters[name] = (child, meta)
        else:
            adapters[target] = (root, metadata)
    extra = config.acemusic_flash.dit_adapter_path
    if extra is not None:
        if "dit" in adapters:
            raise ConfigError("Two DiT adapters specified. Supply only one DiT adapter")
        meta = validate_acemusic_flash_adapter(config, extra)
        if meta["target"] != "dit":
            raise ConfigError("acemusic_flash.dit_adapter_path must point to a DiT adapter")
        adapters["dit"] = (extra, meta)
    return adapters


def uses_native_render(section, lm_meta):
    return bool(section.edit_mode != "none" or section._native_render or section.sampler_solver != "ab3" or section.sampler_flow_shift != 1
                or section.cfg_scale > 1 or section.apg_enabled or section.lora_skip_early_steps
                or section.multilora_slots or section.multilora_export_path or section.lm_min_p
                or section.lm_typical_p != 1 or lm_meta.get("loop_pass_aware") or lm_meta.get("loop_residual_scaling"))


def baseline_section(config):
    """Keep the adapted noise and LM backend routes while removing every adapter."""
    section = config.acemusic_flash
    lm_meta = resolve_generation_adapters(config).get("lm", (None, {}))[1]
    return replace(
        section, multilora_slots=(), dit_adapter_path=None, multilora_export_path=None,
        _native_render=uses_native_render(section, lm_meta),
        _lm_backend_explicit=section._lm_backend_explicit or bool(section.multilora_slots or lm_meta),
    )


def without_multilora_export(section):
    return replace(section, multilora_export_path=None,
                   _native_render=section._native_render or bool(section.multilora_export_path))


def generate_acemusic_flash(config: Any, *, run_dir: Path, log_event: LogFn, update_metrics: MetricFn) -> None:
    """Generate a real 48 kHz stereo song through the installed ACE Music runtime."""
    from arrietty.audio_quality import inspect_audio
    from arrietty.configs.acemusic_flash import validate_acemusic_flash_config

    validate_acemusic_flash_config(config)
    section = config.acemusic_flash
    edit = None
    blueprint_score = None
    blueprint_metadata = {}
    if section.edit_mode != "none" or section.blueprint_yaml or section.blueprint_path:
        from copy import deepcopy
        from arrietty.training.acemusic_flash_edit import (
            compile_blueprint_conditioning, parse_musical_blueprint, prepare_edit,
        )
        if section.runtime_backend == "audio_cpp_gguf":
            raise ConfigError("Editing and blueprints require the ACE Music PyTorch pipeline")
        config = deepcopy(config)
        section = config.acemusic_flash
        if section.edit_mode != "none":
            edit = prepare_edit(section)
            config.eval.duration_seconds = max(0.08, edit.frames / 25)
            if config.eval.duration_seconds > 600:
                raise ConfigError("ACE Music edit window including context must not exceed 600 seconds")
        if section.blueprint_path or section.blueprint_yaml:
            try:
                text = section.blueprint_path.read_text(encoding="utf-8-sig") if section.blueprint_path else section.blueprint_yaml
            except OSError as exc:
                raise ConfigError(f"Cannot read blueprint_path: {exc}") from exc
            compiled = compile_blueprint_conditioning(parse_musical_blueprint(text), config.eval.style_prompt, config.eval.lyrics)
            config.eval.style_prompt = compiled["style_prompt"]
            config.eval.lyrics = compiled["lyrics"]
            blueprint_score = compiled["abc"]
            blueprint_metadata = compiled["metadata"]
            if blueprint_score:
                section.abc_mode = True
    if section.multilora_export_path and section.multilora_export_path.exists():
        raise ConfigError("Choose a new multilora_export_path to avoid overwriting an existing adapter")
    if section.runtime_backend == "audio_cpp_gguf":
        try:
            from audio_cpp_gguf import generate
        except ImportError as exc:
            raise ConfigError("Install the optional audio_cpp_gguf runner with generate() support") from exc
        return generate(config, run_dir=run_dir, log_event=log_event, update_metrics=update_metrics)
    committed_pcm, write_wav, worker_commands, validate_options, Pipeline, Session = _require_acemusic_runtime()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    paths = _validate_generation_assets(config)

    adapters = resolve_generation_adapters(config)
    lm_meta = adapters.get("lm", (None, {}))[1]
    native = uses_native_render(section, lm_meta)
    sampling = {}
    if section.lm_temperature != 1:
        sampling["temperature"] = section.lm_temperature
    if section.lm_repetition_penalty != 1.2:
        sampling["penalty"] = section.lm_repetition_penalty

    score = section.score_path.read_text(encoding="utf-8") if section.score_path is not None else None
    score = blueprint_score or score
    try:
        options = validate_options(
            dict(
                caption=config.eval.style_prompt,
                lyrics=config.eval.lyrics,
                seed=config.eval.seed,
                duration=config.eval.duration_seconds,
                abc=section.abc_mode,
                music=True,
                score=score,
                **blueprint_metadata,
                sampler="ab3",
                steps=section.dit_steps,
                cfg_scale=section.cfg_scale,
                fixed_window=True,
                streaming=not native and not section.whole_song,
                **({"sampling": {"music": sampling}} if sampling else {}),
            )
        )
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"Invalid ACE Music Flash generation options: {exc}") from exc

    session_root = run_dir / "acemusic_sessions"
    session_root.mkdir(parents=True, exist_ok=True)
    session = Session(session_root, options)
    output = _generation_output_path(config, run_dir)
    if edit is not None and output.resolve() == section.source_audio_path.resolve():
        raise ConfigError("Choose an edit output distinct from source_audio_path")
    output.parent.mkdir(parents=True, exist_ok=True)

    def _needs_fp16_cuda_workers() -> bool:
        if str(config.trainer.device).startswith("cpu"):
            return False
        try:
            import torch
        except ImportError:
            return False
        cuda = getattr(torch, "cuda", None)
        if cuda is None or not callable(getattr(cuda, "is_available", None)) or not cuda.is_available():
            return False
        try:
            target_device = torch.device(config.trainer.device)
        except Exception:
            target_device = None
        return not _cuda_supports_native_bf16(torch, target_device)

    def _lm_checkpoint_is_packed_quantized(target_lm_dir: Path) -> bool:
        if config.trainer.model_variant in ("acemusic_flash_int4", "acemusic_flash_int8", "acemusic_flash_fp8"):
            return True
        cfg_path = target_lm_dir / "config.json"
        if cfg_path.is_file():
            try:
                data = json.loads(cfg_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("quantization_config"):
                    return True
            except (OSError, ValueError):
                pass
        return False

    def run_pipeline(lm_dir: Path, dit_dir: Path | None = None) -> None:
        args = _worker_args(config, paths, lm_dir, dit_dir=dit_dir)
        if section.runtime_backend != "auto":
            args.lm_backend = "transformers" if section.runtime_backend == "pytorch" else section.runtime_backend
        elif (native and not (section.multilora_slots or section.lm_min_p or section.lm_typical_p != 1 or lm_meta)
              and not section._lm_backend_explicit and section.lm_backend == "transformers"
              and str(config.trainer.device).startswith("cuda")):
            from arrietty.training.acemusic_flash_sampler import detect_optimal_runtime_backend
            detected = detect_optimal_runtime_backend(device=config.trainer.device)
            args.lm_backend = "transformers" if detected == "pytorch" else detected
        try:
            commands = worker_commands(args)
        except (OSError, ValueError, FileNotFoundError) as exc:
            raise ConfigError(f"ACE Music Flash worker configuration failed: {exc}") from exc
        env_overrides: dict[str, str] = {}
        if _needs_fp16_cuda_workers():
            # Upstream nanovllm's _PackedLinear preserves packed.scale.dtype (bfloat16) for
            # compressed-tensors checkpoints (lm-int4/int8/fp8), so forcing --dtype float16
            # there causes a BFloat16-vs-Half mismatch in conv1d/GDN layers. Only force
            # float16 for unquantized checkpoints (transformers or runtime-packed bf16).
            use_fp16_lm = args.lm_backend == "transformers" or (
                args.lm_backend == "nanovllm" and not _lm_checkpoint_is_packed_quantized(lm_dir)
            )
            if use_fp16_lm and "lm" in commands and "--dtype" not in commands["lm"]:
                commands = {**commands, "lm": [*commands["lm"], "--dtype", "float16"]}
            if args.lm_backend == "nanovllm" and "ACEMUSIC_NANOVLLM_DECODE_ATTN" not in os.environ:
                env_overrides["ACEMUSIC_NANOVLLM_DECODE_ATTN"] = "sdpa"
        log_event(
            "info",
            "start",
            "ACE Music Flash generation started.",
            {"session": str(session.directory), "lm_backend": args.lm_backend, "staged": native or section.staged},
        )
        if native:
            settings = {key: getattr(section, key) for key in (
                "sampler_solver", "sampler_flow_shift", "dit_steps", "cfg_scale", "apg_enabled",
                "apg_momentum", "apg_norm_threshold", "apg_eta", "guidance_interval_start",
                "guidance_interval_end", "lora_skip_early_steps", "multilora_merge_method",
                "lm_repetition_penalty", "lm_temperature", "lm_min_p", "lm_typical_p",
            )}
            settings["lm_backend"] = args.lm_backend
            (session.directory / "native_sampler.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
        previous_env = {key: os.environ.get(key) for key in env_overrides}
        pipeline = None
        try:
            os.environ.update(env_overrides)
            if native:
                from arrietty.training.acemusic_flash_sampler import native_pipeline
                pipeline = native_pipeline(Pipeline, commands, config, paths, session, adapters,
                                           **({"edit": edit} if edit is not None else {}))
            else:
                pipeline = Pipeline(commands, session.directory / "logs", staged=section.staged, quiet=True)
            pipeline.run(session)
        finally:
            if pipeline is not None:
                pipeline.close()
            for key, old_value in previous_env.items():
                if old_value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old_value
        if session.status != "complete":
            error = next((event["message"] for event in reversed(session.events) if event.get("event") == "error"), "")
            raise RuntimeError(f"ACE Music Flash generation {session.status}: {error} (logs: {session.directory})")

    lm_dir = paths["language model"]
    dit_dir = paths["DiT"]
    if native or not adapters:
        run_pipeline(lm_dir)
    else:
        with tempfile.TemporaryDirectory(
            prefix="acemusic-flash-merged-", dir=str(run_dir), ignore_cleanup_errors=True
        ) as temporary:
            if "lm" in adapters:
                path, meta = adapters["lm"]
                lm_dir = Path(temporary) / "merged_lm"
                merge_acemusic_flash_adapter(paths["language model"], path, lm_dir, meta)
            if "dit" in adapters:
                from arrietty.training.acemusic_flash_dit import merge_acemusic_flash_dit_adapter

                path, meta = adapters["dit"]
                dit_dir = Path(temporary) / "merged_dit"
                merge_acemusic_flash_dit_adapter(paths["DiT"], path, dit_dir, meta)
            run_pipeline(lm_dir, dit_dir)

    audio = committed_pcm(session.pcm) if edit is None else edit.rendered
    if audio is None or not len(audio):
        raise ConfigError("ACE Music Flash generation produced empty audio")
    if edit is None:
        write_wav(audio, output)
    else:
        import soundfile as sf
        sf.write(output, audio, 48000, subtype="FLOAT")
    mir_gate_kwargs = (
        {
            "verifiable_mir_enabled": True,
            "max_true_peak_dbtp": config.quality.audio_max_true_peak_dbtp,
            "min_phase_corr": config.quality.audio_min_phase_corr,
            "target_lufs": config.quality.audio_target_lufs,
            "max_vocal_per": config.quality.audio_max_vocal_per,
            "vocal_per_provenance": config.quality.audio_vocal_per_provenance,
            "lyrics": getattr(config.eval, "lyrics", ""),
        }
        if getattr(config.quality, "audio_verifiable_mir_enabled", False)
        else {}
    )
    report = inspect_audio(
        output,
        minimum_seconds=config.quality.audio_minimum_seconds,
        minimum_rms=config.quality.audio_minimum_rms,
        maximum_peak=config.quality.audio_maximum_peak,
        **mir_gate_kwargs,
    )
    if report["sample_rate"] != 48000 or report["channels"] != 2:
        raise ConfigError(
            f"ACE Music Flash output must be 48 kHz stereo, got {report['sample_rate']} Hz / {report['channels']} channels"
        )
    if not report["ok"]:
        raise ConfigError("ACE Music Flash output failed audio validation: " + "; ".join(report["issues"]))
    update_metrics(
        1,
        1,
        {
            "duration_seconds": report["duration_seconds"],
            "output": str(output),
            "sample_rate": report["sample_rate"],
            "channels": report["channels"],
            "sampler_solver": section.sampler_solver,
        },
    )
    log_event(
        "info",
        "complete",
        "ACE Music Flash audio generated.",
        {"path": str(output), "duration_seconds": report["duration_seconds"], "adapter": str(config.eval.adapter_path) if config.eval.adapter_path else None},
    )
