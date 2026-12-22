"""
Lean Per-Phase Model Loading for ACE-Step Training V2

Two entry points:
    load_preprocessing_models()  -- VAE + text encoder + condition encoder
    load_decoder_for_training()  -- Full model with decoder accessible

Each function loads only what is needed for its phase, supports torch.no_grad()
context, and provides proper cleanup helpers.
"""

from __future__ import annotations

import gc
import json
import logging
from asyncio import CancelledError as AsyncCancelledError
from concurrent.futures import CancelledError as FutureCancelledError
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


def _asset_event(observer: Any, event: str, **details: Any) -> Any:
    """Record ordinary observer failures without swallowing cancellation."""
    if observer is None:
        return None
    try:
        return getattr(observer, event)(**details)
    except (AsyncCancelledError, FutureCancelledError):
        raise
    except Exception as exc:
        try:
            reporter = getattr(observer, "observation_error", None)
            if reporter is not None:
                reporter(event=event, role=details.get("role"), error_type=type(exc).__name__)
        except (AsyncCancelledError, FutureCancelledError):
            raise
        except Exception:
            pass
        try:
            logger.warning("[WARN] Asset observer %s failed (%s)", event, type(exc).__name__)
        except (AsyncCancelledError, FutureCancelledError):
            raise
        except Exception:
            pass
        return None


def _loading_info_unsupported(error: TypeError) -> bool:
    message = str(error)
    return "output_loading_info" in message and "unexpected keyword argument" in message


def _asset_call(
    observer: Any, role: str, path: Path, operation: str, function: Any, **kwargs: Any,
) -> Any:
    if observer is None:
        return function(str(path), **kwargs)
    options: Dict[str, Any] = {}
    for key in ("attn_implementation", "trust_remote_code", "dtype", "weights_only"):
        if key in kwargs:
            value = str(kwargs[key]) if key == "dtype" else kwargs[key]
            if type(value) in (str, bool, int):
                options[key] = value
    token = _asset_event(
        observer, "before_load", role=role, path=path, operation=operation,
        options=options, source_path=__file__,
    )
    capture_info = (
        operation == "from_pretrained"
        and role in ("vae", "text_encoder", "condition_encoder")
        and getattr(type(observer), "capture_neural_loading_info", False) is True
        and "output_loading_info" not in kwargs
    )
    info = None
    outcome = None
    try:
        if capture_info:
            try:
                loaded = function(str(path), **kwargs, output_loading_info=True)
            except TypeError as exc:
                if not _loading_info_unsupported(exc):
                    raise
                loaded = function(str(path), **kwargs)
                outcome = "unsupported_keyword"
            if outcome is not None:
                value = loaded
            elif type(loaded) is tuple and len(loaded) == 2:
                value, info = loaded
                outcome = "reported"
            elif type(loaded) is tuple:
                # An unexpected tuple is not a completeness report. Retain the
                # model when present; an empty tuple needs the legacy call.
                value = loaded[0] if loaded else function(str(path), **kwargs)
                outcome = "malformed_result"
            else:
                value = loaded
                outcome = "unreported"
        else:
            value = function(str(path), **kwargs)
    except BaseException as exc:
        _asset_event(
            observer, "after_load", token=token, role=role, path=path,
            source_path=__file__, value=None, error_type=type(exc).__name__,
        )
        raise
    if capture_info:
        _asset_event(
            observer, "loading_info", token=token, role=role,
            info=info, outcome=outcome,
        )
    _asset_event(
        observer, "after_load", token=token, role=role, path=path,
        source_path=__file__, value=value, error_type=None,
    )
    return value


def _asset_place(
    value: Any, path: Path, device: str, dtype: torch.dtype, observer: Any, role: str,
) -> Any:
    try:
        value = value.to(device=device, dtype=dtype)
        value.eval()
    except BaseException as exc:
        _asset_event(
            observer, "failed", role=role, path=path, source_path=__file__,
            stage="placement_or_eval", error_type=type(exc).__name__,
        )
        raise
    _asset_event(
        observer, "returned", role=role, path=path, source_path=__file__, value=value,
    )
    return value


def _is_flash_attention_available(device: str) -> bool:
    """Check if flash_attn is usable on the target device.

    Requirements (all must be met):
        1. Device is CUDA.
        2. GPU compute capability >= 8.0 (Ampere / RTX 30xx or newer).
        3. ``flash_attn`` package is importable.
    """
    if not device.startswith("cuda"):
        return False
    try:
        dev_idx = int(device.split(":")[1]) if ":" in device else 0
        props = torch.cuda.get_device_properties(dev_idx)
        if props.major < 8:
            logger.info(
                "[INFO] Flash Attention skipped: GPU compute capability %d.%d < 8.0",
                props.major, props.minor,
            )
            return False
    except Exception:
        return False
    try:
        import flash_attn  # noqa: F401
        return True
    except ImportError:
        return False


# Variant -> subdirectory mapping
_VARIANT_DIR = {
    "turbo": "acestep-v15-turbo",
    "base": "acestep-v15-base",
    "sft": "acestep-v15-sft",
    # XL (4B DiT) variants
    "xl_turbo": "acestep-v15-xl-turbo",
    "xl_base": "acestep-v15-xl-base",
    "xl_sft": "acestep-v15-xl-sft",
}


def _resolve_model_dir(checkpoint_dir: str | Path, variant: str) -> Path:
    """Return the model subdirectory for *variant* under *checkpoint_dir*.

    Checks the known ``_VARIANT_DIR`` mapping first.  If *variant* is not
    a recognised alias, it is treated as a literal subdirectory name (to
    support custom fine-tunes with arbitrary folder names).
    """
    # 1. Known alias (turbo -> acestep-v15-turbo, etc.)
    subdir = _VARIANT_DIR.get(variant)
    if subdir is not None:
        p = Path(checkpoint_dir) / subdir
        if p.is_dir():
            return p

    # 2. Literal subdirectory name (e.g. "my-custom-finetune")
    p = Path(checkpoint_dir) / variant
    if p.is_dir():
        return p

    # 3. None found
    raise FileNotFoundError(
        f"Model directory not found: tried {_VARIANT_DIR.get(variant, variant)!r} "
        f"and {variant!r} under {checkpoint_dir}"
    )


def _vae_dir(checkpoint_dir: str | Path) -> Path:
    """Select the shared VAE path without loading it."""
    return Path(checkpoint_dir) / "vae"


def _text_dir(checkpoint_dir: str | Path) -> Path:
    """Select the shared text encoder and tokenizer path."""
    return Path(checkpoint_dir) / "Qwen3-Embedding-0.6B"


def _resolve_silence_latent_path(
    checkpoint_dir: str | Path, variant: str | None = None,
) -> Path | None:
    """Select the same root, variant, or last-resort silence file as the loader."""
    ckpt = Path(checkpoint_dir)
    candidate = ckpt / "silence_latent.pt"
    if candidate.is_file():
        return candidate
    if variant is not None:
        subdir = _VARIANT_DIR.get(variant, f"acestep-v15-{variant}")
        candidate = ckpt / subdir / "silence_latent.pt"
        if candidate.is_file():
            return candidate
    for subdir in _VARIANT_DIR.values():
        candidate = ckpt / subdir / "silence_latent.pt"
        if candidate.is_file():
            return candidate
    return None


def _resolve_dtype(precision: str) -> torch.dtype:
    """Map precision string to torch dtype."""
    mapping = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }
    return mapping.get(precision, torch.bfloat16)


def read_model_config(checkpoint_dir: str | Path, variant: str) -> Dict[str, Any]:
    """Read and return the model ``config.json`` as a dict.

    Useful for extracting ``timestep_mu``, ``timestep_sigma``,
    ``data_proportion``, ``is_turbo``, etc. without loading the model.
    """
    model_dir = _resolve_model_dir(checkpoint_dir, variant)
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"config.json not found at {config_path}")
    return json.loads(config_path.read_text())


# ---------------------------------------------------------------------------
# Decoder loading (for training / estimation)
# ---------------------------------------------------------------------------

def load_decoder_for_training(
    checkpoint_dir: str | Path,
    variant: str = "turbo",
    device: str = "cpu",
    precision: str = "bf16",
    *,
    asset_observer: Optional[Any] = None,
) -> Any:
    """Load the full ``AceStepConditionGenerationModel`` for training.

    The model is loaded in eval mode with gradients disabled on all
    parameters (the caller -- the trainer -- will selectively enable
    gradients on LoRA-injected parameters).

    Args:
        checkpoint_dir: Root checkpoints directory.
        variant: 'turbo', 'base', or 'sft'.
        device: Target device string.
        precision: 'bf16', 'fp16', or 'fp32'.

    Returns:
        The loaded ``AceStepConditionGenerationModel`` instance.
    """
    from transformers import AutoModel

    try:
        model_dir = _resolve_model_dir(checkpoint_dir, variant)
    except FileNotFoundError:
        _asset_event(
            asset_observer, "missing", role="condition_encoder", path=Path(checkpoint_dir),
            reason="model_directory_not_found",
        )
        raise
    dtype = _resolve_dtype(precision)

    logger.info("[INFO] Loading model from %s (variant=%s, dtype=%s)", model_dir, variant, dtype)
    print(f"[INFO] Loading model from {model_dir} (variant={variant}, dtype={dtype})")

    # Try attention implementations in preference order.
    # flash_attention_2 first (matches handler.initialize_service), then sdpa, then eager.
    attn_candidates = []
    if _is_flash_attention_available(device):
        attn_candidates.append("flash_attention_2")
    attn_candidates.extend(["sdpa", "eager"])

    model = None
    last_err: Optional[Exception] = None

    for attn_impl in attn_candidates:
        try:
            model = _asset_call(
                asset_observer, "condition_encoder", model_dir, "from_pretrained",
                AutoModel.from_pretrained,
                trust_remote_code=True,
                attn_implementation=attn_impl,
                dtype=dtype,
            )
            print(f"[OK] Model loaded with attn_implementation={attn_impl}")
            break
        except (AsyncCancelledError, FutureCancelledError):
            raise
        except Exception as exc:
            last_err = exc
            logger.warning("[WARN] Failed with attn_implementation=%s: %s", attn_impl, exc)

    if model is None:
        raise RuntimeError(
            f"Failed to load model from {model_dir}: {last_err}"
        ) from last_err

    # Freeze everything by default -- trainer will unfreeze LoRA params
    try:
        for param in model.parameters():
            param.requires_grad = False
    except BaseException as exc:
        _asset_event(
            asset_observer, "failed", role="condition_encoder", path=model_dir,
            source_path=__file__, stage="freeze", error_type=type(exc).__name__,
        )
        raise

    model = _asset_place(model, model_dir, device, dtype, asset_observer, "condition_encoder")

    _reinit_rotary_buffers(model)
    logger.info("[OK] Model on %s (%s), all params frozen", device, dtype)
    return model


def _reinit_rotary_buffers(model: Any) -> int:
    """Recompute non-persistent rotary inv_freq buffers after from_pretrained.

    Under transformers >= 5, models loaded with trust_remote_code=True whose
    custom _init_weights omits RotaryEmbedding materialize non-persistent
    inv_freq buffers from meta via torch.empty, leaving NaN/Inf garbage.
    """
    reinit_count = 0
    for module in model.modules():
        if not hasattr(module, "inv_freq"):
            continue
        inv_freq_buf = getattr(module, "inv_freq", None)
        if not isinstance(inv_freq_buf, torch.Tensor):
            continue
        rope_init_fn = getattr(module, "rope_init_fn", None) or getattr(
            module, "compute_default_rope_parameters", None
        )
        cfg = getattr(module, "config", None)
        if not callable(rope_init_fn) or cfg is None:
            continue
        target_device = (
            inv_freq_buf.device if inv_freq_buf.device.type != "meta" else torch.device("cpu")
        )
        try:
            new_inv_freq, attn_scaling = rope_init_fn(cfg, target_device)
        except TypeError:
            new_inv_freq, attn_scaling = rope_init_fn(cfg)
            new_inv_freq = new_inv_freq.to(device=target_device)
        module.register_buffer("inv_freq", new_inv_freq, persistent=False)
        if hasattr(module, "original_inv_freq"):
            module.original_inv_freq = new_inv_freq
        if hasattr(module, "attention_scaling"):
            module.attention_scaling = attn_scaling
        reinit_count += 1
    if reinit_count:
        logger.info("[OK] Reinitialized %d non-persistent rotary inv_freq buffer(s)", reinit_count)
    bad = [
        name
        for name, tensor in (
            *model.named_parameters(),
            *model.named_buffers(),
        )
        if isinstance(tensor, torch.Tensor)
        and tensor.is_floating_point()
        and tensor.device.type != "meta"
        and not torch.isfinite(tensor).all()
    ]
    if bad:
        logger.warning("[WARN] Non-finite model tensors after load: %s", bad[:10])
    return reinit_count


# ---------------------------------------------------------------------------
# Preprocessing models (VAE + text encoder + condition encoder)
# ---------------------------------------------------------------------------

def load_preprocessing_models(
    checkpoint_dir: str | Path,
    variant: str = "turbo",
    device: str = "cpu",
    precision: str = "bf16",
    *,
    asset_observer: Optional[Any] = None,
) -> Dict[str, Any]:
    """Load only models needed for the preprocessing phase.

    Returns a dict with keys:
        - ``model``: the full ``AceStepConditionGenerationModel``
        - ``vae``: ``AutoencoderOobleck`` (or None)
        - ``text_tokenizer``: HuggingFace tokenizer
        - ``text_encoder``: Qwen3 text encoder

    The caller must call :func:`cleanup_preprocessing_models` when done.
    """
    from transformers import AutoModel, AutoTokenizer
    from diffusers.models import AutoencoderOobleck

    ckpt = Path(checkpoint_dir)
    dtype = _resolve_dtype(precision)
    result: Dict[str, Any] = {}

    # 1. Full model (needed for condition encoder)
    if asset_observer is None:
        model = load_decoder_for_training(checkpoint_dir, variant, device, precision)
    else:
        model = load_decoder_for_training(
            checkpoint_dir, variant, device, precision, asset_observer=asset_observer,
        )
    result["model"] = model

    # 2. VAE
    vae_path = _vae_dir(ckpt)
    if vae_path.is_dir():
        vae = _asset_call(
            asset_observer, "vae", vae_path, "from_pretrained", AutoencoderOobleck.from_pretrained,
        )
        vae = _asset_place(vae, vae_path, device, dtype, asset_observer, "vae")
        result["vae"] = vae
        logger.info("[OK] VAE loaded from %s", vae_path)
    else:
        _asset_event(asset_observer, "missing", role="vae", path=vae_path, reason="vae_directory_missing")
        result["vae"] = None
        logger.warning("[WARN] VAE directory not found: %s", vae_path)

    # 3. Text encoder + tokenizer
    text_path = _text_dir(ckpt)
    if text_path.is_dir():
        tokenizer = _asset_call(
            asset_observer, "tokenizer", text_path, "from_pretrained", AutoTokenizer.from_pretrained,
        )
        _asset_event(
            asset_observer, "returned", role="tokenizer", path=text_path,
            source_path=__file__, value=tokenizer,
        )
        result["text_tokenizer"] = tokenizer
        text_enc = _asset_call(
            asset_observer, "text_encoder", text_path, "from_pretrained", AutoModel.from_pretrained,
        )
        text_enc = _asset_place(text_enc, text_path, device, dtype, asset_observer, "text_encoder")
        result["text_encoder"] = text_enc
        logger.info("[OK] Text encoder loaded from %s", text_path)
    else:
        _asset_event(asset_observer, "missing", role="tokenizer", path=text_path, reason="text_directory_missing")
        _asset_event(asset_observer, "missing", role="text_encoder", path=text_path, reason="text_directory_missing")
        result["text_tokenizer"] = None
        result["text_encoder"] = None
        logger.warning("[WARN] Text encoder directory not found: %s", text_path)

    return result


def cleanup_preprocessing_models(models: Dict[str, Any]) -> None:
    """Free memory occupied by preprocessing models.

    Moves tensors to CPU, deletes references, and forces garbage collection.
    """
    for key in list(models.keys()):
        obj = models.pop(key, None)
        if obj is not None and hasattr(obj, "to"):
            try:
                obj.to("cpu")
            except Exception:
                pass
        del obj

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("[OK] Preprocessing models cleaned up")


# ---------------------------------------------------------------------------
# Per-component loaders (for sequential / low-VRAM preprocessing)
# ---------------------------------------------------------------------------

def load_vae(
    checkpoint_dir: str | Path,
    device: str = "cpu",
    precision: str = "bf16",
    *,
    asset_observer: Optional[Any] = None,
) -> Any:
    """Load only the VAE (``AutoencoderOobleck``).

    Returns the VAE model in eval mode, or raises ``FileNotFoundError``
    if the ``vae/`` directory is missing.
    """
    from diffusers.models import AutoencoderOobleck

    vae_path = _vae_dir(checkpoint_dir)
    if not vae_path.is_dir():
        _asset_event(asset_observer, "missing", role="vae", path=vae_path, reason="vae_directory_missing")
        raise FileNotFoundError(f"VAE directory not found: {vae_path}")

    dtype = _resolve_dtype(precision)
    vae = _asset_call(
        asset_observer, "vae", vae_path, "from_pretrained", AutoencoderOobleck.from_pretrained,
    )
    vae = _asset_place(vae, vae_path, device, dtype, asset_observer, "vae")
    logger.info("[OK] VAE loaded from %s (%s)", vae_path, dtype)
    return vae


def load_text_encoder(
    checkpoint_dir: str | Path,
    device: str = "cpu",
    precision: str = "bf16",
    *,
    asset_observer: Optional[Any] = None,
) -> Tuple[Any, Any]:
    """Load the text tokenizer and encoder (Qwen3-Embedding-0.6B).

    Returns:
        ``(tokenizer, text_encoder)`` -- both ready for inference.

    Raises ``FileNotFoundError`` if the encoder directory is missing.
    """
    from transformers import AutoModel, AutoTokenizer

    text_path = _text_dir(checkpoint_dir)
    if not text_path.is_dir():
        _asset_event(asset_observer, "missing", role="tokenizer", path=text_path, reason="text_directory_missing")
        _asset_event(asset_observer, "missing", role="text_encoder", path=text_path, reason="text_directory_missing")
        raise FileNotFoundError(f"Text encoder directory not found: {text_path}")

    dtype = _resolve_dtype(precision)
    tokenizer = _asset_call(
        asset_observer, "tokenizer", text_path, "from_pretrained", AutoTokenizer.from_pretrained,
    )
    _asset_event(
        asset_observer, "returned", role="tokenizer", path=text_path,
        source_path=__file__, value=tokenizer,
    )
    encoder = _asset_call(
        asset_observer, "text_encoder", text_path, "from_pretrained", AutoModel.from_pretrained,
    )
    encoder = _asset_place(encoder, text_path, device, dtype, asset_observer, "text_encoder")
    logger.info("[OK] Text encoder loaded from %s (%s)", text_path, dtype)
    return tokenizer, encoder


def load_silence_latent(
    checkpoint_dir: str | Path,
    device: str = "cpu",
    precision: str = "bf16",
    variant: str | None = None,
    *,
    asset_observer: Optional[Any] = None,
) -> torch.Tensor:
    """Load ``silence_latent.pt`` from the checkpoint directory.

    The tensor is transposed to match the handler convention
    ``(1, T, 64)`` and moved to *device* / *dtype*.

    Search order:
        1. ``checkpoint_dir/silence_latent.pt`` (root -- custom layouts)
        2. ``checkpoint_dir/<variant_subdir>/silence_latent.pt`` (upstream)
        3. Scan all known variant subdirectories as a last-resort fallback

    Raises ``FileNotFoundError`` if the file cannot be found anywhere.
    """
    ckpt = Path(checkpoint_dir)
    sl_path = _resolve_silence_latent_path(checkpoint_dir, variant)

    if sl_path is None:
        _asset_event(
            asset_observer, "missing", role="silence_latent", path=ckpt,
            reason="silence_file_not_found_in_search",
        )
        raise FileNotFoundError(
            f"silence_latent.pt not found under {ckpt} "
            f"(checked root and variant subdirectories)"
        )

    dtype = _resolve_dtype(precision)
    sl = _asset_call(
        asset_observer, "silence_latent", sl_path, "torch.load", torch.load, weights_only=True,
    )
    try:
        sl = sl.transpose(1, 2)
        sl = sl.to(device=device, dtype=dtype)
    except BaseException as exc:
        _asset_event(
            asset_observer, "failed", role="silence_latent", path=sl_path,
            source_path=__file__, stage="tensor_conversion", error_type=type(exc).__name__,
        )
        raise
    _asset_event(
        asset_observer, "returned", role="silence_latent", path=sl_path,
        source_path=__file__, value=sl,
    )
    logger.info("[OK] silence_latent loaded from %s", sl_path)
    return sl


def unload_models(*models: Any) -> None:
    """Move models to CPU, delete references, and free GPU memory.

    Accepts any number of model objects (or ``None`` values, which are
    silently skipped).
    """
    for obj in models:
        if obj is None:
            continue
        if hasattr(obj, "to"):
            try:
                obj.to("cpu")
            except Exception:
                pass
        del obj

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.info("[OK] Models unloaded and GPU cache cleared")
