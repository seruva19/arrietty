"""Native wrapper around the pinned public MuLaCover inference pipeline."""

from __future__ import annotations

import csv
import copy
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import importlib
import math
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

from arrietty.training import music_ar
from arrietty.training import lora_utils as native_lora
from arrietty.config_base import ConfigError
from arrietty.configs.mulacover import HEARTCODEC_SOURCE_REVISION, SOURCE_REVISION
from arrietty.assets.mulacover import validate_mulacover_assets
from arrietty.training.heartlib_tokens import load_heartcodec_tokens
from arrietty.training.frozen_quantization import quantize_frozen_linears
from arrietty.training.lora_utils import (
    apply_lora_adapters,
    freeze_module,
    iter_trainable_parameters,
    load_lora_metadata,
    load_lora_state,
    save_final_lora_adapter,
    save_lora_checkpoint,
)
from arrietty.training.mulacover_objective import teacher_forcing_loss


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, float]], None]
DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "output_proj"]


@contextmanager
def _heartcodec_compat_context(pipeline_class: Any):
    """Allow HeartCodec's scalar-vs-[1] RVQ initted buffers under Transformers 5."""
    import torch

    candidates: list[Any] = []
    seen_ids: set[int] = set()

    def _collect(cls: Any) -> None:
        if cls is None or not isinstance(cls, type) or id(cls) in seen_ids:
            return
        if callable(getattr(cls, "from_pretrained", None)):
            seen_ids.add(id(cls))
            candidates.append(cls)

    pipe_module = sys.modules.get(getattr(pipeline_class, "__module__", ""))
    if pipe_module is not None:
        _collect(getattr(pipe_module, "HeartCodec", None))
    try:
        heartcodec_mod = importlib.import_module("heartlib.heartcodec.modeling_heartcodec")
        _collect(getattr(heartcodec_mod, "HeartCodec", None))
    except ImportError:
        pass
    for name, mod in list(sys.modules.items()):
        if mod is not None and (name.startswith("mulacover") or name.startswith("heartlib")):
            _collect(getattr(mod, "HeartCodec", None))

    originals: list[tuple[Any, Any]] = []
    try:
        for codec_cls in candidates:
            orig_attr = codec_cls.__dict__.get("from_pretrained")
            bound_orig = codec_cls.from_pretrained

            def _make_loader(orig_fn):
                @classmethod
                def _compat_from_pretrained(cls, *args, **kwargs):
                    kwargs.setdefault("ignore_mismatched_sizes", True)
                    result = orig_fn(*args, **kwargs)
                    codec = result[0] if isinstance(result, tuple) else result
                    if hasattr(codec, "modules"):
                        for module in codec.modules():
                            initted = getattr(module, "initted", None)
                            if isinstance(initted, torch.Tensor) and initted.numel() == 1:
                                initted.fill_(True)
                    return result

                return _compat_from_pretrained

            originals.append((codec_cls, orig_attr))
            codec_cls.from_pretrained = _make_loader(bound_orig)
        yield
    finally:
        for codec_cls, orig_attr in originals:
            if orig_attr is None:
                try:
                    delattr(codec_cls, "from_pretrained")
                except AttributeError:
                    pass
            else:
                setattr(codec_cls, "from_pretrained", orig_attr)


def _ensure_rotary_caches(model: Any, device: Any = None) -> None:
    import torch

    seen: set[int] = set()
    for module in model.modules():
        if id(module) in seen:
            continue
        seen.add(id(module))
        rope_init = getattr(module, "rope_init", None)
        if callable(rope_init) and not getattr(module, "is_cache_built", False):
            rope_init()
        if device is not None:
            cache = getattr(module, "cache", None)
            if isinstance(cache, torch.Tensor) and cache.device != device:
                module.cache = cache.to(device)


def _separate_shared_rotary_caches(model: Any) -> None:
    """Give each torchtune layer its own buffer-only RoPE before block swapping.

    Keep each attention layer's rotary cache independently placed during block
    swapping. RoPE has no learned parameters; cloning its cache preserves its values.
    """
    for transformer in (model.backbone, model.decoder):
        seen: set[int] = set()
        for layer in transformer.layers:
            attention = layer.attn
            rope = getattr(attention, "pos_embeddings", None)
            if rope is None or id(rope) not in seen:
                if rope is not None:
                    seen.add(id(rope))
                continue
            if any(True for _ in rope.parameters()):
                raise ConfigError("Cannot split a shared trainable positional embedding for block swapping")
            attention.pos_embeddings = copy.deepcopy(rope)


def _move_model_without_swapped_blocks(model: Any, swapped_indices: tuple[int, ...], device: Any) -> None:
    """Move resident modules without ever staging CPU-swapped layers on CUDA."""
    import torch

    containers = (model.backbone.layers, model.decoder.layers)
    backbone_count = len(containers[0])
    detached: list[tuple[Any, int, Any]] = []
    try:
        for index in swapped_indices:
            container, slot = (
                (containers[0], index) if index < backbone_count
                else (containers[1], index - backbone_count)
            )
            layer = container[slot]
            container[slot] = torch.nn.Identity()
            detached.append((container, slot, layer))
        model.to(device)
    finally:
        for container, slot, layer in detached:
            container[slot] = layer


@dataclass(slots=True)
class MuLaCoverRow:
    example_id: str
    audio_path: Path | None
    token_value: str | None
    lyrics: str
    tags: str
    reference_audio: Path | None
    melody_midi: Path | None
    chord_midi: Path | None
    drum_midi: Path | None


def _source_package(source_dir: Path) -> Path:
    root = Path(source_dir).resolve()
    package_root = root / "src"
    required = (
        package_root / "mulacover" / "__init__.py",
        package_root / "mulacover" / "pipeline.py",
        package_root / "mulacover" / "modeling.py",
        package_root / "mulacover" / "symbolic.py",
    )
    missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
    if missing:
        raise ConfigError("MuLaCover source checkout is incomplete: " + ", ".join(missing))
    git_args: list[str] | None = None
    if (root / ".git").exists():
        git_args = ["git", "-C", str(root), "rev-parse", "HEAD"]
    elif (root / ".git_disabled").exists():
        git_args = [
            "git", f"--git-dir={root / '.git_disabled'}", f"--work-tree={root}",
            "rev-parse", "HEAD",
        ]
    if git_args is not None:
        try:
            revision = subprocess.check_output(git_args, text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ConfigError(f"Cannot verify MuLaCover source revision at {root}") from exc
        if revision != SOURCE_REVISION:
            raise ConfigError(
                f"MuLaCover source revision {revision or '<empty>'} is not the pinned {SOURCE_REVISION}"
            )
    return package_root


def _pipeline_class(source_dir: Path):
    package_root = _source_package(source_dir)
    existing = sys.modules.get("mulacover")
    if existing is not None:
        module_file = getattr(existing, "__file__", None)
        if module_file is None or not Path(module_file).resolve().is_relative_to(package_root):
            raise ConfigError(
                "A different mulacover package is already imported; restart the worker "
                "before selecting another pinned source checkout"
            )
        return existing.MuLaCoverGenPipeline
    entry = str(package_root)
    sys.path.insert(0, entry)
    try:
        module = importlib.import_module("mulacover")
    except (ImportError, OSError) as exc:
        raise ConfigError(
            "Unable to import the pinned MuLaCover runtime and its dependencies"
        ) from exc
    finally:
        if entry in sys.path:
            sys.path.remove(entry)
    module_file = getattr(module, "__file__", None)
    if module_file is None or not Path(module_file).resolve().is_relative_to(package_root):
        raise ConfigError("Imported MuLaCover does not come from mulacover.source_dir")
    return module.MuLaCoverGenPipeline


def _input_value(value: str) -> str:
    """Preserve literal text while normalizing an existing text-file path."""

    try:
        path = Path(value)
        return str(path.resolve()) if path.is_file() else value
    except OSError:
        return value


def _existing(path: Path | None, label: str) -> str:
    if path is None or not path.is_file():
        raise ConfigError(f"MuLaCover {label} is missing: {path}")
    return str(path.resolve())


def _generation_inputs(section: Any) -> dict[str, Any]:
    inputs: dict[str, Any] = {
        "lyrics": _input_value(section.lyrics),
        "tags": _input_value(section.tags),
    }
    if section.conditioning_mode == "reference_audio":
        inputs["ref_audio"] = _existing(section.ref_audio, "reference audio")
        if section.bpm is not None:
            inputs["bpm"] = section.bpm
    else:
        inputs["melody_midi"] = _existing(section.melody_midi, "melody MIDI")
        inputs["chord_midi"] = _existing(section.chord_midi, "chord MIDI")
        if section.drum_midi is not None:
            inputs["drum_midi"] = _existing(section.drum_midi, "drum MIDI")
    return inputs


def _output_path(config: Any, run_dir: Path) -> Path:
    selected = config.eval.audio_output or config.mulacover.output_audio or (run_dir / "generated.wav")
    path = Path(selected)
    if path.suffix.lower() != ".wav":
        path = path / "mulacover.wav"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _resolve_manifest_value(value: str, manifest_dir: Path) -> Path | None:
    value = value.strip()
    if not value:
        return None
    path = Path(value)
    return (path if path.is_absolute() else manifest_dir / path).resolve()


def _resolve_text(value: str, manifest_dir: Path) -> str:
    candidate = _resolve_manifest_value(value, manifest_dir)
    if candidate is not None and candidate.is_file():
        return candidate.read_text(encoding="utf-8")
    return value


def _read_training_rows(config: Any) -> list[MuLaCoverRow]:
    manifest = config.dataset.manifest_csv
    if manifest is None or not manifest.is_file():
        raise ConfigError(f"MuLaCover training manifest is missing: {manifest}")
    section = config.mulacover
    rows: list[MuLaCoverRow] = []
    with manifest.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        required = {section.lyrics_column, section.tags_column}
        required.add(section.audio_tokens_column if section.token_source == "exact" else section.audio_column)
        if section.conditioning_source == "midi":
            required.update((section.melody_midi_column, section.chord_midi_column))
        else:
            required.add(section.reference_audio_column)
        missing = sorted(required - fields)
        if missing:
            raise ConfigError(f"MuLaCover manifest is missing columns: {', '.join(missing)}")
        for index, raw in enumerate(reader, start=2):
            if (raw.get("split") or "train").strip() != "train":
                continue
            lyrics = str(raw.get(section.lyrics_column) or "").strip()
            tags = str(raw.get(section.tags_column) or "").strip()
            token_value = str(raw.get(section.audio_tokens_column) or "").strip()
            audio_path = _resolve_manifest_value(str(raw.get(section.audio_column) or ""), manifest.parent)
            melody = _resolve_manifest_value(str(raw.get(section.melody_midi_column) or ""), manifest.parent)
            chord = _resolve_manifest_value(str(raw.get(section.chord_midi_column) or ""), manifest.parent)
            drums = _resolve_manifest_value(str(raw.get(section.drum_midi_column) or ""), manifest.parent)
            reference = _resolve_manifest_value(str(raw.get(section.reference_audio_column) or ""), manifest.parent)
            if not lyrics or not tags:
                continue
            if section.token_source == "exact" and not token_value:
                continue
            if section.token_source == "heartcodec_encoder" and audio_path is None:
                continue
            if section.conditioning_source == "midi" and (melody is None or chord is None):
                continue
            if section.conditioning_source == "reference_audio" and reference is None:
                continue
            rows.append(
                MuLaCoverRow(
                    example_id=str(raw.get("id") or f"row-{index}"),
                    audio_path=audio_path,
                    token_value=token_value or None,
                    lyrics=_resolve_text(lyrics, manifest.parent),
                    tags=_resolve_text(tags, manifest.parent),
                    reference_audio=reference,
                    melody_midi=melody,
                    chord_midi=chord,
                    drum_midi=drums,
                )
            )
    if not rows:
        raise ConfigError("MuLaCover manifest contains no complete train rows")
    return rows


def _heartcodec_class(source_dir: Path):
    source_dir = source_dir.resolve()
    package_root = source_dir / "src"
    required = package_root / "heartlib" / "heartcodec" / "modeling_heartcodec.py"
    if not required.is_file():
        raise ConfigError(f"HeartCodec encoder source is incomplete: {required}")
    if (source_dir / ".git").exists():
        try:
            revision = subprocess.check_output(
                ["git", "-C", str(source_dir), "rev-parse", "HEAD"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError) as exc:
            raise ConfigError(f"Cannot verify HeartCodec source revision at {source_dir}") from exc
        if revision != HEARTCODEC_SOURCE_REVISION:
            raise ConfigError(
                f"HeartCodec source revision {revision or '<empty>'} is not the pinned "
                f"{HEARTCODEC_SOURCE_REVISION}"
            )
    existing = sys.modules.get("heartlib")
    if existing is not None:
        module_file = Path(getattr(existing, "__file__", "")).resolve()
        if not module_file.is_relative_to(package_root):
            raise ConfigError("A different heartlib checkout is already imported; restart the worker")
    entry = str(package_root)
    sys.path.insert(0, entry)
    try:
        module = importlib.import_module("heartlib.heartcodec.modeling_heartcodec")
    except (ImportError, OSError) as exc:
        raise ConfigError("Unable to import the configured HeartCodec encoder source") from exc
    finally:
        if entry in sys.path:
            sys.path.remove(entry)
    codec_class = module.HeartCodec
    if not hasattr(codec_class, "from_encoder_decoder_pretrained"):
        raise ConfigError("heartcodec_source_dir predates the official split encoder API")
    return codec_class


def _adapter_metadata(config: Any, matched: list[str]) -> dict[str, Any]:
    return {
        "format": "arrietty-mulacover-lora-v1",
        **native_lora.adapter_metadata(config),
        "backend": "mulacover",
        "model_variant": config.trainer.model_variant,
        "source_revision": SOURCE_REVISION,
        "rank": config.lora.rank,
        "alpha": config.lora.alpha,
        "dropout": config.lora.dropout,
        "bias": config.lora.bias,
        "target_modules": config.lora.target_modules or DEFAULT_TARGETS,
        "matched_modules": matched,
        "token_source": config.mulacover.token_source,
        "conditioning_source": config.mulacover.conditioning_source,
    }


def _inject_adapter(model: Any, config: Any, adapter_path: Path | None = None) -> list[str]:
    freeze_module(model)
    targets = config.lora.target_modules or DEFAULT_TARGETS
    matched = apply_lora_adapters(
        model,
        target_modules=targets,
        rank=config.lora.rank,
        alpha=config.lora.alpha,
        dropout=config.lora.dropout,
        bias_mode=config.lora.bias,
        **native_lora.adapter_options(config, load_lora_metadata(adapter_path) if adapter_path else None),
    )
    if not matched:
        raise ConfigError(f"No MuLaCover linear modules matched LoRA targets {targets}")
    if adapter_path is not None:
        metadata = load_lora_metadata(adapter_path)
        if metadata.get("backend") not in (None, "mulacover"):
            raise ConfigError("Selected adapter is not a MuLaCover adapter")
        if metadata.get("source_revision") not in (None, SOURCE_REVISION):
            raise ConfigError("MuLaCover adapter source revision does not match the pinned runtime")
        expected = {
            "rank": config.lora.rank,
            "alpha": config.lora.alpha,
            "dropout": config.lora.dropout,
            "bias": config.lora.bias,
            "target_modules": targets,
        }
        for key, value in expected.items():
            if key in metadata and metadata[key] != value:
                raise ConfigError(f"MuLaCover adapter {key} does not match the configured LoRA")
        load_lora_state(model, adapter_path)
    return matched


def generate_mulacover(
    config: Any,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    section = config.mulacover
    if section.source_dir is None or section.checkpoint_root is None:
        raise ConfigError("mulacover.source_dir and checkpoint_root are required")
    require_transcriptor = section.conditioning_mode == "reference_audio"
    validate_mulacover_assets(
        section.checkpoint_root,
        require_transcriptor=require_transcriptor,
        verify_checksums=section.verify_checksums,
    )
    pipeline_class = _pipeline_class(section.source_dir)

    import soundfile as sf
    import torch

    requested_devices = {
        "mulacover": section.model_device or config.trainer.device,
        "codec": section.codec_device or config.trainer.device,
        "qwen": section.qwen_device or config.trainer.device,
        "transcriptor": section.transcriptor_device or config.trainer.device,
    }
    try:
        devices = {name: torch.device(value) for name, value in requested_devices.items()}
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ConfigError(f"Invalid MuLaCover component device mapping: {requested_devices}") from exc
    cuda_devices = [value for value in devices.values() if value.type == "cuda"]
    if cuda_devices and not torch.cuda.is_available():
        raise ConfigError("MuLaCover requested CUDA but CUDA is unavailable")
    model_device = devices["mulacover"]
    if model_device.type != "cuda" or config.trainer.precision == "fp32":
        model_dtype = torch.float32
    elif config.trainer.precision == "bf16":
        model_dtype = torch.bfloat16
    elif config.trainer.precision == "fp16":
        model_dtype = torch.float16
    else:
        raise ConfigError(f"Unsupported MuLaCover precision: {config.trainer.precision}")

    torch.manual_seed(config.eval.seed)
    if cuda_devices:
        torch.cuda.manual_seed_all(config.eval.seed)
    dtypes = {
        "mulacover": model_dtype,
        "codec": torch.float32,
        "qwen": torch.float32,
        "transcriptor": torch.float32,
    }
    log_event(
        "info",
        "model",
        "Loading the official MuLaCover generation pipeline.",
        {
            "checkpoint_root": str(section.checkpoint_root),
            "conditioning_mode": section.conditioning_mode,
            "lazy_load": section.lazy_load,
            "precision": str(model_dtype),
            "devices": {name: str(value) for name, value in devices.items()},
        },
    )
    from arrietty.training.block_swap import (
        block_swap_requested, install_transformer_block_swap,
        remove_transformer_block_swap, resolve_block_swap_plan,
    )

    swap_requested = block_swap_requested(config) and model_device.type == "cuda"
    cpu_stage_swap = swap_requested and config.trainer.quantization_mode in {"none", "convrot8"}
    loading_devices = {**devices, "mulacover": torch.device("cpu")} if cpu_stage_swap else devices
    with _heartcodec_compat_context(pipeline_class):
        pipeline = pipeline_class.from_pretrained(
            str(section.checkpoint_root),
            device=loading_devices,
            dtype=dtypes,
            lazy_load=section.lazy_load,
        )
        model = None
        if config.eval.adapter_path is not None or music_ar.has_stack(config) or config.trainer.quantization_mode != "none" or swap_requested:
            model = pipeline.mulacover
        if config.eval.adapter_path is not None:
            _inject_adapter(model, config, config.eval.adapter_path)
            model.eval()
            log_event(
                "info", "adapter", "Loaded MuLaCover LoRA adapter.",
                {"path": str(config.eval.adapter_path)},
            )
        elif model is not None:
            # The upstream inference-only model still marks its weights trainable.
            # Frozen-only quantization must see them as frozen for base generation;
            # with an adapter, _inject_adapter freezes only the base and leaves
            # LoRA tensors in their original precision.
            freeze_module(model)
        if config.trainer.quantization_mode != "none":
            quantize_frozen_linears(
                model, config,
                device=torch.device("cpu") if cpu_stage_swap else model_device,
                log_event=log_event,
            )
        swap_installed = False
        if swap_requested:
            _separate_shared_rotary_caches(model)
            blocks = [*model.backbone.layers, *model.decoder.layers]
            plan = resolve_block_swap_plan(config, len(blocks))
            if cpu_stage_swap and plan.swapped_indices:
                _move_model_without_swapped_blocks(model, plan.swapped_indices, model_device)
            else:
                model.to(model_device)
            # Upstream creates KV-cache buffers on its first _forward call. The
            # swap controller must see them at installation, and the upstream
            # loader's temporary CPU device must be restored for generation.
            batch_size = 2 if section.cfg_scale > 1 else 1
            model.setup_caches(batch_size)
            pipeline._cache_batch_size = batch_size
            pipeline.devices["mulacover"] = model_device
            swap_installed = install_transformer_block_swap(
                model, blocks, config, device=model_device, log_event=log_event,
            ) is not None
        elif model is not None:
            _ensure_rotary_caches(model, device=model_device)
        output = _output_path(config, run_dir)
        try:
            with native_lora.inference_stack(model, config, "lm"):
                pipeline(
                    _generation_inputs(section),
                    save_path=str(output),
                    symbolic_save_dir=(str(section.symbolic_save_dir) if section.symbolic_save_dir else None),
                    max_audio_length_ms=section.max_audio_length_ms,
                    temperature=section.temperature,
                    topk=section.topk,
                    cfg_scale=section.cfg_scale,
                    disable_progress=True,
                )
        finally:
            if swap_installed:
                remove_transformer_block_swap(model)
    if not output.is_file() or output.stat().st_size <= 44:
        raise ConfigError(f"MuLaCover did not write a valid WAV artifact: {output}")
    # Upstream postprocess writes a float WAV (sf.write without subtype); transcode in place to PCM16.
    audio, rate = sf.read(str(output), dtype="float32")
    sf.write(str(output), audio, rate, subtype="PCM_16")
    update_metrics(1, 1, {"output_bytes": float(output.stat().st_size)})
    log_event(
        "info",
        "sample",
        "MuLaCover audio generated.",
        {"path": str(output), "seed": config.eval.seed},
    )


def train_mulacover_lora(
    config: Any,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    """Train an Arrietty LoRA with the public generator's exact factorisation."""

    import torch
    import torchaudio
    from arrietty.transformers_compat import get_scheduler

    section = config.mulacover
    if section.source_dir is None or section.checkpoint_root is None:
        raise ConfigError("mulacover.source_dir and checkpoint_root are required")
    rows = _read_training_rows(config)
    reviews = music_ar.records(config)
    if reviews:
        rows = music_ar.from_manifest(reviews, rows, lambda row: row.audio_path)
    require_transcriptor = section.conditioning_source == "reference_audio"
    validate_mulacover_assets(
        section.checkpoint_root,
        require_transcriptor=require_transcriptor,
        verify_checksums=section.verify_checksums,
    )
    device = torch.device(section.model_device or config.trainer.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ConfigError("MuLaCover training requested CUDA but CUDA is unavailable")
    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }.get(config.trainer.precision)
    if dtype is None:
        raise ConfigError(f"Unsupported MuLaCover precision: {config.trainer.precision}")
    pipeline_class = _pipeline_class(section.source_dir)
    from arrietty.training.block_swap import (
        block_swap_requested, install_transformer_block_swap, resolve_block_swap_plan,
    )

    swap_requested = block_swap_requested(config) and device.type == "cuda"
    # CPU staging lets the swap controller place only the resident blocks on CUDA.
    cpu_stage_swap = swap_requested and config.trainer.quantization_mode in {"none", "convrot8"}
    devices = {
        "mulacover": torch.device("cpu") if cpu_stage_swap else device,
        "codec": torch.device(section.codec_device or config.trainer.device),
        "qwen": torch.device(section.qwen_device or config.trainer.device),
        "transcriptor": torch.device(section.transcriptor_device or config.trainer.device),
    }
    pipeline = pipeline_class.from_pretrained(
        str(section.checkpoint_root),
        device=devices,
        dtype={"mulacover": dtype, "codec": torch.float32, "qwen": torch.float32, "transcriptor": torch.float32},
        lazy_load=True,
    )
    model = pipeline.mulacover
    matched = _inject_adapter(model, config, config.trainer.resume_from)
    quantize_frozen_linears(
        model, config, device=torch.device("cpu") if cpu_stage_swap else device, log_event=log_event,
    )
    _ensure_rotary_caches(model)
    if swap_requested:
        _separate_shared_rotary_caches(model)
        blocks = [*model.backbone.layers, *model.decoder.layers]
        plan = resolve_block_swap_plan(config, len(blocks))
        if cpu_stage_swap and plan.swapped_indices:
            _move_model_without_swapped_blocks(model, plan.swapped_indices, device)
        else:
            model.to(device)
        install_transformer_block_swap(model, blocks, config, device=device, log_event=log_event)
    else:
        model.to(device)
    model.train()

    codec = None
    if section.token_source == "heartcodec_encoder":
        if section.heartcodec_source_dir is None or section.heartcodec_encoder_dir is None:
            raise ConfigError("HeartCodec encoder mode requires source and encoder directories")
        encoder_dir = section.heartcodec_encoder_dir
        if not (encoder_dir / "encoder.safetensors").is_file() or not (encoder_dir / "encoder_config.json").is_file():
            raise ConfigError(f"HeartCodec encoder checkpoint is incomplete: {encoder_dir}")
        codec_class = _heartcodec_class(section.heartcodec_source_dir)
        codec = codec_class.from_encoder_decoder_pretrained(
            str(section.checkpoint_root / "HeartCodec-oss"),
            str(encoder_dir),
            dtype=torch.float32,
            local_files_only=True,
        ).to(section.codec_device or config.trainer.device).eval()
        for parameter in codec.parameters():
            parameter.requires_grad = False

    cached: list[tuple[MuLaCoverRow, torch.Tensor, dict[str, torch.Tensor]]] = []
    manifest_dir = config.dataset.manifest_csv.resolve().parent
    max_frames = section.max_training_frames
    for index, row in enumerate(rows, start=1):
        if section.token_source == "exact":
            codes = load_heartcodec_tokens(
                row.token_value or "", manifest_dir=manifest_dir,
                codebooks=int(model.config.audio_num_codebooks),
            )
        else:
            if row.audio_path is None or not row.audio_path.is_file():
                raise ConfigError(f"MuLaCover target audio is missing: {row.audio_path}")
            waveform, sample_rate = torchaudio.load(row.audio_path)
            with torch.inference_mode():
                codes = codec.tokenize(waveform, sample_rate, batch_size=1).transpose(0, 1)
        codes = codes[:max_frames].long().contiguous()
        source: dict[str, Any] = {"lyrics": row.lyrics, "tags": row.tags}
        if section.conditioning_source == "midi":
            source.update(
                melody_midi=str(row.melody_midi),
                chord_midi=str(row.chord_midi),
                drum_midi=(str(row.drum_midi) if row.drum_midi else None),
            )
        else:
            source["ref_audio"] = str(row.reference_audio)
        prepared = pipeline.preprocess(
            source, cfg_scale=1.0,
            max_audio_length_ms=max(section.max_training_frames * 80, 80),
        )
        prepared = {
            key: value[0].detach().cpu() if value.ndim > 0 and value.shape[0] == 1 else value.detach().cpu()
            for key, value in prepared.items()
        }
        cached.append((row, codes, prepared))
        log_event("info", "cache", f"Prepared MuLaCover example {index}/{len(rows)}.", {"id": row.example_id, "frames": len(codes)})
    codec = None
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    params = list(iter_trainable_parameters(model))
    optimizer = native_lora.configured_optimizer(model, config)
    preferences = music_ar.Preferences(config, model)
    average = music_ar.Average(model, config, optimizer, config.trainer.resume_from, preferences=preferences)
    cached = music_ar.grouped(reviews, cached)
    accumulation = max(int(config.trainer.gradient_accumulation), 1)
    updates_per_epoch = max(math.ceil(len(cached) / accumulation), 1)
    total_updates = max(updates_per_epoch * config.trainer.epochs, 1)
    scheduler_name = "cosine_with_restarts" if config.trainer.scheduler_type == "cosine_restarts" else config.trainer.scheduler_type
    scheduler = get_scheduler(
        scheduler_name, optimizer=optimizer,
        num_warmup_steps=config.trainer.warmup_steps,
        num_training_steps=total_updates,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16 and device.type == "cuda")
    metadata = _adapter_metadata(config, matched)
    log_event("info", "model", "Initialized MuLaCover LoRA training.", {"examples": len(cached), "matched_modules": matched})
    optimizer.zero_grad(set_to_none=True)
    torch.manual_seed(config.eval.seed)
    global_step = 0
    for epoch in range(config.trainer.epochs):
        epoch_loss = 0.0
        order = torch.randperm(len(cached)).tolist()
        for sample_index, cached_index in enumerate(order):
            def predict(entry):
                _row, codes, prepared = entry
                kwargs = {
                    "prompt_tokens": prepared["tokens"],
                    "prompt_mask": prepared["tokens_mask"],
                    "codes": codes,
                    "pianoroll": prepared["pianoroll"],
                    "drum_pianoroll": prepared["drum_pianoroll"],
                    "chord": prepared["chord"],
                    "context_mask": prepared["context_mask"],
                    "qwen_embedding": prepared["qwen_embedding"],
                    "qwen_index": int(prepared["qwen_indices"].item()),
                    "muq_embedding": prepared["muq_embedding"],
                    "muq_index": int(prepared["muq_indices"].item()),
                    "checkpoint": bool(config.trainer.gradient_checkpointing),
                }
                autocast = (
                    torch.autocast(device.type, dtype=dtype)
                    if device.type == "cuda" and dtype != torch.float32
                    else nullcontext()
                )
                with autocast:
                    return teacher_forcing_loss(model, **kwargs, **({"tokens": True} if reviews else {}))

            loss = preferences.example(cached[cached_index], predict)
            epoch_loss += float(loss.detach())
            group_start = (sample_index // accumulation) * accumulation
            group_size = min(group_start + accumulation, len(cached)) - group_start
            scaler.scale(loss / group_size).backward()
            boundary = (sample_index + 1) % accumulation == 0 or sample_index + 1 == len(cached)
            if boundary:
                if config.trainer.max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, config.trainer.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                update_metrics(global_step, total_updates, {"loss": float(loss.detach()), "lr": float(scheduler.get_last_lr()[0])})
        mean_loss = epoch_loss / len(cached)
        log_event("info", "epoch", f"Completed MuLaCover epoch {epoch + 1}/{config.trainer.epochs}.", {"loss": mean_loss, "step": global_step})
        if config.trainer.save_every and (epoch + 1) % config.trainer.save_every == 0:
            checkpoint = save_lora_checkpoint(run_dir=run_dir, model=model, step=global_step, metadata={**metadata, "epoch": epoch + 1, "step": global_step})
            average.checkpoint(checkpoint)
    average.checkpoint(run_dir / "final_adapter", final=True)
    final_dir = save_final_lora_adapter(run_dir=run_dir, model=model, metadata={**metadata, "epochs": config.trainer.epochs, "step": global_step})
    from arrietty.training.block_swap import remove_transformer_block_swap

    remove_transformer_block_swap(model)
    log_event("info", "complete", "MuLaCover LoRA training complete.", {"final_adapter": str(final_dir)})
