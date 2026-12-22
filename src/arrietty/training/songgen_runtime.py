"""Shared SongGen source, checkpoint, preprocessing, and model helpers."""

from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import importlib
from pathlib import Path
from typing import Any, Callable, Iterator

from arrietty.checkpoint_catalog import SONGGEN_XCODEC_FILE
from arrietty.checkpoints import expected_variant_dir
from arrietty.config import ConfigError, RunConfig
from arrietty.file_hashing import sha256_stream
from arrietty.runtime_entry import runtime_entry_path

LogFn = Callable[[str, str, str, dict[str, Any] | None], None]


def import_songgen() -> Any:
    """Import upstream SongGen on unified Transformers, tolerating native XCodec registration."""
    from transformers import AutoConfig, AutoModel, DynamicCache, EncoderDecoderCache, GenerationMixin
    from transformers.generation.logits_process import LogitsProcessorList

    if not hasattr(EncoderDecoderCache, "from_legacy_cache"):
        def from_legacy_cache(cls: Any, cache: Any) -> Any:
            return cls(DynamicCache(), DynamicCache()) if cache is None else cls(cache)
        EncoderDecoderCache.from_legacy_cache = classmethod(from_legacy_cache)

    config_register = AutoConfig.register
    model_register = AutoModel.register

    def register_config(model_type: str, config: Any, exist_ok: bool = False) -> None:
        config_register(model_type, config, exist_ok=True)

    def register_model(config: Any, model: Any, exist_ok: bool = False) -> None:
        model_register(config, model, exist_ok=True)

    AutoConfig.register = register_config
    AutoModel.register = register_model
    try:
        module = importlib.import_module("songgen")
    finally:
        AutoConfig.register = config_register
        AutoModel.register = model_register
    lyrics_encoder = importlib.import_module("songgen.lyrics_utils.lyrics_encoder")
    if not hasattr(lyrics_encoder, "ckpt"):
        import torch.utils.checkpoint as checkpoint
        lyrics_encoder.ckpt = checkpoint
    config_class = module.SongGenConfig
    config_class.has_no_defaults_at_init = True
    config_class.tie_encoder_decoder = False
    implementation = config_class._attn_implementation
    if not getattr(config_class, "_arrietty_unified_attn", False):
        def set_implementation(instance: Any, value: str | None) -> None:
            instance._attn_implementation_internal = value
            decoder = getattr(instance, "decoder", None)
            if decoder is not None:
                decoder._attn_implementation = value
        config_class._attn_implementation = property(implementation.fget, set_implementation)
        config_class._arrietty_unified_attn = True
    for name in ("SongGenMixedForConditionalGeneration", "SongGenDualTrackForConditionalGeneration"):
        model_class = getattr(module, name)
        for method_name in dir(GenerationMixin):
            if method_name.startswith("__") or hasattr(model_class, method_name):
                continue
            setattr(model_class, method_name, getattr(GenerationMixin, method_name))
        if isinstance(GenerationMixin.__dict__.get("_expand_inputs_for_generation"), staticmethod):
            model_class._expand_inputs_for_generation = staticmethod(GenerationMixin._expand_inputs_for_generation)
        else:
            model_class._expand_inputs_for_generation = GenerationMixin._expand_inputs_for_generation
        if not hasattr(model_class, "_get_logits_warper"):
            model_class._get_logits_warper = lambda *_args, **_kwargs: LogitsProcessorList()
        if not getattr(model_class, "_arrietty_unified_sample", False):
            def sample(instance: Any, input_ids: Any, logits_processor: Any, stopping_criteria: Any,
                       generation_config: Any, synced_gpus: bool = False, streamer: Any = None,
                       logits_warper: Any = None, **kwargs: Any) -> Any:
                if logits_warper:
                    logits_processor.extend(logits_warper)
                return GenerationMixin._sample(
                    instance, input_ids, logits_processor, stopping_criteria, generation_config,
                    synced_gpus=synced_gpus, streamer=streamer, logits_warper=logits_warper, **kwargs,
                )
            model_class._sample = sample
            model_class._arrietty_unified_sample = True
        if getattr(model_class, "_arrietty_unified_tie", False):
            continue
        original_tie = model_class.tie_weights
        def tie_weights(instance: Any, *_args: Any, _tie: Any = original_tie, **_kwargs: Any) -> Any:
            return _tie(instance)
        model_class.tie_weights = tie_weights
        model_class._arrietty_unified_tie = True
    return module


def prepare_songgen_source(config: RunConfig) -> tuple[Path, Path]:
    vendor = config.trainer.vendor_repo
    checkpoints = config.trainer.checkpoints_dir
    if vendor is None or not (vendor / "songgen" / "__init__.py").is_file():
        raise ConfigError("SongGen source is missing; fetch the pinned songgen-source vendor asset")
    if checkpoints is None:
        raise ConfigError("SongGen requires trainer.checkpoints_dir")
    checkpoint = expected_variant_dir(checkpoints, config.trainer.model_variant, backend="songgen")
    if not (checkpoint / "config.json").is_file():
        raise ConfigError(f"SongGen checkpoint is incomplete: {checkpoint}")
    source_codec = checkpoints / "xcodec" / SONGGEN_XCODEC_FILE
    target_codec = vendor / "songgen" / "xcodec_wrapper" / "xcodec_infer" / "ckpts" / "general_more" / SONGGEN_XCODEC_FILE
    if not source_codec.is_file():
        raise ConfigError(f"SongGen XCodec checkpoint is missing: {source_codec}")
    target_codec.parent.mkdir(parents=True, exist_ok=True)
    if not target_codec.is_file() or target_codec.stat().st_size != source_codec.stat().st_size:
        shutil.copy2(source_codec, target_codec)
    vendor_text = str(vendor)
    if vendor_text not in sys.path:
        sys.path.insert(0, vendor_text)
    return vendor, checkpoint


def ensure_peft_distributed_probe() -> None:
    """peft reads ``torch.distributed.tensor.DTensor`` without importing the submodule."""
    import torch

    if torch.distributed.is_available():
        import torch.distributed.tensor  # noqa: F401


def load_songgen_model(config: RunConfig, *, adapter: Path | None = None):
    vendor, checkpoint = prepare_songgen_source(config)
    songgen = import_songgen()

    model_class = songgen.SongGenDualTrackForConditionalGeneration if config.trainer.model_variant == "interleaving_A_V" else songgen.SongGenMixedForConditionalGeneration
    model = _load_without_nested_codec(model_class, checkpoint)
    assert config.trainer.checkpoints_dir is not None
    model.audio_encoder = _load_xcodec(songgen, config.trainer.checkpoints_dir)
    _restore_nested_weights(model, checkpoint)
    if adapter is not None:
        ensure_peft_distributed_probe()
        from peft import PeftModel
        adapted = PeftModel.from_pretrained(model.decoder, adapter)
        # SongGen generation reaches into ``decoder.model.decoder`` directly;
        # keep its expected public shape after PEFT has injected LoRA modules.
        model.decoder = adapted.get_base_model()
    return model, checkpoint, vendor


def build_songgen_text_inputs(songgen: Any, checkpoint: Path, device: Any, *, text: str, lyrics: str) -> dict[str, Any]:
    """Build text-only inference inputs without loading unused Demucs/XCodec copies."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side="right")
    lyrics_ids = [261, *songgen.VoiceBpeTokenizer().encode(lyrics.strip().replace("\n", "."), lang="en"), 0]
    lyrics_inputs = tokenizer.pad([{"input_ids": lyrics_ids}], return_tensors="pt", padding="longest").to(device)
    text_inputs = tokenizer(text, return_tensors="pt", padding="longest").to(device)
    return {
        **text_inputs,
        "prompt_input_ids": lyrics_inputs.input_ids,
        "prompt_attention_mask": lyrics_inputs.attention_mask,
    }


def _restore_nested_weights(model: Any, checkpoint: Path) -> None:
    """Restore frozen MERT/XCodec tensors deferred during unified HF loading."""
    from safetensors import safe_open

    prefixes = ("mert_model.", "audio_encoder.")
    for shard in checkpoint.glob("*.safetensors"):
        with safe_open(shard, framework="pt", device="cpu") as handle:
            state = {key: handle.get_tensor(key) for key in handle.keys() if key.startswith(prefixes)}
        if state:
            model.load_state_dict(state, strict=False)


def _load_without_nested_codec(model_class: Any, checkpoint: Path) -> Any:
    """Avoid a nested HF load while Transformers initializes the outer model on meta."""
    import torch

    modeling = importlib.import_module("songgen.modeling_songgen_mixed")
    codec_class = modeling.XCodecModel

    class DeferredCodec(torch.nn.Module):
        def __init__(self, *_args: Any, **_kwargs: Any) -> None:
            super().__init__()

    modeling.XCodecModel = DeferredCodec
    try:
        model = model_class.from_pretrained(
            checkpoint, attn_implementation="sdpa", torch_dtype="auto", low_cpu_mem_usage=False,
            mert_model=DeferredCodec(),
        )
    finally:
        modeling.XCodecModel = codec_class
    text_encoder = model.text_encoder
    embedded = getattr(getattr(text_encoder, "encoder", None), "embed_tokens", None)
    shared = getattr(text_encoder, "shared", None)
    if embedded is not None and shared is not None and getattr(embedded.weight, "is_meta", False):
        embedded.weight = shared.weight
    # Transformers 5 may instantiate this derived sinusoidal cache on the meta
    # device. It is not checkpoint state and SongGen rebuilds it on first use.
    lyrics_position = getattr(getattr(model.lyrics_encoder, "embed", None), "pos_enc", None)
    if lyrics_position is not None and getattr(getattr(lyrics_position, "pe", None), "is_meta", False):
        lyrics_position.pe = None
    from transformers import AutoModel, GenerationConfig
    model.generation_config = GenerationConfig.from_pretrained(checkpoint)
    if not hasattr(model.decoder, "generation_config"):
        model.decoder.generation_config = model.generation_config
    mert = checkpoint.parent / "MERT-v1-330M"
    if not mert.is_dir():
        raise ConfigError(f"SongGen requires the pinned local MERT snapshot at {mert}")
    expected_code = {
        "configuration_MERT.py": "ae0ec2bab8f59c724ba9878a7c20b67210189536ea62d34a56775968e9decb03",
        "modeling_MERT.py": "6c3ee73cef6f0c30ef494f88d96f891fa6925ffe663fa391b512f4b57abecc6c",
    }
    for name, expected in expected_code.items():
        path = mert / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ConfigError(f"SongGen MERT code is missing or differs from the pinned snapshot: {path}")
    mert_config = json.loads((mert / "config.json").read_text(encoding="utf-8"))
    allowed_modules = {Path(name).stem for name in expected_code}
    values = mert_config.get("auto_map", {}).values()
    targets = [item for value in values for item in (value if isinstance(value, list) else [value]) if item]
    if any(str(target).split(".", 1)[0] not in allowed_modules for target in targets):
        raise ConfigError("SongGen MERT config references code outside the reviewed allowlist")
    model.mert_model = AutoModel.from_pretrained(
        str(mert), trust_remote_code=True, local_files_only=True,
    )
    return model


def _load_xcodec(songgen: Any, checkpoints: Path) -> Any:
    semantic_module = importlib.import_module("models.soundstream_semantic")
    original_auto = semantic_module.AutoModel
    hubert = checkpoints / "hubert_base_general_audio"

    class LocalAutoModel:
        @classmethod
        def from_pretrained(cls, path: str, *args: Any, **kwargs: Any) -> Any:
            resolved = hubert if path == "ZhenYe234/hubert_base_general_audio" and hubert.is_dir() else path
            return original_auto.from_pretrained(resolved, *args, **kwargs)

    semantic_module.AutoModel = LocalAutoModel
    try:
        return songgen.XCodecModel()
    finally:
        semantic_module.AutoModel = original_auto


def _songgen_manifest_rows(config: RunConfig, manifest: Path) -> Iterator[tuple[int, dict[str, str]]]:
    with manifest.open("r", encoding="utf-8-sig", newline="") as source:
        for index, row in enumerate(csv.DictReader(source)):
            if not row.get("audio_path") or not row.get(config.songgen.caption_column) or not row.get(config.songgen.lyrics_column):
                continue
            yield index, row


def _songgen_audio_path(manifest: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (manifest.parent / path).resolve()


def _cache_key(config: RunConfig) -> str:
    manifest = config.dataset.manifest_csv
    assert manifest is not None
    digest = hashlib.sha256()
    digest.update(b"songgen-preprocess-v3\0")
    digest.update(manifest.read_bytes())
    digest.update(f"\0{config.trainer.model_variant}\0{config.dataset.max_duration}".encode())
    columns = (
        config.songgen.caption_column, config.songgen.lyrics_column,
        config.songgen.vocal_audio_column, config.songgen.accompaniment_audio_column,
    )
    digest.update(("\0" + "\0".join(columns)).encode())
    signatures: dict[Path, str] = {}
    for _index, row in _songgen_manifest_rows(config, manifest):
        audio = row["audio_path"]
        references = [("audio", audio), ("vocal", row.get(config.songgen.vocal_audio_column) or audio)]
        if config.trainer.model_variant == "interleaving_A_V":
            accompaniment = row.get(config.songgen.accompaniment_audio_column)
            if not accompaniment:
                raise ConfigError("SongGen dual-track rows require an accompaniment audio path")
            references.append(("accompaniment", accompaniment))
        for role, value in references:
            try:
                source_path = _songgen_audio_path(manifest, value).resolve()
                if source_path not in signatures:
                    with source_path.open("rb") as source:
                        signatures[source_path] = sha256_stream(source)
            except OSError as exc:
                raise ConfigError(f"SongGen {role} audio source is missing or unreadable: {value}") from exc
            identity = (role, str(source_path), signatures[source_path])
            digest.update(b"\0" + json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()[:16]


def _require_nonempty_songgen_cache(processed: Path) -> None:
    from datasets import load_from_disk

    try:
        prepared = load_from_disk(str(processed))
        rows = len(prepared["train"])
    except (KeyError, OSError, ValueError) as exc:
        raise ConfigError(f"SongGen prepared dataset is invalid: {processed}") from exc
    if rows == 0:
        raise ConfigError(
            "SongGen preprocessing produced an empty train split; check audio duration, caption, and lyrics fields"
        )


def _duration_contract(max_seconds: float) -> dict[str, float]:
    return {
        "max_duration_in_seconds": max_seconds + 0.001,
        "min_duration_in_seconds": 0.0,
        "arrietty_max_duration_in_seconds": max_seconds,
    }


def _validate_dual_track_manifest(config: RunConfig, manifest: Path) -> None:
    if config.trainer.model_variant != "interleaving_A_V":
        return
    required = (config.songgen.vocal_audio_column, config.songgen.accompaniment_audio_column)
    with manifest.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        missing_columns = [column for column in required if column not in (reader.fieldnames or ())]
        if missing_columns:
            raise ConfigError(
                "SongGen dual-track manifests require explicit vocal and accompaniment columns; missing: "
                + ", ".join(missing_columns)
            )
        for index, row in enumerate(reader):
            audio = row.get("audio_path", "")
            if not audio or not row.get(config.songgen.caption_column) or not row.get(config.songgen.lyrics_column):
                continue
            missing_stems = [column for column in required if not str(row.get(column) or "").strip()]
            if missing_stems:
                raise ConfigError(
                    f"SongGen dual-track manifest row {index + 2} requires explicit stem paths; missing: "
                    + ", ".join(missing_stems)
                )
            for column in required:
                stem = Path(str(row[column]).strip())
                resolved = stem if stem.is_absolute() else manifest.parent / stem
                if not resolved.is_file():
                    raise ConfigError(
                        f"SongGen dual-track manifest row {index + 2} {column} does not exist: {resolved}"
                    )


def materialize_preprocessed_dataset(config: RunConfig, *, log_event: LogFn) -> Path:
    manifest = config.dataset.manifest_csv
    if manifest is None or not manifest.is_file():
        raise ConfigError("SongGen requires an existing dataset.manifest_csv")
    _validate_dual_track_manifest(config, manifest)
    vendor, checkpoint = prepare_songgen_source(config)
    cache_root = config.trainer.precompute_cache_dir / "songgen" / _cache_key(config)
    processed = cache_root / "dataset"
    if processed.is_dir() and config.trainer.precompute_reuse and not config.trainer.precompute_rebuild:
        _require_nonempty_songgen_cache(processed)
        log_event("info", "cache", "Reusing SongGen XCodec/text cache.", {"path": str(processed)})
        return processed
    cache_root.mkdir(parents=True, exist_ok=True)
    jsonl = cache_root / "manifest.jsonl"
    with jsonl.open("w", encoding="utf-8") as target:
        for index, row in _songgen_manifest_rows(config, manifest):
            audio = row["audio_path"]
            def absolute(value: str) -> str:
                return str(_songgen_audio_path(manifest, value))
            payload = {
                "id": row.get("id") or f"sample-{index:06d}", "audio_abspath": absolute(audio),
                "caption": row[config.songgen.caption_column], "lyrics": row[config.songgen.lyrics_column],
                "vocal_abspath": absolute(row.get(config.songgen.vocal_audio_column) or audio),
                "vocal_energy": float(row.get("vocal_energy") or 3000.0),
            }
            for column, output in ((config.songgen.vocal_audio_column, "vocal_abspath"), (config.songgen.accompaniment_audio_column, "acc_abspath")):
                if row.get(column):
                    payload[output] = absolute(row[column])
                    payload[output.replace("_abspath", "_energy")] = float(row.get(output.replace("_abspath", "_energy")) or 3000.0)
            target.write(json.dumps(payload, ensure_ascii=False) + "\n")
    if jsonl.stat().st_size == 0:
        raise ConfigError("SongGen manifest has no rows containing audio_path, caption, and lyrics")
    preprocess_config = {
        "model_name_or_path": str(checkpoint), "save_to_disk": str(processed),
        "temporary_save_to_disk": str(cache_root / "audio_tokens"), "output_dir": str(cache_root / "preprocess-output"),
        "feature_extractor_name": "xcodec", "description_tokenizer_name": str(checkpoint), "prompt_tokenizer_name": str(checkpoint),
        "loading_method": "json", "train_dataset_name": str(jsonl), "train_dataset_config_name": "default", "train_split_name": "train",
        "eval_dataset_name": str(jsonl), "eval_dataset_config_name": "default", "eval_split_name": "train", "max_eval_samples": 1,
        "target_audio_column_name": "audio_abspath", "description_column_name": "caption", "prompt_column_name": "lyrics",
        "id_column_name": "id",
        "ref_audio_column_name": ["vocal_abspath"],
        "do_train": True, "do_eval": True,
        # Upstream filters strict inequalities. The entrypoint clips/reports at the requested cap;
        # a small exclusive-bound margin preserves samples exactly at that cap.
        **_duration_contract(config.dataset.max_duration),
        "preprocessing_num_workers": max(1, config.trainer.num_workers),
        "audio_encoder_per_device_batch_size": 1, "dtype": config.trainer.precision, "dataloader_num_workers": 0,
        "attn_implementation": "sdpa", "preprocessing_only": True, "report_to": [],
    }
    if config.trainer.model_variant == "interleaving_A_V":
        preprocess_config["ref_audio_column_name"] = ["vocal_abspath", "acc_abspath"]
    config_path = cache_root / "preprocess.json"
    config_path.write_text(json.dumps(preprocess_config, indent=2), encoding="utf-8")
    log_event("info", "cache", "Materializing SongGen XCodec/text cache.", {"path": str(processed)})
    result = subprocess.run(
        [sys.executable, str(runtime_entry_path()), "songgen-preprocess", str(vendor), str(config_path)],
        cwd=vendor, check=False, capture_output=True, text=True,
    )
    if result.returncode != 0 or not processed.is_dir():
        tail = ((result.stdout or "") + "\n" + (result.stderr or "")).strip()[-2000:]
        if tail:
            log_event("error", "cache", "SongGen preprocessing subprocess output.", {"tail": tail})
        raise ConfigError(f"SongGen preprocessing failed with exit code {result.returncode}: {tail[-800:]}" if tail else f"SongGen preprocessing failed with exit code {result.returncode}")
    _require_nonempty_songgen_cache(processed)
    return processed
