"""
Two-Pass CLI Preprocessing for ACE-Step Training V2.

Converts raw audio files into ``.pt`` tensor files compatible with
``PreprocessedDataModule``.  Uses upstream sub-functions directly and
loads models **sequentially** to minimise peak VRAM:

    Pass 1 (Light ~3 GB):  VAE + Text Encoder  -> intermediate ``.tmp.pt``
    Pass 2 (Heavy ~6 GB):  DIT encoder          -> final ``.pt``

Input modes:
    * With ``--dataset-json``: rich per-sample metadata (lyrics, genre, BPM, …)
    * Without JSON: scan directory, default to ``[Instrumental]``, filename caption
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch

# Split-out helpers
from acestep.training_v2.preprocess_discovery import (
    discover_audio_files as _discover_audio_files,
    load_dataset_metadata as _load_dataset_metadata,
    load_sample_metadata as _load_sample_metadata,
    select_genre_indices as _select_genre_indices,
)
from acestep.training_v2.preprocess_prompt import (
    build_simple_prompt as _build_simple_prompt,
)
from acestep.training_v2.preprocess_vae import (
    TARGET_SR as _TARGET_SR,
    tiled_vae_encode as _tiled_vae_encode,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def preprocess_audio_files(
    audio_dir: Optional[str],
    output_dir: str,
    checkpoint_dir: str,
    variant: str = "turbo",
    max_duration: float = 240.0,
    dataset_json: Optional[str] = None,
    device: str = "auto",
    precision: str = "auto",
    progress_callback: Optional[Callable] = None,
    cancel_check: Optional[Callable] = None,
    vae_sampling_seed: Optional[int] = None,
    vae_chunk_size: Optional[int] = None,
    vae_overlap: int = 96000,
    vae_tile_observer: Optional[Callable] = None,
    boundary_observer: Optional[Any] = None,
    asset_observer: Optional[Any] = None,
    cache_session: Optional[Any] = None,
) -> Dict[str, Any]:
    """Preprocess audio files into .pt tensor format (two-pass pipeline).

    Audio files are discovered from one of two sources:

    * **Dataset JSON** (preferred): each entry's ``audio_path`` or
      ``filename`` field locates the audio file directly.
    * **Audio directory** (fallback): scanned **recursively** for
      supported audio formats when no JSON is provided.

    The resulting tensors are adapter-agnostic: they work for both LoRA
    and LoKR training (the adapter type only affects weight injection,
    not the data pipeline).

    Args:
        audio_dir: Directory containing audio files (scanned recursively).
            May be ``None`` when *dataset_json* provides audio paths.
        output_dir: Directory for output .pt files.
        checkpoint_dir: Path to ACE-Step model checkpoints.
        variant: Model variant (turbo, base, sft).
        max_duration: Maximum audio duration in seconds.
        dataset_json: Optional JSON file with per-sample metadata and
            audio paths.
        device: Target device (``"auto"`` to auto-detect).
        precision: Target precision (``"auto"`` to auto-detect).
        progress_callback: ``(current, total, message) -> None``.
        cancel_check: ``() -> bool`` -- return True to cancel.

    Returns:
        Dict with keys: ``processed``, ``failed``, ``total``, ``output_dir``.
    """
    from acestep.training_v2.gpu_utils import detect_gpu

    # Arrietty modification: opt-in sampling controls. Legacy calls remain unchanged.
    if vae_sampling_seed is not None and type(vae_sampling_seed) is not int:
        raise ValueError("vae_sampling_seed must be an integer")
    if type(vae_overlap) is not int or vae_overlap < 0:
        raise ValueError("vae_overlap must be a nonnegative integer")
    if vae_chunk_size is not None and (
        type(vae_chunk_size) is not int or vae_chunk_size <= 2 * vae_overlap
    ):
        raise ValueError("vae_chunk_size must be greater than twice vae_overlap")

    if cache_session is not None:
        cache_session.require_hooks(boundary_observer, asset_observer)

    gpu = detect_gpu(device, precision)
    dev = gpu.device
    prec = gpu.precision

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # -- Discover audio files -----------------------------------------------
    if cache_session is not None:
        cache_session.before_discovery(audio_dir, dataset_json, out_path)
    audio_files = _discover_audio_files(audio_dir, dataset_json)
    if not audio_files:
        logger.warning("[Side-Step] No audio files found")
        return {"processed": 0, "failed": 0, "total": 0, "output_dir": str(out_path)}

    total = len(audio_files)
    logger.info("[Side-Step] Found %d audio files to preprocess", total)

    # -- Load metadata -------------------------------------------------------
    sample_meta = _load_sample_metadata(dataset_json, audio_files)
    ds_meta = _load_dataset_metadata(dataset_json)

    # Apply dataset-level custom_tag as fallback for samples without one
    ds_tag = ds_meta.get("custom_tag", "")
    if ds_tag:
        for sm in sample_meta.values():
            if not sm.get("custom_tag"):
                sm["custom_tag"] = ds_tag

    if cache_session is not None:
        ds_meta = cache_session.discovered(audio_files, sample_meta, ds_meta)

    # -- Pass 1: VAE + Text Encoder -----------------------------------------
    intermediates, pass1_failed = _pass1_light(
        audio_files=audio_files,
        sample_meta=sample_meta,
        ds_meta=ds_meta,
        out_path=out_path,
        checkpoint_dir=checkpoint_dir,
        variant=variant,
        device=dev,
        precision=prec,
        max_duration=max_duration,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
        vae_sampling_seed=vae_sampling_seed,
        vae_chunk_size=vae_chunk_size,
        vae_overlap=vae_overlap,
        vae_tile_observer=vae_tile_observer,
        boundary_observer=boundary_observer,
        asset_observer=asset_observer,
        cache_session=cache_session,
    )

    # -- Pass 2: DIT Encoder ------------------------------------------------
    processed, pass2_failed = _pass2_heavy(
        intermediates=intermediates,
        out_path=out_path,
        checkpoint_dir=checkpoint_dir,
        variant=variant,
        device=dev,
        precision=prec,
        progress_callback=progress_callback,
        cancel_check=cancel_check,
        asset_observer=asset_observer,
        cache_session=cache_session,
    )

    failed = pass1_failed + pass2_failed
    if vae_sampling_seed is not None and (
        failed or len(intermediates) != total or processed != total
    ):
        raise RuntimeError(
            f"Incomplete seeded preprocessing: {processed}/{total} final outputs, "
            f"{failed} failures; existing and partial files were retained"
        )
    result = {
        "processed": processed,
        "failed": failed,
        "total": total,
        "output_dir": str(out_path),
    }
    logger.info(
        "[Side-Step] Preprocessing complete: %d/%d processed, %d failed",
        processed,
        total,
        failed,
    )
    return result


# ---------------------------------------------------------------------------
# Pass 1 -- Light models (VAE + Text Encoder)
# ---------------------------------------------------------------------------


def _pass1_light(
    audio_files: List[Path],
    sample_meta: Dict[str, Dict[str, Any]],
    ds_meta: Dict[str, Any],
    out_path: Path,
    checkpoint_dir: str,
    variant: str,
    device: str,
    precision: str,
    max_duration: float,
    progress_callback: Optional[Callable],
    cancel_check: Optional[Callable],
    vae_sampling_seed: Optional[int] = None,
    vae_chunk_size: Optional[int] = None,
    vae_overlap: int = 96000,
    vae_tile_observer: Optional[Callable] = None,
    boundary_observer: Optional[Any] = None,
    asset_observer: Optional[Any] = None,
    cache_session: Optional[Any] = None,
) -> tuple[List[Path], int]:
    """Load audio, VAE-encode, text-encode, save intermediates.

    Args:
        ds_meta: Dataset-level metadata (``tag_position``, ``genre_ratio``,
            ``custom_tag``) from the JSON's top-level ``metadata`` block.

    Returns ``(list_of_intermediate_paths, fail_count)``.
    """
    from acestep.training_v2.model_loader import (
        load_vae,
        load_text_encoder,
        load_silence_latent,
        unload_models,
        _resolve_dtype,
    )
    from acestep.training.dataset_builder_modules.preprocess_audio import (
        load_audio_stereo,
    )
    from acestep.training.dataset_builder_modules.preprocess_text import encode_text
    from acestep.training.dataset_builder_modules.preprocess_lyrics import encode_lyrics

    dtype = _resolve_dtype(precision)

    logger.info("[Side-Step] Pass 1/2: Loading VAE + Text Encoder ...")
    asset_options = {} if asset_observer is None else {"asset_observer": asset_observer}
    vae = load_vae(checkpoint_dir, device, precision, **asset_options)
    tokenizer, text_enc = load_text_encoder(checkpoint_dir, device, precision, **asset_options)
    silence_latent = load_silence_latent(
        checkpoint_dir, device, precision, variant=variant, **asset_options
    )

    intermediates: List[Path] = []
    failed = 0
    total = len(audio_files)

    # Dataset-level prompt settings from ACE-Step's metadata block
    tag_position = ds_meta.get("tag_position", "prepend")
    genre_ratio = ds_meta.get("genre_ratio", 0)
    genre_indices = _select_genre_indices(total, genre_ratio)
    if genre_indices:
        logger.info(
            "[Side-Step] genre_ratio=%d%% -- %d/%d samples will use genre as prompt",
            genre_ratio,
            len(genre_indices),
            total,
        )
    if tag_position != "prepend":
        logger.info("[Side-Step] tag_position=%s (from dataset metadata)", tag_position)

    try:
        for i, af in enumerate(audio_files):
            if cancel_check and cancel_check():
                logger.info("[Side-Step] Cancelled at %d/%d", i, total)
                break

            if progress_callback:
                progress_callback(i, total, f"[Pass 1] {af.name}")

            # Legacy calls retain their resumable stem-based layout.
            if cache_session is None:
                final_pt = out_path / f"{af.stem}.pt"
                if final_pt.exists():
                    logger.info("[Side-Step] Skipping (final exists): %s", af.name)
                    continue

            try:
                if cache_session is not None:
                    cache_session.before_sample(i, af)
                # 1. Load audio (stereo, 48 kHz)
                if boundary_observer is None:
                    audio, _sr = load_audio_stereo(str(af), _TARGET_SR, max_duration)
                else:
                    boundary_observer.before_audio(i, af)
                    audio, _sr = load_audio_stereo(
                        str(af), _TARGET_SR, max_duration,
                        observer=lambda event: boundary_observer.audio_transform(i, event),
                    )
                    boundary_observer.after_audio(i, af)
                audio = audio.unsqueeze(0).to(device=device, dtype=vae.dtype)
                audio_guard = None
                if boundary_observer is not None:
                    audio, audio_guard = boundary_observer.bind_audio(i, audio)

                # Arrietty modification: an opt-in local generator leaves the
                # process-global Torch RNG untouched. The tile callback records
                # the helper's selected values, not an inferred VRAM policy.
                generator = None
                sample_seed = None
                rng_state_sha256 = None
                vae_device = next(vae.parameters()).device
                if vae_sampling_seed is not None:
                    seed_material = f"{vae_sampling_seed}\0{i}\0{af.resolve()}".encode("utf-8")
                    sample_seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big")
                    generator = torch.Generator(device=vae_device).manual_seed(sample_seed)
                    rng_state_sha256 = hashlib.sha256(bytes(generator.get_state().tolist())).hexdigest()

                def observe_tile(tile):
                    event = {
                        'audio_path': str(af),
                        'sample_index': i,
                        'seed': sample_seed,
                        'rng_state_sha256': rng_state_sha256,
                        'rng_device': str(generator.device) if generator is not None else None,
                        'audio_device': str(audio.device),
                        'audio_dtype': str(audio.dtype),
                        'vae_device': str(vae_device),
                        'vae_dtype': str(vae.dtype),
                        'output_dtype': str(dtype),
                        **tile,
                    }
                    if cache_session is not None:
                        boundary_observer.observe_tile(i, event)
                        if vae_tile_observer is not None:
                            vae_tile_observer(dict(event))
                    else:
                        if vae_tile_observer is not None:
                            vae_tile_observer(event)
                        if boundary_observer is not None:
                            boundary_observer.observe_tile(i, event)

                # 2. VAE encode (tiled for long audio)
                extra_observers = {}
                if boundary_observer is not None:
                    extra_observers = {
                        'boundary_observer': lambda chunk, start, end: boundary_observer.bind_vae_input(
                            i, chunk, start, end
                        ),
                        'sampling_observer': lambda phase, gen, posterior: boundary_observer.sample_event(
                            i, phase, gen, posterior
                        ),
                    }
                try:
                    if audio_guard is not None:
                        audio_guard.assert_unchanged()
                    with torch.no_grad():
                        target_latents = _tiled_vae_encode(
                            vae, audio, dtype, chunk_size=vae_chunk_size, overlap=vae_overlap,
                            generator=generator,
                            tile_observer=(observe_tile if vae_tile_observer is not None
                                           or boundary_observer is not None else None),
                            **extra_observers,
                        )
                finally:
                    try:
                        if audio_guard is not None:
                            audio_guard.assert_unchanged()
                    finally:
                        if boundary_observer is not None:
                            boundary_observer.finish_audio(i)

                # Free raw audio immediately -- no longer needed after VAE encode
                del audio

                latent_length = target_latents.shape[1]
                attention_mask = torch.ones(
                    1, latent_length, device=device, dtype=dtype
                )

                # 3. Text encode
                sm = (sample_meta.get(af.name, {}) if cache_session is None
                      else cache_session.sample_metadata(i, af))
                caption = sm.get("caption", af.stem)
                lyrics = sm.get("lyrics", "[Instrumental]")

                # Build text prompt using dataset-level tag_position and genre_ratio
                use_genre = i in genre_indices
                text_prompt = _build_simple_prompt(
                    sm, tag_position=tag_position, use_genre=use_genre
                )

                with torch.no_grad():
                    if boundary_observer is None:
                        text_hs, text_mask = encode_text(
                            text_enc, tokenizer, text_prompt, device, dtype
                        )
                        lyric_hs, lyric_mask = encode_lyrics(
                            text_enc, tokenizer, lyrics, device, dtype
                        )
                    else:
                        def observe_tokens(kind, prompt, kwargs, ids, mask):
                            return boundary_observer.bind_tokens(i, kind, prompt, kwargs, ids, mask)

                        text_hs, text_mask = encode_text(
                            text_enc, tokenizer, text_prompt, device, dtype,
                            token_observer=observe_tokens,
                        )
                        lyric_hs, lyric_mask = encode_lyrics(
                            text_enc, tokenizer, lyrics, device, dtype,
                            token_observer=observe_tokens,
                        )

                # 4. Save intermediate
                tmp_path = (out_path / f"{af.stem}.tmp.pt" if cache_session is None
                            else cache_session.intermediate_path(i))
                torch.save(
                    {
                        "target_latents": target_latents.squeeze(0).cpu(),
                        "attention_mask": attention_mask.squeeze(0).cpu(),
                        "text_hidden_states": text_hs.cpu(),
                        "text_attention_mask": text_mask.cpu(),
                        "lyric_hidden_states": lyric_hs.cpu(),
                        "lyric_attention_mask": lyric_mask.cpu(),
                        "silence_latent": silence_latent.cpu(),
                        "latent_length": latent_length,
                        "metadata": {
                            "audio_path": str(af),
                            "filename": af.name,
                            "caption": caption,
                            "lyrics": lyrics,
                            "duration": sm.get("duration", 0),
                            "bpm": sm.get("bpm"),
                            "keyscale": sm.get("keyscale", ""),
                            "timesignature": sm.get("timesignature", ""),
                            "genre": sm.get("genre", ""),
                            "is_instrumental": sm.get("is_instrumental", True),
                            "custom_tag": sm.get("custom_tag", ""),
                            "prompt_override": sm.get("prompt_override"),
                        },
                    },
                    tmp_path,
                )
                if cache_session is not None:
                    cache_session.intermediate_written(i, tmp_path)

                # Free GPU tensors from this iteration before the next one
                del target_latents, attention_mask, text_hs, text_mask
                del lyric_hs, lyric_mask
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                intermediates.append(tmp_path)
                logger.info("[Side-Step] Pass 1 OK: %s", af.name)

            except Exception as exc:
                failed += 1
                logger.error("[Side-Step] Pass 1 FAIL %s: %s", af.name, exc)

    finally:
        logger.info("[Side-Step] Unloading VAE + Text Encoder ...")
        unload_models(vae, text_enc, tokenizer, silence_latent)

    if progress_callback:
        progress_callback(total, total, "[Pass 1] Done")

    return intermediates, failed


# ---------------------------------------------------------------------------
# Pass 2 -- Heavy model (DIT encoder)
# ---------------------------------------------------------------------------


def _pass2_heavy(
    intermediates: List[Path],
    out_path: Path,
    checkpoint_dir: str,
    variant: str,
    device: str,
    precision: str,
    progress_callback: Optional[Callable],
    cancel_check: Optional[Callable],
    asset_observer: Optional[Any] = None,
    cache_session: Optional[Any] = None,
) -> tuple[int, int]:
    """Run DIT encoder on intermediates and write final .pt files.

    Returns ``(processed_count, fail_count)``.
    """
    if not intermediates:
        return 0, 0

    from acestep.training_v2.model_loader import (
        load_decoder_for_training,
        unload_models,
        _resolve_dtype,
    )
    from acestep.training.dataset_builder_modules.preprocess_encoder import run_encoder
    from acestep.training.dataset_builder_modules.preprocess_context import (
        build_context_latents,
    )

    dtype = _resolve_dtype(precision)

    logger.info("[Side-Step] Pass 2/2: Loading DIT model (variant=%s) ...", variant)
    asset_options = {} if asset_observer is None else {"asset_observer": asset_observer}
    model = load_decoder_for_training(checkpoint_dir, variant, device, precision, **asset_options)

    processed = 0
    failed = 0
    total = len(intermediates)

    try:
        for i, tmp_path in enumerate(intermediates):
            if cancel_check and cancel_check():
                logger.info("[Side-Step] Cancelled at %d/%d", i, total)
                break

            if progress_callback:
                progress_callback(i, total, f"[Pass 2] {tmp_path.stem}")

            try:
                if cache_session is not None:
                    cache_session.before_intermediate(tmp_path)
                data = torch.load(str(tmp_path), weights_only=True)
                if cache_session is not None:
                    cache_session.after_intermediate(tmp_path)

                # Move tensors directly to model device/dtype (single .to()
                # avoids creating throwaway intermediate GPU copies).
                model_device = next(model.parameters()).device
                model_dtype = next(model.parameters()).dtype

                text_hs = data["text_hidden_states"].to(model_device, dtype=model_dtype)
                text_mask = data["text_attention_mask"].to(
                    model_device, dtype=model_dtype
                )
                lyric_hs = data["lyric_hidden_states"].to(
                    model_device, dtype=model_dtype
                )
                lyric_mask = data["lyric_attention_mask"].to(
                    model_device, dtype=model_dtype
                )
                silence_latent = data["silence_latent"].to(
                    model_device, dtype=model_dtype
                )
                latent_length = data["latent_length"]

                # DIT encoder pass (adapter-agnostic: same tensors for
                # LoRA and LoKR -- only the adapter injection differs).
                encoder_guard = None
                if cache_session is not None:
                    encoder_guard = cache_session.encoder_guard(
                        text_hs, text_mask, lyric_hs, lyric_mask, silence_latent,
                        data["target_latents"], data["attention_mask"],
                    )
                try:
                    encoder_hs, encoder_mask = run_encoder(
                        model,
                        text_hidden_states=text_hs,
                        text_attention_mask=text_mask,
                        lyric_hidden_states=lyric_hs,
                        lyric_attention_mask=lyric_mask,
                        device=str(model_device),
                        dtype=model_dtype,
                    )
                except BaseException as exc:
                    if encoder_guard is not None:
                        encoder_guard.check(exc)
                    raise
                if encoder_guard is not None:
                    encoder_guard.check()

                # Free encoder inputs immediately after use
                del text_hs, text_mask, lyric_hs, lyric_mask

                # Build context latents (silence-based, standard text2music)
                if silence_latent.dim() == 2:
                    silence_latent = silence_latent.unsqueeze(0)

                try:
                    context_latents = build_context_latents(
                        silence_latent,
                        latent_length,
                        str(model_device),
                        model_dtype,
                    )
                except BaseException as exc:
                    if encoder_guard is not None:
                        encoder_guard.check(exc)
                    raise
                if encoder_guard is not None:
                    encoder_guard.check()
                del silence_latent

                # Opt-in outputs use only the generation's planned safe path.
                final_path = (out_path / tmp_path.name.replace(".tmp.pt", ".pt")
                              if cache_session is None else cache_session.final_path(tmp_path))
                meta = data["metadata"]
                torch.save(
                    {
                        "target_latents": data["target_latents"],
                        "attention_mask": data["attention_mask"],
                        "encoder_hidden_states": encoder_hs.squeeze(0).cpu(),
                        "encoder_attention_mask": encoder_mask.squeeze(0).cpu(),
                        "context_latents": context_latents.squeeze(0).cpu(),
                        "metadata": meta,
                    },
                    final_path,
                )
                if cache_session is not None:
                    cache_session.final_written(
                        tmp_path, final_path, str(model_device), str(model_dtype),
                        str(data["target_latents"].dtype), str(context_latents.dtype),
                        str(encoder_hs.dtype),
                    )

                # Free all GPU tensors and the loaded data dict before next iter
                del encoder_hs, encoder_mask, context_latents, data
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

                # Opt-in intermediates are retained outside the generation.
                if cache_session is None:
                    tmp_path.unlink(missing_ok=True)

                processed += 1
                logger.info("[Side-Step] Pass 2 OK: %s", tmp_path.stem)

            except Exception as exc:
                failed += 1
                logger.error("[Side-Step] Pass 2 FAIL %s: %s", tmp_path.stem, exc)

    finally:
        logger.info("[Side-Step] Unloading DIT model ...")
        unload_models(model)

    if progress_callback:
        progress_callback(total, total, "[Pass 2] Done")

    return processed, failed
