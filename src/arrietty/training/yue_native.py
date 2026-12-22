"""Native YuE (stage-1) LoRA trainer — no Megatron.

YuE's stage-1 model is a standard Hugging Face LLaMA `AutoModelForCausalLM` over a joint
text + dual-track xcodec token vocabulary. Training is plain teacher-forcing on the same
interleaved sequence the official Megatron preprocess builds
(`finetune/core/preprocess_data_conditional_xcodec_segment.py::encode_token_level_interleave`,
CoT mode). For ICL-CoT, a mixed-audio reference is inserted after the header:

    header  = tokenize(f"{instruction}\n[Genre] {genres}\n{lyrics}")
    reference = tokenize('[start_of_reference]') + [soa] + sep_ids + mixture_ids
                + [eoa] + tokenize('[end_of_reference]')
    segment = tokenize('[start_of_segment]') + tokenize(line_content)
              + [soa] + sep_ids + interleave(vocals_ids, instrumental_ids) + [eoa]
              + tokenize('[end_of_segment]')
    doc     = header + (reference in ICL mode) + sum(segments) + [eod]

where `*_ids = CodecManipulator("xcodec", 0, 1).npy2ids(xcodec_codes)` and
`interleave = rearrange([vocals, instrumental], 'b n -> (n b)')`.

So no Megatron / MMAP preprocess is required for LoRA — we encode each clip on the fly
(Demucs split -> xcodec encode each stem) and run a PEFT LoRA causal-LM loop. This mirrors
the other native arrietty backends (songgeneration, diffrhythm2).
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torchaudio
from peft import LoraConfig, get_peft_model

from arrietty.training import music_ar
from arrietty.checkpoints import expected_variant_dir
from arrietty.config import ConfigError, RunConfig
from arrietty.configs.music import validate_yue_reference
from arrietty.training.model_optimization import optimize_loaded_model
from arrietty.training.precompute_store import PrecomputeStore, source_signature
from arrietty.training.lr_schedule import build_lr_scheduler


LogFn = Callable[[str, str, str, dict[str, Any] | None], None]
MetricFn = Callable[[int, int, dict[str, Any]], None]

_XCODEC_SR = 16000
_DEFAULT_INSTRUCTION = "Generate music from the given lyrics segment by segment."


@dataclass(slots=True)
class YueRow:
    example_id: str
    audio_path: Path
    lyrics: str
    genres: str


def _yue_inference_paths(vendor_repo: Path) -> list[str]:
    inf = vendor_repo / "inference"
    return [
        str(inf),
        str(inf / "xcodec_mini_infer"),
        str(inf / "xcodec_mini_infer" / "descriptaudiocodec"),
    ]


def _ensure_paths(paths: list[str]) -> None:
    for p in reversed(paths):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)


def _load_xcodec(vendor_repo: Path, device: str) -> Any:
    """Load the xcodec codec model exactly as inference/infer.py does."""
    from omegaconf import OmegaConf
    from models.soundstream_hubert_new import SoundStream  # noqa: F401 - used via eval(generator.name)

    ckpt_root = vendor_repo / "inference" / "xcodec_mini_infer" / "final_ckpt"
    model_config = OmegaConf.load(str(ckpt_root / "config.yaml"))
    # generator.name (e.g. "SoundStream") references a class importable from xcodec_mini_infer.
    codec_model = eval(model_config.generator.name)(**model_config.generator.config).to(device)  # noqa: S307
    # The upstream checkpoint stores the training config as pickled omegaconf
    # objects, so torch>=2.6 weights_only=True needs them explicitly allowlisted.
    import collections
    import typing
    from omegaconf import DictConfig, ListConfig
    from omegaconf.base import ContainerMetadata, Metadata
    from omegaconf.nodes import AnyNode

    safe = [
        ListConfig,
        DictConfig,
        ContainerMetadata,
        Metadata,
        AnyNode,
        typing.Any,
        list,
        dict,
        set,
        tuple,
        int,
        collections.OrderedDict,
        collections.defaultdict,
    ]
    with torch.serialization.safe_globals(safe):
        state = torch.load(str(ckpt_root / "ckpt_00360000.pth"), map_location="cpu", weights_only=True)
    codec_model.load_state_dict(state["codec_model"])
    return codec_model.eval().to(device)


def _demucs_root(checkpoints_dir: Path) -> Path:
    checkpoint_root = Path(checkpoints_dir)
    runtime_candidates = (
        checkpoint_root / "songgeneration_runtime",
        checkpoint_root / "songgeneration" / "songgeneration_runtime",
        checkpoint_root.parent / "songgeneration" / "songgeneration_runtime",
    )
    runtime_bundle = next(
        (candidate for candidate in runtime_candidates if (candidate / "third_party" / "demucs" / "ckpt" / "htdemucs.pth").is_file()),
        runtime_candidates[0],
    )
    demucs_root = runtime_bundle / "third_party" / "demucs"
    if not (demucs_root / "ckpt" / "htdemucs.pth").is_file():
        raise ConfigError(
            f"Demucs weights not found at {demucs_root}/ckpt/htdemucs.pth. The YuE native "
            "trainer reuses the SongGeneration runtime bundle's Demucs; download it first "
            "(checkpoints.py provisions songgeneration_runtime)."
        )
    return demucs_root


def _build_demucs(checkpoints_dir: Path, device: str, vendor_repo: Path | None = None) -> Any:
    """Build the htdemucs source separator from the SongGeneration runtime bundle."""
    demucs_root = _demucs_root(checkpoints_dir)
    runtime_bundle = demucs_root.parent.parent
    # `third_party.demucs...` Python source lives in vendor/SongGeneration while
    # weights live in songgeneration_runtime; add both roots to sys.path.
    candidates = [runtime_bundle]
    for extra_sg in (
        (vendor_repo.parent / "SongGeneration") if vendor_repo is not None else None,
        Path.cwd() / "vendor" / "SongGeneration",
        Path(__file__).resolve().parents[3] / "vendor" / "SongGeneration",
    ):
        if extra_sg is not None and (extra_sg / "third_party" / "demucs").is_dir():
            candidates.insert(0, extra_sg)
    try:
        from arrietty.assets.vendor import bundled_auxiliary_source

        sg_src = bundled_auxiliary_source("SongGeneration")
        if sg_src is not None and (sg_src / "third_party" / "demucs").is_dir():
            candidates.insert(0, sg_src)
    except Exception:
        pass
    for root in candidates:
        root_str = str(root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
    from third_party.demucs.models.pretrained import get_model_from_yaml

    model = get_model_from_yaml(str(demucs_root / "ckpt" / "htdemucs.yaml"), str(demucs_root / "ckpt" / "htdemucs.pth"))
    model.to(device).eval()
    return model


def _separate_vocal_inst(demucs: Any, mixed_16k_mono: torch.Tensor, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (vocals, instrumental) mono 16 kHz waveforms via Demucs.

    Demucs operates at 44.1 kHz stereo; resample in/out. instrumental = sum of non-vocal stems."""
    from third_party.demucs.models.apply import apply_model

    dm_sr = int(demucs.samplerate)
    wav = mixed_16k_mono
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    wav = torchaudio.functional.resample(wav, _XCODEC_SR, dm_sr)
    if wav.shape[0] == 1:
        wav = wav.repeat(2, 1)  # demucs expects stereo
    ref = wav.mean(0)
    wav = (wav - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        stems = apply_model(demucs, wav[None].to(device), shifts=1, split=True, overlap=0.25, progress=False, device=device)[0]
    stems = stems * ref.std() + ref.mean()
    sources = list(demucs.sources)
    vocal_idx = sources.index("vocal") if "vocal" in sources else sources.index("vocals")
    vocals = stems[vocal_idx]  # [2, T] @ dm_sr
    instrumental = sum(stems[i] for i in range(len(sources)) if i != vocal_idx)  # [2, T]
    # back to mono 16 kHz
    vocals = torchaudio.functional.resample(vocals.mean(0, keepdim=True), dm_sr, _XCODEC_SR)
    instrumental = torchaudio.functional.resample(instrumental.mean(0, keepdim=True), dm_sr, _XCODEC_SR)
    return vocals, instrumental


def _encode_ids(codec_model: Any, codectool: Any, mono_16k: torch.Tensor, device: str) -> np.ndarray:
    """Encode a mono 16 kHz waveform to xcodec token ids (mirrors infer.py::encode_audio)."""
    audio = mono_16k
    if audio.dim() == 2:
        audio = audio.unsqueeze(0)  # [1, 1, T]
    with torch.no_grad():
        raw = codec_model.encode(audio.to(device), target_bw=0.5)
    raw = raw.transpose(0, 1).cpu().numpy().astype(np.int16)  # [B, n_q, T]
    return np.array(codectool.npy2ids(raw[0]))  # offsetted ids for codebook 0


def _read_rows(config: RunConfig) -> list[YueRow]:
    import csv

    if config.dataset.manifest_csv is None:
        raise ConfigError("dataset.manifest_csv is required for YuE.")
    manifest_path = config.dataset.manifest_csv.resolve()
    genres_default = "instrumental electronic breakbeat"
    rows: list[YueRow] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if (row.get("split") or "train").strip() != "train":
                continue
            example_id = (row.get("id") or "").strip()
            audio_rel = (row.get("audio_path") or "").strip()
            if not example_id or not audio_rel:
                continue
            audio_path = (manifest_path.parent / audio_rel).resolve()
            lyrics = str(row.get("lyrics") or "").strip() or "[instrumental]"
            genres = str(row.get("genres") or row.get("tags") or "").strip() or genres_default
            rows.append(YueRow(example_id=example_id, audio_path=audio_path, lyrics=lyrics, genres=genres))
    if not rows:
        raise ConfigError("YuE manifest has no train rows.")
    return rows


def _reference_excerpt(wav: Any, prompt_seconds: int, audio_path: Path) -> Any:
    samples = min(_XCODEC_SR * prompt_seconds, wav.shape[-1] // 2)
    if samples < _XCODEC_SR // 50:
        raise ConfigError(f"YuE ICL source is too short for reference and target audio: {audio_path}")
    return wav[..., -samples:]


def _code_files(root: Path) -> list[Path]:
    if not root.is_dir():
        raise ConfigError(f"YuE ICL cache source directory does not exist: {root}")
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink() and path.is_dir():
            raise ConfigError(f"YuE ICL cache cannot fingerprint a symlinked source directory: {path}")
        if path.is_file() and path.suffix == ".py":
            files.append(path)
    if not files:
        raise ConfigError(f"YuE ICL cache source directory contains no Python files: {root}")
    return files


def _icl_cache_assets(vendor_repo: Path, checkpoints_dir: Path, mmtokenizer: Any, codectool: Any) -> dict[str, Any]:
    """Fingerprint the assets and source used to create cached ICL documents once per run."""
    inference = vendor_repo / "inference"
    codec_root = inference / "xcodec_mini_infer"
    semantic_root = codec_root / "semantic_ckpts" / "hf_1_325000"
    if not semantic_root.is_dir():
        raise ConfigError(f"YuE ICL semantic model directory does not exist: {semantic_root}")
    semantic_files: list[Path] = []
    for path in sorted(semantic_root.rglob("*")):
        if path.is_symlink() and path.is_dir():
            raise ConfigError(f"YuE ICL cache cannot fingerprint a symlinked semantic-model directory: {path}")
        if path.is_file():
            semantic_files.append(path)
    if not semantic_files:
        raise ConfigError(f"YuE ICL semantic model directory is empty: {semantic_root}")
    demucs_root = _demucs_root(checkpoints_dir)
    tokenizer_source = inference / "mmtokenizer.py"
    codec_source = inference / "codecmanipulator.py"
    for obj, expected in ((mmtokenizer, tokenizer_source), (codectool, codec_source)):
        module = sys.modules.get(type(obj).__module__)
        actual = getattr(module, "__file__", None)
        if not actual or Path(actual).resolve() != expected.resolve():
            raise ConfigError(f"YuE ICL cache cannot fingerprint the active tokenizer/codec source: {expected}")
    codec_packages = ("models", "modules", "quantization", "RepCodec", "descriptaudiocodec")
    for name, module in list(sys.modules.items()):
        root = None
        if name == "third_party.demucs" or name.startswith("third_party.demucs."):
            root = demucs_root
        elif any(name == package or name.startswith(package + ".") for package in codec_packages):
            root = codec_root
        if root is not None:
            locations = []
            actual = getattr(module, "__file__", None)
            if actual:
                locations.append(actual)
            locations.extend(getattr(module, "__path__", ()))
            if not locations or any(not Path(location).resolve().is_relative_to(root.resolve()) for location in locations):
                raise ConfigError(f"YuE ICL cache found a conflicting loaded module: {name}")
    paths = [
        Path(__file__), Path(__file__).with_name("precompute_store.py"),
        tokenizer_source, codec_source, inference / "mm_tokenizer_v0.2_hf" / "tokenizer.model",
        codec_root / "final_ckpt" / "config.yaml", codec_root / "final_ckpt" / "ckpt_00360000.pth",
        demucs_root / "ckpt" / "htdemucs.yaml", demucs_root / "ckpt" / "htdemucs.pth",
        *_code_files(codec_root), *_code_files(demucs_root), *semantic_files,
    ]
    parent_init = demucs_root.parent / "__init__.py"
    if parent_init.is_file():
        paths.append(parent_init)
    versions: dict[str, str] = {}
    for name in ("torch", "torchaudio", "numpy", "einops", "transformers", "sentencepiece", "omegaconf", "PyYAML", "julius", "openunmix"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    unique = sorted({path.absolute() for path in paths}, key=lambda path: str(path))
    files = [{"input_path": str(path), **source_signature(path)} for path in unique]
    return {"schema": "yue-icl-asset-content-v1", "files": files, "versions": versions}


def _cache_identity(row: YueRow, config: RunConfig, instruction: str, max_seq: int,
                    icl_assets: dict[str, Any] | None = None) -> dict[str, Any]:
    identity = {
        "audio": source_signature(row.audio_path), "lyrics": row.lyrics,
        "genres": row.genres, "instruction": instruction,
        "max_duration": config.dataset.max_duration, "max_sequence_length": max_seq,
    }
    if config.yue.preprocess_mode == "icl_cot":
        if (config.trainer.precompute_vae_latents or config.trainer.precompute_conditioning_embeddings) and icl_assets is None:
            raise ConfigError("YuE ICL reusable cache requires encoder, separator, tokenizer, and preprocessing identities")
        identity.update({
            "preprocess_mode": "icl_cot", "audio_prompt_len": config.yue.audio_prompt_len,
            "reference_strategy": "mixed-audio-tail-half-max-v1", "document_schema": "closed-paired-v2",
        })
        if icl_assets is not None:
            identity["assets"] = icl_assets
    return identity


def _build_doc_ids(
    *,
    mmtokenizer: Any,
    codectool: Any,
    vocals_ids: np.ndarray,
    instrumental_ids: np.ndarray,
    lyrics: str,
    genres: str,
    instruction: str,
    reference_ids: np.ndarray | None = None,
    max_sequence_length: int | None = None,
) -> list[int]:
    """Build a CoT or mixed-reference ICL-CoT sequence for one clip."""
    from einops import rearrange

    n = min(len(vocals_ids), len(instrumental_ids))
    interleaved = list(rearrange([vocals_ids[:n], instrumental_ids[:n]], "b t -> (t b)"))
    head = f"{instruction}\n[Genre] {genres}\n{lyrics}"
    head_ids = mmtokenizer.tokenize(head)
    if reference_ids is not None:
        if len(reference_ids) == 0:
            raise ConfigError("YuE ICL reference produced no codec tokens")
        reference_start = mmtokenizer.tokenize("[start_of_reference]")
        reference_end = mmtokenizer.tokenize("[end_of_reference]")
        if not reference_start or not reference_end:
            raise ConfigError("YuE tokenizer is missing reference markers")
        head_ids += (
            reference_start
            + [mmtokenizer.soa]
            + codectool.sep_ids
            + list(reference_ids)
            + [mmtokenizer.eoa]
            + reference_end
        )
    segment_start = mmtokenizer.tokenize("[start_of_segment]")
    segment_prefix = (
        segment_start
        + mmtokenizer.tokenize(lyrics)
        + [mmtokenizer.soa]
        + codectool.sep_ids
    )
    if reference_ids is not None:
        segment_end = mmtokenizer.tokenize("[end_of_segment]")
        if not segment_start or not segment_end:
            raise ConfigError("YuE tokenizer is missing segment markers")
        closing = [mmtokenizer.eoa] + segment_end + [mmtokenizer.eod]
        available = 0 if max_sequence_length is None else max_sequence_length - len(head_ids) - len(segment_prefix) - len(closing)
        paired_tokens = 2 * min(n, max(0, available) // 2)
        if paired_tokens < 2:
            raise ConfigError("YuE ICL sequence has no room for vocal and instrumental target codec tokens and closing markers; increase yue.sequence_length or shorten yue.audio_prompt_len")
        return head_ids + segment_prefix + interleaved[:paired_tokens] + closing
    segment_ids = (
        segment_prefix + interleaved
        + [mmtokenizer.eoa]
        + mmtokenizer.tokenize("[end_of_segment]")
    )
    return head_ids + segment_ids + [mmtokenizer.eod]


def train_yue_lora(
    config: RunConfig,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    """Entry point. Preserve the upstream inference working directory for remaining
    vendor-relative resources; xcodec's semantic model resolves from its module root."""
    vendor_repo = config.trainer.vendor_repo
    if vendor_repo is None:
        raise ConfigError("trainer.vendor_repo is required for YuE.")
    icl = config.yue.preprocess_mode == "icl_cot"
    if config.trainer.model_variant.endswith("_icl") and not icl:
        raise ConfigError("YuE ICL variants require yue.preprocess_mode=icl_cot")
    if icl and config.yue.audio_prompt_modes != ["mixture"]:
        raise ConfigError("YuE native ICL training supports yue.audio_prompt_modes=[mixture]")
    if icl and config.yue.audio_prompt_len <= 0:
        raise ConfigError("yue.audio_prompt_len must be positive")
    if icl and config.trainer.sample_every_n_epochs > 0:
        validate_yue_reference(config.yue)
        from arrietty.training.yue_infer import _validate_audio_prompt

        try:
            _validate_audio_prompt(config.yue.audio_prompt_path, config.yue.prompt_start_time, config.yue.prompt_end_time)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ConfigError(f"YuE ICL preview reference is invalid: {exc}") from exc
    orig_cwd = os.getcwd()
    os.chdir(str(Path(vendor_repo) / "inference"))
    try:
        _train_yue_lora_impl(config, run_dir=run_dir, log_event=log_event, update_metrics=update_metrics)
    finally:
        os.chdir(orig_cwd)


def _train_yue_lora_impl(
    config: RunConfig,
    *,
    run_dir: Path,
    log_event: LogFn,
    update_metrics: MetricFn,
) -> None:
    vendor_repo = config.trainer.vendor_repo
    if vendor_repo is None:
        raise ConfigError("trainer.vendor_repo is required for YuE.")
    icl = config.yue.preprocess_mode == "icl_cot"
    variant_dir = expected_variant_dir(config.trainer.checkpoints_dir, config.trainer.model_variant, backend="yue")
    if not (variant_dir / "config.json").is_file():
        raise ConfigError(f"YuE stage-1 checkpoint incomplete: {variant_dir}")

    device = config.trainer.device
    _ensure_paths(_yue_inference_paths(vendor_repo))

    from transformers import AutoModelForCausalLM
    from mmtokenizer import _MMSentencePieceTokenizer
    from codecmanipulator import CodecManipulator

    tokenizer_model = vendor_repo / "inference" / "mm_tokenizer_v0.2_hf" / "tokenizer.model"
    mmtokenizer = _MMSentencePieceTokenizer(str(tokenizer_model))
    codectool = CodecManipulator("xcodec", 0, 1)
    reviews = music_ar.records(config)
    rows = music_ar.candidates(reviews, lambda path, rec, key: YueRow(
        key, path, rec.lyrics, rec.prompt
    )) if reviews else _read_rows(config)
    instruction = str(getattr(config.yue, "instruction", _DEFAULT_INSTRUCTION) or _DEFAULT_INSTRUCTION)
    max_seq = int(getattr(config.yue, "sequence_length", 8192) or 8192)

    # Demucs + XCodec results are content-addressed when Precompute Cache is enabled.
    store = PrecomputeStore(config, "yue")
    icl_assets = _icl_cache_assets(vendor_repo, config.trainer.checkpoints_dir, mmtokenizer, codectool) if icl and store.enabled else None
    codec_model: Any | None = None
    demucs: Any | None = None
    docs: list[tuple[str, list[int]]] = []
    for row in rows:
        def build_doc() -> dict[str, Any]:
            nonlocal codec_model, demucs
            if codec_model is None:
                codec_model = _load_xcodec(vendor_repo, device)
            if demucs is None:
                demucs = _build_demucs(config.trainer.checkpoints_dir, device, vendor_repo=vendor_repo)
            wav, sr = torchaudio.load(str(row.audio_path))
            wav = torch.mean(wav, dim=0, keepdim=True)
            if sr != _XCODEC_SR:
                wav = torchaudio.functional.resample(wav, sr, _XCODEC_SR)
            max_frames = int(_XCODEC_SR * config.dataset.max_duration)
            wav = wav[..., :max_frames]
            reference_ids = None
            if icl:
                reference = _reference_excerpt(wav, config.yue.audio_prompt_len, row.audio_path)
                reference_ids = _encode_ids(codec_model, codectool, reference, device)
            vocals, instrumental = _separate_vocal_inst(demucs, wav, device)
            vocals_ids = _encode_ids(codec_model, codectool, vocals, device)
            instrumental_ids = _encode_ids(codec_model, codectool, instrumental, device)
            doc = _build_doc_ids(
                mmtokenizer=mmtokenizer, codectool=codectool,
                vocals_ids=vocals_ids, instrumental_ids=instrumental_ids,
                lyrics=row.lyrics, genres=row.genres, instruction=instruction,
                reference_ids=reference_ids, max_sequence_length=max_seq if icl else None,
            )
            if not icl:
                doc = doc[:max_seq]
            return {"doc": [int(value) for value in doc] if icl else doc}

        payload, reused = store.get(_cache_identity(row, config, instruction, max_seq, icl_assets), build_doc)
        doc = [int(value) for value in payload["doc"]]
        docs.append((row.example_id, doc if icl else doc[:max_seq]))
        log_event("info", "cache" if reused else "encode", f"{'Reused' if reused else 'Encoded'} {row.example_id}: {len(doc)} tokens.", {"tokens": len(doc)})

    del codec_model, demucs
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    log_event("info", "model", "Loading YuE stage-1 LM for LoRA training.", {"variant": config.trainer.model_variant})
    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[config.trainer.precision]
    model = AutoModelForCausalLM.from_pretrained(str(variant_dir), torch_dtype=dtype, attn_implementation="sdpa").to(device)
    if music_ar.enabled(config):
        music_ar.inject(model, config)
        model.to(device)
    else:
        lora_cfg = LoraConfig(
            r=config.lora.rank, lora_alpha=config.lora.alpha, lora_dropout=config.lora.dropout,
            bias=config.lora.bias, target_modules=config.lora.target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)
    with optimize_loaded_model(model, config, device=device, log_event=log_event):
        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = music_ar.adamw(model, config, trainable)
        preferences = music_ar.Preferences(config, model)
        average = music_ar.Average(model, config, optimizer, preferences=preferences)
        docs = music_ar.grouped(reviews, docs)

        def predict(entry):
            _, doc = entry
            input_ids = torch.tensor([doc], dtype=torch.long, device=device)
            if not reviews:
                return model(input_ids=input_ids, labels=input_ids.clone()).loss
            start = len(doc) - doc[::-1].index(mmtokenizer.soa) + len(codectool.sep_ids)
            end = doc.index(mmtokenizer.eoa, start) if mmtokenizer.eoa in doc[start:] else len(doc)
            logits = model(input_ids=input_ids).logits
            return music_ar.token_logps(logits[:, start-1:end-1], input_ids[:, start:end])

        grad_accum = max(config.trainer.gradient_accumulation, 1)
        batches_per_epoch = math.ceil(len(docs) / config.trainer.batch_size)
        total_steps = max(config.trainer.epochs * math.ceil(batches_per_epoch / grad_accum), 1)
        scheduler = build_lr_scheduler(
            optimizer, total_steps=total_steps, warmup_steps=config.trainer.warmup_steps,
            scheduler_type=config.trainer.scheduler_type,
        )

        log_event("info", "model", "Initialized YuE LoRA training.", {
            "examples": len(docs),
            "trainable_parameters": sum(p.numel() for p in trainable),
        })

        global_step = 0
        optimizer.zero_grad(set_to_none=True)
        for epoch in range(config.trainer.epochs):
            epoch_loss = 0.0
            for batch_index in range(batches_per_epoch):
                batch = docs[batch_index * config.trainer.batch_size:(batch_index + 1) * config.trainer.batch_size]
                example_losses = [preferences.example(entry, predict) for entry in batch]
                loss = torch.stack(example_losses).mean()
                (loss / grad_accum).backward()
                epoch_loss += sum(float(item.detach().cpu()) for item in example_losses)
                flush = (batch_index + 1) % grad_accum == 0 or batch_index == batches_per_epoch - 1
                if not flush:
                    continue
                torch.nn.utils.clip_grad_norm_(trainable, config.trainer.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                metrics = {
                    "loss": round(float(loss.detach().cpu()), 6), "epoch": epoch + 1,
                    "backend": "yue", "samples": len(docs),
                    "learning_rate": float(scheduler.get_last_lr()[0]),
                }
                update_metrics(global_step, total_steps, metrics)
                if global_step % max(config.trainer.log_every, 1) == 0 or global_step == 1:
                    log_event("info", "step", f"Step {global_step}, Loss: {metrics['loss']:.6f}", metrics)
                if config.trainer.save_every > 0 and global_step % config.trainer.save_every == 0:
                    checkpoint_dir = run_dir / "checkpoints" / f"step-{global_step:06d}"
                    average.checkpoint(checkpoint_dir)
                    music_ar.save(model, checkpoint_dir)
                    log_event("info", "checkpoint", f"Saved YuE LoRA checkpoint at step {global_step}.", {
                        "path": str(checkpoint_dir), "step": global_step, "epoch": epoch + 1,
                    })
            log_event("info", "epoch", f"Epoch {epoch + 1}/{config.trainer.epochs} complete. mean_loss={epoch_loss / max(len(docs), 1):.6f}",
                      {"epoch": epoch + 1, "mean_loss": epoch_loss / max(len(docs), 1)})

        final_dir = run_dir / "final_adapter"
        final_dir.mkdir(parents=True, exist_ok=True)
        average.checkpoint(final_dir, final=True)
        music_ar.save(model, final_dir)
        training_metadata = {"backend": "yue", "variant": config.trainer.model_variant, "examples": len(docs), "epochs": config.trainer.epochs}
        if icl:
            training_metadata["conditioning"] = {
                "mode": "icl_cot", "source": "same_row_mixed_audio",
                "window": "tail_up_to_audio_prompt_len_and_half_clip", "audio_prompt_len": config.yue.audio_prompt_len,
            }
        (run_dir / "yue.training.json").write_text(
            json.dumps(training_metadata, indent=2),
            encoding="utf-8",
        )
        log_event("info", "done", f"YuE LoRA adapter saved to {final_dir}", {"path": str(final_dir)})
