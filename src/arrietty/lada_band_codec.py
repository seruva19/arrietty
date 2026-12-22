"""Opt-in LaDA-Band audio/token bridge using the official vendored MuCodec.

The explicit ``download-weights`` subcommand downloads the three public
CC-BY-NC weights from the pinned official release.  ``torch.load`` treats them
as pickle-bearing artifacts, so every file is matched by pinned size and
SHA-256 before installation; running the codec in an isolated environment is
prudent.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import math
import os
import shutil
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from arrietty.assets.lada_band import AUXILIARY_ASSET_PINS


SAMPLE_RATE = 48_000
FRAME_RATE = 25
VOCABULARY_SIZE = 16_384
LAYER_NUM = 7
# code2sound's duration controls overlap-add CHUNK size, never output length.
DECODE_CHUNK_SECONDS = 40.96
ENCODER_FRAME_POLICY = "floor(seconds*25)+1"
MUCODEC_SOURCE_REVISION = "128f91be6c1457fd4b8822042ec5994d6d58a70b"
PREPROCESS_DURATIONS = {"s1": 102.4, "s2": 163.84}
WEIGHTS = {
    "ckpt/mucodec.pt": "mucodec",
    "muq_dev/muq.pt": "muq",
    "tools/audioldm_48k.pth": "mucodec_audioldm_48k",
}
WEIGHTS_REPO = "yaoxunxu/mucodec"
WEIGHTS_REVISION = "0f023842c0248fb20c45f2114f286e0074f83f0a"


# Bundled snapshot identity (LF-normalized source/config bytes). See UPSTREAM_NOTICE.
SOURCE_SHA256 = {
    'configs/models/transformer2D.json': 'e73f0ce7e00a85c8c1b71176e6f41951520ba40c79bf2a2434c920f23d5aaba1',
    'configs/scheduler/stable_diffusion_2.1_largenoise_sample.json': 'a118bb036a07e3d91e1e8b5f500abc197ce94ed9feec93ff4019795bfacd21a4',
    'generate.py': '05763ac6c736c8de262dd379c73b0a0440e7267e5823467539141fab0886f20b',
    'libs/rvq/descript_quantize3.py': '01e5c2d5e60d0faf5d134ddb57ef7a67413d205439794e239ee1f8ce7edcc6b5',
    'model.py': '8cb8bbb4b29084ee68620f45d0ec02c44e2bc7ce91fdf6f06b72234e20f0f5cb',
    'models/attention.py': '9f674eaeec86b6a5d6ed94a98416efd872ca58d64062a5f7928de78cf76bdb1f',
    'models/transformer_2d_flow.py': 'b3ad82e49dfc4e7f0bb473fd53a61223174894dbc9c057f6eb0b5ca4ffa212e6',
    'muq_dev/muq_fairseq/data/__init__.py': '4a963d49c15fed865919902c0b09b56f3fb2f2ddd13c10832d8d3a313eb4fc80',
    'muq_dev/muq_fairseq/data/ark_dataset.py': '775d5b15947ab4df1bed14d1095e91b885e895f04e2bfc98c8f50535132d880d',
    'muq_dev/muq_fairseq/data/mert_dataset.py': 'c5e722eed155eeb13d7c39a1b5044ebb2adfe61f41f0d6629ea14d2847e87e0a',
    'muq_dev/muq_fairseq/data/utils/data_utils.py': 'd7d89bab1c16e65cd8cf1961f73093d5a2828bcc84307c241ad89ed41f5c0097',
    'muq_dev/muq_fairseq/models/muq/__init__.py': 'bc3b10910db6cde9d15b5cd01827443e077a69551a6f759fa84d6b7f53dcf445',
    'muq_dev/muq_fairseq/models/muq/model/__init__.py': '75a11da44c802486bc6f65640aa48a730f0f684c5c07a42ba3cd1735eb3fb070',
    'muq_dev/muq_fairseq/models/muq/model/muq.py': 'e5d295ec41bd27d4bbd586deb5ea93d8597596600ab2836e60812da170c6659a',
    'muq_dev/muq_fairseq/models/muq/model/pred_ark_target_with_model.py': '7d5062671d2e6bbb93b5ab906ccac356c3604b5a06556d1f2e70d883bda28988',
    'muq_dev/muq_fairseq/models/muq/model/rvq.py': 'c9ae8717ebff676de7346a13245f96a4f307e6b26363fde870c5a5650ef9667f',
    'muq_dev/muq_fairseq/models/muq/model/rvq_muq.py': '2c09b07947ea903830460faa0354167f5bdb62e3ea492ffce08e21cdbc1830fb',
    'muq_dev/muq_fairseq/models/muq/model/w2v2_config.json': '7a63cb5706c9a37483f1973a3c226d54eb504ce15cf62cb52637019540c8a75d',
    'muq_dev/muq_fairseq/models/muq/modules/__init__.py': '75a11da44c802486bc6f65640aa48a730f0f684c5c07a42ba3cd1735eb3fb070',
    'muq_dev/muq_fairseq/models/muq/modules/conv.py': '98386c207de5e70ff02d3cb76eac276902556faf4cd9902a5f8b7b2f0e27b221',
    'muq_dev/muq_fairseq/models/muq/modules/features.py': '0337e24e0bfa644feca0840a847aea0b994636d32d036cf1a5f353b92ec98d97',
    'muq_dev/muq_fairseq/models/muq/modules/flash_conformer.py': 'c0bf5df817a9c50e4706b4414b75e5399bcbdf89cec3a03de05f5ad8d0b3abfb',
    'muq_dev/muq_fairseq/models/muq/modules/random_quantizer.py': 'fbd5ff07bf0fe7116d2e5d207059137ce45b80c313ad4c7da23870bbd40b1b30',
    'muq_dev/muq_fairseq/models/muq/muq_model.py': '6a971b484cc510758b13004d5928c6bb1196d89339915ad227858489695a7920',
    'muq_dev/muq_fairseq/tasks/muq_pretraining.py': '26785d45f8c13b5e226fdb265d191573dae1d27a430ce0ad94709afb8566d21b',
    'muq_dev/test.py': '8c6f5c3f91caa5a0322195eff5927aee1266d4334d1628f9d3d6416b4d0906d7',
    'tools/get_melvaehifigan48k.py': '32476e464573e91e98b80f3fb35f11bebf762a46a60d40c5cf44bbf32b52f3f9',
    'tools/torch_tools.py': '369da9834eeb0abd4508cbf9faaa691205d533a39dd68cb41fba493a137519dd',
}


def verify_source(repo: Path) -> None:
    """Verify the declared shipped Python/config bytes before vendor import.

    This identifies the retained snapshot, including its documented comment-only
    edits, rather than trusting an editable git HEAD or revision marker.
    """
    actual = {p.relative_to(repo).as_posix() for p in repo.rglob("*")
              if p.suffix in (".py", ".json") and p.is_file()}
    if actual != set(SOURCE_SHA256):
        raise RuntimeError("MuCodec source/config file set differs from pinned snapshot")
    for relative, expected in SOURCE_SHA256.items():
        path = repo / relative
        if path.is_symlink() or hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise RuntimeError(f"MuCodec source/config SHA-256 mismatch: {path}")


def expected_frames(samples: int) -> int:
    """Official encoder policy, using integer sample arithmetic at 48 kHz."""
    if type(samples) is not int or samples <= 0:
        raise ValueError("source samples must be a positive integer")
    return samples * FRAME_RATE // SAMPLE_RATE + 1


def requested_samples(duration: float) -> int:
    if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
        raise ValueError("requested duration must be finite and positive")
    if not math.isfinite(duration * SAMPLE_RATE):
        raise ValueError("requested duration exceeds finite sample range")
    samples = round(duration * SAMPLE_RATE)
    if samples <= 0:
        raise ValueError("requested duration must contain at least one sample")
    return samples


def validate_token_array(raw: np.ndarray) -> np.ndarray:
    if not isinstance(raw, np.ndarray) or raw.ndim != 1 or raw.size == 0 or raw.dtype.kind not in "iu":
        raise ValueError("decode input must be a non-empty 1-D integer .npy array")
    if int(raw.min()) < 0 or int(raw.max()) >= VOCABULARY_SIZE:
        raise ValueError("MuCodec token IDs must be within [0, 16383]")
    return raw.astype(np.int64, copy=False)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_weights(repo: Path) -> None:
    """Reject absent or altered weights before upstream can unpickle any file."""
    for relative, pin_name in WEIGHTS.items():
        path = repo / relative
        expected_size, expected_sha = AUXILIARY_ASSET_PINS[pin_name]
        if not path.is_file():
            raise FileNotFoundError(f"required MuCodec weight is missing: {path}")
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            raise RuntimeError(
                f"MuCodec weight size mismatch for {path}: expected {expected_size}, got {actual_size}"
            )
        if _sha256(path) != expected_sha:
            raise RuntimeError(f"MuCodec weight SHA-256 mismatch: {path}")


def _verify_weight(path: Path, pin_name: str) -> None:
    expected_size, expected_sha = AUXILIARY_ASSET_PINS[pin_name]
    if path.stat().st_size != expected_size or _sha256(path) != expected_sha:
        raise RuntimeError(f"MuCodec weight failed pinned size/SHA-256 verification: {path}")


def download_weights(repo: Path) -> list[Path]:
    """Install pinned official weights without replacing any existing path."""
    installed: list[Path] = []
    hf_hub_download = None
    for relative, pin_name in WEIGHTS.items():
        target = repo / relative
        if target.exists():
            if not target.is_file():
                raise FileExistsError(f"refusing to replace existing MuCodec weight path: {target}")
            try:
                _verify_weight(target, pin_name)
            except RuntimeError as exc:
                raise FileExistsError(
                    f"refusing to overwrite existing unverified MuCodec weight: {target}"
                ) from exc
            continue

        if hf_hub_download is None:
            from huggingface_hub import hf_hub_download as hub_download

            hf_hub_download = hub_download
        cached = Path(hf_hub_download(
            repo_id=WEIGHTS_REPO,
            revision=WEIGHTS_REVISION,
            filename=Path(relative).name,
        ))
        _verify_weight(cached, pin_name)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
        shutil.copyfile(cached, temporary)
        _verify_weight(temporary, pin_name)
        # Hard-linking a sibling is exclusive on both POSIX and Windows;
        # rename/replace could overwrite a destination created concurrently.
        # The verified temporary remains recoverable if this fails.
        target.hardlink_to(temporary)
        installed.append(target)
    return installed


@contextmanager
def _vendor_import_context(repo: Path) -> Iterator[None]:
    old_cwd = Path.cwd()
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    try:
        yield
    finally:
        os.chdir(old_cwd)
        try:
            sys.path.remove(str(repo))
        except ValueError:
            pass


def load_codec(repo: Path, device: str) -> Any:
    repo = repo.resolve()
    verify_source(repo)
    verify_weights(repo)
    # Encoding depends on the real fairseq MuQ implementation.  In particular,
    # do not reuse Muse's decode-only Identity shim here.
    if importlib.util.find_spec("fairseq") is None:
        raise RuntimeError("official MuCodec encoding requires a real fairseq installation")
    source = repo / "generate.py"
    if not source.is_file():
        raise FileNotFoundError(f"official MuCodec generate.py is missing: {source}")
    with _vendor_import_context(repo):
        spec = importlib.util.spec_from_file_location("arrietty_lada_band_mucodec", source)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import official MuCodec runtime: {source}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        codec = module.MuCodec(
            model_path=str(repo / "ckpt" / "mucodec.pt"),
            layer_num=LAYER_NUM,
            load_main_model=True,
            device=device,
        )
    return codec


def _read_audio(path: Path) -> tuple[Any, int]:
    import torch
    import torchaudio

    if not path.is_file():
        raise FileNotFoundError(f"audio input is missing: {path}")
    waveform, sample_rate = torchaudio.load(str(path))
    if waveform.ndim != 2 or waveform.shape[0] not in (1, 2) or waveform.shape[1] == 0:
        raise ValueError(f"audio must be non-empty mono or stereo [channels, samples]: {path}")
    if not torch.isfinite(waveform).all():
        raise ValueError(f"audio contains NaN or infinity: {path}")
    if sample_rate <= 0:
        raise ValueError(f"audio has an invalid sample rate: {path}")
    if sample_rate != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sample_rate, SAMPLE_RATE)
    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    return waveform, int(waveform.shape[-1])


def _normalize_loudness(waveform: Any) -> Any:
    """Apply the LaDA training loudness policy without importing upstream code.

    The constants and behavior are derived from the pinned upstream
    ``lada_band/utils/audio_utils.py``: -16 dB RMS with a -1 dB peak ceiling.
    """
    import torch

    rms = torch.sqrt(torch.mean(waveform**2))
    if rms < 1e-9:
        return waveform
    target_rms = 10.0 ** (-16.0 / 20.0)
    normalized = waveform * (target_rms / rms)
    peak = torch.max(torch.abs(normalized))
    peak_limit = 10.0 ** (-1.0 / 20.0)
    if peak > peak_limit:
        normalized = normalized * (peak_limit / peak)
    return normalized


def _preprocess_pair(
    vocal: Any,
    accompaniment: Any,
    preset: str,
    seed: int,
    *,
    target_samples: int | None = None,
) -> tuple[Any, Any, int]:
    """Select one aligned segment, normalize stems separately, and right-pad."""
    import torch.nn.functional as functional

    if preset not in PREPROCESS_DURATIONS:
        raise ValueError(f"unknown LaDA preprocessing preset: {preset}")
    if vocal.shape != accompaniment.shape or vocal.ndim != 2:
        raise ValueError("preprocessing requires equally shaped [channels, samples] stems")
    if target_samples is None:
        target_samples = round(PREPROCESS_DURATIONS[preset] * SAMPLE_RATE)
    if target_samples <= 0:
        raise ValueError("preprocessing target must contain at least one sample")

    available = int(vocal.shape[-1])
    max_start = max(0, available - target_samples)
    # A private generator makes the selection reproducible without mutating a
    # caller's global NumPy or torch random state.
    start = int(np.random.default_rng(seed).integers(max_start + 1)) if max_start else 0
    end = min(available, start + target_samples)
    vocal = _normalize_loudness(vocal[:, start:end])
    accompaniment = _normalize_loudness(accompaniment[:, start:end])
    padding = target_samples - int(vocal.shape[-1])
    if padding:
        vocal = functional.pad(vocal, (0, padding))
        accompaniment = functional.pad(accompaniment, (0, padding))
    return vocal, accompaniment, start


def _validated_tokens(value: Any, expected_frames: int | None = None) -> np.ndarray:
    import torch

    if not isinstance(value, torch.Tensor) or value.ndim != 3 or tuple(value.shape[:2]) != (1, 1):
        shape = getattr(value, "shape", None)
        raise RuntimeError(f"MuCodec must return token IDs with shape [1, 1, T], got {shape}")
    if value.shape[-1] == 0 or value.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise RuntimeError("MuCodec token IDs must be a non-empty integer tensor")
    if expected_frames is not None and value.shape[-1] != expected_frames:
        raise RuntimeError(
            f"MuCodec returned {value.shape[-1]} frames; expected floor(seconds*25)+1 = {expected_frames}"
        )
    ids = value.detach().cpu().numpy().reshape(-1)
    if int(ids.min()) < 0 or int(ids.max()) >= VOCABULARY_SIZE:
        raise RuntimeError("MuCodec token IDs must be within [0, 16383]")
    return ids.astype(np.int64, copy=False)


def encode_audio(codec: Any, path: Path) -> tuple[np.ndarray, int]:
    waveform, samples = _read_audio(path)
    return _encode_waveform(codec, waveform, samples), samples


def _encode_waveform(codec: Any, waveform: Any, samples: int) -> np.ndarray:
    expected = expected_frames(samples)
    # Preserve native repeated-window context: sound2code itself repeats short
    # inputs before determining the segmentation window count.
    return _validated_tokens(codec.sound2code(waveform), expected)


def _ensure_absent(*paths: Path) -> None:
    existing = [str(path) for path in paths if path.exists()]
    if existing:
        raise FileExistsError("refusing to overwrite existing output(s): " + ", ".join(existing))


def _save_npy_exclusive(path: Path, tokens: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.save(handle, tokens, allow_pickle=False)


def encode_pair(codec: Any, vocal: Path, accompaniment: Path, vocal_out: Path,
    accompaniment_out: Path, manifest: Path, preprocess_preset: str = "none",
    preprocess_seed: int = 0) -> dict[str, Any]:
    _ensure_absent(vocal_out, accompaniment_out, manifest)
    vocal_waveform, vocal_samples = _read_audio(vocal)
    accompaniment_waveform, accompaniment_samples = _read_audio(accompaniment)
    if vocal_samples != accompaniment_samples:
        raise ValueError(
            f"aligned inputs must have equal 48 kHz lengths ({vocal_samples} != {accompaniment_samples})"
        )
    crop_start = 0
    if preprocess_preset != "none":
        vocal_waveform, accompaniment_waveform, crop_start = _preprocess_pair(
            vocal_waveform, accompaniment_waveform, preprocess_preset, preprocess_seed
        )
        vocal_samples = accompaniment_samples = int(vocal_waveform.shape[-1])
    vocal_ids = _encode_waveform(codec, vocal_waveform, vocal_samples)
    accompaniment_ids = _encode_waveform(codec, accompaniment_waveform, accompaniment_samples)
    if vocal_ids.shape != accompaniment_ids.shape:
        raise RuntimeError("aligned vocal/accompaniment MuCodec token lengths differ")
    _save_npy_exclusive(vocal_out, vocal_ids)
    _save_npy_exclusive(accompaniment_out, accompaniment_ids)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "vocal_path", "accompaniment_path", "vocal_tokens_path", "accompaniment_tokens_path",
            "preprocess_preset", "preprocess_seed", "crop_start_samples",
            "processed_samples", "processed_duration_seconds",
        ])
        writer.writeheader()
        writer.writerow({
            "vocal_path": str(vocal.resolve()),
            "accompaniment_path": str(accompaniment.resolve()),
            "vocal_tokens_path": str(vocal_out.resolve()),
            "accompaniment_tokens_path": str(accompaniment_out.resolve()),
            "preprocess_preset": preprocess_preset,
            "preprocess_seed": preprocess_seed,
            "crop_start_samples": crop_start,
            "processed_samples": vocal_samples,
            "processed_duration_seconds": f"{vocal_samples / SAMPLE_RATE:.8f}",
        })
    return {"processed_samples": vocal_samples, "sample_rate": SAMPLE_RATE,
            "token_frames": int(vocal_ids.size), "crop_start_samples": crop_start,
            "preprocess_preset": preprocess_preset, "preprocess_seed": preprocess_seed}


def decode_tokens(codec: Any, tokens_path: Path, output: Path, steps: int, duration: float,
                  seed: int = 0, *, source_samples: int | None = None) -> dict[str, Any]:
    """Decode using the native chunk window, then trim to explicit output length.

    ``duration`` is the requested WAV length.
    ``source_samples`` preserves exact resampled source length when available.
    The official codec returns T/25 seconds for T IDs, including the encoder's
    extra boundary frame; never infer source length from those IDs.
    """
    import torch
    import torchaudio

    if type(steps) is not int or steps <= 0:
        raise ValueError("decode steps must be a positive integer")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("decoder seed must be an integer in [0, 2**63)")
    target = requested_samples(duration)
    if source_samples is not None:
        expected_frames(source_samples)  # validates the exact source sample count
        target = source_samples
    _ensure_absent(output)
    raw = validate_token_array(np.load(tokens_path, allow_pickle=False))
    if raw.size * SAMPLE_RATE // FRAME_RATE < target:
        raise ValueError("decode token sequence cannot cover requested output samples")
    codes = torch.from_numpy(raw).reshape(1, 1, -1)
    # MuCodec uses torch.randn on CPU and device; seed the actual generators.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    waveform = codec.code2sound(codes, prompt=None, duration=DECODE_CHUNK_SECONDS, num_steps=steps)
    if not isinstance(waveform, torch.Tensor) or waveform.ndim != 2 or waveform.shape[0] != 2:
        raise RuntimeError("MuCodec decoder must return stereo audio shaped [2, samples]")
    if waveform.shape[1] == 0 or not torch.isfinite(waveform).all():
        raise RuntimeError("MuCodec decoder returned empty or non-finite audio")
    if waveform.shape[1] < target:
        raise RuntimeError(f"MuCodec decoder returned insufficient samples: {waveform.shape[1]} < {target}")
    waveform = waveform[:, :target]
    output.parent.mkdir(parents=True, exist_ok=True)
    # torchaudio has no exclusive-create API; retain the reservation on failure.
    with output.open("xb"):
        pass
    torchaudio.save(str(output), waveform.detach().cpu(), SAMPLE_RATE,
                    encoding="PCM_S", bits_per_sample=16)
    return {"samples": target, "sample_rate": SAMPLE_RATE, "channels": 2,
            "decoder_seed": seed, "decoder_chunk_seconds": DECODE_CHUNK_SECONDS,
            "encoder_frame_policy": ENCODER_FRAME_POLICY, "token_frames": int(raw.size)}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare LaDA-Band tokens with official MuCodec.")
    parser.add_argument("--mucodec-repo", type=Path, default=Path("vendor/MuCodec"))
    parser.add_argument("--device", default="cuda:0")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download-weights")
    pair = commands.add_parser("encode-pair")
    pair.add_argument("--vocal", type=Path, required=True); pair.add_argument("--accompaniment", type=Path, required=True)
    pair.add_argument("--vocal-output", type=Path, required=True); pair.add_argument("--accompaniment-output", type=Path, required=True)
    pair.add_argument("--manifest", type=Path, required=True)
    pair.add_argument("--preprocess-preset", choices=("none", "s1", "s2"), default="none")
    pair.add_argument("--preprocess-seed", type=int, default=0)
    vocal = commands.add_parser("encode-vocal")
    vocal.add_argument("--input", type=Path, required=True); vocal.add_argument("--output", type=Path, required=True)
    decode = commands.add_parser("decode-tokens")
    decode.add_argument("--tokens", type=Path, required=True); decode.add_argument("--output", type=Path, required=True)
    decode.add_argument("--seed", type=int, default=0)
    decode.add_argument("--steps", type=int, default=20); decode.add_argument("--duration-seconds", type=float, default=40.96)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "download-weights":
        download_weights(args.mucodec_repo)
        return 0
    if args.command == "decode-tokens":
        requested_samples(args.duration_seconds)
        if args.steps <= 0 or not 0 <= args.seed < 2**63:
            raise ValueError("decode steps must be positive and seed within [0, 2**63)")
    outputs = ([args.vocal_output, args.accompaniment_output, args.manifest]
               if args.command == "encode-pair" else [args.output])
    _ensure_absent(*outputs)
    codec = load_codec(args.mucodec_repo, args.device)
    if args.command == "encode-pair":
        encode_pair(codec, args.vocal, args.accompaniment, args.vocal_output,
                    args.accompaniment_output, args.manifest, args.preprocess_preset,
                    args.preprocess_seed)
    elif args.command == "encode-vocal":
        tokens, _ = encode_audio(codec, args.input)
        _save_npy_exclusive(args.output, tokens)
    else:
        decode_tokens(codec, args.tokens, args.output, args.steps, args.duration_seconds, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
