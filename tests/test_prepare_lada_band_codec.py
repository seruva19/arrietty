from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch


from arrietty import lada_band_codec as bridge


class Codec:
    def __init__(self, tokens: torch.Tensor):
        self.tokens = tokens

    def sound2code(self, _waveform):
        return self.tokens


class LengthCodec:
    def __init__(self) -> None:
        self.waveforms: list[torch.Tensor] = []

    def sound2code(self, waveform: torch.Tensor) -> torch.Tensor:
        self.waveforms.append(waveform)
        frames = waveform.shape[-1] * bridge.FRAME_RATE // bridge.SAMPLE_RATE + 1
        return torch.zeros(1, 1, frames, dtype=torch.long)


def _audio(monkeypatch: pytest.MonkeyPatch, samples: int = 48_000) -> None:
    monkeypatch.setattr(bridge, "_read_audio", lambda _path: (torch.zeros(2, samples), samples))


def test_encode_pair_writes_flat_arrays_and_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _audio(monkeypatch)
    monkeypatch.setattr(
        bridge, "_preprocess_pair", lambda *_args, **_kwargs: pytest.fail("legacy path changed")
    )
    codec = Codec(torch.arange(26).reshape(1, 1, 26))
    vocal_out, acc_out, manifest = tmp_path / "v.npy", tmp_path / "a.npy", tmp_path / "rows.csv"
    bridge.encode_pair(codec, Path("v.wav"), Path("a.wav"), vocal_out, acc_out, manifest)
    assert np.load(vocal_out, allow_pickle=False).shape == (26,)
    assert np.load(acc_out, allow_pickle=False).dtype == np.int64
    with manifest.open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["vocal_tokens_path"] == str(vocal_out.resolve())
    assert row["preprocess_preset"] == "none"
    assert row["processed_samples"] == "48000"


def test_loudness_normalization_has_independent_rms_expectation() -> None:
    waveform = torch.tensor([[0.25, -0.25], [0.25, -0.25]], dtype=torch.float64)
    normalized = bridge._normalize_loudness(waveform)
    expected_rms = 10 ** (-16 / 20)
    assert torch.sqrt(torch.mean(normalized**2)).item() == pytest.approx(expected_rms, abs=1e-12)


def test_loudness_normalization_caps_peak_and_preserves_silence() -> None:
    waveform = torch.zeros(2, 50, dtype=torch.float64)
    waveform[0, 0] = 1.0
    normalized = bridge._normalize_loudness(waveform)
    assert normalized.abs().max().item() == pytest.approx(10 ** (-1 / 20), abs=1e-12)
    silence = torch.zeros(2, 7)
    assert torch.equal(bridge._normalize_loudness(silence), silence)


def test_preprocessing_crop_is_seeded_aligned_and_stems_are_normalized_separately() -> None:
    base = torch.arange(12, dtype=torch.float64).repeat(2, 1)
    vocal, accompaniment, start = bridge._preprocess_pair(
        base, base * 3, "s1", 17, target_samples=5
    )
    assert start == 5
    assert torch.allclose(vocal, accompaniment)
    assert vocal.shape == (2, 5)
    assert torch.sqrt(torch.mean(vocal**2)).item() == pytest.approx(10 ** (-16 / 20))


def test_preprocessing_normalizes_before_right_padding() -> None:
    vocal, accompaniment, start = bridge._preprocess_pair(
        torch.full((2, 3), 0.25), torch.full((2, 3), 0.5), "s2", 4, target_samples=5
    )
    assert start == 0
    assert torch.all(vocal[:, 3:] == 0) and torch.all(accompaniment[:, 3:] == 0)
    assert torch.sqrt(torch.mean(vocal[:, :3] ** 2)).item() == pytest.approx(10 ** (-16 / 20))


@pytest.mark.parametrize(("preset", "seconds", "frames"), [
    ("s1", 102.4, 2561),
    ("s2", 163.84, 4097),
])
def test_encode_pair_preset_has_exact_duration_tokens_and_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preset: str, seconds: float, frames: int,
) -> None:
    # Shape-only preprocessing isolates duration, encoding, and manifest behavior.
    target = round(seconds * bridge.SAMPLE_RATE)
    monkeypatch.setattr(bridge, "_read_audio", lambda _path: (torch.ones(2, 9), 9))
    class ShapeOnly:
        shape = (2, target)

    def compact_preprocess(_vocal, _accompaniment, selected, seed):
        assert selected == preset and seed == 7
        return ShapeOnly(), ShapeOnly(), 3

    monkeypatch.setattr(bridge, "_preprocess_pair", compact_preprocess)
    # Represent the production target through a lightweight shape-only object
    # at the encoder boundary, while checking the true constants explicitly.
    assert round(bridge.PREPROCESS_DURATIONS[preset] * bridge.SAMPLE_RATE) == target
    monkeypatch.setattr(bridge, "_encode_waveform", lambda _codec, _wave, _samples: np.zeros(frames, dtype=np.int64))
    outputs = (tmp_path / "v.npy", tmp_path / "a.npy", tmp_path / "m.csv")
    bridge.encode_pair(LengthCodec(), Path("v"), Path("a"), *outputs, preset, 7)
    with outputs[2].open(encoding="utf-8", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert np.load(outputs[0]).size == frames
    assert row["preprocess_preset"] == preset
    assert row["preprocess_seed"] == "7"
    assert row["crop_start_samples"] == "3"
    assert row["processed_samples"] == str(target)
    assert float(row["processed_duration_seconds"]) == seconds


@pytest.mark.parametrize("tokens, message", [
    (torch.zeros(1, 26, dtype=torch.long), "shape"),
    (torch.zeros(1, 1, 25, dtype=torch.long), "expected"),
    (torch.full((1, 1, 26), 16_384, dtype=torch.long), "within"),
    (torch.zeros(1, 1, 26), "integer"),
])
def test_encoding_rejects_bad_codec_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                tokens: torch.Tensor, message: str) -> None:
    _audio(monkeypatch)
    with pytest.raises(RuntimeError, match=message):
        bridge.encode_audio(Codec(tokens), tmp_path / "x.wav")


def test_pair_rejects_unaligned_audio_without_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lengths = iter((48_000, 47_999))
    monkeypatch.setattr(bridge, "_read_audio", lambda _path: (torch.zeros(2, 1), next(lengths)))
    outputs = (tmp_path / "v.npy", tmp_path / "a.npy", tmp_path / "m.csv")
    with pytest.raises(ValueError, match="equal 48 kHz lengths"):
        bridge.encode_pair(Codec(torch.zeros(1, 1, 26, dtype=torch.long)), Path("v"), Path("a"), *outputs)
    assert not any(path.exists() for path in outputs)


@pytest.mark.parametrize("extra", [0, 100, 479, 480])
def test_official_codec_window_boundary_preserves_native_repeated_context(extra: int) -> None:
    minimum_window = 40_96 * 48_000 // 100
    length = minimum_window + extra

    class Source:
        shape = (2, length)

    source = Source()

    class WindowCodec:
        def sound2code(self, waveform) -> torch.Tensor:
            assert waveform is source
            assert waveform.shape[-1] == length
            # Mirror generate.py's actual ordering: repeat until M+480 FIRST,
            # then determine window count, then double again for segmentation.
            available = waveform.shape[-1]
            while available < minimum_window + 480:
                available *= 2
            windows = available // minimum_window + 1
            if extra < 480:
                assert windows == 3
                assert available == 2 * length
            assert 2 * available >= windows * (minimum_window + 480)
            return torch.zeros(1, 1, 1025, dtype=torch.long)

    ids = bridge._encode_waveform(WindowCodec(), source, length)
    assert ids.shape == (1025,)


def test_existing_output_is_never_overwritten(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    existing = tmp_path / "v.npy"; existing.write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        bridge.encode_pair(object(), Path("v"), Path("a"), existing, tmp_path / "a.npy", tmp_path / "m.csv")
    assert existing.read_bytes() == b"keep"


def test_weight_verification_checks_all_three_before_runtime_import(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    contents = {relative: relative.encode() for relative in bridge.WEIGHTS}
    pins = {}
    import hashlib
    for relative, pin_name in bridge.WEIGHTS.items():
        path = tmp_path / relative; path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(contents[relative])
        pins[pin_name] = (len(contents[relative]), hashlib.sha256(contents[relative]).hexdigest())
    monkeypatch.setattr(bridge, "AUXILIARY_ASSET_PINS", pins)
    bridge.verify_weights(tmp_path)
    (tmp_path / "muq_dev/muq.pt").write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="size mismatch"):
        bridge.verify_weights(tmp_path)


def test_download_weights_installs_all_three_verified_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = tmp_path / "cache"
    destination = tmp_path / "vendor" / "MuCodec"
    contents = {relative: f"official:{relative}".encode() for relative in bridge.WEIGHTS}
    pins = {
        pin_name: (len(contents[relative]), hashlib.sha256(contents[relative]).hexdigest())
        for relative, pin_name in bridge.WEIGHTS.items()
    }
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        path = cache / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        matching = next(relative for relative in contents if Path(relative).name == kwargs["filename"])
        path.write_bytes(contents[matching])
        return str(path)

    import huggingface_hub

    monkeypatch.setattr(bridge, "AUXILIARY_ASSET_PINS", pins)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    assert bridge.download_weights(destination) == [destination / path for path in bridge.WEIGHTS]
    assert {call["filename"] for call in calls} == {Path(name).name for name in bridge.WEIGHTS}
    assert all(call["repo_id"] == bridge.WEIGHTS_REPO for call in calls)
    assert all(call["revision"] == bridge.WEIGHTS_REVISION for call in calls)
    for relative, content in contents.items():
        assert (destination / relative).read_bytes() == content


def test_download_weights_skips_verified_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    contents = {relative: relative.encode() for relative in bridge.WEIGHTS}
    pins = {
        pin_name: (len(contents[relative]), hashlib.sha256(contents[relative]).hexdigest())
        for relative, pin_name in bridge.WEIGHTS.items()
    }
    for relative, content in contents.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    monkeypatch.setattr(bridge, "AUXILIARY_ASSET_PINS", pins)

    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub, "hf_hub_download", lambda **_kwargs: pytest.fail("unexpected download")
    )
    assert bridge.download_weights(tmp_path) == []


def test_download_weights_refuses_unverified_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    relative, pin_name = next(iter(bridge.WEIGHTS.items()))
    target = tmp_path / relative
    target.parent.mkdir(parents=True)
    target.write_bytes(b"keep")
    monkeypatch.setattr(bridge, "AUXILIARY_ASSET_PINS", {pin_name: (1, "0" * 64)})
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        bridge.download_weights(tmp_path)
    assert target.read_bytes() == b"keep"


def test_download_weights_never_replaces_concurrent_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import huggingface_hub

    relative, pin_name = next(iter(bridge.WEIGHTS.items()))
    target = tmp_path / relative
    cache = tmp_path / "cache.pt"
    cache.write_bytes(b"verified")
    monkeypatch.setattr(bridge, "AUXILIARY_ASSET_PINS", {
        pin_name: (len(b"verified"), hashlib.sha256(b"verified").hexdigest()),
    })
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **_kwargs: str(cache))
    original_copy = bridge.shutil.copyfile

    def concurrent_copy(source: Path, destination: Path) -> None:
        original_copy(source, destination)
        target.write_bytes(b"other-process")

    monkeypatch.setattr(bridge.shutil, "copyfile", concurrent_copy)
    with pytest.raises(FileExistsError):
        bridge.download_weights(tmp_path)
    assert target.read_bytes() == b"other-process"


def test_decode_rejects_non_1d_or_out_of_range_npy(tmp_path: Path) -> None:
    for name, value, message in (
        ("matrix.npy", np.zeros((1, 2), dtype=np.int64), "1-D integer"),
        ("float.npy", np.zeros(2, dtype=np.float32), "1-D integer"),
        ("range.npy", np.array([16_384], dtype=np.int64), "within"),
    ):
        path = tmp_path / name; np.save(path, value)
        with pytest.raises((ValueError, RuntimeError), match=message):
            bridge.decode_tokens(object(), path, tmp_path / f"{name}.wav", 1, 1.0)


@pytest.mark.parametrize("samples,frames", [(1, 1), (47_999, 25), (48_000, 26), (4_915_200, 2561)])
def test_encoder_frame_policy_uses_source_samples(samples: int, frames: int) -> None:
    assert bridge.expected_frames(samples) == frames


def test_decode_keeps_native_chunk_window_and_trims_exact_source_samples(tmp_path, monkeypatch):
    import torchaudio

    tokens = tmp_path / "tokens.npy"
    np.save(tokens, np.zeros(26, dtype=np.int64), allow_pickle=False)
    output = tmp_path / "out.wav"
    calls, saved, seeds = [], [], []

    class Decoder:
        def code2sound(self, codes, **kwargs):
            calls.append((tuple(codes.shape), kwargs))
            return torch.ones(2, 49_920)

    monkeypatch.setattr(torch, "manual_seed", seeds.append)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torchaudio, "save", lambda path, wave, rate, **kwargs: saved.append((path, wave.shape, rate, kwargs)))
    metadata = bridge.decode_tokens(Decoder(), tokens, output, 2, 1.0, 37, source_samples=48_001)
    assert calls == [((1, 1, 26), {"prompt": None, "duration": 40.96, "num_steps": 2})]
    assert saved == [(str(output), (2, 48_001), 48_000, {"encoding": "PCM_S", "bits_per_sample": 16})]
    assert seeds == [37]
    assert metadata["decoder_seed"] == 37 and metadata["samples"] == 48_001


def test_decode_fails_instead_of_padding_insufficient_real_output(tmp_path, monkeypatch):
    tokens = tmp_path / "tokens.npy"
    np.save(tokens, np.zeros(26, dtype=np.int64), allow_pickle=False)
    output = tmp_path / "out.wav"

    class ShortDecoder:
        def code2sound(self, *_args, **_kwargs):
            return torch.ones(2, 48_000)

    with pytest.raises(RuntimeError, match="insufficient samples"):
        bridge.decode_tokens(ShortDecoder(), tokens, output, 1, 1.0, source_samples=48_001)
    assert not output.exists()


def test_decode_rejects_token_coverage_before_codec_execution(tmp_path):
    tokens = tmp_path / "tokens.npy"
    np.save(tokens, np.zeros(25, dtype=np.int64), allow_pickle=False)
    with pytest.raises(ValueError, match="cannot cover"):
        bridge.decode_tokens(object(), tokens, tmp_path / "out.wav", 1, 1.01)


def test_source_bytes_verified_before_weight_loading(tmp_path, monkeypatch):
    order = []
    monkeypatch.setattr(bridge, "verify_source", lambda _: order.append("source"))
    def fail_weights(_):
        order.append("weights")
        raise RuntimeError("stop before runtime import")
    monkeypatch.setattr(bridge, "verify_weights", fail_weights)
    with pytest.raises(RuntimeError, match="stop before"):
        bridge.load_codec(tmp_path, "cpu")
    assert order == ["source", "weights"]


def test_source_verification_rejects_tampering_and_extra_executable(tmp_path, monkeypatch):
    source = tmp_path / "generate.py"
    source.write_bytes(b"pass\r\n")
    monkeypatch.setattr(bridge, "SOURCE_SHA256", {"generate.py": hashlib.sha256(b"pass\n").hexdigest()})
    bridge.verify_source(tmp_path)
    source.write_bytes(b"raise Exception()\n")
    with pytest.raises(RuntimeError, match="SHA-256"):
        bridge.verify_source(tmp_path)
    source.write_bytes(b"pass\n")
    (tmp_path / "extra.py").write_bytes(b"pass\n")
    with pytest.raises(RuntimeError, match="file set"):
        bridge.verify_source(tmp_path)
