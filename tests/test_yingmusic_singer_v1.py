"""Tests for YingMusic-Singer V1 pins, provisioning, isolation, conversion, and flow matching."""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty import yingmusic_singer_v1_assets as assets
    from arrietty.yingmusic_singer_v1_assets import CODE, CONVERT, DIT_PT, FILES, G2P_ONNX, REPO, SOME_PT, SPACE, TERMS, VAE_CONFIG_PIN, VAE_PT

    assert len(REPO[1]) == 40 and len(SPACE[1]) == 40 and len(CODE[1]) == 40
    for name, size, sha in (DIT_PT, VAE_PT, SOME_PT, G2P_ONNX, VAE_CONFIG_PIN):
        assert size > 1_000 and len(sha) == 64, name
    assert set(CONVERT) == {DIT_PT[0], VAE_PT[0], SOME_PT[0]}
    # RMVPE's weights publish no licence: nothing named rmvpe is fetched, converted or expected
    assert not [name for name in dir(assets) if "RMVPE" in name]
    assert not [name for name in (*CONVERT, *FILES, *TERMS) if "rmvpe" in name.lower()]


def test_source_is_user_provisioned_at_the_pinned_commit() -> None:
    from arrietty.vendor_assets import VENDOR_SOURCES, bundled_vendor_source
    from arrietty.vendor_contracts import VENDOR_CONTRACTS

    source = VENDOR_SOURCES["yingmusic_singer_v1"]
    assert source.repository == "https://github.com/GiantAILab/YingMusic-Singer.git"
    assert source.revision == "6d7c453781cdaf286227ba7a51e79d57b19fad71"
    assert bundled_vendor_source("yingmusic_singer_v1") is None
    assert "thirdparty/LangSegment/LangSegment.py" not in VENDOR_CONTRACTS["yingmusic_singer_v1"].required_files


def test_langsegment_is_an_exact_declared_dependency() -> None:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    start = text.index("yingmusic_singer_v1 = [")
    end = text.index("\n]\n", start)
    extra = text[start:end]
    assert extra.count('"langsegment-backup==0.3.5.post1"') == 1
    assert extra.count('"py3langid==0.2.2"') == 1


def _config(**section):
    from arrietty.config_yingmusic_singer_v1 import YingMusicSingerV1Config

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant="yingmusic-singer-v1"),
                           dataset=SimpleNamespace(manifest_csv=None), yingmusic_singer_v1=YingMusicSingerV1Config(**section))


def test_config_validation(tmp_path: Path) -> None:
    from arrietty.config_yingmusic_singer_v1 import validate_yingmusic_singer_v1_config

    melody, midi, voice, other = tmp_path / "melody.wav", tmp_path / "song.mid", tmp_path / "voice.wav", tmp_path / "notes.txt"
    for path in (melody, midi, voice, other):
        path.write_bytes(b"")
    validate_yingmusic_singer_v1_config(_config(melody_path=melody, target_text="a", reference_path=voice, reference_text="c"))
    validate_yingmusic_singer_v1_config(_config(melody_path=midi, target_text="a", reference_path=voice, reference_text="c", pitch_shift=-3))
    with pytest.raises(ConfigError, match="melody_path and target_text"):
        validate_yingmusic_singer_v1_config(_config(target_text="a"))
    with pytest.raises(ConfigError, match="reference_path and reference_text"):
        validate_yingmusic_singer_v1_config(_config(melody_path=melody, target_text="a"))
    with pytest.raises(ConfigError, match="recording or a MIDI file"):
        validate_yingmusic_singer_v1_config(_config(melody_path=other, target_text="a", reference_path=voice, reference_text="c"))
    with pytest.raises(ConfigError, match="semitones"):
        validate_yingmusic_singer_v1_config(_config(melody_path=melody, target_text="a", reference_path=voice, reference_text="c", pitch_shift=20))
    with pytest.raises(ConfigError, match="sde_strength"):
        validate_yingmusic_singer_v1_config(_config(melody_path=melody, target_text="a", reference_path=voice, reference_text="c", sde_strength=2))


def test_manifest_needs_audio_and_lyrics(tmp_path: Path) -> None:
    from arrietty.training.yingmusic_singer_v1_data import read_items

    (tmp_path / "a.wav").write_bytes(b"")
    manifest = tmp_path / "m.csv"
    section = _config().yingmusic_singer_v1
    config = SimpleNamespace(yingmusic_singer_v1=section, dataset=SimpleNamespace(manifest_csv=manifest))
    manifest.write_text("audio_path,lyrics\na.wav,  你好   world \n", encoding="utf-8")
    assert read_items(config)[0]["lyrics"] == "你好 world"
    manifest.write_text("audio_path,lyrics\na.wav,\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="empty"):
        read_items(config)
    manifest.write_text("audio_path,text\na.wav,x\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="lacks the columns"):
        read_items(config)


def test_checkpoints_convert_weights_only_and_completely(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file

    from arrietty import yingmusic_singer_v1_assets as assets

    monkeypatch.setitem(assets.CONVERT, "some.pt", ("melody_extractor.safetensors", "state_dict", "model.model.", "midi_conform.", 2))
    checkpoint = tmp_path / "some.pt"
    torch.save({"state_dict": {"model.model.a": torch.ones(2), "model.model.b": torch.zeros(1)}}, str(checkpoint))
    assert assets.convert_checkpoint(checkpoint, tmp_path, "test") == 2
    assert set(load_file(str(tmp_path / "melody_extractor.safetensors"))) == {"midi_conform.a", "midi_conform.b"}
    torch.save({"state_dict": {"model.model.a": torch.ones(2), "optimizer.x": torch.ones(1)}}, str(checkpoint))
    with pytest.raises(RuntimeError, match="outside"):
        assets.convert_checkpoint(checkpoint, tmp_path, "test")
    torch.save({"state_dict": {"model.model.a": torch.ones(2)}}, str(checkpoint))
    with pytest.raises(RuntimeError, match="the pinned release has 2"):
        assets.convert_checkpoint(checkpoint, tmp_path, "test")


def test_activated_swaps_the_upstream_packages_and_restores_them(tmp_path: Path) -> None:
    from arrietty.training import yingmusic_singer_v1_runtime as runtime

    impostor, theirs, theirs_segment = types.ModuleType("singer"), types.ModuleType("singer"), types.ModuleType("LangSegment")
    sys.modules["singer"] = impostor
    try:
        upstream = SimpleNamespace(paths=[str(tmp_path / "src"), str(tmp_path)], modules={"singer": theirs, "LangSegment": theirs_segment})
        with runtime.activated(upstream):
            assert sys.modules["singer"] is theirs and sys.modules["LangSegment"] is theirs_segment
            assert sys.path[:2] == upstream.paths
        assert sys.modules["singer"] is impostor and "LangSegment" not in sys.modules
        assert str(tmp_path) not in sys.path
    finally:
        sys.modules.pop("singer", None)


def test_attention_replacement_matches_a_reference_computation() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.yingmusic_singer_v1_runtime import sdpa_attention

    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 5, 4, 8) for _ in range(3))
    out = sdpa_attention(q, k, v, k_lens=torch.tensor([5, 5]), dtype=torch.float16)
    weights = torch.softmax(q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2) / 8 ** 0.5, dim=-1)
    reference = (weights @ v.transpose(1, 2)).transpose(1, 2)
    assert out.dtype == torch.float32 and torch.allclose(out, reference, atol=1e-2)
    with pytest.raises(ConfigError, match="padded"):
        sdpa_attention(q, k, v, k_lens=torch.tensor([5, 3]))


def test_harvest_voicing_answers_extract_melodys_call() -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    pytest.importorskip("pyworld")
    from arrietty.training.yingmusic_singer_v1_runtime import HarvestVoicing, _NoRMVPE

    t = np.arange(16_000, dtype=np.float64) / 16_000
    phase = 2.0 * math.pi * 220.0 * t
    voiced_audio = sum(np.sin(harmonic * phase) / harmonic for harmonic in range(1, 13))
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, 320, endpoint=True))
    envelope = np.ones(voiced_audio.shape[0], dtype=np.float64)
    envelope[:320] = ramp
    envelope[-320:] = ramp[::-1]
    voiced_audio *= envelope
    voiced_audio *= 0.7 / float(np.max(np.abs(voiced_audio)))
    audio = np.concatenate([voiced_audio, np.zeros(16_000)]).astype(np.float32)
    f0 = HarvestVoicing("cpu").infer_from_audio(torch.from_numpy(audio)[None])
    assert f0.shape == (1, 201)  # RMVPE's grid: one frame per 160 samples, plus one
    voiced = f0[0] > 1
    assert voiced[10:90].all() and not voiced[120:].any()
    assert abs(float(f0[0, 20:80].median()) - 220.0) < 5.0
    with pytest.raises(ConfigError, match="16000 Hz"):
        HarvestVoicing("cpu").infer_from_audio(torch.from_numpy(audio)[None], sample_rate=44_100)
    with pytest.raises(ConfigError, match="not provisioned"):
        _NoRMVPE(model_path="rmvpe.pt")


def _synthetic_utils(torch):
    def mask_from_frac_lengths(lengths, fractions):
        masks = []
        for length, fraction in zip(lengths.tolist(), fractions.tolist()):
            width = max(1, min(length, round(length * fraction)))
            start = int(torch.randint(0, length - width + 1, (1,)).item())
            row = torch.zeros(length, dtype=torch.bool, device=lengths.device)
            row[start:start + width] = True
            masks.append(row)
        return torch.stack(masks)
    return SimpleNamespace(mask_from_frac_lengths=mask_from_frac_lengths)


def test_flow_matching_step_masks_the_prompt_and_scores_the_span() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training import yingmusic_singer_v1_runtime as runtime_module

    seen = {}

    def decoder(*, x, cond, text, time, melody, tags, mask, drop_audio_cond, drop_text, drop_melody, cache):
        seen.update(x=x, cond=cond, melody=melody, time=time, tags=tags, drops=(drop_audio_cond, drop_text, drop_melody))
        return torch.zeros_like(x)

    runtime = SimpleNamespace(device=torch.device("cpu"), upstream=SimpleNamespace(utils=_synthetic_utils(torch), paths=[], modules={}),
                              decoder=decoder)
    clip = {"x1": torch.randn(50, 64), "tokens": torch.ones(12, dtype=torch.long), "notes": torch.full((50,), 60, dtype=torch.long)}
    torch.manual_seed(0)
    terms = runtime_module.flow_matching_terms(runtime, clip, dropout=False)
    prompt = seen["cond"].abs().sum(-1)[0] > 0
    span = ~prompt
    assert 35 <= int(span.sum()) <= 50  # 70-100 % of 50 frames is the target
    assert torch.equal(seen["cond"][0, prompt], clip["x1"][prompt])
    assert bool((seen["melody"][0] == 60).all())  # notes cover prompt and target alike
    assert seen["drops"] == (False, False, False) and seen["tags"] == ["singing"]
    t = seen["time"][0]
    x0 = (seen["x"][0] - t * clip["x1"]) / (1 - t)
    assert torch.allclose(terms["mse"], ((clip["x1"] - x0)[span] ** 2).mean(), atol=1e-4)

    class Always:
        def random(self):
            return 0.0

    runtime_module.flow_matching_terms(runtime, clip, dropout=True, rng=Always())
    assert seen["drops"] == (True, True, True)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import yingmusic_singer_v1 as backend

    assert backend_attribute("yingmusic_singer_v1", "READINESS") is backend.READINESS
    assert backend.READINESS["non_commercial"] is True
    assert "SongBloom" in backend.READINESS["terms"]
