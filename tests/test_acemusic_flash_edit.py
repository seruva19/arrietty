import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

import test_acemusic_flash as fixtures

from arrietty.config import ConfigError, load_run_config
from arrietty.config_acemusic_flash import AceMusicFlashConfig, EDIT_FIELDS, PREP_FIELDS
from arrietty.training import acemusic_flash_edit as edit
from arrietty.training.acemusic_flash_sampler import sample_dit_flow

tiny_dit = fixtures.tiny_dit
small_encoder = fixtures.small_encoder
FOLDER = Path(__file__).parents[1] / "configs/acemusic_flash"


@pytest.fixture
def section(tmp_path):
    source = tmp_path / "source.wav"
    samples = np.sin(np.arange(96000) * 2 * np.pi * 220 / 48000).astype("float32")
    sf.write(source, np.stack((0.3 * samples, 0.1 * samples), 1), 48000, subtype="FLOAT")
    return AceMusicFlashConfig(source_audio_path=source, context_window_seconds=0.4,
                               crossfade_seconds=0.08, extend_at_seconds=1.2, extend_duration_seconds=0.4,
                               repaint_start_seconds=0.8, repaint_end_seconds=1.2)


def test_extend(section):
    section.edit_mode = "retake_extend"
    window = edit.prepare_edit(section)
    assert window.frames == 20

    def encoder(wave):
        assert torch.equal(wave, window.source[:, 38400:57600])
        return torch.ones(10, 128)

    noise = torch.randn(1, 20, 128)
    latent = sample_dit_flow(lambda x, t: torch.full_like(x, 0.2), steps=3,
                             **window.conditioning(noise, window.encode(encoder)))
    torch.testing.assert_close(latent[:, :10], torch.ones_like(latent[:, :10]))
    torch.testing.assert_close(latent[:, 10:], noise[:, 10:] - 0.2)
    result = window.stitch(np.full((38400, 2), 1.4))
    assert result.shape == (76800, 2) and np.isfinite(result).all() and np.abs(result).max() <= 0.990001
    np.testing.assert_array_equal(result[:53760], window.source.T[:53760])
    assert np.abs(np.diff(result, axis=0)).max() < 0.012
    for invalid in (0, 3):
        section.extend_at_seconds = invalid
        with pytest.raises(ConfigError, match="extend_at_seconds"):
            edit.prepare_edit(section)


@pytest.mark.parametrize("solver", ["euler", "midpoint", "heun", "ab3", "sde", "dpmpp_2m"])
def test_repaint_every_evaluation(section, solver):
    section.edit_mode = "repaint"
    window = edit.prepare_edit(section)
    noise = torch.randn(1, window.frames, 128)
    reference = torch.ones_like(noise[0])
    outside = torch.arange(window.frames)
    outside = (outside < 10) | (outside >= 20)

    def velocity(value, t):
        expected = reference[None] * (1 - t) + noise * t
        torch.testing.assert_close(value[:, outside], expected[:, outside])
        return torch.ones_like(value)

    result = sample_dit_flow(velocity, solver=solver, steps=4, cfg_scale=2, unconditional=velocity,
                             apg_enabled=True, **window.conditioning(noise, reference))
    torch.testing.assert_close(result[0, outside], reference[outside])
    assert not torch.equal(result[0, 15], reference[15])
    audio = window.stitch(np.full((window.frames * edit.HOP, 2), -0.5))
    source = window.source.T.numpy()
    np.testing.assert_array_equal(audio[:38400], source[:38400])
    np.testing.assert_array_equal(audio[57600:], source[57600:])
    assert np.all(audio[45000:53000] == -0.5)
    assert np.isfinite(audio).all() and np.max(np.abs(audio)) <= 1
    assert np.abs(np.diff(audio, axis=0)).max() < 0.012


@pytest.mark.parametrize("start,end", [(-1, 1), (1, 1), (1, 0.5), (1, 3)])
def test_bad_repaint(section, start, end):
    section.edit_mode = "repaint"
    section.repaint_start_seconds, section.repaint_end_seconds = start, end
    with pytest.raises(ConfigError, match="repaint"):
        edit.prepare_edit(section)


def test_cover_and_blueprint(section):
    blueprint = edit.parse_musical_blueprint("""
title: Dawn
style: Folk
key: Am
bpm: 120
time_signature: 4/4
chords: [Am, F, C, G]
sections:
  - {name: Intro, bars: 4}
  - {name: Verse, lyrics: Awake, chords: Dm G}
""")
    compiled = edit.compile_blueprint_conditioning(blueprint)
    for value in ("Dawn", "Folk", "120 BPM", "Am", "4/4", "Am F C G", "Intro 4 bars", "Dm G"):
        assert value in compiled["style_prompt"]
    assert compiled["lyrics"] == "[Intro]\n[Verse]\nAwake"
    abc = "X:1\nT:Dawn\nM:3/4\nQ:1/4=90\nK:C\nC D E |"
    parsed = edit.parse_musical_blueprint(abc)
    assert parsed["bpm"] == 90 and parsed["key"] == "C" and parsed["time_signature"] == "3/4"
    assert edit.compile_blueprint_conditioning(parsed)["abc"] == abc
    assert edit.parse_musical_blueprint(abc.replace("1/4=90", "1/8=120"))["bpm"] == 60
    assert compiled["metadata"] == dict(bpm=120, timesignature="4", keyscale="A minor")
    assert edit.compile_blueprint_conditioning({"sections": [{"name": "Intro"}]}, lyrics="song")["lyrics"] == "song"


@pytest.mark.parametrize("solver", ["ab3", "euler", "midpoint", "heun", "dpmpp_2m", "sde"])
def test_cover(section, solver):
    section.edit_mode = "cover"
    window = edit.prepare_edit(section)
    noise = torch.zeros(1, window.frames, 128)
    calls = []

    def velocity(value, time):
        calls.append((value.clone(), time))
        return torch.ones_like(value)

    latent = sample_dit_flow(velocity, steps=3, solver=solver,
                             **window.conditioning(noise, torch.ones_like(noise[0])))
    assert calls[0][1] == pytest.approx(0.6) and all(0 <= t <= 0.6 for _, t in calls)
    if solver == "heun":
        assert calls[-1][1] == 0
    torch.testing.assert_close(calls[0][0], torch.full_like(noise, 0.4))
    assert torch.isfinite(latent).all()
    if solver != "sde":
        torch.testing.assert_close(latent, torch.full_like(noise, -0.2))


@pytest.mark.parametrize("name,kind,target", [("inference-edit-cover", "edit", "inference"),
                                              ("dataset-prep-lora", "dataset_prep", "trainer")])
def test_optional_graph(tmp_path, name, kind, target):
    from arrietty.graph_catalog import _node_type_map
    from arrietty.graph_compile import compile_graph_spec

    specs = _node_type_map(tmp_path)
    assert specs["acemusic_flash_" + kind]["backend"] == "acemusic_flash"
    port = next(p for p in specs[target + "_acemusic_flash"]["inputs"] if p["key"] == "acemusic_" + kind)
    assert port["required"] is False and port["allowed_source_backends"] == ["acemusic_flash"]
    graph = json.loads((FOLDER / f"workflow-{name}.json").read_text())
    config = compile_graph_spec(graph, project_root=tmp_path).config
    section = config.acemusic_flash
    assert not section.peft_enabled
    if kind == "edit":
        assert section.edit_mode == "cover" and section.source_audio_path.name == "source.wav"
    else:
        assert section.dataset_prep_enabled and section.training_target == "dit"
        assert config.dataset.manifest_csv is None and not config.dataset.preprocess_steps
        assert section.dataset_prep_input_dir == tmp_path / "datasets/raw"
    assert AceMusicFlashConfig.from_dict(config.to_dict()["acemusic_flash"], base_dir=tmp_path) == section


def test_legacy_serialization(tmp_path):
    from arrietty.graph_compile import compile_graph_spec

    for path in sorted(FOLDER.glob("*")):
        if path.stem in ("workflow-inference-edit-cover", "workflow-dataset-prep-lora"):
            continue
        if path.suffix == ".yaml":
            cfg = load_run_config(path)
        else:
            cfg = compile_graph_spec(json.loads(path.read_text()), project_root=tmp_path).config
        before = cfg.to_dict()
        defaults = {k: spec.default for k, spec in (EDIT_FIELDS | PREP_FIELDS).items()}
        assert defaults.keys().isdisjoint(before["acemusic_flash"]), path
        cfg.acemusic_flash = AceMusicFlashConfig.from_dict({**before["acemusic_flash"], **defaults}, base_dir=tmp_path)
        assert yaml.safe_dump(cfg.to_dict(), sort_keys=False) == yaml.safe_dump(before, sort_keys=False), path


@pytest.mark.parametrize("mode", ["repaint", "cover", "retake_extend"])
def test_generate_with_encoder_and_native_dit(mode, tmp_path, monkeypatch, tiny_dit, small_encoder):
    import sys
    from types import SimpleNamespace
    from arrietty.training import acemusic_flash_dit as dit

    cfg = tiny_dit
    cfg.trainer.device, cfg.trainer.precision = "cpu", "fp32"
    cfg.run_mode = "generate"
    cfg.eval.audio_output = tmp_path / "audio-out"
    cfg.acemusic_flash.dit_steps = 15
    section = cfg.acemusic_flash
    section.source_audio_path = tmp_path / "source.wav"
    section.edit_mode = mode
    section.spec_encoder_path = tmp_path / "encoder"
    section.spec_encoder_path.write_bytes(b"fixture")
    section.repaint_start_seconds, section.repaint_end_seconds = 0.04, 0.16
    section.extend_at_seconds, section.extend_duration_seconds = 0.12, 0.08
    section.apg_enabled, section.cfg_scale = True, 2
    source = np.random.default_rng(42).normal(0, 0.05, (9600, 2)).astype("float32")
    sf.write(section.source_audio_path, source, 48000, subtype="FLOAT")
    monkeypatch.setattr(edit, "load_ace_spec_encoder_v2", lambda *a, **k: small_encoder)
    monkeypatch.setattr(dit, "_load_text", lambda *a: lambda *a, **k: (torch.ones(1, 2, 16), torch.ones(1, 3, 16)))

    class Decoder:
        def __init__(self, path, device):
            pass

        def decode(self, value):
            assert value.shape == (5, 128)
            return value[:, :2].repeat_interleave(1920, 0)

    monkeypatch.setitem(sys.modules, "acemusic.backend.pytorch.audio_decoder",
                        SimpleNamespace(AceMusicFlashAudioDecoder=Decoder))
    monkeypatch.setitem(sys.modules, "acemusic.lm.conditions",
                        SimpleNamespace(Condition=SimpleNamespace, format_condition=lambda c: ("prompt", "lyrics")))
    if mode == "cover":
        section.blueprint_yaml = "bpm: 104\nkey: Am\ntime_signature: 3/4\nsections: [{name: Verse, bars: 8}]"
        cfg.eval.lyrics = "preserved"
        for count in (2, 8):
            with pytest.raises(ConfigError, match=rf"{count} music tokens for 5 edit latent frames"):
                fixtures._check_generation(cfg, tmp_path / str(count), monkeypatch, "base", section.dit_dir.parent,
                                           render=True, music_tokens=range(count))
    options = fixtures._check_generation(cfg, tmp_path, monkeypatch, "base", section.dit_dir.parent,
                                         render=True, music_tokens=range(3 if mode == "cover" else 5))
    if mode == "cover":
        assert options["lyrics"] == "preserved" and options["bpm"] == 104
        assert options["keyscale"] == "A minor" and options["timesignature"] == "3"
    audio, rate = sf.read(cfg.eval.audio_output / "acemusic-flash.wav", dtype="float32")
    assert audio.shape == source.shape and rate == 48000
    assert np.isfinite(audio).all() and np.abs(audio).max() < 1
    if mode == "repaint":
        np.testing.assert_array_equal(audio[:1920], source[:1920])
        np.testing.assert_array_equal(audio[-1920:], source[-1920:])
    assert not np.array_equal(audio, source)


@pytest.mark.parametrize("mode", ["retake_extend", "repaint"])
def test_full_scale_non_aligned_boundaries(section, mode):
    section.edit_mode = mode
    section.context_window_seconds = 0.401
    section.extend_at_seconds = section.repaint_start_seconds = 0.813
    section.repaint_end_seconds = 1.231
    window = edit.prepare_edit(section)
    window.source[0].fill_(1)
    window.source[1].fill_(0.98)
    original = window.source.T.numpy()
    decoded = np.full((window.frames * edit.HOP, 2), 2, dtype="float32")
    result = window.stitch(decoded)
    begin = window.start
    if mode == "retake_extend":
        assert window.padding == edit.HOP - 48
        begin -= window.fade
        assert len(result) == window.end
    else:
        np.testing.assert_array_equal(result[window.end - 1:], original[window.end - 1:])
    np.testing.assert_array_equal(result[:begin + 1], original[:begin + 1])
    assert result[window.start + window.fade].max() <= np.float32(0.99)
    assert result.max() <= 1


def test_edit_encoder_preflight(tmp_path):
    from arrietty.acemusic_flash_assets import missing_acemusic_flash_assets
    from arrietty.training.acemusic_flash import _validate_generation_assets

    cfg = fixtures._config(tmp_path, run_mode="generate")
    fixtures._write_assets(cfg)
    cfg.acemusic_flash.edit_mode = "cover"
    assert any("spec encoder" in name for name in missing_acemusic_flash_assets(cfg))
    with pytest.raises(ConfigError, match="spec_encoder_path"):
        _validate_generation_assets(cfg)


def test_edit_duration_limit(tmp_path, monkeypatch, section):
    from types import SimpleNamespace
    from arrietty.training.acemusic_flash import generate_acemusic_flash

    cfg = fixtures._config(tmp_path, run_mode="generate")
    cfg.acemusic_flash.edit_mode = "cover"
    cfg.acemusic_flash.source_audio_path = section.source_audio_path
    monkeypatch.setattr(edit, "prepare_edit", lambda section: SimpleNamespace(frames=15001))
    with pytest.raises(ConfigError, match="600"):
        generate_acemusic_flash(cfg, run_dir=tmp_path, log_event=None, update_metrics=None)
