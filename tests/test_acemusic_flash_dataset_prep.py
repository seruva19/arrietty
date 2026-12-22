import csv
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
import yaml

import test_acemusic_flash as fixtures
from arrietty.config import ConfigError, load_run_config
from arrietty.training import acemusic_flash as flash
from arrietty.training import acemusic_flash_dataset_prep as prep
from arrietty.training import acemusic_flash_dit as dit


def song(seconds=6, rate=48000):
    time = np.arange(int(rate * seconds)) / rate
    chord = sum(np.sin(2 * np.pi * f * time) for f in (261.63, 329.63, 392))
    return (0.05 * chord * (1 + 2 * (time % 0.5 < 0.08))).astype("float32")


@pytest.fixture
def config(tmp_path):
    cfg = fixtures._config(tmp_path)
    section = cfg.acemusic_flash
    section.dataset_prep_input_dir = tmp_path / "raw"
    section.dataset_prep_input_dir.mkdir()
    section.dataset_prep_enabled = section.use_timing_context = True
    section.training_target = "dit"
    section.auto_captioner = "dsp"
    cfg.dataset.manifest_csv = None
    return cfg


def test_preparation_cache_and_training(config, tmp_path, monkeypatch):
    folder = config.acemusic_flash.dataset_prep_input_dir
    sf.write(folder / "silence.wav", np.zeros(480000), 48000)
    sf.write(folder / "song.wav", np.r_[np.zeros(48000), song(), np.zeros(24000)], 48000)
    words = folder / "song.txt"
    words.write_text("[Verse]\nhello")
    manifest = prep.prepare_acemusic_flash_dataset(config, run_dir=tmp_path)
    with manifest.open(encoding="utf-8", newline="") as stream:
        row, = csv.DictReader(stream)
    assert tuple(row) == prep.COLUMNS
    assert float(row["seconds_start"]) == 1 and float(row["seconds_total"]) == 7.5
    assert float(row["duration_seconds"]) == 6 and float(row["bpm"]) == pytest.approx(120, abs=3)
    assert row["key"] == "C major" and "stereo width" in row["caption"]
    assert row["lyrics"] == words.read_text()
    audio, rate = sf.read(manifest.parent / row["audio_path"], dtype="float32")
    assert rate == 48000 and audio.shape == (288000, 2)
    assert abs(prep.integrated_lufs(audio.T) + 14) < 1.5
    assert prep.true_peak(audio.T) <= 10 ** (-1 / 20) + 1e-3
    report = manifest.with_name("dataset_prep_report.json")
    assert json.loads(report.read_text())["chunks"] == 1
    modified = manifest.stat().st_mtime_ns
    with monkeypatch.context() as patch:
        patch.setattr(prep, "load_audio_48k_stereo", lambda *_: pytest.fail("unexpected cache miss"))
        captured = []
        patch.setattr(dit, "train_acemusic_flash_dit", lambda cfg, **kwargs: captured.append(cfg))
        flash.train_acemusic_flash(config, run_dir=tmp_path, log_event=None, update_metrics=None)
        assert captured[0].dataset.manifest_csv == manifest and config.dataset.manifest_csv is None
        assert manifest.stat().st_mtime_ns == modified
    payload = captured[0].to_dict()
    payload["acemusic_flash"].pop("dataset_prep_enabled")
    file = tmp_path / "prepared.yaml"
    file.write_text(yaml.safe_dump(payload), encoding="utf-8")
    loaded = load_run_config(file)
    item, = flash.read_acemusic_flash_rows(loaded)
    assert item.audio_path.is_file()
    prompt, _ = dit.format_dit_condition(item.caption, item.lyrics, 6, True, item.seconds_start, item.seconds_total)
    assert "seconds_start: 1" in prompt and "seconds_total: 7.5" in prompt
    words.write_text("changed")
    assert "changed" in prep.prepare_acemusic_flash_dataset(config, run_dir=tmp_path).read_text()


def test_k_weighting_and_intersample_peak():
    t = np.arange(96000) / 48000
    tone = np.tile(np.sin(2 * np.pi * 1000 * t), (2, 1))
    assert prep.integrated_lufs(tone) == pytest.approx(0, abs=0.1)
    assert prep.integrated_lufs(np.tile(np.sin(2 * np.pi * 30 * t), (2, 1))) < -6
    high = torch.tensor(np.tile(np.sin(2 * np.pi * 12000 * t + np.pi / 4), (2, 1)), dtype=torch.float32)
    assert prep.true_peak(high) > high.abs().max().item() + 0.2
    assert prep.true_peak(prep.normalize_loudness(high, -6, -6)) <= 10 ** (-6 / 20) + 1e-4


def test_chunk_snap_overlap_and_augmentations(config):
    section = config.acemusic_flash
    flux = np.zeros(7000)
    flux[[3070, 6140]] = 10
    flux[3072] = 4  # A weaker peak within the same attack.
    windows = list(prep.chunk_ranges(70 * prep.RATE, flux, section))
    assert windows[0][1] == windows[1][0] == 3070 * prep.HOP
    section.beat_aligned_chunking = False
    section.chunk_overlap_seconds = 1
    first, second, *_ = prep.chunk_ranges(70 * prep.RATE, flux, section)
    assert first[1] == round(30.72 * prep.RATE) and second[0] == first[1] - prep.RATE
    audio = torch.tensor([[0.1, -0.2], [-0.2, 0.4]])

    def augment():
        return prep.apply_safe_audio_augmentations(audio, phase_flip_prob=1, random_gain_db=3,
                                                   generator=torch.Generator().manual_seed(7))

    result = augment()
    assert torch.equal(result, augment()) and torch.equal(result[1], -2 * result[0])
    ratio = result / audio
    assert (ratio < 0).all() and (20 * ratio.abs().log10()).abs().max() <= 3


@pytest.mark.parametrize("field,name", [("stem_cleaner", "demucs"), ("stem_cleaner", "bs_roformer"),
                                        ("auto_lyrics", "faster_whisper"), ("auto_lyrics", "laion_music_whisper"),
                                        ("auto_captioner", "qwen2_audio"), ("aesthetics_filter", "audiobox")])
def test_missing_plugin(config, field, name, monkeypatch, tmp_path):
    section = config.acemusic_flash
    setattr(section, field, name)
    sf.write(section.dataset_prep_input_dir / "test.wav", song(), 48000)
    monkeypatch.setattr(prep.importlib, "import_module", lambda key: (_ for _ in ()).throw(ImportError(key)))
    with pytest.raises(ConfigError, match=name):
        prep.prepare_acemusic_flash_dataset(config, run_dir=tmp_path)


def test_agpl_and_hooks(config, tmp_path):
    section = config.acemusic_flash
    section.use_essentia_dsp = True
    with pytest.raises(ConfigError, match="AGPL"):
        prep.prepare_acemusic_flash_dataset(config, run_dir=tmp_path)
    section.use_essentia_dsp = False
    section.stem_cleaner, section.auto_lyrics, section.aesthetics_filter = "demucs", "faster_whisper", "audiobox"
    sf.write(section.dataset_prep_input_dir / "test.wav", song(rate=24000), 24000)
    hooks = dict(demucs=lambda x: x, faster_whisper=lambda x: "sung lyrics", audiobox_aesthetics=lambda x: 6)
    section.min_aesthetics_score = 7
    with pytest.raises(ConfigError, match="No chunks"):
        prep.prepare_acemusic_flash_dataset(config, run_dir=tmp_path, hooks=hooks)
    section.min_aesthetics_score = 5
    result = prep.prepare_acemusic_flash_dataset(config, run_dir=tmp_path, hooks=hooks)
    assert "sung lyrics" in Path(result).read_text()


def test_manifest_input_linear_resample_and_interior_silence(config, tmp_path, monkeypatch):
    from arrietty.training import acemusic_flash_edit as edit

    section = config.acemusic_flash
    section.dataset_prep_input_dir = None
    section.chunk_duration_seconds = 4
    section.beat_aligned_chunking = False
    section.auto_captioner = "none"
    section.min_chunk_seconds = 3
    from arrietty.data.manifest_paths import materialize_manifest_paths

    config.dataset.manifest_csv = tmp_path / "input.csv"
    config.dataset.manifest_csv.write_text(
        "audio_path,caption,lyrics,split\ntrack.wav,caption.txt,words.lrc,train\nmissing.wav,other,,test\n")
    (tmp_path / "caption.txt").write_text("pop")
    (tmp_path / "words.lrc").write_text("[00:00.00]first\n[00:04.00]gap\n[00:08.00]last")
    tone = song(4, 24000)
    sf.write(tmp_path / "track.wav", np.r_[tone, tone * 0, tone], 24000)

    def unavailable(*args):
        raise flash.MissingDependencyError("No scipy or torchaudio")

    monkeypatch.setattr(edit, "_load_audio", unavailable)
    report = materialize_manifest_paths(config, tmp_path / "managed")
    assert report["resolved_audio_paths"] == 1
    manifest = prep.prepare_acemusic_flash_dataset(config, run_dir=tmp_path)
    with manifest.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert [float(row["seconds_start"]) for row in rows] == [0, 8]
    assert [row["section"] for row in rows] == ["intro", "outro"]
    assert all(row["caption"] == "pop" for row in rows)
    assert [row["lyrics"] for row in rows] == ["first", "last"]


@pytest.mark.parametrize("key,value", [("chunk_overlap_seconds", 30.72), ("chunk_overlap_seconds", 30.71999), ("peak_ceiling_db", 1),
                                       ("target_lufs", -31), ("phase_flip_prob", True),
                                       ("stem_cleaner", "unknown"), ("random_gain_db", 7),
                                       ("untimed_lyrics_policy", "unknown")])
def test_bad_options(config, tmp_path, key, value):
    with pytest.raises(ConfigError, match=key):
        type(config.acemusic_flash).from_dict({key: value}, base_dir=tmp_path)


tiny_dit = fixtures.tiny_dit
small_encoder = fixtures.small_encoder


def test_prepared_audio_through_dit_cache(tiny_dit, small_encoder, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from safetensors.torch import load_file

    cfg = tiny_dit
    cfg.dataset.manifest_csv = None
    section = cfg.acemusic_flash
    section.dataset_prep_input_dir = tmp_path / "songs"
    section.dataset_prep_input_dir.mkdir()
    section.dataset_prep_enabled = section.use_timing_context = True
    section.min_chunk_seconds = 1
    section.use_closed_loop_encoder = False
    section.audio_tokenizer_path = tmp_path / "tokenizer"
    section.audio_tokenizer_path.touch()
    section.spec_encoder_path = tmp_path / "encoder.safetensors"
    small_encoder.save_weights(section.spec_encoder_path)
    sf.write(section.dataset_prep_input_dir / "music.wav", np.r_[np.zeros(24000), song(1)], 48000)
    raw = tmp_path / "raw.yaml"
    raw.write_text(yaml.safe_dump(cfg.to_dict()), encoding="utf-8")
    loaded = load_run_config(raw)
    loaded.dataset.manifest_csv = prep.prepare_acemusic_flash_dataset(loaded, run_dir=tmp_path)
    rows = flash.read_acemusic_flash_rows(loaded)
    tokenizer = SimpleNamespace(tokenize_file=lambda path, **kw: np.arange(25))
    monkeypatch.setattr(dit, "AceMusicFlashAudioTokenizer", lambda *a, **k: tokenizer)

    def encode(caption, lyrics, duration, timing, start, total):
        assert timing and (start, total, duration) == (0.5, 1.5, 1)
        return (torch.ones(1, 3, 16, dtype=torch.bfloat16), torch.ones(1, 2, 16, dtype=torch.bfloat16))

    monkeypatch.setattr(dit, "_load_text", lambda *a: encode)
    file, = dit.prepare_dit_cache(loaded, rows, tmp_path, torch.device("cpu"), torch.float32, lambda *a: None)
    assert load_file(file)["latents"].shape == (25, 128)


def test_managed_manifest_protected(config, tmp_path):
    from arrietty.data.manifest_paths import materialize_manifest_paths

    section = config.acemusic_flash
    section.dataset_prep_input_dir = None
    section.dataset_prep_output_dir = tmp_path
    source = config.dataset.manifest_csv = tmp_path / "manifest.csv"
    original = b"audio_path,split,metadata\r\nsong.wav,train,unique\r\nabsent.wav,test,other\r\n"
    source.write_bytes(original)
    sf.write(tmp_path / "song.wav", song(), 48000)
    run = tmp_path / "managed"
    materialize_manifest_paths(config, run)
    assert config.dataset.manifest_csv == run / "dataset.resolved.csv"
    assert "_source_manifest" not in config.to_dict()["acemusic_flash"]
    with pytest.raises(ConfigError, match="overwrite"):
        flash.train_acemusic_flash(config, run_dir=run, log_event=None, update_metrics=None)
    assert source.read_bytes() == original
    assert not list(tmp_path.glob("*.json"))


def test_chunk_guard(config):
    section = config.acemusic_flash
    section.chunk_overlap_seconds = 29.72
    with pytest.raises(ConfigError, match="10000"):
        next(prep.chunk_ranges(11000 * prep.RATE, np.zeros(2), section))
    section.chunk_overlap_seconds = 30.71999
    with pytest.raises(ConfigError, match="stride"):
        next(prep.chunk_ranges(60 * prep.RATE, np.zeros(2), section))


def test_dc_and_untimed_lyrics(config, tmp_path):
    section = config.acemusic_flash
    section.chunk_duration_seconds = 4
    section.min_chunk_seconds = 2
    section.beat_aligned_chunking = False
    path = section.dataset_prep_input_dir / "dc.wav"
    sf.write(path, np.full(8 * prep.RATE, 0.1), prep.RATE, subtype="FLOAT")
    with pytest.raises(ConfigError, match="No chunks"):
        prep.prepare_acemusic_flash_dataset(config, run_dir=tmp_path)
    tone = np.sin(np.arange(8 * prep.RATE) * 2 * np.pi * 440 / prep.RATE) * 0.05
    sf.write(path, np.stack((tone + 0.1, tone - 0.2), 1), prep.RATE, subtype="FLOAT")
    path.with_suffix(".txt").write_text("full song")
    assert "untimed_lyrics_policy" not in config.to_dict()["acemusic_flash"]
    with pytest.raises(ConfigError, match=r"dc.wav.*untimed vocal lyrics.*\.lrc.*auto_lyrics.*one chunk.*untimed_lyrics_policy.*omit.*duplicate"):
        prep.prepare_acemusic_flash_dataset(config, run_dir=tmp_path)
    section.untimed_lyrics_policy = "omit"
    manifest = prep.prepare_acemusic_flash_dataset(config, run_dir=tmp_path)
    with manifest.open() as stream:
        first, last = csv.DictReader(stream)
    for row in (first, last):
        assert not row["lyrics"]
        samples, _ = sf.read(manifest.parent / row["audio_path"])
        assert abs(samples.mean(0)).max() < 1e-6 and samples.std() > 0.01


@pytest.mark.parametrize("lyrics,policy,auto,expected", [
    ("", "error", "none", ""),
    ("[Instrumental]", "error", "none", "[Instrumental]"),
    ("full song", "duplicate", "none", "full song"),
    ("full song", "error", "faster_whisper", "transcribed"),
])
def test_split_track_lyrics(config, tmp_path, lyrics, policy, auto, expected):
    section = config.acemusic_flash
    section.chunk_duration_seconds = 4
    section.beat_aligned_chunking = False
    section.untimed_lyrics_policy = policy
    section.auto_lyrics = auto
    path = section.dataset_prep_input_dir / "track.wav"
    sf.write(path, song(8), prep.RATE)
    path.with_suffix(".txt").write_text(lyrics)
    hooks = {"faster_whisper": lambda audio: "transcribed"} if auto != "none" else None
    manifest = prep.prepare_acemusic_flash_dataset(config, run_dir=tmp_path, hooks=hooks)
    with manifest.open() as stream:
        assert [row["lyrics"] for row in csv.DictReader(stream)] == [expected, expected]


def test_local_adapters_and_cache_identity(config, tmp_path, monkeypatch):
    import sys
    from types import ModuleType

    section = config.acemusic_flash
    section.stem_cleaner = "bs_roformer"
    section.auto_lyrics = "laion_music_whisper"
    section.auto_captioner = "qwen2_audio"
    sf.write(section.dataset_prep_input_dir / "song.wav", song(), prep.RATE)

    def clean(audio):
        assert audio.shape == (2, 6 * prep.RATE) and audio.dtype == torch.float32 and not audio.is_cuda
        return audio

    for name, method, callback in [(section.stem_cleaner, "clean", clean),
                                   (section.auto_lyrics, "transcribe", lambda audio: "words"),
                                   (section.auto_captioner, "caption", lambda audio: "jazz")]:
        module = ModuleType(name)
        setattr(module, method, callback)
        monkeypatch.setitem(sys.modules, name, module)

    def prepare(hooks=None):
        manifest = prep.prepare_acemusic_flash_dataset(config, run_dir=tmp_path, hooks=hooks)
        with manifest.open() as stream:
            row, = csv.DictReader(stream)
        assert row["lyrics"] == "words" and row["caption"] == "jazz"
        return manifest.parent / row["audio_path"]

    first = prepare()
    module.MODEL_ID = "changed"
    second = prepare()
    hooks = {"bs_roformer": clean}
    assert len({first, second, prepare(hooks), prepare(hooks)}) == 4
    assert prepare() == second
    section.stem_cleaner = "demucs"
    monkeypatch.setitem(sys.modules, "demucs", ModuleType("demucs"))
    monkeypatch.setenv("DEMUCS_REPO", str(tmp_path / "a"))
    identity = prep._plugin_identity(section, {})
    monkeypatch.setenv("DEMUCS_REPO", str(tmp_path / "b"))
    assert identity != prep._plugin_identity(section, {})
