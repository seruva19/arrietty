"""Tests for the MLP Singer backend.

Pinned here: the reviewed vendored front-end running on current librosa, the one-class allowance that converts the
training checkpoint, the agreement between the acoustic model's mels and the vocoder's, and upstream's alignment rules
on Arrietty's original synthetic example. None of it needs the checkpoints.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "MLPSinger"
EXAMPLE = ROOT / "vendor" / "ArriettyExamples"


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.mlp_singer_assets import ACOUSTIC_PIN, ACOUSTIC_REPO, VOCODER_FILES, VOCODER_REPO

    assert len(ACOUSTIC_REPO[1]) == 40 and len(VOCODER_REPO[1]) == 40
    assert ACOUSTIC_PIN[0] > 90_000_000 and len(ACOUSTIC_PIN[1]) == 64
    assert set(VOCODER_FILES) == {"config.json", "g_02500000"}
    assert all(len(file_id) > 20 and len(sha) == 64 for file_id, _, sha in VOCODER_FILES.values())


def test_the_mels_the_model_predicts_are_the_mels_the_vocoder_reads() -> None:
    from arrietty.config_mlp_singer import MODEL_CONFIG, PREPROCESS_CONFIG

    assert MODEL_CONFIG["mel_dim"] == PREPROCESS_CONFIG["n_mel_channels"] == 80
    # HiFi-GAN universal V1: 22050 Hz, hop 256, win 1024, fmin 0, fmax 8000, 80 mels
    assert (PREPROCESS_CONFIG["sampling_rate"], PREPROCESS_CONFIG["hop_length"], PREPROCESS_CONFIG["win_length"],
            PREPROCESS_CONFIG["mel_fmin"], PREPROCESS_CONFIG["mel_fmax"]) == (22050, 256, 1024, 0.0, 8000.0)


def test_vendored_files_are_the_reviewed_copies() -> None:
    expected = {
        "model/core.py": "83a5a2c82cf911c58c671abd27099d9e312a9983f4dc5b80193ce01b4ff2c71b",
        "data/preprocess.py": "647fbb2939314738051453d02bae4a8ed44cec0356cc216039b07a4a067c8d56",
        "data/dsp/stft.py": "8cc4242bbcd69c3b4ba7eef02a802b8f2b730ae319dcadb8380df91360d4158b",
        "hifi-gan/models.py": "6b2c446e551fa3f0855cf02d4c4dc178d7046aa6f3cda2b42321658b281673b2",
    }
    for name, sha in expected.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == sha, name


def test_the_reviewed_front_end_runs_on_current_librosa_and_aligns_the_example() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("librosa")
    pytest.importorskip("mido")
    pytest.importorskip("matplotlib")
    from arrietty.training.mlp_singer_runtime import load_vendor, preprocessor

    upstream = load_vendor(VENDOR)
    frontend = preprocessor(upstream)
    notes, phonemes, mel = frontend(str(EXAMPLE / "synthetic_phrase.mid"), str(EXAMPLE / "synthetic_phrase.txt"),
                                    str(EXAMPLE / "synthetic_phrase.wav"))
    assert mel.shape[1] == 80 and abs(len(notes) - len(mel)) <= 2
    assert int(notes.max()) <= 25 and int(notes.min()) >= 0 and int(phonemes.max()) < 47
    assert float(mel.max()) <= 5 and float(mel.min()) >= -11.6  # log(clamp(x, 1e-5)) floor is -11.51
    # the generic names the trees use must not leak into the process
    import sys

    assert not {"model", "data", "models", "utils"} & set(sys.modules)


def test_lyrics_preserve_utf8_and_reject_invalid_bytes(tmp_path: Path, monkeypatch) -> None:
    from arrietty.training.mlp_singer_runtime import load_vendor

    frontend = load_vendor(VENDOR).preprocess
    monkeypatch.setattr(frontend, "encode", lambda text: [text])
    lyrics = tmp_path / "lyrics.txt"
    lyrics.write_text("반짝반짝\n", encoding="utf-8")
    assert frontend.get_phonemes(lyrics) == ["반짝반짝"]
    lyrics.write_bytes(b"\xff\n")
    with pytest.raises(UnicodeDecodeError):
        frontend.get_phonemes(lyrics)


def test_a_lyric_that_does_not_match_the_melody_is_a_readable_error(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("mido")
    from arrietty.training.mlp_singer_data import prepare_song
    from arrietty.training.mlp_singer_runtime import load_vendor, preprocessor

    lyrics = tmp_path / "short.txt"
    lyrics.write_text("반짝반짝\n", encoding="utf-8")
    frontend = preprocessor(load_vendor(VENDOR))
    with pytest.raises(ConfigError, match="one MIDI note"):
        prepare_song(frontend, {"midi": EXAMPLE / "synthetic_phrase.mid", "lyrics": lyrics, "audio": EXAMPLE / "synthetic_phrase.wav"})


def test_the_checkpoint_conversion_allows_exactly_the_trainer_monitor(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    import pickle

    import sys
    import types

    from arrietty import mlp_singer_assets as assets

    def pickled_with(module_name: str, class_name: str, path: Path) -> None:
        # Write a checkpoint that references `module_name.class_name`, as upstream's trainer did, then make that
        # module unimportable again - exactly the situation the converter meets.
        module = types.ModuleType(module_name)
        cls = type(class_name, (), {"__module__": module_name})
        setattr(module, class_name, cls)
        sys.modules[module_name] = module
        try:
            torch.save({"epoch": 1, "model": {"proj.weight": torch.ones(2, 2)}, "extra": cls()}, str(path))
        finally:
            del sys.modules[module_name]

    pickled_with("utils", "EarlyStopMonitor", tmp_path / "model.pt")
    assert assets.convert_acoustic(tmp_path / "model.pt", tmp_path / "out.safetensors") == 1

    pickled_with("strangers", "Payload", tmp_path / "bad.pt")
    with pytest.raises(pickle.UnpicklingError):
        assets.convert_acoustic(tmp_path / "bad.pt", tmp_path / "bad.safetensors")


def test_chunked_prediction_pads_to_whole_windows_and_trims() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.mlp_singer_runtime import chunked_mel

    seen = []

    def model(pitch, text):
        seen.append(tuple(pitch.shape))
        return torch.zeros(pitch.shape[0], pitch.shape[1], 80)

    mel = chunked_mel(model, torch.ones(400, dtype=torch.long), torch.ones(400, dtype=torch.long), torch.device("cpu"))
    assert seen == [(3, 192)] and tuple(mel.shape) == (400, 80)


def test_config_validation(tmp_path: Path) -> None:
    from arrietty.config_mlp_singer import MLPSingerConfig, validate_mlp_singer_config

    config = SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant="mlp-singer-csd"),
                             dataset=SimpleNamespace(manifest_csv=None), mlp_singer=MLPSingerConfig())
    validate_mlp_singer_config(config)
    config.mlp_singer.midi_path = tmp_path / "absent.mid"
    with pytest.raises(ConfigError, match="does not exist"):
        validate_mlp_singer_config(config)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import mlp_singer as backend

    assert backend.ADAPTER_TARGETS == "fc1,fc2"
    assert backend_attribute("mlp_singer", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/mlp_singer.py", "src/arrietty/configs/mlp_singer.py", "src/arrietty/assets/mlp_singer.py",
                 "src/arrietty/training/mlp_singer.py", "src/arrietty/training/mlp_singer_data.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
