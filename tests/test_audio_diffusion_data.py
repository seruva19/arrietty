from pathlib import Path
from types import SimpleNamespace

from arrietty.training.audio_diffusion_data import AudioDiffusionDataset


def _config(manifest: Path, objective: str):
    return SimpleNamespace(
        dataset=SimpleNamespace(manifest_csv=manifest),
        trainer=SimpleNamespace(backend="tango2"),
        audio_diffusion=SimpleNamespace(
            duration_seconds=4, caption_column="caption", objective=objective,
            chosen_audio_column="chosen_audio_path", rejected_audio_column="rejected_audio_path",
        ),
    )


def test_tango_uses_its_own_audio_preprocessor(tmp_path: Path, monkeypatch) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"fixture")
    manifest = tmp_path / "data.csv"
    manifest.write_text("audio_path,caption\nclip.wav,piano\n")
    monkeypatch.setattr(
        "arrietty.training.audio_diffusion_data.extract_openmusic_features",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("unused preprocessing")),
    )
    row = AudioDiffusionDataset(_config(manifest, "sft"))[0]
    assert row == {"audio_path": str(audio), "caption": "piano"}


def test_tango_dpo_requires_only_the_chosen_and_rejected_pair(tmp_path: Path) -> None:
    for name in ("chosen.wav", "rejected.wav"):
        (tmp_path / name).write_bytes(b"fixture")
    manifest = tmp_path / "pairs.csv"
    manifest.write_text("chosen_audio_path,rejected_audio_path,caption\nchosen.wav,rejected.wav,piano\n")
    row = AudioDiffusionDataset(_config(manifest, "dpo"))[0]
    assert row == {
        "chosen_audio_path": str(tmp_path / "chosen.wav"),
        "rejected_audio_path": str(tmp_path / "rejected.wav"), "caption": "piano",
    }
