"""Tests for the StyleSinger backend.

Pinned here: the vendored tree imports without leaking its generic package names (`utils`, `modules`, `data_gen`) or losing
to installed ones, lazy imports resolve while it is activated, the score and alignment handling restated from upstream,
and every downloaded file's digest. None of it needs the checkpoints.
"""

from __future__ import annotations

import hashlib
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "StyleSinger"


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.stylesinger_assets import ACOUSTIC, CODE, EMOTION, REPO, VOCODER, VOCODER_CONFIG_PIN

    assert len(REPO[1]) == 40 and len(CODE[1]) == 40
    for _, size, sha in (ACOUSTIC, EMOTION, VOCODER, VOCODER_CONFIG_PIN):
        assert size > 1_000 and len(sha) == 64


def test_vendored_files_are_the_upstream_copies() -> None:
    expected = {
        "LICENSE": "5f0c9f1adfe17e12017cf8a1ed0633e43b60163d51e9901993c081c8496f69ca",
        "ZH_checkpoint_phone_set.json": "9f50b0e95ca22455d1015e23e339ac3f7e938e3a51ba0d63b11e67c2b04e7515",
    }
    for name, sha in expected.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == sha, name
    assert not (VENDOR / "tasks").exists() and not (VENDOR / "inference").exists()


def _config(**section):
    from arrietty.config_stylesinger import StyleSingerConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant="stylesinger-zh"),
                           dataset=SimpleNamespace(manifest_csv=None), stylesinger=StyleSingerConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_stylesinger import validate_stylesinger_config

    validate_stylesinger_config(_config(phones="n i", notes="60 60", note_durations="0.5 0.5", note_types="2 2"))
    with pytest.raises(ConfigError, match="parselmouth"):
        validate_stylesinger_config(_config(f0_extractor="parselmouth"))
    with pytest.raises(ConfigError, match="one entry per phone"):
        validate_stylesinger_config(_config(phones="n i", notes="60"))
    with pytest.raises(ConfigError, match="pitch_shift"):
        validate_stylesinger_config(_config(pitch_shift=30))


def test_gtsinger_phones_map_to_the_checkpoint_set_and_scores_are_checked() -> None:
    import json

    from arrietty.training.stylesinger_data import checkpoint_phone, parse_score

    known = json.loads((VENDOR / "ZH_checkpoint_phone_set.json").read_text(encoding="utf-8"))
    assert [checkpoint_phone(p) for p in ("l_zh", "<AP>", "<SP>", "breathe")] == ["l", "breathe", "_NONE", "breathe"]
    score = parse_score("l_zh i_zh <AP>", "60 60 0", "0.5 0.5 0.2", "2 3 1", known, "row", phone_durations="0.1 0.4 0.2", pitch_shift=5)
    assert score["phones"] == ["l", "i", "breathe"] and score["notes"] == [65, 65, 0]
    with pytest.raises(ConfigError, match="phone set"):
        parse_score("l_en", "60", "0.5", "2", known, "row")
    with pytest.raises(ConfigError, match="note types"):
        parse_score("l", "60", "0.5", "4", known, "row")
    with pytest.raises(ConfigError, match="MIDI"):
        parse_score("l", "98", "0.5", "2", known, "row", pitch_shift=5)


def test_frame_alignment_follows_upstream_rounding() -> None:
    pytest.importorskip("numpy")
    from arrietty.training.stylesinger_data import frame_phones

    # 48 kHz, hop 256: 187.5 frames per second
    mel2ph = frame_phones([0.1, 0.2], 60)
    assert mel2ph[:19].tolist() == [1] * 19 and mel2ph[19:56].tolist() == [2] * 37 and mel2ph[56:].tolist() == [0] * 4


def test_collate_pads_with_zeros() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.stylesinger_data import collate

    def clip(frames, phones):
        return {"tokens": torch.ones(phones, dtype=torch.long), "mel": torch.ones(frames, 80), "mel2ph": torch.ones(frames, dtype=torch.long),
                "f0": torch.ones(frames), "uv": torch.ones(frames), "notes": torch.ones(phones, dtype=torch.long),
                "note_durs": torch.ones(phones), "note_types": torch.ones(phones, dtype=torch.long),
                "spk_embed": torch.ones(256), "emo_embed": torch.ones(256)}

    batch = collate([clip(10, 3), clip(6, 5)], "cpu")
    assert batch["mels"].shape == (2, 10, 80) and float(batch["mels"][1, 6:].abs().sum()) == 0.0
    assert batch["txt_tokens"].tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]] and batch["spk_embed"].shape == (2, 256)


def test_the_tree_imports_without_leaking_its_package_names(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    for name in ("einops", "librosa", "pyloudnorm", "six", "yaml", "matplotlib", "chardet", "skimage", "webrtcvad", "scipy"):
        pytest.importorskip(name)
    from arrietty.training import stylesinger_runtime as runtime

    impostor = types.ModuleType("utils")
    impostor.__file__ = str(tmp_path / "utils" / "__init__.py")
    sys.modules["utils"] = impostor
    try:
        runtime._LOADED.clear()
        upstream = runtime.load_vendor(VENDOR)
        assert upstream.StyleSinger.__module__ == "modules.StyleSinger.stylesinger"
        assert sys.modules["utils"] is impostor and "modules" not in sys.modules and "data_gen" not in sys.modules
        assert upstream.hparams["audio_sample_rate"] == 48000 and upstream.hparams["hop_size"] == 256
        import importlib

        with runtime.activated(upstream):
            # imported inside StyleSinger.__init__
            assert importlib.import_module("modules.diff.shallow_diffusion_tts").DiffusionDecoder
            assert sys.modules["utils"] is not impostor
        assert sys.modules["utils"] is impostor
    finally:
        sys.modules.pop("utils", None)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import stylesinger as backend

    assert backend_attribute("stylesinger", "READINESS") is backend.READINESS
    assert "Chinese" in backend.READINESS["note"]


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/stylesinger.py", "src/arrietty/configs/stylesinger.py", "src/arrietty/assets/stylesinger.py",
                 "src/arrietty/training/stylesinger.py", "src/arrietty/training/stylesinger_data.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
