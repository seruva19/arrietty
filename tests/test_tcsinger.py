"""Tests for the TCSinger backend.

Pinned here: the vendored tree imports without leaking `utils` / `modules`, the score, technique and label parsing, the
prompt+target concatenation restated from `SDLMDataset.collater`, label dropout, and every downloaded file's digest. None of
it needs the checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "TCSinger"


def _known():
    return json.loads((VENDOR / "ZHEN_checkpoint_phone_set.json").read_text(encoding="utf-8"))


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.tcsinger_assets import CODE, REPO, SDLM, VOCODER, VOCODER_CONFIG_PIN

    assert len(REPO[1]) == 40 and len(CODE[1]) == 40
    for _, size, sha in (SDLM, VOCODER, VOCODER_CONFIG_PIN):
        assert size > 1_000 and len(sha) == 64


def test_vendored_licence_and_phone_set_are_upstreams() -> None:
    assert hashlib.sha256((VENDOR / "LICENSE.txt").read_bytes()).hexdigest() == "5f0c9f1adfe17e12017cf8a1ed0633e43b60163d51e9901993c081c8496f69ca"
    assert hashlib.sha256((VENDOR / "ZHEN_checkpoint_phone_set.json").read_bytes()).hexdigest() == "0709c39a39c281d71f745d5aebe4bd04437dd5d5b3bc5856c03410f97e61d3ff"
    assert not (VENDOR / "tasks").exists() and not (VENDOR / "inference").exists()


def test_submodule_reads_nested_and_flat_state_dicts() -> None:
    from arrietty.tcsinger_assets import submodule

    assert submodule({"model": {"a": 1}, "model_decoder": {"b": 2}}, "model_decoder") == {"b": 2}
    assert submodule({"model.a": 1, "model_decoder.b": 2}, "model") == {"a": 1}


def _config(**section):
    from arrietty.config_tcsinger import TCSingerConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant="tcsinger-zh-en"),
                           dataset=SimpleNamespace(manifest_csv=None), tcsinger=TCSingerConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_tcsinger import validate_tcsinger_config

    validate_tcsinger_config(_config(mode="control", phones="n i", notes="60 60", note_durations="0.5 0.5", note_types="2 2",
                                     emotion="sad", techniques="3 0"))
    with pytest.raises(ConfigError, match="mode"):
        validate_tcsinger_config(_config(mode="cover"))
    with pytest.raises(ConfigError, match="emotion"):
        validate_tcsinger_config(_config(emotion="angry"))
    with pytest.raises(ConfigError, match="one entry per phone"):
        validate_tcsinger_config(_config(mode="control", phones="n i", notes="60 60", note_durations="0.5 0.5", note_types="2 2", techniques="3"))
    with pytest.raises(ConfigError, match="reference annotation"):
        validate_tcsinger_config(_config(reference_phones="n i", reference_notes="60"))


def test_scores_techniques_and_labels_parse_as_upstream_reads_them() -> None:
    from arrietty.training.tcsinger_data import checkpoint_phone, labels, parse_score, technique_flags

    assert [checkpoint_phone(p) for p in ("l_zh", "AA1_en", "<AP>")] == ["l", "AA1", "<AP>"]
    score = parse_score("n_zh i_zh <SP>", "60 60 0", "0.5 0.5 0.2", "2 3 1", _known(), "row", pitch_shift=2)
    assert score["phones"] == ["n", "i", "<SP>"] and score["notes"] == [62, 62, 0]
    with pytest.raises(ConfigError, match="phone set"):
        parse_score("q_de", "60", "0.5", "2", _known(), "row")
    flags = technique_flags("3 3,6 0", 3, "row")
    assert flags["breathy"] == [1, 1, 0] and flags["glissando"] == [0, 1, 0] and flags["mix"] == [0, 0, 0]
    assert technique_flags("", 3, "row") is None
    with pytest.raises(ConfigError, match="technique"):
        technique_flags("7", 1, "row")
    assert labels("happy", "pop", "fast", "medium", "row") == {"emotion": "happy", "singing_method": "pop", "pace": "fast", "range": "medium"}
    assert labels("", "", "", "", "row") is None
    with pytest.raises(ConfigError, match="pace"):
        labels("happy", "pop", "brisk", "medium", "row")


def _clip(torch, phones, frames, labelled):
    mel2ph = torch.arange(frames) * phones // frames + 1
    return {"tokens": torch.full((phones,), 5, dtype=torch.long), "notes": torch.full((phones,), 60, dtype=torch.long),
            "note_durs": torch.ones(phones), "note_types": torch.full((phones,), 2, dtype=torch.long), "mel": torch.ones(frames, 80),
            "f0": torch.ones(frames), "uv": torch.zeros(frames), "mel2ph": mel2ph, "singer": "a",
            "labels": {"emotion": "sad", "singing_method": "pop", "pace": "slow", "range": "low"} if labelled else None,
            "techniques": {n: [1] * phones for n in ("mix", "falsetto", "breathy", "pharyngeal", "vibrato", "glissando")} if labelled else None}


def test_sdlm_batches_concatenate_prompt_and_target_and_drop_labels() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.tcsinger_data import collate_sdlm

    prompt, target = _clip(torch, 3, 9, True), _clip(torch, 2, 4, True)
    batch = collate_sdlm([target], [prompt], "cpu", random.Random(0))
    assert batch["txt_tokens"].shape == (1, 5) and batch["mels"].shape == (1, 13, 80)
    # the target's frames point past the prompt's three phones
    assert batch["mel2ph"][0, :9].max() == 3 and batch["mel2ph"][0, 9:].tolist() == [4, 4, 5, 5]
    assert batch["txt_tokens_prompt"].shape == (1, 3) and batch["mel2ph_prompt"].shape == (1, 9)
    seen = set()
    rng = random.Random(1)
    for _ in range(200):
        b = collate_sdlm([target], [prompt], "cpu", rng)
        seen.add(b["emotion"][0])
        if b["emotion"][0] == "no":
            assert b["techniques"]["mix"].tolist() == [[2] * 5]
    assert seen == {"sad", "no"}
    unlabelled = collate_sdlm([_clip(torch, 2, 4, False)], [prompt], "cpu", random.Random(0))
    assert unlabelled["emotion"] == ["no"] and unlabelled["techniques"]["vibrato"].tolist() == [[2] * 5]


def test_prompts_come_from_the_same_singer() -> None:
    from arrietty.training.tcsinger_data import prompt_for

    clips = [{"singer": "a"}, {"singer": "b"}, {"singer": "a"}, {"singer": "b"}]
    rng = random.Random(0)
    assert {prompt_for(0, clips, rng) for _ in range(50)} == {0, 2}


def test_the_tree_imports_without_leaking_its_package_names(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    for name in ("einops", "librosa", "pyloudnorm", "six", "yaml", "skimage", "webrtcvad", "scipy"):
        pytest.importorskip(name)
    from arrietty.training import tcsinger_runtime as runtime

    impostor = types.ModuleType("utils")
    impostor.__file__ = str(tmp_path / "utils" / "__init__.py")
    sys.modules["utils"] = impostor
    try:
        runtime._LOADED.clear()
        upstream = runtime.load_vendor(VENDOR)
        assert upstream.SDLM.__module__ == "modules.TCSinger.sdlm"
        assert sys.modules["utils"] is impostor and "modules" not in sys.modules
        assert upstream.hparams["hidden_size"] == 320 and upstream.hparams["audio_sample_rate"] == 48000
        assert upstream.hparams["fs2_ckpt_dir"] and upstream.hparams["post_diff_decoder_type"] == "sad"
    finally:
        sys.modules.pop("utils", None)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import tcsinger as backend

    assert backend_attribute("tcsinger", "READINESS") is backend.READINESS
    assert "English" in backend.READINESS["note"]


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/tcsinger.py", "src/arrietty/configs/tcsinger.py", "src/arrietty/assets/tcsinger.py",
                 "src/arrietty/training/tcsinger.py", "src/arrietty/training/tcsinger_data.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
