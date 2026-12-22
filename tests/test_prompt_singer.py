"""Tests for the Prompt-Singer backend.

Pinned here: the vendored files and their digests, the dictionary as fairseq reads it, the sequence layout and loss mask
restated from `T2ASingT5Dataset.collator_token`, the phone and pitch preparation restated from upstream's data scripts,
the prompt templates, the stand-in fairseq import, and every downloaded file's pin. None of it needs the checkpoints.
"""

from __future__ import annotations

import hashlib
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "PromptSinger"
# sha256 of the LF-normalised vendored files (see vendor/PromptSinger/UPSTREAM_NOTICE.md for upstream's own blob digests)
DIGESTS = {
    "research/PromptSinger/model/acoustic_lm.py": "8a90ea837c744d5a33cb51540f53b91719d2cd11e2f75b0217fa148467f067f7",
    "data/dict_uni.txt": "63f24735ba4f631c51ea06ad2da643bac0451e658feb0dd4b3cf6fecea9eaf7a",
    "data/English_word.pkl": "d305431d673470a124863db9f0e7d934d0a720a8f073a2166a5a2517cf1568bb",
    "data/English_sen.pkl": "c03eb759943c3cd21b91ad8895bc3bfe93c89c69d1a85259d2004c8dcc1b291a",
    "wave_generation/models.py": "b488324794e34d70fcd211601879e4c56c9f61735caae867d403b59f7205fe99",
    "LICENSE": "af723cbc39b359b19eed21ed341c5149529ff6e3f1f1a07ec1c65f397af36d96",
}


def _lf_sha(path: Path) -> str:
    data = path.read_bytes()
    if path.suffix != ".pkl":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.prompt_singer_assets import CODE, CODEC, CODEC_CONFIG_PIN, LM, REPO, T5_FILES, T5_WEIGHTS, VOCODER, VOCODER_CONFIG_PIN

    assert len(REPO[1]) == 40 and len(CODE[1]) == 40
    for _, size, sha in (LM, T5_WEIGHTS, *T5_FILES, CODEC, CODEC_CONFIG_PIN, VOCODER, VOCODER_CONFIG_PIN):
        assert size > 100 and len(sha) == 64


def test_vendored_files_are_upstreams() -> None:
    for relative, sha in DIGESTS.items():
        assert _lf_sha(VENDOR / relative) == sha, relative
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    assert "14816cda5aae948cf0f84bd9f5b19b7189154666" in notice and "AcademiCodec" in notice
    # the unlicensed codec wrapper, the fairseq fork and the training data scripts are not vendored
    assert not (VENDOR / "research" / "PromptSinger" / "dataset").exists() and not (VENDOR / "fairseq").exists()


def _dictionary():
    from arrietty.training.prompt_singer_runtime import Dictionary

    return Dictionary(VENDOR / "data" / "dict_uni.txt")


def test_dictionary_reads_as_fairseq_loads_it() -> None:
    d = _dictionary()
    assert len(d) == 3960 and d.symbols[:4] == ["<s>", "<pad>", "</s>", "<unk>"]
    assert d.aco0 + 3071 == d.index("aco_3071") and d.f0_end == d.index("AP") and d.f0_first < d.f0_end
    assert {"AP", "SP", "zh", "iou", "van"} <= d.phone_values()
    assert d.f0_token(99999) == d.unk and d.f0_token(222) == d.index("f0_222")


def test_sequence_layout_and_loss_mask_match_the_collater() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.prompt_singer_runtime import PATCH, PROMPT_LENGTH, build_sequence

    d = _dictionary()
    frames = 5
    phones = torch.full((frames,), d.index("a"))
    f0 = torch.full((frames,), d.index("f0_222"))
    codes = torch.arange(frames * 3).reshape(frames, 3) % 1024
    sequence, mask, prefix = build_sequence(d, phones, f0, d.index("f0_200"), codes)
    assert sequence.shape[0] == 9 * frames + 270  # upstream's cal_n_frames
    assert sequence.shape[0] % PATCH == 0 and prefix == PROMPT_LENGTH * 3 + 6 * frames + 24
    assert sequence[prefix - 3:prefix].tolist() == [d.special["f0_bias_start"]] * 3
    assert sequence[prefix:prefix + 3].tolist() == [d.index("f0_200")] * 3
    first_code = prefix + 9
    assert sequence[first_code:first_code + 3].tolist() == [d.aco0 + codes[0, 0], d.aco0 + 1024 + codes[0, 1], d.aco0 + 2048 + codes[0, 2]]
    assert not mask[: prefix - 3].any() and mask[prefix - 3:].all()
    assert sequence[-3:].tolist() == [d.eos] * 3
    first_phone = PATCH * (83 + frames)  # task, prompt tags, 77 prompt patches, contour tags and frames, text tag
    assert sequence[first_phone:first_phone + 3].tolist() == [phones[0].item()] * 3


def test_phone_frames_and_pitch_rescaling_follow_the_data_scripts() -> None:
    np = pytest.importorskip("numpy")
    from arrietty.training.prompt_singer_data import checkpoint_phone, parse_score, phone_frames, rescale_f0, score_f0

    assert [checkpoint_phone(p) for p in ("zh_zh", "<AP>", "<SP>", "a")] == ["zh", "AP", "SP", "a"]
    assert phone_frames([0.1, 0.05, 0.2]) == [0] * 5 + [1] * 3 + [2] * 10  # boundaries at int(s * 50 + 0.5)
    assert phone_frames([0.1, 0.1], frames=14)[-1] == 1
    contour, average = rescale_f0(np.array([0.0, 30.0, 200.0, 220.0, 900.0]))
    assert average == round((45 + 200 + 220 + 850) / 4) == 329
    assert contour == [0, round(45 * 222 / 329), round(200 * 222 / 329), round(220 * 222 / 329), round(850 * 222 / 329)]
    score = parse_score("n_zh i_zh <AP>", "0.1 0.1 0.1", _dictionary().phone_values(), "row", notes="69 81 69")
    hz = score_f0(score, 15)
    assert hz[0] == pytest.approx(440.0) and hz[5] == pytest.approx(880.0) and hz[10] == 0.0
    with pytest.raises(ConfigError, match="pinyin"):
        parse_score("q_de", "0.1", _dictionary().phone_values(), "row")


def test_prompt_templates_load_without_globals_and_fill_every_label() -> None:
    from arrietty.training.prompt_singer_data import choose_prompt
    from arrietty.training.prompt_singer_runtime import prompt_templates

    words, sentences = prompt_templates(VENDOR)
    assert set(words) == {f"{v}_{k}" for k, vs in (("gender", ("male", "female")), ("volume", ("low", "medium", "high")),
                                                    ("pitch", ("low", "high"))) for v in vs}
    rng = random.Random(0)
    for gender in ("male", "female"):
        for volume in ("low", "medium", "high", None):
            for pitch in ("high", "low", None):
                text = choose_prompt(words, sentences, gender, volume, pitch, 0.05, 0.05, rng)
                assert text and "[" not in text


def test_the_model_file_imports_without_fairseq() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("einops")
    from arrietty.training import prompt_singer_runtime as runtime

    runtime._LOADED.clear()
    upstream = runtime.load_vendor(VENDOR)
    assert "fairseq" not in sys.modules and "models" not in sys.modules
    model = upstream.AcousticLM(SimpleNamespace(n_vocab=3960, **{**runtime.LM_ARGS, "n_layer": 1, "n_ctx": 512}))
    assert model.patch_size == 3 and model.prompt_latent_length == 77


def _config(**section):
    from arrietty.config_prompt_singer import PromptSingerConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant="prompt-singer-flant5-large"),
                           dataset=SimpleNamespace(manifest_csv=None), prompt_singer=PromptSingerConfig(**section))


def test_config_validation() -> None:
    from arrietty.config_prompt_singer import validate_prompt_singer_config

    validate_prompt_singer_config(_config(phones="n i", phone_durations="0.2 0.3", notes="60 62", gender="female", volume="high"))
    with pytest.raises(ConfigError, match="notes"):
        validate_prompt_singer_config(_config(phones="n i", phone_durations="0.2 0.3", prompt="a song"))
    with pytest.raises(ConfigError, match="one entry per phone"):
        validate_prompt_singer_config(_config(phones="n i", phone_durations="0.2", notes="60 62", prompt="x"))
    with pytest.raises(ConfigError, match="pitch_from: score"):
        validate_prompt_singer_config(_config(phones="n", phone_durations="0.2", notes="60", prompt="x", pitch_shift=3))
    with pytest.raises(ConfigError, match="gender"):
        validate_prompt_singer_config(_config(phones="n", phone_durations="0.2", notes="60", volume="low"))


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import prompt_singer as backend

    assert backend_attribute("prompt_singer", "READINESS") is backend.READINESS
    assert "Mandarin" in backend.READINESS["note"] and "MIT" in backend.READINESS["terms"]


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/prompt_singer.py", "src/arrietty/configs/prompt_singer.py", "src/arrietty/assets/prompt_singer.py",
                 "src/arrietty/training/prompt_singer.py", "src/arrietty/training/prompt_singer_data.py",
                 "src/arrietty/training/prompt_singer_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
