"""Tests for the Ming-omni-tts backend.

Pinned here: every downloaded file's pin and the vendored copies' digests; the prompt layout restated from
`prepare_input_embed` (the structured BGM text drops " Text input:"); the teacher-forced objective's alignment - the hidden
state that emits patch i conditions patch i, with the 32-latent history `sample` would hold - checked against a literal
step-by-step statement on a tiny stand-in model; the stop label; LoRA scoping away from the VAE; and config validation.
None of it needs the checkpoints.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "MingOmniTTS"
VENDORED = ("LICENSE", "modeling_bailingmm.py", "configuration_bailingmm.py", "cookbooks/test.py", "fm/CFM.py", "fm/dit.py",
            "fm/flowloss.py", "fm/modules.py", "audio_tokenizer/audio_encoder.py", "audio_tokenizer/configuration_audio_vae.py",
            "audio_tokenizer/istft.py", "audio_tokenizer/modeling_audio_vae.py", "audio_tokenizer/vae_modules.py")


def _lf_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.ming_omni_tts_assets import CODE, FILES, REPO

    assert len(REPO[1]) == 40 and len(CODE[1]) == 40
    assert "model.safetensors" in FILES and "campplus.onnx" not in FILES
    for size, sha in FILES.values():
        assert size > 100 and len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)


def test_vendored_files_are_the_pinned_commit_copies() -> None:
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    assert "200a1562e33492e786c23174985bb14f8e012cc6" in notice
    for name in VENDORED:
        assert f"| `{name}` | `{_lf_sha(VENDOR / name)}` |" in notice, name
    # the MoE model, the tokenizer's remote code, the text normaliser and the speaker extractor are not vendored
    assert not (VENDOR / "modeling_bailing_moe.py").exists() and not (VENDOR / "spkemb_extractor.py").exists()


class _Tokenizer:
    """Encodes every character as its code point, so the concatenation order is visible."""

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in text]


def test_prompt_layout_follows_prepare_input_embed() -> None:
    from arrietty.training.ming_omni_tts_runtime import PROMPTS, caption_text, prompt_ids

    text = caption_text("电子舞曲", "自信 / 坚定", "架子鼓", "节日", seconds=30)
    assert text == " Genre: 电子舞曲. Mood: 自信 / 坚定. Instrument: 架子鼓. Theme: 节日. Duration: 30s."
    decode = lambda ids: "".join(chr(i) for i in ids)  # noqa: E731
    music = decode(prompt_ids(_Tokenizer(), PROMPTS["music"], text))
    assert music == ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
                     "Please generate music based on the following description.\n" + text + "<|im_end|>\n<|im_start|>assistant\n<audio>")
    sound = decode(prompt_ids(_Tokenizer(), PROMPTS["sound"], "Thunder and a gentle rain"))
    assert "Please generate audio events based on given text.\n Text input:\nThunder and a gentle rain<|im_end|>" in sound
    assert caption_text("x", "", "", "") == " Genre: x. Mood:  Instrument:  Theme:  Duration: "  # empty fields stay empty


def test_histories_are_what_sample_holds_before_each_patch() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.ming_omni_tts_runtime import HISTORY, LLM_PATCH, histories

    latent = torch.arange(4 * 11 * 2, dtype=torch.float32).view(44, 2) + 1
    got = histories(latent)
    assert got.shape == (11, HISTORY, 2)
    history = torch.zeros(HISTORY, 2)
    for step in range(11):  # sample(): zeros first, then shift left by a patch and append the patch just produced
        assert torch.equal(got[step], history)
        history = torch.cat([history[LLM_PATCH:], latent[step * LLM_PATCH:(step + 1) * LLM_PATCH]])


def _tiny_model():
    torch = pytest.importorskip("torch")
    from torch import nn

    class LLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed = nn.Embedding(300, 8)
            self.mix = nn.Linear(8, 8)

        def get_input_embeddings(self):
            return self.embed

        def forward(self, inputs_embeds, use_cache=False, **_):  # causal: cumulative mean, then a linear
            steps = torch.arange(1, inputs_embeds.shape[1] + 1, device=inputs_embeds.device).view(1, -1, 1)
            return SimpleNamespace(last_hidden_state=self.mix(inputs_embeds.cumsum(1) / steps))

    class Outer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = LLM()

    class Aggregator(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4 * 3, 8)

        def forward(self, x):
            return self.proj(x.reshape(x.shape[0], -1)).unsqueeze(1)

    class Flow(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.calls = []

        def forward(self, cond, target, latent_history, mask, patch_size):
            self.calls.append((cond.detach().clone(), target.detach().clone(), latent_history.detach().clone(), mask.clone(), patch_size))
            return (cond.mean() - target.mean()) ** 2

    class Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = Outer()
            self.linear_proj_audio = Aggregator()
            self.flowloss = Flow()
            self.stop_head = nn.Linear(8, 2)

    torch.manual_seed(0)
    return Model()


def test_teacher_forcing_conditions_patch_i_on_the_state_that_emits_it(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from arrietty.training import ming_omni_tts_runtime as rt

    monkeypatch.setattr(rt, "HISTORY", 8)
    model = _tiny_model()
    model.model.model.get_input_embeddings = lambda: model.model.model.embed
    model.model.get_input_embeddings = model.model.model.get_input_embeddings
    ids = [5, 9, 17]
    latent = torch.randn(4 * 5 + 2, 3)  # two trailing latents beyond whole patches are dropped
    terms = rt.sequence_loss(model, ids, latent, stop_weight=0.5)
    cond, target, history, mask, patch = model.flowloss.calls[0]
    patches = latent[:20].view(5, 4, 3)
    assert patch == 4 and torch.equal(target, patches) and mask.shape == (5, 4) and bool(mask.all())
    assert torch.equal(history, rt.histories(latent[:20]))
    # literal sample(): the prompt's last state emits patch 0; after feeding patch k's embedding, the state emits patch k+1
    with torch.no_grad():
        embeds = model.model.get_input_embeddings()(torch.tensor([ids]))
        states = [model.model.model(inputs_embeds=embeds).last_hidden_state[0, -1]]
        for k in range(4):
            embeds = torch.cat([embeds, model.linear_proj_audio(patches[k:k + 1])], dim=1)
            states.append(model.model.model(inputs_embeds=embeds).last_hidden_state[0, -1])
    assert torch.allclose(cond[:, 0], torch.stack(states), atol=1e-5)
    labels = torch.tensor([0, 0, 0, 0, 1])
    assert torch.allclose(terms["stop"], F.cross_entropy(model.stop_head(cond[:, 0]), labels), atol=1e-6)
    assert torch.allclose(terms["loss"], terms["flow"] + 0.5 * terms["stop"], atol=1e-6) and terms["steps"] == 5
    with pytest.raises(ValueError, match="two LLM steps"):
        rt.sequence_loss(model, ids, torch.randn(7, 3))


def test_lora_scope_excludes_the_vae() -> None:
    import re

    from arrietty.training.ming_omni_tts_runtime import lora_pattern

    pattern = re.compile(lora_pattern("q_proj,to_out.0"))
    assert pattern.match("model.model.layers.3.self_attn.q_proj")
    assert pattern.match("flowloss.cfm.model.blocks.0.attn.to_out.0")
    assert pattern.match("linear_proj_audio.blocks.1.attn.to_out.0")
    assert not pattern.match("audio.encoder.encoder.layers.0.self_attn.q_proj")
    assert not pattern.match("flowloss.cfm.model.blocks.0.attn.to_out.1")
    with pytest.raises(ValueError):
        lora_pattern(" , ")


def test_vendor_import_stubs_the_flash_attn_encoder() -> None:
    pytest.importorskip("torch")
    pytest.importorskip("x_transformers")
    pytest.importorskip("diffusers")
    from arrietty.training.ming_omni_tts_runtime import import_vendor

    vendor = import_vendor(VENDOR)
    assert vendor.FlowLoss.__module__.endswith("fm.flowloss") and vendor.AudioVAE.__name__ == "AudioVAE"


def _config(run_mode="generate", variant="ming-omni-tts-0.5b", **section):
    from arrietty.config_ming_omni_tts import MingOmniTTSConfig

    values = {"instrument": "架子鼓", **section}
    return SimpleNamespace(run_mode=run_mode, trainer=SimpleNamespace(model_variant=variant),
                           dataset=SimpleNamespace(manifest_csv=None), ming_omni_tts=MingOmniTTSConfig(**values))


def test_config_validation(tmp_path: Path) -> None:
    from arrietty.config_ming_omni_tts import MingOmniTTSConfig, validate_ming_omni_tts_config

    validate_ming_omni_tts_config(_config())
    with pytest.raises(ConfigError, match="variant"):
        validate_ming_omni_tts_config(_config(variant="ming-omni-tts-16.8b-a3b"))
    with pytest.raises(ConfigError, match="manifest_csv"):
        validate_ming_omni_tts_config(_config(run_mode="train"))
    with pytest.raises(ConfigError, match="not exactly 1"):
        validate_ming_omni_tts_config(_config(cfg=1.0))
    with pytest.raises(ConfigError, match="caption"):
        validate_ming_omni_tts_config(_config(task="sound"))
    with pytest.raises(ConfigError, match="needs"):
        validate_ming_omni_tts_config(_config(instrument=""))
    parsed = MingOmniTTSConfig.from_dict({"task": "sound", "caption": "rain", "cfg": ""}, base_dir=tmp_path)
    assert parsed.cfg is None and parsed.sampling() == {"cfg": 4.5, "sigma": 0.3, "temperature": 2.5}
    assert MingOmniTTSConfig.from_dict({"cfg": 3}, base_dir=tmp_path).sampling()["cfg"] == 3.0


def test_row_text_composes_upstreams_description() -> None:
    from arrietty.config_ming_omni_tts import MingOmniTTSConfig
    from arrietty.training.ming_omni_tts_data import row_text

    section = MingOmniTTSConfig()
    assert row_text({"genre": "流行乐", "instrument": "电吉他"}, section, 12.4) == ("music", " Genre: 流行乐. Mood:  Instrument: 电吉他. Theme:  Duration: 12s.")
    assert row_text({"caption": "rain on a roof", "task": "sound"}, section, 5.0) == ("sound", "rain on a roof")
    with pytest.raises(ConfigError):
        row_text({"task": "sound"}, section, 5.0)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import ming_omni_tts as backend

    assert backend_attribute("ming_omni_tts", "READINESS") is backend.READINESS
    assert backend.READINESS["non_commercial"] is False


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/ming_omni_tts.py", "src/arrietty/configs/ming_omni_tts.py", "src/arrietty/assets/ming_omni_tts.py",
                 "src/arrietty/training/ming_omni_tts.py", "src/arrietty/training/ming_omni_tts_data.py",
                 "src/arrietty/training/ming_omni_tts_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
