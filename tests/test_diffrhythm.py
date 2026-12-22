from __future__ import annotations

from pathlib import Path

from arrietty.checkpoints import expected_variant_dir
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_templates import _inference_template_graph, _template_graph
from arrietty.inference_capabilities import inference_capabilities
from arrietty.training.optimization_capabilities import optimization_capabilities
from arrietty.config import ConfigError
from arrietty.training.diffrhythm import _normalize_lyrics, _set_cfm_precision, _training_loss, _valid_latent_length


def test_diffrhythm_training_and_inference_templates_compile(tmp_path: Path) -> None:
    training = compile_graph_spec(_template_graph(tmp_path, "diffrhythm"), project_root=tmp_path).config
    inference_graph = _inference_template_graph(tmp_path, "diffrhythm")
    checkpoint = next(node for node in inference_graph["nodes"] if node["id"] == "checkpoint-stack")
    checkpoint["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    inference = compile_graph_spec(inference_graph, project_root=tmp_path).config

    assert training.trainer.backend == "diffrhythm"
    assert training.diffrhythm.lyrics_column == "lyrics"
    assert inference.run_mode == "generate"
    assert inference.trainer.backend == "diffrhythm"


def test_diffrhythm_exposes_real_train_and_generate_contracts() -> None:
    from arrietty.model_backends.diffrhythm import RUNTIME_CONTRACT

    assert RUNTIME_CONTRACT["train"] == ("native", "arrietty.training.diffrhythm", "train_diffrhythm_lora")
    assert RUNTIME_CONTRACT["generate"] == ("native", "arrietty.training.diffrhythm", "generate_diffrhythm")
    assert "flow matching" in " ".join(inference_capabilities("diffrhythm"))
    capabilities = optimization_capabilities("diffrhythm")
    assert capabilities.frozen_int8
    assert capabilities.precompute_vae_latents
    assert capabilities.precompute_conditioning_embeddings


def test_diffrhythm_checkpoint_directory_is_variant_scoped(tmp_path: Path) -> None:
    assert expected_variant_dir(tmp_path, "diffrhythm-1_2", backend="diffrhythm") == tmp_path / "diffrhythm-1_2"


def test_plain_lyrics_and_section_tags_become_one_lrc_entry_plus_base_sentinel() -> None:
    value = _normalize_lyrics("[Verse]\nSing this line", 4.0, base_variant=True)

    assert value.splitlines() == [
        "[00:00.00] [Verse] Sing this line",
        "[00:03.99] end",
    ]


def test_mixed_lrc_and_plain_lines_are_rejected() -> None:
    import pytest

    with pytest.raises(ConfigError, match="every line"):
        _normalize_lyrics("[00:00.00] first\nsecond", 4.0, base_variant=True)


def test_timestamp_variants_are_canonicalized_and_order_is_validated() -> None:
    import pytest

    value = _normalize_lyrics("[0:1.2] first\n[00:02] second", 4.0, base_variant=False)
    assert value.splitlines() == ["[00:01.20] first", "[00:02.00] second"]

    with pytest.raises(ConfigError, match="chronological"):
        _normalize_lyrics("[00:02.00] later\n[00:01.00] earlier", 4.0, base_variant=False)
    with pytest.raises(ConfigError, match="less than 60"):
        _normalize_lyrics("[00:60.00] invalid", 90.0, base_variant=False)
    with pytest.raises(ConfigError, match="numeric"):
        _normalize_lyrics("[00:xx] invalid", 4.0, base_variant=False)


def test_training_loss_passes_real_length_and_matches_style_to_cfm_dtype() -> None:
    import torch
    from types import SimpleNamespace

    class CFM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones((), dtype=torch.float32))
            self.received = None

        def forward(self, target, text, *, style_prompt, lens, start_time):
            self.received = (target.dtype, text.dtype, style_prompt.dtype, lens.clone(), start_time.dtype)
            return target.mean() * self.weight, None, None

    cfm = CFM()
    payload = {
        "target": torch.ones(1, 2048, 64),
        "latent_length": torch.tensor([87]),
        "text": torch.zeros(1, 2048, dtype=torch.long),
        "style_prompt": torch.zeros(1, 512, dtype=torch.float16),
        "start_time": torch.zeros(1),
    }
    loss = _training_loss(SimpleNamespace(), cfm, None, None, None, payload, "cpu")

    assert torch.isfinite(loss)
    assert cfm.received[0:3] == (torch.float32, torch.long, torch.float32)
    assert cfm.received[3].tolist() == [87]
    assert cfm.received[4] == torch.float32


def test_full_variant_training_loss_supplies_normalized_duration() -> None:
    import torch
    from types import SimpleNamespace

    class DiT(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.received_duration = None

        def forward(self, x=None, cond=None, text=None, time=None, drop_audio_cond=None,
                    drop_text=None, drop_prompt=None, style_prompt=None, start_time=None,
                    duration=None):
            self.received_duration = None if duration is None else duration.clone()
            return torch.ones(1, 6144, 64)

    class CFM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer = DiT()
            self.max_frames = 6144
            self.weight = torch.nn.Parameter(torch.ones((), dtype=torch.float32))

        def forward(self, target, text, *, style_prompt, lens, start_time):
            pred = self.transformer() * self.weight
            return pred.mean(), None, None

    cfm = CFM()
    payload = {
        "target": torch.ones(1, 6144, 64),
        "latent_length": torch.tensor([21]),
        "text": torch.zeros(1, 6144, dtype=torch.long),
        "style_prompt": torch.zeros(1, 512, dtype=torch.float16),
        "start_time": torch.zeros(1),
    }
    loss = _training_loss(SimpleNamespace(), cfm, None, None, None, payload, "cpu")

    assert torch.isfinite(loss)
    assert cfm.transformer.received_duration is not None
    assert cfm.transformer.received_duration.tolist() == [21 / 6144]


def test_full_variant_lrc_tokens_are_padded_to_max_frames(monkeypatch) -> None:
    import sys
    import torch
    from contextlib import nullcontext
    from types import ModuleType, SimpleNamespace
    import arrietty.training.diffrhythm as trainer

    helpers = ModuleType("infer.infer_utils")
    helpers.get_style_prompt = lambda *_a, **_k: torch.zeros(1, 512)
    helpers.get_lrc_token = lambda *_a, **_k: (torch.zeros(1, 21, dtype=torch.long), torch.zeros(1), 21, 21 / 6144)
    helpers.encode_audio = helpers.normalize_audio = helpers.prepare_audio = helpers.vae_sample = lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("vae branch must be skipped"))
    infer = ModuleType("infer"); infer.infer_utils = helpers
    monkeypatch.setitem(sys.modules, "infer", infer)
    monkeypatch.setitem(sys.modules, "infer.infer_utils", helpers)
    monkeypatch.setattr(trainer, "source_context", lambda _vendor: nullcontext())
    config = SimpleNamespace(
        trainer=SimpleNamespace(model_variant="diffrhythm-1_2-full", vendor_repo=Path("vendor"),
                                precompute_vae_latents=False, precompute_conditioning_embeddings=False),
        diffrhythm=SimpleNamespace(duration_seconds=1.0),
    )
    row = {
        "audio_path": "short.wav", "lyrics": "[00:00.00] la", "style": "quiet",
        "target": torch.zeros(1, 6144, 64), "latent_length": torch.tensor([21]),
    }

    payload = trainer._training_inputs(config, None, None, None, row, "cpu")

    assert payload["text"].shape == (1, 6144)
    assert int(payload["text"][0, 21:].sum()) == 0


def test_cfm_precision_is_applied_consistently() -> None:
    import torch

    model = torch.nn.Linear(2, 2)
    for precision, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)):
        _set_cfm_precision(model, precision)
        assert next(model.parameters()).dtype == dtype


def test_valid_latent_length_uses_the_upstream_2048_sample_stride() -> None:
    import pytest

    assert _valid_latent_length(
        input_samples=44_100 * 4, input_rate=44_100, encoded_frames=87,
        duration_seconds=95, max_frames=2048, audio_path="clip.wav",
    ) == 87
    with pytest.raises(ConfigError, match="audio is empty"):
        _valid_latent_length(
            input_samples=0, input_rate=44_100, encoded_frames=2048,
            duration_seconds=95, max_frames=2048, audio_path="empty.wav",
        )


def test_short_audio_is_stride_padded_and_uses_nonchunked_vae_encoding(monkeypatch) -> None:
    import sys
    import torch
    from contextlib import nullcontext
    from types import ModuleType, SimpleNamespace
    import arrietty.training.diffrhythm as trainer

    observed = {}

    def prepare_audio(waveform, **kwargs):
        return torch.nn.functional.pad(waveform.unsqueeze(0), (0, kwargs["target_length"] - waveform.shape[-1]))

    def encode_audio(waveform, _vae, *, chunked):
        observed.update(samples=waveform.shape[-1], chunked=chunked)
        frames = waveform.shape[-1] // 2048
        return torch.zeros(1, 128, frames)

    helpers = ModuleType("infer.infer_utils")
    helpers.prepare_audio = prepare_audio
    helpers.normalize_audio = lambda waveform, _db: waveform
    helpers.encode_audio = encode_audio
    helpers.vae_sample = lambda mean, _scale: (mean, torch.tensor(0.0))
    helpers.get_lrc_token = lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("conditioning must be reused"))
    helpers.get_style_prompt = lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("conditioning must be reused"))
    infer = ModuleType("infer"); infer.infer_utils = helpers
    audio = ModuleType("torchaudio")
    audio.load = lambda _path: (torch.ones(2, 44_100 * 4), 44_100)
    monkeypatch.setitem(sys.modules, "infer", infer)
    monkeypatch.setitem(sys.modules, "infer.infer_utils", helpers)
    monkeypatch.setitem(sys.modules, "torchaudio", audio)
    monkeypatch.setattr(trainer, "source_context", lambda _vendor: nullcontext())
    config = SimpleNamespace(
        trainer=SimpleNamespace(model_variant="diffrhythm-1_2", vendor_repo=Path("vendor"),
                                precompute_vae_latents=False, precompute_conditioning_embeddings=False),
        diffrhythm=SimpleNamespace(duration_seconds=4.0),
    )
    row = {
        "audio_path": "short.wav", "lyrics": "hello", "style": "rock",
        "text": torch.zeros(1, 2048, dtype=torch.long),
        "style_prompt": torch.zeros(1, 512), "start_time": torch.zeros(1),
    }

    payload = trainer._training_inputs(config, None, None, None, row, "cpu")

    assert observed == {"samples": 87 * 2048, "chunked": False}
    assert payload["latent_length"].tolist() == [87]
    assert payload["target"].shape == (1, 2048, 64)


def test_base_sentinel_is_tokenizable_before_upstream_discards_it() -> None:
    import ast
    import random
    import torch

    lyrics = _normalize_lyrics("[00:00.00] hello", 4.0, base_variant=True)
    encoded = []

    class Tokenizer:
        def encode(self, text):
            if not any(character.isalpha() for character in text):
                raise ValueError("unknown language")
            encoded.append(text)
            return [7]

    source = (Path(__file__).resolve().parents[1] / "vendor/DiffRhythm/infer/infer_utils.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    selected = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name in {"parse_lyrics", "get_lrc_token"}
    ]
    namespace = {"torch": torch, "random": random}
    exec(compile(ast.Module(body=selected, type_ignores=[]), "infer_utils.py", "exec"), namespace)

    lrc, _start, duration, _song_duration = namespace["get_lrc_token"](
        2048, lyrics, Tokenizer(), 4.0, "cpu",
    )

    assert encoded == ["hello", "end"]
    assert duration == 2048
    assert lrc[0, :2].tolist() == [7, 2]
    assert torch.count_nonzero(lrc).item() == 2
