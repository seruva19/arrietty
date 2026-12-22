"""Pin the mel front-end identity and deprecated diffusers compatibility contract."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import pytest

from arrietty.config import ConfigError
from arrietty.config_spectrogram_diffusion import (
    EXAMPLE_SOURCE,
    EXAMPLE_SOURCE_SHA256,
    SpectrogramDiffusionConfig,
    TARGET_FEATURE_LENGTH,
    validate_spectrogram_diffusion_config,
)
from arrietty.model_backends import spectrogram_diffusion as backend
from arrietty.training import spectrogram_diffusion_mel as mel

ROOT = Path(__file__).resolve().parent.parent


def _config(**overrides):
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "spectrogram_diffusion" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.spectrogram_diffusion, key, value)
    return config


# --- the mel front-end ---


def test_the_front_end_is_upstreams_not_a_fitted_approximation() -> None:
    """The mel frontend uses the upstream MelGAN window, FFT, hop, and magnitude features."""
    assert (mel.WIN_LENGTH, mel.N_FFT) == (640, 1024)
    assert (mel.HOP_LENGTH, mel.N_MELS) == (320, 128)
    assert (mel.SAMPLE_RATE, mel.F_MIN, mel.F_MAX) == (16000, 0.0, 8000.0)


def test_the_feature_range_matches_the_vocoders() -> None:
    """`min_value` is log(1e-5) because that is what MelGAN was trained against."""
    assert mel.MIN_VALUE == pytest.approx(math.log(1e-5))
    assert mel.MAX_VALUE == 4.0


def test_one_segment_is_five_point_one_two_seconds() -> None:
    samples = mel.segment_samples()
    assert samples == TARGET_FEATURE_LENGTH * mel.HOP_LENGTH
    assert samples / mel.SAMPLE_RATE == pytest.approx(5.12)


def test_scaling_round_trips() -> None:
    torch = pytest.importorskip("torch")

    features = torch.linspace(mel.MIN_VALUE, mel.MAX_VALUE, 64)
    assert torch.allclose(
        mel.scale_to_features(mel.scale_features(features)), features, atol=1e-4
    )


def test_scaling_maps_the_extremes_to_the_network_range() -> None:
    torch = pytest.importorskip("torch")

    extremes = torch.tensor([mel.MIN_VALUE, mel.MAX_VALUE])
    assert mel.scale_features(extremes).tolist() == pytest.approx([-1.0, 1.0])


def test_values_outside_the_codec_range_are_clipped_not_wrapped() -> None:
    torch = pytest.importorskip("torch")

    beyond = torch.tensor([mel.MIN_VALUE - 5.0, mel.MAX_VALUE + 5.0])
    assert mel.scale_features(beyond).tolist() == pytest.approx([-1.0, 1.0])


def test_the_front_end_produces_the_expected_geometry() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")

    front_end = mel.MelFrontEnd(device="cpu")
    audio = torch.zeros(mel.segment_samples())
    features = front_end(audio)
    assert features.shape[-1] == mel.N_MELS
    # Silence floors at the codec's minimum rather than at negative infinity.
    assert float(features.min()) == pytest.approx(mel.MIN_VALUE, abs=1e-4)


def test_the_front_end_is_not_centred() -> None:
    """`tf.signal.stft(pad_end=True)` pads only the tail; the frontend uses center=False."""
    pytest.importorskip("torchaudio")

    assert mel.MelFrontEnd(device="cpu").transform.spectrogram.center is False


# --- config ---


def test_the_example_config_validates() -> None:
    validate_spectrogram_diffusion_config(_config())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"max_segments": 0}, "max_segments"),
        ({"num_inference_steps": 0}, "num_inference_steps"),
        ({"max_generated_segments": -1}, "cannot be negative"),
    ],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_spectrogram_diffusion_config(_config(**overrides))


def test_zero_generated_segments_means_the_whole_score() -> None:
    validate_spectrogram_diffusion_config(_config(max_generated_segments=0))


def test_saved_inference_workflow_compiles_with_bounded_upstream_score() -> None:
    from arrietty.graph_compile import compile_graph_spec

    graph = json.loads(
        (ROOT / "configs/spectrogram_diffusion/workflow-inference.json").read_text(encoding="utf-8")
    )
    sampling = next(node for node in graph["nodes"] if node["id"] == "sampling")
    assert sampling["params"]["midi_source"] == EXAMPLE_SOURCE
    assert sampling["params"]["max_generated_segments"] == 1
    config = compile_graph_spec(graph, project_root=ROOT).config
    assert config.dataset.manifest_csv is None
    assert config.spectrogram_diffusion.midi_source == ROOT / EXAMPLE_SOURCE
    assert hashlib.sha256(config.spectrogram_diffusion.midi_source.read_bytes()).hexdigest() == EXAMPLE_SOURCE_SHA256


def test_packaged_example_score_is_used_when_checkout_asset_is_absent(tmp_path: Path, monkeypatch) -> None:
    from arrietty import config_spectrogram_diffusion

    bundled = tmp_path / "site-packages/arrietty/_vendor/ArriettyExamples"
    sample = bundled / "synthetic_phrase.mid"
    sample.parent.mkdir(parents=True)
    sample.write_bytes((ROOT / EXAMPLE_SOURCE).read_bytes())
    monkeypatch.setattr(config_spectrogram_diffusion, "bundled_auxiliary_source", lambda _directory: bundled)
    config = SpectrogramDiffusionConfig.from_dict({"midi_source": EXAMPLE_SOURCE}, base_dir=tmp_path)
    assert config.midi_source == sample


def test_custom_score_is_not_rewritten_or_hash_restricted(tmp_path: Path) -> None:
    custom = tmp_path / "my-score.mid"
    custom.write_bytes(b"user controlled")
    config = SpectrogramDiffusionConfig.from_dict({"midi_source": custom.name}, base_dir=tmp_path)
    assert config.midi_source == custom


# --- the backend module ---


def test_lora_targets_the_decoder_not_the_encoders() -> None:
    """The decoder uses `to_q`; the two encoders use `q` - same repository, different
    naming - and are frozen, so targeting theirs would match nothing."""
    assert backend.ADAPTER_TARGETS == "to_q,to_k,to_v"


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert "Apache-2.0" in backend.READINESS["terms"]
    assert callable(backend.CONFIG_VALIDATOR)
    assert backend_attribute("spectrogram_diffusion", "READINESS") is backend.READINESS


def test_the_node_surface_offers_no_prompt() -> None:
    """The score supplies conditioning; text prompts are unsupported."""
    definitions = backend.build_node_definitions(
        ROOT, {"spectrogram_diffusion_checkpoints": "checkpoints"}
    )
    keys = {
        field["key"]
        for definition in definitions.values()
        for field in definition.get("fields", [])
    }
    assert not ({"prompt", "negative_prompt", "guidance_scale"} & keys)
    data = {field["key"] for field in definitions["spectrogram_diffusion_data"]["fields"]}
    assert {"midi_column", "audio_column"} <= data, "the dataset is paired"


def test_the_loader_documents_every_workaround() -> None:
    """The loader documents model-index, subfolder and execution-provider compatibility parameters."""
    source = (ROOT / "src" / "arrietty" / "training" / "spectrogram_diffusion_loader.py")
    text = source.read_text(encoding="utf-8")
    for marker in ("model_index.json", "subfolder", "provider_options", "CPUExecutionProvider"):
        assert marker in text, f"the loader no longer explains {marker}"
    assert "from_pretrained" in text


def test_backend_extra_keeps_the_released_notes_encoder_mask_api() -> None:
    """Diffusers 0.39's released encoder calls a Transformers legacy API.

    Transformers 5.17 removed ``ModuleUtilsMixin.get_extended_attention_mask``.
    The backend has an isolated managed environment, so its dependency contract
    must exclude that incompatible release instead of changing attention math.
    """
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requirements = project["project"]["optional-dependencies"]["spectrogram_diffusion"]
    transformers = [item for item in requirements if item.startswith("transformers")]
    assert transformers == ["transformers>=4.40,<5.17"]


def test_compatible_transformers_exposes_the_exact_mask_used_by_diffusers() -> None:
    transformers = pytest.importorskip("transformers")
    from packaging.version import Version
    from transformers.modeling_utils import ModuleUtilsMixin

    version = Version(transformers.__version__)
    if version >= Version("5.17"):
        pytest.skip("the base test environment is outside the isolated backend extra")
    assert callable(getattr(ModuleUtilsMixin, "get_extended_attention_mask", None))


def test_the_weights_revision_is_pinned() -> None:
    from arrietty.spectrogram_diffusion_assets import ASSETS, REPOS

    for _variant, (_repo, revision) in REPOS.items():
        assert len(revision) == 40
        assert all(character in "0123456789abcdef" for character in revision)
    assert len(ASSETS) == 8
    assert all(asset.size > 0 and len(asset.sha256) == 64 for asset in ASSETS)


def test_checkpoint_manifest_rejects_changed_bytes(monkeypatch, tmp_path: Path) -> None:
    from arrietty import spectrogram_diffusion_assets as assets

    data = b"pinned spectrogram diffusion asset"
    asset = assets.SpectrogramDiffusionAsset(
        "decoder/config.json", len(data), hashlib.sha256(data).hexdigest(),
    )
    monkeypatch.setattr(assets, "ASSETS", (asset,))
    target = assets.variant_dir(tmp_path, "music-spectrogram-diffusion")
    (target / "decoder").mkdir(parents=True)
    (target / asset.filename).write_bytes(data)
    assert assets.validate_spectrogram_diffusion_checkpoint(
        tmp_path, "music-spectrogram-diffusion",
    ) == target
    (target / asset.filename).write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="expected"):
        assets.validate_spectrogram_diffusion_checkpoint(
            tmp_path, "music-spectrogram-diffusion",
        )


def test_training_evidence_covers_decoder_and_frozen_encoders() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.spectrogram_diffusion import _optimizer_step, _training_state_audit

    class TinyDecoder(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.base = torch.nn.Linear(3, 2)
            self.base.requires_grad_(False)
            self.lora_A = torch.nn.Parameter(torch.ones(2, 2))
            self.lora_B = torch.nn.Parameter(torch.zeros(2, 2))

        def forward(self, value):
            return self.base(value) + value[:, :2] @ self.lora_A @ self.lora_B

    decoder = TinyDecoder()
    components = {
        "notes_encoder": torch.nn.Linear(2, 2),
        "continuous_encoder": torch.nn.Linear(2, 2),
    }
    for module in components.values():
        module.requires_grad_(False)
    trainable = [value for value in decoder.parameters() if value.requires_grad]
    before = _training_state_audit(decoder, components)
    optimizer = torch.optim.AdamW(trainable, lr=0.05, weight_decay=0.0)
    decoder(torch.ones(1, 3)).square().mean().backward()
    norm, learning_rate = _optimizer_step(optimizer, trainable, 1.0)
    after = _training_state_audit(decoder, components)
    assert math.isfinite(norm) and norm > 0 and learning_rate == 0.05
    assert before["frozen_sha256"] == after["frozen_sha256"]
    assert before["trainable"]["lora_B"] != after["trainable"]["lora_B"]


def test_optimizer_rejects_zero_gradient_before_update() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.spectrogram_diffusion import _optimizer_step

    parameter = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.AdamW([parameter], lr=0.01)
    (parameter.sum() * 0).backward()
    with pytest.raises(ConfigError, match="gradient norm must be finite and positive"):
        _optimizer_step(optimizer, [parameter], 1.0)
    assert torch.equal(parameter, torch.ones(2))


def test_saved_adapter_is_bound_to_canonical_post_step_state(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.torch")
    from arrietty.training.spectrogram_diffusion import _tensor_sha256, _validate_saved_adapter

    tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    safetensors.save_file(
        {"decoder.block.lora_B.weight": tensor},
        str(tmp_path / "adapter_model.safetensors"),
    )
    recorded = {
        "decoder.block.lora_B.default.weight": {
            "dtype": str(tensor.dtype), "shape": list(tensor.shape),
            "sha256": _tensor_sha256(tensor),
        },
    }
    proof = _validate_saved_adapter(tmp_path, recorded)
    assert proof["saved_tensors"] == 1 and len(proof["adapter_sha256"]) == 64

    recorded["decoder.block.lora_B.default.weight"]["shape"] = [6]
    with pytest.raises(ConfigError, match="saved adapter tensor changed"):
        _validate_saved_adapter(tmp_path, recorded)


def test_no_generated_placeholder_survives() -> None:
    for name in (
        "src/arrietty/model_backends/spectrogram_diffusion.py",
        "src/arrietty/configs/spectrogram_diffusion.py",
        "src/arrietty/assets/spectrogram_diffusion.py",
        "src/arrietty/training/spectrogram_diffusion.py",
        "src/arrietty/training/spectrogram_diffusion_data.py",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "TODO(integration)" not in text, f"{name} still carries a scaffold marker"


# --- the dataset ---


def test_the_manifest_needs_both_sides(tmp_path: Path) -> None:
    from arrietty.training.spectrogram_diffusion_data import SpectrogramDiffusionDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["midi_path"])
        writer.writeheader()
        writer.writerow({"midi_path": "a.mid"})

    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match="score and the recording of it"):
        SpectrogramDiffusionDataset(config)


def _synthetic_spectrogram_item(position: int, audio_frames: int):
    torch = pytest.importorskip("torch")

    from arrietty.training.spectrogram_diffusion_data import SpectrogramDiffusionDataset
    from arrietty.training.spectrogram_diffusion_mel import N_MELS

    dataset = object.__new__(SpectrogramDiffusionDataset)
    dataset.index = [(0, position)]
    dataset.section = SimpleNamespace(context_conditioning=True)
    segments = [[segment + 1] for segment in range(position + 1)]
    audio = torch.arange(audio_frames * N_MELS, dtype=torch.float32).reshape(
        audio_frames, N_MELS
    )

    def get_segments(_row):
        return segments

    def get_mel(_row):
        return audio

    dataset.segments = get_segments
    dataset.mel = get_mel
    return dataset[0], audio


def test_short_previous_audio_is_right_padded_and_masked_before_encoder() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.spectrogram_diffusion import encode_conditioning
    from arrietty.training.spectrogram_diffusion_data import collate_spectrogram_diffusion
    from arrietty.training.spectrogram_diffusion_mel import (
        N_MELS, TARGET_FEATURE_LENGTH, scale_features,
    )

    item, audio = _synthetic_spectrogram_item(position=1, audio_frames=64)
    assert item["context"].shape == (TARGET_FEATURE_LENGTH, N_MELS)
    assert item["target"].shape == (TARGET_FEATURE_LENGTH, N_MELS)
    assert item["context_mask"].tolist() == (
        [True] * 64 + [False] * (TARGET_FEATURE_LENGTH - 64)
    )
    expected_context = torch.nn.functional.pad(
        audio, (0, 0, 0, TARGET_FEATURE_LENGTH - audio.shape[0]), value=0.0
    )
    assert torch.equal(item["context"], scale_features(expected_context))

    def encode_notes(*, encoder_input_tokens, encoder_inputs_mask):
        assert encoder_input_tokens.shape[:2] == encoder_inputs_mask.shape
        return encoder_input_tokens.unsqueeze(-1).float(), encoder_inputs_mask

    def encode_context(*, encoder_inputs, encoder_inputs_mask):
        assert encoder_inputs.shape[:2] == encoder_inputs_mask.shape
        return encoder_inputs, encoder_inputs_mask

    batch = collate_spectrogram_diffusion([item])
    encoded = encode_conditioning(
        {"notes_encoder": encode_notes, "continuous_encoder": encode_context}, batch
    )
    assert encoded[1][0].shape == (1, TARGET_FEATURE_LENGTH, N_MELS)
    assert encoded[1][1].shape == (1, TARGET_FEATURE_LENGTH)


def test_first_segment_context_remains_unavailable() -> None:
    from arrietty.training.spectrogram_diffusion_mel import N_MELS, TARGET_FEATURE_LENGTH

    item, _audio = _synthetic_spectrogram_item(position=0, audio_frames=64)

    assert item["context"].shape == (TARGET_FEATURE_LENGTH, N_MELS)
    assert item["context_mask"].shape == (TARGET_FEATURE_LENGTH,)
    assert not item["context_mask"].any()


def test_full_previous_segment_keeps_its_existing_context_mask() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.spectrogram_diffusion_mel import (
        N_MELS, TARGET_FEATURE_LENGTH, scale_features,
    )

    item, audio = _synthetic_spectrogram_item(
        position=1, audio_frames=2 * TARGET_FEATURE_LENGTH
    )

    assert item["context"].shape == (TARGET_FEATURE_LENGTH, N_MELS)
    assert item["context_mask"].all()
    assert torch.equal(item["context"], scale_features(audio[:TARGET_FEATURE_LENGTH]))


def test_midi_segment_without_available_previous_audio_has_no_context() -> None:
    from arrietty.training.spectrogram_diffusion_mel import N_MELS, TARGET_FEATURE_LENGTH

    item, _audio = _synthetic_spectrogram_item(position=3, audio_frames=64)

    assert item["context"].shape == (TARGET_FEATURE_LENGTH, N_MELS)
    assert item["context_mask"].shape == (TARGET_FEATURE_LENGTH,)
    assert not item["context_mask"].any()


def test_generation_reports_the_selected_missing_score_before_loading_weights(tmp_path: Path, monkeypatch) -> None:
    import arrietty.training.spectrogram_diffusion as backend

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("midi_path,audio_path\nmissing.mid,unused.wav\n", encoding="utf-8")
    config = _config()
    config.dataset.manifest_csv = manifest
    config.eval.adapter_path = tmp_path / "adapter"
    monkeypatch.setattr(backend, "_base_dir", lambda _config: pytest.fail("weights loaded"))
    with pytest.raises(ConfigError, match=r"generation MIDI file is missing: .*missing\.mid"):
        backend.generate_spectrogram_diffusion(config, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None)


def test_a_valid_minimal_row_routes_the_selected_relative_score(tmp_path: Path) -> None:
    from arrietty.training.spectrogram_diffusion_data import generation_midi_path

    (tmp_path / "score.mid").touch()
    (tmp_path / "audio.wav").touch()
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("midi_path,audio_path\nscore.mid,audio.wav\n", encoding="utf-8")
    config = _config()
    config.dataset.manifest_csv = manifest
    assert generation_midi_path(config) == tmp_path / "score.mid"


def test_explicit_score_bypasses_manifest_and_is_preflighted_before_weights(tmp_path: Path, monkeypatch) -> None:
    import arrietty.training.spectrogram_diffusion as backend

    score = tmp_path / "score.mid"
    score.touch()
    config = _config(midi_source=score)
    config.dataset.manifest_csv = tmp_path / "does-not-exist.csv"
    config.eval.adapter_path = tmp_path / "adapter"
    monkeypatch.setattr(backend, "midi_tokens", lambda _score: [[1]])
    monkeypatch.setattr(backend, "_base_dir", lambda _config: (_ for _ in ()).throw(RuntimeError("checkpoint boundary reached")))
    with pytest.raises(RuntimeError, match="checkpoint boundary reached"):
        backend.generate_spectrogram_diffusion(config, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None)


def test_generation_accepts_midi_only_manifest_before_loading_weights(tmp_path: Path, monkeypatch) -> None:
    import arrietty.training.spectrogram_diffusion as backend

    score = tmp_path / "score.mid"
    score.touch()
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("midi_path\nscore.mid\n", encoding="utf-8")
    config = _config()
    config.dataset.manifest_csv = manifest
    config.eval.adapter_path = tmp_path / "adapter"
    monkeypatch.setattr(backend, "midi_tokens", lambda _score: [[1]])
    monkeypatch.setattr(
        backend, "_base_dir",
        lambda _config: (_ for _ in ()).throw(RuntimeError("checkpoint boundary reached")),
    )
    with pytest.raises(RuntimeError, match="checkpoint boundary reached"):
        backend.generate_spectrogram_diffusion(
            config, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None
        )


def test_malformed_explicit_score_fails_before_loading_weights(tmp_path: Path, monkeypatch) -> None:
    import arrietty.training.spectrogram_diffusion as backend

    score = tmp_path / "broken.mid"
    score.write_bytes(b"not MIDI")
    config = _config(midi_source=score)
    config.eval.adapter_path = tmp_path / "adapter"
    monkeypatch.setattr(
        backend, "midi_tokens",
        lambda _score: (_ for _ in ()).throw(ConfigError("invalid MIDI payload")),
    )
    monkeypatch.setattr(backend, "_base_dir", lambda _config: pytest.fail("weights loaded"))
    with pytest.raises(ConfigError, match="invalid MIDI payload"):
        backend.generate_spectrogram_diffusion(
            config, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None
        )


@pytest.mark.parametrize(
    ("contents", "message"),
    [
        (None, "Spectrogram Diffusion manifest is missing"),
        ("audio_path\nrecording.wav\n", "has no 'midi_path' MIDI column"),
        ("midi_path,audio_path\n,recording.wav\n", "row 2 has no MIDI path"),
    ],
)
def test_generation_manifest_errors_are_clear(tmp_path: Path, contents: str | None, message: str) -> None:
    from arrietty.training.spectrogram_diffusion_data import generation_midi_path

    manifest = tmp_path / "manifest.csv"
    if contents is not None:
        manifest.write_text(contents, encoding="utf-8")
    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match=message):
        generation_midi_path(config)
