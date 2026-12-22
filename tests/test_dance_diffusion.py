"""Tests that the Dance Diffusion backend uses velocity prediction and its matching schedule."""

from __future__ import annotations

import csv
import hashlib
import math
import sys
from types import ModuleType
from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_dance_diffusion import (
    GENERATION_MODES,
    validate_dance_diffusion_config,
)
from arrietty.model_backends import dance_diffusion as backend

ROOT = Path(__file__).resolve().parent.parent
torch = pytest.importorskip("torch")


def test_load_unet_reconstructs_released_fourier_projection_and_loads_exactly(
    tmp_path: Path, monkeypatch
) -> None:
    from arrietty.training import dance_diffusion

    base = tmp_path / "maestro-150k"
    (base / "unet").mkdir(parents=True)
    (base / "unet/config.json").write_text(
        '{"extra_in_channels": 16, "flip_sin_to_cos": false}'
    )
    (base / "unet/diffusion_pytorch_model.bin").write_bytes(b"pinned")
    observed = {}

    class Model:
        @classmethod
        def from_config(cls, settings):
            observed["settings"] = settings
            return cls()

        def load_state_dict(self, state, strict=False):
            observed["state"] = state
            observed["strict"] = strict
            return [], []

    class Fourier:
        def __init__(self, **kwargs):
            observed["fourier"] = kwargs

    diffusers = ModuleType("diffusers")
    diffusers.UNet1DModel = Model
    embeddings = ModuleType("diffusers.models.embeddings")
    embeddings.GaussianFourierProjection = Fourier
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    monkeypatch.setitem(sys.modules, "diffusers.models.embeddings", embeddings)
    monkeypatch.setattr(
        dance_diffusion,
        "verify_dance_diffusion_assets",
        lambda path, variant: observed.update(verified=(path, variant)),
    )
    monkeypatch.setattr(
        torch, "load", lambda *args, **kwargs: {"weight": torch.ones(1)}
    )
    model, _ = dance_diffusion.load_unet(base)
    assert model.time_proj.__class__ is Fourier
    assert observed["verified"] == (base, "maestro-150k")
    assert observed["fourier"] == {
        "embedding_size": 8,
        "set_W_to_weight": False,
        "log": False,
        "flip_sin_to_cos": False,
    }
    assert observed["strict"] is False and set(observed["state"]) == {"weight"}


def test_load_unet_rejects_missing_or_unexpected_tensors(
    tmp_path: Path, monkeypatch
) -> None:
    from arrietty.training import dance_diffusion

    base = tmp_path / "maestro-150k"
    (base / "unet").mkdir(parents=True)
    (base / "unet/config.json").write_text('{"extra_in_channels": 16}')
    (base / "unet/diffusion_pytorch_model.bin").write_bytes(b"pinned")

    class Model:
        @classmethod
        def from_config(cls, _settings):
            return cls()

        def load_state_dict(self, _state, strict=False):
            return ["missing"], ["unexpected"]

    class Fourier:
        def __init__(self, **_kwargs):
            pass

    diffusers = ModuleType("diffusers")
    diffusers.UNet1DModel = Model
    embeddings = ModuleType("diffusers.models.embeddings")
    embeddings.GaussianFourierProjection = Fourier
    monkeypatch.setitem(sys.modules, "diffusers", diffusers)
    monkeypatch.setitem(sys.modules, "diffusers.models.embeddings", embeddings)
    monkeypatch.setattr(
        dance_diffusion, "verify_dance_diffusion_assets", lambda *_args: None
    )
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {})
    with pytest.raises(ConfigError, match="1 missing, 1 unexpected"):
        dance_diffusion.load_unet(base)


def _config(**overrides):
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "dance_diffusion" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.dance_diffusion, key, value)
    return config


# --- the schedule ---


def test_the_schedule_is_the_cosine_one() -> None:
    """`IPNDMScheduler` has no add_noise, so the forward process is written out. Its
    own betas are sin(t*pi/2)**2, which is what fixes these values."""
    from arrietty.training.dance_diffusion_schedule import alpha_sigma

    alpha, sigma = alpha_sigma(torch.tensor([0.0, 0.5, 1.0]))
    assert alpha.tolist() == pytest.approx([1.0, math.cos(math.pi / 4), 0.0], abs=1e-6)
    assert sigma.tolist() == pytest.approx([0.0, math.sin(math.pi / 4), 1.0], abs=1e-6)
    # Variance preserving: alpha^2 + sigma^2 == 1 at every point.
    assert (alpha**2 + sigma**2).tolist() == pytest.approx([1.0, 1.0, 1.0], abs=1e-6)


def test_at_t_zero_the_sample_is_untouched() -> None:
    from arrietty.training.dance_diffusion_schedule import add_noise

    sample = torch.randn(2, 2, 64)
    noise = torch.randn_like(sample)
    assert torch.allclose(add_noise(sample, noise, torch.zeros(2)), sample, atol=1e-6)


def test_at_t_one_only_the_noise_survives() -> None:
    from arrietty.training.dance_diffusion_schedule import add_noise

    sample = torch.randn(2, 2, 64)
    noise = torch.randn_like(sample)
    assert torch.allclose(add_noise(sample, noise, torch.ones(2)), noise, atol=1e-6)


def test_the_target_is_v_not_epsilon() -> None:
    """v = alpha * noise - sigma * x. At t=0 that is the noise; at t=1 it is -x."""
    from arrietty.training.dance_diffusion_schedule import velocity

    sample = torch.randn(3, 2, 64)
    noise = torch.randn_like(sample)
    assert torch.allclose(velocity(sample, noise, torch.zeros(3)), noise, atol=1e-6)
    assert torch.allclose(velocity(sample, noise, torch.ones(3)), -sample, atol=1e-6)


def test_the_schedule_broadcasts_per_example() -> None:
    """Each clip in a batch gets its own t, so a shared scalar would be wrong."""
    from arrietty.training.dance_diffusion_schedule import add_noise

    sample = torch.randn(2, 2, 8)
    noise = torch.randn_like(sample)
    noised = add_noise(sample, noise, torch.tensor([0.0, 1.0]))
    assert torch.allclose(noised[0], sample[0], atol=1e-6)
    assert torch.allclose(noised[1], noise[1], atol=1e-6)


def test_target_error_reports_both_candidates() -> None:
    from arrietty.training.dance_diffusion_schedule import target_error, velocity

    sample = torch.randn(2, 2, 64)
    noise = torch.randn_like(sample)
    timesteps = torch.full((2,), 0.6)
    perfect = velocity(sample, noise, timesteps)
    errors = target_error(perfect, sample, noise, timesteps)
    assert errors["v"] == pytest.approx(0.0, abs=1e-10)
    assert errors["epsilon"] > 0.1, "a v-predictor must look wrong against epsilon"


# --- config ---


def test_the_example_config_validates() -> None:
    validate_dance_diffusion_config(_config())


def test_the_clip_must_survive_the_downsampling_stack() -> None:
    with pytest.raises(ConfigError, match="multiple of 2048"):
        validate_dance_diffusion_config(_config(sample_size=65000))
    validate_dance_diffusion_config(_config(sample_size=65536))


def test_zero_means_follow_the_checkpoint() -> None:
    """Each variant has its own clip length, so there is no default to hard-code."""
    validate_dance_diffusion_config(_config(sample_size=0))


def test_variation_needs_a_source() -> None:
    with pytest.raises(ConfigError, match="needs variation_source"):
        validate_dance_diffusion_config(_config(generation_mode="variation"))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"num_inference_steps": 0}, "num_inference_steps"),
        ({"variation_strength": 0.0}, "variation_strength"),
        ({"variation_strength": 1.5}, "variation_strength"),
        ({"generation_mode": "prompted"}, "generation_mode"),
        ({"sample_size": -1}, "cannot be negative"),
    ],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_dance_diffusion_config(_config(**overrides))


# --- the backend module ---


def test_lora_targets_use_the_legacy_attention_naming() -> None:
    assert backend.ADAPTER_TARGETS == "query,key,value,proj_attn"
    assert "to_q" not in backend.ADAPTER_TARGETS, "that naming postdates these weights"


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert "MIT" in backend.READINESS["terms"]
    assert callable(backend.CONFIG_VALIDATOR)
    assert backend_attribute("dance_diffusion", "READINESS") is backend.READINESS


def test_there_is_no_conditioning_anywhere_in_the_surface() -> None:
    """A prompt field would be a lie: the model has no text encoder."""
    definitions = backend.build_node_definitions(
        ROOT, {"dance_diffusion_checkpoints": "checkpoints"}
    )
    keys = {
        field["key"]
        for definition in definitions.values()
        for field in definition.get("fields", [])
    }
    assert not (
        {"prompt", "negative_prompt", "guidance_scale", "caption_column"} & keys
    )

    sampler = {
        field["key"] for field in definitions["dance_diffusion_sampling"]["fields"]
    }
    assert set(GENERATION_MODES) <= set(
        next(
            f
            for f in definitions["dance_diffusion_sampling"]["fields"]
            if f["key"] == "generation_mode"
        )["options"]
    )
    assert "variation_source" in sampler


def test_the_caption_controls_are_hidden_on_the_dataset_node() -> None:
    assert "caption_column" in backend.DATASET_SOURCE_HIDDEN_FIELDS


def test_all_six_released_models_are_offered() -> None:
    from arrietty.config_dance_diffusion import VARIANTS
    from arrietty.dance_diffusion_assets import REPOS

    definitions = backend.build_node_definitions(
        ROOT, {"dance_diffusion_checkpoints": "checkpoints"}
    )
    options = next(
        field
        for field in definitions[backend.MODEL_NODE_TYPE]["fields"]
        if field["key"] == "model_variant"
    )["options"]
    assert set(options) == set(VARIANTS) == set(REPOS)


def test_the_weights_revisions_are_pinned() -> None:
    from arrietty.dance_diffusion_assets import ASSETS, REPOS, pins

    for variant, (_repo, revision) in REPOS.items():
        assert len(revision) == 40
        assert all(character in "0123456789abcdef" for character in revision)
        inventory = pins(variant)
        assert {
            "README.md",
            "model_index.json",
            "scheduler/scheduler_config.json",
            "unet/config.json",
        } <= set(inventory)
        weights = [
            name
            for name in inventory
            if name.startswith("unet/diffusion_pytorch_model.")
        ]
        assert len(weights) == 1
        assert all(
            size > 0 and len(digest) == 64 for size, digest in inventory.values()
        )
        assert ASSETS[variant]["terms"] == "mit"
    assert "unet/diffusion_pytorch_model.safetensors" in pins("jmann-large-580k")
    assert "unet/diffusion_pytorch_model.bin" not in pins("jmann-large-580k")


def test_exact_asset_publication_binds_repo_revision_and_rejects_foreign_root(
    tmp_path: Path, monkeypatch
) -> None:
    import hashlib
    from arrietty import dance_diffusion_assets as assets

    payloads = {
        "README.md": b"MIT terms",
        "model_index.json": b"{}",
        "scheduler/scheduler_config.json": b"{}",
        "unet/config.json": b"{}",
        "unet/diffusion_pytorch_model.bin": b"weights",
    }
    inventory = {
        name: (len(data), hashlib.sha256(data).hexdigest())
        for name, data in payloads.items()
    }
    monkeypatch.setitem(
        assets.ASSETS,
        "tiny",
        {
            "repo_id": "owner/model",
            "revision": "a" * 40,
            "terms": "mit",
            "files": {name: list(pin) for name, pin in inventory.items()},
        },
    )
    cache = tmp_path / "cache"
    cache.mkdir()
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        path = cache / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payloads[kwargs["filename"]])
        return str(path)

    monkeypatch.setattr(assets, "hf_hub_download", download)
    root = tmp_path / "assets"
    result = assets.download_dance_diffusion_checkpoints(root, "tiny")
    assert result["revision"] == "a" * 40
    assert {
        (row["repo_id"], row["revision"], row["filename"], row["repo_type"])
        for row in calls
    } == {("owner/model", "a" * 40, name, "model") for name in inventory}
    assets.verify_dance_diffusion_assets(root / "tiny", "tiny")
    alternate = root / "tiny" / "unet" / "diffusion_pytorch_model.safetensors"
    alternate.write_bytes(b"foreign alternate")
    with pytest.raises(RuntimeError, match="incomplete or invalid"):
        assets.verify_dance_diffusion_assets(root / "tiny", "tiny")
    alternate.unlink()
    foreign_parent = tmp_path / "foreign-parent"
    foreign = foreign_parent / "tiny"
    foreign.mkdir(parents=True)
    (foreign / "note").write_text("owned elsewhere")
    with pytest.raises(RuntimeError, match="incomplete or invalid"):
        assets.download_dance_diffusion_checkpoints(foreign_parent, "tiny")


def test_asset_publisher_accepts_hf_cache_symlinks_and_cleans_marker_failure(
    tmp_path: Path, monkeypatch
) -> None:
    from arrietty import dance_diffusion_assets as assets

    data = b"MIT"
    inventory = {"README.md": [len(data), hashlib.sha256(data).hexdigest()]}
    monkeypatch.setitem(
        assets.ASSETS,
        "tiny-link",
        {
            "repo_id": "owner/model",
            "revision": "b" * 40,
            "terms": "mit",
            "files": inventory,
        },
    )
    blob = tmp_path / "blob"
    blob.write_bytes(data)
    cache_link = tmp_path / "cache-link"
    cache_link.symlink_to(blob)
    monkeypatch.setattr(assets, "hf_hub_download", lambda **_kwargs: str(cache_link))
    root = tmp_path / "linked-cache-assets"
    assets.download_dance_diffusion_checkpoints(root, "tiny-link")
    assets.verify_dance_diffusion_assets(root / "tiny-link", "tiny-link")

    original_write_text = Path.write_text

    def fail_marker(path, value, *args, **kwargs):
        if path.name == assets.PROVENANCE_FILE and '"state": "staging"' in value:
            raise OSError("marker refused")
        return original_write_text(path, value, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_marker)
    failed_root = tmp_path / "marker-failure"
    with pytest.raises(OSError, match="marker refused"):
        assets.download_dance_diffusion_checkpoints(failed_root, "tiny-link")
    assert not list(failed_root.glob("*.partial")) and not list(
        failed_root.glob(".*.partial")
    )


def test_asset_publisher_cleans_nested_stage_after_mid_copy_hash_failure(
    tmp_path: Path, monkeypatch
) -> None:
    from arrietty import dance_diffusion_assets as assets

    good = b"terms"
    expected_weight = b"expected weight"
    files = {
        "README.md": [len(good), hashlib.sha256(good).hexdigest()],
        "unet/diffusion_pytorch_model.bin": [
            len(expected_weight),
            hashlib.sha256(expected_weight).hexdigest(),
        ],
    }
    monkeypatch.setitem(
        assets.ASSETS,
        "tiny-failure",
        {
            "repo_id": "owner/model",
            "revision": "c" * 40,
            "terms": "mit",
            "files": files,
        },
    )
    cache = tmp_path / "cache"
    cache.mkdir()

    def download(**kwargs):
        path = cache / kwargs["filename"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            good if kwargs["filename"] == "README.md" else b"corrupt weight"
        )
        return str(path)

    monkeypatch.setattr(assets, "hf_hub_download", download)
    root = tmp_path / "assets"
    with pytest.raises(RuntimeError, match="download mismatch"):
        assets.download_dance_diffusion_checkpoints(root, "tiny-failure")
    assert not (root / "tiny-failure").exists()
    assert not list(root.glob(".tiny-failure.*.partial"))


def test_no_generated_placeholder_survives() -> None:
    for name in (
        "src/arrietty/model_backends/dance_diffusion.py",
        "src/arrietty/configs/dance_diffusion.py",
        "src/arrietty/assets/dance_diffusion.py",
        "src/arrietty/training/dance_diffusion.py",
        "src/arrietty/training/dance_diffusion_data.py",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert (
            "TODO(integration)" not in text
        ), f"{name} still carries a scaffold marker"


# --- the dataset ---


def test_the_manifest_needs_only_audio(tmp_path: Path) -> None:
    from arrietty.training.dance_diffusion_data import DanceDiffusionManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["audio_path"])
        writer.writeheader()
        writer.writerow({"audio_path": "a.wav"})

    config = _config()
    config.dataset.manifest_csv = manifest
    dataset = DanceDiffusionManifestDataset(
        config, sample_rate=16000, channels=2, length=2048
    )
    assert len(dataset) == 1


def test_a_missing_audio_column_is_reported(tmp_path: Path) -> None:
    from arrietty.training.dance_diffusion_data import DanceDiffusionManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["caption"])
        writer.writeheader()
        writer.writerow({"caption": "x"})

    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match="audio and nothing else"):
        DanceDiffusionManifestDataset(
            config, sample_rate=16000, channels=2, length=2048
        )
