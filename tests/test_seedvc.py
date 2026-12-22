"""Tests for the Seed-VC backend.

These tests verify component sources, license terms, geometry and loader preconditions.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_seedvc import (
    HOP_LENGTH,
    N_MELS,
    SAMPLE_RATE,
    SeedVcConfig,
    validate_seedvc_config,
)
from arrietty.model_backends import seedvc as backend

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "SeedVC"


def _config(**overrides):
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "seedvc" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.seedvc, key, value)
    return config


# --- the released geometry ---


def test_the_geometry_is_the_presets() -> None:
    """Fixed by the checkpoint's mel head and the vocoder together."""
    assert (SAMPLE_RATE, HOP_LENGTH, N_MELS) == (22050, 256, 80)


def test_clip_frames_follow_the_hop() -> None:
    assert SeedVcConfig(clip_seconds=6.0).clip_frames == int(6.0 * SAMPLE_RATE) // HOP_LENGTH
    assert SeedVcConfig(clip_seconds=1.0).clip_frames == int(SAMPLE_RATE) // HOP_LENGTH


def test_the_data_module_uses_the_presets_spectrogram() -> None:
    from arrietty.training import seedvc_data as data

    assert (data.N_FFT, data.WIN_LENGTH) == (1024, 1024)
    assert (data.F_MIN, data.F_MAX) == (0, 8000)
    # Both the content encoder and the speaker encoder work at 16 kHz.
    assert data.CONTENT_RATE == 16000


def test_the_mel_is_the_vendored_one_not_a_reimplementation() -> None:
    """The vocoder was trained against upstream's HiFi-GAN-convention mel, which
    reflect-pads by (n_fft - hop) / 2 with center=False. torchaudio's centred default
    would shift every frame by half a window."""
    source = (ROOT / "src" / "arrietty" / "training" / "seedvc_data.py").read_text(encoding="utf-8")
    assert "from modules.audio import mel_spectrogram" in source
    assert "center=False" in source
    assert "MelSpectrogram" not in source, "the mel must not be reimplemented here"


# --- the component inventory and its terms ---


def test_every_component_is_pinned_to_a_full_revision() -> None:
    from arrietty.seedvc_assets import COMPONENTS

    assert len(COMPONENTS) == 6
    for repo, revision, _name, _destination, _licence, _what in COMPONENTS:
        assert revision is not None, f"{repo} is on a moving branch"
        assert len(revision) == 40, f"{repo} has a truncated revision: {revision}"
        assert all(character in "0123456789abcdef" for character in revision)


def test_the_components_come_from_four_repositories() -> None:
    """Four Hub repositories supply files; XLS-R is a fifth source, fetched by
    transformers on first use rather than pinned as a file list."""
    from arrietty.seedvc_assets import COMPONENTS, CONTENT_ENCODER

    assert len({repo for repo, *_rest in COMPONENTS}) == 4
    assert CONTENT_ENCODER not in {repo for repo, *_rest in COMPONENTS}


def test_the_vocoder_comes_from_cosyvoice_not_seed_vc() -> None:
    """Both repositories carry a `hift.pt`. Upstream loads CosyVoice's, and loads it
    strictly, so taking the other one would fail rather than sound subtly wrong."""
    from arrietty.seedvc_assets import COMPONENTS

    vocoder = next(row for row in COMPONENTS if row[3] == "hift.pt")
    assert vocoder[0] == "FunAudioLLM/CosyVoice-300M"

    loader = (ROOT / "src" / "arrietty" / "training" / "seedvc_loader.py").read_text(encoding="utf-8")
    assert "generator.load_state_dict(state)" in loader
    assert "strict=False" not in loader, "a tolerant load would accept the wrong hift.pt"


def test_each_artefact_carries_its_own_licence() -> None:
    from arrietty.seedvc_assets import licences

    terms = licences()
    assert terms["dit.pth"] == "GPL-3.0"
    assert terms["hift.pt"] == "Apache-2.0"
    assert terms["campplus_cn_common.bin"] == "Apache-2.0"
    assert terms["openvoice_converter.pth"] == "MIT"
    assert len(set(terms.values())) == 3, "three distinct licences across the assembly"


# --- the two upstream quirks ---


def test_the_loss_refuses_eval_mode() -> None:
    """Upstream's `CFM.forward` passes `prompt_lens` into its estimator's
    `mask_content` argument. In train mode the guard short-circuits; in eval mode it
    evaluates a tensor as a boolean and raises. Refusing up front says why."""
    import types

    from arrietty.training.seedvc import flow_matching_loss

    sleeping = types.SimpleNamespace(training=False)
    with pytest.raises(ConfigError, match="requires train mode"):
        flow_matching_loss(sleeping, None, None, None, None, None)


def test_the_loader_sets_up_the_estimators_caches() -> None:
    """Both of upstream's entry points call `setup_caches` first; without it the
    transformer raises "Caches must be initialized first". Doing it in the loader means
    neither the trainer nor the converter can forget."""
    loader = (ROOT / "src" / "arrietty" / "training" / "seedvc_loader.py").read_text(encoding="utf-8")
    assert "setup_caches" in loader
    assert "MAX_SEQUENCE = 8192" in loader


def test_the_perturber_refuses_a_channel_axis() -> None:
    """`extract_se` adds the channel axis itself. An extra one fails inside a reflect
    pad rather than anywhere informative, so the shape is checked at the door."""
    source = (ROOT / "src" / "arrietty" / "training" / "seedvc.py").read_text(encoding="utf-8")
    assert "waves.dim() != 2" in source
    assert "(batch, samples)" in source


def test_the_content_encoder_is_read_at_layer_twelve() -> None:
    from arrietty.training.seedvc_loader import CONTENT_ENCODER, CONTENT_LAYER

    assert CONTENT_LAYER == 12
    assert CONTENT_ENCODER == "facebook/wav2vec2-xls-r-300m"


# --- config ---


def test_the_example_config_validates() -> None:
    validate_seedvc_config(_config())


def test_a_reference_longer_than_the_clip_is_refused() -> None:
    with pytest.raises(ConfigError, match="leaves nothing"):
        validate_seedvc_config(_config(prompt_seconds=6.0, clip_seconds=6.0))


def test_a_clip_too_short_to_hold_a_prompt_is_refused() -> None:
    with pytest.raises(ConfigError, match="no room for a prompt"):
        validate_seedvc_config(_config(clip_seconds=0.1, prompt_seconds=0.05))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"clip_seconds": 0.0}, "clip_seconds"),
        ({"prompt_seconds": 0.0}, "reference voice IS the conditioning"),
        ({"no_prompt_probability": 1.0}, "no_prompt_probability"),
        ({"inference_steps": 0}, "inference_steps"),
        ({"guidance_scale": 6.0}, "guidance_scale"),
    ],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_seedvc_config(_config(**overrides))


# --- the backend module ---


def test_the_adapter_targets_the_fused_projection() -> None:
    """`wqkv` is a fused query/key/value Linear - reachable, unlike MuseMorphose's
    fused raw parameter."""
    assert backend.ADAPTER_TARGETS == "wqkv,wo,w1,w2,w3"
    assert "q_proj" not in backend.ADAPTER_TARGETS
    assert "to_q" not in backend.ADAPTER_TARGETS


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert "GPL-3.0" in backend.READINESS["terms"]
    assert callable(backend.CONFIG_VALIDATOR)
    assert backend_attribute("seedvc", "READINESS") is backend.READINESS


def test_the_readiness_note_states_the_copyleft() -> None:
    """A user picking this backend needs to know before training, not after."""
    note = backend.READINESS["note"]
    assert "GPL-3.0" in note
    assert "adapter" in note


def test_the_objective_node_is_required_not_optional() -> None:
    """Timbre perturbation is the objective; leaving the node off would silently train
    a reconstructor."""
    definitions = backend.build_node_definitions(
        ROOT, {"seedvc_checkpoints": "checkpoints", "seedvc_vendor": "vendor/SeedVC"}
    )
    trainer = definitions[backend.TRAINER_NODE_TYPE]
    objective = next(port for port in trainer["inputs"] if port["key"] == "objective")
    assert objective["required"] is True
    fields = {field["key"] for field in definitions["seedvc_objective"]["fields"]}
    assert "timbre_perturbation" in fields


def test_there_is_no_prompt_or_caption_in_the_surface() -> None:
    definitions = backend.build_node_definitions(
        ROOT, {"seedvc_checkpoints": "checkpoints", "seedvc_vendor": "vendor/SeedVC"}
    )
    keys = {
        field["key"]
        for definition in definitions.values()
        for field in definition.get("fields", [])
    }
    assert not ({"prompt", "negative_prompt", "caption_column"} & keys)
    assert "caption_column" in backend.DATASET_SOURCE_HIDDEN_FIELDS
    conversion = {field["key"] for field in definitions["seedvc_conversion"]["fields"]}
    assert "reference_audio" in conversion


def test_no_generated_placeholder_survives() -> None:
    for name in (
        "src/arrietty/model_backends/seedvc.py",
        "src/arrietty/configs/seedvc.py",
        "src/arrietty/assets/seedvc.py",
        "src/arrietty/training/seedvc.py",
        "src/arrietty/training/seedvc_data.py",
        "src/arrietty/training/seedvc_loader.py",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "TODO(integration)" not in text, f"{name} still carries a scaffold marker"


# --- the vendored tree ---


def test_the_vendored_tree_notices_its_copyleft_and_its_consequence() -> None:
    if not VENDOR.is_dir():
        pytest.skip("vendor/SeedVC is absent (wheel-only environment)")
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    assert "51383efd921027683c89e5348211d93ff12ac2a8" in notice
    assert "GPL-3.0" in notice
    # The consequence, not just the label.
    assert "derivative" in notice.lower()
    assert (VENDOR / "LICENSE").is_file()


def test_the_notice_explains_which_preset_and_why() -> None:
    if not VENDOR.is_dir():
        pytest.skip("vendor/SeedVC is absent")
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    assert "xlsr_tiny" in notice
    assert "BigVGAN" in notice, "the reason for the choice has to survive with it"


def test_the_vendored_tree_is_not_edited() -> None:
    if not VENDOR.is_dir():
        pytest.skip("vendor/SeedVC is absent")
    for path in (VENDOR / "modules").rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="replace")
        assert "arrietty" not in text.lower(), f"{path} has been edited"


def test_the_preset_the_loader_names_exists() -> None:
    if not VENDOR.is_dir():
        pytest.skip("vendor/SeedVC is absent")
    from arrietty.training.seedvc_loader import PRESET, VOCODER_CONFIG

    assert (VENDOR / PRESET).is_file()
    assert (VENDOR / VOCODER_CONFIG).is_file()


# --- the dataset ---


def test_the_manifest_needs_only_audio(tmp_path: Path) -> None:
    from arrietty.training.seedvc_data import SeedVcManifestDataset

    (tmp_path / "a.wav").touch()
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["audio_path"])
        writer.writeheader()
        writer.writerow({"audio_path": "a.wav"})

    config = _config()
    config.dataset.manifest_csv = manifest
    dataset = SeedVcManifestDataset(config)
    assert len(dataset) == 1
    assert dataset.audio_path(0) == tmp_path / "a.wav"


def test_a_manifest_with_only_transcripts_is_refused(tmp_path: Path) -> None:
    from arrietty.training.seedvc_data import SeedVcManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["transcript"])
        writer.writeheader()
        writer.writerow({"transcript": "hello"})

    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match="no transcripts and no speaker labels"):
        SeedVcManifestDataset(config)


def test_generation_reports_the_selected_missing_source_before_loading_weights(tmp_path: Path, monkeypatch) -> None:
    import arrietty.training.seedvc as backend

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path\nmissing.wav\n", encoding="utf-8")
    config = _config(reference_audio=tmp_path / "reference.wav")
    config.dataset.manifest_csv = manifest
    config.eval.adapter_path = tmp_path / "adapter"
    monkeypatch.setattr(backend, "_base_dir", lambda _config: pytest.fail("weights loaded"))
    with pytest.raises(ConfigError, match=r"source audio file is missing: .*missing\.wav"):
        backend.generate_seedvc(config, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None)


def test_explicit_source_bypasses_manifest_and_is_preflighted_before_weights(tmp_path: Path, monkeypatch) -> None:
    import arrietty.training.seedvc as backend

    source = tmp_path / "source.wav"
    reference = tmp_path / "reference.wav"
    source.touch()
    reference.touch()
    config = _config(source_audio=source, reference_audio=reference)
    config.dataset.manifest_csv = tmp_path / "does-not-exist.csv"
    config.eval.adapter_path = tmp_path / "adapter"
    monkeypatch.setattr(backend, "_base_dir", lambda _config: (_ for _ in ()).throw(RuntimeError("checkpoint boundary reached")))
    with pytest.raises(RuntimeError, match="checkpoint boundary reached"):
        backend.generate_seedvc(config, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None)


@pytest.mark.parametrize("mode", ["train", "generate"])
@pytest.mark.parametrize("origin", ["template", "saved"])
def test_seedvc_graphs_resolve_the_shipped_vendor_tree(
    project_root: Path, tmp_path: Path, mode: str, origin: str,
) -> None:
    import json

    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph, _template_graph
    from arrietty.training.seedvc_loader import vendor_root

    root = project_root.resolve()
    if origin == "template":
        factory = _template_graph if mode == "train" else _inference_template_graph
        graph = factory(root, "seedvc")
    else:
        stem = "training" if mode == "train" else "inference"
        graph_path = root / "configs" / "seedvc" / f"workflow-{stem}.json"
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
    if mode == "generate":
        stack = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
        stack["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
        source = tmp_path / "source.wav"
        source.touch()
        conversion = next(node for node in graph["nodes"] if node["type"] == "seedvc_conversion")
        conversion["params"]["source_audio"] = str(source)
    config = compile_graph_spec(graph, project_root=root).config
    assert config.run_mode == mode
    resolved = vendor_root(config)
    assert resolved == root / "vendor" / "SeedVC"
    assert (resolved / "modules" / "commons.py").is_file()


def test_upstream_context_blocks_inprocess_gpl_import_even_with_worker_env(monkeypatch) -> None:
    from arrietty.training.seedvc_loader import upstream_context

    monkeypatch.setenv("ARRIETTY_SEEDVC_WORKER", "1")
    config = _config()
    with pytest.raises(ConfigError, match="GPL-3.0"):
        with upstream_context(config):
            pass


def test_seedvc_worker_env_remaps_existing_cuda_mask_and_strips_pythonpath(monkeypatch) -> None:
    from arrietty.training.seedvc_loader import seedvc_worker_env

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.setenv("PYTHONPATH", "/should/not/leak")
    monkeypatch.setenv("ARRIETTY_SEEDVC_WORKER", "1")
    dev0, env0 = seedvc_worker_env("cuda:0")
    assert dev0 == "cuda:0"
    assert env0["CUDA_VISIBLE_DEVICES"] == "2"
    assert "PYTHONPATH" not in env0
    assert "ARRIETTY_SEEDVC_WORKER" not in env0
    dev1, env1 = seedvc_worker_env("cuda:1")
    assert dev1 == "cuda:0"
    assert env1["CUDA_VISIBLE_DEVICES"] == "3"


def test_resolve_seedvc_python_rejects_host_interpreter(monkeypatch) -> None:
    import sys

    from arrietty.training.seedvc_loader import resolve_seedvc_python

    monkeypatch.setenv("ARRIETTY_SEEDVC_PYTHON", sys.executable)
    with pytest.raises(ConfigError, match="isolated venv interpreter"):
        resolve_seedvc_python()


def test_resolve_seedvc_python_uses_managed_backend_environment(tmp_path: Path, monkeypatch) -> None:
    import arrietty.backend_environments as be
    from arrietty.training.seedvc_loader import resolve_seedvc_python

    monkeypatch.delenv("ARRIETTY_SEEDVC_PYTHON", raising=False)
    fake_venv = tmp_path / "backends" / "seedvc"
    fake_py = fake_venv / ("Scripts" if Path("C:/").exists() else "bin") / ("python.exe" if Path("C:/").exists() else "python")
    fake_py.parent.mkdir(parents=True, exist_ok=True)
    fake_py.write_bytes(b"")
    fake_env = be.BackendEnvironment(
        backend="seedvc",
        extra="seedvc",
        root=fake_venv,
        python=fake_py,
        package_version="0.3.1",
        valid=True,
    )
    monkeypatch.setattr(be, "backend_environment", lambda name, **kw: fake_env if name == "seedvc" else None)
    resolved = resolve_seedvc_python()
    assert resolved == [str(fake_py)]
