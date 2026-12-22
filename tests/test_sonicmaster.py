"""Pin SonicMaster's degraded-to-clean flow direction and VAE release identity."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError
from arrietty.config_sonicmaster import (
    AUDIO_SEQ_LEN,
    CHANNELS,
    CHUNK_SECONDS,
    MAX_DURATION,
    OVERLAP_SECONDS,
    SAMPLE_RATE,
    SonicMasterConfig,
    validate_sonicmaster_config,
)
from arrietty.model_backends import sonicmaster as backend

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "SonicMaster"


def _flat(path: Path) -> str:
    """A file's text with line wrapping collapsed, so a phrase split across two lines by
    the formatter still matches."""
    return re.sub(r"\s+", " ", path.read_text(encoding="utf-8"))


def _string_arguments(path: Path) -> set[str]:
    """Every string literal passed to a call, by AST.

    Searching the raw text cannot tell a call from a docstring that explains why the
    call is NOT made - and both of these files explain exactly that, so a text search
    fails on its own documentation."""
    import ast

    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call):
            for argument in list(node.args) + [kw.value for kw in node.keywords]:
                if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
                    found.add(argument.value)
    return found


def _called_names(path: Path) -> set[str]:
    """Every function name that is actually called in a file."""
    import ast

    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call):
            target = node.func
            if isinstance(target, ast.Attribute):
                names.add(target.attr)
            elif isinstance(target, ast.Name):
                names.add(target.id)
    return names


def _config(**overrides):
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "sonicmaster" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.sonicmaster, key, value)
    return config


# --- the direction of the flow ---


def test_the_flow_starts_at_the_degraded_audio_not_at_noise() -> None:
    """Upstream's training target is `clean_latents - degraded_latents` and the
    interpolation runs between those two; inference is handed the encoded input as its
    starting latent. There is no noise anywhere. Wiring it the usual way - noise to
    data - trains a perfectly good unconditional music model that ignores the recording
    it was given, and nothing errors."""
    module = ROOT / "src" / "arrietty" / "training" / "sonicmaster.py"
    assert "The starting latent IS the degraded audio" in _flat(module)
    # By AST, not by text: the docstring explains that `randn_like` is what NOT to do.
    called = _called_names(module)
    assert not called & {"randn", "randn_like"}, "no noise belongs in this inference path"

    upstream = _flat(VENDOR / "model.py")
    assert "target = latents - deg_latents" in upstream
    assert "(1.0 - u_expanded) * deg_latents + u_expanded * latents" in upstream


def test_the_data_module_records_the_objective() -> None:
    source = _flat(ROOT / "src" / "arrietty" / "training" / "sonicmaster_data.py")
    assert "there is no noise anywhere" in source


# --- audio preparation ---


def test_mono_becomes_dual_mono_and_wide_is_truncated() -> None:
    """The Oobleck VAE is stereo. Upstream duplicates a mono channel and truncates
    anything wider to the first two - both lossy in ways worth being explicit about."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from arrietty.training.sonicmaster import prepare_audio

    mono = torch.zeros(1, SAMPLE_RATE)
    assert prepare_audio(mono, SAMPLE_RATE).shape[0] == CHANNELS

    wide = torch.arange(6 * 100, dtype=torch.float32).reshape(6, 100)
    prepared = prepare_audio(wide, SAMPLE_RATE)
    assert prepared.shape[0] == CHANNELS
    assert torch.equal(prepared, wide[:CHANNELS])


def test_a_different_rate_is_resampled() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    from arrietty.training.sonicmaster import prepare_audio

    at_16k = torch.zeros(2, 16_000)
    prepared = prepare_audio(at_16k, 16_000)
    assert prepared.shape[0] == CHANNELS
    # One second at 16 kHz becomes one second at 44.1 kHz.
    assert abs(prepared.shape[1] - SAMPLE_RATE) < 100


# --- chunking, whose overlap does two jobs ---


def test_chunks_are_fixed_length_with_a_constant_stride() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.sonicmaster import chunk_audio

    waveform = torch.arange(2 * 250, dtype=torch.float32).reshape(2, 250)
    chunks = chunk_audio(waveform, chunk=100, overlap=40)
    # stride 60: starts at 0, 60, 120, 180, 240 -> five chunks, the last mostly padding
    assert len(chunks) == 5
    assert all(piece.shape == (2, 100) for piece in chunks)
    assert torch.equal(chunks[1][:, :40], waveform[:, 60:100])


def test_the_crossfade_is_linear_and_length_preserving() -> None:
    """Two chunks of length n overlapping by k stitch to 2n - k samples, with the
    overlap a straight ramp between them."""
    torch = pytest.importorskip("torch")
    from arrietty.training.sonicmaster import crossfade

    first = torch.ones(1, 2, 100)
    second = torch.zeros(1, 2, 100)
    stitched = crossfade([first, second], overlap=40)
    assert stitched.shape == (1, 2, 160)
    assert stitched[0, 0, 0] == pytest.approx(1.0)
    assert stitched[0, 0, -1] == pytest.approx(0.0)
    ramp = stitched[0, 0, 60:100]
    assert ramp[0] > ramp[-1], "the fade runs from the first chunk to the second"
    assert ramp[0] == pytest.approx(1.0)


def test_the_output_is_trimmed_back_to_the_input_length() -> None:
    """The stitched output is trimmed to the original input length after chunk padding."""
    source = _flat(ROOT / "src" / "arrietty" / "training" / "sonicmaster.py")
    assert "Trim back to the input length" in source
    assert "final[..., :original]" in source


def test_the_overlap_must_be_smaller_than_the_chunk() -> None:
    with pytest.raises(ConfigError, match="conditioning carried into the next chunk"):
        validate_sonicmaster_config(_config(overlap_seconds=CHUNK_SECONDS))
    with pytest.raises(ConfigError, match="conditioning carried into the next chunk"):
        validate_sonicmaster_config(_config(overlap_seconds=0))


def test_the_chunk_cannot_exceed_the_trained_duration() -> None:
    """The released conditioning window remains `audio_seq_len` frames and the
    duration embedder was fitted over 0..30 seconds. Short encoded clips may have fewer
    rotary positions without changing that learned window."""
    assert AUDIO_SEQ_LEN == 645 and MAX_DURATION == 30
    with pytest.raises(ConfigError, match="duration embedder"):
        validate_sonicmaster_config(_config(chunk_seconds=MAX_DURATION + 1))


def test_the_duration_tensor_is_built_on_the_device() -> None:
    """`encode_duration` multiplies the duration straight into a registered buffer
    without moving it, so a CPU tensor fails several frames deep inside the positional
    embedding - with a message that never mentions duration."""
    source = _flat(ROOT / "src" / "arrietty" / "training" / "sonicmaster.py")
    assert "torch.tensor( [config.sonicmaster.chunk_seconds], device=device )" in source


# --- guidance, which is off by default ---


def test_guidance_is_inactive_at_upstreams_default() -> None:
    """Classifier-free guidance is active only when guidance_scale > 1.0;
    the default 1.0 leaves the unconditional branch inactive."""
    assert SonicMasterConfig().guidance_scale == 1.0
    assert SonicMasterConfig(guidance_scale=1.0).guidance_is_active() is False
    assert SonicMasterConfig(guidance_scale=1.0001).guidance_is_active() is True

    upstream = (VENDOR / "model.py").read_text(encoding="utf-8")
    assert "classifier_free_guidance = guidance_scale > 1.0" in upstream


# --- the VAE, and the mirror ---


def test_the_mirrored_vae_is_pinned_by_digest() -> None:
    """The official repository is gated. Two unrelated mirrors carry the file at the
    same size and sha256, which is what makes the substitution provable rather than
    trusted - so the digest is checked on download and a mismatch is fatal."""
    from arrietty.sonicmaster_assets import (
        VAE_BYTES,
        VAE_OFFICIAL,
        VAE_REPO,
        VAE_SHA256,
    )

    assert VAE_OFFICIAL == "stabilityai/stable-audio-open-1.0"
    assert VAE_REPO[0] != VAE_OFFICIAL, "the gated repository is not the download source"
    assert len(VAE_SHA256) == 64
    assert VAE_BYTES == 624_490_240
    assets = (ROOT / "src" / "arrietty" / "assets" / "sonicmaster.py").read_text(encoding="utf-8")
    assert "ylacombe/stable-audio-1.0" in assets, "the corroborating mirror should be named"
    assert "gated" in assets


def test_the_terms_record_that_the_vae_is_not_apache() -> None:
    assert "Apache-2.0" in backend.READINESS["terms"]
    assert "Stability" in backend.READINESS["terms"]
    assert "GATED" in backend.READINESS["terms"]


def test_the_loader_never_reaches_for_the_gated_repository() -> None:
    """The repository is named in prose - that is where the substitution is explained -
    but it must never be the argument to a loader call."""
    module = ROOT / "src" / "arrietty" / "training" / "sonicmaster_runtime.py"
    arguments = _string_arguments(module)
    assert not any(value.startswith("stabilityai/") for value in arguments)
    assert "AutoencoderOobleck.from_pretrained(str(path))" in module.read_text(encoding="utf-8")


def test_every_revision_is_pinned() -> None:
    from arrietty.sonicmaster_assets import REPOS, TEXT_ENCODER_REPO, VAE_REPO

    revisions = [revision for _repo, revision in REPOS.values()]
    revisions += [TEXT_ENCODER_REPO[1], VAE_REPO[1]]
    for revision in revisions:
        assert len(revision) == 40
        assert all(character in "0123456789abcdef" for character in revision)


# --- the vendored tree ---


def test_the_vendored_tree_is_apache_and_complete() -> None:
    from arrietty.vendor_contracts import VENDOR_CONTRACTS

    assert (VENDOR / "LICENSE").is_file()
    assert "Apache License" in (VENDOR / "LICENSE").read_text(encoding="utf-8")[:200]
    for name in VENDOR_CONTRACTS["sonicmaster"].required_files:
        assert (VENDOR / name).is_file(), f"{name} is required but not vendored"


def test_the_text_encoder_is_loaded_from_disk() -> None:
    """`TangoFlux.__init__` falls back to `from_pretrained("google/flan-t5-large")`,
    which reaches for the hub every time a model is constructed - including inside a
    training run."""
    source = (ROOT / "src" / "arrietty" / "training" / "sonicmaster_runtime.py").read_text(
        encoding="utf-8"
    )
    assert "text_encoder_dir=str(encoder)" in source


# --- config ---


def test_the_example_config_validates() -> None:
    validate_sonicmaster_config(_config())


def test_generation_without_audio_is_refused() -> None:
    config = _config(source_audio=None)
    config.run_mode = "generate"
    with pytest.raises(ConfigError, match="needs audio to work on"):
        validate_sonicmaster_config(config)


def test_generation_without_an_instruction_is_refused(tmp_path: Path) -> None:
    audio = tmp_path / "take.wav"
    audio.write_bytes(b"RIFF")
    config = _config(source_audio=audio, prompt="   ")
    config.run_mode = "generate"
    with pytest.raises(ConfigError, match="prompt is required"):
        validate_sonicmaster_config(config)


def test_saved_inference_workflow_uses_decodable_synthetic_example() -> None:
    import soundfile as sf
    from arrietty.graph_compile import compile_graph_spec

    graph = json.loads((ROOT / "configs/sonicmaster/workflow-inference.json").read_text(encoding="utf-8"))
    instruction = next(node for node in graph["nodes"] if node["id"] == "instruction")
    assert instruction["params"]["source_audio"] == "vendor/ArriettyExamples/synthetic_phrase.wav"
    config = compile_graph_spec(graph, project_root=ROOT).config
    source = config.sonicmaster.source_audio
    assert source is not None and source.is_file()
    assert hashlib.sha256(source.read_bytes()).hexdigest() == (
        "d1875356d268088b584b98b1c34e7f9e6d7c1a74ca196c90e6f31b40676ef6de"
    )
    info = sf.info(source)
    assert (info.samplerate, info.channels, round(info.duration)) == (22_050, 1, 12)


def test_example_source_resolves_from_installed_bundle_when_checkout_is_absent(
    tmp_path: Path, monkeypatch,
) -> None:
    from arrietty import config_sonicmaster

    bundled = tmp_path / "site-packages" / "arrietty" / "_vendor" / "ArriettyExamples"
    sample = bundled / "synthetic_phrase.wav"
    sample.parent.mkdir(parents=True)
    sample.write_bytes((ROOT / config_sonicmaster.EXAMPLE_SOURCE).read_bytes())
    monkeypatch.setattr(config_sonicmaster, "bundled_auxiliary_source", lambda _directory: bundled)
    root = tmp_path / "different-project"
    root.mkdir()

    default = config_sonicmaster.SonicMasterConfig.from_dict(
        {"source_audio": config_sonicmaster.EXAMPLE_SOURCE}, base_dir=root,
    )
    assert default.source_audio == sample
    custom = config_sonicmaster.SonicMasterConfig.from_dict(
        {"source_audio": "my-own.wav"}, base_dir=root,
    )
    assert custom.source_audio == root / "my-own.wav"


def test_example_source_resolves_from_source_checkout_for_another_project(
    tmp_path: Path, monkeypatch,
) -> None:
    from arrietty import config_sonicmaster

    monkeypatch.setattr(config_sonicmaster, "__file__", str(ROOT / "src/arrietty/configs/sonicmaster.py"))

    monkeypatch.setattr(
        config_sonicmaster,
        "bundled_auxiliary_source",
        lambda _directory: tmp_path / "missing-installed-vendor",
    )
    config = config_sonicmaster.SonicMasterConfig.from_dict(
        {"source_audio": config_sonicmaster.EXAMPLE_SOURCE}, base_dir=tmp_path,
    )
    assert config.source_audio == ROOT / config_sonicmaster.EXAMPLE_SOURCE


def test_generation_rejects_damaged_audio_before_weight_load(tmp_path: Path, monkeypatch) -> None:
    import torchaudio
    from arrietty.training import sonicmaster

    loaded = []
    def damaged(_path: str) -> None:
        raise RuntimeError("damaged audio")

    monkeypatch.setattr(torchaudio, "load", damaged)
    monkeypatch.setattr(sonicmaster, "upstream_context", lambda _config: loaded.append(True))
    config = SimpleNamespace(
        eval=SimpleNamespace(adapter_path=tmp_path / "adapter", seed=0),
        trainer=SimpleNamespace(device="cpu"),
        sonicmaster=SimpleNamespace(source_audio=tmp_path / "damaged.wav"),
    )
    with pytest.raises(ConfigError, match="cannot decode source audio.*damaged audio"):
        sonicmaster.generate_sonicmaster(config, run_dir=tmp_path,
                                         log_event=lambda *_args: None, update_metrics=lambda *_args: None)
    assert not loaded


def test_empty_source_audio_is_rejected_before_chunking() -> None:
    import torch
    from arrietty.training.sonicmaster import prepare_audio

    with pytest.raises(ConfigError, match="at least one channel and one sample"):
        prepare_audio(torch.empty((2, 0)), SAMPLE_RATE)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"chunk_seconds": 0}, "chunk_seconds"),
        ({"num_inference_steps": 0}, "num_inference_steps"),
        ({"guidance_scale": -1.0}, "guidance_scale"),
        ({"solver": "heun"}, "solver"),
    ],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_sonicmaster_config(_config(**overrides))


def test_the_config_survives_being_written_back_out() -> None:
    """`source_audio` is a Path and every run dumps `config.resolved.yaml` through
    `yaml.safe_dump`, which refuses one."""
    from arrietty.config_io import dump_run_config

    text = dump_run_config(_config(source_audio=Path("/tmp/take.wav")))
    assert "take.wav" in text
    assert "PosixPath" not in text and "WindowsPath" not in text


# --- the data path ---


def test_the_manifest_needs_all_three_columns(tmp_path: Path) -> None:
    from arrietty.training.sonicmaster_data import SonicMasterManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["audio_path", "caption"])
        writer.writeheader()
        writer.writerow({"audio_path": "a.wav", "caption": "dereverb"})

    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match="learns a transformation"):
        SonicMasterManifestDataset(config, None, None)


# --- the backend module ---


def test_the_adapter_targets_diffusers_attention_naming() -> None:
    """The backbone is a `FluxTransformer2DModel`. `c_attn` is GPT-2's and `q_proj` is
    BART's; neither matches anything here."""
    assert backend.ADAPTER_TARGETS == "to_q,to_k,to_v,to_out.0"
    for absent in ("c_attn", "q_proj"):
        assert absent not in backend.ADAPTER_TARGETS


def test_the_trainer_refuses_to_train_the_text_encoder() -> None:
    source = (ROOT / "src" / "arrietty" / "training" / "sonicmaster.py").read_text(
        encoding="utf-8"
    )
    assert "reached the frozen text encoder" in source


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert callable(backend.CONFIG_VALIDATOR)
    assert backend_attribute("sonicmaster", "READINESS") is backend.READINESS


def test_the_instruction_is_an_inference_control_only() -> None:
    trainer_sources = {edge["source"] for edge in backend.build_template_extra_edges()}
    assert "instruction" not in trainer_sources
    inference_sources = {edge["source"] for edge in backend.build_inference_extra_edges()}
    assert "instruction" in inference_sources


def test_the_vendor_path_reaches_the_compiled_payload() -> None:
    payload = {"lora": {}, "trainer": {}}
    backend.extend_compile_payload(
        payload,
        model_node={"params": {"vendor_repo": str(VENDOR)}},
        optional_inputs={},
        output_dir=ROOT,
    )
    assert payload["trainer"]["vendor_repo"].endswith("SonicMaster")
    assert payload["sonicmaster"]["chunk_seconds"] == CHUNK_SECONDS
    assert payload["sonicmaster"]["overlap_seconds"] == OVERLAP_SECONDS


def test_no_generated_placeholder_survives() -> None:
    for name in (
        "src/arrietty/model_backends/sonicmaster.py",
        "src/arrietty/configs/sonicmaster.py",
        "src/arrietty/assets/sonicmaster.py",
        "src/arrietty/training/sonicmaster.py",
        "src/arrietty/training/sonicmaster_data.py",
        "src/arrietty/training/sonicmaster_runtime.py",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "TODO(integration)" not in text, f"{name} still carries a scaffold marker"
