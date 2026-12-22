"""Tests for the VampNet backend.

The tests cover masked-position loss, mask assembly, and vendored source markers.
See vendor/VampNet/UPSTREAM_NOTICE.md for source changes and terms.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_vampnet import STAGES, validate_vampnet_config
from arrietty.model_backends import vampnet as backend
from arrietty.training.vampnet_data import HOP_LENGTH, SAMPLE_RATE, clip_samples

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "VampNet"


def _config(**overrides):
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "vampnet" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.vampnet, key, value)
    return config


# --- the codec geometry ---


def test_a_clip_is_a_whole_number_of_codec_frames() -> None:
    """A partial frame would make one token stand for less audio than every other."""
    for seconds in (1.0, 3.5, 10.0):
        samples = clip_samples(seconds)
        assert samples % HOP_LENGTH == 0
        assert samples <= seconds * SAMPLE_RATE
    assert clip_samples(10.0) // HOP_LENGTH == int(10.0 * SAMPLE_RATE) // HOP_LENGTH


def test_a_clip_is_never_zero_frames() -> None:
    assert clip_samples(0.001) == HOP_LENGTH


def test_the_codec_rate_is_the_released_one() -> None:
    assert (SAMPLE_RATE, HOP_LENGTH) == (44100, 768)


# --- the objective ---


def test_the_loss_supervises_only_the_masked_positions() -> None:
    """Upstream writes IGNORE_INDEX into every unmasked target. Supervising them too
    would train a copier: the loss falls faster and the vamping gets worse."""
    source = (ROOT / "src" / "arrietty" / "training" / "vampnet.py").read_text(encoding="utf-8")
    assert "masked_fill(~flat_mask.bool(), IGNORE_INDEX)" in source
    assert "ignore_index=IGNORE_INDEX" in source
    from arrietty.training.vampnet import IGNORE_INDEX

    assert IGNORE_INDEX == -100


def test_the_conditioning_codebooks_are_never_masked() -> None:
    """The fine stage refines what the coarse stage wrote, so it must see it."""
    source = (ROOT / "src" / "arrietty" / "training" / "vampnet.py").read_text(encoding="utf-8")
    assert "codebook_unmask(mask, model.n_conditioning_codebooks)" in source


def test_the_masking_ratio_comes_from_a_sobol_sequence() -> None:
    """Upstream's choice, not a uniform draw: it covers the range evenly per batch."""
    source = (ROOT / "src" / "arrietty" / "training" / "vampnet.py").read_text(encoding="utf-8")
    assert "SobolEngine" in source


# --- config ---


def test_the_example_config_validates() -> None:
    validate_vampnet_config(_config())


def test_training_refuses_the_both_stage() -> None:
    """`both` is a generation convenience; an adapter belongs to one stage."""
    assert "both" in STAGES
    config = _config(stage="both")
    validate_vampnet_config(config)  # valid as configuration
    from arrietty.training.vampnet import train_vampnet_lora

    with pytest.raises(ConfigError, match="train one stage at a time"):
        train_vampnet_lora(config, run_dir=ROOT, log_event=lambda *a: None,
                           update_metrics=lambda *a: None)


def test_both_stage_is_selectable_and_compiles_for_generation(project_root: Path, tmp_path: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph

    definitions = backend.build_node_definitions(
        project_root, {"vampnet_checkpoints": "checkpoints", "vampnet_vendor": "vendor/VampNet"}
    )
    field = next(item for item in definitions[backend.MODEL_NODE_TYPE]["fields"] if item["key"] == "stage")
    assert "both" in field["options"] and "generation" in field["help"]
    graph = _inference_template_graph(project_root, "vampnet")
    model = next(node for node in graph["nodes"] if node["type"] == backend.MODEL_NODE_TYPE)
    model["params"]["stage"] = "both"
    stack = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
    stack["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
    source = tmp_path / "source.wav"
    source.touch()
    sampling = next(node for node in graph["nodes"] if node["type"] == "vampnet_sampling")
    sampling["params"]["variation_source"] = str(source)
    assert compile_graph_spec(graph, project_root=project_root).config.vampnet.stage == "both"


def test_both_stage_chunks_preserve_mask_and_fine_conditioning() -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from arrietty.training.vampnet import _generate_both_tokens

    class Model:
        def __init__(self, books, conditioning, change):
            self.n_codebooks = books
            self.n_conditioning_codebooks = conditioning
            self.change = change
            self.calls = []

        def generate(self, **kwargs):
            self.calls.append({key: value.clone() if torch.is_tensor(value) else value for key, value in kwargs.items()})
            return kwargs["start_tokens"] + self.change

    coarse, fine = Model(4, 0, 1000), Model(14, 4, 2000)
    section = SimpleNamespace(sampling_steps=5, temperature=0.75, typical_filtering=False,
                              typical_mass=0.25, top_p=0.8)
    frames = 580
    codes = torch.arange(14 * frames).reshape(1, 14, frames)
    mask = torch.ones_like(codes)
    mask[:, :3, :] = 0
    mask[:, :, :4] = 0
    mask[:, :, -3:] = 0
    result, effective = _generate_both_tokens(coarse, fine, object(), codes, mask, section, seed=13)

    assert result.shape == codes.shape
    assert [call["start_tokens"].shape[-1] for call in coarse.calls] == [575, 5]
    assert [call["start_tokens"].shape[-1] for call in fine.calls] == [173, 173, 173, 173]
    assert all(call["time_steps"] == 575 for call in coarse.calls)
    assert all(call["time_steps"] == 173 for call in fine.calls)
    assert not bool(fine.calls[-1]["mask"][:, :4, :].any())
    assert bool((fine.calls[-1]["mask"][:, 4:, 61:] == 1).all())
    assert bool((fine.calls[-1]["start_tokens"][:, :, 61:] == 0).all())
    for index, call in enumerate(fine.calls):
        start, end = index * 173, min((index + 1) * 173, frames)
        assert not bool(call["mask"][:, :4, :].any())
        assert torch.equal(call["start_tokens"][:, :4, :end-start], result[:, :4, start:end])
    assert torch.equal(result[~effective.bool()], codes[~effective.bool()])
    assert bool((effective[:, 3, [0, 574, 575, 579]] == 0).all())
    for call in coarse.calls + fine.calls:
        assert (call["_sampling_steps"], call["temperature"], call["typical_filtering"],
                call["typical_mass"], call["top_p"], call["seed"]) == (5, 0.75, False, 0.25, 0.8, 13)


def test_both_stage_rejects_incompatible_codebooks() -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from arrietty.training.vampnet import _generate_both_tokens

    coarse = SimpleNamespace(n_codebooks=4)
    fine = SimpleNamespace(n_codebooks=14, n_conditioning_codebooks=4)
    section = SimpleNamespace()
    short = torch.zeros((1, 13, 3), dtype=torch.long)
    with pytest.raises(ConfigError, match="fine-stage codebooks"):
        _generate_both_tokens(coarse, fine, object(), short, short, section, seed=1)
    fine.n_conditioning_codebooks = 3
    full = torch.zeros((1, 14, 3), dtype=torch.long)
    with pytest.raises(ConfigError, match="conditioning codebooks do not match"):
        _generate_both_tokens(coarse, fine, object(), full, full, section, seed=1)


@pytest.mark.parametrize("fine_only", [False, True])
def test_both_stage_skips_unmasked_stages(fine_only: bool) -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from arrietty.training.vampnet import _generate_both_tokens

    class Model:
        def __init__(self, books, conditioning):
            self.n_codebooks = books
            self.n_conditioning_codebooks = conditioning
            self.calls = 0

        def generate(self, **kwargs):
            self.calls += 1
            return kwargs["start_tokens"] + 1

    coarse, fine = Model(4, 0), Model(14, 4)
    codes = torch.zeros((1, 14, 180), dtype=torch.long)
    mask = torch.zeros_like(codes)
    if fine_only:
        mask[:, 4:, :] = 1
    section = SimpleNamespace(sampling_steps=1, temperature=1.0, typical_filtering=False,
                              typical_mass=0.5, top_p=0.0)
    result, effective = _generate_both_tokens(coarse, fine, object(), codes, mask, section, seed=1)
    assert coarse.calls == 0
    assert fine.calls == (2 if fine_only else 0)
    assert torch.equal(effective, mask)
    assert torch.equal(result[:, :4, :], codes[:, :4, :])
    assert bool((result[:, 4:, :] == int(fine_only)).all())


def _mock_vampnet_generation(tmp_path: Path, monkeypatch, *, stage: str, adapter_stage: str | None,
                             nested: bool = False, upper_codebooks: int = 3):
    torch = pytest.importorskip("torch")
    import sys
    from contextlib import contextmanager
    from types import ModuleType, SimpleNamespace

    import soundfile
    from arrietty.training import vampnet as runtime

    source = tmp_path / "source.wav"
    source.touch()
    base = tmp_path / "base"
    base.mkdir()
    (base / "coarse.pth").touch()
    (base / "c2f.pth").touch()
    adapter_root = tmp_path / "selected"
    adapter = adapter_root / "final_adapter" if nested else adapter_root
    adapter.mkdir(parents=True)
    (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
    if adapter_stage is not None:
        (adapter / "arrietty_adapter.json").write_text(
            json.dumps({"backend": "vampnet", "stage": adapter_stage}), encoding="utf-8"
        )
    config = _config(stage=stage, variation_source=source, clip_seconds=0.1, periodic_prompt=2,
                     upper_codebook_mask=upper_codebooks, sampling_steps=5, temperature=0.75,
                     typical_filtering=False, typical_mass=0.25, top_p=0.8)
    config.trainer.device = "cpu"
    config.eval.seed = 13
    config.eval.adapter_path = adapter_root
    config.eval.audio_output = tmp_path / "generated.wav"
    calls, applied, decoded, writes, events = [], [], [], [], []

    class Codec:
        def to(self, _device):
            return self

    class Mask:
        @staticmethod
        def periodic_mask(codes, period, random_roll):
            result = torch.ones_like(codes)
            result[..., ::period] = 0
            return result

        @staticmethod
        def full_mask(codes):
            return torch.ones_like(codes)

        @staticmethod
        def codebook_unmask(mask, count):
            result = mask.clone()
            result[:, :count, :] = 0
            return result

    class Model:
        def __init__(self, name):
            self.name = name
            self.n_codebooks = 4 if name == "coarse" else 14
            self.n_conditioning_codebooks = 0 if name == "coarse" else 4
            self.transformer = SimpleNamespace(layers=())

        def to(self, _device):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            calls.append((self.name, {key: value.clone() if torch.is_tensor(value) else value for key, value in kwargs.items()}))
            return kwargs["start_tokens"] + (100 if self.name == "coarse" else 200)

    class Wrapped:
        def __init__(self, model):
            self.model = model

        def merge_and_unload(self):
            return self.model

    class Peft:
        @staticmethod
        def from_pretrained(model, path):
            applied.append((model.name, Path(path)))
            return Wrapped(model)

    peft = ModuleType("peft")
    peft.PeftModel = Peft
    monkeypatch.setitem(sys.modules, "peft", peft)

    @contextmanager
    def upstream(_config):
        yield SimpleNamespace(load_codec=lambda _path: Codec(), VampNet=object, mask=Mask())

    monkeypatch.setattr(runtime, "upstream_context", upstream)
    monkeypatch.setattr(runtime, "_base_dir", lambda _config: base)
    monkeypatch.setattr(runtime, "_seed", lambda _seed: None)
    monkeypatch.setattr(runtime, "load_vampnet_checkpoint", lambda path, _cls: Model("coarse" if path.name == "coarse.pth" else "coarse2fine"))
    monkeypatch.setattr(runtime, "load_clip", lambda _path, *, length, offset: torch.zeros((1, length)))
    monkeypatch.setattr(runtime, "encode_codes", lambda _codec, _audio: torch.arange(70).reshape(1, 14, 5))

    def decode(_codec, model, codes):
        decoded.append((model.name, codes.clone()))
        return torch.zeros((1, 1, clip_samples(0.1) + 25))

    monkeypatch.setattr(runtime, "decode_audio", decode)
    monkeypatch.setattr(soundfile, "write", lambda path, audio, rate, **kwargs: writes.append((path, len(audio), rate)))
    return runtime, config, adapter, calls, applied, decoded, writes, events


@pytest.mark.parametrize("adapter_stage", ["coarse", "coarse2fine"])
@pytest.mark.parametrize("nested", [False, True])
def test_both_generation_applies_selected_adapter_and_decodes_fine_output(
    tmp_path: Path, monkeypatch, adapter_stage: str, nested: bool,
) -> None:
    runtime, config, adapter, calls, applied, decoded, writes, events = _mock_vampnet_generation(
        tmp_path, monkeypatch, stage="both", adapter_stage=adapter_stage, nested=nested,
    )
    runtime.generate_vampnet(config, run_dir=tmp_path,
        log_event=lambda _level, _kind, _message, payload: events.append(payload), update_metrics=lambda *_args: None)
    assert applied == [(adapter_stage, adapter)]
    assert [name for name, _ in calls] == ["coarse", "coarse2fine"]
    assert decoded[0][0] == "coarse2fine" and decoded[0][1].shape == (1, 14, 5)
    assert not bool(calls[1][1]["mask"][:, :4, :].any())
    assert writes == [(str(config.eval.audio_output), clip_samples(0.1), SAMPLE_RATE)]
    assert events[0]["stage"] == "both" and events[0]["adapter_stage"] == adapter_stage
    assert events[0]["kept_tokens"] + events[0]["resampled_tokens"] == 14 * 5
    assert events[0]["resampled_tokens"] == 22
    for _, call in calls:
        assert (call["_sampling_steps"], call["temperature"], call["typical_filtering"],
                call["typical_mass"], call["top_p"], call["seed"]) == (5, 0.75, False, 0.25, 0.8, 13)


@pytest.mark.parametrize("contents", [None, "not json", "{}", '{"backend":"vampnet","stage":"both"}'])
def test_both_generation_rejects_unknown_adapter_stage_before_weights(tmp_path: Path, monkeypatch, contents) -> None:
    runtime, config, adapter, *_rest = _mock_vampnet_generation(tmp_path, monkeypatch, stage="both", adapter_stage=None)
    if contents is not None:
        (adapter / "arrietty_adapter.json").write_text(contents, encoding="utf-8")
    monkeypatch.setattr(runtime, "_base_dir", lambda _config: pytest.fail("metadata must be checked before weights"))
    with pytest.raises(ConfigError, match="adapter metadata"):
        runtime.generate_vampnet(config, run_dir=tmp_path, log_event=lambda *_args: None, update_metrics=lambda *_args: None)


def test_both_generation_closes_both_optimization_sessions_on_failure(tmp_path: Path, monkeypatch) -> None:
    from contextlib import contextmanager

    runtime, config, *_ = _mock_vampnet_generation(
        tmp_path, monkeypatch, stage="both", adapter_stage="coarse",
    )
    optimize = runtime.optimize_loaded_model
    events = []

    @contextmanager
    def tracked(model, *args, **kwargs):
        with optimize(model, *args, **kwargs):
            events.append(("enter", model.name))
            try:
                yield
            finally:
                events.append(("exit", model.name))

    def fail_generation(*_args, **_kwargs):
        assert events == [("enter", "coarse"), ("enter", "coarse2fine")]
        raise RuntimeError("sampling failed")

    monkeypatch.setattr(runtime, "optimize_loaded_model", tracked)
    monkeypatch.setattr(runtime, "_generate_both_tokens", fail_generation)
    with pytest.raises(RuntimeError, match="sampling failed"):
        runtime.generate_vampnet(config, run_dir=tmp_path, log_event=lambda *_: None, update_metrics=lambda *_: None)
    assert events == [("enter", "coarse"), ("enter", "coarse2fine"),
                      ("exit", "coarse2fine"), ("exit", "coarse")]


@pytest.mark.parametrize("stage", ["coarse", "coarse2fine"])
def test_single_stage_preserves_user_mask_and_fine_conditioning(tmp_path: Path, monkeypatch, stage: str) -> None:
    runtime, config, adapter, calls, applied, decoded, _writes, events = _mock_vampnet_generation(
        tmp_path, monkeypatch, stage=stage, adapter_stage=None, upper_codebooks=0,
    )
    runtime.generate_vampnet(config, run_dir=tmp_path,
        log_event=lambda _level, _kind, _message, payload: events.append(payload), update_metrics=lambda *_args: None)
    assert applied == [(stage, adapter)] and [name for name, _ in calls] == [stage]
    mask = calls[0][1]["mask"]
    if stage == "coarse2fine":
        assert not bool(mask[:, :4, :].any())
        assert bool((mask[:, 4:, 1::2] == 1).all())
    else:
        assert bool((mask[:, :, 1::2] == 1).all())
    assert decoded[0][0] == stage and events[0]["stage"] == stage


def test_a_mask_that_leaves_nothing_to_rewrite_is_refused() -> None:
    with pytest.raises(ConfigError, match="leaves nothing"):
        validate_vampnet_config(_config(prefix_seconds=6.0, suffix_seconds=5.0))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"stage": "medium"}, "vampnet.stage"),
        ({"clip_seconds": 0.0}, "clip_seconds"),
        ({"periodic_prompt": -1}, "cannot be negative"),
        ({"upper_codebook_mask": 15}, "between 0 and 14"),
        ({"mask_dropout": 1.0}, "mask_dropout"),
        ({"sampling_steps": 0}, "sampling_steps"),
        ({"temperature": 0.0}, "temperature"),
        ({"typical_mass": 0.0}, "typical_mass"),
        ({"top_p": 1.5}, "top_p"),
    ],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_vampnet_config(_config(**overrides))


def test_a_zero_periodic_prompt_is_allowed() -> None:
    """It means resample everything, which is a legitimate request."""
    validate_vampnet_config(_config(periodic_prompt=0))


# --- the backend module ---


def test_lora_targets_are_vampnets_own_naming() -> None:
    assert backend.ADAPTER_TARGETS == "w_qs,w_ks,w_vs,fc"
    assert "q_proj" not in backend.ADAPTER_TARGETS


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert "CC BY-SA" in backend.READINESS["terms"]
    assert callable(backend.CONFIG_VALIDATOR)
    assert backend_attribute("vampnet", "READINESS") is backend.READINESS


def test_the_mask_is_the_control_surface_and_is_required() -> None:
    definitions = backend.build_node_definitions(
        ROOT, {"vampnet_checkpoints": "checkpoints", "vampnet_vendor": "vendor/VampNet"}
    )
    assert "vampnet_mask" in definitions
    fields = {field["key"] for field in definitions["vampnet_mask"]["fields"]}
    assert {"periodic_prompt", "upper_codebook_mask", "prefix_seconds"} <= fields

    trainer = definitions[backend.TRAINER_NODE_TYPE]
    mask_port = next(port for port in trainer["inputs"] if port["key"] == "preprocess")
    assert mask_port["required"] is True


def test_there_is_no_prompt_in_the_surface() -> None:
    definitions = backend.build_node_definitions(
        ROOT, {"vampnet_checkpoints": "checkpoints", "vampnet_vendor": "vendor/VampNet"}
    )
    keys = {
        field["key"]
        for definition in definitions.values()
        for field in definition.get("fields", [])
    }
    assert not ({"prompt", "negative_prompt", "guidance_scale", "caption_column"} & keys)
    assert "caption_column" in backend.DATASET_SOURCE_HIDDEN_FIELDS


def test_the_weights_revision_is_pinned() -> None:
    from arrietty.vampnet_assets import REPOS

    for _variant, (_repo, revision) in REPOS.items():
        assert len(revision) == 40
        assert all(character in "0123456789abcdef" for character in revision)


def test_upstreams_own_loras_are_not_downloaded() -> None:
    """They are loralib adapters; Arrietty trains PEFT ones and cannot load theirs."""
    from arrietty.vampnet_assets import FILES

    assert not any(name.startswith("loras/") for name in FILES)
    assert set(FILES) == {"codec.pth", "coarse.pth", "c2f.pth"}


def test_no_generated_placeholder_survives() -> None:
    for name in (
        "src/arrietty/model_backends/vampnet.py",
        "src/arrietty/configs/vampnet.py",
        "src/arrietty/assets/vampnet.py",
        "src/arrietty/training/vampnet.py",
        "src/arrietty/training/vampnet_data.py",
        "src/arrietty/training/vampnet_loader.py",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "TODO(integration)" not in text, f"{name} still carries a scaffold marker"


# --- the vendored tree ---


def test_the_vendored_tree_is_present_and_notices_its_terms() -> None:
    if not VENDOR.is_dir():
        pytest.skip("vendor/VampNet is absent (wheel-only environment)")
    notice = (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8")
    assert "72e2675790091fe28ecfd8391303a46b25a703db" in notice
    # Share-alike is the consequence a user has to know about.
    assert "CC BY-SA 4.0" in notice
    assert "share-alike" in notice.lower()
    assert (VENDOR / "LICENSE").is_file(), "upstream's MIT licence must travel with it"


def test_vendored_source_has_no_arrietty_marker() -> None:
    """Check the source marker; the upstream notice records source changes and terms."""
    if not VENDOR.is_dir():
        pytest.skip("vendor/VampNet is absent")
    for path in (VENDOR / "vampnet").rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="replace")
        assert "arrietty" not in text.lower(), f"{path} contains an Arrietty marker"


# --- the dataset ---


def test_the_manifest_needs_only_audio(tmp_path: Path) -> None:
    from arrietty.training.vampnet_data import VampNetManifestDataset

    (tmp_path / "a.wav").touch()
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["audio_path"])
        writer.writeheader()
        writer.writerow({"audio_path": "a.wav"})

    config = _config()
    config.dataset.manifest_csv = manifest
    dataset = VampNetManifestDataset(config)
    assert len(dataset) == 1
    assert dataset.length % HOP_LENGTH == 0
    assert dataset.audio_path(0) == tmp_path / "a.wav"


def test_a_missing_audio_column_is_reported(tmp_path: Path) -> None:
    from arrietty.training.vampnet_data import VampNetManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["caption"])
        writer.writeheader()
        writer.writerow({"caption": "x"})

    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match="audio and nothing else"):
        VampNetManifestDataset(config)


def test_generation_reports_the_selected_missing_source_before_loading_weights(tmp_path: Path, monkeypatch) -> None:
    import arrietty.training.vampnet as backend

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path\nmissing.wav\n", encoding="utf-8")
    config = _config()
    config.dataset.manifest_csv = manifest
    config.eval.adapter_path = tmp_path / "adapter"
    monkeypatch.setattr(backend, "_base_dir", lambda _config: pytest.fail("weights loaded"))
    with pytest.raises(ConfigError, match=r"source audio file is missing: .*missing\.wav"):
        backend.generate_vampnet(config, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None)


def test_explicit_source_bypasses_manifest_and_is_preflighted_before_weights(tmp_path: Path, monkeypatch) -> None:
    import arrietty.training.vampnet as backend

    source = tmp_path / "source.wav"
    source.touch()
    config = _config(variation_source=source)
    config.dataset.manifest_csv = tmp_path / "does-not-exist.csv"
    config.eval.adapter_path = tmp_path / "adapter"
    monkeypatch.setattr(backend, "_base_dir", lambda _config: (_ for _ in ()).throw(RuntimeError("checkpoint boundary reached")))
    with pytest.raises(RuntimeError, match="checkpoint boundary reached"):
        backend.generate_vampnet(config, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None)


@pytest.mark.parametrize("mode", ["train", "generate"])
@pytest.mark.parametrize("origin", ["template", "saved"])
def test_vampnet_graphs_resolve_the_shipped_vendor_tree(
    project_root: Path, tmp_path: Path, mode: str, origin: str,
) -> None:
    import json

    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _inference_template_graph, _template_graph
    from arrietty.training.vampnet_loader import _vendor

    root = project_root.resolve()
    if origin == "template":
        factory = _template_graph if mode == "train" else _inference_template_graph
        graph = factory(root, "vampnet")
    else:
        stem = "training" if mode == "train" else "inference"
        graph_path = root / "configs" / "vampnet" / f"workflow-{stem}.json"
        graph = json.loads(graph_path.read_text(encoding="utf-8"))
    if mode == "generate":
        stack = next(node for node in graph["nodes"] if node["id"] == "checkpoint-stack")
        stack["params"]["selected_checkpoint_path"] = str(tmp_path / "adapter")
        source = tmp_path / "source.wav"
        source.touch()
        sampling = next(node for node in graph["nodes"] if node["type"] == "vampnet_sampling")
        sampling["params"]["variation_source"] = str(source)
    config = compile_graph_spec(graph, project_root=root).config
    assert config.run_mode == mode
    resolved = _vendor(config)
    assert resolved == root / "vendor" / "VampNet"
    assert (resolved / "vampnet" / "modules" / "transformer.py").is_file()
