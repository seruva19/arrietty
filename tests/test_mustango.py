from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.checkpoints import missing_checkpoints
from arrietty.config import ConfigError, RunConfig
from arrietty.graph_templates import _template_graph
from arrietty.mustango_assets import (
    DEBERTA_REVISION, FLAN_REVISION, MUSTANGO_REVISIONS, download_mustango_checkpoints,
    missing_mustango_checkpoints,
)
from arrietty.training.mustango_data import MustangoDataset, normalize_mustango_chords
from arrietty.training.mustango_runtime import prepare_mustango_source


def _payload(tmp_path: Path) -> dict:
    manifest = tmp_path / "manifest.csv"
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"wav")
    manifest.write_text(
        'audio_path,caption,beats,chords,chord_times\nclip.wav,piano,"[[], []]","[]","[]"\n',
        encoding="utf-8",
    )
    return {
        "project_name": "mustango-test", "output_dir": str(tmp_path / "output"),
        "dataset": {"manifest_csv": str(manifest), "max_duration": 10},
        "trainer": {
            "backend": "mustango", "model_variant": "mustango",
            "vendor_repo": str(tmp_path / "vendor"), "checkpoints_dir": str(tmp_path / "models"),
        },
    }


def test_mustango_template_has_control_and_sampler_nodes(tmp_path: Path) -> None:
    graph = _template_graph(tmp_path, "mustango")
    types = {node["type"] for node in graph["nodes"]}
    assert {"mustango_controls", "mustango_sampling", "trainer_mustango"} <= types


def test_mustango_config_rejects_long_audio(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["dataset"]["max_duration"] = 10.1
    with pytest.raises(ConfigError, match="10 seconds"):
        RunConfig.from_dict(payload)


def test_mustango_dataset_parses_json_controls(tmp_path: Path) -> None:
    dataset = MustangoDataset(RunConfig.from_dict(_payload(tmp_path)))
    assert dataset[0]["beats"] == [[], []]
    assert dataset[0]["chords"] == []


def test_mustango_source_and_checkpoint_preflight(tmp_path: Path) -> None:
    config = RunConfig.from_dict(_payload(tmp_path))
    with pytest.raises(ConfigError, match="source is missing"):
        prepare_mustango_source(config)
    missing = missing_checkpoints(tmp_path / "models", "mustango", backend="mustango")
    assert "mustango/ldm/pytorch_model_ldm.bin" in missing
    assert "mustango_shared/flan-t5-large" in missing
    assert "mustango_shared/deberta-v3-large" in missing


@pytest.mark.parametrize(
    ("beats", "chords", "times", "message"),
    [
        ([[0.0], []], [], [], "beat times and numbers must align"),
        ([[], []], ["C:maj"], [], "chords and chord_times must align"),
        ({"times": []}, [], [], "beats must be"),
        ([[], []], "C:maj", [], "chords must be"),
    ],
)
def test_mustango_control_shapes_fail_early(beats, chords, times, message) -> None:
    from arrietty.training.mustango_data import _validate_controls

    with pytest.raises(ConfigError, match=message):
        _validate_controls(3, beats, chords, times)


def test_mustango_control_shapes_accept_empty_and_aligned_values() -> None:
    from arrietty.training.mustango_data import _validate_controls

    _validate_controls(1, [[], []], [], [])
    _validate_controls(2, [[0.0, 0.5], [1, 2]], ["C:maj", "G:maj"], [0, 0.5])


def test_mustango_chords_normalize_colon_aliases_and_preserve_native_notation() -> None:
    chords = ["C:maj", "A:min", "F#maj7/C#", "Bbm7", "G7/B", "N", "pad"]
    assert normalize_mustango_chords(chords, context="test") == [
        "Cmaj", "Am", "F#maj7/C#", "Bbm7", "G7/B", "N", "pad",
    ]


@pytest.mark.parametrize("chord", ["C:sus4", "Hmaj", "Cmaj/H", "C:maj/E/G", "", "unknown"])
def test_mustango_chords_reject_unsupported_notation_early(chord: str) -> None:
    with pytest.raises(ConfigError, match=r"test chord 1 (?:has invalid Mustango notation|has unsupported Mustango quality)"):
        normalize_mustango_chords([chord], context="test")


def test_mustango_dataset_normalizes_chords_without_changing_control_times(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    manifest = Path(payload["dataset"]["manifest_csv"])
    manifest.write_text(
        'audio_path,caption,beats,chords,chord_times\n'
        'clip.wav,piano,"[[0.0, 0.5], [1, 2]]","[""C:maj"", ""A:min""]","[0.0, 0.5]"\n',
        encoding="utf-8",
    )
    row = MustangoDataset(RunConfig.from_dict(payload))[0]
    assert row["chords"] == ["Cmaj", "Am"]
    assert row["chord_times"] == [0.0, 0.5]
    assert row["beats"] == [[0.0, 0.5], [1, 2]]


def test_mustango_normalized_chords_match_real_vendor_tokenizer() -> None:
    import importlib.util

    source = Path(__file__).parents[1] / "vendor" / "Mustango" / "layers" / "layers.py"
    spec = importlib.util.spec_from_file_location("mustango_vendor_layers", source)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    tokenizer = module.chord_tokenizer(if_pad=False)
    aliases = normalize_mustango_chords(
        ["C:maj", "G:maj", "A:min", "F:maj", "F#:min/C#", "N", "pad"], context="test",
    )
    native = ["Cmaj", "Gmaj", "Am", "Fmaj", "F#m/C#", "N", "pad"]
    assert tokenizer.tokenize_chord_lst(aliases) == tokenizer.tokenize_chord_lst(native)


def test_mustango_generation_seeds_all_rngs(monkeypatch: pytest.MonkeyPatch) -> None:
    import numpy as np
    import torch
    from arrietty.training import mustango

    calls = []
    monkeypatch.setattr(mustango.random, "seed", lambda value: calls.append(("python", value)))
    monkeypatch.setattr(np.random, "seed", lambda value: calls.append(("numpy", value)))
    monkeypatch.setattr(torch, "manual_seed", lambda value: calls.append(("torch", value)))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "manual_seed_all", lambda value: calls.append(("cuda", value)))
    mustango._seed_generation(23)
    assert calls == [("python", 23), ("numpy", 23), ("torch", 23), ("cuda", 23)]


def test_mustango_rejects_disabled_cuda_without_mutating_visibility(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import torch
    from arrietty.training.mustango_runtime import _require_cuda_device

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    config = SimpleNamespace(trainer=SimpleNamespace(device="cuda:0"))
    with pytest.raises(ConfigError, match="requires an available CUDA device"):
        _require_cuda_device(config)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""


def test_mustango_vendor_control_calls_use_requested_logical_device(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from arrietty.training.mustango_runtime import _bind_control_device

    entered = []

    class DeviceContext:
        def __enter__(self): entered.append("cuda:2")
        def __exit__(self, *_args): return None

    monkeypatch.setattr(torch.cuda, "device", lambda device: DeviceContext())
    model = SimpleNamespace(
        encode_beats=lambda value: ("beats", value), encode_chords=lambda value: ("chords", value),
        encode_beats_classifier_free=lambda value: value, encode_chords_classifier_free=lambda value: value,
    )
    _bind_control_device(model, torch.device("cuda:2"))
    assert model.encode_beats([1]) == ("beats", [1])
    assert entered == ["cuda:2"]


def _write(path: Path, content: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _complete_primary(root: Path, variant: str = "mustango") -> None:
    for name in (
        "configs/main_config.json", "configs/music_diffusion_model_config.json", "configs/vae_config.json",
        "configs/stft_config.json",
    ):
        _write(root / variant / name, "{}")
    for name in (
        "ldm/pytorch_model_ldm.bin", "vae/pytorch_model_vae.bin", "stft/pytorch_model_stft.bin",
        "beats/microsoft-deberta-v3-large.pt", "chords/flan-t5-large.bin",
    ):
        _write(root / variant / name)


def test_mustango_complete_primary_still_requires_nested_assets(tmp_path: Path) -> None:
    _complete_primary(tmp_path)
    assert missing_mustango_checkpoints(tmp_path, "mustango") == [
        "mustango_shared/flan-t5-large", "mustango_shared/deberta-v3-large",
    ]


def test_mustango_downloads_primary_and_nested_assets_at_pins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        destination = Path(kwargs["local_dir"])
        if kwargs["repo_id"].startswith("declare-lab/"):
            _complete_primary(tmp_path)
        elif kwargs["repo_id"] == "google/flan-t5-large":
            for name in ("config.json", "tokenizer_config.json", "spiece.model", "model.safetensors"):
                _write(destination / name, "{}" if name.endswith(".json") else "x")
        else:
            for name in ("config.json", "tokenizer_config.json", "spm.model", "pytorch_model.bin"):
                _write(destination / name, "{}" if name.endswith(".json") else "x")

    monkeypatch.setattr("arrietty.mustango_assets.snapshot_download", download)
    result = download_mustango_checkpoints(tmp_path, "mustango")
    assert [call["revision"] for call in calls] == [MUSTANGO_REVISIONS["mustango"], FLAN_REVISION, DEBERTA_REVISION]
    assert set(result) == {"variant", "flan_t5", "deberta"}
    assert missing_mustango_checkpoints(tmp_path, "mustango") == []
