"""Security contracts for dependency-light helpers in public vendor code."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import pickle
from pathlib import Path
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[1]
JASCO_MODEL = ROOT / "vendor/AudioCraft/audiocraft/models/jasco.py"
AUDIOCRAFT_SAFE_PICKLE = ROOT / "vendor/AudioCraft/audiocraft/utils/safe_pickle.py"
AUDIOCRAFT_EXPORTERS = (
    ROOT / "vendor/AudioCraft/audiocraft/utils/export.py",
    ROOT / "vendor/AudioCraft/audiocraft/utils/export_legacy.py",
)
JASCO_CHORD_MAPPING = ROOT / "vendor/AudioCraft/assets/chord_to_index_mapping.pkl"
MUSEGRAN_GLAP = ROOT / "vendor/MuseGran/musegran/models/conditioner_utils/glap.py"
MERT_CONDITIONER = ROOT / "vendor/AudioCraft/audiocraft/modules/conditioners.py"
AUDIOX_CONDITIONERS = ROOT / "vendor/AudioX/audiox/models/conditioners.py"
AUDIOX_MOTIONFORMER = ROOT / "vendor/AudioX/audiox/models/synchformer/motionformer.py"
DDSPSVC_DIFFUSION_VOCODER = ROOT / "vendor/DDSPSVC/diffusion/vocoder.py"
DDSPSVC_NSF_MODELS = ROOT / "vendor/DDSPSVC/nsf_hifigan/models.py"
DDSPSVC_NSF_UTILS = ROOT / "vendor/DDSPSVC/nsf_hifigan/utils.py"
MUSECOCO_MIDI_ENCODING = ROOT / "vendor/MuseCoco/2-attribute2music_model/midiprocessor/midi_encoding.py"
MUSEMORPHOSE_UTILS = ROOT / "vendor/MuseMorphose/utils.py"
SONGBLOOM_SAFE_POS = ROOT / "src/arrietty/vendors/songbloom/g2p/cn_zh_g2p/safe_pos.py"


def _write_marker(path: str) -> None:
    Path(path).write_text("pickle reducer executed", encoding="utf-8")


class _MaliciousValue:
    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return _write_marker, (str(self.marker),)


def _source_functions(path: Path, names: set[str], **scope):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    return scope


def _source_definitions(path: Path, names: set[str], **scope):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    definitions = [
        node for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names
    ]
    assert {node.name for node in definitions} == names
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), scope)
    return scope


def _plain_pickle_loader():
    return runpy.run_path(str(AUDIOCRAFT_SAFE_PICKLE))["load_plain_pickle"]


def _chord_mapping_loader():
    return runpy.run_path(str(AUDIOCRAFT_SAFE_PICKLE))["load_chord_mapping"]


def _songbloom_safe_pos():
    spec = importlib.util.spec_from_file_location("songbloom_safe_pos_test", SONGBLOOM_SAFE_POS)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _auto_map_validator():
    tree = ast.parse(
        MUSEGRAN_GLAP.read_text(encoding="utf-8"), filename=str(MUSEGRAN_GLAP)
    )
    helper = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_validate_local_auto_map"
    )
    namespace = {"json": __import__("json"), "Path": Path}
    exec(compile(ast.Module(body=[helper], type_ignores=[]), str(MUSEGRAN_GLAP), "exec"), namespace)
    return namespace["_validate_local_auto_map"]


def _mert_snapshot_validator(expected_files: dict[str, str], weight: bytes = b"weights"):
    tree = ast.parse(
        MERT_CONDITIONER.read_text(encoding="utf-8"), filename=str(MERT_CONDITIONER)
    )
    helper = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_verify_mert_snapshot"
    )
    namespace = {
        "Path": Path,
        "hashlib": __import__("hashlib"),
        "json": __import__("json"),
        "MERT_CODE_FILES": expected_files,
        "MERT_WEIGHT_BYTES": len(weight),
        "MERT_WEIGHT_SHA256": __import__("hashlib").sha256(weight).hexdigest(),
    }
    exec(
        compile(ast.Module(body=[helper], type_ignores=[]), str(MERT_CONDITIONER), "exec"),
        namespace,
    )
    return namespace["_verify_mert_snapshot"]


def _style_reference_extender():
    import torch

    return _source_functions(
        MERT_CONDITIONER,
        {"_repeat_wav_to_length"},
        torch=torch,
    )["_repeat_wav_to_length"]


def test_musicgen_style_short_reference_repeats_to_full_excerpt() -> None:
    import torch

    extend = _style_reference_extender()
    source = torch.tensor([[[1.0, 2.0, 3.0]]])

    extended = extend(source, 8)

    assert extended.shape == (1, 1, 8)
    assert extended.tolist() == [[[1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 1.0, 2.0]]]
    assert extend(source, 2) is source
    with pytest.raises(ValueError, match="positive"):
        extend(source, 0)
    with pytest.raises(ValueError, match="empty"):
        extend(source[..., :0], 4)


@pytest.mark.parametrize("middle", [False, True])
def test_musicgen_style_feature_extractor_handles_short_reference(middle, monkeypatch) -> None:
    import random
    from types import SimpleNamespace
    import torch

    tree = ast.parse(MERT_CONDITIONER.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "FeatureExtractor")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "_get_wav_embedding")
    method.name = "get_embedding"
    scope = _source_definitions(MERT_CONDITIONER, {"WavCondition"}, torch=torch, tp=__import__("typing"))
    scope.update(torch=torch, random=random, _repeat_wav_to_length=_style_reference_extender(),
                 convert_audio=lambda wav, **_kwargs: wav)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(MERT_CONDITIONER), "exec"), scope)
    calls = []
    monkeypatch.setattr(random, "randint", lambda low, high: calls.append((low, high)) or low)
    model = SimpleNamespace(length_subwav=8, dim=4, use_middle_of_segment=middle, compute_mask=False,
                            model_name="mert", sample_rate=32_000, device="cpu",
                            feat_extractor=lambda wav: SimpleNamespace(last_hidden_state=wav.unsqueeze(-1)),
                            embed=lambda value: value)
    condition = scope["WavCondition"](torch.tensor([[[1., 2., 3.]]]), torch.tensor([3]), [32_000])
    result = scope["get_embedding"](model, condition)
    assert result.shape[-2] == 8
    assert calls == ([] if middle else [(0, 0)])

    null = scope["WavCondition"](torch.zeros(1, 1, 1), torch.tensor([0]), [32_000])
    assert scope["get_embedding"](model, null).shape == (1, 1, model.dim)


def test_jasco_plain_pickle_loader_accepts_chord_data(tmp_path: Path) -> None:
    source = tmp_path / "chords.pkl"
    expected = {"track": [(0.0, "C:maj"), (2.5, "G:maj")]}
    source.write_bytes(pickle.dumps(expected))

    assert _plain_pickle_loader()(source) == expected


def test_jasco_plain_pickle_loader_rejects_reducers_without_execution(tmp_path: Path) -> None:
    marker = tmp_path / "executed.txt"
    source = tmp_path / "chords.pkl"
    source.write_bytes(pickle.dumps({"track": _MaliciousValue(marker)}))

    with pytest.raises(pickle.UnpicklingError, match="is not allowed"):
        _plain_pickle_loader()(source)

    assert not marker.exists()


def test_active_jasco_chord_loader_accepts_shipped_mapping() -> None:
    mapping = _chord_mapping_loader()(JASCO_CHORD_MAPPING)

    assert mapping
    assert "N" in mapping
    assert all(
        isinstance(chord, str)
        and isinstance(index, int)
        and not isinstance(index, bool)
        and index >= 0
        for chord, index in mapping.items()
    )


def test_active_jasco_chord_loader_rejects_reducers_without_execution(tmp_path: Path) -> None:
    marker = tmp_path / "executed.txt"
    source = tmp_path / "chords.pkl"
    source.write_bytes(pickle.dumps({"N": _MaliciousValue(marker)}))

    with pytest.raises(pickle.UnpicklingError, match="is not allowed"):
        _chord_mapping_loader()(source)

    assert not marker.exists()


@pytest.mark.parametrize(
    "mapping",
    [
        {},
        {1: 0},
        {"N": True},
        {"N": -1},
        {"N": "zero"},
    ],
)
def test_active_jasco_chord_loader_rejects_invalid_schema(
    tmp_path: Path, mapping: object
) -> None:
    source = tmp_path / "chords.pkl"
    source.write_bytes(pickle.dumps(mapping))

    with pytest.raises(ValueError, match="JASCO chord mapping"):
        _chord_mapping_loader()(source)


def test_active_jasco_chord_loader_rejects_trailing_pickle_data(tmp_path: Path) -> None:
    source = tmp_path / "chords.pkl"
    source.write_bytes(pickle.dumps({"N": 0}) + b"trailing")

    with pytest.raises(pickle.UnpicklingError, match="trailing data"):
        _chord_mapping_loader()(source)


def test_jasco_model_uses_restricted_chord_mapping_loader() -> None:
    source = JASCO_MODEL.read_text(encoding="utf-8")

    assert "load_chord_mapping(chords_mapping_path)" in source
    assert "pickle.load" not in source


def test_audiocraft_exporters_use_restricted_torch_load_and_validate_state() -> None:
    for path in AUDIOCRAFT_EXPORTERS:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        loads = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "torch"
            and node.func.attr == "load"
        ]
        assert loads, path
        for load in loads:
            keywords = {keyword.arg: keyword.value for keyword in load.keywords}
            assert isinstance(keywords.get("weights_only"), ast.Constant), path
            assert keywords["weights_only"].value is True, path
        assert "_tensor_state(" in source


@pytest.mark.parametrize("path", AUDIOCRAFT_EXPORTERS, ids=lambda path: path.name)
def test_audiocraft_exporter_rejects_executable_checkpoint_and_invalid_state(
    path: Path, tmp_path: Path,
) -> None:
    import typing
    import torch

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    helpers = ast.Module(body=[node for node in tree.body
                               if isinstance(node, ast.FunctionDef)
                               and node.name in {"_load_checkpoint", "_tensor_state"}],
                         type_ignores=[])
    scope = {"torch": torch, "tp": typing, "Path": Path}
    exec(compile(helpers, str(path), "exec"), scope)
    source = tmp_path / "checkpoint.pt"
    marker = tmp_path / "executed.txt"
    torch.save({"state": _MaliciousValue(marker)}, source)
    with pytest.raises(pickle.UnpicklingError):
        scope["_load_checkpoint"](source)
    assert not marker.exists()

    valid = {"weight": torch.ones(2)}
    torch.save({"best_state": valid}, source)
    loaded = scope["_load_checkpoint"](source)
    assert torch.equal(scope["_tensor_state"](loaded["best_state"], "test")["weight"], valid["weight"])
    for invalid in ({}, {"weight": "not a tensor"}, {1: torch.ones(2)}):
        with pytest.raises(ValueError, match="string-to-tensor"):
            scope["_tensor_state"](invalid, "test")


def test_musegran_glap_auto_map_accepts_only_reviewed_modules(tmp_path: Path) -> None:
    config = tmp_path / "config.json"
    config.write_text(
        '{"auto_map":{"AutoConfig":"configuration_glap.GLAPConfig",'
        '"AutoModel":"modeling_glap.GLAP"}}',
        encoding="utf-8",
    )
    _auto_map_validator()(str(tmp_path))

    config.write_text(
        '{"auto_map":{"AutoModel":"unreviewed_module.ArbitraryModel"}}',
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="outside the reviewed module allowlist"):
        _auto_map_validator()(str(tmp_path))


def test_audiocraft_mert_snapshot_requires_digests_and_exact_auto_map(
    tmp_path: Path,
) -> None:
    import hashlib
    import json

    files = {
        "configuration_MERT.py": b"class MERTConfig: pass\n",
        "modeling_MERT.py": b"class MERTModel: pass\n",
    }
    config = {
        "auto_map": {
            "AutoConfig": "configuration_MERT.MERTConfig",
            "AutoModel": "modeling_MERT.MERTModel",
        }
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    for name, content in files.items():
        (tmp_path / name).write_bytes(content)
    weight = b"weights"
    (tmp_path / "pytorch_model.bin").write_bytes(weight)
    expected = {
        name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        for name in ("config.json", *files)
    }
    verify = _mert_snapshot_validator(expected, weight)
    verify(tmp_path)

    (tmp_path / "modeling_MERT.py").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="integrity failure"):
        verify(tmp_path)

    (tmp_path / "modeling_MERT.py").write_bytes(files["modeling_MERT.py"])
    config["auto_map"]["AutoModel"] = "unreviewed.ArbitraryModel"
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    expected["config.json"] = hashlib.sha256(
        (tmp_path / "config.json").read_bytes()
    ).hexdigest()
    with pytest.raises(RuntimeError, match="outside the reviewed auto_map"):
        _mert_snapshot_validator(expected, weight)(tmp_path)


@pytest.mark.parametrize(
    ("path", "helper_name", "wrapper"),
    [
        (AUDIOX_CONDITIONERS, "_load_tensor_state", "state_dict"),
        (AUDIOX_MOTIONFORMER, "_load_motionformer_checkpoint", "model_state"),
        (DDSPSVC_DIFFUSION_VOCODER, "_load_model_checkpoint", "model"),
        (DDSPSVC_NSF_MODELS, "_load_generator_checkpoint", "generator"),
    ],
    ids=("audiox-conditioner", "audiox-motionformer", "ddsp-diffusion", "ddsp-nsf-generator"),
)
def test_vendor_tensor_checkpoint_helpers_reject_reducers_and_enforce_state_schema(
    path: Path, helper_name: str, wrapper: str, tmp_path: Path,
) -> None:
    import torch

    helper = _source_functions(path, {helper_name}, torch=torch)[helper_name]
    checkpoint = tmp_path / "checkpoint.pt"
    marker = tmp_path / "executed.txt"
    torch.save({wrapper: {"weight": _MaliciousValue(marker)}}, checkpoint)
    with pytest.raises(pickle.UnpicklingError):
        helper(checkpoint, "cpu") if helper_name.startswith("_load_") and "DDSPSVC" in str(path) else helper(checkpoint)
    assert not marker.exists()

    expected = torch.ones(2)
    torch.save({wrapper: {"weight": expected}}, checkpoint)
    loaded = helper(checkpoint, "cpu") if helper_name.startswith("_load_") and "DDSPSVC" in str(path) else helper(checkpoint)
    state = loaded if helper_name == "_load_tensor_state" else loaded[wrapper]
    assert torch.equal(state["weight"], expected)

    torch.save({wrapper: {1: expected}}, checkpoint)
    with pytest.raises(ValueError, match="string keys"):
        helper(checkpoint, "cpu") if helper_name.startswith("_load_") and "DDSPSVC" in str(path) else helper(checkpoint)


def test_ddspsvc_generic_checkpoint_loader_rejects_reducers_and_accepts_primitive_metadata(
    tmp_path: Path,
) -> None:
    import os
    import torch

    scope = _source_functions(
        DDSPSVC_NSF_UTILS, {"_validate_checkpoint_value", "load_checkpoint"},
        torch=torch, os=os,
    )
    checkpoint = tmp_path / "checkpoint.pt"
    marker = tmp_path / "executed.txt"
    torch.save({"generator": {"weight": _MaliciousValue(marker)}}, checkpoint)
    with pytest.raises(pickle.UnpicklingError):
        scope["load_checkpoint"](checkpoint, "cpu")
    assert not marker.exists()

    expected = {"generator": {"weight": torch.ones(2)}, "steps": 3, "tags": ["valid"]}
    torch.save(expected, checkpoint)
    loaded = scope["load_checkpoint"](checkpoint, "cpu")
    assert loaded["steps"] == 3 and torch.equal(loaded["generator"]["weight"], expected["generator"]["weight"])

    torch.save({1: torch.ones(1)}, checkpoint)
    with pytest.raises(ValueError, match="string keys"):
        scope["load_checkpoint"](checkpoint, "cpu")


def test_musemorphose_plain_pickle_loader_accepts_schema_and_rejects_reducers(
    tmp_path: Path,
) -> None:
    scope = _source_definitions(
        MUSEMORPHOSE_UTILS,
        {"_PlainDataUnpickler", "_validate_plain", "pickle_load"},
        pickle=pickle,
    )
    loader = scope["pickle_load"]
    source = tmp_path / "plain.pkl"
    expected = {"event2idx": {"Bar_None": 0}, "idx2event": ["Bar_None"]}
    source.write_bytes(pickle.dumps(expected, protocol=4))
    assert loader(source) == expected

    marker = tmp_path / "executed.txt"
    source.write_bytes(pickle.dumps(_MaliciousValue(marker), protocol=4))
    with pytest.raises(pickle.UnpicklingError, match="global"):
        loader(source)
    assert not marker.exists()


def test_musecoco_key_profile_loader_accepts_numeric_matrix_and_rejects_reducers(
    tmp_path: Path,
) -> None:
    import numpy as np

    scope = _source_definitions(
        MUSECOCO_MIDI_ENCODING,
        {"_KeyProfileUnpickler", "_load_key_profile"},
        pickle=pickle,
        np=np,
    )
    loader = scope["_load_key_profile"]
    source = tmp_path / "key_profile.pickle"
    expected = np.arange(24 * 12, dtype=np.float64).reshape(24, 12)
    source.write_bytes(pickle.dumps(expected, protocol=3))
    assert np.array_equal(loader(source), expected)

    marker = tmp_path / "executed.txt"
    source.write_bytes(pickle.dumps(_MaliciousValue(marker), protocol=3))
    with pytest.raises(pickle.UnpicklingError, match="forbidden global"):
        loader(source)
    assert not marker.exists()

    source.write_bytes(pickle.dumps(np.ones((12, 12)), protocol=3))
    with pytest.raises(ValueError, match="24-by-12"):
        loader(source)


def test_songbloom_pos_loader_rejects_reducers_without_execution(tmp_path: Path) -> None:
    safe_pos = _songbloom_safe_pos()
    marker = tmp_path / "executed.txt"
    source = tmp_path / "tagger.pickle"
    payload = pickle.dumps(_MaliciousValue(marker), protocol=2)
    source.write_bytes(payload)

    with pytest.raises(pickle.UnpicklingError, match="forbidden global"):
        safe_pos._load_legacy_model(source, hashlib.sha256(payload).hexdigest())
    assert not marker.exists()


def test_songbloom_pos_loader_uses_managed_asset_and_preserves_pos_semantics(tmp_path: Path, monkeypatch) -> None:
    from arrietty import songbloom_pos_assets as assets
    from arrietty.config import ConfigError

    # A tiny contextual model exercises dictionary and perceptron paths offline.
    weights = {"i-1 word they": {"VB": 1.0}, "i-1 word a": {"NN": 1.0}}
    payload = pickle.dumps((weights, {"They": "PRP", "a": "DT"}, {"PRP", "DT", "VB", "NN"}), protocol=2)
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(assets, "POS_MODEL_SIZE", len(payload))
    monkeypatch.setattr(assets, "POS_MODEL_SHA256", digest)
    monkeypatch.setattr(assets, "_BUNDLED_POS", tmp_path / "missing-bundled-model")
    checkpoints = tmp_path / "checkpoints"
    managed = checkpoints / assets.POS_RELATIVE_PATH
    managed.parent.mkdir(parents=True)
    managed.write_bytes(payload)
    path, created = assets.provision_pos_model(checkpoints, allow_download=False)
    assert path == managed.resolve() and created is False

    safe_pos = _songbloom_safe_pos()
    tagger = safe_pos._build_tagger(path, digest)
    assert tagger.tag(["They", "fish"]) == [("They", "PRP"), ("fish", "VB")]
    assert tagger.tag(["a", "fish"]) == [("a", "DT"), ("fish", "NN")]
    managed.write_bytes(payload + b"tampered")
    with pytest.raises(ConfigError, match="pinned asset"):
        assets.find_pos_model(checkpoints)
    with pytest.raises(ValueError, match="digest"):
        safe_pos._build_tagger(managed, digest)
