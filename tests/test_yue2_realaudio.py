from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from arrietty.config import ConfigError, RunConfig
from arrietty import yue2_realaudio_assets as assets
from arrietty.data.dataset_validation import validate_canonical_dataset
from arrietty.graph_paths import _default_paths
from arrietty.model_backends import yue2 as yue2_backend
from arrietty.training import yue2, yue2_companion, yue2_encoder, yue2_generate, yue2_regularizer, yue2_runtime
from arrietty.training.yue2_data import CODEC_OFFSET, MUSIC_END, load_records, prepare_example


class Tokenizer:
    def encode(self, text):
        return [10 + index for index, _ in enumerate(text.split())]


def test_regularizer_pack_converts_to_safetensors_and_round_trips(tmp_path):
    pack = [{"name": f"song-{i}", "src": "minted_val" if i == 0 else "minted", "style": f"style {i}",
             "lyrics": "[verse]\nla", "codec": np.arange(i + 3, dtype=np.int32)} for i in range(3)]
    torch.save(pack, tmp_path / "pack.pt")
    summary = assets.convert_regularizer(tmp_path / "pack.pt", tmp_path / "pack.safetensors")
    assert summary == {"songs": 3, "validation_songs": 1, "frames": 12}
    loaded = assets.load_regularizer(tmp_path / "pack.safetensors")
    assert [r["name"] for r in loaded] == ["song-0", "song-1", "song-2"]
    for original, restored in zip(pack, loaded):
        assert np.array_equal(original["codec"], restored["codec"])
        assert restored["style"] == original["style"] and restored["src"] == original["src"]


class _Payload:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        import os
        return (os.system, (f"echo pwned > {self.marker}",))


def test_regularizer_allow_list_refuses_arbitrary_callables(tmp_path):
    marker = tmp_path / "marker"
    torch.save([{"name": "x", "src": "minted", "style": "", "lyrics": "", "codec": _Payload(marker)}], tmp_path / "evil.pt")
    with pytest.raises(Exception):
        assets.read_regularizer_pack(tmp_path / "evil.pt")
    assert not marker.exists()


def test_regularizer_pack_rejects_out_of_range_tokens(tmp_path):
    torch.save([{"name": "x", "src": "minted", "style": "", "lyrics": "", "codec": np.array([32768], dtype=np.int32)}],
               tmp_path / "bad.pt")
    with pytest.raises(ConfigError, match="semantic tokens"):
        assets.read_regularizer_pack(tmp_path / "bad.pt")


ORIGINAL_BUILD = yue2_encoder.build_token_head


def _small_head(window=8, **_):
    return ORIGINAL_BUILD(width=8, layers=1, heads=2, window=window, input_dim=4, vocab=16)


def test_head_conversion_is_strict_and_loads_back(tmp_path, monkeypatch):
    monkeypatch.setattr(yue2_encoder, "build_token_head", _small_head)
    state = _small_head().state_dict()
    torch.save({"model": state, "cfg": {"instnorm": True}}, tmp_path / "head.pt")
    assets.convert_head(tmp_path / "head.pt", tmp_path / "head.safetensors")
    head, metadata = yue2_encoder.load_token_head(tmp_path / "head.safetensors", "cpu")
    assert metadata["window"] == "8" and not head.training
    assert all(torch.equal(head.state_dict()[key], value) for key, value in state.items())
    broken = dict(state)
    broken.pop("head.bias")
    torch.save({"model": broken}, tmp_path / "broken.pt")
    with pytest.raises(ConfigError, match="differ"):
        assets.convert_head(tmp_path / "broken.pt", tmp_path / "broken.safetensors")


def test_v9_native_head_load_is_strict_and_rejects_nonfinite_values(tmp_path, monkeypatch):
    monkeypatch.setattr(yue2_encoder, "build_token_head", _small_head)
    state = _small_head().state_dict()
    save_file(state, str(tmp_path / "head-v9.safetensors"))
    head, metadata = yue2_encoder.load_token_head(tmp_path / "head-v9.safetensors", "cpu")
    assert metadata == {"format": "yue2-token-head-native-v9", "window": "8"}
    assert set(head.state_dict()) == set(state)

    save_file(state, str(tmp_path / "released-head-v9.safetensors"), {"format": "pt", "source": "head_best.pt"})
    _, released_metadata = yue2_encoder.load_token_head(tmp_path / "released-head-v9.safetensors", "cpu")
    assert released_metadata["format"] == "yue2-token-head-native-v9"
    assert released_metadata["source"] == "head_best.pt"

    broken = dict(state)
    broken["head.bias"] = broken["head.bias"].clone()
    broken["head.bias"][0] = float("nan")
    save_file(broken, str(tmp_path / "bad-v9.safetensors"))
    with pytest.raises(ConfigError, match="non-finite"):
        yue2_encoder.inspect_native_token_head(tmp_path / "bad-v9.safetensors")


def test_window_stitching_covers_every_frame_with_centre_predictions(monkeypatch):
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.pos = nn.Parameter(torch.zeros(1, 8, 2))

        def forward(self, features):
            return nn.functional.one_hot(features[..., 0].round().long().clamp(0, 63), 64).float()

    monkeypatch.setattr(yue2_encoder, "instance_normalize", lambda values: np.asarray(values, dtype=np.float32))
    for total in (5, 8, 21, 40):
        features = np.stack([np.arange(total), np.zeros(total)], axis=1)
        assert yue2_encoder.predict_tokens(Head(), features, "cpu").tolist() == list(range(total))


def test_frame_reconciliation_trims_small_differences_and_rejects_large_ones():
    tokens, latents, trimmed = yue2_encoder.reconcile_frames([1, 2, 3, 4], torch.zeros(3, 64))
    assert (tokens, tuple(latents.shape), trimmed) == ([1, 2, 3], (3, 64), 1)
    with pytest.raises(ConfigError, match="do not describe the same audio"):
        yue2_encoder.reconcile_frames([1] * 10, torch.zeros(7, 64))


def test_encoder_tokens_are_trimmed_but_file_tokens_must_match(tmp_path):
    np.save(tmp_path / "latent.npy", np.zeros((5, 64), dtype=np.float32))
    manifest = tmp_path / "data.csv"
    manifest.write_text("caption,lyrics,latents_path\nx,y,latent.npy\n", encoding="utf-8")
    cfg = SimpleNamespace(dataset=SimpleNamespace(manifest_csv=manifest),
                          yue2=SimpleNamespace(objective="joint", cot="off", max_length=2048, train_on_score=False,
                                               semantic_encoder="mothersuperior-v4"))
    record = {"caption": "x", "lyrics": "y", "abc": "", "latents_path": tmp_path / "latent.npy",
              "semantic_tokens_path": None, "audio_path": None, "semantic_tokens": [1, 2, 3, 4, 5, 6]}
    example = prepare_example(record, cfg, Tokenizer())
    assert example["semantic_tokens"] == [1, 2, 3, 4, 5]
    assert example["frames_trimmed"] == 1 and example["semantic_source"] == "encoder"
    assert example["input_ids"][-2:] == [CODEC_OFFSET + 5, MUSIC_END]


def test_records_route_audio_rows_to_the_encoder_only_when_enabled(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"x")
    manifest = tmp_path / "data.csv"
    manifest.write_text("caption,lyrics,audio_path\nx,y,a.wav\n", encoding="utf-8")

    def cfg(encoder):
        return SimpleNamespace(dataset=SimpleNamespace(manifest_csv=manifest),
                               yue2=SimpleNamespace(objective="semantic", cot="off", semantic_encoder=encoder))

    assert load_records(cfg("mothersuperior-v4"))[0]["needs_encoder"] is True
    with pytest.raises(ConfigError, match="semantic_encoder"):
        load_records(cfg("none"))


def test_dataset_validation_accepts_audio_rows_with_encoder(tmp_path):
    (tmp_path / "a.wav").write_bytes(b"x")
    manifest = tmp_path / "data.csv"
    manifest.write_text("caption,audio_path\nsong,a.wav\n", encoding="utf-8")

    def config(encoder):
        return SimpleNamespace(
            dataset=SimpleNamespace(manifest_csv=manifest, preprocess_steps=[], dataset_json=None),
            trainer=SimpleNamespace(backend="yue2"), muse=SimpleNamespace(train_jsonl=None),
            yue2=SimpleNamespace(objective="joint", cot="off", caption_column="caption", audio_column="audio_path",
                                 semantic_tokens_column="semantic_tokens_path", latents_column="latents_path",
                                 abc_column="abc", semantic_encoder=encoder))

    assert validate_canonical_dataset(manifest, target_backend="yue2", config=config("mothersuperior-v4"))["compatible"]
    assert not validate_canonical_dataset(manifest, target_backend="yue2", config=config("none"))["compatible"]


def _companion_file(path, layers=1, rank=2, hidden=4, kv=2, inter=6):
    shapes = {"q_proj": (hidden, hidden), "k_proj": (kv, hidden), "v_proj": (kv, hidden), "o_proj": (hidden, hidden),
              "gate_proj": (inter, hidden), "up_proj": (inter, hidden), "down_proj": (hidden, inter)}
    generator = torch.Generator().manual_seed(0)
    tensors = {}
    for key in assets.companion_keys(layers):
        out, inp = shapes[key.rsplit(".", 1)[1]]
        tensors[f"{key}.lora_down.weight"] = torch.randn(rank, inp, generator=generator)
        tensors[f"{key}.lora_up.weight"] = torch.randn(out, rank, generator=generator)
    for name, shape in {"vae2llm.weight": (hidden, 3), "vae2llm.bias": (hidden,), "llm2vae.weight": (3, hidden), "llm2vae.bias": (3,)}.items():
        tensors[name] = torch.randn(shape, generator=generator)
    save_file(tensors, str(path), metadata={"format": "yue2-nar-companion-v1", "rank": str(rank), "scale": "1.0",
                                            "layers": str(layers), "source_sha256": "abc"})
    return tensors, shapes


def _native_companion_file(path, *, finite=True, metadata=None):
    shapes = {"q_proj": (4, 4), "k_proj": (2, 4), "v_proj": (2, 4), "o_proj": (4, 4),
              "gate_proj": (6, 4), "up_proj": (6, 4), "down_proj": (4, 6)}
    tensors = {}
    for module, projections in assets.NAR_TARGETS:
        for projection in projections:
            out, inp = shapes[projection]
            base = f"layers.0.{module}.{projection}"
            tensors[f"{base}.lora_A"] = torch.zeros(32, inp)
            tensors[f"{base}.lora_B"] = torch.zeros(out, 32)
    tensors.update({"vae2llm.weight": torch.zeros(4, 3), "vae2llm.bias": torch.zeros(4),
                    "llm2vae.weight": torch.zeros(3, 4), "llm2vae.bias": torch.zeros(3)})
    if not finite:
        tensors["layers.0.nar_self_attn.q_proj.lora_A"][0, 0] = float("inf")
    save_file(tensors, str(path), metadata)
    return tensors, shapes


def test_v9_native_companion_normalizes_exact_flat_layout(tmp_path, monkeypatch):
    native, shapes = _native_companion_file(tmp_path / "companion-v9.safetensors")
    monkeypatch.setattr(assets, "LAYERS", 1)
    monkeypatch.setattr(assets, "SHAPES", shapes)
    monkeypatch.setattr(assets, "IO_SHAPES", {"vae2llm.weight": (4, 3), "vae2llm.bias": (4,),
                                                "llm2vae.weight": (3, 4), "llm2vae.bias": (3,)})
    tensors, metadata = yue2_companion.load_companion(tmp_path / "companion-v9.safetensors")
    assert metadata["format"] == "yue2-nar-companion-native-v9" and metadata["rank"] == "32"
    assert torch.equal(tensors["model.layers.0.nar_self_attn.q_proj.lora_down.weight"],
                       native["layers.0.nar_self_attn.q_proj.lora_A"])

    _native_companion_file(tmp_path / "released-companion-v9.safetensors", metadata={"format": "pt"})
    _, released_metadata = yue2_companion.load_companion(tmp_path / "released-companion-v9.safetensors")
    assert released_metadata["format"] == "yue2-nar-companion-native-v9"

    _native_companion_file(tmp_path / "nonfinite-v9.safetensors", finite=False)
    with pytest.raises(ConfigError, match="non-finite"):
        yue2_companion.load_companion(tmp_path / "nonfinite-v9.safetensors")


def test_companion_merges_lora_deltas_and_replaces_projections(tmp_path):
    tensors, shapes = _companion_file(tmp_path / "companion.safetensors")

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=1)
            self.model = nn.Module()
            layer = nn.Module()
            layer.nar_self_attn = nn.Module()
            layer.nar_mlp = nn.Module()
            layer.self_attn = nn.Module()
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(layer.nar_self_attn, name, nn.Linear(shapes[name][1], shapes[name][0], bias=False))
                setattr(layer.self_attn, name, nn.Linear(shapes[name][1], shapes[name][0], bias=False))
            for name in ("gate_proj", "up_proj", "down_proj"):
                setattr(layer.nar_mlp, name, nn.Linear(shapes[name][1], shapes[name][0], bias=False))
            self.model.layers = nn.ModuleList([layer])
            self.vae2llm = nn.Linear(3, 4)
            self.llm2vae = nn.Linear(4, 3)

    model = Model()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    assert yue2_companion.apply_companion(model, tmp_path / "companion.safetensors") == 7
    key = "model.layers.0.nar_mlp.down_proj"
    expected = before[f"{key}.weight"] + tensors[f"{key}.lora_up.weight"] @ tensors[f"{key}.lora_down.weight"]
    assert torch.allclose(model.get_submodule(key).weight, expected, atol=1e-6)
    assert torch.equal(model.vae2llm.bias, tensors["vae2llm.bias"])
    assert torch.equal(model.model.layers[0].self_attn.q_proj.weight, before["model.layers.0.self_attn.q_proj.weight"])
    model.config.num_hidden_layers = 2
    with pytest.raises(ConfigError, match="targets 1 layers"):
        yue2_companion.apply_companion(model, tmp_path / "companion.safetensors")


def test_generation_requires_the_companion_an_adapter_was_trained_with(tmp_path, monkeypatch):
    cfg = SimpleNamespace(yue2=SimpleNamespace(nar_companion="none"))
    metadata = {"nar_companion": {"sha256": "trained", "applied_in_training": True}}
    with pytest.raises(ConfigError, match="set yue2.nar_companion"):
        yue2_generate.resolve_companion(cfg, metadata)
    _companion_file(tmp_path / "companion.safetensors")
    monkeypatch.setattr(yue2_generate, "realaudio_assets", lambda config, parts: {"companion": tmp_path / "companion.safetensors"})
    cfg.yue2.nar_companion = "mothersuperior-v4"
    with pytest.raises(ConfigError, match="differs"):
        yue2_generate.resolve_companion(cfg, metadata)
    path, identity = yue2_generate.resolve_companion(cfg, {"nar_companion": None})
    assert identity["applied_in_training"] is False and identity["sha256"] == assets.sha256_file(path)


def test_offline_provisioning_reports_missing_assets(tmp_path):
    with pytest.raises(ConfigError, match="Missing YuE2 real-audio assets"):
        assets.ensure_realaudio_assets(tmp_path, ["encoder", "regularizer"], allow_download=False)


def test_v9_offline_provisioning_names_selected_safetensors(tmp_path):
    with pytest.raises(ConfigError, match="tokenizer_head_joint_v9.safetensors"):
        assets.ensure_realaudio_assets(tmp_path, ["encoder"], allow_download=False,
                                       choices={"encoder": "mothersuperior-v9"})


def test_v9_cached_head_is_reverified_and_provenance_is_rebuilt(tmp_path, monkeypatch):
    monkeypatch.setattr(yue2_encoder, "build_token_head", _small_head)
    root = tmp_path / "realaudio"
    root.mkdir()
    save_file(_small_head().state_dict(), str(root / assets.HEAD_V9_FILE))
    digest = assets.sha256_file(root / assets.HEAD_V9_FILE)
    monkeypatch.setattr(assets, "HEAD_V9_PIN", (assets.HEAD_V9_FILE,
                                                (root / assets.HEAD_V9_FILE).stat().st_size, digest))
    mert = root / assets.MERT_DIR
    mert.mkdir()
    (mert / "model.safetensors").write_bytes(b"present")
    result = assets.ensure_realaudio_assets(root, ["encoder"], allow_download=False,
                                            choices={"encoder": "mothersuperior-v9"})
    provenance = json.loads(result["provenance"].read_text(encoding="utf-8"))["head_v9"]
    assert provenance["revision"] == assets.TOKENIZER_V9[1]
    assert provenance["installed_sha256"] == digest and provenance["tensors"] == len(_small_head().state_dict())

    (root / assets.HEAD_V9_FILE).write_bytes(b"corrupt")
    with pytest.raises(ConfigError, match="pinned file"):
        assets.ensure_realaudio_assets(root, ["encoder"], allow_download=False,
                                       choices={"encoder": "mothersuperior-v9"})


def test_mert_snapshot_rejects_unreviewed_code(tmp_path):
    for name, (size, _) in assets.MERT_PINS.items():
        (tmp_path / name).write_bytes(b"x" * (size if name != "model.safetensors" else 1))
    with pytest.raises(ConfigError, match="pinned size|sha256"):
        assets.verify_mert_snapshot(tmp_path)


def test_regularizer_examples_keep_the_song_start_and_mark_completion():
    record = {"name": "s", "style": "a b", "lyrics": "c", "codec": np.arange(100, dtype=np.int32)}
    example = yue2_regularizer.regularizer_example(record, Tokenizer(), max_length=60)
    prefix = example["prefix_ids"]
    assert len(example["input_ids"]) == 59 and not example["complete"]
    assert example["input_ids"][len(prefix):len(prefix) + 2] == [CODEC_OFFSET, CODEC_OFFSET + 1]
    assert example["labels"][:len(prefix)] == [-100] * len(prefix)
    whole = yue2_regularizer.regularizer_example({**record, "codec": np.arange(5)}, Tokenizer(), max_length=60)
    assert whole["complete"] and whole["input_ids"][-1] == MUSIC_END
    assert yue2_regularizer.regularizer_example(record, Tokenizer(), max_length=len(prefix) + 4) is None


def test_regularizer_count_matches_the_requested_fraction():
    generator = torch.Generator().manual_seed(0)
    assert yue2_regularizer.regularizer_count(1, 0.5, generator) == 1
    assert yue2_regularizer.regularizer_count(3, 0.25, generator) == 1
    assert yue2_regularizer.regularizer_count(4, 0.0, generator) == 0
    draws = [yue2_regularizer.regularizer_count(1, 0.2, generator) for _ in range(4000)]
    assert abs(np.mean(draws) - 0.25) < 0.03


class MlpBranches(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Module()
        for branch in ("self_attn", "nar_self_attn"):
            setattr(self.layer, branch, nn.ModuleDict({n: nn.Linear(2, 2) for n in ("q_proj", "k_proj", "v_proj", "o_proj")}))
        for branch in ("mlp", "nar_mlp"):
            setattr(self.layer, branch, nn.ModuleDict({n: nn.Linear(2, 2) for n in ("gate_proj", "up_proj", "down_proj")}))


def test_lora_targets_include_mlp_projections_of_the_objective_branch():
    cfg = SimpleNamespace(yue2=SimpleNamespace(objective="semantic"), lora=SimpleNamespace(target_modules=["gate_proj", "q_proj"]))
    assert sorted(yue2_runtime.target_modules(MlpBranches(), cfg)) == ["layer.mlp.gate_proj", "layer.self_attn.q_proj"]
    cfg.yue2.objective = "acoustic"
    assert sorted(yue2_runtime.target_modules(MlpBranches(), cfg)) == ["layer.nar_mlp.gate_proj", "layer.nar_self_attn.q_proj"]
    cfg.lora.target_modules = ["fc1"]
    with pytest.raises(ConfigError, match="gate_proj"):
        yue2_runtime.target_modules(MlpBranches(), cfg)


def _payload(tmp_path, **section):
    return {"project_name": "yue2-test", "output_dir": str(tmp_path / "output"),
            "dataset": {"manifest_csv": str(tmp_path / "manifest.csv")},
            "trainer": {"backend": "yue2", "model_variant": "YuE2-3B", "vendor_repo": str(tmp_path / "vendor"),
                        "checkpoints_dir": str(tmp_path / "checkpoints")},
            "yue2": section}


@pytest.mark.parametrize("section,message", [
    ({"semantic_encoder": "other"}, "semantic_encoder"),
    ({"nar_companion": "other"}, "nar_companion"),
    ({"objective": "semantic", "regularizer_fraction": 1.0}, "regularizer_fraction"),
    ({"objective": "acoustic", "regularizer_fraction": 0.5}, "semantic or joint"),
    ({"validation_rows": -1}, "validation_rows"),
    ({"ar_loss_weight": 0}, "ar_loss_weight"),
    ({"nar_loss_weight": float("inf")}, "nar_loss_weight"),
    ({"cot": "full", "score_dropout": 1.0}, "score_dropout"),
    ({"score_dropout": 0.5}, "requires cot"),
    ({"semantic_encoder": "mothersuperior-v9", "nar_companion": "mothersuperior-v4"}, "same Mothersuperior pair"),
])
def test_realaudio_config_validation(tmp_path, section, message):
    with pytest.raises(ConfigError, match=message):
        RunConfig.from_dict(_payload(tmp_path, **section), base_dir=tmp_path)


def test_realaudio_config_round_trips_and_rejects_foreign_lora_targets(tmp_path):
    payload = _payload(tmp_path, objective="joint", semantic_encoder="mothersuperior-v4", regularizer_fraction=0.5,
                       nar_companion="mothersuperior-v4", validation_rows=1)
    payload["lora"] = {"target_modules": ["q_proj", "gate_proj", "down_proj"]}
    config = RunConfig.from_dict(payload, base_dir=tmp_path)
    restored = RunConfig.from_dict(config.to_dict(), base_dir=tmp_path)
    assert (restored.yue2.semantic_encoder, restored.yue2.regularizer_fraction, restored.yue2.nar_companion,
            restored.yue2.validation_rows) == ("mothersuperior-v4", 0.5, "mothersuperior-v4", 1)
    payload["lora"] = {"target_modules": ["fc1"]}
    with pytest.raises(ConfigError, match="LoRA targets"):
        RunConfig.from_dict(payload, base_dir=tmp_path)


def test_v9_config_and_studio_choices_round_trip(tmp_path):
    payload = _payload(tmp_path, objective="joint", semantic_encoder="mothersuperior-v9",
                       nar_companion="mothersuperior-v9")
    config = RunConfig.from_dict(payload, base_dir=tmp_path)
    restored = RunConfig.from_dict(config.to_dict(), base_dir=tmp_path)
    assert (restored.yue2.semantic_encoder, restored.yue2.nar_companion) == (
        "mothersuperior-v9", "mothersuperior-v9",
    )
    definitions = yue2_backend.build_node_definitions(tmp_path, _default_paths(tmp_path))
    model_fields = {field["key"]: field for field in definitions[yue2_backend.MODEL_NODE_TYPE]["fields"]}
    recipe_fields = {field["key"]: field for field in definitions["yue2_training"]["fields"]}
    assert "mothersuperior-v9" in model_fields["nar_companion"]["options"]
    assert "mothersuperior-v9" in recipe_fields["semantic_encoder"]["options"]


def test_compile_payload_carries_realaudio_controls(tmp_path):
    definitions = yue2_backend.build_node_definitions(tmp_path, _default_paths(tmp_path))
    model = {"params": {field["key"]: field["default"] for field in definitions[yue2_backend.MODEL_NODE_TYPE]["fields"]}}
    model["params"]["nar_companion"] = "mothersuperior-v4"
    payload: dict = {"trainer": {}}
    optional = {"recipe": {"params": {"objective": "joint", "semantic_encoder": "mothersuperior-v4",
                                      "regularizer_fraction": 0.5, "validation_rows": 2,
                                      "ar_loss_weight": 1.5, "nar_loss_weight": 0.75, "score_dropout": 0.25,
                                      "cot": "full"}}}
    yue2_backend.extend_compile_payload(payload, model_node=model, optional_inputs=optional, output_dir=tmp_path)
    assert payload["yue2"]["nar_companion"] == "mothersuperior-v4"
    assert payload["yue2"]["semantic_encoder"] == "mothersuperior-v4"
    assert payload["yue2"]["regularizer_fraction"] == 0.5 and payload["yue2"]["validation_rows"] == 2
    assert (payload["yue2"]["ar_loss_weight"], payload["yue2"]["nar_loss_weight"],
            payload["yue2"]["score_dropout"]) == (1.5, 0.75, 0.25)


def test_regularizer_items_join_each_group_with_equal_weight(tmp_path, monkeypatch):
    class Tiny(nn.Module):
        def __init__(self): super().__init__(); self.weight = nn.Parameter(torch.tensor(1.0))
        @classmethod
        def from_pretrained(cls, *args, **kwargs): return cls()

    module = ModuleType("yue2.modeling_yue2"); module.YuE2ForCausalLM = Tiny
    package = ModuleType("yue2"); package.__path__ = []
    monkeypatch.setitem(sys.modules, "yue2", package)
    monkeypatch.setitem(sys.modules, "yue2.modeling_yue2", module)
    monkeypatch.setattr(yue2, "import_runtime", lambda config: package)
    monkeypatch.setattr(yue2, "model_paths", lambda config: (tmp_path, tmp_path))
    monkeypatch.setattr(yue2, "checkpoint_identities", lambda *args: {"mot": {}, "vae": {}})
    monkeypatch.setattr(yue2, "runtime_identity", lambda config: "runtime")
    monkeypatch.setattr(yue2, "_prepare", lambda *args, **kwargs: ([{
        "value": 1.0, "source_group": "row:1", "source_group_explicit": False,
        "split": None, "row_number": 1, "audio_path": None, "semantic_tokens": [1],
    }], "semantic"))
    monkeypatch.setattr(yue2, "attach_adapter", lambda model, config: model)
    pool = SimpleNamespace(validation=[{"regularizer": "held", "v": 7.0}], draw=lambda generator: {"regularizer": "s", "v": 5.0})
    monkeypatch.setattr(yue2, "_regularizer", lambda *args: pool)
    monkeypatch.setattr(yue2, "_loss", lambda model, item, config: model.weight * item.get("v", item.get("value")))
    monkeypatch.setattr(yue2, "_save", lambda *args, **kwargs: None)
    gradients, events = [], []

    class CaptureOptimizer:
        def __init__(self, params, **kwargs): self.params = list(params)
        def zero_grad(self, set_to_none=True):
            for parameter in self.params: parameter.grad = None
        def step(self): gradients.append(float(self.params[0].grad))

    class Scheduler:
        def step(self): pass
        def get_last_lr(self): return [1e-3]

    monkeypatch.setattr(torch.optim, "AdamW", CaptureOptimizer)
    import arrietty.training.lr_schedule as schedules
    monkeypatch.setattr(schedules, "build_lr_scheduler", lambda *a, **k: Scheduler())
    cfg = SimpleNamespace(
        trainer=SimpleNamespace(precision="fp32", optimizer_type="adamw", quantization_mode="none", device="cpu",
                                batch_size=1, gradient_accumulation=1, epochs=1, learning_rate=1e-3, weight_decay=0.0,
                                warmup_steps=0, scheduler_type="constant", max_grad_norm=100.0, resume_from=None,
                                log_every=1, save_every=0),
        yue2=SimpleNamespace(objective="semantic", cot="off", train_on_score=False, regularizer_fraction=0.5),
        lora=SimpleNamespace(target_modules=[], rank=2, alpha=4, dropout=0.0, bias="none"),
        eval=SimpleNamespace(seed=7),
    )
    yue2.train_yue2_lora(cfg, run_dir=tmp_path, log_event=lambda *a: events.append(a), update_metrics=lambda *a: None)
    assert gradients == [3.0]
    history = json.loads((tmp_path / "validation.json").read_text())
    assert history[0] == {"step": 0, "train_probe_loss": 1.0, "minted_val_loss": 7.0}
    assert history[-1]["step"] == 1


def test_resume_rejects_changed_lora_targets(tmp_path, monkeypatch):
    class Saved:
        def save_pretrained(self, path, **kwargs):
            (Path(path) / "adapter_config.json").write_text("{}", encoding="utf-8")

    cfg = SimpleNamespace(trainer=SimpleNamespace(resume_from=tmp_path / "a", device="cpu"),
                          yue2=SimpleNamespace(objective="semantic", cot="off", train_on_score=False),
                          lora=SimpleNamespace(target_modules=["q_proj", "gate_proj"]))
    yue2_runtime.save_adapter(Saved(), tmp_path / "a", cfg, conditioning="semantic", step=1, epoch=1,
                              weights={"mot": {}, "vae": {}}, runtime_sha256="r")
    cfg.lora.target_modules = ["q_proj"]
    with pytest.raises(ConfigError, match="lora_targets"):
        yue2._resume(object(), None, None, cfg, "semantic", lambda *a: None, {"mot": {}, "vae": {}}, "r")
