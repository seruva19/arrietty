from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pytest

from arrietty.checkpoints import missing_checkpoints
from arrietty.config import ConfigError, RunConfig
from arrietty.fluxmusic_assets import (
    CLAP_REPO, T5_REPO, T5_REVISION, missing_fluxmusic_checkpoints,
)
from arrietty.graph_templates import _template_graph
from arrietty.graph_compile import compile_graph_spec
from arrietty.training.fluxmusic import _flow_sample, _initial_noise
from arrietty.training.fluxmusic_cache import _cache_asset_identity
from arrietty.training.fluxmusic_runtime import _validate_adapter_metadata, fluxmusic_base_identity, prepare_fluxmusic_source


def _payload(tmp_path: Path) -> dict:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path,caption\nclip.wav,ambient piano\n", encoding="utf-8")
    return {
        "project_name": "fluxmusic-test", "output_dir": str(tmp_path / "output"),
        "dataset": {"manifest_csv": str(manifest), "max_duration": 10},
        "trainer": {
            "backend": "fluxmusic", "model_variant": "small",
            "vendor_repo": str(tmp_path / "vendor"), "checkpoints_dir": str(tmp_path / "models"),
        },
    }


def test_fluxmusic_template_exposes_conditioning_and_flow_sampler(tmp_path: Path) -> None:
    graph = _template_graph(tmp_path, "fluxmusic")
    types = {node["type"] for node in graph["nodes"]}
    assert {"fluxmusic_conditioning", "fluxmusic_sampling", "trainer_fluxmusic"} <= types
    runtime = next(node for node in graph["nodes"] if node["id"] == "runtime")
    optimization = next(node for node in graph["nodes"] if node["id"] == "model-optimization")
    assert "gradient_checkpointing" not in runtime["params"]
    assert optimization["params"]["gradient_checkpointing"] is False


def test_fluxmusic_config_rejects_unsupported_size(tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["trainer"]["model_variant"] = "huge"
    with pytest.raises(ConfigError, match="supported FluxMusic size"):
        RunConfig.from_dict(payload)


def test_biggiant_remains_registered_but_config_is_unavailable(tmp_path: Path) -> None:
    from arrietty.model_backends.fluxmusic import build_node_definitions

    # Registration is retained; an unavailable checkpoint is not a smaller model alias.
    definitions = build_node_definitions(tmp_path, {
        "fluxmusic_checkpoints": str(tmp_path / "models"), "fluxmusic_vendor": str(tmp_path / "vendor"),
    })
    model = definitions["model_fluxmusic"]
    fields = model["fields"]
    assert "biggiant" in next(field for field in fields if field["key"] == "model_variant")["options"]
    payload = _payload(tmp_path)
    payload["trainer"]["model_variant"] = "biggiant"
    with pytest.raises(ConfigError, match="biggiant is unavailable"):
        RunConfig.from_dict(payload)


def test_biggiant_runtime_rejected_before_model_import_or_allocation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    from arrietty.training.fluxmusic_runtime import load_fluxmusic_bundle

    config = RunConfig.from_dict(_payload(tmp_path))
    config.trainer.model_variant = "biggiant"  # Exercise the direct runtime boundary too.
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name in {"torch", "diffusers", "transformers", "constants"}:
            pytest.fail("model dependency import reached: " + name)
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    with pytest.raises(ConfigError, match="biggiant is unavailable"):
        load_fluxmusic_bundle(config)


@pytest.mark.parametrize("command", ["download-checkpoints", "train", "generate"])
def test_biggiant_cli_rejected_before_download_or_worker(command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import arrietty.cli as cli

    payload = _payload(tmp_path)
    payload["trainer"]["model_variant"] = "biggiant"
    payload["eval"] = {"adapter_path": str(tmp_path / "adapter")}
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(cli, "get_trainer_manager", lambda: pytest.fail("worker manager reached"))
    monkeypatch.setattr(cli, "download_required_checkpoints", lambda *a, **k: pytest.fail("download reached"))
    args = cli.build_parser().parse_args([command, "--config", str(config_path)])
    with pytest.raises(ConfigError, match="biggiant is unavailable"):
        cli._dispatch(args)


@pytest.mark.parametrize("variant", ["small", "base", "large", "giant_full"])
def test_released_fluxmusic_configs_remain_valid(variant: str, tmp_path: Path) -> None:
    payload = _payload(tmp_path)
    payload["trainer"]["model_variant"] = variant
    assert RunConfig.from_dict(payload).trainer.model_variant == variant


def test_unavailable_biggiant_does_not_break_config_list_or_graph_catalog(tmp_path: Path) -> None:
    from starlette.testclient import TestClient

    from arrietty.api import create_app

    (tmp_path / "web").mkdir()
    (tmp_path / "web/index.html").write_text("<div></div>", encoding="utf-8")
    configs = tmp_path / "configs"
    configs.mkdir()
    variants = {"small", "base", "large", "biggiant", "giant_full"}
    for variant in variants:
        payload = _payload(tmp_path)
        payload["trainer"]["model_variant"] = variant
        (configs / f"{variant}.yaml").write_text(json.dumps(payload), encoding="utf-8")
    with TestClient(create_app(tmp_path, trusted_test_client=True), base_url="http://127.0.0.1") as client:
        listed = client.get("/api/configs")
        assert listed.status_code == 200
        rows = {Path(row["path"]).stem: row for row in listed.json()}
        assert variants <= rows.keys()
        assert "biggiant is unavailable" in rows["biggiant"]["error"]
        for variant in variants - {"biggiant"}:
            assert "error" not in rows[variant]
            assert rows[variant]["model_variant"] == variant
            assert rows[variant]["missing_checkpoints"]
        catalog = client.get("/api/graphs/catalog")
        assert catalog.status_code == 200
        descriptors = [entry for entry in catalog.json()["templates"] if entry["backend"] == "fluxmusic"]
        assert descriptors and all("graph" not in entry for entry in descriptors)
        assert {entry["variant"] for entry in descriptors} == variants
        for variant in sorted(variants):
            descriptor = next(entry for entry in descriptors if entry["variant"] == variant)
            detail = client.get(f"/api/graphs/templates/{descriptor['id']}")
            assert detail.status_code == 200
            template = detail.json()
            assert {key: template[key] for key in descriptor} == descriptor
            model = next(node for node in template["graph"]["nodes"] if node["type"] == "model_fluxmusic")
            assert model["params"]["model_variant"] == variant


def test_fluxmusic_source_preflight_and_assets(tmp_path: Path) -> None:
    config = RunConfig.from_dict(_payload(tmp_path))
    with pytest.raises(ConfigError, match="source is missing"):
        prepare_fluxmusic_source(config)
    missing = missing_checkpoints(tmp_path / "models", "small", backend="fluxmusic")
    assert "musicflow_s.pt" in missing
    assert "audioldm2/vae" in missing


def _write(path: Path, value: bytes = b"x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value)


def test_fluxmusic_asset_contract_requires_exact_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import hashlib
    import arrietty.fluxmusic_assets as assets
    payloads = {
        "musicflow_s.pt": b"model",
        "audioldm2/vae/config.json": b"vae-config",
        "audioldm2/vae/diffusion_pytorch_model.safetensors": b"vae",
        "audioldm2/vocoder/config.json": b"vocoder-config",
        "audioldm2/vocoder/model.safetensors": b"vocoder",
        "t5-v1_1-xxl/config.json": b"t5-config",
        "t5-v1_1-xxl/pytorch_model.bin": b"t5",
        "t5-v1_1-xxl/spiece.model": b"spiece",
        "t5-v1_1-xxl/tokenizer_config.json": b"tokens",
        "t5-v1_1-xxl/special_tokens_map.json": b"special",
        "clap/config.json": b"clap-config",
        "clap/pytorch_model.bin": b"clap-model",
        "clap/tokenizer_config.json": b"tokens",
        "clap/tokenizer.json": b"tokenizer",
        "clap/vocab.json": b"vocab",
        "clap/merges.txt": b"merges",
        "clap/special_tokens_map.json": b"special",
    }
    pins = {}
    for relative, data in payloads.items():
        role = "model" if relative.startswith("musicflow_") else "audioldm2" if relative.startswith("audioldm2/") else "t5" if relative.startswith("t5-") else "clap"
        pins[relative] = {"repo": "test/repo", "revision": "test-revision", "filename": relative,
                          "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), "role": role}
    monkeypatch.setattr(assets, "FILE_PINS", pins)
    monkeypatch.setattr(assets, "WEIGHTS", {"small": "musicflow_s.pt"})
    root = tmp_path / "models"
    for relative, data in payloads.items():
        _write(root / relative, data)
    assert missing_fluxmusic_checkpoints(root, "small") == []
    _write(root / "clap/pytorch_model.bin", b"X" * len(payloads["clap/pytorch_model.bin"]))
    assert missing_fluxmusic_checkpoints(root, "small") == ["clap"]
    _write(root / "clap/pytorch_model.bin", payloads["clap/pytorch_model.bin"])
    _write(root / "audioldm2/vae/diffusion_pytorch_model.safetensors", b"wrong-size")
    assert missing_fluxmusic_checkpoints(root, "small") == ["audioldm2/vae"]

def test_fluxmusic_uses_exact_upstream_t5_asset():
    assert T5_REPO == "google/t5-v1_1-xxl"
    assert T5_REVISION == "b87b840b2ad9e215609f12c77cf62063120c3fd4"
    assert CLAP_REPO == "laion/larger_clap_music"


def test_fluxmusic_compiles_gradient_checkpointing(tmp_path: Path) -> None:
    graph = _template_graph(tmp_path, "fluxmusic")
    optimization = next(node for node in graph["nodes"] if node["id"] == "model-optimization")
    optimization["params"]["gradient_checkpointing"] = True
    assert compile_graph_spec(graph, project_root=tmp_path).config.trainer.gradient_checkpointing is True


def test_fluxmusic_initial_noise_is_seeded():
    torch = pytest.importorskip("torch")
    first = _initial_noise(torch, (2, 3), torch.device("cpu"), 41)
    second = _initial_noise(torch, (2, 3), torch.device("cpu"), 41)
    different = _initial_noise(torch, (2, 3), torch.device("cpu"), 42)
    assert torch.equal(first, second)
    assert not torch.equal(first, different)


def test_fluxmusic_sampler_matches_upstream_experience_playback_terminal():
    torch = pytest.importorskip("torch")

    class Model:
        def __call__(self, *, x, t, offset):
            return x * 0.25 + t[:, None] + offset

    initial = torch.tensor([[2.0]])
    cond, uncond = {"offset": 0.4}, {"offset": -0.2}
    actual = _flow_sample(Model(), initial.clone(), cond, uncond, steps=3, guidance=2.0)
    source = Path(__file__).resolve().parents[1] / "vendor" / "FluxMusic" / "train.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    rf_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "RF")
    namespace = {"torch": torch, "math": math}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[rf_class], type_ignores=[])), str(source), "exec"), namespace)
    upstream = namespace["RF"]().sample_with_xps(
        Model(), initial.clone(), conds=cond, null_cond=uncond, sample_steps=3, cfg=2.0
    )[-1]
    torch.testing.assert_close(actual, upstream, rtol=1e-5, atol=1e-7)


def test_fluxmusic_adapter_metadata_binds_variant_and_checkpoint(tmp_path: Path):
    weights = tmp_path / "musicflow_s.pt"
    weights.write_bytes(b"official-base")
    identity = fluxmusic_base_identity(weights)
    payload = {
        "format": "arrietty-fluxmusic-lora-v1", "model_variant": "small",
        "base_checkpoint": identity, "peft": {},
    }
    _validate_adapter_metadata(payload, "small", identity)
    with pytest.raises(ConfigError, match="targets variant"):
        _validate_adapter_metadata(payload, "base", identity)
    with pytest.raises(ConfigError, match="base checkpoint"):
        _validate_adapter_metadata(payload, "small", {"sha256": "different", "bytes": 1})


def test_fluxmusic_cache_identity_tracks_encoder_assets(tmp_path: Path):
    payload = _payload(tmp_path)
    payload["trainer"].update({
        "precompute_vae_latents": True, "precompute_conditioning_embeddings": True,
    })
    config = RunConfig.from_dict(payload)
    root = config.trainer.checkpoints_dir
    for name in (
        "audioldm2/vae/config.json", "audioldm2/vae/diffusion_pytorch_model.safetensors",
        "t5-v1_1-xxl/config.json", "t5-v1_1-xxl/pytorch_model.bin", "t5-v1_1-xxl/spiece.model",
        "clap/config.json", "clap/pytorch_model.bin", "clap/tokenizer.json",
    ):
        _write(root / name)
    before = _cache_asset_identity(config)
    _write(root / "clap/pytorch_model.bin", b"changed-size")
    after = _cache_asset_identity(config)
    assert before != after
