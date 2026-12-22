from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import arrietty.jukebox_assets as assets
import arrietty.checkpoints as checkpoints
from arrietty.model_backends import jukebox as backend
from arrietty.training import jukebox as training
from arrietty.config_base import ConfigError
from arrietty.config_jukebox import validate_jukebox_config
from arrietty.jukebox_assets import JUKEBOX_ASSETS, SOURCE_REVISION, WEIGHTS_TERMS
from arrietty.training.jukebox import decode_coarse_preview, jukebox_prior_loss
from arrietty.training.jukebox_data import (
    CACHE_FORMAT,
    CONDITIONING_TOKENS,
    JukeboxCodeDataset,
    collate_level2_caches,
    load_level2_cache,
    save_level2_cache,
)
from arrietty.training.jukebox_lora import (
    ARCHITECTURE,
    LORA_COMPONENTS,
    LORA_LAYERS,
    apply_jukebox_lora,
    load_jukebox_adapter,
    save_jukebox_adapter,
)


class _Conv1D(nn.Module):
    def __init__(self, n_in: int, n_out: int) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_in, n_out))
        self.b = nn.Parameter(torch.zeros(n_out))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value @ self.w + self.b


class _Block(nn.Module):
    def __init__(self, width: int = 4) -> None:
        super().__init__()
        self.attn = nn.Module()
        self.attn.c_attn = _Conv1D(width, width * 3)
        self.attn.c_proj = _Conv1D(width, width)
        self.mlp = nn.Module()
        self.mlp.c_fc = _Conv1D(width, width * 4)
        self.mlp.c_proj = _Conv1D(width * 4, width)


class _TinyTopPrior(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.level = 2
        self.n_ctx = 6144
        self.prior = nn.Module()
        self.prior.width = 2048
        self.prior.transformer = nn.Module()
        self.prior.transformer._attn_mods = nn.ModuleList([_Block() for _ in range(72)])

    def z_forward(self, z, z_conds, y, fp16):
        del z_conds, fp16
        output = self.prior.transformer._attn_mods[0].attn.c_proj(torch.ones(z.shape[0], 1, 4))
        loss = output.square().mean() + (z.float().mean() + y.float().mean()) * 0
        return loss, {"bpd": loss.detach()}


def test_architecture_is_the_released_1b_lyrics_top_prior() -> None:
    assert SOURCE_REVISION == "08efbbc1d4ed1a3cef96e08a931944c8b4d63bb3"
    assert WEIGHTS_TERMS == "OpenAI Noncommercial Use License"
    assert (ARCHITECTURE.level, ARCHITECTURE.context_tokens) == (2, 6144)
    assert (ARCHITECTURE.prior_width, ARCHITECTURE.prior_depth, ARCHITECTURE.heads) == (2048, 72, 2)
    assert (ARCHITECTURE.attention_order, ARCHITECTURE.lyric_tokens) == (12, 384)
    assert LORA_LAYERS == tuple(range(0, 72, 4))
    assert LORA_COMPONENTS == ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")


def test_conv1d_lora_uses_input_by_output_layout_and_only_jump_layers(tmp_path: Path) -> None:
    model = _TinyTopPrior()
    targets = apply_jukebox_lora(model, rank=8, alpha=16)
    assert len(targets) == 18 * 4
    assert targets[0] == "prior.transformer._attn_mods.0.attn.c_attn.w"
    assert targets[-1] == "prior.transformer._attn_mods.68.mlp.c_proj.w"
    assert not hasattr(model.prior.transformer._attn_mods[1].attn.c_attn, "parametrizations")

    projection = model.prior.transformer._attn_mods[0].attn.c_attn
    adapter = projection.parametrizations.w[0]
    assert adapter.lora_A.shape == (4, 8)
    assert adapter.lora_B.shape == (8, 12)
    original = projection.parametrizations.w.original.detach().clone()
    with torch.no_grad():
        adapter.lora_B.fill_(0.25)
    assert not torch.equal(original, projection.w)

    saved = save_jukebox_adapter(model, tmp_path / "adapter", rank=8, alpha=16, base_sha256="a" * 64)
    restored = _TinyTopPrior()
    apply_jukebox_lora(restored, rank=8, alpha=16)
    loaded = load_jukebox_adapter(restored, saved, expected_base_sha256="a" * 64)
    assert loaded == sorted(targets)
    assert torch.equal(
        restored.prior.transformer._attn_mods[0].attn.c_attn.parametrizations.w[0].lora_B,
        adapter.lora_B,
    )


def test_adapter_metadata_is_strictly_bound_to_base_and_targets(tmp_path: Path) -> None:
    model = _TinyTopPrior()
    apply_jukebox_lora(model)
    root = save_jukebox_adapter(model, tmp_path / "adapter", rank=8, alpha=16, base_sha256="b" * 64)
    assert (root / "adapter_model.safetensors").is_file()
    assert not (root / "adapter.pt").exists()
    metadata_path = root / "adapter_config.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["non_commercial"] is True
    assert metadata["architecture"]["lora_layers"] == list(range(0, 72, 4))
    with pytest.raises(ConfigError, match="metadata mismatch"):
        load_jukebox_adapter(model, root, expected_base_sha256="c" * 64)
    metadata["base_checkpoint_sha256"] = "b" * 64
    metadata["targets"] = metadata["targets"][:-1]
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ConfigError, match="metadata mismatch"):
        load_jukebox_adapter(model, root, expected_base_sha256="b" * 64)


def test_exact_level2_cache_round_trip_and_collation(tmp_path: Path) -> None:
    audio = tmp_path / "source.raw"
    audio.write_bytes(b"source audio identity")
    cache = save_level2_cache(
        tmp_path / "track.jukebox.pt",
        codes=torch.tensor([1, 2, 2047]),
        conditioning=torch.arange(CONDITIONING_TOKENS),
        source_audio=audio,
    )
    payload = load_level2_cache(cache)
    assert payload["format"] == CACHE_FORMAT
    assert payload["level"] == 2
    assert payload["vqvae_sha256"] == JUKEBOX_ASSETS[1].sha256
    batch = collate_level2_caches([payload, payload], context_tokens=2)
    assert batch["codes"].tolist() == [[1, 2], [1, 2]]
    assert batch["conditioning"].shape == (2, CONDITIONING_TOKENS)


def test_cache_rejects_wrong_vq_provenance(tmp_path: Path) -> None:
    path = tmp_path / "bad.pt"
    torch.save(
        {
            "format": CACHE_FORMAT,
            "level": 2,
            "vqvae_sha256": "0" * 64,
            "source_audio_sha256": "1" * 64,
            "codes": torch.tensor([1, 2]),
            "conditioning": torch.zeros(CONDITIONING_TOKENS, dtype=torch.long),
        },
        path,
    )
    with pytest.raises(ConfigError, match="provenance mismatch"):
        load_level2_cache(path)


def test_manifest_requires_cache_column_and_routes_first_valid_row(tmp_path: Path) -> None:
    missing_column = tmp_path / "wrong.csv"
    missing_column.write_text("audio_path\na.wav\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="no 'jukebox_cache' column"):
        JukeboxCodeDataset(missing_column)

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("jukebox_cache\n\"\"\ncaches/song.pt\n", encoding="utf-8")
    dataset = JukeboxCodeDataset(manifest)
    expected = (tmp_path / "caches/song.pt").resolve()
    assert dataset.cache_path(0) == expected
    with pytest.raises(ConfigError, match=r"cache file is missing: .*song\.pt"):
        dataset[0]


def test_asset_pins_include_official_size_md5_and_local_vq_sha256(tmp_path: Path) -> None:
    prior, vqvae = JUKEBOX_ASSETS
    assert (prior.size, prior.content_md5_b64, prior.sha256) == (
        1_958_829_975,
        "BobK0SHlnecyNTwzSCz5iA==",
        None,
    )
    assert (vqvae.size, vqvae.content_md5_b64, vqvae.sha256) == (
        7_726_329,
        "Ivi2+bUbHzvuaZDR/Mno+A==",
        "69745413a48e887f8a3fe91b972a6f7f434021a1ce911a99187b331eb48c059a",
    )
    report = assets.inspect_jukebox_assets(tmp_path)
    assert all(item["present"] is False and item["terms"] == WEIGHTS_TERMS for item in report.values())


def test_prior_content_md5_pin_round_trips_the_audited_hex() -> None:
    expected_hex = "0686cad121e59de732353c33482cf988"
    assert base64.b64decode(JUKEBOX_ASSETS[0].content_md5_b64).hex() == expected_hex
    assert base64.b64encode(bytes.fromhex(expected_hex)).decode("ascii") == "BobK0SHlnecyNTwzSCz5iA=="


def test_first_stream_records_sha_before_any_checkpoint_load(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    content = b"authenticated release bytes"
    spec = assets.JukeboxAsset(
        filename="prior_level_2.pth.tar",
        url="https://example.invalid/prior",
        size=len(content),
        content_md5_b64=base64.b64encode(hashlib.md5(content, usedforsecurity=False).digest()).decode(),
        role="test",
    )
    monkeypatch.setattr(assets, "JUKEBOX_ASSETS", (spec,))
    target = assets.provision_jukebox_asset(tmp_path, spec.filename, response_factory=lambda _request: io.BytesIO(content))
    provenance = json.loads((target.parent / assets.PROVENANCE_FILENAME).read_text(encoding="utf-8"))
    assert provenance["assets"][spec.filename]["sha256"] == hashlib.sha256(content).hexdigest()
    assert assets.verify_jukebox_assets(tmp_path, require_vqvae=False)[spec.filename] == target


def test_shared_checkpoint_facade_routes_jukebox_assets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tiny_assets = (
        assets.JukeboxAsset("prior_level_2.pth.tar", "https://example.invalid/prior", 5, "unused", "prior"),
        assets.JukeboxAsset("vqvae.pth.tar", "https://example.invalid/vqvae", 3, "unused", "vqvae"),
    )
    monkeypatch.setattr(assets, "JUKEBOX_ASSETS", tiny_assets)
    assert checkpoints.missing_checkpoints(tmp_path, "1b_lyrics", backend="jukebox") == [
        "1b_lyrics/prior_level_2.pth.tar",
        "1b_lyrics/vqvae.pth.tar",
        "1b_lyrics/PROVENANCE.json",
    ]

    root = tmp_path / "1b_lyrics"
    root.mkdir()
    (root / "prior_level_2.pth.tar").write_bytes(b"prior")
    (root / "vqvae.pth.tar").write_bytes(b"vqv")
    (root / "PROVENANCE.json").write_text("{}", encoding="utf-8")
    assert checkpoints.missing_checkpoints(tmp_path, "1b_lyrics", backend="jukebox") == []

    calls: list[tuple[Path, str]] = []

    def fake_provision(directory: Path, filename: str) -> Path:
        calls.append((directory, filename))
        return directory / "1b_lyrics" / filename

    monkeypatch.setattr(assets, "provision_jukebox_asset", fake_provision)
    downloaded = checkpoints.download_required_checkpoints(tmp_path, "1b_lyrics", backend="jukebox")
    assert set(downloaded) == {"prior_level_2.pth.tar", "vqvae.pth.tar"}
    assert calls == [(tmp_path, asset.filename) for asset in tiny_assets]


def test_jukebox_vendor_source_and_runtime_contract_are_pinned() -> None:
    from arrietty.vendor_assets import BUNDLED_VENDOR_DIRS, VENDOR_SOURCES
    from arrietty.vendor_contracts import VENDOR_CONTRACTS

    source = VENDOR_SOURCES["jukebox"]
    assert source.repository == "https://github.com/openai/jukebox.git"
    assert source.revision == SOURCE_REVISION
    assert BUNDLED_VENDOR_DIRS["jukebox"] == "Jukebox"
    contract = VENDOR_CONTRACTS["jukebox"]
    root = Path(__file__).parents[1] / "vendor" / "Jukebox"
    assert contract.required
    assert all((root / relative).is_file() for relative in contract.required_files)


def test_equal_size_checkpoint_substitution_is_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    trusted = b"trusted"
    spec = assets.JukeboxAsset(
        filename="prior_level_2.pth.tar",
        url="https://example.invalid/prior",
        size=len(trusted),
        content_md5_b64=base64.b64encode(hashlib.md5(trusted, usedforsecurity=False).digest()).decode(),
        role="test",
        sha256=hashlib.sha256(trusted).hexdigest(),
    )
    monkeypatch.setattr(assets, "JUKEBOX_ASSETS", (spec,))
    root = tmp_path / "1b_lyrics"
    root.mkdir(parents=True)
    (root / spec.filename).write_bytes(b"hostile")
    with pytest.raises(RuntimeError, match="integrity verification failed"):
        assets.verify_jukebox_assets(tmp_path, require_vqvae=False)


def test_native_prior_loss_and_coarse_preview_protocol() -> None:
    model = _TinyTopPrior()
    apply_jukebox_lora(model)
    codes = torch.tensor([[1, 2, 3]], dtype=torch.long)
    conditioning = torch.zeros((1, CONDITIONING_TOKENS), dtype=torch.long)
    loss, metrics = jukebox_prior_loss(model, codes, conditioning)
    loss.backward()
    assert loss.ndim == 0 and "bpd" in metrics
    assert model.prior.transformer._attn_mods[0].attn.c_proj.parametrizations.w[0].lora_B.grad is not None

    class _VQ:
        def decode(self, zs, start_level, end_level, bs_chunks):
            assert len(zs) == 1 and start_level == 2 and end_level == 3 and bs_chunks == 1
            return torch.tensor([[[-2.0, 0.25], [2.0, -0.25]]])

    preview = decode_coarse_preview(_VQ(), codes)
    assert preview.shape == (1, 2, 2)
    assert preview.min().item() == -1 and preview.max().item() == 1


def test_vendor_subset_excludes_bundled_apex_and_tensorboardx() -> None:
    root = Path(__file__).parents[1] / "vendor" / "Jukebox"
    assert (root / "LICENSE").is_file()
    assert (root / "UPSTREAM_NOTICE.md").is_file()
    assert (root / "jukebox" / "transformer" / "ops.py").is_file()
    assert not (root / "apex").exists()
    assert not (root / "tensorboardX").exists()


def test_runtime_contract_entrypoints_exist_and_pinned_vendor_constructs_real_models() -> None:
    assert callable(training.train_jukebox_lora)
    assert callable(training.generate_jukebox)
    for operation, (_kind, module_name, function_name) in backend.RUNTIME_CONTRACT.items():
        module = __import__(module_name, fromlist=[function_name])
        assert callable(getattr(module, function_name)), operation

    from arrietty.training.jukebox_runtime import import_jukebox

    root = Path(__file__).parents[1] / "vendor" / "Jukebox"
    make_models, hparams = import_jukebox(root)
    vq_hps = hparams.setup_hparams(
        "vqvae",
        {
            "sample_length": 32,
            "levels": 1,
            "downs_t": (1,),
            "strides_t": (2,),
            "hvqvae_multipliers": (1,),
            "emb_width": 4,
            "l_bins": 8,
            "width": 4,
            "depth": 1,
            "m_conv": 1.0,
            "dilation_growth_rate": 1,
            "dilation_cycle": None,
            "restore_vqvae": "",
            "train": False,
            "prior": True,
        },
    )
    vqvae = make_models.make_vqvae(vq_hps, device="cpu")
    prior_hps = hparams.setup_hparams(
        "prior_1b_lyrics",
        {
            "n_ctx": 4,
            "prior_width": 8,
            "prior_depth": 2,
            "heads": 1,
            "attn_order": 0,
            "blocks": None,
            "use_tokens": True,
            "n_tokens": 2,
            "n_vocab": 79,
            "labels": True,
            "labels_v3": True,
            "single_enc_dec": True,
            "level": 0,
            "restore_prior": "",
            "train": True,
            "prior": True,
            "c_res": 0,
            "min_duration": 0.0001,
        },
    )
    prior = make_models.make_prior(prior_hps, vqvae, device="cpu")
    assert vqvae.z_shapes == [(16,)]
    assert len(prior.prior.transformer._attn_mods) == 2
    # Jukebox's released attention uses m_attn=0.25, so packed QKV is
    # input-by-output [8, 3 * 2], not a PyTorch Linear-style [24, 8].
    assert prior.prior.transformer._attn_mods[0].attn.c_attn.w.shape == (8, 6)
    conditioning = torch.tensor([[100, 0, 8, 0, 0, 1, 2]], dtype=torch.long)
    loss, metrics = prior.z_forward(torch.tensor([[1, 2, 3, 4]]), [], conditioning)
    loss.backward()
    assert torch.isfinite(loss)
    assert set(metrics) == {"bpd", "prime_loss", "gen_loss"}


def test_vendored_checkpoint_loader_is_local_and_weights_only(tmp_path: Path) -> None:
    from arrietty.training.jukebox_runtime import import_jukebox

    root = Path(__file__).parents[1] / "vendor" / "Jukebox"
    make_models, _hparams = import_jukebox(root)
    path = tmp_path / "safe.pth.tar"
    torch.save({"model": {"weight": torch.ones(2)}}, path)
    assert torch.equal(make_models.load_checkpoint(str(path))["model"]["weight"], torch.ones(2))
    with pytest.raises(RuntimeError, match="Remote Jukebox checkpoint loading is disabled"):
        make_models.load_checkpoint("https://openaipublic.azureedge.net/jukebox/models/anything")


def test_vendored_gradient_checkpoint_accepts_frozen_base_parameters() -> None:
    from arrietty.training.jukebox_runtime import import_jukebox

    root = Path(__file__).parents[1] / "vendor" / "Jukebox"
    import_jukebox(root)
    from jukebox.utils.checkpoint import checkpoint

    frozen = nn.Parameter(torch.tensor(2.0), requires_grad=False)
    adapter = nn.Parameter(torch.tensor(3.0))
    value = torch.tensor(4.0)
    output = checkpoint(lambda item: item * frozen + item * adapter, (value,), (frozen, adapter), True)
    output.backward()
    assert frozen.grad is None
    assert adapter.grad is not None and adapter.grad.item() == 4.0


def test_backend_definitions_expose_only_the_supported_preview_mode(tmp_path: Path) -> None:
    definitions = backend.build_node_definitions(
        tmp_path,
        {
            "jukebox_checkpoints": str(tmp_path / "checkpoints"),
            "jukebox_vendor": str(tmp_path / "vendor"),
        },
    )
    assert set(definitions) == {
        "model_jukebox",
        "runtime_jukebox",
        "jukebox_cached_codes",
        "jukebox_preview",
        "trainer_jukebox",
    }
    assert backend.READINESS["support"] == "implemented"
    assert backend.READINESS["non_commercial"] is True
    assert "direct coarse 44.1 kHz VQ preview" in backend.READINESS["note"]
    assert "not provisioned" in backend.READINESS["note"]
    preview = definitions["jukebox_preview"]
    assert "both 5B upsamplers" in preview["description"]
    assert "is unsupported" in preview["description"]
    mode = next(field for field in definitions["jukebox_preview"]["fields"] if field["key"] == "generation_mode")
    assert mode["options"] == ["coarse_preview"]


def test_config_rejects_explicit_unsupported_hierarchical_generation() -> None:
    config = SimpleNamespace(
        trainer=SimpleNamespace(model_variant="1b_lyrics"),
        dataset=SimpleNamespace(manifest_csv=Path("manifest.csv")),
        lora=SimpleNamespace(rank=8, alpha=16, dropout=0.0),
        jukebox=SimpleNamespace(
            generation_mode="hierarchical_extended",
            preview_seconds=24.0,
            temperature=0.98,
            top_k=0,
            top_p=0.0,
        ),
    )
    with pytest.raises(ConfigError, match="unsupported because both 5B upsamplers are not provisioned"):
        validate_jukebox_config(config)


def test_backend_compile_payload_pins_rank8_fp32_and_coarse_preview(tmp_path: Path) -> None:
    payload = {"trainer": {}, "lora": {}}
    backend.extend_compile_payload(
        payload,
        model_node={"params": {"vendor_repo": tmp_path / "vendor"}},
        optional_inputs={
            "data": {"params": {"cache_column": "vq_cache"}},
            "sampler": {"params": {"preview_seconds": 18, "temperature": 0.9, "top_k": 64}},
        },
        output_dir=tmp_path / "output",
    )
    assert payload["trainer"]["precision"] == "fp32"
    assert payload["lora"] == backend.LORA_OVERRIDES
    assert payload["jukebox"] == {
        "cache_column": "vq_cache",
        "generation_mode": "coarse_preview",
        "preview_seconds": 18.0,
        "temperature": 0.9,
        "top_k": 64,
        "top_p": 0.0,
    }
