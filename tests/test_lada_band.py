from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError


def test_release_assets_are_immutable_and_gated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from arrietty import lada_band_assets as assets

    assert assets.REVISION == "6d444caee85385677b0652ecb0b2b8220436dd37"
    assert assets.CHECKPOINT_SIZE == 20_695_860_213
    assert assets.CHECKPOINT_SHA256 == "050ee4e4c67fd7e06947f475d21af3a13e183344ce790e06a79076a148ef82c5"
    assert len(assets.AUXILIARY_ASSET_PINS) == 7
    assert all(size > 300_000_000 and len(digest) == 64 for size, digest in assets.AUXILIARY_ASSET_PINS.values())

    import huggingface_hub

    def denied(**_kwargs):
        raise PermissionError("403 gated")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", denied)
    with pytest.raises(RuntimeError, match="Accept the non-commercial terms"):
        assets.download_lada_band_checkpoints(tmp_path, "lada-band-1b")


def _config(tmp_path: Path, run_mode: str = "generate", **section):
    from arrietty.config_lada_band import LadaBandConfig

    return SimpleNamespace(run_mode=run_mode, trainer=SimpleNamespace(model_variant="lada-band-1b"),
                           dataset=SimpleNamespace(manifest_csv=None),
                           eval=SimpleNamespace(style_prompt="", lyrics=""),
                           lada_band=LadaBandConfig.from_dict(section, base_dir=tmp_path))


def test_config_requires_one_vocal_source_and_explicit_token_export(tmp_path: Path) -> None:
    from arrietty.config_lada_band import validate_lada_band_config

    with pytest.raises(ConfigError, match="requires exactly one"):
        validate_lada_band_config(_config(tmp_path))
    tokens = tmp_path / "vocal.npy"
    tokens.write_bytes(b"placeholder")
    validate_lada_band_config(_config(tmp_path, vocal_tokens_path=str(tokens), output_mode="tokens"))
    with pytest.raises(ConfigError, match="codec_component_root"):
        validate_lada_band_config(_config(tmp_path, vocal_tokens_path=str(tokens)))
    with pytest.raises(ConfigError, match="sampling_steps"):
        validate_lada_band_config(_config(tmp_path, vocal_tokens_path=str(tokens), sampling_steps=0))


def test_cached_pairs_keep_two_prefix_slots_and_training_order(tmp_path: Path) -> None:
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from arrietty.config_lada_band import LadaBandConfig
    from arrietty.training.lada_band_data import collate, prepare_row, read_rows

    np.save(tmp_path / "voc.npy", np.array([1, 2, 3], dtype=np.int64))
    np.save(tmp_path / "acc.npy", np.array([4, 5, 6], dtype=np.int64))
    np.save(tmp_path / "text.npy", np.ones(768, dtype=np.float32))
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "vocal_tokens_path,accompaniment_tokens_path,text_embedding_path,reference_embedding_path\n"
        "voc.npy,acc.npy,text.npy,\n", encoding="utf-8",
    )
    config = SimpleNamespace(dataset=SimpleNamespace(manifest_csv=manifest), lada_band=LadaBandConfig())
    item = prepare_row(read_rows(config)[0])
    assert item["prefix"].shape == (2, 768)
    assert torch.all(item["prefix"][0] == 1) and torch.all(item["prefix"][1] == 0)
    batch = collate([item], "cpu")
    assert batch["prefix"].shape == (1, 2, 768) and batch["prefix_mask"].tolist() == [[True, True]]


def test_raw_audio_rows_fail_for_missing_real_stems(tmp_path: Path) -> None:
    from arrietty.config_lada_band import LadaBandConfig
    from arrietty.training.lada_band_data import read_rows

    manifest = tmp_path / "manifest.csv"
    manifest.write_text("vocal_path,accompaniment_path\nv.wav,a.wav\n", encoding="utf-8")
    config = SimpleNamespace(dataset=SimpleNamespace(manifest_csv=manifest), lada_band=LadaBandConfig())
    with pytest.raises(ConfigError, match="two real, aligned"):
        read_rows(config)


def _prepared_manifest_config(tmp_path: Path, rows: list[str], duration: float):
    from arrietty.config_lada_band import LadaBandConfig

    (tmp_path / "voc.npy").write_bytes(b"tokens")
    (tmp_path / "acc.npy").write_bytes(b"tokens")
    manifest = tmp_path / "prepared.csv"
    manifest.write_text(
        "vocal_tokens_path,accompaniment_tokens_path,preprocess_preset,crop_start_samples,"
        "processed_samples,processed_duration_seconds\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    section = LadaBandConfig()
    section.duration_seconds = duration
    return SimpleNamespace(dataset=SimpleNamespace(manifest_csv=manifest), lada_band=section)


@pytest.mark.parametrize(("preset", "duration", "samples"), [
    ("s1", 102.4, 4_915_200),
    ("s2", 163.84, 7_864_320),
])
def test_prepared_manifest_accepts_matching_fixed_preset(
    tmp_path: Path, preset: str, duration: float, samples: int,
) -> None:
    from arrietty.training.lada_band_data import read_rows

    config = _prepared_manifest_config(
        tmp_path, [f"voc.npy,acc.npy,{preset},12,{samples},{duration}"], duration,
    )
    assert len(read_rows(config)) == 1


def test_prepared_manifest_rejects_training_duration_conflict_before_loading_tokens(tmp_path: Path) -> None:
    from arrietty.training.lada_band_data import read_rows

    config = _prepared_manifest_config(
        tmp_path, ["voc.npy,acc.npy,s1,0,4915200,102.4"], 30.0,
    )
    with pytest.raises(ConfigError, match=r"row 1.*requires lada_band\.duration_seconds=102\.4"):
        read_rows(config)


@pytest.mark.parametrize(("row", "message"), [
    ("voc.npy,acc.npy,s1,0,1,102.4", "processed_samples=4915200"),
    ("voc.npy,acc.npy,s1,-1,4915200,102.4", "crop_start_samples must be non-negative"),
    ("voc.npy,acc.npy,s1,0,4915200,12.0", "processed_duration_seconds=102.4"),
    ("voc.npy,acc.npy,s1,0,,102.4", "requires processed_samples metadata"),
])
def test_prepared_manifest_rejects_inconsistent_row_metadata(
    tmp_path: Path, row: str, message: str,
) -> None:
    from arrietty.training.lada_band_data import read_rows

    with pytest.raises(ConfigError, match=message):
        read_rows(_prepared_manifest_config(tmp_path, [row], 102.4))


def test_prepared_manifest_rejects_mixed_explicit_presets(tmp_path: Path) -> None:
    from arrietty.training.lada_band_data import read_rows

    rows = [
        "voc.npy,acc.npy,s1,0,4915200,102.4",
        "voc.npy,acc.npy,none,0,4915200,102.4",
    ]
    with pytest.raises(ConfigError, match="mixes preprocess_preset values none, s1"):
        read_rows(_prepared_manifest_config(tmp_path, rows, 102.4))


def test_prepared_manifest_rejects_mixed_fixed_and_legacy_rows(tmp_path: Path) -> None:
    from arrietty.training.lada_band_data import read_rows

    rows = ["voc.npy,acc.npy,s1,0,4915200,102.4", "voc.npy,acc.npy,,,,"]
    with pytest.raises(ConfigError, match="mixes preprocess_preset values legacy, s1"):
        read_rows(_prepared_manifest_config(tmp_path, rows, 102.4))


def test_prepared_manifest_rejects_false_token_length(tmp_path: Path) -> None:
    import numpy as np

    from arrietty.training.lada_band_data import prepare_row, read_rows

    config = _prepared_manifest_config(
        tmp_path, ["voc.npy,acc.npy,s1,0,4915200,102.4"], 102.4,
    )
    np.save(tmp_path / "voc.npy", np.zeros(26, dtype=np.int64))
    np.save(tmp_path / "acc.npy", np.zeros(26, dtype=np.int64))
    with pytest.raises(ConfigError, match="requires 2561 MuCodec tokens, got 26"):
        prepare_row(read_rows(config)[0])


@pytest.mark.parametrize("values", [[1.25, 2.0], [[1, 2]]])
def test_cached_tokens_reject_float_or_nonflat_arrays(tmp_path: Path, values: list) -> None:
    import numpy as np

    from arrietty.training.lada_band_data import load_token_ids

    path = tmp_path / "tokens.npy"
    np.save(path, np.asarray(values))
    with pytest.raises(ConfigError, match="non-empty 1-D integer"):
        load_token_ids(path, where="test vocal")


def test_legacy_and_none_manifests_do_not_enforce_prepared_duration(tmp_path: Path) -> None:
    from arrietty.config_lada_band import LadaBandConfig
    from arrietty.training.lada_band_data import read_rows

    (tmp_path / "voc.npy").write_bytes(b"tokens")
    (tmp_path / "acc.npy").write_bytes(b"tokens")
    manifest = tmp_path / "legacy.csv"
    manifest.write_text(
        "vocal_tokens_path,accompaniment_tokens_path,preprocess_preset\n"
        "voc.npy,acc.npy,\n"
        "voc.npy,acc.npy,none\n",
        encoding="utf-8",
    )
    config = SimpleNamespace(dataset=SimpleNamespace(manifest_csv=manifest), lada_band=LadaBandConfig())
    assert len(read_rows(config)) == 2


def test_predictor_and_low_vram_lora_parameter_contracts() -> None:
    from arrietty.training.lada_band_runtime import EXPECTED_PARAMETERS, LORA_PARAMETERS, predictor_parameter_count

    assert predictor_parameter_count() == EXPECTED_PARAMETERS == 1_041_837_057
    per_layer = 4 * (2048 + 2048) + 4 * (2048 + 512) + 4 * (2048 + 2048)
    assert 4 * per_layer == LORA_PARAMETERS == 172_032


def test_checkpoint_state_filters_frozen_auxiliaries() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.lada_band_runtime import _state_dict

    state = _state_dict({"state_dict": {
        "model.lm.norm.weight": torch.ones(2),
        "model.model.voc_embed.weight": torch.ones(2),
        "model.clamp3.encoder.weight": torch.ones(2),
        "codec_model.decoder.weight": torch.ones(2),
    }})
    assert set(state) == {"lm.norm.weight", "voc_embed.weight"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"format": "other"}, "format"),
        ({"variant": "other"}, "targets"),
        ({"rank": 8}, "rank-4"),
        ({"peft": {"r": 4, "target_modules": "q_proj"}}, "target modules"),
    ],
)
def test_adapter_metadata_is_bound_to_the_low_vram_contract(change: dict, message: str) -> None:
    from arrietty.training.lada_band_runtime import (
        ADAPTER_FORMAT,
        LORA_PATTERN,
        _validate_adapter_metadata,
    )

    payload = {
        "format": ADAPTER_FORMAT,
        "variant": "lada-band-1b",
        "rank": 4,
        "peft": {"r": 4, "target_modules": LORA_PATTERN},
    }
    assert _validate_adapter_metadata(payload, "lada-band-1b") == payload["peft"]
    payload.update(change)
    with pytest.raises(ConfigError, match=message):
        _validate_adapter_metadata(payload, "lada-band-1b")


def test_adapter_state_and_load_result_must_be_complete() -> None:
    from arrietty.training.lada_band_runtime import _validate_adapter_load_result, _validate_adapter_state

    _validate_adapter_state({"lora": object(), "rtd_head.weight": object()}, {"lora"}, {"rtd_head.weight"})
    with pytest.raises(ConfigError, match="missing"):
        _validate_adapter_state({"rtd_head.weight": object()}, {"lora"}, {"rtd_head.weight"})
    with pytest.raises(ConfigError, match="unexpected"):
        _validate_adapter_state(
            {"lora": object(), "rtd_head.weight": object(), "foreign": object()},
            {"lora"}, {"rtd_head.weight"},
        )
    _validate_adapter_load_result(SimpleNamespace(missing_keys=["lm.norm.weight"], unexpected_keys=[]))
    with pytest.raises(ConfigError, match="load mismatch"):
        _validate_adapter_load_result(SimpleNamespace(missing_keys=["lm.x.lora_A.default.weight"], unexpected_keys=[]))
    with pytest.raises(ConfigError, match="load mismatch"):
        _validate_adapter_load_result(SimpleNamespace(missing_keys=[], unexpected_keys=["foreign"]))


def test_masked_ce_plus_weighted_rtd_formula() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.lada_band_runtime import masked_ce_rtd_loss

    logits = torch.tensor([[[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]])
    targets = torch.tensor([[0, 1, 0]])
    supervised = torch.tensor([[True, False, True]])
    rtd_logits = torch.tensor([[0.0, 2.0, -2.0]])
    rtd_labels = torch.tensor([[0.0, 1.0, 0.0]])
    valid = torch.tensor([[True, True, False]])
    total, ce, rtd = masked_ce_rtd_loss(logits, targets, supervised, rtd_logits, rtd_labels, valid)
    expected_ce = torch.nn.functional.cross_entropy(logits[supervised], targets[supervised])
    expected_rtd = torch.nn.functional.binary_cross_entropy_with_logits(rtd_logits[valid], rtd_labels[valid])
    torch.testing.assert_close(ce, expected_ce)
    torch.testing.assert_close(rtd, expected_rtd)
    torch.testing.assert_close(total, expected_ce + 0.2 * expected_rtd)


def test_predictor_attention_is_bidirectional() -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    transformers.utils.import_utils._sklearn_available = False
    from arrietty.training.lada_band_runtime import build_predictor

    torch.manual_seed(0)
    model = build_predictor(hidden_size=32, intermediate_size=64, num_layers=2, num_heads=4,
                            num_key_value_heads=2, enforce_contract=False).eval()
    vocal = torch.tensor([[1, 2, 3, 4]])
    first = torch.tensor([[5, 6, 7, 8]])
    second = first.clone(); second[0, -1] = 9
    valid = torch.ones_like(vocal, dtype=torch.bool)
    prefix = torch.zeros(1, 2, 768); prefix_mask = torch.ones(1, 2, dtype=torch.bool)
    with torch.no_grad():
        a = model(vocal, first, valid, prefix, prefix_mask)
        b = model(vocal, second, valid, prefix, prefix_mask)
    assert not torch.allclose(a[:, 2], b[:, 2])


def test_sampler_can_revise_a_previously_retained_token() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.lada_band_runtime import sample_accompaniment

    class Model:
        calls = 0

        def __call__(self, vocal, current, valid, prefixes, prefix_mask):
            self.calls += 1
            token = self.calls
            logits = torch.full((1, current.shape[1], 16_384), -20.0)
            logits[..., token] = 20.0
            return logits

    output = sample_accompaniment(Model(), torch.zeros(1, 4, dtype=torch.long), torch.ones(1, 4, dtype=torch.bool),
                                  None, None, steps=2, top_k=1, top_p=1.0, mask_temperature=0.0,
                                  generator=torch.Generator().manual_seed(1))
    assert output.tolist() == [[2, 2, 2, 2]]


def test_sampler_selects_retained_positions_globally(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from arrietty.config_lada_band import ACC_MASK, ACC_PAD
    from arrietty.training.lada_band_runtime import sample_accompaniment

    seen = []

    class Model:
        def __call__(self, vocal, current, valid, prefixes, prefix_mask):
            seen.append(current.clone())
            logits = torch.full((*current.shape, 16_384), -20.0)
            logits[..., 1] = torch.tensor([[8.0, 7.0], [6.0, 5.0]])
            logits[..., 2] = 0.0
            return logits

    def argmax_sample(probabilities, _samples, generator=None):
        del generator
        return probabilities.argmax(dim=-1, keepdim=True)

    monkeypatch.setattr(torch, "multinomial", argmax_sample)
    valid = torch.tensor([[True, True], [True, False]])
    sample_accompaniment(Model(), torch.zeros((2, 2), dtype=torch.long), valid, None, None,
                         steps=3, top_k=2, top_p=1.0, mask_temperature=0.0)
    assert seen[1].tolist() == [[ACC_MASK, ACC_MASK], [ACC_MASK, ACC_PAD]]
    assert seen[2].tolist() == [[1, ACC_MASK], [ACC_MASK, ACC_PAD]]


def test_sampling_filters_top_p_before_top_k() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.lada_band_runtime import filter_logits

    logits = torch.log(torch.tensor([[0.4, 0.3, 0.2, 0.1]]))
    filtered = filter_logits(logits, top_k=2, top_p=0.5)
    assert torch.isfinite(filtered).tolist() == [[True, True, False, False]]


def test_remask_scores_use_raw_confidence_and_cosine_temperature() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.lada_band_runtime import _remask_scores

    confidence = torch.tensor([0.8, 0.2])
    expected_generator = torch.Generator().manual_seed(19)
    uniform = torch.rand(confidence.shape, generator=expected_generator).clamp_min_(1e-20)
    mask_ratio = torch.cos(torch.tensor(0.25 * torch.pi / 2))
    expected = confidence + (10.5 * mask_ratio) * (-torch.log(-torch.log(uniform)))
    actual = _remask_scores(
        confidence, progress=0.25, mask_temperature=10.5,
        generator=torch.Generator().manual_seed(19),
    )
    torch.testing.assert_close(actual, expected)


def test_remask_schedule_uses_floor_and_always_progresses() -> None:
    from arrietty.training.lada_band_runtime import remask_count

    assert remask_count(0.76, 10, 10) == 7
    assert remask_count(1.0, 10, 10) == 9
    assert remask_count(0.0, 10, 5) == 1
    assert remask_count(0.5, 10, 1) == 0


def test_duration_window_is_25_hz_plus_endpoint() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.lada_band_data import window_item

    item = {"vocal_ids": torch.arange(1000), "accompaniment_ids": torch.arange(1000), "prefix": torch.zeros(2, 768)}
    window = window_item(item, 3.0, __import__("random").Random(0))
    assert window["vocal_ids"].numel() == 76
    assert torch.equal(window["vocal_ids"], window["accompaniment_ids"])


def test_condition_dropout_is_per_slot_and_has_exact_endpoints() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.lada_band import apply_condition_dropout

    prefix = torch.ones(4, 2, 768)
    generator = torch.Generator().manual_seed(0)
    assert torch.equal(apply_condition_dropout(prefix, 0.0, generator), prefix)
    assert not apply_condition_dropout(prefix, 0.5, generator).all()
    assert not apply_condition_dropout(prefix, 1.0, generator).any()


def test_graph_contract_and_readiness(tmp_path: Path) -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.backend_readiness import BACKEND_RELEASE_READINESS
    from arrietty.config import RunConfig
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph
    from arrietty.model_backends import lada_band as backend

    graph = _template_graph(tmp_path, "lada_band")
    data_node = next(node for node in graph["nodes"] if node["id"] == "data")
    assert data_node["params"]["objective_preset"] == "legacy"
    data_node["params"]["objective_preset"] = "official"
    next(node for node in graph["nodes"] if node["id"] == "sampling")["params"]["output_mode"] = "tokens"
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.trainer.backend == "lada_band" and config.trainer.model_variant == "lada-band-1b"
    assert config.lora.rank == 4 and config.lora.alpha == 8 and config.lada_band.sampling_steps == 60
    assert config.lada_band.objective_preset == "official"
    assert RunConfig.from_dict(config.to_dict(), base_dir=tmp_path).lada_band.objective_preset == "official"
    assert backend.READINESS["support"] == "implemented"
    assert backend.READINESS["gated"] is True
    assert BACKEND_RELEASE_READINESS["lada_band"]["gated"] is True
    assert "legacy low-VRAM LoRA" in backend.READINESS["note"]
    assert "separate MoA adapter" in backend.READINESS["note"]
    assert "exact last-four-layer" not in backend.READINESS["note"]
    assert backend_attribute("lada_band", "READINESS") is backend.READINESS


def test_documented_generation_inputs_and_codec_requirements() -> None:
    guide = Path("docs/backends/lada_band/README.md").read_text(encoding="utf-8")

    assert "checkpoint is gated" in guide
    assert "`lada_band.codec_component_root`" in guide
    assert "Token output does not require the decoder" in guide
    assert "`vocal_tokens_path`" in guide and "`accompaniment_tokens_path`" in guide
    assert "precomputed CLaMP3 embedding" in guide


def test_no_unlicensed_source_is_vendored() -> None:
    from arrietty.vendor_contracts import VENDOR_CONTRACTS

    assert not VENDOR_CONTRACTS["lada_band"].required
    assert not Path("vendor/LaDA-Band").exists()
    assert json.loads(json.dumps({"source": "clean-room"})) == {"source": "clean-room"}
