"""Boundary regressions; mocked codec/predictor calls are not neural evidence."""

from types import SimpleNamespace

import pytest

from arrietty.config_base import ConfigError
from arrietty.config_lada_band import LadaBandConfig, validate_lada_band_config


def config(section, mode="generate"):
    return SimpleNamespace(lada_band=section, run_mode=mode,
                           trainer=SimpleNamespace(model_variant="lada-band-1b", device="cpu", sample_every_n_epochs=1, backend="lada_band"),
                           dataset=SimpleNamespace(manifest_csv=None),
                           eval=SimpleNamespace(style_prompt="", lyrics="", audio_output=None, prompt_id="", adapter_path=None))


def test_ambiguous_generation_input_fails(tmp_path):
    path = tmp_path / "vocal.npy"
    path.touch()
    cfg = config(LadaBandConfig(vocal_path=path, vocal_tokens_path=path, output_mode="tokens"))
    with pytest.raises(ConfigError, match="exactly one"):
        validate_lada_band_config(cfg)


def test_requested_text_never_becomes_implicit_zero_prefix(tmp_path):
    path = tmp_path / "vocal.npy"
    path.touch()
    cfg = config(LadaBandConfig(vocal_tokens_path=path, output_mode="tokens"))
    cfg.eval.style_prompt = "piano and brushes"
    with pytest.raises(ConfigError, match="actual precomputed"):
        validate_lada_band_config(cfg)


def test_all_raw_pairs_preflight_before_first_codec_child(tmp_path, monkeypatch):
    from arrietty.training import lada_band_audio as audio

    calls = []
    monkeypatch.setattr(audio, "require_lada_codec", lambda section: None)
    monkeypatch.setattr(audio, "codec_call", lambda *args: calls.append("codec"))

    def preflight(path, _cancel):
        calls.append(path.name)
        if path.name == "bad.wav":
            raise ConfigError("bad second pair")
        return {"samples_48000": 48000}

    monkeypatch.setattr(audio, "audio_preflight", preflight)
    rows = [{"where": str(index), "vocal_tokens_path": None, "accompaniment_tokens_path": None,
             "vocal_path": tmp_path / vocal, "accompaniment_path": tmp_path / "acc.wav"}
            for index, vocal in enumerate(("good.wav", "bad.wav"))]
    with pytest.raises(ConfigError, match="second pair"):
        audio.prepare_training_rows(config(LadaBandConfig()), rows, run_dir=tmp_path)
    assert calls == ["good.wav", "acc.wav", "bad.wav"]


def test_pure_token_training_never_needs_component(tmp_path, monkeypatch):
    from arrietty.training import lada_band_audio as audio

    def forbidden(*args):
        pytest.fail("pure token preparation called codec")

    monkeypatch.setattr(audio, "require_lada_codec", forbidden)
    rows = [{"vocal_tokens_path": tmp_path / "voc.npy", "accompaniment_tokens_path": tmp_path / "acc.npy"}]
    assert audio.prepare_training_rows(config(LadaBandConfig()), rows, run_dir=tmp_path) is rows


@pytest.mark.parametrize("decode_fails", [False, True])
def test_generation_orders_codec_predictor_decoder_and_only_publishes_success(tmp_path, monkeypatch, decode_fails):
    np = pytest.importorskip("numpy")
    torch = pytest.importorskip("torch")
    from arrietty.training import lada_band as native
    from arrietty import config_lada_band

    events, calls = [], []
    source = tmp_path / "vocal.wav"
    source.write_bytes(b"source fixture")
    cfg = config(LadaBandConfig(vocal_path=source, duration_seconds=1.0))
    cfg.eval.audio_output = tmp_path / "published.wav"
    monkeypatch.setattr(config_lada_band, "require_lada_codec", lambda section: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(native, "audio_preflight", lambda *args: {"sha256": native.file_hash(source)})

    def codec(_cfg, operation, fields, directory, cancel):
        calls.append(operation)
        directory.mkdir(parents=True)
        if operation == "encode-vocal":
            output = directory / "vocal.npy"
            np.save(output, np.arange(26, dtype=np.int64))
            return {"result": {"outputs": {"output": str(output)}, "source_samples": 48000}}
        assert fields["source_samples"] == 48000 and fields["seed"] == cfg.lada_band.decoder_seed
        if decode_fails:
            raise RuntimeError("decode failed")
        output = directory / "accompaniment.wav"
        output.write_bytes(b"mock decoded WAV bytes")
        return {"result": {"outputs": {"output": str(output)}}}

    def predictor(*args):
        calls.append("predictor")
        return np.arange(26, dtype=np.int64)

    monkeypatch.setattr(native, "codec_call", codec)
    monkeypatch.setattr(native, "_generate_tokens", predictor)
    kwargs = dict(run_dir=tmp_path / "run", log_event=lambda *args: events.append(args), update_metrics=lambda *args: None)
    if decode_fails:
        with pytest.raises(RuntimeError, match="decode failed"):
            native.generate_lada_band(cfg, **kwargs)
        assert not cfg.eval.audio_output.exists() and not events
    else:
        native.generate_lada_band(cfg, **kwargs)
        assert cfg.eval.audio_output.read_bytes() == b"mock decoded WAV bytes"
        assert events[0][3]["sample_rate"] == 48000 and events[0][3]["tokens_path"].endswith("accompaniment.npy")
    assert calls == ["encode-vocal", "predictor", "decode-tokens"]


def test_cancellation_stops_before_codec_call(tmp_path, monkeypatch):
    from arrietty.training import lada_band_audio as audio

    def forbidden(*args):
        pytest.fail("cancelled operation reached component status")

    monkeypatch.setattr(audio, "require_lada_codec", forbidden)
    with pytest.raises(InterruptedError, match="cancelled"):
        audio.codec_call(config(LadaBandConfig()), "encode-vocal", {}, tmp_path, lambda: True)


def test_token_mode_does_not_require_audio_artifact():
    from arrietty.training.runtime import _expects_audio_artifact

    cfg = config(LadaBandConfig(output_mode="tokens"))
    assert not _expects_audio_artifact(cfg)
    cfg.lada_band.output_mode = "audio"
    assert _expects_audio_artifact(cfg)


def test_post_train_preview_uses_real_first_pair_and_saved_adapter_without_fabricated_prompt(tmp_path):
    from arrietty.config import RunConfig
    from arrietty.training.post_train_sample import build_post_train_sample_config

    vocal, acc = tmp_path / "vocal.npy", tmp_path / "acc.npy"
    vocal.touch()
    acc.touch()
    manifest = tmp_path / "pairs.csv"
    manifest.write_text("vocal_tokens_path,accompaniment_tokens_path\nvocal.npy,acc.npy\n", encoding="utf-8")
    cfg = RunConfig.from_dict({"project_name": "preview", "output_dir": str(tmp_path / "runs"),
                               "trainer": {"backend": "lada_band", "model_variant": "lada-band-1b",
                                           "checkpoints_dir": str(tmp_path / "checkpoints")},
                               "dataset": {"manifest_csv": str(manifest)},
                               "lada_band": {"output_mode": "tokens"}}, base_dir=tmp_path, validate=False)
    adapter = tmp_path / "run" / "final_adapter"
    adapter.mkdir(parents=True)
    sample = build_post_train_sample_config(cfg, tmp_path / "run", tmp_path / "run" / "samples")
    assert sample.eval.adapter_path == adapter and sample.lada_band.vocal_tokens_path == vocal
    assert sample.lada_band.vocal_path is None and sample.lada_band.output_mode == "tokens"
    assert sample.eval.style_prompt == sample.eval.lyrics == ""
    assert "first training manifest row" in sample.eval.prompt_id
    assert cfg.lada_band.vocal_tokens_path is None
