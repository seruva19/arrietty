"""The LaDA caller translates its generic PyTorch device at the codec boundary."""

from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize(
    ("trainer_device", "codec_device"),
    [("cuda", "cuda:0"), ("cpu", "cpu"), ("cuda:3", "cuda:3")],
)
def test_codec_call_uses_concrete_device_without_rewriting_explicit_choice(
    monkeypatch, tmp_path: Path, trainer_device: str, codec_device: str,
) -> None:
    from arrietty.training import lada_band_audio as audio

    calls = []
    monkeypatch.setattr(audio, "require_lada_codec", lambda _section: None)

    def fake_run_codec_component(root, operation, request, **kwargs):
        calls.append((root, operation, request, kwargs))
        return {"ok": True}

    monkeypatch.setattr(audio, "run_codec_component", fake_run_codec_component)
    component_root = tmp_path / "component"
    run_dir = tmp_path / "codec-run"
    config = SimpleNamespace(
        lada_band=SimpleNamespace(codec_component_root=component_root),
        trainer=SimpleNamespace(device=trainer_device),
    )

    result = audio.codec_call(config, "encode-vocal", {"input": str(tmp_path / "vocal.wav")}, run_dir)

    assert result == {"ok": True}
    assert len(calls) == 1
    root, operation, request, kwargs = calls[0]
    assert root == component_root
    assert operation == "encode-vocal"
    assert request == {"input": str(tmp_path / "vocal.wav"), "device": codec_device}
    assert kwargs["run_dir"] == run_dir.resolve()
