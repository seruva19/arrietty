from __future__ import annotations

import importlib.util
import pickle
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _module(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


funmusic = _module(
    "funmusic_safe_checkpoint",
    "vendor/FunMusic/inspiremusic/utils/safe_checkpoint.py",
)
diffrhythm2 = _module(
    "diffrhythm2_safe_checkpoint",
    "vendor/DiffRhythm2/bigvgan/safe_checkpoint.py",
)


class _ReducerPayload:
    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return (Path.write_text, (self.marker, "executed"))


@pytest.fixture
def torch_module():
    return pytest.importorskip("torch")


@pytest.mark.parametrize(
    "loader",
    [funmusic.load_state_dict_checkpoint, funmusic.load_vqvae_checkpoint,
     diffrhythm2.load_generator_checkpoint],
)
def test_active_vendor_loaders_reject_pickle_reducers(tmp_path, torch_module, loader):
    marker = tmp_path / "reducer-ran"
    checkpoint = tmp_path / "malicious.pt"
    torch_module.save(_ReducerPayload(marker), checkpoint)

    with pytest.raises(pickle.UnpicklingError):
        loader(checkpoint)

    assert not marker.exists()


def test_funmusic_loaders_accept_published_tensor_schemas(tmp_path, torch_module):
    state_path = tmp_path / "state.pt"
    torch_module.save({"layer.weight": torch_module.ones(1)}, state_path)
    state = funmusic.load_state_dict_checkpoint(state_path)
    assert set(state) == {"layer.weight"}

    vqvae_path = tmp_path / "vqvae.pt"
    torch_module.save(
        {
            "generator": {"weight": torch_module.ones(1)},
            "quantizer": {"weight": torch_module.zeros(1)},
            "encoder": {"weight": torch_module.full((1,), 2.0)},
        },
        vqvae_path,
    )
    checkpoint = funmusic.load_vqvae_checkpoint(vqvae_path, with_encoder=True)
    assert set(checkpoint) == {"generator", "quantizer", "encoder"}


def test_diffrhythm2_loader_accepts_generator_tensor_schema(tmp_path, torch_module):
    checkpoint_path = tmp_path / "decoder.bin"
    torch_module.save({"generator": {"weight": torch_module.ones(1)}}, checkpoint_path)
    checkpoint = diffrhythm2.load_generator_checkpoint(checkpoint_path)
    assert set(checkpoint) == {"generator"}
    assert set(checkpoint["generator"]) == {"weight"}


def test_active_vendor_loaders_enforce_top_level_schemas(tmp_path, torch_module):
    vqvae_path = tmp_path / "vqvae-missing-encoder.pt"
    torch_module.save(
        {
            "generator": {"weight": torch_module.ones(1)},
            "quantizer": {"weight": torch_module.ones(1)},
        },
        vqvae_path,
    )
    with pytest.raises(ValueError, match="encoder"):
        funmusic.load_vqvae_checkpoint(vqvae_path, with_encoder=True)

    decoder_path = tmp_path / "decoder-extra-metadata.pt"
    torch_module.save(
        {"generator": {"weight": torch_module.ones(1)}, "step": 1},
        decoder_path,
    )
    with pytest.raises(ValueError, match="only generator"):
        diffrhythm2.load_generator_checkpoint(decoder_path)


@pytest.mark.parametrize(
    ("loader", "payload"),
    [
        (funmusic.load_state_dict_checkpoint, {"weight": "not a tensor"}),
        (funmusic.load_vqvae_checkpoint, {"generator": {"weight": 1}, "quantizer": {"weight": 2}}),
        (diffrhythm2.load_generator_checkpoint, {"generator": {"weight": 1}}),
    ],
)
def test_active_vendor_loaders_reject_non_tensor_state(tmp_path, torch_module, loader, payload):
    checkpoint_path = tmp_path / "invalid.pt"
    torch_module.save(payload, checkpoint_path)
    with pytest.raises(ValueError, match="tensor"):
        loader(checkpoint_path)
