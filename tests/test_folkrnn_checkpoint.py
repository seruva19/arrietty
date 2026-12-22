from pathlib import Path

import numpy as np
import pytest

from arrietty.training.folkrnn_checkpoint import SHA256, _decode, load_folkrnn_checkpoint


ROOT = Path(__file__).resolve().parents[1]
ASSET = ROOT / "checkpoints/folkrnn/folk-rnn-v2.pkl"


def test_official_checkpoint():
    if not ASSET.is_file():
        pytest.skip("Official folk-rnn checkpoint is not installed")
    data = load_folkrnn_checkpoint(ASSET)
    assert data["sha256"] == SHA256
    assert len(data["token2idx"]) == 137
    assert len(data["param_values"]) == 45
    assert data["param_values"][0].shape == (137, 137)
    assert data["param_values"][-1].shape == (137,)
    assert all(a.dtype == np.float32 and np.isfinite(a).all() for a in data["param_values"])
    assert len(data["losses_train"]) > 100


def test_rejects_mutated_checkpoint_before_decode(tmp_path):
    if not ASSET.is_file():
        pytest.skip("Official folk-rnn checkpoint is not installed")
    payload = bytearray(ASSET.read_bytes())
    payload[1200] ^= 1
    path = tmp_path / "modified.pkl"
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="SHA-256"):
        load_folkrnn_checkpoint(path)


@pytest.mark.parametrize("payload", [
    b"\x80\x02cos\nsystem\n.\x00",  # GLOBAL can never resolve arbitrary imports
    b"\x80\x02cos\nsystem\nU\x04echo\x85R.",
    b"\x80\x02\x8a\x01\x01.",  # LONG opcode outside observed set
    b"\x80\x02N.\x00",  # trailing bytes
])
def test_rejects_untrusted_pickle_opcodes(payload):
    with pytest.raises(ValueError):
        _decode(payload)


def test_nonexecuting_synthetic_protocol_two_subset():
    assert _decode(b"\x80\x02}q\x00(U\x01xK\x07u.") == {"x": 7}
