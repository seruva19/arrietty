"""Independent gate, mask and checkpoint-matrix tests for the folk-rnn port."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from arrietty.training.folkrnn import (
    FolkRNN, _batch, _encode_tunes, _load_adapter, _sha256, masked_tune_loss,
)


def arrays(size=3):
    rng = np.random.default_rng(41)
    result = [np.eye(137, dtype=np.float32)]
    for layer in range(3):
        width = 137 if layer == 0 else size
        for _ in range(4):
            result.extend([
                rng.normal(0, .03, (width, size)).astype("float32"),
                rng.normal(0, .03, (size, size)).astype("float32"),
                rng.normal(0, .1, size).astype("float32"),
            ])
        result.extend([np.zeros((1, size), dtype="float32")] * 2)
    result += [rng.normal(0, .03, (size, 137)).astype("float32"),
               rng.normal(0, .1, 137).astype("float32")]
    return result


def reference(values, ids):
    def logistic(x):
        return 1 / (1 + np.exp(-x))

    x = np.eye(137, dtype="float32")[ids]
    for layer in range(3):
        params = values[1 + 14 * layer:15 + 14 * layer]
        cell, hidden = params[12].copy()[0], params[13].copy()[0]
        sequence = []
        for token in x:
            gates = [token @ params[k] + hidden @ params[k + 1] + params[k + 2]
                     for k in (0, 3, 6, 9)]
            cell = logistic(gates[1]) * cell + logistic(gates[0]) * np.tanh(gates[2])
            hidden = logistic(gates[3]) * np.tanh(cell)
            sequence.append(hidden)
        x = np.asarray(sequence)
    return x @ values[43] + values[44]


def test_official_gate_order_and_dense_logits_match_independent_numpy():
    weights = arrays()
    model = FolkRNN(weights).eval()
    ids = np.array([1, 37, 136, 3])
    actual = model(torch.tensor(ids[None])).detach().numpy()[0]
    np.testing.assert_allclose(actual, reference(weights, ids), rtol=2e-5, atol=2e-6)


def test_lora_updates_recurrent_and_output_but_never_base():
    model = FolkRNN(arrays(), rank=2, alpha=4, dropout=0).eval()
    before = model.layers[0].gates[0].input.base.clone()
    ids = torch.tensor([[1, 3, 6], [1, 7, 0]])
    mask = torch.tensor([[1., 1.], [1., 0.]])
    loss = masked_tune_loss(model(ids[:, :-1], mask), ids, mask)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.layers[0].gates[0].input.b.grad.abs().sum() > 0
    assert model.layers[0].gates[0].hidden.b.grad.abs().sum() > 0
    assert model.output.b.grad.abs().sum() > 0
    assert torch.equal(before, model.layers[0].gates[0].input.base)
    assert "base" not in dict(model.named_parameters())


def test_loss_is_mean_of_per_tune_sums_not_per_token_mean():
    logits = torch.zeros(2, 2, 137)
    ids = torch.tensor([[1, 2, 3], [1, 2, 0]])
    mask = torch.tensor([[1., 1.], [1., 0.]])
    assert masked_tune_loss(logits, ids, mask).item() == pytest.approx(1.5 * np.log(137))


def test_fixed_vocabulary_and_upstream_whitespace(tmp_path):
    vocab = {"<s>": 0, "</s>": 1, "X:1": 2, "K:D": 3, "D": 4}
    corpus = tmp_path / "tunes.abc"
    corpus.write_text("X:1\nK:D\nD\n\nX:1 K:D\n", encoding="utf-8")
    tunes = _encode_tunes(corpus, vocab)
    assert tunes == [[0, 2, 3, 4, 1], [0, 2, 3, 1]]
    ids, mask = _batch(tunes, [1, 0], "cpu")
    assert ids.tolist() == [[0, 2, 3, 1, 0], [0, 2, 3, 4, 1]]
    assert mask.tolist() == [[1, 1, 1, 0], [1, 1, 1, 1]]
    corpus.write_text("X:1 K:D UNKNOWN", encoding="utf-8")
    with pytest.raises(ValueError, match="outside the base vocabulary"):
        _encode_tunes(corpus, vocab)


def test_adapter_roundtrip_and_base_binding(tmp_path):
    original = FolkRNN(arrays(), rank=2, alpha=4, dropout=.1).eval()
    with torch.no_grad():
        original.layers[0].gates[0].input.b.fill_(.01)
    file = tmp_path / "adapter.pt"
    torch.save(dict(original.named_parameters()), file)
    metadata = {"backend": "folk-rnn-v2", "base_sha256": "verified-base",
                "rank": 2, "alpha": 4, "dropout": .1}
    file.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
    restored = FolkRNN(arrays(), rank=2, alpha=4, dropout=.1).eval()
    _load_adapter(restored, tmp_path, "verified-base")
    tokens = torch.tensor([[1, 3]])
    torch.testing.assert_close(original(tokens), restored(tokens))
    with pytest.raises(ValueError, match="does not match the base"):
        _load_adapter(restored, tmp_path, "another-base")
    restored._lora_alpha = 8
    with pytest.raises(ValueError, match="alpha/dropout"):
        _load_adapter(restored, tmp_path, "verified-base")


def test_sha256_streams_file(tmp_path):
    payload = tmp_path / "corpus.txt"
    payload.write_bytes(b"folk-rnn\n")
    assert _sha256(payload) == "843542dc12dd6c7965ea674472dfd3a81f7716496c5487165c4e4911d1b4132f"
