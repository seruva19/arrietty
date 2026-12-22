"""Tests for the MuseCoco backend.

Pinned here: the vendored files and their digests, the dictionary as fairseq reads it, the attribute prefix and loss
layout restated from `CommandDataset`, the inference prefix restated from `convert_vector_to_token`, the linear attention's
matrix and recurrent forms against the kernel's definition, the positions after the prefix, the classifier-label grouping
of `stage2_pre.py`, config validation, and every downloaded file's pin. None of it needs the checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "MuseCoco"


def _notice_digests() -> dict[str, str]:
    rows = {}
    for line in (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8").splitlines():
        parts = [p.strip().strip("`") for p in line.split("|")]
        if len(parts) >= 4 and len(parts[2]) == 64 and "/" in parts[1] or (len(parts) >= 4 and parts[1] == "LICENSE"):
            rows[parts[1]] = parts[2]
    return rows


def test_every_vendored_file_is_listed_with_its_digest() -> None:
    listed = _notice_digests()
    present = {
        p.relative_to(VENDOR).as_posix()
        for p in VENDOR.rglob("*")
        if p.is_file() and p.name != "UPSTREAM_NOTICE.md" and "__pycache__" not in p.parts
    }
    assert present == set(listed), sorted(present ^ set(listed))[:5]
    for relative, sha in listed.items():
        data = (VENDOR / relative).read_bytes()
        if not relative.endswith(".pickle"):
            data = data.replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == sha, relative
    # fairseq-dependent training and generation scripts are reference copies only; the binary legacy models are not vendored
    assert not (VENDOR / "2-attribute2music_model" / "midiprocessor" / "legacy_tools").exists()


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.musecoco_assets import (
        A2M_CHECKPOINT, A2M_LOGICAL_IDENTITY, A2M_REPO, CODE,
        T2A_FILES, T2A_LOGICAL_IDENTITY, T2A_REPO, T2A_WEIGHTS,
    )

    assert len(A2M_REPO[1]) == len(T2A_REPO[1]) == len(CODE[1]) == 40
    for _, size, sha in (A2M_CHECKPOINT, T2A_WEIGHTS, *T2A_FILES):
        assert size > 100 and len(sha) == 64
    assert A2M_LOGICAL_IDENTITY["logical_sha256"] == "710edc5bd3d347828bb64da2ad38113a92464f835abff839e335edf04efdb628"
    assert T2A_LOGICAL_IDENTITY["logical_sha256"] == "153716c008c3095a418c3a759bdc2034f7a6158ff8815dcb6f5c64411467e696"
    for identity in (A2M_LOGICAL_IDENTITY, T2A_LOGICAL_IDENTITY):
        logical_sha = identity["logical_sha256"]
        assert len(logical_sha) == 64
        assert logical_sha == logical_sha.lower()
        assert set(logical_sha) <= set("0123456789abcdef")


def test_provisioning_checks_digests_and_removes_its_staging(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    huggingface_hub = pytest.importorskip("huggingface_hub")
    import argparse

    from arrietty import musecoco_assets as assets

    fakes = tmp_path / "fakes"
    fakes.mkdir()
    model = {"decoder.version": torch.tensor([3.0]), "decoder.layer_norm.weight": torch.ones(4)}
    torch.save({"args": argparse.Namespace(arch="linear_transformer_lm_1billion", dropout=0.1), "model": model}, str(fakes / "attribute2music.pt"))
    torch.save({"classifieratt.0.weight": torch.zeros(3, 2)}, str(fakes / "pytorch_model.bin"))
    (fakes / "config.json").write_text("{}")
    (fakes / "tokenizer.json").write_text("{}")
    pin = lambda name: (name, (fakes / name).stat().st_size, hashlib.sha256((fakes / name).read_bytes()).hexdigest())  # noqa: E731
    monkeypatch.setattr(assets, "A2M_CHECKPOINT", pin("attribute2music.pt"))
    monkeypatch.setattr(assets, "T2A_WEIGHTS", pin("pytorch_model.bin"))
    monkeypatch.setattr(assets, "T2A_FILES", (pin("config.json"), pin("tokenizer.json")))
    monkeypatch.setattr(assets, "A2M_PARAMETERS", 5)
    monkeypatch.setattr(assets, "A2M_TENSORS", 2)
    monkeypatch.setattr(assets, "A2M_LOGICAL_IDENTITY", {
        "logical_sha256": assets._logical_tensor_sha256(model), "tensors": 2, "parameters": 5,
    })
    t2a_fake = {"classifieratt.0.weight": torch.zeros(3, 2)}
    monkeypatch.setattr(assets, "T2A_LOGICAL_IDENTITY", {
        "logical_sha256": assets._logical_tensor_sha256(t2a_fake), "tensors": 1, "parameters": 6,
    })

    def fake_download(repo_id, revision, filename, local_dir):
        destination = Path(local_dir) / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((fakes / filename).read_bytes())
        return str(destination)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    root = tmp_path / "checkpoints"
    assets.download_musecoco_checkpoints(root, "musecoco-1billion")
    target = root / "musecoco-1billion"
    assert assets.missing_musecoco_checkpoints(root, "musecoco-1billion") == []
    assert not (target / assets.STAGING).exists()
    assert not any(p.suffix in (".pt", ".bin") for p in root.rglob("*"))
    assert json.loads((target / assets.A2M_ARGS_FILE).read_text())["arch"] == "linear_transformer_lm_1billion"

    # Replacing converted tensors and consistently rewriting every mutable
    # provenance identity must still fail against the wheel-bound raw identity.
    from safetensors import safe_open
    from safetensors.torch import load, save_file

    converted_path = target / assets.A2M_SAFETENSORS
    converted = load(converted_path.read_bytes())
    converted["decoder.layer_norm.weight"] = converted["decoder.layer_norm.weight"] + 1
    with safe_open(str(converted_path), framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
    save_file(converted, str(converted_path), metadata=metadata)
    forged = assets._safetensors_identity(converted_path)
    provenance = json.loads((target / "PROVENANCE.json").read_text())
    provenance["converted"][assets.A2M_SAFETENSORS] = {
        **forged, "source_logical_sha256": forged["logical_sha256"],
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance), encoding="utf-8")
    with pytest.raises(RuntimeError, match="pinned release"):
        assets.validate_musecoco_assets(root, "musecoco-1billion")

    # a file that does not match its pin is refused
    monkeypatch.setattr(assets, "T2A_WEIGHTS", ("pytorch_model.bin", 1, "0" * 64))
    with pytest.raises(RuntimeError, match="pinned file"):
        assets.download_musecoco_checkpoints(tmp_path / "again", "musecoco-1billion")


def _runtime():
    from arrietty.training import musecoco_runtime as rt

    return rt


def test_dictionary_is_fairseqs_layout() -> None:
    rt = _runtime()
    vocab = rt.dictionary(VENDOR)
    assert len(vocab) == rt.A2M.vocab == 1253
    assert vocab.symbols[:4] == ["<s>", "<pad>", "</s>", "<unk>"] and (rt.BOS, rt.PAD, rt.EOS, rt.UNK) == (0, 1, 2, 3)
    assert vocab.index("<sep>") == 984 and vocab.index("b-1") == 5 and vocab.index("no-such-token") == rt.UNK


def _vectors(rt):
    """Vectors as the units produce them: 28 instruments x (yes, no, NA), 22 genres likewise, one-hot otherwise."""
    na = lambda n: [0] * (n - 1) + [1]  # noqa: E731
    vectors = {"I1s2": [[1, 0, 0] if i in (0, 27) else [0, 0, 1] for i in range(28)], "I4": [0] * 28 + [1], "C1": na(5), "R1": na(3),
               "R3": [0, 0, 1, 0], "S2s1": na(18), "S4": [na(3) for _ in range(22)], "B1s1": [0, 1, 0, 0, 0], "TS1s1": [1] + [0] * 7,
               "K1": na(3), "T1s1": [0, 0, 1, 0], "P4": na(13), "ST1": na(15), "EM1": na(5), "TM1": [1, 0, 0, 0, 0, 0]}
    assert list(vectors) == list(rt.KEY_ORDER)
    return vectors


def test_training_example_layout_follows_command_dataset() -> None:
    rt = _runtime()
    vocab = rt.dictionary(VENDOR)
    command = rt.full_command(_vectors(rt))
    assert len(command) == 63 and command[0] == "I1s2_0_0" and command[1] == "I1s2_1_2" and "I4_28" in command
    music = ["s-9", "o-0", "t-33", "i-0", "p-60", "d-12", "v-20", "b-1"]
    ex = rt.example(vocab, command, music)
    assert ex["sep_pos"] == 64
    assert ex["source"][0] == rt.EOS and ex["source"][64] == vocab.index("<sep>") and ex["source"][65:] == vocab.encode(music)
    assert ex["target"][:64] == [rt.PAD] * 64 and ex["target"][64:] == vocab.encode(music) + [rt.EOS]
    assert len(ex["source"]) == len(ex["target"]) and rt.UNK not in ex["source"]


def test_training_command_draws_follow_step_masking() -> None:
    np = pytest.importorskip("numpy")
    rt = _runtime()
    vectors = _vectors(rt)
    rng = np.random.default_rng(0)
    seen_given = set()
    for _ in range(200):
        tokens = rt.training_command(vectors, rng)
        assert len(tokens) == 63
        instruments = [int(t.rsplit("_", 1)[1]) for t in tokens[:28]]
        assert all(instruments[i] in (0, 2) for i in (0, 27))  # a present instrument is given as yes or left NA
        assert all(instruments[i] in (1, 2) for i in range(1, 27))  # an absent one is given as no or left NA
        seen_given |= {t for t in tokens if t in ("TS1s1_0", "T1s1_2", "B1s1_1")}
    assert seen_given == {"TS1s1_0", "T1s1_2", "B1s1_1"}


def test_attributes_the_extractor_does_not_read_are_never_given() -> None:
    np = pytest.importorskip("numpy")
    rt = _runtime()
    vectors = {k: v for k, v in _vectors(rt).items() if k in rt.EXTRACTED}
    rng = np.random.default_rng(1)
    for tokens in [rt.full_command(vectors)] + [rt.training_command(vectors, rng) for _ in range(50)]:
        assert len(tokens) == 63 and {"I4_28", "C1_4", "ST1_14"} <= set(tokens)


def test_inference_prefix_follows_convert_vector_to_token() -> None:
    from arrietty.config_musecoco import MuseCocoConfig
    from arrietty.training.musecoco import apply_attributes, not_given_labels

    rt = _runtime()
    section = MuseCocoConfig.from_dict({"instruments": "piano, drum", "tempo": "fast", "time_signature": "3/4", "bars": "5-8"}, base_dir=ROOT)
    tokens = rt.inference_command(apply_attributes(not_given_labels(), section))
    assert len(tokens) == 63
    assert tokens[0] == "I1s2_0_0" and tokens[27] == "I1s2_27_0" and tokens[1] == "I1s2_1_2"
    assert {"I4_28", "C1_4", "ST1_14", "T1s1_2", "TS1s1_2", "B1s1_1", "K1_2", "R3_3"} <= set(tokens)
    assert set(tokens) <= set(rt.dictionary(VENDOR).symbols)


def test_classifier_labels_are_grouped_as_stage2_pre() -> None:
    torch = pytest.importorskip("torch")
    rt = _runtime()
    att_key = json.loads((VENDOR / rt.ATT_KEY_FILE).read_text())
    num_labels = json.loads((VENDOR / rt.NUM_LABELS_FILE).read_text())
    assert list(num_labels) == att_key and len(att_key) == 60
    logits = [torch.zeros(1, n) for n in num_labels.values()]
    for head, name in zip(logits, att_key):
        head[0, 0 if name == "I1s2_flute" else -1] = 1.0
    model = lambda ids, mask: logits  # noqa: E731
    tokenizer = SimpleNamespace(encode_batch=lambda texts: [SimpleNamespace(ids=[101, 102], attention_mask=[1, 1])])
    labels = rt.predict_labels(model, tokenizer, att_key, ["flute"], "cpu")[0]
    assert len(labels["I1s2"]) == 28 and len(labels["S4"]) == 22 and labels["I1s2"][22] == [1, 0, 0]
    tokens = rt.inference_command(labels)
    assert tokens[22] == "I1s2_22_0" and tokens[0] == "I1s2_0_2"


def test_linear_attention_forms_equal_the_kernel_definition() -> None:
    torch = pytest.importorskip("torch")
    rt = _runtime()
    gen = torch.Generator().manual_seed(0)
    q, k, v = (torch.rand(2, 7, 3, 4, generator=gen, dtype=torch.float64) + 0.1 for _ in range(3))
    reference = torch.zeros_like(v)
    for i in range(7):  # causal_dot_product and the normaliser, written out
        num = sum((q[:, i] * k[:, j]).sum(-1, keepdim=True) * v[:, j] for j in range(i + 1))
        den = (q[:, i] * k[:, : i + 1].sum(1)).sum(-1, keepdim=True) + 1e-6
        reference[:, i] = num / den
    assert torch.allclose(rt.causal_linear_attention(q, k, v), reference, atol=1e-10)


def _tiny_model(rt):
    torch = pytest.importorskip("torch")
    cfg = SimpleNamespace(vocab=40, dim=24, heads=3, head_dim=5, layers=2, ffn=32, dropout=0.0, eps=1e-6)
    torch.manual_seed(0)
    return rt.build_attribute_to_music(cfg).double().eval()


def test_recurrent_generation_form_equals_the_full_forward() -> None:
    torch = pytest.importorskip("torch")
    rt = _runtime()
    model = _tiny_model(rt)
    tokens = torch.tensor([[2, 7, 8, 9, 30, 11, 12, 13, 14, 15]])
    full = model(tokens, [4])
    state = model.new_state(1, "cpu")
    parts = [model.step(tokens[:, :6], 0, 4, state)] + [model.step(tokens[:, i:i + 1], i, 4, state) for i in range(6, 10)]
    assert torch.allclose(torch.cat(parts, 1).double(), full, atol=1e-8)


def test_positions_start_after_the_prefix_and_skip_padding() -> None:
    torch = pytest.importorskip("torch")
    rt = _runtime()
    tokens = torch.tensor([[2, 5, 6, 7, 8, 9], [2, 5, 6, 7, rt.PAD, rt.PAD]])
    positions = rt.prefix_positions(tokens, [2, 3], 8)
    table = rt.sinusoidal_table(10, 8)
    assert torch.equal(positions[0, :2], torch.zeros(2, 8)) and torch.allclose(positions[0, 2], table[2]) and torch.allclose(positions[0, 5], table[5])
    assert torch.equal(positions[1, 3:], torch.stack([table[2], torch.zeros(8), torch.zeros(8)]))
    # fairseq's formula: sin for the first half, cos for the second, the padding row zero
    assert math.isclose(float(table[3, 0]), math.sin(3.0), abs_tol=1e-6) and math.isclose(float(table[3, 4]), math.cos(3.0), abs_tol=1e-6)
    assert torch.equal(table[rt.PAD], torch.zeros(8))


def test_padding_does_not_change_a_rows_logits() -> None:
    torch = pytest.importorskip("torch")
    rt = _runtime()
    model = _tiny_model(rt)
    short = torch.tensor([[2, 7, 8, 30, 11, 12]])
    padded = torch.tensor([[2, 7, 8, 30, 11, 12, rt.PAD, rt.PAD], [2, 7, 8, 30, 11, 12, 13, 14]])
    assert torch.allclose(model(short, [3])[0], model(padded, [3, 3])[0, :6], atol=1e-10)


def _config(**section):
    from arrietty.config_musecoco import MuseCocoConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant="musecoco-1billion"),
                           dataset=SimpleNamespace(manifest_csv=None), musecoco=MuseCocoConfig.from_dict(section, base_dir=ROOT))


def test_config_validation() -> None:
    from arrietty.config_musecoco import validate_musecoco_config

    validate_musecoco_config(_config(prompt="a calm piano piece"))
    validate_musecoco_config(_config(instruments=["Piano", "sound effects"]))
    with pytest.raises(ConfigError, match="needs musecoco.prompt"):
        validate_musecoco_config(_config())
    with pytest.raises(ConfigError, match="unknown names"):
        validate_musecoco_config(_config(instruments="banjo"))
    with pytest.raises(ConfigError, match="time_signature"):
        validate_musecoco_config(_config(prompt="x", time_signature="5/4"))
    with pytest.raises(ConfigError, match="min_length"):
        validate_musecoco_config(_config(prompt="x", min_length=900, max_length=600))


def test_vendored_packages_import_without_leaving_names_behind() -> None:
    pytest.importorskip("miditoolkit")
    pytest.importorskip("msgpack")
    pytest.importorskip("absl")
    pytest.importorskip("music21")
    rt = _runtime()
    upstream = rt.load_vendor(VENDOR)
    assert not any(rt._is_package_module(name) for name in sys.modules)
    # the 12 attributes `extract_data.py` reads (artist, genre and emotion are None when not supplied)
    values = {"I1s2": (0, 27), "R1": None, "R3": 2, "S2s1": None, "S4": None, "B1s1": (6, 1), "TS1s1": (3, 4), "K1": "minor",
              "T1s1": (70.0, 0), "P4": 2, "EM1": None, "TM1": (14.0, 0)}
    assert set(values) == set(rt.EXTRACTED)
    vectors = rt.attribute_vectors(upstream, values)
    assert set(vectors) == set(rt.EXTRACTED)
    assert vectors["I1s2"][0] == [1, 0, 0] and vectors["TS1s1"][2] == 1 and vectors["T1s1"][0] == 1 and vectors["K1"][1] == 1
    assert rt.full_command(vectors)[28:30] == ["I4_28", "C1_4"] and rt.full_command(vectors)[-3] == "ST1_14"
    assert not any(rt._is_package_module(name) for name in sys.modules)
    import miditoolkit

    assert not hasattr(miditoolkit, "containers") or miditoolkit.__version__.startswith("0.")


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import musecoco as backend

    assert backend.ADAPTER_TARGETS == "q_proj,k_proj,v_proj,out_proj"
    assert backend_attribute("musecoco", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/musecoco.py", "src/arrietty/configs/musecoco.py", "src/arrietty/assets/musecoco.py",
                 "src/arrietty/training/musecoco.py", "src/arrietty/training/musecoco_data.py", "src/arrietty/training/musecoco_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
