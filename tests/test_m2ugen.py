"""Tests for the M2UGen backend.

Pinned here: the vendored files and their digests, the restated LLaMA pieces against their definitions (rotary pairs,
cached decoding, zero gates), the prompt / label layout of upstream's instruction datasets, the slow HF tokenizer's
treatment of `[AUD0]`..`[AUD7]` (using a small SentencePiece model trained in the test instead of the full checkpoint), the loss's
[AUD] positions, the MusicGen key renaming, config validation, and every downloaded file's pin.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "M2UGen"


def _notice_digests() -> dict[str, str]:
    rows = {}
    for line in (VENDOR / "UPSTREAM_NOTICE.md").read_text(encoding="utf-8").splitlines():
        parts = [p.strip().strip("`") for p in line.split("|")]
        if len(parts) >= 4 and len(parts[2]) == 64 and all(c in "0123456789abcdef" for c in parts[2]):
            rows[parts[1]] = parts[2]
    return rows


def test_every_vendored_file_is_listed_with_its_digest() -> None:
    listed = _notice_digests()
    present = {p.relative_to(VENDOR).as_posix() for p in VENDOR.rglob("*") if p.is_file() and p.name != "UPSTREAM_NOTICE.md"}
    assert present == set(listed), sorted(present ^ set(listed))[:5]
    for relative, sha in listed.items():
        assert hashlib.sha256((VENDOR / relative).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == sha, relative
    # upstream's LLaMA files carry a GPL-3 header and are not vendored
    assert not any(p.name in ("llama.py", "tokenizer.py") for p in VENDOR.rglob("*"))


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.m2ugen_assets import CHECKPOINT, CODE, MODEL_REPO, MUSICGEN_FILES, MUSICGEN_REPO, SPACE_REPO, TOKENIZER_PIN

    assert all(len(rev) == 40 for rev in (MODEL_REPO[1], SPACE_REPO[1], MUSICGEN_REPO[1], CODE[1]))
    for _, size, sha in (CHECKPOINT, TOKENIZER_PIN, *MUSICGEN_FILES):
        assert size > 100 and len(sha) == 64


def test_a_finished_provisioning_is_reused_and_a_wrong_digest_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    huggingface_hub = pytest.importorskip("huggingface_hub")
    from arrietty import m2ugen_assets as assets

    calls = []
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kw: calls.append(kw) or "")
    root = tmp_path / "checkpoints"
    target = assets.variant_dir(root, "m2ugen-musicgen-medium")
    for name in assets.FILES:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        (target / name).write_bytes(b"x")
    assert assets.missing_m2ugen_checkpoints(root, "m2ugen-musicgen-medium") == []
    assert assets.download_m2ugen_checkpoints(root, "m2ugen-musicgen-medium")["reused"] == "true"
    assert calls == []  # nothing is fetched again

    fake = tmp_path / "fake" / "config.json"
    fake.parent.mkdir(parents=True)
    fake.write_text("{}")

    def fetch(repo_id, revision, filename, repo_type, local_dir):
        return str(fake)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fetch)
    with pytest.raises(RuntimeError, match="pinned file"):
        assets._fetch(tmp_path / "staging", assets.MUSICGEN_REPO, ("config.json", 2, "0" * 64))


def test_musicgen_keys_are_renamed_for_parametrized_weight_norm() -> None:
    from arrietty.m2ugen_assets import musicgen_key

    assert musicgen_key("audio_encoder.decoder.layers.0.conv.weight_g") == "audio_encoder.decoder.layers.0.conv.parametrizations.weight.original0"
    assert musicgen_key("audio_encoder.encoder.layers.1.block.1.conv.weight_v").endswith("conv.parametrizations.weight.original1")
    assert musicgen_key("decoder.model.decoder.layers.0.self_attn.k_proj.weight") == "decoder.model.decoder.layers.0.self_attn.k_proj.weight"


def _rt():
    pytest.importorskip("torch")
    from arrietty.training import m2ugen_runtime as rt

    return rt


def test_rotary_pairs_match_the_complex_form() -> None:
    torch = pytest.importorskip("torch")
    rt = _rt()
    x = torch.randn(2, 5, 3, 8, dtype=torch.float64)
    cos, sin = rt.rotary_table(8, 16)
    freqs = torch.polar(torch.ones(16, 4), torch.outer(torch.arange(16).float(), 1.0 / (10000 ** (torch.arange(0, 8, 2).float() / 8))))
    reference = torch.view_as_real(torch.view_as_complex(x.float().reshape(2, 5, 3, 4, 2)) * freqs[:5].view(1, 5, 1, 4)).flatten(3)
    assert torch.allclose(rt.apply_rotary(x.float(), cos[:5], sin[:5]), reference, atol=1e-5)


def _tiny(rt, gate: float = 0.0):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    shape = rt.Shape(dim=24, layers=4, heads=3, ffn=40, rank=2, vocab=40, max_seq_len=32, query_layers=1)
    model = rt.M2UGen(shape).double().eval()
    for layer in model.llama.layers:
        torch.nn.init.normal_(layer.attention.lora_wq_l2.weight, std=0.1)
        layer.attention.gate.data.fill_(gate)
    return model


def test_cached_decoding_equals_the_full_forward() -> None:
    torch = pytest.importorskip("torch")
    rt = _rt()
    model = _tiny(rt, gate=0.3)
    tokens = torch.tensor([[1, 7, 8, 9, 30, 11, 12, 13]])
    full = model.hidden(tokens)
    cache = [(torch.zeros(1, 8, 3, 8, dtype=torch.float64), torch.zeros(1, 8, 3, 8, dtype=torch.float64)) for _ in range(4)]
    parts = [model.hidden(tokens[:, :5], cache, 0)] + [model.hidden(tokens[:, i:i + 1], cache, i) for i in range(5, 8)]
    assert torch.allclose(torch.cat(parts, 1), full, atol=1e-9)


def test_optimization_session_uses_native_checkpointing_for_direct_llama_calls() -> None:
    import copy

    torch = pytest.importorskip("torch")
    from arrietty.training.m2ugen import _llama_blocks
    from arrietty.training.model_optimization import optimize_loaded_model

    plain = _tiny(_rt(), gate=0.3).train()
    optimized = copy.deepcopy(plain)
    tokens = torch.tensor([[1, 7, 8, 9]])
    config = SimpleNamespace(trainer=SimpleNamespace(gradient_checkpointing=True, quantization_mode="none"))
    expected = plain.hidden(tokens).square().mean()
    expected.backward()
    with optimize_loaded_model(optimized, config, device=torch.device("cpu"), blocks=_llama_blocks(optimized)):
        assert optimized.gradient_checkpointing
        assert not any(getattr(block, "_arrietty_gc_installed", False) for block in optimized.llama.layers)
        actual = optimized.hidden(tokens).square().mean()
        actual.backward()
    assert torch.allclose(actual, expected, atol=1e-10)
    for (name, left), (_, right) in zip(plain.named_parameters(), optimized.named_parameters()):
        if left.grad is not None:
            assert right.grad is not None and torch.allclose(left.grad, right.grad, atol=1e-10), name


def test_optimization_session_preserves_cuda_gradients_and_cached_decoding() -> None:
    import copy

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA block swapping requires a CUDA device")
    from arrietty.training.m2ugen import _llama_blocks
    from arrietty.training.model_optimization import optimize_loaded_model

    plain = _tiny(_rt(), gate=0.3).float().cuda().train()
    swapped = copy.deepcopy(plain)
    tokens = torch.tensor([[1, 7, 8, 9]], device="cuda")
    trainer = SimpleNamespace(gradient_checkpointing=True, quantization_mode="none", block_swap_count=2,
                              block_swap_pin_memory=False)
    config = SimpleNamespace(trainer=trainer)
    plain.enable_gradient_checkpointing()
    plain_optimizer = torch.optim.SGD(plain.parameters(), lr=0.01)
    swapped_optimizer = torch.optim.SGD(swapped.parameters(), lr=0.01)
    expected = plain.hidden(tokens).square().mean()
    expected.backward()
    with optimize_loaded_model(swapped, config, device=torch.device("cuda"), blocks=_llama_blocks(swapped)):
        actual = swapped.hidden(tokens).square().mean()
        actual.backward()
        assert torch.allclose(actual, expected, atol=1e-6)
        for (name, left), (_, right) in zip(plain.named_parameters(), swapped.named_parameters()):
            if left.grad is not None:
                assert right.grad is not None and torch.allclose(left.grad.cpu(), right.grad.cpu(), atol=1e-6), name
        plain_optimizer.step()
        swapped_optimizer.step()
        plain.eval()
        swapped.eval()
        with torch.inference_mode():
            full = swapped.hidden(tokens)
            assert torch.allclose(full, plain.hidden(tokens), atol=1e-6)
            cache = [(torch.zeros(1, 4, 3, 8, device="cuda"), torch.zeros(1, 4, 3, 8, device="cuda"))
                     for _ in range(4)]
            parts = [swapped.hidden(tokens[:, :2], cache, 0), swapped.hidden(tokens[:, 2:3], cache, 2),
                     swapped.hidden(tokens[:, 3:4], cache, 3)]
            assert torch.allclose(torch.cat(parts, 1), full, atol=1e-6)
        saved = {name: value.detach().cpu().clone() for name, value in swapped.state_dict().items()}
    restored = _tiny(_rt(), gate=0.3).float().cuda().eval()
    restored.load_state_dict(saved)
    with optimize_loaded_model(restored, config, device=torch.device("cuda"), blocks=_llama_blocks(restored)):
        with torch.inference_mode():
            assert torch.allclose(restored.hidden(tokens), full, atol=1e-6)
        restored.train()
        resumed_loss = restored.hidden(tokens).square().mean()
        resumed_loss.backward()
        torch.optim.SGD(restored.parameters(), lr=0.01).step()


def test_zero_gates_make_music_features_irrelevant_and_open_gates_do_not() -> None:
    torch = pytest.importorskip("torch")
    rt = _rt()
    tokens = torch.tensor([[1, 5, 6, 7, 8]])
    music = torch.randn(1, 1, 24, dtype=torch.float64)
    closed = _tiny(rt, gate=0.0)
    assert torch.equal(closed.hidden(tokens, music=music), closed.hidden(tokens))
    opened = _tiny(rt, gate=0.5)
    assert not torch.allclose(opened.hidden(tokens, music=music), opened.hidden(tokens))
    # only the first group of prefix layers takes the music feature
    adapters = opened._adapters(1, torch.float64, music)
    assert adapters[0] is None and torch.allclose(adapters[1] - adapters[2] + opened.prefix_query.weight[1] - opened.prefix_query.weight[0], music)


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory):
    spm = pytest.importorskip("sentencepiece")
    rt = _rt()
    work = tmp_path_factory.mktemp("spm")
    text = work / "corpus.txt"
    text.write_text("\n".join(["Below is an instruction that describes a task.", "Write a response that appropriately completes the request.",
                               "### Instruction:", "### Response:", "Generate a calm piano piece.", "Here is a slow song with strings."] * 50), encoding="utf-8")
    spm.SentencePieceTrainer.train(input=str(text), model_prefix=str(work / "m"), vocab_size=80, model_type="bpe",
                                   hard_vocab_limit=False, bos_id=1, eos_id=2, unk_id=0, pad_id=-1,
                                   add_dummy_prefix=True, remove_extra_whitespaces=False, minloglevel=2)
    tokenizer = rt.Tokenizer.__new__(rt.Tokenizer)  # a small model stands in for LLaMA's 32,000 pieces
    tokenizer.sp = spm.SentencePieceProcessor(model_file=str(work / "m.model"))
    tokenizer.aud_ids = list(range(rt.BASE_VOCAB, rt.VOCAB))
    return tokenizer


def test_added_tokens_split_the_text_as_the_slow_tokenizer_does(tokenizer) -> None:
    rt = _rt()
    ids = tokenizer.encode("song [AUD0][AUD1] x[AUD7]")
    assert ids[0] == rt.BOS and ids.count(rt.BASE_VOCAB) == 1 and ids[-1] == rt.BASE_VOCAB + 7
    left = tokenizer.sp.encode("song ")
    assert ids[1:1 + len(left)] == left and ids[1 + len(left):3 + len(left)] == [32000, 32001]
    assert ids[3 + len(left):-1] == tokenizer.sp.encode(" x")
    assert tokenizer.decode([32000, 32001]) == "[AUD0] [AUD1]"
    assert tokenizer.decode(tokenizer.encode("Here is a song", bos=False) + [32000]).startswith("Here is a song [AUD0]")
    assert tokenizer.decode([rt.EOS]) == "</s>"


def test_example_layout_follows_the_instruction_datasets(tokenizer) -> None:
    rt = _rt()
    plain = rt.encode_example(tokenizer, "Describe the audio", "A piano.")
    prompt = tokenizer.encode(rt.format_prompt("Describe the audio"))
    assert plain["tokens"][:len(prompt)] == prompt and plain["labels"][:len(prompt)] == [0] * len(prompt)
    assert plain["labels"][len(prompt):] == plain["tokens"][len(prompt):] and rt.EOS not in plain["tokens"]
    music = rt.encode_example(tokenizer, "Generate a calm piano piece.", "Here is a slow song.", "calm piano")
    assert music["tokens"][-8:] == list(range(32000, 32008)) and music["caption"] == "calm piano"
    assert rt.format_prompt("x").endswith("### Instruction:\nx\n\n### Response:")
    with pytest.raises(ValueError, match="cut before"):
        rt.encode_example(tokenizer, "Generate a calm piano piece. " * 20, "Here is a slow song.", "calm", max_words=40)


def test_loss_reads_the_hidden_states_that_predict_the_aud_tokens() -> None:
    torch = pytest.importorskip("torch")
    rt = _rt()
    model = _tiny(rt)
    model.output_projector = rt.ProjectionLayer(24, 6, num_output_tokens=3)  # float32, as the release stores it
    captured = {}
    original = model.output_projector.forward

    def spy(x, input_embs):
        captured["x"], captured["e"] = x, input_embs
        return original(x, input_embs)

    model.output_projector.forward = spy
    # vocab 40 holds no id 32000, so the [AUD] ids are mapped onto the tiny vocabulary for the test
    rt_base = rt.BASE_VOCAB
    try:
        rt.BASE_VOCAB = 30
        tokens = torch.tensor([[1, 5, 6, 30, 31, 32, 33, 34, 35, 36, 37]])
        labels = torch.tensor([[0, 0, 6, 30, 31, 32, 33, 34, 35, 36, 37]])
        final = model.hidden(tokens)
        c_loss, mse = model.loss(tokens, labels, ["a caption"], targets=torch.zeros(1, 3, 6))
    finally:
        rt.BASE_VOCAB = rt_base
    # shifted labels hold [AUD0] at index 2, so the states at positions 2..9 (which predict tokens 3..10) are read
    assert torch.allclose(captured["x"].double(), final[0, 2:10].unsqueeze(0), atol=1e-6)
    assert torch.allclose(captured["e"].double(), model.llama.tok_embeddings(labels[0, 3:11]).unsqueeze(0), atol=1e-6)
    logits = model.logits(final)[:, :-1]
    expected = torch.nn.functional.cross_entropy(logits.reshape(-1, 40), labels[:, 1:].reshape(-1), ignore_index=0)
    assert torch.allclose(c_loss, expected) and float(mse) > 0


def test_top_p_keeps_the_smallest_set_reaching_p() -> None:
    torch = pytest.importorskip("torch")
    rt = _rt()
    probs = torch.tensor([0.05, 0.6, 0.3, 0.05])
    picks = {rt.sample_top_p(probs, 0.8, torch.Generator().manual_seed(s)) for s in range(200)}
    assert picks == {1, 2}


@pytest.mark.parametrize(("schedule", "rows", "epochs", "accumulation", "warmup", "expected"), [
    ("constant", 6, 1, 1, 2, [0.5, 1.0, 1.0, 1.0, 1.0, 1.0]),
    ("linear", 6, 1, 1, 2, [0.5, 1.0, 1.0, 0.75, 0.5, 0.25]),
    ("cosine", 6, 1, 1, 2, [0.5, 1.0, 1.0, 0.5 + math.sqrt(2) / 4, 0.5, 0.5 - math.sqrt(2) / 4]),
    ("cosine", 4, 2, 4, 0, [1.0, 0.5]),
    ("cosine", 4, 2, 4, 100, [0.01, 0.02]),
])
def test_trainer_applies_selected_learning_rate_trajectory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, schedule: str, rows: int, epochs: int,
    accumulation: int, warmup: int, expected: list[float],
) -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training import m2ugen as training

    class TinyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.llama = torch.nn.Linear(1, 1, bias=False)
            torch.nn.init.zeros_(self.llama.weight)
            self.music = None

        def loss(self, tokens, labels, captions, targets):
            return (self.llama.weight - 1).square().sum(), torch.zeros(())

    model = TinyModel()
    examples = [{"tokens": [1, 2], "labels": [0, 2], "caption": ""} for _ in range(rows)]
    monkeypatch.setattr(training, "_seed", lambda seed: None)
    monkeypatch.setattr(training, "_root", lambda config: tmp_path)
    monkeypatch.setattr(training, "read_rows", lambda config: examples)
    monkeypatch.setattr(training, "build_examples", lambda tokenizer, rows, max_words: rows)
    monkeypatch.setattr(training, "load_m2ugen", lambda root, device, dtype, music: (model, None))
    monkeypatch.setattr(training, "collate", lambda chosen, device: {"tokens": None, "labels": None, "captions": []})
    monkeypatch.setattr(training, "_save", lambda *args: None)

    def attach(model, config):
        model.llama.weight.requires_grad_(True)
        return model

    monkeypatch.setattr(training, "attach_lora", attach)
    rates = []
    original_step = torch.optim.AdamW.step

    def step(optimizer, *args, **kwargs):
        rates.append(optimizer.param_groups[0]["lr"])
        return original_step(optimizer, *args, **kwargs)

    monkeypatch.setattr(torch.optim.AdamW, "step", step)
    trainer = SimpleNamespace(device="cpu", precision="fp32", scheduler_type=schedule, epochs=epochs,
                              batch_size=1, gradient_accumulation=accumulation, learning_rate=1.0,
                              warmup_steps=warmup, weight_decay=0.0, max_grad_norm=1.0,
                              gradient_checkpointing=False, save_every=1)
    config = SimpleNamespace(trainer=trainer, m2ugen=SimpleNamespace(max_words=512), eval=SimpleNamespace(seed=0))
    updates = []
    training.train_m2ugen_lora(config, run_dir=tmp_path, log_event=lambda *args: None,
                              update_metrics=lambda step, total, values: updates.append((step, total)))
    assert rates == pytest.approx(expected)
    assert updates == [(step, len(expected)) for step in range(1, len(expected) + 1)]


def test_trainer_rejects_unsupported_scheduler_before_loading_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from arrietty.training import m2ugen as training

    monkeypatch.setattr(training, "load_m2ugen", lambda *args, **kwargs: pytest.fail("model load must not run"))
    config = SimpleNamespace(trainer=SimpleNamespace(scheduler_type="cosine_restarts"))
    with pytest.raises(ConfigError, match="Unsupported M2UGen scheduler"):
        training.train_m2ugen_lora(config, run_dir=tmp_path, log_event=lambda *args: None,
                                  update_metrics=lambda *args: None)


def _config(**section):
    from arrietty.config_m2ugen import M2UGenConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant="m2ugen-musicgen-medium"),
                           dataset=SimpleNamespace(manifest_csv=None), m2ugen=M2UGenConfig.from_dict(section))


def test_generation_merges_adapter_before_frozen_quantization(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    import torch

    from arrietty.training import m2ugen as training

    model = torch.nn.Module()
    model.llama = torch.nn.Linear(2, 2)
    merged = torch.nn.Linear(2, 2)
    events = []

    def merge_model(*_args):
        events.append("merge")
        return SimpleNamespace(merge_and_unload=lambda: merged)

    def quantize(target, *_args, **_kwargs):
        assert target.llama is merged
        assert all(not parameter.requires_grad for parameter in target.parameters())
        events.append("quantize")

    model.reply = lambda *_args, **_kwargs: {"music": True, "text": "music", "tokens": [1]}
    model.render = lambda *_args: (torch.zeros(16).numpy(), 8000)
    monkeypatch.setitem(sys.modules, "peft", SimpleNamespace(PeftModel=SimpleNamespace(from_pretrained=merge_model)))
    monkeypatch.setattr(training, "_adapter_dir", lambda path: path)
    monkeypatch.setattr(training, "_root", lambda _config: tmp_path)
    monkeypatch.setattr(training, "load_m2ugen", lambda *_args, **_kwargs: (model, object()))
    from arrietty.training import frozen_quantization
    monkeypatch.setattr(frozen_quantization, "quantize_frozen_linears", quantize)
    config = SimpleNamespace(
        trainer=SimpleNamespace(device="cpu", quantization_mode="convrot8"),
        eval=SimpleNamespace(adapter_path=tmp_path / "adapter", seed=1, audio_output=tmp_path / "out.wav"),
        m2ugen=SimpleNamespace(instruction="piano", max_gen_len=4, temperature=1.0, top_p=0.9,
                               audio_seconds=1, guidance_scale=3.0),
    )
    training.generate_m2ugen(config, run_dir=tmp_path, log_event=lambda *_args: None,
                             update_metrics=lambda *_args: None)
    assert events == ["merge", "quantize"]


def test_config_validation() -> None:
    from arrietty.config_m2ugen import validate_m2ugen_config

    validate_m2ugen_config(_config())
    with pytest.raises(ConfigError, match="needs m2ugen.instruction"):
        validate_m2ugen_config(_config(instruction=" "))
    with pytest.raises(ConfigError, match="audio_seconds"):
        validate_m2ugen_config(_config(audio_seconds=60))
    with pytest.raises(ConfigError, match="top_p"):
        validate_m2ugen_config(_config(top_p=0))
    train = _config()
    train.run_mode = "train"
    with pytest.raises(ConfigError, match="manifest_csv"):
        validate_m2ugen_config(train)


def test_manifest_rows_are_read_with_optional_captions(tmp_path: Path) -> None:
    from arrietty.config_m2ugen import M2UGenConfig
    from arrietty.training.m2ugen_data import read_rows

    manifest = tmp_path / "rows.csv"
    manifest.write_text("instruction,response,music_caption\nMake music,Here it is,soft piano\nWhat is a waltz?,A dance in 3/4,\n", encoding="utf-8")
    config = SimpleNamespace(dataset=SimpleNamespace(manifest_csv=manifest), m2ugen=M2UGenConfig())
    rows = read_rows(config)
    assert rows == [{"instruction": "Make music", "response": "Here it is", "caption": "soft piano"},
                    {"instruction": "What is a waltz?", "response": "A dance in 3/4", "caption": ""}]
    manifest.write_text("question,answer\nx,y\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="lacks instruction, response"):
        read_rows(config)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import m2ugen as backend

    assert backend.ADAPTER_TARGETS == "wq,wk,wv,wo,w1,w2,w3"
    assert backend_attribute("m2ugen", "READINESS") is backend.READINESS
    assert backend.READINESS["non_commercial"] is True and "precision" in backend.RUNTIME_FLAGS["unsupported"]
    # a run validates the vendor contract before training; nothing under vendor/M2UGen is imported, so none is required
    from arrietty.vendor_contracts import VENDOR_CONTRACTS

    assert "m2ugen" in VENDOR_CONTRACTS and not VENDOR_CONTRACTS["m2ugen"].required


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/m2ugen.py", "src/arrietty/configs/m2ugen.py", "src/arrietty/assets/m2ugen.py",
                 "src/arrietty/training/m2ugen.py", "src/arrietty/training/m2ugen_data.py", "src/arrietty/training/m2ugen_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
