"""SongComposer rotary initialization, tokenizer, padding-mask, and duration-token tests."""

from __future__ import annotations

import ast
import importlib.util
import math
import shutil
from pathlib import Path

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_ANSWER = (
    "<bop> Total 2 lines. The first line:对,<A3>,<143>,<81>|不,<A3> <C4>,<143><119>,<79>|起,<B3>,<171>,<185>\n"
    " The second line:你,<D4>,<159>,<81>|知,<G4>,<140>,<81>\n<eop>"
)


def test_duration_bins_follow_upstreams_log_scale() -> None:
    from arrietty.training.songcomposer_tuples import BINS, ZERO_TOKEN, bin_to_seconds, seconds_to_bin

    assert seconds_to_bin(0.0) == ZERO_TOKEN == 79
    assert bin_to_seconds(ZERO_TOKEN) == 0.0
    assert seconds_to_bin(6.0) == BINS - 1 and seconds_to_bin(100.0) == BINS - 1
    assert seconds_to_bin(-0.3) == 0
    # The scale is uniform in log(x + 1), so a round trip lands within half a bin there - which is
    # coarse for short notes (0.1 s comes back as 0.098 s), exactly as upstream quantises it.
    half_bin = (math.log(7) - math.log(0.7)) / (BINS - 1) / 2
    for seconds in (0.1, 0.5, 1.0, 2.5):
        restored = bin_to_seconds(seconds_to_bin(seconds))
        assert abs(math.log(restored + 1) - math.log(seconds + 1)) <= half_bin + 1e-3, (seconds, restored)


def test_upstreams_example_answer_parses_into_notes() -> None:
    from arrietty.training.songcomposer_tuples import parse_melody

    notes = parse_melody(UPSTREAM_ANSWER)
    assert [n.lyric for n in notes] == ["对", "不", "-", "起", "你", "知"]
    assert [n.pitch for n in notes] == ["A3", "A3", "C4", "B3", "D4", "G4"]
    # the extra note of a syllable carries no rest; the last note of it carries the syllable's rest
    assert notes[1].rest == 0.0 and notes[2].rest == pytest.approx(0.0)
    assert all(n.duration > 0 for n in notes)


def test_a_tuple_cut_by_the_token_limit_is_refused_or_dropped() -> None:
    from arrietty.training.songcomposer_generate import complete_melody_text
    from arrietty.training.songcomposer_tuples import parse_melody

    truncated = "<bop> Total 1 lines. The first line:对,<A3>,<143>,<81>|不,<A3> <C4>,<143>"
    with pytest.raises(ValueError):
        parse_melody(truncated)
    assert len(parse_melody(complete_melody_text(truncated))) == 1


def test_the_conversation_is_upstreams_training_text() -> None:
    from arrietty.training.songcomposer_data import conversation, generation_prompt, prompt

    assert conversation("Q", "A") == "<bos>[UNUSED_TOKEN_146]user\nQ[UNUSED_TOKEN_145]\n[UNUSED_TOKEN_146]assistant\nA[UNUSED_TOKEN_145]\n"
    assert conversation("Q", "A").startswith(prompt("Q"))
    assert generation_prompt("Q", "songcomposer-sft") == prompt("Q")
    assert generation_prompt("<bop> seed", "songcomposer-pretrain") == "[UNUSED_TOKEN_146]user\n<bop> seed"


def test_pretrain_combined_seed_requires_genuine_generated_notes() -> None:
    from arrietty.training.songcomposer_generate import pretrain_continuation_notes

    seed = "<bop> Total 2 lines. The first line:Moon,<C4>,<137>,<79>|light,<E4>,<137>,<79>\n"
    continuation = " The second line:Waves,<G4>,<143>,<81>|glow,<E4>,<143>,<79>\n<eop>"
    combined, generated = pretrain_continuation_notes(seed, continuation)
    assert generated == 2
    assert [note.lyric for note in combined[-generated:]] == ["Waves", "glow"]
    with pytest.raises(ConfigError, match="added no musical notes"):
        pretrain_continuation_notes(seed, "<eop>")


def test_pretrain_generation_rejects_natural_language_question() -> None:
    from arrietty.config import load_run_config
    from arrietty.config_songcomposer import validate_songcomposer_config

    config = load_run_config(ROOT / "configs" / "songcomposer" / "variant-songcomposer-pretrain.yaml", validate=False)
    config.run_mode = "generate"
    config.songcomposer.question = "Compose a calm melody about moonlight."
    with pytest.raises(ConfigError, match="open <bop>"):
        validate_songcomposer_config(config)


def test_padding_is_masked_by_position_because_pad_is_the_end_token() -> None:
    pytest.importorskip("torch")
    from arrietty.training.songcomposer_data import IGNORE, collate

    eos = 2
    inputs, labels, attention = collate([[1, 7, eos], [1, 7]], pad_id=eos)
    assert labels.tolist() == [[1, 7, eos], [1, 7, IGNORE]]  # the genuine </s> keeps its label
    assert attention.tolist() == [[1, 1, 1], [1, 1, 0]]


def test_model_code_that_differs_from_the_reviewed_copy_is_refused(tmp_path: Path) -> None:
    from arrietty.training.songcomposer_runtime import MODEL_CODE_SHA256, verify_model_code

    for name in MODEL_CODE_SHA256["songcomposer-sft"]:
        (tmp_path / name).write_text("# not the reviewed file\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="refusing to import"):
        verify_model_code(tmp_path, "songcomposer-sft")


@pytest.mark.parametrize(
    ("variant", "modeling_relative"),
    [("songcomposer-sft", "sft/modeling_internlm2.py"),
     ("songcomposer-pretrain", "pretrain/modeling_internlm2.py")],
)
def test_asset_publisher_replaces_remote_code_with_reviewed_installed_modules(
    tmp_path: Path, variant: str, modeling_relative: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arrietty import songcomposer_assets as assets
    from arrietty.training.songcomposer_runtime import MODEL_CODE_SHA256, verify_model_code

    bundled = ROOT / "vendor" / "SongComposer"
    monkeypatch.setattr(assets, "bundled_vendor_source", lambda backend: bundled)
    for name in MODEL_CODE_SHA256[variant]:
        (tmp_path / name).write_text("# unreviewed remote module\n", encoding="utf-8")

    published = assets.publish_reviewed_model_code(tmp_path, variant)

    assert published == MODEL_CODE_SHA256[variant]
    verify_model_code(tmp_path, variant)
    assert (tmp_path / "modeling_internlm2.py").read_bytes() == (bundled / modeling_relative).read_bytes()
    assert not list(tmp_path.glob(".*.partial"))


def test_missing_checkpoints_reports_unreviewed_code_even_when_every_file_exists(tmp_path: Path) -> None:
    from arrietty.songcomposer_assets import SHARDS, SMALL_FILES, missing_songcomposer_checkpoints

    target = tmp_path / "songcomposer-sft"
    target.mkdir()
    for name in [*SMALL_FILES, *SHARDS["songcomposer-sft"], "tokenizer.model.orig", "PROVENANCE.json"]:
        (target / name).write_text("present but not verified", encoding="utf-8")

    missing = missing_songcomposer_checkpoints(tmp_path, "songcomposer-sft")

    assert "build_mlp.py" in missing
    assert "PROVENANCE.json" in missing


def test_asset_publisher_removes_its_partial_file_when_copy_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arrietty import songcomposer_assets as assets

    monkeypatch.setattr(assets, "bundled_vendor_source", lambda backend: ROOT / "vendor" / "SongComposer")

    def fail_copy(source, destination, length):
        destination.write(source.read(8))
        raise OSError("injected copy failure")

    monkeypatch.setattr(assets.shutil, "copyfileobj", fail_copy)

    with pytest.raises(OSError, match="injected copy failure"):
        assets.publish_reviewed_model_code(tmp_path, "songcomposer-sft")
    assert not list(tmp_path.iterdir())


def test_asset_publisher_preserves_a_foreign_staging_collision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace
    from arrietty import songcomposer_assets as assets

    nonce = "1" * 32
    collision = tmp_path / f".configuration_internlm.py.{nonce}.partial"
    collision.write_text("foreign", encoding="utf-8")
    monkeypatch.setattr(assets, "bundled_vendor_source", lambda backend: ROOT / "vendor" / "SongComposer")
    monkeypatch.setattr(assets.uuid, "uuid4", lambda: SimpleNamespace(hex=nonce))

    with pytest.raises(FileExistsError):
        assets.publish_reviewed_model_code(tmp_path, "songcomposer-sft")
    assert collision.read_text(encoding="utf-8") == "foreign"


def test_asset_publisher_refuses_a_changed_installed_reviewed_module(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from arrietty import songcomposer_assets as assets

    bundled = tmp_path / "bundle"
    shutil.copytree(ROOT / "vendor" / "SongComposer", bundled)
    (bundled / "build_mlp.py").write_text("# changed after review\n", encoding="utf-8")
    target = tmp_path / "target"
    target.mkdir()
    monkeypatch.setattr(assets, "bundled_vendor_source", lambda backend: bundled)

    with pytest.raises(RuntimeError, match="identity mismatch"):
        assets.publish_reviewed_model_code(target, "songcomposer-sft")
    assert not list(target.iterdir())


def test_reviewed_symbolic_modules_have_no_unused_vision_dependency_imports() -> None:
    forbidden = {"PIL", "torchvision"}
    for relative in ("build_mlp.py", "sft/modeling_internlm2.py", "pretrain/modeling_internlm2.py"):
        tree = ast.parse((ROOT / "vendor" / "SongComposer" / relative).read_text(encoding="utf-8"))
        imported = {alias.name.split(".", 1)[0] for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        imported.update(node.module.split(".", 1)[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module)
        assert not (forbidden & imported), (relative, imported)
        assert not any(
            isinstance(node, ast.ImportFrom) and node.module == "transformers"
            and any(alias.name.startswith("CLIPVision") for alias in node.names)
            for node in ast.walk(tree)
        )


def test_reviewed_plora_and_identity_map_keep_symbolic_forward_contract() -> None:
    torch = pytest.importorskip("torch")
    path = ROOT / "vendor" / "SongComposer" / "build_mlp.py"
    spec = importlib.util.spec_from_file_location("reviewed_songcomposer_build_mlp", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    values = torch.randn(2, 4)
    for _ in range(8):
        layer = module.PLoRA(4, 3, lora_r=2, lora_dropout=0.0)
        assert torch.isfinite(layer.weight).all()
        assert layer.bias is not None and torch.isfinite(layer.bias).all()
        assert torch.isfinite(layer.Plora_A.weight).all()
        assert torch.count_nonzero(layer.Plora_A.weight) > 0
        assert torch.count_nonzero(layer.Plora_B.weight) == 0

        output = layer(values, im_mask=torch.tensor([True, False]))
        assert output.shape == (2, 3) and torch.isfinite(output).all()
        output.square().mean().backward()
        assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all()
        assert layer.Plora_B.weight.grad is not None
        assert torch.isfinite(layer.Plora_B.weight.grad).all()
        assert torch.count_nonzero(layer.Plora_B.weight.grad) > 0

    assert torch.equal(module.IdentityMap()(values), values)


@pytest.mark.parametrize("variant", ["songcomposer-sft", "songcomposer-pretrain"])
def test_reviewed_symbolic_model_class_imports_without_vision_packages(
    tmp_path: Path, variant: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("transformers")
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from arrietty import songcomposer_assets as assets

    monkeypatch.setattr(assets, "bundled_vendor_source", lambda backend: ROOT / "vendor" / "SongComposer")
    assets.publish_reviewed_model_code(tmp_path, variant)

    model_class = get_class_from_dynamic_module(
        "modeling_internlm2.InternLM2ForCausalLM", str(tmp_path), local_files_only=True,
    )

    assert model_class.__name__ == "InternLM2ForCausalLM"


def test_the_two_releases_differ_only_in_modeling_code() -> None:
    from arrietty.training.songcomposer_runtime import MODEL_CODE_SHA256

    sft, pretrain = MODEL_CODE_SHA256["songcomposer-sft"], MODEL_CODE_SHA256["songcomposer-pretrain"]
    assert {k for k in sft if sft[k] != pretrain[k]} == {"modeling_internlm2.py"}


def test_rotary_buffers_left_uninitialised_are_rebuilt_from_the_formula() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.songcomposer_runtime import rebuild_rotary_buffers

    class Rotary(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dim, self.base, self.max_position_embeddings = 8, 10000.0, 16
            self.register_buffer("inv_freq", torch.zeros(4), persistent=False)  # what meta-device loading leaves

        def _set_cos_sin_cache(self, seq_len, device, dtype):
            t = torch.arange(seq_len, device=device, dtype=torch.float32)
            emb = torch.cat((torch.outer(t, self.inv_freq),) * 2, dim=-1)
            self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)

    model = torch.nn.Sequential(torch.nn.Linear(2, 2), Rotary())
    assert rebuild_rotary_buffers(model) == 1
    rotary = model[1]
    assert torch.allclose(rotary.inv_freq, 1.0 / (10000.0 ** (torch.arange(0, 8, 2).float() / 8)))
    assert torch.all(rotary.cos_cached[0] == 1.0)


def test_upstreams_sampling_defaults_are_the_config_defaults() -> None:
    from arrietty.config_songcomposer import MAX_LENGTH, SongComposerConfig

    section = SongComposerConfig()
    assert (section.temperature, section.top_k, section.top_p, section.repetition_penalty) == (1.0, 50, 0.8, 1.005)
    assert section.max_length == MAX_LENGTH == 2048


def test_the_repetition_penalty_scales_seen_logits_both_ways() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.songcomposer_generate import sample_next

    torch.manual_seed(0)
    logits = torch.tensor([4.0, -4.0, 0.0, 3.99])
    # with a large penalty, the seen top token (id 0) falls below the unseen id 3
    assert sample_next(logits, torch.tensor([0, 1]), temperature=0.01, top_k=4, top_p=1.0, repetition_penalty=2.0) == 3


def test_every_large_file_is_pinned() -> None:
    from arrietty.songcomposer_assets import REPOS, SHARDS, TOKENIZER_ORIGINAL, TOKENIZER_PATCHED

    for repo_id, revision in REPOS.values():
        assert repo_id.startswith("Mar2Ding/") and len(revision) == 40
    for shards in SHARDS.values():
        assert len(shards) == 2 and all(size > 1_000_000_000 and len(sha) == 64 for size, sha in shards.values())
    assert TOKENIZER_ORIGINAL[1] != TOKENIZER_PATCHED[1]


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import songcomposer as backend

    assert backend.ADAPTER_TARGETS == "wqkv,wo,w1,w2,w3"
    assert backend_attribute("songcomposer", "READINESS") is backend.READINESS


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/songcomposer.py", "src/arrietty/configs/songcomposer.py",
                 "src/arrietty/assets/songcomposer.py", "src/arrietty/training/songcomposer.py",
                 "src/arrietty/training/songcomposer_data.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
