"""Tests for the Text2Score backend.

These tests pin the source and weight terms, the sampler's observable filtering order,
and the cross-attention plan-conditioning contract.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from arrietty.config import ConfigError
from arrietty.config_text2score import (
    CHAR_NUM_LAYERS,
    HIDDEN_SIZE,
    MAX_PLAN_TOKENS,
    PATCH_LENGTH,
    PATCH_NUM_LAYERS,
    PATCH_SIZE,
    TEXT_ENCODER,
    Text2ScoreConfig,
    validate_text2score_config,
)
from arrietty.model_backends import text2score as backend

ROOT = Path(__file__).resolve().parent.parent

PLAN = """Total Measures: 2

Genre: classical piano

Instruments: Violins, Pan Flute

Measure: 1
  Instruments: Violins
  Pitch Range: 43-66
  Note Density: Low
  Tempo: 124 BPM
  Time Signature: 4/4
  Key Signature: -1
  Chords: [0, 2, 6, 7]

Measure: 2
  Instruments: Violins, Pan Flute
  Pitch Range: 24-67
  Note Density: Moderate
  Tempo: 124 BPM
  Time Signature: 4/4
  Key Signature: -1
  Chords: [0, 3, 7]
"""


def _config(**overrides):
    from arrietty.config_io import load_run_config

    config = load_run_config(ROOT / "configs" / "text2score" / "example.yaml")
    for key, value in overrides.items():
        setattr(config.text2score, key, value)
    return config


# --- source and weight terms ---


def test_nothing_from_the_upstream_repository_is_vendored() -> None:
    """The Text2Score repository has NO licence: its own pyproject declares
    `license = {file = "LICENSE"}` pointing at a file that does not exist, and GitHub
    reports none. So the tree is not vendored - the shared halves come from NotaGen,
    which is MIT and already here."""
    assert not (ROOT / "vendor" / "Text2Score").exists()
    assert (ROOT / "vendor" / "NotaGen" / "LICENSE").is_file()
    assets = (ROOT / "src" / "arrietty" / "assets" / "text2score.py").read_text(encoding="utf-8")
    assert "no LICENSE file" in assets, "the licence position should be recorded"
    assert "apache-2.0" in assets.lower(), "the weights' terms should be recorded"


def test_the_vendor_contract_points_at_notagen() -> None:
    from arrietty.vendor_contracts import VENDOR_CONTRACTS

    contract = VENDOR_CONTRACTS["text2score"]
    assert "NotaGen" in contract.label
    for name in contract.required_files:
        assert (ROOT / "vendor" / "NotaGen" / name).is_file()


def test_the_default_vendor_path_is_notagens() -> None:
    from arrietty.graph_paths import _default_paths

    defaults = _default_paths(ROOT)
    assert defaults["text2score_vendor"].endswith("NotaGen")


def test_the_adapter_metadata_carries_both_sets_of_terms() -> None:
    source = (ROOT / "src" / "arrietty" / "training" / "text2score.py").read_text(encoding="utf-8")
    assert "Apache-2.0 weights" in source
    assert "no licence" in source


# --- the architecture, which only the filename records ---


def test_the_architecture_comes_from_the_weights_filename() -> None:
    """`weights_text2score_finetune_p_size_16_p_length_2048_p_layers_20_c_layers_6_h_size_768_...`
    is the only place the shape is written down. There is no config.json anywhere."""
    from arrietty.text2score_assets import UPSTREAM_WEIGHTS

    name = UPSTREAM_WEIGHTS["text2score-finetune"]
    assert f"p_size_{PATCH_SIZE}" in name
    assert f"p_length_{PATCH_LENGTH}" in name
    assert f"p_layers_{PATCH_NUM_LAYERS}" in name
    assert f"c_layers_{CHAR_NUM_LAYERS}" in name
    assert f"h_size_{HIDDEN_SIZE}" in name


def test_the_patch_shape_matches_notagens() -> None:
    """Text2Score IS NotaGen at the patch level - same 16-character patches - which is
    why the vendored patchiliser can be reused unchanged."""
    assert PATCH_SIZE == 16


def test_the_weights_revision_is_pinned() -> None:
    from arrietty.text2score_assets import (
        REPOS, TEXT_ENCODER_FILES, TEXT_ENCODER_REPO, WEIGHT_FILES,
    )

    for _variant, (_repo, revision) in REPOS.items():
        assert len(revision) == 40
        assert all(character in "0123456789abcdef" for character in revision)
    assert len(TEXT_ENCODER_REPO[1]) == 40
    assert TEXT_ENCODER_REPO[0] == TEXT_ENCODER
    assert WEIGHT_FILES == {
        "text2score-finetune": {
            "bytes": 3_417_540_361,
            "sha256": "a396bca3595a69c47657a2245329edfd1efaac269798afc91b283d123d88f708",
        },
        "text2score-pretrain": {
            "bytes": 3_417_534_133,
            "sha256": "4095003de0423d5b99a5de67b344c44eb2f648828e391121a7ee85e2a3445f02",
        },
    }
    assert set(TEXT_ENCODER_FILES) == {
        "config.json", "model.safetensors", "special_tokens_map.json",
        "tokenizer.json", "tokenizer_config.json",
    }


def test_complete_snapshot_validation_rejects_mutated_encoder_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import arrietty.text2score_assets as assets

    def identity(content: bytes) -> tuple[int, str]:
        return len(content), hashlib.sha256(content).hexdigest()

    target = tmp_path / "text2score-finetune"
    encoder = target / "text_encoder"
    encoder.mkdir(parents=True)
    state = b"reduced state"
    card = b"pinned model card"
    encoder_files = {
        "config.json": b"config", "model.safetensors": b"weights",
        "special_tokens_map.json": b"special", "tokenizer.json": b"tokenizer",
        "tokenizer_config.json": b"tokenizer config",
    }
    (target / assets.STATE_DICT).write_bytes(state)
    (target / "UPSTREAM_MODEL_CARD.md").write_bytes(card)
    for name, content in encoder_files.items():
        (encoder / name).write_bytes(content)
    monkeypatch.setattr(assets, "TEXT_ENCODER_FILES", {
        name: identity(content) for name, content in encoder_files.items()
    })
    monkeypatch.setattr(assets, "MODEL_CARD", {
        "filename": "README.md", "local_name": "UPSTREAM_MODEL_CARD.md",
        "bytes": len(card), "sha256": hashlib.sha256(card).hexdigest(),
    })
    weight = assets.WEIGHT_FILES["text2score-finetune"]
    provenance = {
        "repo_id": assets.REPO_ID, "revision": assets.REVISION,
        "source": assets.UPSTREAM_WEIGHTS["text2score-finetune"],
        "source_sha256": weight["sha256"], "source_bytes": weight["bytes"],
        "model_card_sha256": assets.MODEL_CARD["sha256"],
        "state_dict_bytes": len(state), "state_dict_sha256": hashlib.sha256(state).hexdigest(),
        "text_encoder": assets.TEXT_ENCODER_REPO[0],
        "text_encoder_revision": assets.TEXT_ENCODER_REPO[1],
        "text_encoder_files": {
            name: {"bytes": size, "sha256": digest}
            for name, (size, digest) in assets.TEXT_ENCODER_FILES.items()
        },
    }
    (target / "PROVENANCE.json").write_text(json.dumps(provenance), encoding="utf-8")

    assets.validate_text2score_snapshot(target, "text2score-finetune")
    (encoder / "tokenizer.json").write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="identity mismatch"):
        assets.validate_text2score_snapshot(target, "text2score-finetune")


# --- the sampler, which narrows the other way round ---


def test_top_k_is_applied_before_the_nucleus() -> None:
    """Its siblings apply the nucleus first. The order is observable: with probabilities
    0.4/0.3/0.2/0.1, `top_k=2` then `top_p=0.5` keeps ONE token, because renormalising
    over the top two makes the first take 0.571 of the mass. Nucleus-first would keep
    two. A test that cannot tell the two orders apart would pin nothing."""
    torch = pytest.importorskip("torch")
    from arrietty.training.text2score import sample_token

    probabilities = torch.tensor([0.4, 0.3, 0.2, 0.1])
    generator = torch.Generator().manual_seed(0)
    drawn = {
        sample_token(
            probabilities, top_k=2, top_p=0.5, temperature=1.0, generator=generator
        )
        for _ in range(200)
    }
    assert drawn == {0}, f"nucleus-first would also admit token 1; got {sorted(drawn)}"


def test_the_other_order_would_admit_a_second_token() -> None:
    """MelodyT5's nucleus-first contract keeps two tokens for the same distribution."""
    torch = pytest.importorskip("torch")
    from arrietty.training.tunesformer import sample_token as nucleus_first

    probabilities = torch.tensor([0.4, 0.3, 0.2, 0.1])
    generator = torch.Generator().manual_seed(0)
    drawn = {
        nucleus_first(
            probabilities, top_p=0.5, top_k=2, temperature=1.0, generator=generator
        )
        for _ in range(200)
    }
    assert drawn == {0, 1}


def test_the_candidate_set_is_never_empty() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.text2score import sample_token

    probabilities = torch.tensor([0.97, 0.02, 0.01])
    generator = torch.Generator().manual_seed(0)
    assert (
        sample_token(probabilities, top_k=9, top_p=0.01, temperature=1.0, generator=generator)
        == 0
    )


def test_a_generated_patch_is_exactly_sixteen_characters() -> None:
    """The context stream is reshaped back into patches every round, so a patch that is
    one character short makes the reshape fail - `shape [1, -1, 16] is invalid for input
    of size 31` - or, with a different length, silently splits bars at the wrong offset.
    Upstream appends the token BEFORE testing the length, which is what makes the count
    16 rather than 15."""
    source = (ROOT / "src" / "arrietty" / "training" / "text2score.py").read_text(encoding="utf-8")
    body = source[source.index("def write_score("):source.index("def train_text2score_lora(")]
    assert "while True:" in body
    append = body.index("predicted.append(token)")
    test = body.index("if len(tokens) >= PATCH_SIZE:")
    assert append < test, "the length test has to come after the append"


def test_manifest_dataset_keeps_patch_rows_and_one_mask_per_patch(tmp_path: Path) -> None:
    pytest.importorskip("samplings")
    import torch

    from arrietty.training import text2score as runtime
    from arrietty.training.text2score_data import (
        Text2ScoreManifestDataset,
        collate_text2score,
    )

    def score_with_bars(count: int) -> str:
        bars = "|".join("CDEF" for _ in range(count)) + "|"
        return "\n".join((
            "X:1",
            "T:patch batching fixture",
            "M:4/4",
            "L:1/4",
            "K:C",
            "V:1 clef=treble",
            f"[V:1] {bars}",
            "V:2 clef=bass",
            f"[V:2] {bars}",
        ))

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["plan", "abc"])
        writer.writeheader()
        writer.writerows([
            {"plan": "short plan", "abc": score_with_bars(4)},
            {"plan": "long plan", "abc": score_with_bars(64)},
        ])

    config = _config()
    config.text2score.plan_column = "plan"
    config.text2score.abc_column = "abc"
    config.dataset.manifest_csv = manifest
    with runtime.upstream_context(config) as upstream:
        patchilizer = runtime.build_patchilizer(upstream)

    class PlanEncoder:
        encodings = {
            "short plan": [3, 5],
            "long plan": [7, 11, 13],
        }

        def encode(self, plan: str):
            return torch.tensor(self.encodings[plan], dtype=torch.long), False

    dataset = Text2ScoreManifestDataset(config, patchilizer, PlanEncoder())
    short_patches, short_plan, short_mask = dataset[0]
    long_patches, long_plan, long_mask = dataset[1]

    assert short_patches.ndim == long_patches.ndim == 2
    assert short_patches.shape[1] == long_patches.shape[1] == PATCH_SIZE == 16
    short_count, long_count = short_patches.shape[0], long_patches.shape[0]
    assert 0 < short_count < long_count
    assert short_mask.shape == (short_count,)
    assert long_mask.shape == (long_count,)
    assert short_mask.tolist() == [1] * short_count
    assert long_mask.tolist() == [1] * long_count
    assert short_mask.numel() != short_patches.numel()
    assert long_mask.numel() != long_patches.numel()
    assert short_plan.tolist() == [3, 5]
    assert long_plan.tolist() == [7, 11, 13]

    batch_patches, batch_plans, batch_masks = collate_text2score([
        (short_patches, short_plan, short_mask),
        (long_patches, long_plan, long_mask),
    ])
    assert batch_patches.shape == (2, long_count, PATCH_SIZE)
    assert batch_plans.shape == (2, 3)
    assert batch_masks.shape == (2, long_count)
    assert torch.equal(batch_patches[0, :short_count], short_patches)
    assert torch.equal(batch_patches[1], long_patches)
    assert batch_plans.tolist() == [[3, 5, 0], [7, 11, 13]]
    assert batch_masks.tolist() == [
        [1] * short_count + [0] * (long_count - short_count),
        [1] * long_count,
    ]
    assert torch.count_nonzero(batch_patches[0, short_count:]).item() == 0


# --- the plan ---


def test_the_plan_is_counted_by_its_measure_blocks() -> None:
    section = Text2ScoreConfig(plan=PLAN)
    assert section.measures() == 2


def test_a_plan_file_is_read_from_disk(tmp_path: Path) -> None:
    path = tmp_path / "plan.txt"
    path.write_text(PLAN, encoding="utf-8")
    section = Text2ScoreConfig(plan=str(path))
    assert section.measures() == 2
    assert "Total Measures" in section.resolved_plan()


def test_prose_is_refused_as_a_plan() -> None:
    """Upstream turns a sentence into a plan with an LLM behind an API key. Arrietty
    takes the plan, so a sentence handed straight to it would condition on nothing that
    looks like training data - and would not error."""
    config = _config(plan="A melancholic solo flute melody in D minor.")
    config.run_mode = "generate"
    with pytest.raises(ConfigError, match="no `Measure:` blocks"):
        validate_text2score_config(config)


def test_generation_without_a_plan_is_refused() -> None:
    config = _config(plan="")
    config.run_mode = "generate"
    with pytest.raises(ConfigError, match="needs a plan"):
        validate_text2score_config(config)


def test_the_backend_needs_no_api_key() -> None:
    """Upstream's inference imports `openai` and exits without a key. Nothing here may."""
    for name in (
        "src/arrietty/training/text2score.py",
        "src/arrietty/training/text2score_runtime.py",
        "src/arrietty/configs/text2score.py",
    ):
        source = (ROOT / name).read_text(encoding="utf-8")
        assert "import openai" not in source
        assert "api_key" not in source


def test_the_truncation_limit_is_upstreams() -> None:
    assert MAX_PLAN_TOKENS == 4096


# --- the frozen text encoder ---


def test_the_trainer_refuses_to_train_the_text_encoder() -> None:
    """Frozen upstream. A LoRA configuration that reached it would fit a text encoder to
    a handful of examples and destroy the embedding space the decoder's cross-attention
    was trained against."""
    source = (ROOT / "src" / "arrietty" / "training" / "text2score.py").read_text(encoding="utf-8")
    assert "patch_level_encoder" in source
    assert "FROZEN text encoder" in source


def test_the_adapter_targets_cannot_reach_modernbert() -> None:
    """GPT-2 calls its projections `c_attn` and `c_proj`; ModernBERT calls its own
    `Wqkv` and `Wo`. The separation is structural rather than a convention."""
    assert backend.ADAPTER_TARGETS == "c_attn,c_proj"
    for modernbert in ("Wqkv", "Wo"):
        assert modernbert not in backend.ADAPTER_TARGETS


def test_the_model_module_freezes_the_encoder() -> None:
    source = (ROOT / "src" / "arrietty" / "training" / "text2score_model.py").read_text(
        encoding="utf-8"
    )
    assert "requires_grad = False" in source


# --- config ---


def test_the_example_config_validates() -> None:
    validate_text2score_config(_config())


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"max_patch": 0}, "max_patch"),
        ({"max_patch": PATCH_LENGTH + 1}, "positions"),
        ({"top_k": -1}, "top_k"),
        ({"top_p": 0.0}, "top_p"),
        ({"temperature": 0.0}, "temperature"),
        ({"scores": 0}, "scores"),
    ],
)
def test_invalid_settings_are_refused(overrides, message) -> None:
    with pytest.raises(ConfigError, match=message):
        validate_text2score_config(_config(**overrides))


def test_a_missing_soundfont_is_refused() -> None:
    with pytest.raises(ConfigError, match="Soundfont does not exist"):
        validate_text2score_config(_config(soundfont_path=Path("nowhere.sf2")))


# --- the data path ---


def test_the_manifest_needs_a_plan_and_a_score(tmp_path: Path) -> None:
    from arrietty.training.text2score_data import Text2ScoreManifestDataset

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["plan"])
        writer.writeheader()
        writer.writerow({"plan": PLAN})

    config = _config()
    config.dataset.manifest_csv = manifest
    with pytest.raises(ConfigError, match="plan and the score that realises it"):
        Text2ScoreManifestDataset(config, None, None)


def test_launch_report_counts_truncated_plans_before_dataset_access(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from arrietty.training.text2score_data import Text2ScoreManifestDataset
    from arrietty.training.text2score_runtime import PlanEncoder

    class Tokenizer:
        def __call__(self, plan, *, truncation, max_length=None, **_kwargs):
            count = {"short": 3, "exact": 4096, "long": 4097}[plan]
            if truncation:
                count = min(count, max_length)
            return SimpleNamespace(input_ids=torch.arange(count).unsqueeze(0))

    class Patchilizer:
        def encode_train(self, _abc):
            return [[1] * PATCH_LENGTH]

        def split_bars(self, _lines):
            return [1]

    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["plan", "abc"])
        writer.writeheader()
        writer.writerows({"plan": plan, "abc": "V:1|C|"} for plan in ("short", "exact", "long"))
    encoder = PlanEncoder.__new__(PlanEncoder)
    encoder.tokenizer = Tokenizer()
    dataset = Text2ScoreManifestDataset(
        SimpleNamespace(dataset=SimpleNamespace(manifest_csv=manifest),
                        text2score=SimpleNamespace(plan_column="plan", abc_column="abc")),
        Patchilizer(), encoder,
    )
    assert dataset.report()["plans_truncated"] == 1
    assert dataset.truncated_plans == [2]
    assert dataset.report()["plans_truncated"] == 1
    exact, exact_cut = encoder.encode("exact")
    long, long_cut = encoder.encode("long")
    assert exact.shape[-1] == long.shape[-1] == MAX_PLAN_TOKENS
    assert not exact_cut and long_cut
    dataset[2]
    assert dataset.truncated_plans == [2]


@pytest.mark.parametrize("count", [1, 3])
@pytest.mark.parametrize("directory_output", [False, True])
def test_generation_retains_every_score_and_its_statistics(
    tmp_path: Path, monkeypatch, count: int, directory_output: bool,
) -> None:
    torch = pytest.importorskip("torch")
    import sys
    from contextlib import contextmanager
    from types import ModuleType, SimpleNamespace

    from arrietty.training import text2score as runtime
    from arrietty.training.artifact_index import build_artifact_index

    class Merged:
        def merge_and_unload(self):
            return self

        def to(self, _device):
            return self

        def eval(self):
            return self

    class Peft:
        @staticmethod
        def from_pretrained(_model, _adapter):
            return Merged()

    class Encoder:
        def __init__(self, *_args):
            pass

        def encode(self, _plan):
            return torch.tensor([1]), False

    @contextmanager
    def upstream(_config):
        yield object()

    peft = ModuleType("peft")
    peft.PeftModel = Peft
    monkeypatch.setitem(sys.modules, "peft", peft)
    monkeypatch.setattr(runtime, "upstream_context", upstream)
    monkeypatch.setattr(runtime, "load_model", lambda *_args: (object(), tmp_path))
    monkeypatch.setattr(runtime, "build_patchilizer", lambda *_args: object())
    monkeypatch.setattr(runtime, "PlanEncoder", Encoder)
    monkeypatch.setattr(runtime, "text_encoder_dir", lambda *_args: tmp_path)
    monkeypatch.setattr(runtime, "_adapter_dir", lambda path: path)
    monkeypatch.setattr(runtime, "_seed", lambda _seed: None)
    generated = []
    statistics = {}

    def write_score(*_args, **_kwargs):
        generated.append(f"score {len(generated) + 1}")
        statistics.update(patches=len(generated), characters=10 * len(generated))
        return generated[-1], statistics

    def render(text, abc, midi, wav, _soundfont):
        for path in (abc, midi, wav):
            path.write_text(text, encoding="utf-8")
        return 1

    monkeypatch.setattr(runtime, "write_score", write_score)
    monkeypatch.setattr(runtime, "_render", render)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    external = tmp_path / "external"
    external.mkdir()
    (external / "unrelated.wav").write_text("unrelated", encoding="utf-8")
    configured = external / "results" if directory_output else external / "chosen.wav"
    primary = configured / "text2score.wav" if directory_output else configured
    section = SimpleNamespace(scores=count, soundfont_path=None,
                              resolved_plan=lambda: "plan", measures=lambda: 1)
    config = SimpleNamespace(
        eval=SimpleNamespace(adapter_path=tmp_path / "adapter", seed=1, audio_output=configured),
        trainer=SimpleNamespace(device="cpu", checkpoints_dir=tmp_path, model_variant="text2score"),
        text2score=section,
    )
    events = []
    metrics = []
    runtime.generate_text2score(config, run_dir=run_dir,
        log_event=lambda _level, _kind, _message, payload: events.append(payload),
        update_metrics=lambda *args: metrics.append(args))

    assert len(events) == len(metrics) == count
    for index, event in enumerate(events):
        wav = primary if index == 0 else primary.with_name(f"{primary.stem}_{index}.wav")
        for path in (wav, wav.with_suffix(".mid"), wav.with_suffix(".abc")):
            assert path.read_text(encoding="utf-8") == generated[index]
            assert (run_dir / "samples" / path.name).read_text(encoding="utf-8") == generated[index]
        assert event["path"] == str(wav)
        assert event["patches"] == index + 1
        assert event["characters"] == 10 * (index + 1)
        assert event["score_index"] == index + 1
    indexed = {item["name"] for item in build_artifact_index(run_dir)["artifacts"]}
    assert indexed == {path.name for path in (run_dir / "samples").iterdir()}
    assert len(indexed) == 3 * count
    assert "unrelated.wav" not in indexed


def test_the_measure_count_is_compared_with_the_score() -> None:
    """A plan declaring 29 measures paired with a four-bar tune is a valid row that
    teaches the model to ignore the count, so the gap is reported at launch."""
    from arrietty.training.text2score_data import plan_measures

    assert plan_measures(PLAN) == 2
    assert plan_measures("no measures here") == 0


# --- the backend module ---


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute

    assert backend.READINESS["support"] in {"implemented", "limited", "experimental"}
    assert "Apache-2.0" in backend.READINESS["terms"]
    assert "NO licence" in backend.READINESS["terms"], "the code's position must travel too"
    assert callable(backend.CONFIG_VALIDATOR)
    assert backend_attribute("text2score", "READINESS") is backend.READINESS


def test_the_plan_is_an_inference_control_only() -> None:
    trainer_sources = {edge["source"] for edge in backend.build_template_extra_edges()}
    assert "plan" not in trainer_sources
    inference_sources = {edge["source"] for edge in backend.build_inference_extra_edges()}
    assert "plan" in inference_sources


def test_the_vendor_path_reaches_the_compiled_payload() -> None:
    payload = {"lora": {}, "trainer": {}}
    backend.extend_compile_payload(
        payload,
        model_node={"params": {"vendor_repo": str(ROOT / "vendor" / "NotaGen")}},
        optional_inputs={},
        output_dir=ROOT,
    )
    assert payload["trainer"]["vendor_repo"].endswith("NotaGen")


def test_no_generated_placeholder_survives() -> None:
    for name in (
        "src/arrietty/model_backends/text2score.py",
        "src/arrietty/configs/text2score.py",
        "src/arrietty/assets/text2score.py",
        "src/arrietty/training/text2score.py",
        "src/arrietty/training/text2score_data.py",
        "src/arrietty/training/text2score_model.py",
        "src/arrietty/training/text2score_runtime.py",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "TODO(integration)" not in text, f"{name} still carries a scaffold marker"
