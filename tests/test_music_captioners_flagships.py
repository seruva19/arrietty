import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf
import torch

from arrietty.checkpoints import missing_checkpoints
from arrietty.config import ConfigError, load_run_config
from arrietty.config_music_captioning import MODELS, window_defaults
from arrietty.graph_catalog import _node_type_map, _setup_descriptor
from arrietty.graph_compile import compile_graph_spec
from arrietty.music_captioning import audio_windows
from arrietty.training import music_captioning_native as native
from arrietty.training.music_captioning import generate_music_captioning, train_music_captioning
from arrietty.training.runtime import TrainerManager
from test_music_captioners_core import ROOT, _config, _graph, _hooks, _manifest, _nodes, _tone

FLAGSHIPS = ("music_flamingo", "laion_music_whisper", "tempo_rl_music")
PAIRS = [(backend, variant) for backend in FLAGSHIPS for variant in MODELS[backend]]


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
def test_variant_yaml_and_setup_defaults(backend, variant):
    settings = window_defaults(backend)
    graph = _graph(backend, "training", variant)
    condition = _nodes(graph)["condition"]
    definition = _node_type_map(ROOT)[condition["type"]]
    assert settings.keys() <= set(_setup_descriptor(definition)["fields"])
    assert {key: condition["params"][key] for key in settings} == settings
    config = load_run_config(ROOT / "configs" / backend / f"variant-{variant.replace('_', '-')}.yaml")
    assert (config.trainer.backend, config.trainer.model_variant) == (backend, variant)
    assert {key: getattr(config.music_captioning, key) for key in settings} == settings
    assert config.dataset.manifest_csv == compile_graph_spec(graph, ROOT).config.dataset.manifest_csv


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
def test_saved_cpu_training_and_base_comparison(tmp_path, backend, variant):
    source = _tone(tmp_path / "tone.wav")
    manifest = tmp_path / "train.csv"
    manifest.write_text("id,audio_path,caption\ntone,tone.wav,Learned music caption\n", encoding="utf-8")
    manager = TrainerManager(tmp_path)

    training = _graph(backend, "training", variant)
    _nodes(training)["dataset-source"]["params"]["manifest_csv"] = str(manifest)
    run = manager.start_run(compile_graph_spec(training, tmp_path).config)
    state = manager.wait_for_run(run.run_id)
    assert state["status"] == "completed", state.get("error")
    adapter = run.output_dir / "final_adapter"
    assert (adapter / "caption-projection.json").is_file()

    review = _graph(backend, "inference-review", variant)
    nodes = _nodes(review)
    nodes["condition"]["params"]["source_audio"] = str(source)
    nodes["checkpoint-stack"]["params"].update(selected_checkpoint_path=str(adapter), selected_checkpoint_step=1)
    compiled = compile_graph_spec(review, tmp_path)
    assert compiled.config.eval.compare_base is True
    inference = manager.start_run(compiled.config)
    state = manager.wait_for_run(inference.run_id)
    assert state["status"] == "completed", state.get("error")
    rows = [row for result in inference.output_dir.rglob("manifest.csv") for row in _manifest(result)]
    assert len(rows) == 2
    assert sum(row["caption"] == "Learned music caption" for row in rows) == 1
    assert {row["model_id"] for row in rows} == {MODELS[backend][variant]}


@pytest.mark.parametrize("variant", MODELS["music_flamingo"])
def test_flamingo_native_preflight_without_token_and_with_local_cache(tmp_path, monkeypatch, variant):
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    calls = []

    def snapshot(repo, *, local_files_only):
        assert repo == MODELS["music_flamingo"][variant] and local_files_only
        calls.append(repo)
        if not checkpoint.exists():
            raise LocalEntryNotFoundError("empty fixture cache")
        return str(checkpoint)

    checkpoint = tmp_path / "cache-snapshot"
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot)
    source = _tone(tmp_path / "source.wav")
    config = _config(tmp_path, "music_flamingo", variant, source=source, engine="native")
    with pytest.raises(ConfigError, match=r"Music Flamingo is gated.*HF_TOKEN"):
        native.NativeCaptioner(config)
    assert "gated" in missing_checkpoints(config.trainer.checkpoints_dir, variant,
                                         backend="music_flamingo", config=config)[0]
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"weight": "shard.safetensors"}}), encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="complete local snapshot"):
        native.native_checkpoint(config)
    (checkpoint / "shard.safetensors").touch()
    assert native.native_checkpoint(config) == checkpoint
    assert missing_checkpoints(config.trainer.checkpoints_dir, variant,
                               backend="music_flamingo", config=config) == []
    assert len(calls) == 5


def test_flamingo_full_song_1200_seconds_no_silent_truncation(tmp_path, monkeypatch):
    source = tmp_path / "full.wav"
    sf.write(source, np.zeros(1200 * 800, dtype=np.float32), 800)
    variant = "music_flamingo_think_2601"
    output = tmp_path / "captions"
    config = _config(tmp_path, "music_flamingo", variant, source=source, output=output, engine="native")
    observed = []

    def annotate(_self, path, window):
        assert path == source
        observed.append(window.times)
        return ('<think>reasoning</think>{"caption":"Warm synth-pop","bpm":120,"key":"C major",'
                '"instruments":["synth"],"harmony":"tonic and dominant","chords":["C","G"],'
                '"lyrics":"hello","structure":[{"label":"verse","start_sec":0}]}')

    monkeypatch.setattr(native.NativeCaptioner, "__init__", lambda self, config: None)
    monkeypatch.setattr(native.NativeCaptioner, "annotate", annotate)
    generate_music_captioning(config, **_hooks(tmp_path))
    assert observed == [{"start_sec": 0.0, "end_sec": 1200.0}]
    row, = _manifest(output / "manifest.csv")
    assert (row["caption"], row["bpm"], row["key"], row["lyrics"]) == ("Warm synth-pop", "120", "C major", "hello")
    structure, = json.loads(row["structure_json"])
    assert (structure["chords"], structure["harmony"]) == (["C", "G"], "tonic and dominant")
    sf.write(source, np.zeros(1201 * 800, dtype=np.float32), 800)
    with pytest.raises(ConfigError, match="exceeds 1200 seconds"):
        list(audio_windows(source, config.music_captioning, "music_flamingo"))


@pytest.mark.parametrize("variant", MODELS["laion_music_whisper"])
def test_music_whisper_native_windows_and_structured_batch_sidecars(tmp_path, monkeypatch, variant):
    folder = tmp_path / "audio"
    folder.mkdir()
    _tone(folder / "b.wav", seconds=36.5)
    _tone(folder / "a.wav", seconds=1)
    lengths = []
    answer = ("Overall Sound: Close harmony\nInstrumentation: Voices\nTempo: 95 BPM\n"
              "Genre: Folk\nMood: Calm\nVocals: Alto")

    def whisper_processor(audio, *, sampling_rate, return_tensors):
        assert sampling_rate == 16000 and return_tensors == "pt"
        lengths.append(audio.size)
        return {"input_features": torch.zeros((1, 80, 4))}

    whisper_processor.feature_extractor = SimpleNamespace(sampling_rate=16000)

    def generate(input_features=None, *, max_new_tokens, num_beams, do_sample, **kwargs):
        if variant == "laion_music_whisper":
            assert input_features is None and "encoder_outputs" in kwargs
        else:
            assert input_features is not None and input_features.shape == (1, 80, 4)
            assert "encoder_outputs" not in kwargs
        assert (max_new_tokens, num_beams, do_sample) == (440, 1, False)
        return torch.tensor([[1, 2]])

    def initialize(self, config):
        self.backend, self.variant = config.trainer.backend, config.trainer.model_variant
        self.processor = whisper_processor
        self.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: answer)
        def encode(**kwargs):
            return SimpleNamespace(last_hidden_state=torch.ones((1, 4, 768)))

        self.base = SimpleNamespace(get_encoder=lambda: encode)
        self.model = SimpleNamespace(generate=generate)
        self.max_tokens, self.device, self.dtype = 440, "cpu", torch.float32

    monkeypatch.setattr(native.NativeCaptioner, "__init__", initialize)
    output = tmp_path / "captions"
    config = _config(tmp_path, "laion_music_whisper", variant, source=folder, output=output, engine="native",
                     full_song_mode=True)
    generate_music_captioning(config, **_hooks(tmp_path))
    assert lengths == [16000, 30 * 16000, int(11.5 * 16000)]
    rows = _manifest(output / "manifest.csv")
    assert [Path(row["audio_path"]).name for row in rows] == ["a.wav", "b.wav"]
    for row in rows:
        assert [row[key] for key in ("caption", "instruments", "bpm", "genre", "mood", "vocals")] == [
            "Close harmony", "Voices", "95", "Folk", "Calm", "Alto",
        ]
    sidecar = json.loads((output / "00002-b.caption.json").read_text(encoding="utf-8"))
    assert [(window["start_sec"], window["end_sec"]) for window in sidecar["windows"]] == [(0, 30), (25, 36.5)]
    raw = sidecar["windows"][0]["raw"]
    if variant == "laion_music_whisper":
        assert raw["raw_text"] == answer
        assert raw["fingerprint"] == [1.0] * 768
    else:
        assert raw == answer


def test_tempo_atomic_timestamp_tokens_reach_sidecar(tmp_path, monkeypatch):
    raw = ("[instrument] Piano enters at <|0.1|> exits at <|2.4|>\n"
           "[tempo] 120 BPM at <|0.3|>\n"
           "[chord] C:maj7 from <|0.1|> to <|2.4|>\n"
           "[stats] Note density: 5.9 notes/sec")
    expected = [
        {"kind": "instrument", "start_sec": 0.1, "end_sec": 2.4, "text": "Piano"},
        {"kind": "tempo", "start_sec": 0.3, "end_sec": 0.3, "text": "120 BPM"},
        {"kind": "chord", "start_sec": 0.1, "end_sec": 2.4, "text": "C:maj7"},
    ]

    def decode(ids, *, skip_special_tokens):
        assert ids == [2, 3, 4, 5] and skip_special_tokens is False
        return raw

    def initialize(self, config):
        self.backend, self.variant = "tempo_rl_music", config.trainer.model_variant
        self.tokenizer = SimpleNamespace(all_special_ids=[1, 2, 4, 5, 6], decode=decode,
                                         get_added_vocab=lambda: {"<|0.1|>": 2, "<|2.4|>": 4, "<|0.3|>": 5})
        self.model = SimpleNamespace(generate=lambda **kwargs: torch.tensor([[7, 1, 2, 3, 4, 5, 6]]))
        self.max_tokens = 20

    monkeypatch.setattr(native.NativeCaptioner, "__init__", initialize)
    monkeypatch.setattr(native.NativeCaptioner, "_inputs", lambda *args: {"input_ids": torch.tensor([[7]])})
    output = tmp_path / "captions"
    source = _tone(tmp_path / "music.wav", seconds=63)
    config = _config(tmp_path, "tempo_rl_music", "tempo_rl_singletask_music", source=source, output=output, engine="native")
    generate_music_captioning(config, **_hooks(tmp_path))
    sidecar = json.loads((output / "00001-music.caption.json").read_text(encoding="utf-8"))
    assert [(window["start_sec"], window["end_sec"]) for window in sidecar["windows"]] == [(0, 60), (60, 63)]
    assert all(window["raw"] == raw and window["timestamped_spans"] == expected for window in sidecar["windows"])
    row, = _manifest(output / "manifest.csv")
    assert row["bpm"] == "120"
    assert json.loads(row["structure_json"])[1]["timestamped_spans"] == expected


def test_tempo_requires_and_uses_local_projector_weights(tmp_path):
    checkpoint = tmp_path / "snapshot"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    config = _config(tmp_path, "tempo_rl_music", "tempo_rl_singletask_music",
                     source=tmp_path / "music.wav", native_checkpoint=str(checkpoint), engine="native")
    with pytest.raises(ConfigError, match="time_proj.pt"):
        native.NativeCaptioner(config)
    weights = torch.zeros((2, 64))
    weights[0, 32] = 2
    weights[1, 31] = 3
    path = checkpoint / "time_proj.pt"
    torch.save({"weight": weights}, path)
    projector = torch.nn.Sequential()
    projector.add_module("linear_1", torch.nn.Linear(2, 2, bias=False))
    projector.linear_1.weight.data.copy_(torch.eye(2))
    model = SimpleNamespace(model=SimpleNamespace(multi_modal_projector=projector))
    native._install_tempo_projector(model, path)
    projected = projector(torch.zeros((2, 5, 2)))
    assert projected[0, 0].tolist() == [2.0, 0.0]
    assert not torch.equal(projected[0, 0], projected[0, 1])
    assert torch.equal(projected[0], projected[1])


@pytest.mark.parametrize(("backend", "model_class"), [
    ("music_flamingo", "MusicFlamingoForConditionalGeneration"),
    ("tempo_rl_music", "AudioFlamingo3ForConditionalGeneration"),
])
def test_native_flamingo_family_peft_targets_local_language_decoder(tmp_path, monkeypatch, backend, model_class):
    transformers = pytest.importorskip("transformers")
    peft = pytest.importorskip("peft")
    from peft.tuners.lora import awq

    monkeypatch.setattr(awq, "is_auto_awq_available", lambda: False)
    checkpoint = tmp_path / "snapshot"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}", encoding="utf-8")
    (checkpoint / "model.safetensors").touch()
    torch.save({"weight": torch.zeros((2, 64))}, checkpoint / "time_proj.pt")

    class LocalProcessor:
        feature_extractor = SimpleNamespace(sampling_rate=8000)
        tokenizer = SimpleNamespace(eos_token_id=2, encode=lambda *args, **kwargs: [4, 5])

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert not tokenize and add_generation_prompt
            assert messages[0]["content"][-1] == {"type": "audio"}
            assert messages[0]["content"][0]["text"].startswith("[audio:music]") == (backend == "tempo_rl_music")
            return "caption"

        def __call__(self, *, text, audio, return_tensors):
            assert text == "caption" and return_tensors == "pt" and len(audio[0]) == 8000
            return {"input_ids": torch.tensor([[1, 3]])}

    class LocalModel(torch.nn.Module):
        @classmethod
        def from_pretrained(cls, path, *, local_files_only, device_map, torch_dtype):
            assert path == checkpoint and local_files_only and device_map == {"": "cpu"}
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(7)
                return cls().to(torch_dtype)

        def __init__(self):
            super().__init__()
            self.config = transformers.Qwen2Config(
                vocab_size=16, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=1, pad_token_id=0,
            )
            self.language_model = transformers.Qwen2ForCausalLM(self.config)
            self.multi_modal_projector = torch.nn.Sequential()
            self.multi_modal_projector.add_module("linear_1", torch.nn.Linear(2, 8))

        def get_input_embeddings(self):
            return self.language_model.get_input_embeddings()

        def forward(self, **inputs):
            return self.language_model(**inputs)

    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *args, **kwargs: LocalProcessor())
    monkeypatch.setattr(sys.modules["transformers"], model_class, LocalModel, raising=False)
    source = _tone(tmp_path / "music.wav")
    config = _config(tmp_path, backend, next(iter(MODELS[backend])), source=source,
                     engine="native", native_checkpoint=str(checkpoint))
    config.trainer.epochs = 1
    adapter = tmp_path / "adapter"
    native.train_native(config, [(source, {"caption": "Synthetic music"})], adapter, _hooks(tmp_path)["update_metrics"])
    config.eval.adapter_path = adapter
    reloaded = native.NativeCaptioner(config)
    state = peft.get_peft_model_state_dict(reloaded.model)
    assert state and all("language_model." in name for name in state)
    assert any("lora_B" in name and weight.count_nonzero() for name, weight in state.items())


def test_native_whisper_peft_fit_save_and_reload_on_cpu(tmp_path, monkeypatch):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from peft.tuners.lora import awq

    monkeypatch.setattr(awq, "is_auto_awq_available", lambda: False)
    checkpoint = tmp_path / "snapshot"
    model_cfg = transformers.WhisperConfig(
        vocab_size=32, num_mel_bins=4, encoder_layers=1, decoder_layers=1, d_model=8,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=16, decoder_ffn_dim=16,
        max_source_positions=4, max_target_positions=12,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1,
        suppress_tokens=[], begin_suppress_tokens=[],
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        transformers.WhisperForConditionalGeneration(model_cfg).save_pretrained(checkpoint)

    def processor(_audio, **kwargs):
        return {"input_features": torch.ones((1, 4, 8))}

    processor.feature_extractor = SimpleNamespace(sampling_rate=8000)
    processor.tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1, 3, 4, 2],
                                          decode=lambda ids, **kwargs: "Overall Sound: Quiet alto")
    monkeypatch.setattr(transformers.AutoProcessor, "from_pretrained", lambda *args, **kwargs: processor)
    source = _tone(tmp_path / "tone.wav")
    manifest = tmp_path / "train.csv"
    manifest.write_text("audio_path,caption\ntone.wav,Quiet alto\n", encoding="utf-8")
    kwargs = {"engine": "native", "native_checkpoint": str(checkpoint)}
    config = _config(tmp_path, "laion_music_whisper", "laion_music_whisper", training_csv=manifest, **kwargs)
    train_music_captioning(config, **_hooks(tmp_path))
    adapter = tmp_path / "final_adapter"
    config = _config(tmp_path, "laion_music_whisper", "laion_music_whisper", source=source, adapter=adapter, **kwargs)
    reloaded = native.NativeCaptioner(config)
    assert next(reloaded.base.get_encoder().parameters()).device.type == "cpu"
    assert (adapter / "adapter_model.safetensors").is_file()
    assert any("decoder" in name and "lora_B" in name and weight.detach().abs().sum() > 0
               for name, weight in reloaded.model.named_parameters())
    reloaded.max_tokens = 2
    window, = audio_windows(source, config.music_captioning, config.trainer.backend)
    annotation = reloaded.annotate(source, window)
    assert annotation["caption"] == "Quiet alto"
    assert len(annotation["fingerprint"]) == model_cfg.d_model
