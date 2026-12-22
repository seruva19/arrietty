import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from arrietty.checkpoints import missing_checkpoints
from arrietty.config import load_run_config
from arrietty.config_music_captioning import CLASSIC_CAPTIONERS, MODELS, window_defaults
from arrietty.graph_catalog import _node_type_map, _setup_descriptor
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_storage import load_graph_workflow, save_graph_workflow
from arrietty.music_captioning import audio_windows
from arrietty.training import music_captioning_native
from arrietty.training.music_captioning import generate_music_captioning, read_cpu_adapter
from arrietty.training.runtime import TrainerManager
from test_music_captioners_core import ROOT, _config, _graph, _hooks, _manifest, _nodes, _tone

PAIRS = [(backend, next(iter(MODELS[backend]))) for backend in sorted(CLASSIC_CAPTIONERS)]


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
def test_saved_forms_round_trip(tmp_path, backend, variant):
    settings = window_defaults(backend)
    config = load_run_config(ROOT / "configs" / backend / f"variant-{variant.replace('_', '-')}.yaml")
    assert (config.trainer.backend, config.trainer.model_variant) == (backend, variant)
    assert {key: getattr(config.music_captioning, key) for key in settings} == settings
    for mode in ("training", "inference", "inference-review"):
        graph = _graph(backend, mode)
        nodes = _nodes(graph)
        condition = nodes["condition"]
        definition = _node_type_map(ROOT)[condition["type"]]
        assert {"source_audio", "precision", *settings} <= set(_setup_descriptor(definition)["fields"])
        fields = {field["key"]: field for field in definition["fields"]}
        assert fields["precision"]["options"] == ["bf16", "fp16", "int8", "nf4_4bit"]
        assert {key: condition["params"][key] for key in settings} == settings
        if mode != "training":
            condition["params"]["source_audio"] = str(tmp_path / "song.wav")
        condition["params"].update(precision="fp16", hop_sec=5.0)
        saved = save_graph_workflow(graph, name=graph["name"], project_root=tmp_path)
        loaded = load_graph_workflow(saved.slug, tmp_path).graph
        compiled = compile_graph_spec(loaded, ROOT)
        assert compiled.yaml_text == compile_graph_spec(graph, ROOT).yaml_text
        assert compiled.config.eval.compare_base is (mode == "inference-review")
        capture = compiled.config.music_captioning
        assert (capture.precision, capture.hop_sec) == ("fp16", 5.0)


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
def test_batch_annotations_and_window_bounds(tmp_path, backend, variant):
    folder = tmp_path / "audio"
    folder.mkdir()
    long = _tone(folder / "a.wav", seconds=65)
    short = _tone(folder / "b.wav", seconds=2)
    output = tmp_path / "batch"
    config = _config(tmp_path, backend, variant, source=folder, output=output)
    generate_music_captioning(config, **_hooks(tmp_path))
    rows = _manifest(output / "manifest.csv")
    assert [Path(row["audio_path"]) for row in rows] == [long, short]
    assert len(list(output.glob("*.caption.json"))) == 2
    for row in rows:
        assert row["model_id"] == MODELS[backend][variant]
        sidecar = json.loads((output / f"{row['id']}.caption.json").read_text(encoding="utf-8"))
        windows = sidecar["windows"]
        end = 65 if Path(row["audio_path"]) == long else 2
        width = {"blap": 30, "lp_music_caps": 10}.get(backend, end)
        assert [(part["start_sec"], part["end_sec"]) for part in windows] == [
            (start, min(start + width, end)) for start in range(0, end, width)
        ]
        assert all(part["raw"]["engine"] == "cpu_reference" for part in windows)
        assert sidecar["annotation"]["caption"] == row["caption"]
    if backend in {"blap", "lp_music_caps"}:
        config.music_captioning.full_song_mode = True
        windows = list(audio_windows(long, config.music_captioning, backend))
        assert windows[0].times["end_sec"] == window_defaults(backend)["window_sec"]


def test_futga_native_transition_sidecar(tmp_path, monkeypatch):
    source = _tone(tmp_path / "song.wav", seconds=65)
    output = tmp_path / "captions"
    answer = "A sparse pop song. 0% to 40%: Instrumental intro. 40%–100%: Vocal refrain."

    class Fixture:
        def annotate(self, path, window):
            assert path == source
            assert window.times == {"start_sec": 0, "end_sec": 65}
            return answer

    monkeypatch.setattr(music_captioning_native, "create_native_captioner", lambda config: Fixture())
    config = _config(tmp_path, "futga", "futga_7b", source=source, output=output, engine="native")
    generate_music_captioning(config, **_hooks(tmp_path))
    row, = _manifest(output / "manifest.csv")
    sidecar = json.loads((output / f"{row['id']}.caption.json").read_text())
    window, = sidecar["windows"]
    assert window["raw"] == answer
    assert window["transitions"] == [
        {"start_sec": 0, "end_sec": 26, "text": "Instrumental intro."},
        {"start_sec": 26, "end_sec": 65, "text": "Vocal refrain."},
    ]
    assert json.loads(row["structure_json"])[0]["transitions"] == window["transitions"]


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
def test_cpu_fit_save_reload_and_compare(tmp_path, backend, variant):
    source = _tone(tmp_path / "song.wav")
    manifest = tmp_path / "train.csv"
    manifest.write_text("id,audio_path,caption\nsong,song.wav,Learned music caption\n", encoding="utf-8")
    manager = TrainerManager(tmp_path)
    graph = _graph(backend, "training")
    _nodes(graph)["dataset-source"]["params"]["manifest_csv"] = str(manifest)
    training = manager.start_run(compile_graph_spec(graph, tmp_path).config)
    state = manager.wait_for_run(training.run_id)
    assert state["status"] == "completed", state.get("error")
    adapter = training.output_dir / "final_adapter"
    weights, labels = read_cpu_adapter(adapter, identity={"backend": backend, "variant": variant})
    assert weights.shape == (1, 6)
    assert np.any(weights)
    assert labels == [{"caption": "Learned music caption"}]
    review = _graph(backend, "inference-review")
    nodes = _nodes(review)
    nodes["condition"]["params"]["source_audio"] = str(source)
    nodes["checkpoint-stack"]["params"].update(selected_checkpoint_path=str(adapter), selected_checkpoint_step=1)
    inference = manager.start_run(compile_graph_spec(review, tmp_path).config)
    state = manager.wait_for_run(inference.run_id)
    assert state["status"] == "completed", state.get("error")
    rows = [row for result in inference.output_dir.rglob("manifest.csv") for row in _manifest(result)]
    assert len(rows) == 2
    assert sum(row["caption"] == "Learned music caption" for row in rows) == 1
    assert {row["model_id"] for row in rows} == {MODELS[backend][variant]}


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
def test_native_preflight_reports_missing_local_assets(tmp_path, backend, variant):
    config = _config(tmp_path, backend, variant, source=tmp_path / "song.wav", engine="native")
    missing, = missing_checkpoints(config.trainer.checkpoints_dir, variant, backend=backend, config=config)
    assert f"Expected local {variant} assets" in missing


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
def test_native_peft_lifecycle_with_synthetic_cpu_models(tmp_path, monkeypatch, backend, variant):
    import torch
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from peft.tuners.lora import awq
    from safetensors.torch import load_file
    from transformers import BartConfig, BartForConditionalGeneration, LlamaConfig, LlamaForCausalLM
    from transformers import T5Config, T5ForConditionalGeneration

    from arrietty.training import music_captioning_classic as classic
    from arrietty.training.music_captioning_classic_models import ClassicModel, LOADERS

    is_causal = backend in {"sonicverse", "futga"}
    monkeypatch.setattr(awq, "is_auto_awq_available", lambda: False)
    monkeypatch.setattr(classic, "classic_checkpoint", lambda config: tmp_path)

    def fixture(root, load, config):
        assert root == tmp_path
        assert load["local_files_only"] and load["device_map"] == {"": "cpu"}
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            tokens = {"vocab_size": 24, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2}
            if is_causal:
                model = LlamaForCausalLM(LlamaConfig(**tokens, hidden_size=8, intermediate_size=16,
                                                    num_attention_heads=2, num_hidden_layers=1))
                model = get_peft_model(model, LoraConfig(r=2, target_modules=["q_proj", "v_proj"]))
            elif backend == "blap":
                model = T5ForConditionalGeneration(T5Config(**tokens, d_model=8, d_ff=16, num_heads=2,
                                                           num_layers=1, decoder_start_token_id=0))
            else:
                model = BartForConditionalGeneration(BartConfig(**tokens, d_model=8, encoder_layers=1,
                    decoder_layers=1, encoder_attention_heads=2, decoder_attention_heads=2,
                    encoder_ffn_dim=16, decoder_ffn_dim=16, decoder_start_token_id=2))

        class Tokenizer:
            eos_token_id = 2

            def __call__(self, _text, **_kwargs):
                return SimpleNamespace(input_ids=torch.tensor([[3, 4]]))

            def decode(self, tokens, **_kwargs):
                assert tokens.device.type == "cpu"
                return "Synthetic caption"

        def encode(path, window):
            samples = classic._audio_tensor(path, window, 8000, "cpu")
            return samples[:, :24].reshape(1, 3, 8), {}

        return ClassicModel(model, Tokenizer(), encode, max_tokens=3, causal=is_causal)

    monkeypatch.setitem(LOADERS, backend, fixture)
    source = _tone(tmp_path / "song.wav")
    destination = tmp_path / "native-adapter"
    config = _config(tmp_path, backend, variant, source=source, engine="native")
    config.trainer.epochs = 2
    losses = []
    music_captioning_native.train_native(config, [(source, {"caption": "Synthetic target"})], destination,
                                        _hooks(tmp_path, losses)["update_metrics"])
    assert len(losses) == 2 and np.isfinite(losses).all()
    trained = load_file(destination / "arrietty" / "adapter_model.safetensors")
    assert any("lora_B" in key and tensor.count_nonzero() for key, tensor in trained.items())
    config.eval.adapter_path = destination
    reloaded = music_captioning_native.create_native_captioner(config)
    state = get_peft_model_state_dict(reloaded.model, adapter_name="arrietty")
    assert state.keys() == trained.keys()
    assert all(torch.equal(value, state[key]) for key, value in trained.items())
    window, = audio_windows(source, config.music_captioning, backend)
    answer = reloaded.annotate(source, window)
    assert (answer["caption"] if backend == "sonicverse" else answer) == "Synthetic caption"
