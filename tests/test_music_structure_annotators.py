import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from arrietty.artifact_contracts import AnnotationRef, AudioRef, parse_reference
from arrietty.checkpoints import missing_checkpoints
from arrietty.config import load_run_config
from arrietty.config_music_captioning import MODELS, SPECIALIZED_CAPTIONERS, STRUCTURE_ANNOTATORS
from arrietty.graph_catalog import _node_type_map, _setup_descriptor
from arrietty.graph_compile import compile_graph_spec
from arrietty.graph_storage import load_graph_workflow, save_graph_workflow
from arrietty.training import music_captioning_native
from arrietty.training.music_captioning import generate_music_captioning, read_cpu_adapter, train_music_captioning
from arrietty.training.runtime import TrainerManager
from test_music_captioners_core import ROOT, _config, _graph, _hooks, _manifest, _nodes, _tone

PAIRS = [(backend, variant) for backend in sorted(SPECIALIZED_CAPTIONERS) for variant in MODELS[backend]]
SECTIONS = [
    {"label": "intro", "start_sec": 0.0, "end_sec": 1.0},
    {"label": "verse", "start_sec": 1.0, "end_sec": 2.0},
]
LYRICS = [{"text": "Hello 世界", "start_sec": 1.0, "end_sec": 2.0}]


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
def test_variant_and_setup_graph_round_trip(tmp_path, backend, variant):
    yaml = ROOT / "configs" / backend / f"variant-{variant.replace('_', '-')}.yaml"
    config = load_run_config(yaml)
    expected_full_song = variant != "musilingo_short_v1"
    assert (config.trainer.backend, config.trainer.model_variant) == (backend, variant)
    assert config.music_captioning.full_song_mode is expected_full_song
    for mode in ("training", "inference", "inference-review"):
        graph = _graph(backend, mode, variant)
        condition = _nodes(graph)["condition"]
        definition = _node_type_map(ROOT)[condition["type"]]
        fields = {field["key"]: field for field in definition["fields"]}
        edits = {"source_audio": str(tmp_path / "song.wav")}
        if backend != "songformer":
            assert fields["precision"]["options"] == ["bf16", "fp16", "int8", "nf4_4bit"]
            edits["precision"] = "nf4_4bit"
        if backend == "musilingo":
            edits.update(question="What instruments can you hear?", hop_sec=15)
        assert edits.keys() <= set(_setup_descriptor(definition)["fields"])
        condition["params"].update(edits)
        saved = save_graph_workflow(graph, name=graph["name"], project_root=tmp_path)
        restored = load_graph_workflow(saved.slug, tmp_path).graph
        compiled = compile_graph_spec(restored, ROOT)
        assert compiled.yaml_text == compile_graph_spec(graph, ROOT).yaml_text
        settings = compiled.config.music_captioning
        assert settings.source_audio == tmp_path / "song.wav"
        assert settings.full_song_mode is expected_full_song
        assert compiled.config.eval.compare_base is (mode == "inference-review")
        for key in edits.keys() - {"source_audio"}:
            assert getattr(settings, key) == edits[key]


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
def test_batch_uses_variant_windowing_and_writes_raw_sidecars(tmp_path, backend, variant):
    audio = tmp_path / "audio"
    audio.mkdir()
    long = _tone(audio / "a.wav", seconds=62)
    short = _tone(audio / "b.wav", seconds=2)
    output = tmp_path / "batch"
    generate_music_captioning(_config(tmp_path, backend, variant, source=audio, output=output), **_hooks(tmp_path))
    rows = _manifest(output / "manifest.csv")
    assert [Path(row["audio_path"]) for row in rows] == [long, short]
    assert len(list(output.glob("*.caption.json"))) == 2
    for row, duration in zip(rows, (62, 2), strict=True):
        assert row["model_id"] == MODELS[backend][variant]
        sidecar = json.loads((output / f"{row['id']}.caption.json").read_text(encoding="utf-8"))
        windows = sidecar["windows"]
        times = [(0, 30), (25, 55), (50, 62)] if duration == 62 and variant == "musilingo_short_v1" else [(0, duration)]
        assert [(part["start_sec"], part["end_sec"]) for part in windows] == times
        assert all(part["raw"]["engine"] == "cpu_reference" for part in windows)
        assert sidecar["annotation"] == row
        if backend in STRUCTURE_ANNOTATORS:
            assert json.loads(row["structure_json"])[0]["sections"] == [
                {"label": "unclassified", "start_sec": 0, "end_sec": duration},
            ]


def _training_data(root, backend, source):
    path = root / "train.csv"
    row = {"id": "song", "audio_path": source.name}
    if backend in STRUCTURE_ANNOTATORS:
        structure = {"sections": SECTIONS}
        if backend == "songprep":
            structure["timestamped_lyrics"] = LYRICS
        row["structure_json"] = json.dumps([{"start_sec": 0, "end_sec": 2, **structure}], ensure_ascii=False)
    else:
        row["caption"] = "Learned music caption."
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    return path


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
def test_saved_cpu_training_and_base_comparison(tmp_path, backend, variant):
    source = _tone(tmp_path / "song.wav", seconds=2)
    graph = _graph(backend, "training", variant)
    _nodes(graph)["dataset-source"]["params"]["manifest_csv"] = str(_training_data(tmp_path, backend, source))
    manager = TrainerManager(tmp_path)
    training = manager.start_run(compile_graph_spec(graph, tmp_path).config)
    state = manager.wait_for_run(training.run_id)
    assert state["status"] == "completed", state.get("error")
    adapter = training.output_dir / "final_adapter"
    weights, _ = read_cpu_adapter(adapter, identity={"backend": backend, "variant": variant})
    assert weights.shape == (1, 6) and np.any(weights)
    review = _graph(backend, "inference-review", variant)
    nodes = _nodes(review)
    nodes["condition"]["params"]["source_audio"] = str(source)
    nodes["checkpoint-stack"]["params"].update(selected_checkpoint_path=str(adapter), selected_checkpoint_step=1)
    run = manager.start_run(compile_graph_spec(review, tmp_path).config)
    state = manager.wait_for_run(run.run_id)
    assert state["status"] == "completed", state.get("error")
    rows = [row for result in run.output_dir.rglob("manifest.csv") for row in _manifest(result)]
    assert len(rows) == 2
    if backend in STRUCTURE_ANNOTATORS:
        fitted, = [row for row in rows if json.loads(row["structure_json"])[0]["sections"] == SECTIONS]
        assert fitted["lyrics"] == ("Hello 世界" if backend == "songprep" else "")
    else:
        assert sum(row["caption"] == "Learned music caption." for row in rows) == 1


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
def test_preflight_names_missing_local_native_assets(tmp_path, backend, variant):
    config = _config(tmp_path, backend, variant, source=tmp_path / "song.wav", engine="native")
    problem, = missing_checkpoints(config.trainer.checkpoints_dir, variant, backend=backend, config=config)
    assert ("complete local" in problem or "Expected local" in problem) and "config.json" in problem


class FixtureTokenizer:
    bos_token_id, eos_token_id, pad_token_id, sep_token_id = 1, 2, 0, 3

    def __init__(self, answer):
        self.answer = answer

    def __call__(self, _text, **_kwargs):
        import torch

        return SimpleNamespace(input_ids=torch.tensor([[4, 5]]))

    def get_vocab(self):
        return {str(token): token for token in range(24)}

    def encode(self, text, **_kwargs):
        assert "[intro][0.00:1.00]" in text and "Hello 世界" in text
        return [4, 5]

    def decode(self, tokens, **_kwargs):
        assert tokens.device.type == "cpu"
        return self.answer


@pytest.mark.parametrize("tail", [1, 1024, 1025, 5999, 6000])
def test_songformer_pads_short_final_encoder_chunk(tail):
    from arrietty.training.music_captioning_songformer import _padded_audio

    hop = 24000
    for leading in (0, hop):
        samples = np.ones(leading + tail, dtype=np.float32)
        padded = _padded_audio(samples, hop)
        assert padded.size == leading + 6000
        assert np.array_equal(padded[:samples.size], samples)
        assert not padded[samples.size:].any()


def test_songformer_peft_heads_merge_and_reload_on_cpu(tmp_path, monkeypatch):
    import torch
    from peft.tuners.lora import awq
    from torch import nn

    from arrietty.training import music_captioning_songformer as native

    class Core(nn.Module):
        def __init__(self):
            super().__init__()
            self.function_head = nn.Sequential(nn.Linear(4, 3))
            self.boundary_head = nn.Sequential(nn.Linear(4, 1))

    monkeypatch.setattr(awq, "is_auto_awq_available", lambda: False)
    config = _config(tmp_path, "songformer", "songformer_base", source=tmp_path / "song.wav", adapter=tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(29)
        core = Core().requires_grad_(False)
        captioner = native.SongFormerCaptioner.__new__(native.SongFormerCaptioner)
        captioner.model = SimpleNamespace(songformer=core)
        captioner._enable_head_lora(config.lora)
        params = {name: value for name, value in core.named_parameters() if value.requires_grad}
        assert params and all("lora_" in name for name in params)
        optimizer = torch.optim.SGD(params.values(), lr=0.1)
        inputs = torch.arange(24, dtype=torch.float32).reshape(1, 6, 4) / 24
        before = core.function_head(inputs).detach()
        (core.function_head(inputs).square().mean() + core.boundary_head(inputs).square().mean()).backward()
        optimizer.step()
        core.eval()
        expected = core.function_head(inputs).detach(), core.boundary_head(inputs).detach()
        assert not torch.equal(before, expected[0])
        captioner.save_adapter(tmp_path)
        (tmp_path / music_captioning_native.ADAPTER_IDENTITY).write_text(
            json.dumps({"backend": "songformer", "variant": "songformer_base"}), encoding="utf-8",
        )
        reloaded = SimpleNamespace(songformer=Core())
        native._load_adapter(reloaded, config)
        for result, name in zip(expected, native._HEAD_NAMES, strict=True):
            torch.testing.assert_close(getattr(reloaded.songformer, name)(inputs), result)


def test_songprep_reuses_enriched_structure_and_preserves_untimed_lyrics():
    from arrietty.music_captioning import AudioWindow
    from arrietty.training.music_captioning_songprep import _format_target, _parse_output

    annotation = [{"start_sec": 0, "end_sec": 2, "sections": SECTIONS},
                  {"start_sec": 0, "end_sec": 2, "timestamped_lyrics": LYRICS},
                  {"start_sec": 0, "end_sec": 2, "chords": ["C"]}]
    window = AudioWindow(0, 16000, 8000)
    encoded = _format_target({"structure": annotation, "lyrics": "Hello 世界"}, window)
    assert _parse_output(encoded, 2)["timestamped_lyrics"] == LYRICS
    plain = _format_target({"lyrics": "Hello 世界"}, window)
    assert _parse_output(plain, 2)["lyrics"] == "Hello 世界"


def test_songprep_preflight_requires_all_weight_shards(tmp_path):
    from arrietty.config import ConfigError
    from arrietty.training.music_captioning_songprep import songprep_checkpoint

    config = _config(tmp_path, "songprep", "songprep_7b", source=tmp_path / "song.wav", engine="native",
                     native_checkpoint=str(tmp_path))
    for path in ("config.json", "mucodec.safetensors", "vocab.json", "merges.txt", "tokenizer_config.json"):
        (tmp_path / path).touch()
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.weight": "model-00001.safetensors"}}), encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="complete local SongPrep model"):
        songprep_checkpoint(config)
    (tmp_path / "model-00001.safetensors").touch()
    assert songprep_checkpoint(config) == tmp_path


def test_songprep_stops_at_response_delimiter():
    import torch

    from arrietty.music_captioning import AudioWindow
    from arrietty.training.music_captioning_songprep import SongPrepCaptioner

    def generate(**kwargs):
        assert kwargs["do_sample"] is False
        assert kwargs["eos_token_id"] == [2, 3]
        return torch.tensor([[3, 29, 3, 4, 3, 9]])

    def decode(tokens, **_kwargs):
        assert tokens.tolist() == [4]
        return "Hello 世界"

    captioner = SongPrepCaptioner.__new__(SongPrepCaptioner)
    captioner.tokenizer = SimpleNamespace(eos_token_id=2, sep_token_id=3, pad_token_id=0, decode=decode)
    captioner.model = SimpleNamespace(generate=generate)
    captioner._audio_prompt = lambda *_: torch.tensor([[3, 29, 3]])
    assert captioner.annotate(None, AudioWindow(0, 8000, 8000))["lyrics"] == "Hello 世界"


def test_musilingo_restores_local_shards(tmp_path):
    import torch
    from safetensors.torch import save_file
    from torch import nn

    from arrietty.config import ConfigError
    from arrietty.training.music_captioning_musilingo import _restore_release

    bundles = [
        {"model.audio_encoder.weight": torch.ones(2, 2),
         "model.llama_proj.weight": torch.full((2, 2), 2.0)},
        {"model.llama_model.weight": torch.full((2, 2), 3.0),
         "model.llama_proj.bias": torch.full((2,), 4.0)},
    ]
    index = {}
    for number, bundle in enumerate(bundles):
        shard = f"model-{number}.safetensors"
        save_file(bundle, tmp_path / shard)
        index.update(dict.fromkeys(bundle, shard))
    file = tmp_path / "model.safetensors.index.json"
    file.write_text(json.dumps({"weight_map": index}), encoding="utf-8")
    model, encoder = (nn.Linear(2, 2, bias=False, device="meta") for _ in range(2))
    projector = nn.Linear(2, 2, device="meta")
    model.config = SimpleNamespace(tie_word_embeddings=False)
    options = {"device": "cpu", "dtype": torch.float32, "precision": "bf16"}
    _restore_release(tmp_path, model, encoder, projector, options)
    assert torch.equal(encoder.weight, bundles[0]["model.audio_encoder.weight"])
    assert torch.equal(projector.weight, bundles[0]["model.llama_proj.weight"])
    assert torch.equal(model.weight, bundles[1]["model.llama_model.weight"])
    assert torch.equal(projector.bias, bundles[1]["model.llama_proj.bias"])
    index["model.llama_proj.bias"] = "missing.safetensors"
    file.write_text(json.dumps({"weight_map": index}), encoding="utf-8")
    with pytest.raises(ConfigError, match="Missing MusiLingo weight shard"):
        _restore_release(tmp_path, model, encoder, projector, options)


def _fixture_native_captioner(monkeypatch, backend):
    import torch
    from torch import nn

    if backend == "songformer":
        from arrietty.training import music_captioning_songformer as native

        class Core(nn.Module):
            def __init__(self):
                super().__init__()
                self.function_head = nn.Linear(3, 27)
                self.boundary_head = nn.Linear(3, 1)
                conv = SimpleNamespace(padding=[0], dilation=[1], kernel_size=[1], stride=[1])
                self.down_sample_conv = SimpleNamespace(depthwise_conv=conv)

            def forward_func(self, batch):
                x = batch["input_embeddings"]
                return {"function_logits": self.function_head(x), "boundary_logits": self.boundary_head(x).squeeze(-1)}

        class SongFormer(nn.Module):
            def __init__(self):
                super().__init__()
                self.songformer = Core()
                self.config = SimpleNamespace(hop_size=2, win_size=2, frame_rates=4)

            def forward(self, samples):
                assert samples.shape == (48000,)
                assert torch.isfinite(self.songformer.function_head.weight).all()
                return [{"label": section["label"], "start": section["start_sec"], "end": section["end_sec"]}
                        for section in SECTIONS]

        monkeypatch.setattr(native, "songformer_checkpoint", lambda config: config.trainer.checkpoints_dir)
        monkeypatch.setattr(native, "_load_model", lambda _root, device: SongFormer().to(device))
        monkeypatch.setattr(native, "_embeddings", lambda *_args: torch.arange(24).reshape(1, 8, 3).float() / 24)
        return

    from peft.tuners.lora import awq
    from transformers import LlamaConfig, LlamaForCausalLM

    monkeypatch.setattr(awq, "is_auto_awq_available", lambda: False)

    def llama(vocab_size):
        return LlamaForCausalLM(LlamaConfig(
            vocab_size=vocab_size, hidden_size=8, intermediate_size=16, num_attention_heads=2,
            num_hidden_layers=1, pad_token_id=0, bos_token_id=1, eos_token_id=2,
        ))

    if backend == "songprep":
        from arrietty.training import music_captioning_songprep as native

        monkeypatch.setattr(native, "_MAX_TOKENS", 64)
        monkeypatch.setattr(native, "songprep_checkpoint", lambda config: config.trainer.checkpoints_dir)
        monkeypatch.setattr(native, "_load_model", lambda _root, options: llama(24 + native._CODEBOOK_SIZE))
        monkeypatch.setattr(native, "_load_tokenizer", lambda _root: FixtureTokenizer(
            "[intro][0:1][verse][1:2] Hello 世界",
        ))

        def encode(wave):
            assert wave.shape == (1, 96000)
            return [[torch.tensor([5, 6, 9])]]

        monkeypatch.setattr(native, "_load_codec", lambda _root, _device: SimpleNamespace(sound2code=encode))
    else:
        from arrietty.training import music_captioning_musilingo as native

        class Encoder(nn.Module):
            def forward(self, input_values, *, output_hidden_states):
                assert output_hidden_states
                frames = input_values[:, :32].reshape(1, 4, 8)
                return SimpleNamespace(hidden_states=(frames, frames))

        def extractor(samples, **_kwargs):
            return {"input_values": torch.from_numpy(samples)[None]}

        class Extractor:
            sampling_rate = 8000
            __call__ = staticmethod(extractor)

        def components(_config, _root, load):
            assert load["device"] == "cpu"
            model = llama(24)
            model.config.max_position_embeddings = 10
            return model, FixtureTokenizer("Synthetic music caption"), Encoder(), Extractor(), nn.Linear(8, 8), {}

        monkeypatch.setattr(native, "musilingo_checkpoint", lambda config: config.trainer.checkpoints_dir)
        monkeypatch.setattr(native, "_load_components", components)


@pytest.mark.parametrize(("backend", "variant"), PAIRS)
def test_native_adapter_lifecycle_with_synthetic_cpu_models(tmp_path, monkeypatch, backend, variant):
    import torch
    from safetensors.torch import load_file

    _fixture_native_captioner(monkeypatch, backend)
    source = tmp_path / "song.wav"
    sf.write(source, np.sin(np.arange(96000) * 0.05), 48000)
    config = _config(tmp_path, backend, variant, source=source, output=tmp_path / "result", engine="native")
    target = {"caption": "Synthetic target", "structure": [{"start_sec": 0, "end_sec": 2, "sections": SECTIONS,
                                                          "timestamped_lyrics": LYRICS}]}
    destination = tmp_path / "adapter"
    config.trainer.epochs = 2
    losses = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        music_captioning_native.train_native(config, [(source, target)], destination,
                                            _hooks(tmp_path, losses)["update_metrics"])
        assert len(losses) == 2 and np.isfinite(losses).all()
        config.eval.adapter_path = destination
        captioner = music_captioning_native.create_native_captioner(config)
        if backend == "songformer":
            saved = load_file(destination / "songformer-heads.safetensors")
            for name in ("function_head", "boundary_head"):
                assert torch.equal(getattr(captioner.model.songformer, name).weight, saved[f"{name}.weight"])
        else:
            from peft import get_peft_model_state_dict

            saved = load_file(destination / "adapter_model.safetensors")
            assert any("lora_B" in key and tensor.count_nonzero() for key, tensor in saved.items())
            loaded = get_peft_model_state_dict(captioner.model)
            assert all(torch.equal(value, loaded[key]) for key, value in saved.items())
        generate_music_captioning(config, **_hooks(tmp_path))
    row, = _manifest(config.eval.audio_output / "manifest.csv")
    sidecar = config.eval.audio_output / f"{row['id']}.caption.json"
    raw = json.loads(sidecar.read_text(encoding="utf-8"))["windows"][0]["raw"]
    if backend in STRUCTURE_ANNOTATORS:
        assert json.loads(row["structure_json"])[0]["sections"] == raw["sections"] == SECTIONS
        if backend == "songprep":
            assert row["lyrics"] == "Hello 世界" and raw["timestamped_lyrics"] == LYRICS
        else:
            assert raw["raw_sections"] == [
                {"label": s["label"], "start": s["start_sec"], "end": s["end_sec"]} for s in SECTIONS
            ]
    else:
        assert raw == row["caption"] == "Synthetic music caption"


def test_songformer_enriches_existing_manifest(tmp_path, monkeypatch):
    source = _tone(tmp_path / "song.wav", seconds=2)
    prior = tmp_path / "source.csv"
    with prior.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["audio_path", "genre", "caption", "structure_json"])
        writer.writeheader()
        writer.writerow({"audio_path": source.name, "genre": "folk", "caption": "Acoustic song",
                         "structure_json": json.dumps([{"start_sec": 0, "end_sec": 2, "chords": ["C"],
                                                        "sections": [{"label": "old"}]}])})
    _fixture_native_captioner(monkeypatch, "songformer")
    config = _config(tmp_path, "songformer", "songformer_base", source=source, output=tmp_path / "result",
                     engine="native")
    config.music_captioning.source_audio = None
    config.dataset.manifest_csv = prior
    generate_music_captioning(config, **_hooks(tmp_path))
    row, = _manifest(config.eval.audio_output / "manifest.csv")
    assert (row["audio_path"], row["caption"], row["genre"]) == (str(source), "Acoustic song", "folk")
    sections, chords = json.loads(row["structure_json"])
    assert sections["sections"] == SECTIONS
    assert chords == {"start_sec": 0, "end_sec": 2, "chords": ["C"]}


def test_managed_audio_songformer_manifest_chain(tmp_path):
    producer, annotation, consumer = (_graph(name) for name in ("melodyflow", "songformer", "melodyflow"))
    source = _tone(tmp_path / "training.wav", seconds=2)
    training = _config(tmp_path, "songformer", "songformer_base",
                       training_csv=_training_data(tmp_path, "songformer", source))
    train_music_captioning(training, **_hooks(tmp_path))
    _nodes(annotation)["checkpoint-stack"]["params"]["selected_checkpoint_path"] = str(tmp_path / "final_adapter")
    graph = {"name": "SongFormer structure chain", "version": annotation["version"], "nodes": [], "edges": []}
    for prefix, stage in (("audio", producer), ("annotate", annotation), ("consumer", consumer)):
        graph["nodes"].extend({**node, "id": f"{prefix}-{node['id']}"} for node in stage["nodes"])
        graph["edges"].extend({**edge, "source": f"{prefix}-{edge['source']}", "target": f"{prefix}-{edge['target']}"}
                              for edge in stage["edges"])
    graph["edges"].extend([
        {"source": "audio-inference", "source_port": "audio", "target": "annotate-inference", "target_port": "audio"},
        {"source": "annotate-inference", "source_port": "annotation", "target": "consumer-inference",
         "target_port": "annotation"},
    ])
    graph_path = tmp_path / "chain.json"
    config_path = tmp_path / "chain.yaml"
    graph_path.write_text(json.dumps(graph), encoding="utf-8")
    config_path.write_text(compile_graph_spec(graph, tmp_path).yaml_text, encoding="utf-8")
    manager = TrainerManager(tmp_path)
    run = manager.start_run(config_path, graph_path=graph_path)
    state = manager.wait_for_run(run.run_id)
    assert state["status"] == "completed", state.get("error")
    lineage = json.loads((run.output_dir / "workflow.lineage.json").read_text(encoding="utf-8"))
    audio, annotation, consumer = lineage["stages"]
    assert isinstance(parse_reference(audio["output"]), AudioRef)
    assert annotation["input"] == audio["output"]
    reference = parse_reference(annotation["output"])
    assert isinstance(reference, AnnotationRef)
    row, = _manifest(Path(reference.path))
    assert row["audio_path"] == audio["output"]["path"]
    audio_duration = sf.info(Path(audio["output"]["path"])).duration
    expected_sections = [
        {**section, "end_sec": min(section["end_sec"], audio_duration)}
        for section in SECTIONS
        if section["start_sec"] < audio_duration
    ]
    assert json.loads(row["structure_json"])[0]["sections"] == expected_sections
    assert consumer["input"] == annotation["output"]
    downstream, = (tmp_path / "output").glob(f"*/{consumer['child_run_id']}/config.resolved.yaml")
    assert load_run_config(downstream).dataset.manifest_csv == Path(reference.path)
    output, = lineage["outputs"]
    assert sf.info(run.output_dir / output).frames > 0
