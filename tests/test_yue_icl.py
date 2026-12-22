from __future__ import annotations

import json
from pathlib import Path
import sys
from types import ModuleType
import wave

import numpy as np
import pytest

from arrietty.config import ConfigError, RunConfig
from arrietty.graph_compile import compile_graph_spec
import arrietty.training.yue_native as yue_native
from arrietty.training.yue_infer import _checked_reference_source, _reference_vendor_args, _validate_audio_prompt, build_parser
from arrietty.training.yue_native import YueRow, _build_doc_ids, _cache_identity, _reference_excerpt
from arrietty.yue_runner import build_yue_generate_commands


ROOT = Path(__file__).resolve().parents[1]


class Tokenizer:
    soa = 90
    eoa = 91
    eod = 92

    def tokenize(self, text: str) -> list[int]:
        return {
            "instruction\n[Genre] genre\nlyrics": [10],
            "lyrics": [11],
            "[start_of_reference]": [20],
            "[end_of_reference]": [21],
            "[start_of_segment]": [30],
            "[end_of_segment]": [31],
        }[text]


class Codec:
    sep_ids = [88]


def _doc(**kwargs: object) -> list[int]:
    return _build_doc_ids(
        mmtokenizer=Tokenizer(), codectool=Codec(),
        vocals_ids=np.array([600, 601]), instrumental_ids=np.array([700, 701]),
        lyrics="lyrics", genres="genre", instruction="instruction", **kwargs,
    )


def test_icl_sequence_contains_upstream_reference_before_target() -> None:
    doc = _doc(reference_ids=np.array([500, 501]), max_sequence_length=19)
    assert doc == [10, 20, 90, 88, 500, 501, 91, 21, 30, 11, 90, 88,
                   600, 700, 601, 701, 91, 31, 92]
    assert doc[-3:] == [91, 31, 92]
    assert _doc(reference_ids=np.array([500, 501]), max_sequence_length=17) == [
        10, 20, 90, 88, 500, 501, 91, 21, 30, 11, 90, 88, 600, 700, 91, 31, 92,
    ]
    assert _doc(reference_ids=np.array([500, 501]), max_sequence_length=18) == [
        10, 20, 90, 88, 500, 501, 91, 21, 30, 11, 90, 88, 600, 700, 91, 31, 92,
    ]
    with pytest.raises(ConfigError, match="no room"):
        _doc(reference_ids=np.array([500, 501]), max_sequence_length=16)
    with pytest.raises(ConfigError, match="no codec tokens"):
        _doc(reference_ids=np.array([]), max_sequence_length=100)


def test_cot_sequence_has_no_reference() -> None:
    assert _doc() == [10, 30, 11, 90, 88, 600, 700, 601, 701, 91, 31, 92]


@pytest.mark.parametrize("missing", ["[start_of_reference]", "[end_of_reference]", "[start_of_segment]", "[end_of_segment]"])
def test_icl_rejects_missing_required_markers(missing: str) -> None:
    class MissingMarker(Tokenizer):
        def tokenize(self, text: str) -> list[int]:
            return [] if text == missing else super().tokenize(text)

    with pytest.raises(ConfigError, match="missing .* markers"):
        _build_doc_ids(mmtokenizer=MissingMarker(), codectool=Codec(),
                       vocals_ids=np.array([600]), instrumental_ids=np.array([700]),
                       lyrics="lyrics", genres="genre", instruction="instruction",
                       reference_ids=np.array([500]), max_sequence_length=100)


def test_icl_excerpt_uses_tail_of_real_mixture_and_leaves_other_audio() -> None:
    wav = np.arange(16_000 * 5).reshape(1, -1)
    assert np.array_equal(_reference_excerpt(wav, 30, Path("track.wav")), wav[..., -40_000:])
    assert np.array_equal(_reference_excerpt(wav, 1, Path("track.wav")), wav[..., -16_000:])
    with pytest.raises(ConfigError, match="too short"):
        _reference_excerpt(wav[..., :600], 1, Path("short.wav"))


def test_icl_cache_does_not_reuse_cot_or_other_prompt_length(tmp_path: Path) -> None:
    audio = tmp_path / "track.wav"
    audio.write_bytes(b"owned audio")
    row = YueRow("row", audio, "lyrics", "genre")
    config = RunConfig(project_name="yue", output_dir=tmp_path)
    cot = _cache_identity(row, config, "instruction", 8192)
    assert set(cot) == {"audio", "lyrics", "genres", "instruction", "max_duration", "max_sequence_length"}
    config.yue.preprocess_mode = "icl_cot"
    icl = _cache_identity(row, config, "instruction", 8192, {"codec": "one"})
    assert _cache_identity(row, config, "instruction", 8192, {"codec": "two"}) != icl
    config.yue.audio_prompt_len = 5
    assert icl != cot
    assert _cache_identity(row, config, "instruction", 8192, {"codec": "one"}) != icl
    config.trainer.precompute_vae_latents = True
    with pytest.raises(ConfigError, match="requires encoder"):
        _cache_identity(row, config, "instruction", 8192)


@pytest.mark.parametrize("changed", [
    "inference/xcodec_mini_infer/final_ckpt/ckpt_00360000.pth",
    "inference/xcodec_mini_infer/final_ckpt/config.yaml",
    "inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/model.safetensors",
    "inference/xcodec_mini_infer/models/codec.py",
    "inference/mm_tokenizer_v0.2_hf/tokenizer.model",
    "inference/mmtokenizer.py",
    "inference/codecmanipulator.py",
    "demucs/ckpt/htdemucs.pth",
    "demucs/ckpt/htdemucs.yaml",
    "demucs/models/apply.py",
    "preprocessing/yue_native.py",
    "preprocessing/precompute_store.py",
])
def test_icl_asset_fingerprint_changes_when_real_inputs_change(tmp_path: Path, monkeypatch, changed: str) -> None:
    packages = ("models", "modules", "quantization", "RepCodec", "descriptaudiocodec", "third_party.demucs")
    for name in list(sys.modules):
        if any(name == package or name.startswith(package + ".") for package in packages):
            monkeypatch.delitem(sys.modules, name, raising=False)
    vendor = tmp_path / "vendor"
    checkpoints = tmp_path / "checkpoints"
    demucs = checkpoints / "songgeneration_runtime/third_party/demucs"
    names = [
        "inference/xcodec_mini_infer/final_ckpt/ckpt_00360000.pth",
        "inference/xcodec_mini_infer/final_ckpt/config.yaml",
        "inference/xcodec_mini_infer/semantic_ckpts/hf_1_325000/model.safetensors",
        "inference/xcodec_mini_infer/models/codec.py",
        "inference/mm_tokenizer_v0.2_hf/tokenizer.model",
        "inference/mmtokenizer.py", "inference/codecmanipulator.py",
    ]
    paths = {name: vendor / name for name in names}
    paths.update({f"demucs/{name}": demucs / name for name in ("ckpt/htdemucs.pth", "ckpt/htdemucs.yaml", "models/apply.py")})
    paths.update({f"preprocessing/{name}": tmp_path / "preprocessing" / name for name in ("yue_native.py", "precompute_store.py")})
    monkeypatch.setattr(yue_native, "__file__", str(paths["preprocessing/yue_native.py"]))
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"original")
    tokenizer_mod = ModuleType("icl_test_tokenizer")
    tokenizer_mod.__file__ = str(paths["inference/mmtokenizer.py"])
    codec_mod = ModuleType("icl_test_codec")
    codec_mod.__file__ = str(paths["inference/codecmanipulator.py"])
    monkeypatch.setitem(sys.modules, tokenizer_mod.__name__, tokenizer_mod)
    monkeypatch.setitem(sys.modules, codec_mod.__name__, codec_mod)
    tokenizer = type("Tokenizer", (), {"__module__": tokenizer_mod.__name__})()
    codec = type("Codec", (), {"__module__": codec_mod.__name__})()
    before = yue_native._icl_cache_assets(vendor, checkpoints, tokenizer, codec)
    paths[changed].write_bytes(b"modified")
    after = yue_native._icl_cache_assets(vendor, checkpoints, tokenizer, codec)
    assert before != after


@pytest.mark.parametrize("kind", ["training", "inference"])
def test_en_icl_workflow_compiles_reference_fields(tmp_path: Path, kind: str) -> None:
    graph = json.loads((ROOT / f"configs/yue/workflow-{kind}-en-icl.json").read_text(encoding="utf-8"))
    prep = next(node for node in graph["nodes"] if node["id"] == "preprocess")["params"]
    (tmp_path / "refs").mkdir()
    (tmp_path / "refs/audio.wav").write_bytes(b"reference")
    prep.update(audio_prompt_path="refs/audio.wav", prompt_start_time=1.25, prompt_end_time=4.75)
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.yue.preprocess_mode == "icl_cot"
    assert config.yue.audio_prompt_modes == ["mixture"]
    assert config.yue.audio_prompt_path == (tmp_path / "refs/audio.wav").resolve()
    assert config.to_dict()["yue"]["audio_prompt_path"] == str(config.yue.audio_prompt_path)
    assert (config.yue.prompt_start_time, config.yue.prompt_end_time) == (1.25, 4.75)


def _generation_config(tmp_path: Path) -> RunConfig:
    config = RunConfig(project_name="yue", output_dir=tmp_path)
    config.trainer.backend = "yue"
    config.trainer.model_variant = "en_icl"
    config.trainer.vendor_repo = tmp_path / "vendor"
    config.trainer.checkpoints_dir = tmp_path / "checkpoints"
    config.eval.adapter_path = tmp_path / "adapter"
    config.eval.lyrics = "[verse]\nA bright pulse"
    config.yue.preprocess_mode = "icl_cot"
    return config


def test_icl_generation_requires_and_forwards_reference(tmp_path: Path) -> None:
    config = _generation_config(tmp_path)
    with pytest.raises(ConfigError, match="audio_prompt_path"):
        build_yue_generate_commands(config, run_dir=tmp_path / "run")
    audio = tmp_path / "ref.wav"
    audio.write_bytes(b"reference")
    config.yue.audio_prompt_path = audio
    config.yue.prompt_start_time = 1.25
    config.yue.prompt_end_time = 4.75
    command = build_yue_generate_commands(config, run_dir=tmp_path / "run")[0]
    assert command[command.index("--audio-prompt-path") + 1] == str(audio.resolve())
    assert command[command.index("--prompt-start-time") + 1] == "1.25"
    assert command[command.index("--prompt-end-time") + 1] == "4.75"
    parsed = build_parser().parse_args(command[3:])
    assert parsed.conditioning_mode == "icl"
    assert (parsed.audio_prompt_path, parsed.prompt_start_time, parsed.prompt_end_time) == (str(audio.resolve()), 1.25, 4.75)
    assert _reference_vendor_args(parsed.audio_prompt_path, parsed.prompt_start_time, parsed.prompt_end_time) == [
        "--use_audio_prompt", "--audio_prompt_path", str(audio.resolve()),
        "--prompt_start_time", "1.25", "--prompt_end_time", "4.75",
    ]
    config.yue.prompt_end_time = float("nan")
    with pytest.raises(ConfigError, match="reference window"):
        build_yue_generate_commands(config, run_dir=tmp_path / "run")


def test_cot_generation_does_not_forward_reference(tmp_path: Path) -> None:
    config = _generation_config(tmp_path)
    config.trainer.model_variant = "en_cot"
    config.yue.preprocess_mode = "cot"
    command = build_yue_generate_commands(config, run_dir=tmp_path / "run")[0]
    assert command[command.index("--conditioning-mode") + 1] == "cot"
    assert "--audio-prompt-path" not in command


def test_icl_training_rejects_cot_and_unsupported_reference_modes(tmp_path: Path) -> None:
    config = _generation_config(tmp_path)
    config.dataset.manifest_csv = tmp_path / "manifest.csv"
    config.yue.tokenizer_model = tmp_path / "tokenizer.model"
    config.yue.preprocess_mode = "cot"
    with pytest.raises(ConfigError, match="require yue.preprocess_mode=icl_cot"):
        config._validate_yue()
    config.yue.preprocess_mode = "icl_cot"
    with pytest.raises(ConfigError, match="audio_prompt_modes"):
        config._validate_yue()


def test_icl_training_preview_requires_reference_before_training(tmp_path: Path) -> None:
    config = _generation_config(tmp_path)
    config.dataset.manifest_csv = tmp_path / "manifest.csv"
    config.yue.tokenizer_model = tmp_path / "tokenizer.model"
    config.yue.audio_prompt_modes = ["mixture"]
    config._validate_yue()
    config.trainer.sample_every_n_epochs = 1
    with pytest.raises(ConfigError, match="audio_prompt_path"):
        config._validate_yue()
    audio = tmp_path / "short.wav"
    with wave.open(str(audio), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16_000)
        output.writeframes(b"\x00\x00" * 16_000)
    config.yue.audio_prompt_path = audio
    config.yue.prompt_end_time = 2.0
    config._validate_yue()
    with pytest.raises(ConfigError, match="preview reference is invalid"):
        yue_native.train_yue_lora(config, run_dir=tmp_path, log_event=lambda *a: None, update_metrics=lambda *a: None)


def test_direct_wrapper_requires_explicit_conditioning_mode() -> None:
    with pytest.raises(SystemExit):
        build_parser().parse_args([
            "--vendor-repo", "vendor", "--stage1-model", "model", "--adapter-path", "adapter",
            "--lyrics-txt", "lyrics", "--genre-txt", "genre", "--output-dir", "output",
        ])
def test_reference_window_must_fit_actual_audio(tmp_path: Path) -> None:
    audio = tmp_path / "one-second.wav"
    with wave.open(str(audio), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(16_000)
        output.writeframes(b"\x00\x00" * 16_000)
    _validate_audio_prompt(audio, 0.0, 1.0)
    with pytest.raises(ValueError, match="exceeds the audio duration"):
        _validate_audio_prompt(audio, 0.0, 1.1)


def test_vendor_reference_slice_fails_if_encoded_window_is_short() -> None:
    source = (ROOT / "vendor/YuE/inference/infer.py").read_text(encoding="utf-8")
    checked = _checked_reference_source(source)
    assert "len(audio_prompt_codec) != expected_prompt_frames" in checked
    with pytest.raises(RuntimeError, match="expected mixed-reference slice"):
        _checked_reference_source("changed upstream source")
