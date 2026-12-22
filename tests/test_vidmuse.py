from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError
from arrietty.training.vidmuse_data import (
    decode_video_frames,
    generation_windows,
    global_frame_indices,
    local_frame_indices,
)
from arrietty.vidmuse_assets import ENCODEC_MODEL_PIN, ENCODEC_REVISION, FILE_PINS, verify_release_file


def test_vidmuse_local_preprocessing_matches_release_step_and_padding() -> None:
    assert local_frame_indices(50, 30.0, seek_seconds=0, duration_seconds=2, target_fps=2) == [0, 15, 30, 45]
    assert local_frame_indices(20, 30.0, seek_seconds=0, duration_seconds=2, target_fps=2) == [0, 15, 15, 15]


def test_vidmuse_global_preprocessing_uses_linspace_truncation() -> None:
    assert global_frame_indices(8, 4) == [0, 2, 4, 7]
    assert global_frame_indices(10, 4) == [0, 3, 6, 9]


def test_vidmuse_decoder_compacts_aligned_rgb_rows_and_preserves_indices() -> None:
    np = pytest.importorskip("numpy")

    class Frame:
        def __init__(self, value):
            self.value = value

        def asnumpy(self):
            return self.value

    class Reader:
        def __init__(self, frames):
            self.frames = frames

        def __getitem__(self, index):
            return Frame(self.frames[index])

    compact = np.arange(2 * 2 * 3, dtype=np.uint8).reshape(2, 2, 3)
    padded_rows = np.full((2, 12), 255, dtype=np.uint8)
    padded_rows[:, :6] = compact.reshape(2, 6)
    padded = padded_rows.reshape(2, 2, 6)
    decoded = decode_video_frames(Reader([compact, padded]), [1, 0, 1])
    assert decoded.shape == (3, 2, 2, 3)
    assert decoded.dtype == np.uint8
    np.testing.assert_array_equal(decoded[0], compact)
    np.testing.assert_array_equal(decoded[1], compact)
    np.testing.assert_array_equal(decoded[2], compact)


@pytest.mark.parametrize(
    "frame",
    [
        [[0, 1, 2]],
        None,
    ],
)
def test_vidmuse_decoder_rejects_invalid_storage(frame) -> None:
    np = pytest.importorskip("numpy")

    class Frame:
        def asnumpy(self):
            if frame is None:
                return np.zeros((2, 2, 2), dtype=np.uint8)
            return np.asarray(frame, dtype=np.int16)

    class Reader:
        def __getitem__(self, _index):
            return Frame()

    with pytest.raises(ValueError, match="uint8 RGB|shorter than RGB24"):
        decode_video_frames(Reader(), [0])


def test_vidmuse_production_route_uses_shared_frame_decoder(tmp_path: Path, monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from arrietty.training import vidmuse_data

    class Reader:
        def __len__(self):
            return 2

        def get_avg_fps(self):
            return 2.0

    monkeypatch.setitem(__import__("sys").modules, "decord", SimpleNamespace(
        VideoReader=lambda *_args, **_kwargs: Reader(), cpu=lambda _index: object(),
    ))
    calls = []

    def decode(_reader, indices):
        calls.append(indices)
        return np.zeros((len(indices), 2, 2, 3), dtype=np.uint8)

    monkeypatch.setattr(vidmuse_data, "decode_video_frames", decode)
    local, global_ = vidmuse_data.read_video_conditions(
        tmp_path / "video.mp4", seek_seconds=0, duration_seconds=2, fps=2, global_frames=3,
    )
    assert calls == [[0, 1, 1, 1], [0, 0, 1]]
    assert local.shape == (3, 4, 224, 224)
    assert global_.shape == (3, 3, 224, 224)
    assert local.dtype is torch.uint8


def test_vidmuse_window_plan_uses_29_5_second_stride() -> None:
    windows = generation_windows(40.0)
    assert [(window.token_offset, window.chunk_tokens) for window in windows] == [(0, 1500), (1475, 525)]


@pytest.mark.parametrize("stride", [0.001, 0.0, float("nan"), float("inf"), 30.0])
def test_vidmuse_rejects_invalid_stride_in_config_and_window_plan(tmp_path: Path, stride: float) -> None:
    from arrietty.config_vidmuse import VidMuseConfig, validate_vidmuse_config

    config = SimpleNamespace(
        run_mode="train", trainer=SimpleNamespace(
            model_variant="vidmuse", vendor_repo=tmp_path, precompute_conditioning_embeddings=False,
        ), dataset=SimpleNamespace(manifest_csv=tmp_path / "train.csv"),
        vidmuse=VidMuseConfig(audiocraft_vendor=tmp_path, extend_stride_seconds=stride),
    )
    with pytest.raises(ConfigError, match="stride"):
        validate_vidmuse_config(config)
    with pytest.raises(ConfigError, match="stride"):
        generation_windows(31.0, stride_seconds=stride)


@pytest.mark.parametrize("stride", [0.02, 0.5, 29.5])
def test_vidmuse_accepts_representable_strides(tmp_path: Path, stride: float) -> None:
    from arrietty.config_vidmuse import VidMuseConfig, validate_vidmuse_config

    config = SimpleNamespace(
        run_mode="train", trainer=SimpleNamespace(
            model_variant="vidmuse", vendor_repo=tmp_path, precompute_conditioning_embeddings=False,
        ), dataset=SimpleNamespace(manifest_csv=tmp_path / "train.csv"),
        vidmuse=VidMuseConfig(audiocraft_vendor=tmp_path, extend_stride_seconds=stride),
    )
    validate_vidmuse_config(config)
    assert generation_windows(31.0, stride_seconds=stride)


@pytest.mark.parametrize(
    ("rate", "stride"),
    [(0.0, 0.02), (float("nan"), 0.02), (float("inf"), 0.02), (25.0, 0.02),
     (50.0, 0.001), (50.0, float("nan")), (50.0, float("inf"))],
)
def test_vidmuse_rejects_stride_unrepresentable_at_actual_model_rate(rate: float, stride: float) -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.vidmuse import _generate_long_tokens

    class LM:
        def generate(self, *_args, **_kwargs):
            pytest.fail("the model must not be called with an invalid rate or stride")

    config = SimpleNamespace(vidmuse=SimpleNamespace(
        duration_seconds=31.0, window_seconds=30.0, extend_stride_seconds=stride, fps=2,
    ))
    with pytest.raises(ConfigError, match="rate|stride"):
        generation_windows(31.0, stride_seconds=stride, token_rate=rate)
    with pytest.raises(ConfigError, match="rate|stride"):
        _generate_long_tokens(config, SimpleNamespace(frame_rate=rate, lm=LM()),
                              torch.zeros(1, 1, 62, 1, 1), torch.zeros(1, 1, 1, 1, 1))


@pytest.mark.parametrize(
    ("duration", "stride", "expected_starts"),
    [(31.0, 29.5, [0, 59]), (40.0, 29.5, [0, 59]), (31.0, 0.5, [0, 1, 2]),
     (31.0, 0.02, [0, 1, 2])],
)
def test_vidmuse_long_generation_uses_absolute_video_offsets(
    duration: float, stride: float, expected_starts: list[int],
) -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.vidmuse import _generate_long_tokens

    calls = []
    global_frames = torch.zeros(1, 1, 1, 1, 1)

    class LM:
        def generate(self, prompt, conditions, *, max_gen_len, **_kwargs):
            assert len(calls) < 60, "generation did not advance as expected"
            assert conditions[1] is global_frames
            calls.append((conditions[0][0, 0, :, 0, 0].tolist(), 0 if prompt is None else prompt.shape[-1]))
            result = torch.full((1, 1, max_gen_len), len(calls) - 1, dtype=torch.long)
            if prompt is not None:
                result[..., :prompt.shape[-1]] = prompt
            return result

    config = SimpleNamespace(vidmuse=SimpleNamespace(
        duration_seconds=duration, window_seconds=30.0, extend_stride_seconds=stride,
        fps=2, temperature=1.0, top_k=250, top_p=0.0, guidance_scale=3.0,
    ))
    local = torch.arange(round(duration * 2)).reshape(1, 1, -1, 1, 1)
    result = _generate_long_tokens(config, SimpleNamespace(frame_rate=50.0, lm=LM()), local, global_frames)

    starts = [int(frames[0]) for frames, _ in calls]
    assert sorted(set(starts)) == expected_starts
    if stride == 29.5 and duration == 31.0:
        assert calls[1][0] == [59, 60, 61]
    if stride == 29.5 and duration == 40.0:
        assert calls[1][0] == list(range(59, 80))
    if stride == 0.02:
        assert starts[25] == 1
    assert calls[0][1] == 0
    assert all(prompt_len == 1500 - int(stride * 50) for _, prompt_len in calls[1:])
    assert result.shape == (1, 1, int(duration * 50))
    assert result[0, 0, 1499].item() == 0
    assert result[0, 0, 1500].item() == 1
    assert result[0, 0, -1].item() == len(calls) - 1


def test_vidmuse_fractional_tail_pads_only_last_local_frame() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.vidmuse import _generate_long_tokens

    calls = []

    class LM:
        def generate(self, _prompt, conditions, *, max_gen_len, **_kwargs):
            calls.append(conditions[0][0, 0, :, 0, 0].tolist())
            return torch.zeros((1, 1, max_gen_len), dtype=torch.long)

    config = SimpleNamespace(vidmuse=SimpleNamespace(
        duration_seconds=30.1, window_seconds=30.0, extend_stride_seconds=29.5,
        fps=2, temperature=1.0, top_k=250, top_p=0.0, guidance_scale=3.0,
    ))
    local = torch.arange(60).reshape(1, 1, -1, 1, 1)
    result = _generate_long_tokens(config, SimpleNamespace(frame_rate=50.0, lm=LM()),
                                   local, torch.zeros(1, 1, 1, 1, 1))
    assert calls[1] == [59, 59]
    assert result.shape == (1, 1, 1505)
    with pytest.raises(ConfigError, match="shorter than the requested duration"):
        _generate_long_tokens(config, SimpleNamespace(frame_rate=50.0, lm=LM()),
                              local[:, :, :-1], torch.zeros(1, 1, 1, 1, 1))


def test_vidmuse_positive_subtoken_duration_generates_one_token() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.vidmuse import _generate_long_tokens

    class LM:
        def generate(self, prompt, conditions, *, max_gen_len, **_kwargs):
            assert prompt is None
            assert max_gen_len == 1
            assert conditions[0].shape[2] == 1
            return torch.zeros((1, 1, 1), dtype=torch.long)

    config = SimpleNamespace(vidmuse=SimpleNamespace(
        duration_seconds=0.001, window_seconds=30.0, extend_stride_seconds=29.5,
        fps=2, temperature=1.0, top_k=250, top_p=0.0, guidance_scale=3.0,
    ))
    result = _generate_long_tokens(config, SimpleNamespace(frame_rate=50.0, lm=LM()),
                                   torch.zeros(1, 1, 1, 1, 1), torch.zeros(1, 1, 1, 1, 1))
    assert result.shape == (1, 1, 1)
    assert [(window.chunk_tokens, window.local_frames) for window in generation_windows(0.001)] == [(1, 1)]


def test_generation_rejects_missing_video_during_config_validation(tmp_path: Path) -> None:
    from arrietty.config_vidmuse import VidMuseConfig, validate_vidmuse_config

    config = SimpleNamespace(
        run_mode="generate", trainer=SimpleNamespace(
            model_variant="vidmuse", vendor_repo=tmp_path, precompute_conditioning_embeddings=False,
        ), dataset=SimpleNamespace(manifest_csv=None),
        vidmuse=VidMuseConfig(video_path=tmp_path / "missing.mp4", audiocraft_vendor=tmp_path),
    )
    with pytest.raises(ConfigError, match="video_path does not exist"):
        validate_vidmuse_config(config)


def test_generation_decodes_video_before_checkpoint_load(tmp_path: Path, monkeypatch) -> None:
    from arrietty.training import vidmuse

    loaded = []
    def bad_video(*_args, **_kwargs):
        raise ConfigError("unreadable video")

    monkeypatch.setattr(vidmuse, "read_video_conditions", bad_video)
    monkeypatch.setattr(vidmuse, "load_vidmuse", lambda *_args: loaded.append(True))
    config = SimpleNamespace(
        eval=SimpleNamespace(adapter_path=tmp_path / "adapter"),
        trainer=SimpleNamespace(device="cpu"),
        vidmuse=SimpleNamespace(video_path=tmp_path / "broken.mp4", duration_seconds=30.0,
                                fps=2, global_frames=32),
    )
    with pytest.raises(ConfigError, match="unreadable video"):
        vidmuse.generate_vidmuse(config, run_dir=tmp_path,
                                 log_event=lambda *_args: None, update_metrics=lambda *_args: None)
    assert not loaded


def test_vidmuse_long_generation_retains_full_local_windows() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.vidmuse import _generate_long_tokens

    calls: list[int] = []

    class LM:
        def generate(self, prompt, conditions, *, max_gen_len, **_kwargs):
            calls.append(conditions[0].shape[2])
            return torch.zeros((1, 4, max_gen_len), dtype=torch.long)

    model = SimpleNamespace(frame_rate=50.0, lm=LM())
    config = SimpleNamespace(vidmuse=SimpleNamespace(
        duration_seconds=121.0, window_seconds=30.0, extend_stride_seconds=29.5,
        fps=2, temperature=1.0, top_k=250, top_p=0.0, guidance_scale=3.0,
    ))
    result = _generate_long_tokens(config, model, torch.zeros(1, 3, 242, 1, 1), torch.zeros(1, 3, 32, 1, 1))
    assert result.shape == (1, 4, 6050)
    assert calls == [60, 60, 60, 60, 6]


def test_vidmuse_cross_entropy_is_mean_over_codebooks() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.vidmuse import vidmuse_cross_entropy

    logits = torch.tensor([[[[2.0, 0.0], [0.0, 2.0]], [[1.0, 0.0], [1.0, 0.0]]]])
    targets = torch.tensor([[[0, 1], [1, 0]]])
    mask = torch.tensor([[[True, True], [True, False]]])
    first = torch.nn.functional.cross_entropy(logits[:, 0].reshape(-1, 2), targets[:, 0].reshape(-1))
    second = torch.nn.functional.cross_entropy(logits[:, 1, :1].reshape(-1, 2), targets[:, 1, :1].reshape(-1))
    torch.testing.assert_close(vidmuse_cross_entropy(logits, targets, mask), (first + second) / 2)


def test_vidmuse_release_assets_have_exact_pins(tmp_path: Path) -> None:
    import hashlib

    path = tmp_path / "asset.bin"
    path.write_bytes(b"vidmuse")
    digest = hashlib.sha256(b"vidmuse").hexdigest()
    assert verify_release_file(path, 7, digest)
    assert not verify_release_file(path, 8, digest)
    assert FILE_PINS["state_dict.bin"] == (7_872_328_846, "3ef70e83c661434c931e6147a35402556bd79f6d0d3d8527205f5ce1ccd26262")
    assert FILE_PINS["compression_state_dict.bin"] == (1_052, "e5314124067baed992c1d8d483118d6351301dc7911d7aef3e998da2b4924123")
    assert ENCODEC_REVISION == "d0c45384f6c44db055f78200cfdcb9c1c8706727"
    assert ENCODEC_MODEL_PIN == (235_972_432, "0e78f34d2ff3259f29bd51f7a99060151fe4ba5776fee216f58847f06082f1ca")


def test_vidmuse_compression_pointer_is_loaded_safely(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.vidmuse_runtime import safe_compression_pointer

    path = tmp_path / "compression_state_dict.bin"
    torch.save({"pretrained": "facebook/encodec_32khz", "exported": True, "version": "1.2.0"}, path)
    assert safe_compression_pointer(path) == "facebook/encodec_32khz"
    torch.save({"pretrained": "facebook/encodec_32khz", "exported": True, "version": "1.2.0", "extra": 1}, path)
    with pytest.raises(Exception, match="compression pointer"):
        safe_compression_pointer(path)


def test_vidmuse_cuda_precision_controls_base_dtype() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.vidmuse import _runtime_dtype

    assert _runtime_dtype("fp32", torch.device("cuda")) is None
    assert _runtime_dtype("bf16", torch.device("cuda")) is torch.bfloat16
    assert _runtime_dtype("fp16", torch.device("cuda")) is torch.float16
    assert _runtime_dtype("bf16", torch.device("cpu")) is None


def test_vidmuse_bundle_keeps_codec_fp32_when_lm_is_cast() -> None:
    torch = pytest.importorskip("torch")
    from arrietty.training.vidmuse_runtime import VidMuseBundle

    class Compression(torch.nn.Module):
        sample_rate = 32000
        channels = 1
        frame_rate = 50.0

        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

    lm = torch.nn.Linear(1, 1)
    bundle = VidMuseBundle(lm=lm, compression_model=Compression())
    bundle.to(torch.device("cpu"), dtype=torch.bfloat16)
    assert lm.weight.dtype is torch.bfloat16
    assert bundle.compression_model.weight.dtype is torch.float32


def test_vidmuse_lora_regex_excludes_frozen_clip() -> None:
    import re

    from arrietty.training.vidmuse_runtime import DECODER_LORA_PATTERN, LST_LORA_PATTERN

    decoder = re.compile(DECODER_LORA_PATTERN)
    full = re.compile(DECODER_LORA_PATTERN + LST_LORA_PATTERN)
    assert decoder.fullmatch("transformer.layers.0.self_attn.out_proj")
    assert decoder.fullmatch("transformer.layers.47.cross_attention.out_proj")
    assert decoder.fullmatch("transformer.layers.2.linear1")
    assert not decoder.fullmatch("visual_encoder_model.vision_model.encoder.layers.0.self_attn.out_proj")
    assert full.fullmatch("local_temporal_transformer.layers.0.0.fn.to_qkv")
    assert full.fullmatch("global_temporal_transformer.layers.1.0.fn.to_out.0")
    assert full.fullmatch("multi_head_cross_attention.final_linear")
    assert full.fullmatch("visual_feature_proj")
    assert not full.fullmatch("visual_encoder_model.vision_model.encoder.layers.0.self_attn.out_proj")


def test_vidmuse_graph_and_low_vram_contracts(tmp_path: Path) -> None:
    from arrietty.graph_compile import compile_graph_spec
    from arrietty.graph_templates import _template_graph

    graph = _template_graph(tmp_path, "vidmuse")
    config = compile_graph_spec(graph, project_root=tmp_path).config
    assert config.trainer.backend == "vidmuse"
    assert config.vidmuse.global_frames == 32
    assert config.vidmuse.extend_stride_seconds == 29.5
    assert config.trainer.learning_rate == 3.5e-5
    assert config.trainer.weight_decay == 0.1
    assert config.trainer.scheduler_type == "cosine"
    assert config.trainer.warmup_steps == 4000
    assert config.lora.target_modules == ["out_proj", "linear1", "linear2", "to_qkv", "query", "key", "value", "final_linear", "visual_feature_proj"]
    source = Path("src/arrietty/training/vidmuse.py").read_text(encoding="utf-8")
    assert 'model.lm.transformer.checkpointing = "torch"' in source


def test_vidmuse_vendor_subset_is_pinned_and_minimal() -> None:
    from arrietty.vendor_assets import VENDOR_SOURCES

    assert VENDOR_SOURCES["vidmuse"].revision == "1e9296e78a85c4a3f291be37a2d6de42c1d26222"
    files = {path.relative_to("vendor/VidMuse").as_posix() for path in Path("vendor/VidMuse").rglob("*") if path.is_file()}
    assert files == {"LICENSE", "UPSTREAM_NOTICE.md", "audiocraft/models/lm.py", "audiocraft/models/transformer_module.py"}


def test_vidmuse_video_cfg_uses_tensor_zero_branch() -> None:
    source = Path("vendor/VidMuse/audiocraft/models/lm.py").read_text(encoding="utf-8")
    assert "local_null_conditions = torch.zeros_like(local_conditions)" in source
    assert "global_null_conditions = torch.zeros_like(global_conditions)" in source
    assert "ClassifierFreeGuidanceDropout(p=1.0)(local_conditions)" not in source
