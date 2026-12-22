"""Tests for the YingMusic-Singer-Plus backend.

Pinned here: every downloaded file's digest and the vendored copies' bytes, the package split by owner and terms, the
`src` package swap that keeps the vendored tree from leaking, the lyric-line manifest checks, and the restated flow-matching
step (what is masked, what the loss covers). None of it needs the checkpoints.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

from arrietty.config import ConfigError

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "YingMusicSinger"


def test_every_downloaded_file_is_pinned() -> None:
    from arrietty.yingmusic_singer_assets import CODE, G2P_ONNX, PACKAGE, REPO, SPACE

    assert len(REPO[1]) == 40 and len(SPACE[1]) == 40 and len(CODE[1]) == 40
    for _, size, sha in (PACKAGE, G2P_ONNX):
        assert size > 1_000_000 and len(sha) == 64


def test_vendored_files_are_the_upstream_copies() -> None:
    expected = {
        "LICENSE": "943b146ced10ef29c50c75f9fd83f8e7e53680e15a28b509d766df2815cb2126",
        "LICENSE-STABILITY": "245a9b611c6465504418b53d111b881dc08d18c1710499870ec7c030b8f18230",
        "src/YingMusicSinger/models/model.py": "a2e6f811955fe8795123f8f98a738f28c84717149275485e6753eeaf43dd49de",
        "src/YingMusicSinger/utils/f5_tts/g2p/sources/chinese_lexicon.txt": "a3a7685d1c3e68eb2fa304bfc63e90c90c3c1a1948839a5b1b507b2131b3e2fb",
    }
    for name, sha in expected.items():
        assert hashlib.sha256((VENDOR / name).read_bytes()).hexdigest() == sha, name
    assert not list(VENDOR.rglob("poly_bert_model.onnx")) and not (VENDOR / "src" / "third_party").exists()


def _config(**section):
    from arrietty.config_yingmusic_singer import YingMusicSingerConfig

    return SimpleNamespace(run_mode="generate", trainer=SimpleNamespace(model_variant="yingmusic-singer-plus"),
                           dataset=SimpleNamespace(manifest_csv=None), yingmusic_singer=YingMusicSingerConfig(**section))


def test_config_validation(tmp_path: Path) -> None:
    from arrietty.config_yingmusic_singer import validate_yingmusic_singer_config

    melody = tmp_path / "melody.wav"
    melody.write_bytes(b"")
    validate_yingmusic_singer_config(_config(melody_path=melody, target_text="a|b", reference_text="c"))
    with pytest.raises(ConfigError, match="melody_path and target_text"):
        validate_yingmusic_singer_config(_config(target_text="a"))
    with pytest.raises(ConfigError, match="reference_text"):
        validate_yingmusic_singer_config(_config(melody_path=melody, target_text="a"))
    with pytest.raises(ConfigError, match="t_shift"):
        validate_yingmusic_singer_config(_config(melody_path=melody, target_text="a", reference_text="c", t_shift=0))
    with pytest.raises(ConfigError, match="semitones"):
        validate_yingmusic_singer_config(_config(melody_path=melody, target_text="a", reference_text="c", melody_pitch_shift=20))


def test_cpu_engine_rejects_or_skips_model_optimizations(tmp_path: Path) -> None:
    from arrietty.config_yingmusic_singer import validate_yingmusic_singer_config
    from arrietty.training.yingmusic_singer import generate_yingmusic_singer

    melody = tmp_path / "melody.wav"
    melody.touch()
    config = _config(engine="cpu", melody_path=melody, target_text="a", reference_text="b")
    config.trainer.quantization_mode = "convrot8"
    with pytest.raises(ConfigError, match="quantization requires the native engine"):
        validate_yingmusic_singer_config(config)
    with pytest.raises(ConfigError, match="quantization requires the native engine"):
        generate_yingmusic_singer(config, run_dir=tmp_path, log_event=lambda *_: None, update_metrics=lambda *_: None)
    config.trainer.quantization_fail_if_unsupported = False
    with pytest.warns(UserWarning, match="quantization requires the native engine"):
        validate_yingmusic_singer_config(config)
    assert config.trainer.quantization_mode == "none"

    config.trainer.block_swap_count = 1
    with pytest.raises(ConfigError, match="swapping requires the native engine"):
        validate_yingmusic_singer_config(config)
    config.trainer.block_swap_fail_if_unsupported = False
    with pytest.warns(UserWarning, match="swapping requires the native engine"):
        validate_yingmusic_singer_config(config)
    assert config.trainer.block_swap_count == 0

    config.run_mode = "train"
    config.dataset.manifest_csv = tmp_path / "manifest.csv"
    config.trainer.gradient_checkpointing = True
    with pytest.raises(ConfigError, match="CPU engine does not support gradient checkpointing"):
        validate_yingmusic_singer_config(config)
    config.trainer.gradient_checkpointing_fail_if_unsupported = False
    with pytest.warns(UserWarning, match="CPU engine does not support gradient checkpointing"):
        validate_yingmusic_singer_config(config)
    assert config.trainer.gradient_checkpointing is False


def test_native_optimization_session_trains_saves_and_reloads(tmp_path: Path, monkeypatch) -> None:
    from contextlib import contextmanager

    torch = pytest.importorskip("torch")
    from arrietty.training import yingmusic_singer as trainer

    class TinyTransformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer_blocks = torch.nn.ModuleList([torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)])

        def forward(self, value):
            for block in self.transformer_blocks:
                value = torch.tanh(block(value))
            return value

    section = SimpleNamespace(engine="native", cka_weight=0.0, condition_dropout=False,
                              melody_path=tmp_path / "melody.wav", target_text="a", reference_path=None,
                              reference_text="b", melody_pitch_shift=0)
    config = SimpleNamespace(
        trainer=SimpleNamespace(device="cpu", learning_rate=0.01, weight_decay=0.0, batch_size=1,
                                gradient_accumulation=1, epochs=1, precision="fp32", max_grad_norm=1.0,
                                model_variant="yingmusic-singer-plus", gradient_checkpointing=True,
                                quantization_mode="none"),
        yingmusic_singer=section, eval=SimpleNamespace(seed=5, adapter_path=None, audio_output=tmp_path / "out.wav"),
        lora=SimpleNamespace(target_modules=["weight"]),
    )
    runtimes = []

    def build_runtime(_config, device):
        runtime = SimpleNamespace(singer=SimpleNamespace(transformer=TinyTransformer()), device=device)
        runtimes.append(runtime)
        return runtime

    active, calls = [], []
    optimize = trainer.optimize_loaded_model

    @contextmanager
    def tracked_session(model, *args, **kwargs):
        mode = kwargs.get("mode", "train")
        with optimize(model, *args, **kwargs):
            active.append(mode)
            calls.append(mode)
            try:
                yield
            finally:
                active.pop()

    def terms(runtime, *_args, **_kwargs):
        assert active == ["train"]
        loss = runtime.singer.transformer(torch.ones(1, 4)).square().mean()
        return {"loss": loss, "mse": loss}

    def save(runtime, _peft, directory, _metadata):
        assert active == ["train"]
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(runtime.singer.transformer.state_dict(), directory / "tiny.pt")
        return 1

    def load(runtime, directory, *, variant):
        assert variant == "yingmusic-singer-plus"
        runtime.singer.transformer.load_state_dict(torch.load(directory / "tiny.pt", weights_only=True))

    def sing(runtime, **_kwargs):
        assert active == ["infer"]
        return runtime.singer.transformer(torch.ones(1, 4)).detach().reshape(2, 2)

    monkeypatch.setattr(trainer, "build_runtime", build_runtime)
    monkeypatch.setattr(trainer, "read_items", lambda _config: [{}])
    monkeypatch.setattr(trainer, "prepare_clip", lambda *_: {"seconds": 1.0, "where": "synthetic"})
    monkeypatch.setattr(trainer, "inject_lora", lambda *_: object())
    monkeypatch.setattr(trainer, "flow_matching_terms", terms)
    monkeypatch.setattr(trainer, "save_adapter", save)
    monkeypatch.setattr(trainer, "adapter_dir", lambda path: path)
    monkeypatch.setattr(trainer, "load_adapter", load)
    monkeypatch.setattr(trainer, "sing", sing)
    monkeypatch.setattr(trainer, "optimize_loaded_model", tracked_session)
    monkeypatch.setattr(trainer.tempfile, "tempdir", str(tmp_path))
    trainer.train_yingmusic_singer(config, run_dir=tmp_path, log_event=lambda *_: None, update_metrics=lambda *_: None)
    config.eval.adapter_path = tmp_path / "final_adapter"
    trainer.generate_yingmusic_singer(config, run_dir=tmp_path, log_event=lambda *_: None, update_metrics=lambda *_: None)
    assert calls == ["train", "infer"] and not active
    for key, value in runtimes[0].singer.transformer.state_dict().items():
        assert torch.equal(value, runtimes[1].singer.transformer.state_dict()[key])
    assert config.eval.audio_output.is_file()


def test_lyric_lines_and_onsets_are_checked() -> None:
    from arrietty.training.yingmusic_singer_data import parse_lines

    assert parse_lines("你好 | hello world", "0 2.5", "row") == (["你好", "hello world"], [0.0, 2.5])
    with pytest.raises(ConfigError, match="2 lyric lines but 1"):
        parse_lines("a|b", "0", "row")
    with pytest.raises(ConfigError, match="in order"):
        parse_lines("a|b", "3 1", "row")
    with pytest.raises(ConfigError, match="non-empty"):
        parse_lines("a||b", "0 1 2", "row")


def test_the_package_is_split_by_owner(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file, save_file

    from arrietty.yingmusic_singer_assets import split_package

    package = tmp_path / "model.safetensors"
    save_file({"model.transformer.w": torch.ones(2), "vae.model.decoder.w": torch.ones(3), "midi_teacher.midi_conform.w": torch.ones(1),
               "melody_spectrogram_extract.mel_basis": torch.ones(4)}, str(package))
    counts = split_package(package, tmp_path, "test")
    assert counts == {"cfm.safetensors": 1, "vae.safetensors": 1, "melody_extractor.safetensors": 2}
    assert set(load_file(str(tmp_path / "cfm.safetensors"))) == {"transformer.w"}
    assert set(load_file(str(tmp_path / "vae.safetensors"))) == {"model.decoder.w"}
    save_file({"stray.w": torch.ones(1)}, str(package))
    with pytest.raises(RuntimeError, match="no known component"):
        split_package(package, tmp_path, "test")


def test_activated_swaps_the_src_package_and_restores_it(tmp_path: Path) -> None:
    from arrietty.training import yingmusic_singer_runtime as runtime

    impostor = types.ModuleType("src")
    theirs = types.ModuleType("src")
    theirs_child = types.ModuleType("src.YingMusicSinger")
    sys.modules["src"] = impostor
    try:
        upstream = SimpleNamespace(path=str(tmp_path), modules={"src": theirs, "src.YingMusicSinger": theirs_child})
        with runtime.activated(upstream, cwd=True):
            assert sys.modules["src"] is theirs and sys.modules["src.YingMusicSinger"] is theirs_child
            assert Path.cwd() == tmp_path.resolve() or Path.cwd().samefile(tmp_path)
        assert sys.modules["src"] is impostor and "src.YingMusicSinger" not in sys.modules
        assert str(tmp_path) not in sys.path
    finally:
        sys.modules.pop("src", None)


def _vendored_common():
    pytest.importorskip("jieba")
    pytest.importorskip("pypinyin")
    spec = importlib.util.spec_from_file_location("ym_common_under_test", VENDOR / "src/YingMusicSinger/utils/common.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_flow_matching_step_masks_the_prompt_and_scores_the_span() -> None:
    torch = pytest.importorskip("torch")
    common = _vendored_common()
    from arrietty.training.yingmusic_singer_runtime import flow_matching_terms

    seen = {}

    class Transformer:
        def __call__(self, *, x, cond, text, time, midi, mask, drop_audio_cond, drop_text, drop_midi):
            seen.update(x=x, cond=cond, midi=midi, time=time, drops=(drop_audio_cond, drop_text, drop_midi))
            return torch.zeros_like(x), None

    runtime = SimpleNamespace(device=torch.device("cpu"), upstream=SimpleNamespace(common=common),
                              singer=SimpleNamespace(transformer=Transformer()))
    clip = {"x1": torch.randn(50, 64), "tokens": torch.ones(50, dtype=torch.long), "midi": torch.rand(50, 128) + 0.1}
    torch.manual_seed(0)
    terms = flow_matching_terms(runtime, clip, dropout=False, cka_weight=0.0)
    prompt = seen["cond"].abs().sum(-1)[0] > 0
    span = ~prompt
    assert 35 <= int(span.sum()) <= 50  # 70-100 % of 50 frames is the target
    assert torch.equal(seen["cond"][0, prompt], clip["x1"][prompt])
    assert float(seen["midi"][0, prompt].abs().sum()) == 0.0 and bool((seen["midi"][0, span] > 0).all())
    assert seen["drops"] == (False, False, False)
    # a zero prediction's loss is the mean squared flow over the span only
    t = seen["time"][0]
    x0 = (seen["x"][0] - t * clip["x1"]) / (1 - t)
    flow = clip["x1"] - x0
    assert torch.allclose(terms["mse"], (flow[span] ** 2).mean(), atol=1e-4)


def test_backend_declares_its_own_facts() -> None:
    from arrietty.backend_facts import backend_attribute
    from arrietty.model_backends import yingmusic_singer as backend

    assert backend_attribute("yingmusic_singer", "READINESS") is backend.READINESS
    assert "Stability AI Community License" in backend.READINESS["terms"]


def test_no_generated_placeholder_survives() -> None:
    for name in ("src/arrietty/model_backends/yingmusic_singer.py", "src/arrietty/configs/yingmusic_singer.py",
                 "src/arrietty/assets/yingmusic_singer.py", "src/arrietty/training/yingmusic_singer.py",
                 "src/arrietty/training/yingmusic_singer_data.py", "src/arrietty/training/yingmusic_singer_runtime.py"):
        assert "TODO(integration)" not in (ROOT / name).read_text(encoding="utf-8"), name
