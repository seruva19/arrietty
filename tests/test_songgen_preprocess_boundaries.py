import json
import os
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest
import torch

from arrietty.config import ConfigError
from arrietty.training.songgen_preprocess_entry import _install_duration_cap
from arrietty.training.songgen_runtime import _cache_key, _duration_contract, _require_nonempty_songgen_cache


def test_cache_key_changes_with_preprocessing_columns(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("audio_path,caption,lyrics\na.wav,style,words\n")
    (tmp_path / "a.wav").write_bytes(b"audio")
    songgen = SimpleNamespace(
        caption_column="caption", lyrics_column="lyrics",
        vocal_audio_column="vocal", accompaniment_audio_column="accompaniment",
    )
    config = SimpleNamespace(
        dataset=SimpleNamespace(manifest_csv=manifest, max_duration=2.0),
        trainer=SimpleNamespace(model_variant="mixed_pro"), songgen=songgen,
    )
    original = _cache_key(config)

    songgen.caption_column = "description"

    assert _cache_key(config) != original


def _cache_config(tmp_path: Path, *, variant: str = "mixed_pro", vocal: str = "vocal.wav") -> SimpleNamespace:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "audio_path,caption,lyrics,vocal,accompaniment\n"
        f"mix.wav,style,words,{vocal},acc.wav\n"
        "missing.wav,,ignored,missing-vocal.wav,missing-acc.wav\n", encoding="utf-8",
    )
    for filename in ("mix.wav", "vocal.wav", "acc.wav"):
        (tmp_path / filename).write_bytes(b"original")
    return SimpleNamespace(
        dataset=SimpleNamespace(manifest_csv=manifest, max_duration=2.0),
        trainer=SimpleNamespace(model_variant=variant, precompute_cache_dir=tmp_path / "cache",
                                precompute_reuse=True, precompute_rebuild=False, num_workers=1, precision="fp32"),
        songgen=SimpleNamespace(caption_column="caption", lyrics_column="lyrics",
                                vocal_audio_column="vocal", accompaniment_audio_column="accompaniment"),
    )


@pytest.mark.parametrize(
    ("variant", "filename"),
    [("mixed_pro", "mix.wav"), ("mixed_pro", "vocal.wav"),
     ("interleaving_A_V", "mix.wav"), ("interleaving_A_V", "vocal.wav"),
     ("interleaving_A_V", "acc.wav")],
)
def test_cache_key_tracks_consumed_audio_even_with_same_size_and_mtime(
    tmp_path: Path, variant: str, filename: str,
) -> None:
    config = _cache_config(tmp_path, variant=variant)
    before_key = _cache_key(config)
    assert _cache_key(config) == before_key
    path = tmp_path / filename
    previous = path.stat()
    path.write_bytes(b"replaced")
    os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns))
    assert path.stat().st_size == previous.st_size
    assert path.stat().st_mtime_ns == previous.st_mtime_ns
    assert _cache_key(config) != before_key


def test_cache_key_ignores_unused_accompaniment_and_skipped_rows(tmp_path: Path) -> None:
    config = _cache_config(tmp_path)
    before_key = _cache_key(config)
    (tmp_path / "acc.wav").write_bytes(b"different unconsumed audio")
    assert _cache_key(config) == before_key


def test_cache_key_hashes_each_referenced_file_once_per_call(monkeypatch, tmp_path: Path) -> None:
    from arrietty.training import songgen_runtime

    config = _cache_config(tmp_path, vocal="")
    manifest = config.dataset.manifest_csv
    with manifest.open("a", encoding="utf-8") as target:
        target.write("mix.wav,another,lyric,,acc.wav\n")
    original_hash = songgen_runtime.sha256_stream
    files = []

    def track(source):
        files.append(Path(source.name).name)
        return original_hash(source)

    monkeypatch.setattr(songgen_runtime, "sha256_stream", track)
    _cache_key(config)
    assert files == ["mix.wav"]


@pytest.mark.parametrize("unreadable", [False, True])
def test_cache_key_rejects_missing_or_unreadable_source(monkeypatch, tmp_path: Path, unreadable: bool) -> None:
    config = _cache_config(tmp_path)
    path = tmp_path / "mix.wav"
    if unreadable:
        original_open = Path.open

        def guarded_open(self, *args, **kwargs):
            if self == path:
                raise PermissionError("synthetic unreadable source")
            return original_open(self, *args, **kwargs)

        monkeypatch.setattr(Path, "open", guarded_open)
    else:
        manifest = config.dataset.manifest_csv
        manifest.write_text(manifest.read_text(encoding="utf-8").replace("mix.wav", "not-present.wav", 1), encoding="utf-8")
    with pytest.raises(ConfigError, match="audio source is missing or unreadable.*(?:mix|not-present).wav"):
        _cache_key(config)


def test_materialize_cache_reuses_unchanged_and_rebuilds_changed_audio(monkeypatch, tmp_path: Path) -> None:
    from arrietty.training import songgen_runtime

    config = _cache_config(tmp_path)
    calls = []
    monkeypatch.setattr(songgen_runtime, "prepare_songgen_source", lambda _config: (tmp_path, tmp_path))
    monkeypatch.setattr(songgen_runtime, "_require_nonempty_songgen_cache", lambda path: (path / "marker").read_text())

    def preprocess(command, **_kwargs):
        settings = json.loads(Path(command[-1]).read_text(encoding="utf-8"))
        processed = Path(settings["save_to_disk"])
        processed.mkdir(parents=True)
        (processed / "marker").write_text("synthetic cache", encoding="utf-8")
        calls.append(processed)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(songgen_runtime.subprocess, "run", preprocess)
    first = songgen_runtime.materialize_preprocessed_dataset(config, log_event=lambda *_args: None)
    assert songgen_runtime.materialize_preprocessed_dataset(config, log_event=lambda *_args: None) == first
    assert calls == [first]
    (tmp_path / "mix.wav").write_bytes(b"replaced")
    second = songgen_runtime.materialize_preprocessed_dataset(config, log_event=lambda *_args: None)
    assert second != first
    assert calls == [first, second]
    assert (first / "marker").is_file()


def test_duration_contract_makes_requested_cap_inclusive() -> None:
    contract = _duration_contract(2.0)

    assert contract["min_duration_in_seconds"] == 0.0
    assert contract["arrietty_max_duration_in_seconds"] == 2.0
    assert contract["max_duration_in_seconds"] > 2.0


def test_entrypoint_clips_audio_and_reported_length_to_requested_cap(monkeypatch) -> None:
    data = ModuleType("training.data")

    class Collator:
        def __init__(self):
            self.feature_extractor = SimpleNamespace(sampling_rate=10)
            self.max_length = 21

        def __call__(self, _features):
            return {"len_audio": torch.tensor([[50]])}, {
                "vocal": {"len_audio": torch.tensor([[40]])},
            }

    data.DataCollatorCodecWithPadding = Collator
    monkeypatch.setitem(sys.modules, "training.data", data)
    _install_duration_cap(2.0)
    collator = Collator()

    batch, refs = collator([{}])

    assert collator.max_length == 20
    assert batch["len_audio"].item() == 20
    assert refs["vocal"]["len_audio"].item() == 20


def test_empty_preprocessed_train_split_is_rejected(monkeypatch, tmp_path: Path) -> None:
    datasets = ModuleType("datasets")
    datasets.load_from_disk = lambda _path: {"train": []}
    monkeypatch.setitem(sys.modules, "datasets", datasets)

    with pytest.raises(ConfigError, match="empty train split"):
        _require_nonempty_songgen_cache(tmp_path / "dataset")
