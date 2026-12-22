"""Unified-environment entrypoint for the upstream SongGen preprocessor."""

from __future__ import annotations

import runpy
import sys
import json
import importlib
from pathlib import Path
from typing import Any

from arrietty.training.songgen_runtime import _load_without_nested_codec, import_songgen
from arrietty.vendors.songgen_audio import install_datasets_audio_decoder


def _install_single_process_dataset_ops() -> None:
    """Avoid a worker fork after SongGen has initialized CUDA-backed XCodec."""
    from datasets import Dataset, DatasetDict

    for cls, method_names in ((Dataset, ("map", "filter", "save_to_disk")), (DatasetDict, ("save_to_disk",))):
        for method_name in method_names:
            original = getattr(cls, method_name, None)
            if original is None:
                continue

            def in_process(self, *args: Any, _original=original, **kwargs: Any):
                num_proc = kwargs.get("num_proc")
                if isinstance(num_proc, int) and num_proc <= 1:
                    kwargs["num_proc"] = None
                return _original(self, *args, **kwargs)

            setattr(cls, method_name, in_process)


def _install_duration_cap(max_seconds: float) -> None:
    """Clip audio and its reported filter length to the user-requested inclusive cap."""
    data = importlib.import_module("training.data")
    collator = data.DataCollatorCodecWithPadding
    original = collator.__call__

    def capped(self, features):
        import numpy as np

        def _to_mono(entry):
            if not isinstance(entry, dict) or entry.get("array") is None:
                return
            arr = np.asarray(entry["array"])
            if arr.ndim == 2:
                arr = arr.mean(axis=-1 if arr.shape[-1] <= arr.shape[0] else 0)
                entry["array"] = arr

        audio_col = getattr(self, "audio_column_name", None)
        ref_cols = getattr(self, "ref_audio_column_name", None) or ()
        for feat in features:
            if audio_col and audio_col in feat:
                _to_mono(feat[audio_col])
            for ref_col in ref_cols:
                if ref_col in feat:
                    _to_mono(feat[ref_col])
        sample_rate = self.feature_extractor.sampling_rate
        requested = max(1, int(max_seconds * sample_rate))
        self.max_length = requested if self.max_length is None else min(self.max_length, requested)
        batch, refs = original(self, features)
        batch["len_audio"].clamp_(max=requested)
        for ref_batch in refs.values():
            ref_batch["len_audio"].clamp_(max=requested)
        return batch, refs

    collator.__call__ = capped


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: songgen_preprocess_entry.py VENDOR CONFIG")
    vendor = Path(sys.argv[1]).resolve()
    config = Path(sys.argv[2]).resolve()
    sys.path.insert(0, str(vendor))
    sys.path.insert(0, str(vendor / "training"))
    songgen = import_songgen()
    install_datasets_audio_decoder()
    _install_single_process_dataset_ops()
    model_class = songgen.SongGenMixedForConditionalGeneration
    original_loader = model_class.from_pretrained.__func__

    def compatible_loader(cls, path, *_args, **_kwargs):
        cls.from_pretrained = classmethod(original_loader)
        try:
            return _load_without_nested_codec(cls, Path(path))
        finally:
            cls.from_pretrained = classmethod(compatible_loader)

    model_class.from_pretrained = classmethod(compatible_loader)
    payload = json.loads(config.read_text(encoding="utf-8"))
    requested_max = float(payload.pop("arrietty_max_duration_in_seconds"))
    vendor_config = config.with_name(f"{config.stem}.vendor{config.suffix}")
    vendor_config.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    _install_duration_cap(requested_max)
    import os
    os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
    checkpoint = Path(payload["model_name_or_path"])
    semantic_module = importlib.import_module("models.soundstream_semantic")
    original_auto = semantic_module.AutoModel
    hubert = checkpoint.parent / "hubert_base_general_audio"
    mert = checkpoint.parent / "MERT-v1-330M"

    def _remap_hf_path(path):
        if path == "ZhenYe234/hubert_base_general_audio" and hubert.is_dir():
            return hubert
        if path == "m-a-p/MERT-v1-330M" and mert.is_dir():
            return mert
        return path

    class LocalAutoModel:
        @classmethod
        def from_pretrained(cls, path, *args, **kwargs):
            return original_auto.from_pretrained(_remap_hf_path(path), *args, **kwargs)

    semantic_module.AutoModel = LocalAutoModel
    import transformers
    orig_tf_auto_fp = transformers.AutoModel.from_pretrained.__func__
    orig_w2v_fe_fp = transformers.Wav2Vec2FeatureExtractor.from_pretrained.__func__

    @classmethod
    def _patched_tf_auto_fp(cls, path, *args, **kwargs):
        return orig_tf_auto_fp(cls, _remap_hf_path(path), *args, **kwargs)

    @classmethod
    def _patched_w2v_fe_fp(cls, path, *args, **kwargs):
        return orig_w2v_fe_fp(cls, _remap_hf_path(path), *args, **kwargs)

    transformers.AutoModel.from_pretrained = _patched_tf_auto_fp
    transformers.Wav2Vec2FeatureExtractor.from_pretrained = _patched_w2v_fe_fp
    import transformers.utils
    if not hasattr(transformers.utils, "send_example_telemetry"):
        transformers.utils.send_example_telemetry = lambda *_args, **_kwargs: None
    sys.argv = [str(vendor / "training" / "preprocess_data.py"), str(vendor_config)]
    try:
        runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        semantic_module.AutoModel = original_auto
        transformers.AutoModel.from_pretrained = classmethod(orig_tf_auto_fp)
        transformers.Wav2Vec2FeatureExtractor.from_pretrained = classmethod(orig_w2v_fe_fp)


if __name__ == "__main__":
    main()
