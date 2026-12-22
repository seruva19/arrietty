"""Music annotation with a deterministic CPU projection and local native models."""
from __future__ import annotations

import csv
import json

import numpy as np
import soundfile as sf

from arrietty.config_base import ConfigError
from arrietty.configs.music_captioning import MODELS, STRUCTURE_ANNOTATORS
from arrietty.music_captioning import (
    MANIFEST_COLUMNS, MANIFEST_NAME, SIDECAR_SUFFIX, audio_windows, decode_annotation, enrich_annotation, input_audio,
    manifest_rows, futga_annotation, normalize_annotations,
)
from arrietty.training.runtime_io import write_json_atomic

CPU_ADAPTER = "caption-projection.json"


def _features(path, window):
    data, rate = sf.read(path, start=window.start, stop=window.end, dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if not np.isfinite(mono).all():
        raise ConfigError(f"Non-finite samples in {path}")
    rms = float(np.sqrt(np.mean(mono ** 2)))
    crossings = float(np.mean(np.signbit(mono[1:]) != np.signbit(mono[:-1]))) if len(mono) > 1 else 0
    peak = float(np.max(np.abs(mono)))
    return np.array([1, np.tanh(rms), np.tanh(peak), crossings, data.shape[1] > 1,
                     np.tanh(len(mono) / rate / 30)], dtype=np.float32)


def _identity(config):
    return {"backend": config.trainer.backend, "variant": config.trainer.model_variant}


def _examples(config):
    examples = []
    variant = config.trainer.model_variant
    backend = config.trainer.backend
    for path, row in manifest_rows(config.dataset.manifest_csv, audio_dir=config.dataset.audio_dir):
        target = {key: row[key] for key in MANIFEST_COLUMNS[2:-1] if row.get(key)}
        if config.dataset.caption_column != "caption" and row.get(config.dataset.caption_column):
            target["caption"] = row[config.dataset.caption_column]
        if target.get("structure_json"):
            try:
                target["structure"] = json.loads(target.pop("structure_json"))
            except ValueError as exc:
                raise ConfigError(f"Invalid structure_json in target for {path}") from exc
        if backend == "songformer" and not target.get("structure"):
            raise ConfigError(f"SongFormer requires timestamped sections in structure_json for {path}")
        if backend == "songprep" and not (target.get("structure") or target.get("lyrics")):
            raise ConfigError(f"SongPrep requires structure_json or lyrics for {path}")
        if backend == "musilingo" and not (target.get("caption") or "").strip():
            raise ConfigError(f"MusiLingo requires a caption or response target for {path}")
        if variant == "acestep_transcriber" and not target.get("lyrics"):
            raise ConfigError(f"ACE-Step Transcriber requires a lyrics target for {path}")
        if backend not in STRUCTURE_ANNOTATORS and not (target.get("caption") or target.get("lyrics")):
            raise ConfigError(f"Expected caption or lyrics for {path}")
        examples.append((path, target))
    if not examples:
        raise ConfigError("The music captioning CSV has no training rows.")
    return examples


def _fit_cpu(config, examples, update_metrics):
    import torch

    labels = list({json.dumps(label, sort_keys=True): label for _, label in examples}.values())
    settings = config.music_captioning
    features, targets = [], []
    for path, label in examples:
        for window in audio_windows(path, settings, config.trainer.backend):
            features.append(_features(path, window))
            targets.append(labels.index(label))
    x = torch.from_numpy(np.stack(features))
    y = torch.nn.functional.one_hot(torch.tensor(targets), len(labels)).float()
    rank = min(x.shape[1], config.lora.rank)
    scale = config.lora.alpha / rank
    generator = torch.Generator(device="cpu").manual_seed(config.eval.seed)
    left = torch.nn.Parameter(torch.randn(rank, x.shape[1], generator=generator) / x.shape[1] ** 0.5)
    right = torch.nn.Parameter(torch.zeros(len(labels), rank))
    optimizer = torch.optim.AdamW([left, right], lr=config.trainer.learning_rate)
    epochs = config.trainer.epochs
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(((x @ left.T) @ right.T) * scale, y)
        loss.backward()
        optimizer.step()
        update_metrics(epoch, epochs, {"global_step": epoch, "epoch": epoch, "loss": float(loss.detach())})
    return {**_identity(config), "labels": labels, "left": left.detach().tolist(),
            "right": right.detach().tolist(), "scale": scale}


def _cpu_captioner(config):
    adapter = config.eval.adapter_path
    if adapter is None:
        def describe(path, window):
            if config.trainer.backend in STRUCTURE_ANNOTATORS:
                return {"sections": [{"label": "unclassified", "start_sec": 0,
                                      "end_sec": (window.end - window.start) / window.rate}],
                        "engine": "cpu_reference"}
            _, rms, _, crossings, stereo, _ = _features(path, window)
            level = "Quiet" if rms < 0.07 else "Clear"
            texture = "bright" if crossings > 0.08 else "low-frequency"
            return {"caption": f"{level} {'stereo' if stereo else 'mono'} audio with {texture} content.",
                    "engine": "cpu_reference"}
        return describe

    weights, labels = read_cpu_adapter(adapter, identity=_identity(config))

    def predict(path, window):
        scores = weights @ _features(path, window)
        return {**labels[int(np.argmax(scores))], "engine": "cpu_projection", "scores": scores.tolist()}
    return predict


def read_cpu_adapter(path, *, identity=None):
    path = path / CPU_ADAPTER if path.is_dir() else path
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if identity and any(payload[key] != value for key, value in identity.items()):
            raise ValueError("adapter model mismatch")
        if payload["variant"] not in MODELS.get(payload["backend"], {}):
            raise ValueError("unknown adapter model")
        left, right = (np.asarray(payload[key], dtype=np.float32) for key in ("left", "right"))
        labels = payload["labels"]
        weights = (right @ left) * float(payload["scale"])
        if (weights.ndim != 2 or weights.shape != (len(labels), 6) or not labels
                or not all(isinstance(label, dict) for label in labels)
                or not np.isfinite(weights).all() or not np.any(weights)):
            raise ValueError("invalid projection")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ConfigError(f"Cannot load CPU music captioning adapter {path}: {exc}") from exc

    return weights, labels


def train_music_captioning(config, *, run_dir, log_event, update_metrics):
    examples = _examples(config)
    destination = run_dir / "final_adapter"
    if config.music_captioning.engine == "native":
        from arrietty.training.music_captioning_native import train_native

        train_native(config, examples, destination, update_metrics)
    else:
        adapter = _fit_cpu(config, examples, update_metrics)
        destination.mkdir(parents=True, exist_ok=True)
        write_json_atomic(destination / CPU_ADAPTER, adapter)
    log_event("info", "complete", "Saved music captioning adapter.", {"path": str(destination)})


def generate_music_captioning(config, *, run_dir, log_event, update_metrics):
    settings = config.music_captioning
    sources = (list(manifest_rows(config.dataset.manifest_csv, audio_dir=config.dataset.audio_dir))
               if settings.source_audio is None and config.dataset.manifest_csv
               else [(path, {}) for path in input_audio(settings.source_audio)])
    if not sources:
        raise ConfigError("The music captioning CSV has no audio rows.")
    if settings.engine == "native":
        from arrietty.training.music_captioning_native import (
            caption_load_precision, create_native_captioner, optimize_native_captioner,
        )

        captioner = create_native_captioner(config)
        with optimize_native_captioner(config, captioner, training=False) as session:
            requested = getattr(config.trainer, "quantization_mode", "none")
            applied = requested != "none" and getattr(session, "quantized_modules", 0) > 0
            precision = requested if applied else ("fp32" if config.trainer.backend == "songformer"
                                                   else caption_load_precision(config))
            _generate_captions(config, sources, captioner.annotate, run_dir, log_event, update_metrics, precision)
    else:
        _generate_captions(config, sources, _cpu_captioner(config), run_dir, log_event, update_metrics)


def _generate_captions(config, sources, annotate, run_dir, log_event, update_metrics, precision=None):
    settings = config.music_captioning
    output = config.eval.audio_output or run_dir / "samples"
    if output.suffix:
        output = output.parent / output.stem
    output.mkdir(parents=True, exist_ok=True)
    variant = config.trainer.model_variant
    backend = config.trainer.backend
    model_id = MODELS[backend][variant]
    if precision is None:
        precision = "fp32" if backend == "songformer" else settings.precision
    rows = []
    for index, (path, prior) in enumerate(sources, 1):
        identifier = f"{index:05d}-{path.stem}"
        windows = [{**window.times, "raw": annotate(path, window)}
                   for window in audio_windows(path, settings, backend)]
        if config.trainer.backend == "futga":
            for window in windows:
                raw = window["raw"]
                if isinstance(raw, str):
                    window["transitions"] = futga_annotation(
                        raw, window["end_sec"] - window["start_sec"],
                    )["transitions"]
                elif raw.get("transitions"):
                    window["transitions"] = raw["transitions"]
        annotation = normalize_annotations(windows, variant)
        if prior and backend in STRUCTURE_ANNOTATORS:
            annotation = enrich_annotation(prior, annotation)
        row = {**prior, "id": prior.get("id") or identifier,
               "audio_path": str(path.resolve()), "model_id": model_id}
        for key, value in annotation.items():
            measured = key in {"bpm", "key"} and "f0_hz" in prior and prior.get(key)
            if key not in row or (value != "" and not measured):
                row[key] = value
        if row.get("lyrics_path"):
            manifest_parent = config.dataset.audio_dir or config.dataset.manifest_csv.parent
            row["lyrics_path"] = str((manifest_parent / row["lyrics_path"]).resolve())
        if config.trainer.backend == "tempo_rl_music":
            for window in windows:
                spans = decode_annotation(window["raw"], variant).get("timestamped_spans", [])
                if spans:
                    window["timestamped_spans"] = spans
        sidecar = output / f"{identifier}{SIDECAR_SUFFIX}"
        write_json_atomic(sidecar, {"version": 1, "engine": settings.engine, "variant": variant,
                                   "precision": precision, "annotation": row, "windows": windows})
        log_event("info", "sample", "Wrote music caption sidecar.", {"path": str(sidecar)})
        rows.append(row)
        update_metrics(index, len(sources), {"global_step": index})
    manifest = output / MANIFEST_NAME
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        fields = [*MANIFEST_COLUMNS, *sorted({key for row in rows for key in row} - set(MANIFEST_COLUMNS))]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    log_event("info", "sample", "Wrote music caption manifest.", {"path": str(manifest)})
