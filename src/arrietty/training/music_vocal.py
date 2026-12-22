"""Native voice adapters and masked flow objectives shared by vocal trainers."""

from __future__ import annotations

import json
from pathlib import Path

from arrietty.config_base import ConfigError
from arrietty.training import music_ar
from arrietty.training.music_flow import has_stack as has_stack, native_requested


def enabled(config):
    selected = getattr(getattr(config, "trainer", None), "optimizer_type", "")
    export = getattr(getattr(config, "multilora_stack", None), "multilora_export_path", None)
    return native_requested(config) or selected in ("muon", "came", "prodigy") or bool(export)


def optimizer(model, config, parameters, **options):
    import torch

    if enabled(config):
        from arrietty.training.lora_utils import configured_optimizer

        return configured_optimizer(model, config, **options)
    return torch.optim.AdamW(parameters, lr=config.trainer.learning_rate, weight_decay=config.trainer.weight_decay, **options)


def stack(model, config, base_hash=None):
    from arrietty.training.lora_utils import inference_stack

    target = "lm" if getattr(config.trainer, "backend", None) == "prompt_singer" else "dit"
    return inference_stack(model, config, target, base_hash=base_hash)


def save(model, config, path, average, legacy, *, final: bool = True, **metadata):
    """Include the trained voice at unit strength in the optional static export."""
    average.checkpoint(path, final=final)
    adapter = getattr(model, "_music_adapter", None)
    if adapter is None:
        return legacy()
    from arrietty.training.lora_utils import lora_state_dict

    adapter.metadata.update(metadata)
    adapter.save(model, path)
    policy = getattr(config, "multilora_stack", None)
    if final and policy and policy.multilora_export_path:
        from dataclasses import replace
        from arrietty.configs.music_policies import MultiLoraSlot

        slots = (MultiLoraSlot(path), *policy.multilora_slots)
        config = replace(config, multilora_stack=replace(policy, multilora_slots=slots))
        with stack(model, config, metadata.get("base_sha256")):
            pass
    return len(lora_state_dict(model))


def load(model, config, legacy, base_hash=None):
    path = config.eval.adapter_path
    if path is None:
        return None
    root = Path(path)
    if root.is_file():
        root = root.parent
    if not music_ar.native_file(root) and music_ar.native_file(root / "final_adapter"):
        root /= "final_adapter"
    if not music_ar.native_file(root):
        return legacy(path)
    if base_hash and json.loads((root / "adapter_config.json").read_text(encoding="utf-8")).get("base_sha256") != base_hash:
        raise ConfigError("DiffSinger adapter base mismatch")
    music_ar.load(model, config, root)
    return root


class VocalFlow:
    def __init__(self, config, decoder=None):
        self.options = getattr(config, "vocal_options", None)
        if self.options and self.options.audio_loss_weight and decoder is None:
            raise ConfigError("Vocal audio loss requires a decoder")
        self.decoder = decoder
        self.metrics = None
        if self.options and self.options.timestep_metrics:
            from arrietty.training.flow_losses import TimestepMetrics

            self.metrics = TimestepMetrics()

    def values(self):
        return self.metrics.values() if self.metrics else {}

    def time(self, device, count=1, dtype=None):
        import torch

        opts = self.options
        if not opts or (
            opts.timestep_sampling == "uniform"
            and opts.timestep_mode == "continuous"
            and not opts.num_timestep_buckets
            and opts.flow_shift == 1
        ):
            return torch.rand(count, device=device, dtype=dtype)
        from arrietty.training.flow_losses import sample_timestep

        return torch.cat([sample_timestep(opts, device, index=i) for i in range(count)]).to(dtype=dtype)

    def loss(self, base, time, velocity, estimate, clean):
        """One masked span, [frames, channels]. Pool local windows even for single-clip steps."""
        import torch
        from arrietty.training.flow_losses import apply_min_snr_weight, dispersive_loss, stereo_mrstft_loss

        opts = self.options
        if self.metrics:
            self.metrics.add(time, base)
        if getattr(opts, "min_snr_gamma", 0):
            base = apply_min_snr_weight(base, time, opts.min_snr_gamma)
        if opts.dispersive_weight:
            windows = torch.stack([x.mean(0) for x in velocity.chunk(8)])
            base = base + opts.dispersive_weight * dispersive_loss(windows)
        if opts.audio_loss_weight:
            def decode(x):
                audio = self.decoder(x.T.unsqueeze(0).float())
                if audio.ndim == 2:
                    audio = audio.unsqueeze(1)
                if x.requires_grad and not audio.requires_grad:
                    raise ConfigError("Vocal audio loss needs a differentiable decoder")
                return audio.expand(-1, 2, -1)

            base = base + opts.audio_loss_weight * stereo_mrstft_loss(estimate, clean, time, t_max=1.01, decoder=decode)
        return base

    def seed_loss(self, cfm, mel, lengths, prompts, condition, style):
        """Mirror upstream CFM prompt masking and per-item criterion for custom draws."""
        import torch

        time = self.time(mel.device, len(mel), mel.dtype)
        noise = torch.randn_like(mel)
        target = mel - (1 - cfm.sigma_min) * noise
        mixed = noise + time[:, None, None] * target
        prompt = torch.zeros_like(mel)
        for i, size in enumerate(prompts):
            prompt[i, :, :size] = mel[i, :, :size]
            mixed[i, :, :size] = 0
            if cfm.zero_prompt_speech_token:
                condition[i, :size, :] = 0
        pred = cfm.estimator(mixed, prompt, lengths, time, style, condition, prompts)
        losses = []
        for i, (start, end) in enumerate(zip(prompts, lengths)):
            v = pred[i, :, start:end]
            expected = target[i, :, start:end]
            clean = mel[i, :, start:end]
            losses.append(self.loss(cfm.criterion(v, expected), time[i], v.T, (clean + v - expected).T, clean.T))
        return torch.stack(losses).mean()


def flow_enabled(config):
    opts = getattr(config, "vocal_options", None)
    return opts and (opts.timestep_metrics or opts.audio_loss_weight or opts.dispersive_weight
                     or opts.timestep_sampling != "uniform" or opts.timestep_mode != "continuous"
                     or opts.num_timestep_buckets > 0 or opts.min_snr_gamma > 0 or opts.flow_shift != 1)


def _slice_score(columns, durations, start, end):
    """Intersect aligned phone and note columns with a source time range."""
    values = [column.split() for column in columns]
    cursor = 0.0
    rows = []
    for row in zip(*values, strict=True):
        stop = cursor + float(row[durations])
        width = min(end, stop) - max(start, cursor)
        if width > 1e-7:
            item = list(row)
            if durations == 3:
                item[2] = str(float(row[2]) * width / float(row[3]))
            item[durations] = str(width)
            rows.append(item)
        cursor = stop
    if not rows:
        raise ConfigError("Prepared clip falls outside its phone alignment")
    return [" ".join(column) for column in zip(*rows)]


def prepare(config, run_dir):
    """Stage run-local CSV or OpenCpop inputs before the original backend loaders."""
    opts = getattr(config, "vocal_options", None)
    if not opts or not (opts.trim_silence or opts.normalize_loudness or opts.align_lrc):
        return config
    import csv
    from dataclasses import replace
    import soundfile as sf
    from arrietty.training.music_dataset_prep import RATE, vocal_chunks

    backend = config.trainer.backend
    section = getattr(config, backend)
    root = Path(run_dir).resolve() / "prepared_vocals"
    audio = root / "wavs"
    audio.mkdir(parents=True, exist_ok=True)
    if backend == "diffsinger":
        source = section.raw_data_dir
        output = []
        for line in (source / "transcriptions.txt").read_text(encoding="utf-8-sig").splitlines():
            key, text, *score = line.split("|")
            if not key or Path(key).name != key:
                raise ConfigError("Expected an OpenCpop recording ID")
            chunks = vocal_chunks(source / "wavs" / f"{key}.wav", opts)
            for part, (chunk, start, end, cues) in enumerate(chunks):
                # The release derives split membership from the recording prefix.
                name = f"{key}_{part}" if part else key
                fields = _slice_score(score, 3, start, end) if opts.trim_silence or opts.align_lrc else score
                sf.write(audio / f"{name}.wav", chunk.numpy().T, RATE, subtype="FLOAT")
                output.append("|".join([name, "".join(line for _, line in cues) or text, *fields]))
        (root / "transcriptions.txt").write_text("\n".join(output) + "\n", encoding="utf-8")
        return replace(config, diffsinger=replace(section, raw_data_dir=root))

    manifest = config.dataset.manifest_csv
    target = root / "manifest.csv"
    with manifest.open(encoding="utf-8-sig", newline="") as src, target.open("w", encoding="utf-8", newline="") as dst:
        reader = csv.DictReader(src)
        fields = list(reader.fieldnames or [])
        if opts.align_lrc and backend.startswith("yingmusic"):
            fields.append(section.lyrics_column)
            if backend == "yingmusic_singer":
                fields.append(section.line_starts_column)
        writer = csv.DictWriter(dst, fieldnames=list(dict.fromkeys(fields)))
        writer.writeheader()
        for index, row in enumerate(reader):
            path = manifest.parent / row[section.audio_column]
            if not path.is_file() and config.dataset.audio_dir:
                path = config.dataset.audio_dir / row[section.audio_column]
            for part, (chunk, start, end, cues) in enumerate(vocal_chunks(path, opts)):
                dest = audio / f"{index}-{part}.wav"
                item = {**row, section.audio_column: str(dest)}
                if backend == "prompt_singer" and (opts.trim_silence or opts.align_lrc):
                    keys = section.phones_column, section.phone_durations_column
                    item.update(zip(keys, _slice_score([row[k] for k in keys], 1, start, end)))
                if backend.startswith("yingmusic") and opts.align_lrc:
                    if not cues:
                        continue
                    sep = "|" if backend == "yingmusic_singer" else " "
                    item[section.lyrics_column] = sep.join(line for _, line in cues)
                if backend == "yingmusic_singer":
                    key = section.line_starts_column
                    if cues:
                        item[key] = " ".join(str(stamp) for stamp, _ in cues)
                    elif opts.trim_silence:
                        from arrietty.training.yingmusic_singer_data import parse_lines

                        lines, starts = parse_lines(row[section.lyrics_column], row[key], str(path))
                        active = [(line, max(0, stamp - start)) for i, (line, stamp) in enumerate(zip(lines, starts))
                                  if stamp < end and (i == len(starts) - 1 or starts[i + 1] > start)]
                        item[section.lyrics_column] = "|".join(line for line, _ in active)
                        item[key] = " ".join(str(stamp) for _, stamp in active)
                sf.write(dest, chunk.numpy().T, RATE, subtype="FLOAT")
                writer.writerow(item)
    return replace(config, dataset=replace(config.dataset, manifest_csv=target))
