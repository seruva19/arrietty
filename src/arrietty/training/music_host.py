"""Run-owned dataset, review and candidate artifacts outside the vendor runtimes."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, replace
from pathlib import Path

from arrietty.config_base import ConfigError


def training_directory(run_dir, backend):
    """Keep earlier materializations outside the directory scanned by the trainer."""
    from tempfile import mkdtemp

    target = Path(run_dir) / backend / "dataset"
    target.mkdir(parents=True, exist_ok=True)
    if any(target.iterdir()):
        return Path(mkdtemp(prefix="dataset-", dir=target.parent))
    return target


def prepare_dataset(config, run_dir):
    section = getattr(config, getattr(config.trainer, "backend", ""), None)
    if not getattr(section, "dataset_prep_enabled", False):
        return config
    import soundfile as sf
    from arrietty.configs.music_policies import HostPreparation
    from arrietty.training.music_dataset_prep import prepare_music_dataset
    from arrietty.training.rewards import _audio

    dataset = config.dataset
    manifest = dataset.manifest_csv
    if not manifest:
        raise ConfigError("Host dataset preparation requires dataset.manifest_csv")
    caption = getattr(section, "prompt_column", getattr(section, "caption_column", dataset.caption_column))
    settings = {key: getattr(section, key) for key in asdict(HostPreparation())}
    if dataset.max_duration is not None:
        if dataset.max_duration < settings["min_chunk_seconds"]:
            raise ConfigError("dataset.max_duration must cover min_chunk_seconds")
        settings["chunk_duration_seconds"] = min(dataset.max_duration, settings["chunk_duration_seconds"])
    held_out = []
    original_columns = []
    options = HostPreparation(**settings)
    generated = {"id", "split", "audio_path", "lyrics_path", "lyrics", "caption", caption,
                 "duration_sec", "duration_seconds", "seconds_start", "seconds_total", "lufs", "quality_score"}

    def sources(_output):
        with manifest.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            original_columns.extend(reader.fieldnames or [])
            for row in reader:
                audio = ((dataset.audio_dir or manifest.parent) / row["audio_path"]).resolve()
                for key, value in row.items():
                    if key and key != "audio_path" and key.endswith("_path") and value:
                        row[key] = str((manifest.parent / value).resolve())
                if (row.get("split") or "").strip() not in ("", "train"):
                    duration = (row.get("duration_sec") or "").strip() or (row.get("duration_seconds") or "").strip()
                    held_out.append({**row, "audio_path": str(audio), "id": (row.get("id") or "").strip() or audio.stem,
                                     "duration_sec": float(duration) if duration else sf.info(audio).duration})
                    continue
                lyrics = row.get("lyrics") or ""
                if row.get("lyrics_path"):
                    lyrics = Path(row["lyrics_path"]).read_text(encoding="utf-8-sig")
                prompt = row.get(caption) or row.get("caption") or ""
                if config.trainer.backend == "stable_audio3":
                    from arrietty.training.stable_audio3 import _prompt_for_row

                    # The vendor handoff applies custom tags and case normalization later.
                    prompt = _prompt_for_row(replace(config, dataset=replace(dataset, custom_tag="")), row)
                conditioning = {k: v for k, v in row.items() if k and k not in generated and v}
                yield audio, prompt, lyrics, 0.0, None, conditioning

    path = prepare_music_dataset(options, run_dir=run_dir, sources=sources, settings=settings,
                                 seed=config.eval.seed, source_manifests=[manifest], load_audio=_audio)
    # The canonical vendor handoff also needs stable IDs and lyric sidecars.
    target = path.with_name("training.csv")
    with path.open(encoding="utf-8-sig", newline="") as source, target.open("w", encoding="utf-8", newline="") as out:
        reader = csv.DictReader(source)
        columns = list(dict.fromkeys([*reader.fieldnames, *original_columns, caption, "id", "split", "lyrics_path", "duration_sec"]))
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        for row in reader:
            audio = path.parent / row["audio_path"]
            row.update(id=audio.stem, audio_path=str(audio), split="train", duration_sec=row["duration_seconds"])
            row[caption] = row["caption"]
            if row["lyrics"]:
                text = audio.with_suffix(".lyrics.txt")
                text.write_text(row["lyrics"], encoding="utf-8")
                row["lyrics_path"] = str(text)
            writer.writerow(row)
        writer.writerows(held_out)
    return replace(config, dataset=replace(dataset, manifest_csv=target, audio_dir=target.parent, dataset_json=None))


def _local_pair(pair, root):
    import shutil
    from hashlib import sha256

    def local(source):
        source = Path(source).resolve()
        if source.is_relative_to(root.resolve()):
            return source
        directory = root.resolve() / "preference_audio"
        directory.mkdir(parents=True, exist_ok=True)
        digest = sha256(str(source).encode())
        with source.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        destination = directory / (digest.hexdigest() + source.suffix)
        if not destination.exists():
            shutil.copyfile(source, destination)
        return destination

    return replace(pair, chosen_audio=local(pair.chosen_audio), rejected_audio=local(pair.rejected_audio))


def export_reviews(config, run_dir):
    policy = getattr(config, "preference_rl", None)
    if not policy or not policy.preference_rl_enabled:
        return
    from arrietty.training.preference_io import load_preference_dataset, write_preference_pairs

    rows = load_preference_dataset(policy.preference_dataset_path, reviews_dir=policy.reviews_dir,
                                   preference_source=policy.preference_source, human_pair_weight=1, require_prompt=False,
                                   scorer=config.reward_scorer.scorer() if config.reward_scorer else None)
    if any(not hasattr(row, "chosen_audio") for row in rows):
        raise ConfigError("Vendor review export requires paired decisions")
    write_preference_pairs([_local_pair(row, Path(run_dir)) for row in rows], Path(run_dir) / "review_preferences.jsonl")


def rank_candidates(config, run_dir, outputs):
    """Rank one prompt without renaming media referenced by Studio decisions."""
    from arrietty.training.artifact_index import _AUDIO_SUFFIXES
    from arrietty.training.preference_io import PreferencePair, raw_preference_scores, score_for_preference, write_preference_pairs
    from arrietty.training.rewards import CompositeRewardScorer, reward_lyrics, reward_prompt

    audio = [entry for entry in outputs if entry["status"] == "generated"
             and Path(entry["path"]).suffix.lower() in _AUDIO_SUFFIXES]
    if len(audio) < 2:
        raise ConfigError("Reranking requires at least two generated audio candidates")
    scorer = CompositeRewardScorer(getattr(config, "reward_scorer", None))
    prompt = reward_prompt(config)
    lyrics = reward_lyrics(config)
    results = score_for_preference(scorer, [row["path"] for row in audio], prompt=prompt, lyrics=lyrics)
    for entry, result in zip(audio, results, strict=True):
        entry["reward"] = asdict(result)
    audio.sort(key=lambda entry: entry["reward"]["score"], reverse=True)
    for rank, entry in enumerate(audio, 1):
        entry["reward_rank"] = rank
    root = Path(run_dir)
    (root / "candidate_ranking.json").write_text(json.dumps(audio, indent=2, default=str), encoding="utf-8")
    best, worst = audio[0], audio[-1]
    ranked = sorted(results, key=lambda result: result.score, reverse=True)
    scores = raw_preference_scores(ranked[0], ranked[-1])
    if scores and prompt:
        high, low = scores
        pair = PreferencePair(prompt, lyrics, Path(best["path"]).resolve(), Path(worst["path"]).resolve(),
                              high, low, weight=high - low, source="auto")
        pair = _local_pair(pair, root)
        write_preference_pairs([pair], root / "candidate_preferences.jsonl", append_unique=True)
    return best["path"]


def candidate_files(path):
    from arrietty.training.artifact_index import _AUDIO_SUFFIXES

    files = path.rglob("*") if path.is_dir() else [path]
    return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in files
            if p.suffix.lower() in _AUDIO_SUFFIXES and p.is_file() and not p.is_symlink()}
