"""Managed execution of Studio CPU audio stages."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from arrietty import audio_dsp, audio_dsp_fx, graph_control_flow
from arrietty.artifact_contracts import AnnotationRef, AudioRef, Provenance
from arrietty.config_base import ConfigError
from arrietty.data.audio_collection import collection_rows, finalize_collection, validate_collection, write_collection
from arrietty.graph_execution import AudioUtilityPlan


def _json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def _source_rows(params, upstream):
    if isinstance(upstream, AnnotationRef):
        return list(collection_rows(Path(upstream.path)))
    path = Path(upstream.path if isinstance(upstream, AudioRef) else params["path"])
    return [{"id": path.stem, "audio_path": str(path)}]


def _audio_reference(path, provenance):
    try:
        info = sf.info(path)
    except (OSError, sf.LibsndfileError) as exc:
        raise ConfigError(f"Cannot read audio header {path}: {exc}") from exc
    return AudioRef(path=str(path), sample_rate_hz=info.samplerate, channels=info.channels, provenance=provenance)


def _analysis_audio(samples, rate):
    from scipy.signal import resample_poly

    if samples.shape[1] > 2:
        raise ConfigError("Music analysis requires mono or stereo audio")
    if rate == 48000:
        return samples.T
    factor = math.gcd(rate, 48000)
    return resample_poly(samples.T, 48000 // factor, rate // factor, axis=-1)


def _music_metrics(samples, rate, params):
    keys = ("estimate_bpm", "estimate_key", "integrated_lufs", "true_peak")
    enrich = params.get("enrich_metadata")
    if not enrich and not any(params.get(key) for key in keys):
        return {}
    from arrietty.training import music_dataset_prep as prep

    wave = _analysis_audio(samples, rate)
    metrics = {}
    if enrich or params.get("estimate_bpm"):
        _, flux = prep.analyze_frames(np.broadcast_to(wave, (2, wave.shape[-1])))
        metrics["bpm"] = prep.estimate_bpm(flux) or None
    if enrich or params.get("estimate_key"):
        key = prep.estimate_key(wave)
        metrics["key"] = key if key != "unknown" else None
    if enrich or params.get("integrated_lufs"):
        level = prep.integrated_lufs(wave)
        metrics["integrated_lufs"] = metrics["lufs"] = level if math.isfinite(level) else None
    if enrich or params.get("true_peak"):
        peak = prep.true_peak(samples.T)
        metrics["true_peak"] = peak
        metrics["true_peak_db"] = 20 * math.log10(peak) if peak else None
    return metrics


def _timed_lyrics(params, row):
    from arrietty.training.music_dataset_prep import lrc_timestamps

    source = params.get("lrc_path") or row.get("lyrics_path")
    if not source or Path(source).suffix.lower() != ".lrc":
        if params.get("lrc_sync") or params.get("lrc_path"):
            raise ConfigError("Timed slicing requires an LRC file")
        return None
    text = Path(source).read_text(encoding="utf-8-sig")
    times = lrc_timestamps(text)
    if not times:
        raise ConfigError("LRC file has no timed lyrics")
    return str(source), text, times


def _align_row(row, lrc):
    if lrc:
        from arrietty.training.music_dataset_prep import _chunk_lyrics

        source, text, _ = lrc
        start = float(row.get("start_sec") or 0)
        end = float(row.get("end_sec") or start + float(row["duration_sec"]))
        row.update(lyrics_path=source, lyrics=_chunk_lyrics(text, start, end, True, "omit", source),
                   lyrics_start_sec=start, lyrics_end_sec=end)


def _postprocess(samples, rate, params, index):
    mode = params.get("loudness_mode", "default")
    flip, gain = params.get("phase_flip_prob", 0), params.get("random_gain_db", 0)
    if mode == "bs1770":
        from arrietty.training import music_dataset_prep as prep

        faded = audio_dsp.apply_fades(samples, rate, params["fade_in_sec"], params["fade_out_sec"])
        level = prep.integrated_lufs(_analysis_audio(faded, rate))
        ceiling = params.get("true_peak_db", -1.0)
        processed = prep.normalize_loudness(
            faded.T, params.get("target_lufs", -14), ceiling, level=level
        ).numpy().T if math.isfinite(level) else faded
    else:
        ceiling = params["peak_limit_dbtp"]
        processed = audio_dsp.postprocess(samples, rate, **{key: params[key] for key in
                                          ("target_lufs", "peak_limit_dbtp", "fade_in_sec", "fade_out_sec")})
    if flip or gain:
        import torch
        from arrietty.training import music_dataset_prep as prep

        rng = torch.Generator().manual_seed(params.get("augmentation_seed", 0) + index)
        augmented = prep.apply_safe_audio_augmentations(
            torch.as_tensor(processed.T), phase_flip_prob=flip, random_gain_db=gain, generator=rng,
        )
        processed = prep._limit(augmented, ceiling).numpy().T
    return processed


def execute_audio_utility(
    plan: AudioUtilityPlan,
    output: Path,
    upstream: AudioRef | AnnotationRef | None,
    provenance: Provenance,
    check_cancelled,
    *,
    upstream_inputs: list[tuple[Any, AudioRef | AnnotationRef]] | None = None,
    all_input_links: list[Any] | None = None,
) -> tuple[AnnotationRef, AudioRef | None, list[Path]]:
    kind = plan.node_type
    params = plan.params
    output.mkdir(parents=True, exist_ok=False)
    generated = []
    if kind == "graph_batch_map":
        annotation, audio, batch_artifacts, _rows, _errors = graph_control_flow.execute_batch_map(
            params, output, upstream, provenance, check_cancelled,
        )
        return annotation, audio, batch_artifacts
    if kind == "graph_if_switch":
        annotation, audio, switch_artifacts, _decision = graph_control_flow.execute_if_switch(
            params, output, upstream, provenance, check_cancelled,
        )
        return annotation, audio, switch_artifacts
    if kind in {"audio_reward_judge", "best_of_n_select"}:
        from dataclasses import asdict
        import json as _json_mod
        import hashlib as _hashlib
        import shutil as _shutil
        from arrietty.training import audio_metrics, preference_io, rewards as rewards_mod

        candidates: list[Path] = []
        source_ids: dict[int, str] = {}
        for _link, ref in list(upstream_inputs or []):
            if isinstance(ref, AudioRef) and ref.path:
                candidates.append(Path(ref.path))
        if not candidates and isinstance(upstream, AudioRef) and upstream.path:
            candidates.append(Path(upstream.path))
        elif not candidates and isinstance(upstream, AnnotationRef) and upstream.path:
            for item in collection_rows(Path(upstream.path)):
                raw_path = item.get("audio_path")
                if raw_path:
                    idx = len(candidates)
                    candidates.append(Path(raw_path))
                    raw_id = str(item.get("id") or "").strip()
                    if raw_id:
                        source_ids[idx] = raw_id
        if not candidates and params.get("path"):
            candidates.append(Path(str(params["path"])))
        if not candidates:
            raise ConfigError(f"{kind} received no audio candidates.")
        for cand in candidates:
            if not cand.is_file():
                raise ConfigError(f"Audio candidate not found: {cand}")

        raw_comps = str(params.get("reward_components") or "dsp_loudness,dsp_stereo,dsp_structure")
        comps = tuple(c.strip() for c in raw_comps.split(",") if c.strip())
        prompt = str(params.get("prompt") or (getattr(upstream, "prompt", "") if isinstance(upstream, AnnotationRef) else "") or "")
        lyrics = str(params.get("lyrics") or (getattr(upstream, "lyrics", "") if isinstance(upstream, AnnotationRef) else "") or "")
        rcfg = rewards_mod.RewardConfig(
            reward_components=comps,
            audiobox_chunk_seconds=params.get("audiobox_chunk_seconds", 30.0),
            eval_reward_components=tuple(
                key.strip() for key in str(params.get("eval_reward_components") or "").split(",") if key.strip()
            ),
            allow_circular_eval=params.get("allow_circular_eval", False),
            allow_non_commercial_rewards=params.get("allow_non_commercial_rewards", False),
        )
        scorer = rewards_mod.CompositeRewardScorer(rcfg)
        selection_strategy = str(params.get("selection_strategy") or "batch_rank").strip()
        search_receipt: dict[str, Any] | None = None
        if kind == "best_of_n_select" and selection_strategy == "sequential_best_of_n":
            from arrietty.training.inference_search import sequential_best_of_n

            nfe_per_cand = max(1, int(params.get("nfe_per_candidate", 16)))
            raw_budget = int(params.get("total_nfe_budget", 0))
            max_eval = len(candidates) if raw_budget <= 0 else max(1, min(len(candidates), raw_budget // nfe_per_cand))
            effective_budget = raw_budget if raw_budget > 0 else (max_eval * nfe_per_cand)
            scored_map: dict[int, Any] = {}
            cursor = 0

            def _gen_cand(_seed: int, _step_nfe: int) -> tuple[int, Path]:
                nonlocal cursor
                idx_now = cursor
                cursor += 1
                return idx_now, candidates[idx_now]

            def _verify_cand(item: tuple[int, Path]):
                idx_now, cand_path = item
                res_one = scorer.score([cand_path], prompt=prompt, lyrics=lyrics)[0]
                if res_one.breakdown:
                    w_list = [float(scorer.config.weights.get(k, 1.0)) for k in res_one.breakdown]
                    v_list = [float(res_one.breakdown[k]) for k in res_one.breakdown]
                    w_sum = sum(w_list)
                    raw_score = sum(v * w for v, w in zip(v_list, w_list)) / w_sum if w_sum > 0 else float(res_one.score)
                    res_one = rewards_mod.RewardResult(
                        score=raw_score,
                        breakdown=dict(res_one.breakdown),
                        normalized=dict(res_one.normalized),
                        diagnostics=dict(res_one.diagnostics),
                    )
                scored_map[idx_now] = res_one
                return res_one

            seq_res = sequential_best_of_n(
                _gen_cand,
                _verify_cand,
                seed=0,
                search_candidates=max_eval,
                baseline_steps=nfe_per_cand,
                baseline_candidates=max_eval,
                total_nfe_budget=effective_budget,
                verifier_fallback=bool(params.get("verifier_fallback", True)),
            )
            search_receipt = seq_res.as_dict()
            evaluated_indices = list(range(cursor))
            candidates = [candidates[i] for i in evaluated_indices]
            results = [
                scored_map.get(i)
                or rewards_mod.RewardResult(score=float("-inf"), breakdown={}, normalized={}, diagnostics={"fallback": True})
                for i in evaluated_indices
            ]
            evaluation, independence = rewards_mod.score_eval_audio_candidates(
                candidates, rcfg, prompt=prompt, lyrics=lyrics,
            )
            winner_local = seq_res.best_index if 0 <= seq_res.best_index < len(candidates) else 0
            order = [winner_local, *[i for i in sorted(range(len(results)), key=lambda i: results[i].score, reverse=True) if i != winner_local]]
        else:
            results = scorer.score(candidates, prompt=prompt, lyrics=lyrics)
            evaluation, independence = rewards_mod.score_eval_audio_candidates(
                candidates, rcfg, prompt=prompt, lyrics=lyrics,
            )
            order = sorted(range(len(results)), key=lambda i: results[i].score, reverse=True)

        ranked_rows = []
        details = []
        for rank, idx in enumerate(order, 1):
            cand = candidates[idx]
            res = results[idx]
            stable_id = source_ids.get(idx) or f"cand-{_hashlib.sha256(str(cand).encode('utf-8')).hexdigest()[:12]}"
            ranked_rows.append({
                "id": stable_id,
                "audio_path": str(cand),
                "caption": prompt,
                "lyrics": lyrics,
                "reward_rank": str(rank),
                "reward_score": f"{res.score:.6f}",
                "reward_breakdown": _json_mod.dumps(res.breakdown, sort_keys=True),
            })
            details.append({
                "rank": rank,
                "path": str(cand),
                "score": res.score,
                "breakdown": res.breakdown,
                "normalized": res.normalized,
                "diagnostics": res.diagnostics,
                **({"eval_reward": asdict(evaluation[idx])} if evaluation else {}),
            })

        pref_pairs_count = 0
        if bool(params.get("emit_preference_pairs", True)) and len(candidates) >= 2:
            pairs = preference_io.build_auto_preference_pairs(
                candidates,
                prompt=prompt,
                lyrics=lyrics,
                scored_results=results,
                preference_min_margin=float(params.get("preference_min_margin", 0.05)),
                ranked_pairs=bool(params.get("ranked_pairs", False)) if kind == "best_of_n_select" else False,
            )
            pref_path = output / "auto_preferences.jsonl"
            with pref_path.open("w", encoding="utf-8") as fh:
                for pair in pairs:
                    payload = asdict(pair)
                    payload["chosen_audio"] = str(pair.chosen_audio)
                    payload["rejected_audio"] = str(pair.rejected_audio)
                    fh.write(_json_mod.dumps(payload) + "\n")
            pref_pairs_count = len(pairs)
            generated.append(pref_path)

        dist_metrics: dict[str, float] = {}
        ref_dir_raw = str(params.get("reference_dir") or "").strip() if kind == "audio_reward_judge" else ""
        if ref_dir_raw:
            ref_dir = Path(ref_dir_raw)
            ref_files = sorted(p for p in ref_dir.iterdir() if p.is_file() and p.suffix.lower() in {".wav", ".flac", ".ogg", ".mp3"}) if ref_dir.is_dir() else []
            if ref_files:
                ref_waves = [audio_dsp.read_audio(p)[0] for p in ref_files]
                gen_waves = [audio_dsp.read_audio(p)[0] for p in candidates]
                ref_emb = audio_metrics.extract_spectral_embeddings(ref_waves)
                gen_emb = audio_metrics.extract_spectral_embeddings(gen_waves)
                dist_metrics = audio_metrics.distribution_metrics(ref_emb, gen_emb)

        winner_path = candidates[order[0]]
        selected_path = winner_path
        if kind == "best_of_n_select":
            selected_path = output / f"best{winner_path.suffix or '.wav'}"
            _shutil.copy2(winner_path, selected_path)
            generated.append(selected_path)

        report_name = "selection_report.json" if kind == "best_of_n_select" else "reward_report.json"
        report_path = output / report_name
        _json(report_path, {
            "kind": kind,
            "prompt": prompt,
            "components": list(comps),
            "eval_independence": independence,
            "winner": str(winner_path),
            "selected_file": str(selected_path),
            "preference_pairs": pref_pairs_count,
            "distribution_metrics": dist_metrics,
            **({"inference_search": search_receipt} if search_receipt is not None else {}),
            "candidates": details,
        })
        generated.append(report_path)
        manifest = output / "manifest.csv"
        write_collection(manifest, ranked_rows)
        generated.append(manifest)
        annotation = AnnotationRef(
            path=str(manifest), row_count=len(ranked_rows), provenance=provenance, prompt=prompt, lyrics=lyrics,
        )
        audio = _audio_reference(selected_path, provenance)
        return annotation, audio, generated
    if kind == "audio_stem_mixer":
        resolved = list(upstream_inputs or [])
        if not resolved and isinstance(upstream, AudioRef):
            resolved = [(None, upstream)]
        if not resolved:
            raise ConfigError("Stem Mixer received no audio inputs.")
        # Precompute stable bus identities from the full link list before any conditional skip filtering,
        # so skipping an upstream branch never renumbers `audio_2` into `audio`.
        stable_bus_names: dict[int, str] = {}
        if all_input_links:
            pre_counts: dict[str, int] = {}
            for full_link in all_input_links:
                bus_key = str(getattr(full_link, "target_port", "audio") or "audio")
                pre_counts[bus_key] = pre_counts.get(bus_key, 0) + 1
                stable_bus_names[id(full_link)] = (
                    bus_key if pre_counts[bus_key] == 1 else f"{bus_key}_{pre_counts[bus_key]}"
                )
        stems_payload = []
        bus_counts: dict[str, int] = {}
        for link, ref in resolved:
            check_cancelled()
            if not isinstance(ref, AudioRef) or not ref.path:
                raise ConfigError("Stem Mixer requires audio inputs.")
            bus = str(getattr(link, "target_port", "audio") or "audio")
            source_port = str(getattr(link, "source_port", "audio") or "audio")
            source_node = str(getattr(link, "source", "") or "") or None
            if link is not None and id(link) in stable_bus_names:
                stem_name = stable_bus_names[id(link)]
            else:
                bus_counts[bus] = bus_counts.get(bus, 0) + 1
                stem_name = bus if bus_counts[bus] == 1 else f"{bus}_{bus_counts[bus]}"
            samples, rate = audio_dsp.read_audio(Path(ref.path))

            def _bus_param(suffix: str, default: Any) -> Any:
                if f"{stem_name}{suffix}" in params:
                    return params[f"{stem_name}{suffix}"]
                return params.get(f"{bus}{suffix}", default)

            stems_payload.append({
                "name": stem_name,
                "bus": bus,
                "source_port": source_port,
                "source_node": source_node,
                "source_path": str(Path(ref.path).resolve()),
                "artifact_id": getattr(ref, "artifact_id", None),
                "samples": samples,
                "rate": rate,
                "gain_db": float(_bus_param("_gain_db", 0.0)),
                "pan": float(_bus_param("_pan", 0.0)),
                "mute": bool(_bus_param("_mute", False)),
                "solo": bool(_bus_param("_solo", False)),
                "invert_phase": bool(_bus_param("_invert_phase", False)),
            })
        target_channels = 1 if params.get("target_channels") == "mono" else 2
        normalize_lufs = float(params["target_lufs"]) if params.get("normalize_lufs") else None
        mixed, rate, report = audio_dsp.mix_stems(
            stems_payload,
            target_sample_rate=int(params.get("target_sample_rate", 0)),
            target_channels=target_channels,
            peak_limit_dbtp=float(params.get("peak_limit_dbtp", -1.0)),
            normalize_lufs=normalize_lufs,
            align_mode=str(params.get("align_mode", "pad_longest")),
        )
        check_cancelled()
        target = output / f"mix.{params['format']}"
        audio_dsp.write_audio(target, mixed, rate)
        report["mix_file"] = target.name
        report_path = output / "mix.report.json"
        _json(report_path, report)
        visual_path = output / "mix.visual.json"
        _json(visual_path, audio_dsp.inspect_audio_visual(mixed, rate))
        generated.extend((target, report_path, visual_path))
        rows = [{
            "id": "mix",
            "audio_path": str(target),
            "duration_sec": report["duration_sec"],
            "integrated_lufs": report["integrated_lufs"],
            "true_peak_dbtp": report["true_peak_dbtp"],
        }]
    elif kind == "audio_edit_stitch":
        resolved = list(upstream_inputs or [])
        if not resolved and upstream is not None:
            resolved = [(None, upstream)]
        clip_paths: list[Path] = []
        if resolved:
            for _link, ref in resolved:
                check_cancelled()
                if isinstance(ref, AnnotationRef):
                    for crow in collection_rows(Path(ref.path)):
                        check_cancelled()
                        clip_paths.append(Path(crow["audio_path"]))
                elif isinstance(ref, AudioRef) and ref.path:
                    clip_paths.append(Path(ref.path))
        elif params.get("path"):
            clip_paths.append(Path(params["path"]))
        if not clip_paths:
            raise ConfigError("Audio Edit/Stitch received no audio inputs.")
        max_samples = int(getattr(audio_dsp, "MAX_SAMPLES", 240_000_000))
        total_input_samples = 0
        for cpath in clip_paths:
            check_cancelled()
            info = sf.info(cpath)
            total_input_samples += int(info.frames) * max(1, int(info.channels))
            if total_input_samples > max_samples:
                raise ConfigError(
                    f"Audio Edit/Stitch aggregate input exceeds safe sample limit ({max_samples:,} samples)."
                )
        clips: list[tuple[np.ndarray, int]] = []
        for cpath in clip_paths:
            check_cancelled()
            clips.append(audio_dsp.read_audio(cpath))
        stitched, rate, report = audio_dsp_fx.edit_stitch_audio(
            clips,
            trim_start_sec=float(params["trim_start_sec"]),
            trim_end_sec=float(params["trim_end_sec"]),
            crossfade_sec=float(params["crossfade_sec"]),
            loop_count=int(params["loop_count"]),
            seamless_loop=bool(params["seamless_loop"]),
            fade_in_sec=float(params["fade_in_sec"]),
            fade_out_sec=float(params["fade_out_sec"]),
        )
        check_cancelled()
        target = output / f"stitched.{params['format']}"
        audio_dsp.write_audio(target, stitched, rate)
        report["output_file"] = target.name
        report_path = output / "stitched.report.json"
        _json(report_path, report)
        visual_path = output / "stitched.visual.json"
        _json(visual_path, audio_dsp.inspect_audio_visual(stitched, rate))
        generated.extend((target, report_path, visual_path))
        rows = [{
            "id": "stitched",
            "audio_path": str(target),
            "duration_sec": report["duration_sec"],
            "input_clips": report["input_clips"],
        }]
    elif kind == "audio_export_bundle":
        resolved = list(upstream_inputs or [])
        if not resolved and upstream is not None:
            resolved = [(None, upstream)]
        tracks: list[dict[str, Any]] = []
        if resolved:
            for link, ref in resolved:
                check_cancelled()
                if isinstance(ref, AnnotationRef):
                    for crow in collection_rows(Path(ref.path)):
                        check_cancelled()
                        cpath = Path(crow["audio_path"])
                        tracks.append({"name": str(crow.get("id") or cpath.stem), "path": cpath})
                elif isinstance(ref, AudioRef) and ref.path:
                    rpath = Path(ref.path)
                    source_port = str(getattr(link, "source_port", "audio") or "audio")
                    source_node = str(getattr(link, "source", "") or "")
                    track_name = source_port if source_port != "audio" else (rpath.stem or source_node or "track")
                    tracks.append({"name": track_name, "path": rpath})
        elif params.get("path"):
            rpath = Path(params["path"])
            tracks.append({"name": rpath.stem, "path": rpath})
        if not tracks:
            raise ConfigError("Export Bundle received no audio inputs.")
        bundle_dir = output / "bundle"
        _first_file, zip_path, manifest_path, manifest = audio_dsp_fx.export_audio_bundle(
            tracks,
            bundle_dir,
            export_format=str(params["export_format"]),
            bitrate_kbps=int(params["bitrate_kbps"]),
            create_zip=bool(params["create_zip"]),
            bundle_name=str(params["bundle_name"]),
            check_cancelled=check_cancelled,
        )
        check_cancelled()
        rows = []
        for entry in manifest["tracks"]:
            exported_path = bundle_dir / entry["file"]
            generated.append(exported_path)
            rows.append({
                "id": entry["name"],
                "audio_path": str(exported_path),
                "duration_sec": entry["duration_sec"],
                "sample_rate_hz": entry["sample_rate_hz"],
                "channels": entry["channels"],
                "integrated_lufs": entry["integrated_lufs"],
                "true_peak_dbtp": entry["true_peak_dbtp"],
                "actual_format": entry["actual_format"],
                "fallback_used": entry["fallback_used"],
            })
        generated.append(manifest_path)
        if zip_path is not None:
            generated.append(zip_path)
    elif kind == "daw_project_export":
        import json as _std_json
        from arrietty.daw_export import (
            DawMarker,
            DawMidiTrack,
            DawProjectSpec,
            DawStemTrack,
            export_dawproject,
            export_reaper_rpp,
            validate_dawproject,
            validate_rpp,
        )

        resolved = list(upstream_inputs or [])
        if not resolved and upstream is not None:
            resolved = [(None, upstream)]
        stem_tracks: list[DawStemTrack] = []
        if resolved:
            for link, ref in resolved:
                check_cancelled()
                if isinstance(ref, AnnotationRef):
                    for crow in collection_rows(Path(ref.path)):
                        check_cancelled()
                        cpath = Path(crow["audio_path"])
                        stem_tracks.append(
                            DawStemTrack(name=str(crow.get("id") or cpath.stem), audio_path=cpath)
                        )
                elif isinstance(ref, AudioRef) and ref.path:
                    rpath = Path(ref.path)
                    source_port = str(getattr(link, "source_port", "audio") or "audio")
                    source_node = str(getattr(link, "source", "") or "")
                    track_name = source_port if source_port != "audio" else (rpath.stem or source_node or "track")
                    stem_tracks.append(DawStemTrack(name=track_name, audio_path=rpath))
        elif params.get("path"):
            rpath = Path(params["path"])
            stem_tracks.append(DawStemTrack(name=rpath.stem, audio_path=rpath))
        if not stem_tracks:
            raise ConfigError("DAW Project Export received no audio inputs.")

        midi_tracks: list[DawMidiTrack] = []
        raw_midi_text = str(params.get("midi_paths") or "").strip()
        if raw_midi_text:
            for raw_line in raw_midi_text.splitlines():
                mline = raw_line.strip()
                if mline:
                    mpath = Path(mline)
                    midi_tracks.append(DawMidiTrack(name=mpath.stem, midi_path=mpath))

        markers: list[DawMarker] = []
        raw_markers_text = str(params.get("markers_json") or "").strip()
        if raw_markers_text:
            try:
                parsed_markers = _std_json.loads(raw_markers_text)
            except Exception as exc:
                raise ConfigError(f"DAW Project Export markers_json is not valid JSON: {exc}") from exc
            if not isinstance(parsed_markers, list):
                raise ConfigError("DAW Project Export markers_json must be a JSON list.")
            for idx, item in enumerate(parsed_markers):
                if isinstance(item, dict):
                    markers.append(
                        DawMarker(
                            name=str(item.get("name") or f"Marker {idx + 1}"),
                            time_sec=float(item.get("time_sec", 0.0)),
                            color=str(item.get("color") or "#38bdf8"),
                        )
                    )

        title = str(params.get("title") or "Arrietty Project").strip() or "Arrietty Project"
        fmt = str(params.get("format") or "dawproject").strip().lower()
        spec = DawProjectSpec(
            title=title,
            artist=str(params.get("artist") or "").strip(),
            bpm=float(params.get("bpm", 120.0)),
            time_sig_num=int(params.get("time_sig_num", 4)),
            time_sig_den=int(params.get("time_sig_den", 4)),
            audio_tracks=tuple(stem_tracks),
            midi_tracks=tuple(midi_tracks),
            markers=tuple(markers),
        )
        slug = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in title.lower()).strip("-") or "arrietty-project"
        daw_dir = output / "daw_export"
        if fmt == "rpp":
            rpp_target = daw_dir / slug / f"{slug}.rpp"
            bundle_zip = bool(params.get("bundle_zip", False))
            exported = export_reaper_rpp(spec, rpp_target, bundle_zip=bundle_zip)
            validation = validate_rpp(rpp_target)
        else:
            daw_target = daw_dir / f"{slug}.dawproject"
            exported = export_dawproject(spec, daw_target)
            validation = validate_dawproject(exported)
        check_cancelled()
        generated.append(exported)
        report_path = daw_dir / "daw_export_report.json"
        _json(
            report_path,
            {
                "format": fmt,
                "output_path": str(exported),
                "validation": validation,
                "audio_tracks": [t.name for t in stem_tracks],
                "midi_tracks": [m.name for m in midi_tracks],
                "markers": len(markers),
            },
        )
        generated.append(report_path)
        rows = [
            {
                "id": track.name,
                "audio_path": str(track.audio_path),
                "daw_export_path": str(exported),
                "daw_format": fmt,
            }
            for track in stem_tracks
        ]
    elif kind == "audio_dataset_manifest":
        sources = [Path(path) for path in params["manifest_paths"]]
        if isinstance(upstream, AnnotationRef):
            sources.insert(0, Path(upstream.path))
        rows, preview = finalize_collection([row for path in sources for row in collection_rows(path)], params)
        if params.get("enrich_metadata") or params.get("lrc_path"):
            for row in rows:
                check_cancelled()
                samples, rate = audio_dsp.read_audio(Path(row["audio_path"]))
                row.update(_music_metrics(samples, rate, params))
                row["duration_sec"] = len(samples) / rate
                _align_row(row, _timed_lyrics(params, row))
        path = output / "manifest.dataset-validation.json"
        _json(path, preview)
        generated.append(path)
    else:
        rows = []
        for i, row in enumerate(_source_rows(params, upstream), 1):
            check_cancelled()
            path = Path(row["audio_path"])
            if kind == "audio_source":
                rows.append(row)
                continue
            samples, rate = audio_dsp.read_audio(path)
            base = f"{i:05d}"
            if kind == "audio_slicer":
                import json as _json_mod

                origin = float(row.get("start_sec") or 0)
                lrc = _timed_lyrics(params, row) if params.get("lrc_sync") or params.get("lrc_path") else None
                region_labels: list[str] = []
                raw_regions = params.get("regions_json")
                if raw_regions:
                    parsed_regions = _json_mod.loads(raw_regions) if isinstance(raw_regions, str) else raw_regions
                    items = parsed_regions.get("regions", parsed_regions) if isinstance(parsed_regions, dict) else parsed_regions
                    if not isinstance(items, list) or not items:
                        raise ConfigError("audio_slicer regions_json must contain a non-empty list of regions.")
                    ranges = []
                    for idx_r, reg in enumerate(items, 1):
                        if not isinstance(reg, dict):
                            raise ConfigError("Each region entry must be an object.")
                        r_start = float(reg["start_ns"]) / 1e9 if "start_ns" in reg else float(reg["start_sec"])
                        r_end = float(reg["end_ns"]) / 1e9 if "end_ns" in reg else float(reg["end_sec"])
                        lo = max(0, min(len(samples), round(r_start * rate)))
                        hi = max(0, min(len(samples), round(r_end * rate)))
                        if hi <= lo:
                            raise ConfigError(f"Region {idx_r} has empty or reversed bounds.")
                        ranges.append((lo, hi))
                        region_labels.append(str(reg.get("label") or reg.get("id") or f"region-{idx_r}"))
                else:
                    cues = [round((time - origin) * rate) for time in lrc[2]] if lrc else []
                    beats = None
                    if params.get("beat_aligned"):
                        from arrietty.training import music_dataset_prep as prep

                        wave = _analysis_audio(samples, rate)
                        _, flux = prep.analyze_frames(np.broadcast_to(wave, (2, wave.shape[-1])))
                        beats = np.rint(prep.spectral_onsets(flux) * (rate / prep.RATE)).astype(int)
                    ranges = audio_dsp.slice_ranges(
                        samples, rate, cues=cues, beats=beats,
                        **{key: params[key] for key in ("mode", "min_sec", "max_sec", "silence_db", "min_silence_sec")},
                    )
                for j, (lo, hi) in enumerate(ranges, 1):
                    check_cancelled()
                    target = output / f"{base}-{j:05d}.wav"
                    audio_dsp.write_audio(target, samples[lo:hi], rate, subtype="FLOAT")
                    generated.append(target)
                    row_entry = {**row, "id": f"{row['id']}-{j:05d}", "parent_id": row.get("parent_id") or row["id"],
                                 "audio_path": str(target), "source_audio_path": row.get("source_audio_path") or str(path),
                                 "start_sec": origin + lo / rate, "end_sec": origin + hi / rate,
                                 "duration_sec": (hi - lo) / rate}
                    if region_labels:
                        row_entry["region_label"] = region_labels[j - 1]
                    rows.append(row_entry)
                    _align_row(rows[-1], lrc)
                continue
            if kind == "audio_analyzer":
                metrics = audio_dsp.analyze(samples, rate)
                metrics.update(_music_metrics(samples, rate, params))
                target = output / f"{base}.analysis.json"
                _json(target, metrics)
                generated.append(target)
                row.update(metrics)
            elif kind == "audio_inspector":
                metrics = audio_dsp.inspect(samples, rate, params["silence_db"])
                target = output / f"{base}.inspection.json"
                _json(target, metrics)
                visual = audio_dsp.inspect_audio_visual(samples, rate, params["silence_db"])
                visual_target = output / f"{base}.visual.json"
                _json(visual_target, visual)
                image = output / f"{base}.inspection.svg"
                image.write_text(audio_dsp.inspection_svg(metrics), encoding="utf-8")
                generated.extend((target, visual_target, image))
            elif kind == "lyrics_aligner":
                from arrietty.lyrics_alignment import align, subtitle_text

                lyrics_path = params["lyrics_path"] or row.get("lyrics_path")
                text = Path(lyrics_path).read_text(encoding="utf-8-sig") if lyrics_path else (
                    params["lyrics"] or row.get("lyrics", "")
                )
                checkpoint = Path(params["whisper_checkpoint"]) if params["whisper_checkpoint"] else None
                cues = align(samples, rate, path, text, params["mode"], checkpoint)
                target = output / f"{base}.alignment.json"
                _json(target, {"cues": cues})
                generated.append(target)
                for suffix in ("lrc", "srt"):
                    target = output / f"{base}.{suffix}"
                    target.write_text(subtitle_text(cues, lrc=suffix == "lrc"), encoding="utf-8")
                    generated.append(target)
                    if suffix == "lrc":
                        row["lyrics_path"] = str(target)
                row["lyrics"] = "\n".join(cue["text"] for cue in cues)
            elif kind == "audio_postprocess":
                processed = _postprocess(samples, rate, params, i - 1)
                target = output / f"{base}.{params['format']}"
                audio_dsp.write_audio(target, processed, rate)
                generated.append(target)
                row["audio_path"] = str(target)
                row["duration_sec"] = len(samples) / rate
            elif kind == "audio_eq":
                processed, report = audio_dsp_fx.parametric_eq(
                    samples,
                    rate,
                    hpf_hz=float(params["hpf_hz"]),
                    lpf_hz=float(params["lpf_hz"]),
                    low_freq_hz=float(params["low_freq_hz"]),
                    low_gain_db=float(params["low_gain_db"]),
                    low_q=float(params["low_q"]),
                    mid1_freq_hz=float(params["mid1_freq_hz"]),
                    mid1_gain_db=float(params["mid1_gain_db"]),
                    mid1_q=float(params["mid1_q"]),
                    mid2_freq_hz=float(params["mid2_freq_hz"]),
                    mid2_gain_db=float(params["mid2_gain_db"]),
                    mid2_q=float(params["mid2_q"]),
                    high_freq_hz=float(params["high_freq_hz"]),
                    high_gain_db=float(params["high_gain_db"]),
                    high_q=float(params["high_q"]),
                    output_gain_db=float(params["output_gain_db"]),
                )
                target = output / f"{base}.{params['format']}"
                audio_dsp.write_audio(target, processed, rate)
                report_path = output / f"{base}.eq.json"
                _json(report_path, report)
                generated.extend((target, report_path))
                row["audio_path"] = str(target)
                row["duration_sec"] = report["duration_sec"]
                row["integrated_lufs"] = report["integrated_lufs"]
                row["true_peak_dbtp"] = report["true_peak_dbtp"]
            elif kind == "audio_dynamics":
                processed, report = audio_dsp_fx.dynamics_process(
                    samples,
                    rate,
                    threshold_db=float(params["threshold_db"]),
                    ratio=float(params["ratio"]),
                    knee_db=float(params["knee_db"]),
                    attack_ms=float(params["attack_ms"]),
                    release_ms=float(params["release_ms"]),
                    makeup_gain_db=float(params["makeup_gain_db"]),
                    limiter_enabled=bool(params["limiter_enabled"]),
                    peak_limit_dbtp=float(params["peak_limit_dbtp"]),
                    lookahead_ms=float(params["lookahead_ms"]),
                )
                target = output / f"{base}.{params['format']}"
                audio_dsp.write_audio(target, processed, rate)
                report_path = output / f"{base}.dynamics.json"
                _json(report_path, report)
                generated.extend((target, report_path))
                row["audio_path"] = str(target)
                row["duration_sec"] = report["duration_sec"]
                row["integrated_lufs"] = report["integrated_lufs"]
                row["true_peak_dbtp"] = report["true_peak_dbtp"]
                row["max_gain_reduction_db"] = report["max_gain_reduction_db"]
            elif kind == "audio_time_pitch":
                processed, report = audio_dsp_fx.time_pitch_process(
                    samples,
                    rate,
                    tempo_ratio=float(params["tempo_ratio"]),
                    pitch_semitones=float(params["pitch_semitones"]),
                )
                target = output / f"{base}.{params['format']}"
                audio_dsp.write_audio(target, processed, rate)
                report_path = output / f"{base}.time_pitch.json"
                _json(report_path, report)
                generated.extend((target, report_path))
                row["audio_path"] = str(target)
                row["duration_sec"] = report["output_duration_sec"]
            elif kind == "audio_mid_side":
                processed, report = audio_dsp_fx.mid_side_process(
                    samples,
                    rate,
                    mid_gain_db=float(params["mid_gain_db"]),
                    side_gain_db=float(params["side_gain_db"]),
                    stereo_width=float(params["stereo_width"]),
                    mono_bass_hz=float(params["mono_bass_hz"]),
                    output_gain_db=float(params["output_gain_db"]),
                )
                target = output / f"{base}.{params['format']}"
                audio_dsp.write_audio(target, processed, rate)
                report_path = output / f"{base}.mid_side.json"
                _json(report_path, report)
                generated.extend((target, report_path))
                row["audio_path"] = str(target)
                row["duration_sec"] = report["duration_sec"]
                row["stereo_correlation"] = report["stereo_correlation"]
            rows.append(row)
    if not rows:
        raise ConfigError(f"{kind} produced no audio rows.")
    manifest = output / "manifest.csv"
    write_collection(manifest, rows)
    if kind == "audio_dataset_manifest":
        try:
            validate_collection(manifest)
        except ConfigError:
            manifest.unlink()
            raise
    annotation = AnnotationRef(path=str(manifest), row_count=len(rows), provenance=provenance,
                               prompt=rows[0].get("caption") or "", lyrics=rows[0].get("lyrics") or "")
    audio = None
    if len(rows) == 1 and kind not in {"audio_slicer", "audio_dataset_manifest"}:
        try:
            audio = _audio_reference(Path(rows[0]["audio_path"]), provenance)
        except ConfigError:
            if kind in {"audio_export_bundle", "daw_project_export"}:
                audio = AudioRef(
                    path=str(rows[0]["audio_path"]),
                    sample_rate_hz=int(rows[0].get("sample_rate_hz") or 44100),
                    channels=int(rows[0].get("channels") or 2),
                    provenance=provenance,
                )
            else:
                raise
    return annotation, audio, [*generated, manifest]
