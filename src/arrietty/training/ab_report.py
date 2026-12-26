"""Offline Base vs Best Epoch LUFS A/B report generator and best-epoch selector."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import html
import io
import json
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import numpy as np
import soundfile as sf

from arrietty.config_base import ConfigError
from arrietty.training.audio_metrics import audible_delta_report, lufs_match_audio
from arrietty.training.verifiable_rewards import (
    PROVENANCE_ASR_TRANSCRIPT,
    MirTargetConstraints,
    compute_vocal_per,
    parse_mir_constraints_from_prompt,
    score_graded_mir,
)


@dataclass(frozen=True, slots=True)
class ABSamplePair:
    prompt: str
    seed: int
    base_audio: Path
    candidate_audio: Path
    label: str = ""
    metrics: Mapping[str, float] = field(default_factory=dict)
    lyrics: str = ""
    candidate_transcript: str | None = None
    transcript_provenance: str = PROVENANCE_ASR_TRANSCRIPT
    alignment_confidence: float | None = None


@dataclass(frozen=True, slots=True)
class EpochCandidate:
    epoch: int
    label: str
    pairs: tuple[ABSamplePair, ...]
    quality_score: float | None = None
    memorization_flagged: bool = False


@dataclass(frozen=True, slots=True)
class BestEpochSelection:
    best_epoch: int | None
    best_label: str | None
    verdict: str
    passed: bool
    mean_audible_delta_db: float
    max_audible_delta_db: float
    candidate_summaries: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True, slots=True)
class ABReportResult:
    html_path: Path
    json_path: Path
    verdict: str
    passed: bool
    audible_delta_db: float
    pair_reports: tuple[dict[str, Any], ...] = ()


def _load_stereo_audio(path: Path) -> tuple[np.ndarray, int]:
    audio_path = Path(path)
    if not audio_path.is_file():
        raise ConfigError(f"Audio file not found for A/B report: {audio_path}")
    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    # soundfile returns (N, C) -> transpose to (C, N)
    stereo = data.T.astype(np.float32, copy=False)
    if stereo.shape[0] == 1:
        stereo = np.repeat(stereo, 2, axis=0)
    elif stereo.shape[0] > 2:
        stereo = stereo[:2, :]
    return stereo, int(sr)


def _encode_wav_data_uri(stereo: np.ndarray, sample_rate: int) -> str:
    buf = io.BytesIO()
    sf.write(buf, stereo.T.astype(np.float32, copy=False), sample_rate, format="WAV", subtype="PCM_16")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{encoded}"


def _sanitize_slug(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
    return cleaned[:48] or fallback


def _safe_json_for_script(payload: Any) -> str:
    """Serialize JSON safe for embedding inside an inline <script> tag without XSS breakouts."""
    raw = json.dumps(payload, ensure_ascii=True, sort_keys=True)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def select_best_epoch(
    candidates: Sequence[EpochCandidate],
    *,
    target_lufs: float = -18.0,
    band_threshold_db: float = 1.5,
    peak_ceiling_db: float = -1.0,
) -> BestEpochSelection:
    """Select the highest-ranked epoch passing the LUFS audible-delta, peak, and memorization gates."""
    if not candidates:
        raise ConfigError("select_best_epoch requires at least one EpochCandidate")

    expected_keys: set[tuple[int, str]] | None = None
    candidate_summaries: list[dict[str, Any]] = []
    qualifying: list[tuple[EpochCandidate, dict[str, Any]]] = []

    for candidate in candidates:
        if not candidate.pairs:
            raise ConfigError(f"EpochCandidate {candidate.label!r} (epoch={candidate.epoch}) has no sample pairs")
        pair_keys = {(int(pair.seed), str(pair.prompt)) for pair in candidate.pairs}
        if expected_keys is None:
            expected_keys = pair_keys
        elif pair_keys != expected_keys:
            raise ConfigError(
                f"EpochCandidate {candidate.label!r} has mismatched (seed, prompt) pair set compared to baseline"
            )

        deltas: list[float] = []
        audible_passes: list[bool] = []
        peaks_ok = True
        pair_details: list[dict[str, Any]] = []

        for pair in candidate.pairs:
            base_audio, sr_base = _load_stereo_audio(pair.base_audio)
            cand_audio, sr_cand = _load_stereo_audio(pair.candidate_audio)
            if sr_base != sr_cand:
                raise ConfigError(
                    f"Sample rate mismatch for pair {pair.label or pair.prompt!r}: base={sr_base} vs cand={sr_cand}"
                )
            report = audible_delta_report(
                base_audio,
                cand_audio,
                sr=sr_base,
                target_lufs=target_lufs,
                peak_ceiling_db=peak_ceiling_db,
                band_threshold_db=band_threshold_db,
            )
            delta_db = float(report["max_abs_band_delta_db"])
            peak_db = float(report["cand_peak_after_db"])
            deltas.append(delta_db)
            audible_passes.append(bool(report["audible_pass"]))
            if peak_db > float(peak_ceiling_db) + 0.1:
                peaks_ok = False
            pair_details.append(
                {
                    "label": pair.label or f"seed-{pair.seed}",
                    "seed": int(pair.seed),
                    "prompt": pair.prompt,
                    "audible_delta_db": delta_db,
                    "band_delta_db": report["band_delta_db"],
                    "side_mid_shift_pct": float(report["side_mid_shift_pct"]),
                    "cand_peak_after_db": peak_db,
                    "audible_pass": bool(report["audible_pass"]),
                }
            )

        mean_delta = float(sum(deltas) / len(deltas))
        max_delta = float(max(deltas))
        passed_gate = bool(any(audible_passes) and peaks_ok and not candidate.memorization_flagged)
        summary = {
            "epoch": int(candidate.epoch),
            "label": candidate.label,
            "quality_score": None if candidate.quality_score is None else float(candidate.quality_score),
            "memorization_flagged": bool(candidate.memorization_flagged),
            "mean_audible_delta_db": round(mean_delta, 4),
            "max_audible_delta_db": round(max_delta, 4),
            "peaks_ok": peaks_ok,
            "qualified": passed_gate,
            "pairs": pair_details,
        }
        candidate_summaries.append(summary)
        if passed_gate:
            qualifying.append((candidate, summary))

    if not qualifying:
        overall_mean = max((s["mean_audible_delta_db"] for s in candidate_summaries), default=0.0)
        overall_max = max((s["max_audible_delta_db"] for s in candidate_summaries), default=0.0)
        return BestEpochSelection(
            best_epoch=None,
            best_label=None,
            verdict="NO_QUALIFYING_CANDIDATE",
            passed=False,
            mean_audible_delta_db=float(overall_mean),
            max_audible_delta_db=float(overall_max),
            candidate_summaries=tuple(candidate_summaries),
        )

    qualifying.sort(
        key=lambda item: (
            -(1 if item[0].quality_score is not None else 0),
            -(float(item[0].quality_score) if item[0].quality_score is not None else 0.0),
            -float(item[1]["mean_audible_delta_db"]),
            int(item[0].epoch),
        )
    )
    winner, winner_summary = qualifying[0]
    return BestEpochSelection(
        best_epoch=int(winner.epoch),
        best_label=winner.label,
        verdict="PASS",
        passed=True,
        mean_audible_delta_db=float(winner_summary["mean_audible_delta_db"]),
        max_audible_delta_db=float(winner_summary["max_audible_delta_db"]),
        candidate_summaries=tuple(candidate_summaries),
    )


def _render_band_svg(band_delta_db: Mapping[str, float]) -> str:
    bands = ("low", "mid", "high")
    max_val = max(3.0, *(abs(float(band_delta_db.get(b, 0.0))) for b in bands))
    bars: list[str] = []
    for idx, band in enumerate(bands):
        val = float(band_delta_db.get(band, 0.0))
        width = max(2.0, min(140.0, (abs(val) / max_val) * 140.0))
        color = "#38bdf8" if abs(val) >= 1.5 else "#94a3b8"
        y = 10 + idx * 24
        bars.append(
            f'<text x="4" y="{y + 13}" fill="#cbd5e1" font-size="11">{html.escape(band.upper())}</text>'
            f'<rect x="52" y="{y}" width="{width:.1f}" height="16" rx="3" fill="{color}"/>'
            f'<text x="{58 + width:.1f}" y="{y + 13}" fill="#f8fafc" font-size="11">{val:+.2f} dB</text>'
        )
    return (
        '<svg width="260" height="84" viewBox="0 0 260 84" role="img" aria-label="Band Delta dB">'
        + "".join(bars)
        + "</svg>"
    )


def generate_base_vs_best_report(
    pairs: Sequence[ABSamplePair],
    output_dir: Path,
    *,
    title: str = "Base vs Best Epoch",
    target_lufs: float = -18.0,
    band_threshold_db: float = 1.5,
    peak_ceiling_db: float = -1.0,
    metrics_summary: Mapping[str, Any] | None = None,
    embed_audio: bool = True,
    eval_independence: Mapping[str, Any] | None = None,
    mir_constraints: MirTargetConstraints | None = None,
) -> ABReportResult:
    """Generate a 100%-offline self-contained Base vs Best Epoch LUFS HTML & JSON report."""
    if not pairs:
        raise ConfigError("generate_base_vs_best_report requires at least one ABSamplePair")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    media_dir = out_dir / "media"
    if not embed_audio:
        media_dir.mkdir(parents=True, exist_ok=True)

    pair_reports: list[dict[str, Any]] = []
    card_fragments: list[str] = []
    all_peaks_ok = True

    for idx, pair in enumerate(pairs, start=1):
        base_audio, sr_base = _load_stereo_audio(pair.base_audio)
        cand_audio, sr_cand = _load_stereo_audio(pair.candidate_audio)
        if sr_base != sr_cand:
            raise ConfigError(f"Sample rate mismatch for pair {idx}: base={sr_base} vs cand={sr_cand}")

        report = audible_delta_report(
            base_audio,
            cand_audio,
            sr=sr_base,
            target_lufs=target_lufs,
            peak_ceiling_db=peak_ceiling_db,
            band_threshold_db=band_threshold_db,
        )
        base_matched = lufs_match_audio(
            base_audio, sample_rate=sr_base, target_lufs=target_lufs, peak_ceiling_db=peak_ceiling_db
        )
        cand_matched = lufs_match_audio(
            cand_audio, sample_rate=sr_cand, target_lufs=target_lufs, peak_ceiling_db=peak_ceiling_db
        )

        slug = _sanitize_slug(pair.label or f"pair_{idx}", f"pair_{idx}")
        if embed_audio:
            base_src = _encode_wav_data_uri(base_matched, sr_base)
            cand_src = _encode_wav_data_uri(cand_matched, sr_cand)
        else:
            base_file = media_dir / f"{idx:02d}_{slug}_base.wav"
            cand_file = media_dir / f"{idx:02d}_{slug}_best.wav"
            sf.write(str(base_file), base_matched.T, sr_base, subtype="PCM_16")
            sf.write(str(cand_file), cand_matched.T, sr_cand, subtype="PCM_16")
            base_src = f"media/{base_file.name}"
            cand_src = f"media/{cand_file.name}"

        delta_db = float(report["max_abs_band_delta_db"])
        peak_db = float(report["cand_peak_after_db"])
        if peak_db > float(peak_ceiling_db) + 0.1:
            all_peaks_ok = False

        active_mir = mir_constraints or parse_mir_constraints_from_prompt(pair.prompt)
        base_mir = score_graded_mir(base_audio, sample_rate=sr_base, constraints=active_mir)
        cand_mir = score_graded_mir(cand_audio, sample_rate=sr_cand, constraints=active_mir)
        verifiable_mir_payload = {
            "base": base_mir.to_dict(),
            "candidate": cand_mir.to_dict(),
            "delta_total_score": float(round(cand_mir.total_score - base_mir.total_score, 6)),
        }
        vocal_per_payload: dict[str, Any] | None = None
        if pair.candidate_transcript is not None and pair.lyrics.strip():
            per_res = compute_vocal_per(
                pair.lyrics,
                pair.candidate_transcript,
                provenance=pair.transcript_provenance,
                alignment_confidence=pair.alignment_confidence,
            )
            vocal_per_payload = per_res.to_dict()

        pair_entry = {
            "index": idx,
            "label": pair.label or f"Pair {idx}",
            "prompt": pair.prompt,
            "seed": int(pair.seed),
            "audible_delta_db": delta_db,
            "band_delta_db": report["band_delta_db"],
            "side_mid_shift_pct": float(report["side_mid_shift_pct"]),
            "ref_lufs_after": float(report["ref_lufs_after"]),
            "cand_lufs_after": float(report["cand_lufs_after"]),
            "cand_peak_after_db": peak_db,
            "audible_pass": bool(report["audible_pass"]),
            "metrics": {str(k): float(v) for k, v in pair.metrics.items()},
            "verifiable_mir": verifiable_mir_payload,
        }
        if vocal_per_payload is not None:
            pair_entry["vocal_per"] = vocal_per_payload
        pair_reports.append(pair_entry)

        esc_label = html.escape(pair_entry["label"], quote=True)
        esc_prompt = html.escape(pair.prompt, quote=True)
        badge_cls = "pass" if pair_entry["audible_pass"] else "fail"
        badge_text = "PASS" if pair_entry["audible_pass"] else "BELOW GATE"
        svg_chart = _render_band_svg(report["band_delta_db"])
        extra_metrics_html = "".join(
            f'<span class="pill">{html.escape(str(k), quote=True)}: {float(v):.3f}</span>'
            for k, v in pair.metrics.items()
        )
        verifiable_pills = (
            f'<span class="pill">MIR DSP: {cand_mir.deterministic_score:.3f}</span>'
            f'<span class="pill">MIR Est: {cand_mir.estimated_score:.3f}</span>'
        )
        if vocal_per_payload is not None:
            prov_lbl = html.escape(str(vocal_per_payload["provenance"]), quote=True)
            verifiable_pills += f'<span class="pill">PER ({prov_lbl}): {float(vocal_per_payload["per"]):.3f}</span>'
        extra_metrics_html += verifiable_pills
        card_fragments.append(
            f"""
            <section class="pair-card" data-pair="{idx}">
              <header class="pair-head">
                <div>
                  <h2>{esc_label} <span class="seed">seed {int(pair.seed)}</span></h2>
                  <p class="prompt">{esc_prompt}</p>
                </div>
                <span class="badge {badge_cls}">{badge_text} · {delta_db:.2f} dB</span>
              </header>
              <div class="ab-row">
                <div class="ab-controls">
                  <button type="button" class="ab-btn active" data-ab-toggle="{idx}" data-side="a">A · Base</button>
                  <button type="button" class="ab-btn" data-ab-toggle="{idx}" data-side="b">B · Best Epoch</button>
                  <button type="button" class="ab-btn" data-ab-play="{idx}">Play / Pause</button>
                  <span class="pill">Peak: {peak_db:.2f} dBTP</span>
                  <span class="pill">Side/Mid: {float(report["side_mid_shift_pct"]):+.2f}%</span>
                  {extra_metrics_html}
                </div>
                <div class="audio-stack">
                  <audio id="audio-a-{idx}" controls muted preload="metadata" src="{html.escape(base_src, quote=True)}"></audio>
                  <audio id="audio-b-{idx}" controls muted preload="metadata" hidden src="{html.escape(cand_src, quote=True)}"></audio>
                </div>
                <div class="chart">{svg_chart}</div>
              </div>
            </section>
            """
        )

    max_delta_db = max(float(item["audible_delta_db"]) for item in pair_reports)
    passed = bool(any(item["audible_pass"] for item in pair_reports) and all_peaks_ok)
    verdict = "PASS" if passed else "FAIL"

    independence = dict(eval_independence or {"status": "not_applicable"})
    status = html.escape(str(independence.get("status", "unknown")).replace("_", " "))
    report_payload = {
        "eval_independence": independence,
        "title": title,
        "verdict": verdict,
        "passed": passed,
        "target_lufs": float(target_lufs),
        "band_threshold_db": float(band_threshold_db),
        "peak_ceiling_db": float(peak_ceiling_db),
        "audible_delta_db": round(max_delta_db, 4),
        "metrics_summary": dict(metrics_summary or {}),
        "pairs": pair_reports,
    }
    json_path = out_dir / "ab_report.json"
    json_path.write_text(json.dumps(report_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    esc_title = html.escape(title, quote=True)
    summary_pills = "".join(
        f'<span class="pill">{html.escape(str(k), quote=True)}: {html.escape(str(v), quote=True)}</span>'
        for k, v in (metrics_summary or {}).items()
    )
    safe_json = _safe_json_for_script(report_payload)
    verdict_cls = "pass" if passed else "fail"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; media-src data: blob: 'self'; img-src data:;">
  <title>{esc_title}</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{ margin: 0; font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: #0f172a; color: #f8fafc; padding: 24px; }}
    .wrap {{ max-width: 980px; margin: 0 auto; }}
    .top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px; border-bottom: 1px solid #334155; padding-bottom: 16px; margin-bottom: 20px; }}
    h1 {{ margin: 0; font-size: 22px; }}
    h2 {{ margin: 0 0 4px; font-size: 16px; }}
    .seed {{ color: #94a3b8; font-weight: 400; font-size: 13px; }}
    .prompt {{ margin: 0; color: #cbd5e1; font-size: 13px; }}
    .badge {{ padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
    .badge.pass {{ background: #064e3b; color: #6ee7b7; border: 1px solid #10b981; }}
    .badge.fail {{ background: #7f1d1d; color: #fca5a5; border: 1px solid #ef4444; }}
    .pill {{ display: inline-block; padding: 3px 8px; border-radius: 6px; background: #1e293b; border: 1px solid #334155; font-size: 12px; color: #cbd5e1; }}
    .pair-card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 16px; margin-bottom: 16px; }}
    .pair-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; margin-bottom: 12px; }}
    .ab-row {{ display: grid; grid-template-columns: 1fr auto; gap: 12px; align-items: center; }}
    .ab-controls {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; grid-column: 1 / -1; }}
    .ab-btn {{ background: #0f172a; color: #e2e8f0; border: 1px solid #475569; border-radius: 8px; padding: 6px 12px; cursor: pointer; font-size: 13px; }}
    .ab-btn.active {{ background: #0284c7; border-color: #38bdf8; color: #ffffff; }}
    audio {{ width: 100%; min-width: 280px; }}
  </style>
</head>
<body>
  <main class="wrap">
    <header class="top">
      <div>
        <h1>{esc_title}</h1>
        <span class="pill">Evaluation independence: {status}</span>
        <div style="margin-top:8px;display:flex;flex-wrap:wrap;gap:6px;">
          <span class="pill">Target: {target_lufs:.1f} LUFS</span>
          <span class="pill">Gate: &gt;= {band_threshold_db:.1f} dB</span>
          <span class="pill">Max Delta: {max_delta_db:.2f} dB</span>
          {summary_pills}
        </div>
      </div>
      <span class="badge {verdict_cls}">{verdict}</span>
    </header>
    {"".join(card_fragments)}
  </main>
  <script>
    window.__ARRIETTY_AB_REPORT__ = {safe_json};
    (function() {{
      function syncSwitch(idx, side) {{
        var a = document.getElementById('audio-a-' + idx);
        var b = document.getElementById('audio-b-' + idx);
        if (!a || !b) return;
        var fromEl = side === 'b' ? a : b;
        var toEl = side === 'b' ? b : a;
        var wasPlaying = !fromEl.paused;
        var pos = fromEl.currentTime || 0;
        fromEl.pause();
        fromEl.hidden = true;
        toEl.muted = fromEl.muted;
        toEl.volume = fromEl.volume;
        toEl.hidden = false;
        try {{ toEl.currentTime = pos; }} catch (_) {{}}
        if (wasPlaying) {{ toEl.play().catch(function() {{}}); }}
        document.querySelectorAll('[data-ab-toggle="' + idx + '"]').forEach(function(btn) {{
          btn.classList.toggle('active', btn.getAttribute('data-side') === side);
        }});
      }}
      document.addEventListener('click', function(ev) {{
        var toggle = ev.target.closest('[data-ab-toggle]');
        if (toggle) {{
          syncSwitch(toggle.getAttribute('data-ab-toggle'), toggle.getAttribute('data-side'));
          return;
        }}
        var playBtn = ev.target.closest('[data-ab-play]');
        if (playBtn) {{
          var idx = playBtn.getAttribute('data-ab-play');
          var a = document.getElementById('audio-a-' + idx);
          var b = document.getElementById('audio-b-' + idx);
          var active = a && !a.hidden ? a : b;
          if (!active) return;
          active.muted = false;
          if (active.paused) {{ active.play().catch(function() {{}}); }} else {{ active.pause(); }}
        }}
      }});
    }})();
  </script>
</body>
</html>
"""
    html_path = out_dir / "ab_report.html"
    html_path.write_text(html_doc, encoding="utf-8")

    return ABReportResult(
        html_path=html_path,
        json_path=json_path,
        verdict=verdict,
        passed=passed,
        audible_delta_db=round(max_delta_db, 4),
        pair_reports=tuple(pair_reports),
    )
