import { useEffect, useMemo, useRef, useState } from "react";
import type { BoundRunArtifact } from "./studio-types";
import "./AudioVisualMonitor.css";

export type AudioVisualPayload = {
  version: number;
  duration_sec: number;
  sample_rate_hz: number;
  channels: number;
  sample_peak: number;
  true_peak_dbtp: number | null;
  integrated_lufs: number | null;
  rms_db: number | null;
  dynamic_range_db: number | null;
  clipped_frames: number;
  silence_fraction: number;
  waveform_bins: number;
  waveform_peaks_i8_b64: string;
  mel_frames: number;
  mel_bands: number;
  mel_db_min: number;
  mel_db_max: number;
  mel_uint8_b64: string;
};

export type AudioVisualMode = "waveform" | "spectrogram" | "both";

type VisualCacheEntry = {
  payload: AudioVisualPayload;
  etag: string | null;
};

const visualCache = new Map<string, VisualCacheEntry>();

export function clearAudioVisualCache(): void {
  visualCache.clear();
}

function decodeBase64Bytes(b64: string): Uint8Array {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes;
}

/** 256-entry RGB lookup table blending Atelier charcoal/slate -> bronze/amber -> warm ivory. */
const MEL_LUT: Uint8Array = (() => {
  const lut = new Uint8Array(256 * 3);
  const stops: [number, number, number, number][] = [
    [0, 18, 20, 24],
    [64, 42, 62, 78],
    [132, 114, 96, 78],
    [196, 198, 134, 78],
    [255, 245, 226, 186],
  ];
  for (let i = 0; i < 256; i += 1) {
    let lo = stops[0];
    let hi = stops[stops.length - 1];
    for (let s = 0; s < stops.length - 1; s += 1) {
      if (i >= stops[s][0] && i <= stops[s + 1][0]) {
        lo = stops[s];
        hi = stops[s + 1];
        break;
      }
    }
    const span = Math.max(1, hi[0] - lo[0]);
    const t = (i - lo[0]) / span;
    lut[i * 3] = Math.round(lo[1] + (hi[1] - lo[1]) * t);
    lut[i * 3 + 1] = Math.round(lo[2] + (hi[2] - lo[2]) * t);
    lut[i * 3 + 2] = Math.round(lo[3] + (hi[3] - lo[3]) * t);
  }
  return lut;
})();

export function audioVisualUrl(sample: BoundRunArtifact | null, audioPath?: string | null): string | null {
  if (sample) {
    return `/api/runs/${encodeURIComponent(sample.run_id)}/artifacts/${encodeURIComponent(sample.artifact_id)}/visual`;
  }
  const clean = audioPath?.trim();
  if (clean && /\.(wav|flac|mp3|ogg)$/i.test(clean)) {
    return `/api/files/audio-visual?path=${encodeURIComponent(clean)}`;
  }
  return null;
}

export function audioVisualCacheKey(
  url: string | null,
  sample: BoundRunArtifact | null,
  mtime?: number | string | null,
): string | null {
  if (!url) return null;
  if (sample) {
    const rev = `${sample.modified_at ?? ""}:${sample.size_bytes ?? ""}`;
    return `${url}#${rev}`;
  }
  if (mtime !== undefined && mtime !== null && String(mtime).length > 0) {
    return `${url}#${mtime}`;
  }
  return url;
}

async function readHttpErrorDetail(res: Response): Promise<string> {
  try {
    const body = (await res.json()) as { message?: unknown; error?: unknown; detail?: unknown };
    const detail = body?.message ?? body?.detail ?? body?.error;
    if (typeof detail === "string" && detail.trim()) {
      return `${detail.trim()} (${res.status})`;
    }
  } catch {
    // Non-JSON error body; fall back to HTTP status text.
  }
  const suffix = res.statusText ? ` ${res.statusText}` : "";
  return `Visual analysis unavailable (${res.status}${suffix})`;
}

export function useAudioVisual(
  sample: BoundRunArtifact | null,
  audioPath?: string | null,
  preloaded?: AudioVisualPayload | null,
  mtime?: number | string | null,
) {
  const url = useMemo(() => audioVisualUrl(sample, audioPath), [sample?.run_id, sample?.artifact_id, audioPath]);
  const cacheKey = useMemo(
    () => audioVisualCacheKey(url, sample, mtime),
    [url, sample?.modified_at, sample?.size_bytes, mtime],
  );
  const hasExplicitVersion = Boolean(sample?.modified_at || (mtime !== undefined && mtime !== null && String(mtime).length > 0));
  const [state, setState] = useState<{
    url: string | null;
    payload: AudioVisualPayload | null;
    error: string | null;
    loading: boolean;
  }>(() => ({
    url,
    payload: preloaded ?? (cacheKey ? visualCache.get(cacheKey)?.payload ?? null : null),
    error: null,
    loading: Boolean(url && !preloaded && !(cacheKey && hasExplicitVersion && visualCache.has(cacheKey))),
  }));

  useEffect(() => {
    if (preloaded) {
      setState({ url, payload: preloaded, error: null, loading: false });
      return;
    }
    if (!url || !cacheKey) {
      setState({ url: null, payload: null, error: null, loading: false });
      return;
    }
    const cached = visualCache.get(cacheKey);
    if (cached && hasExplicitVersion) {
      setState({ url, payload: cached.payload, error: null, loading: false });
      return;
    }
    let cancelled = false;
    setState({ url, payload: cached?.payload ?? null, error: null, loading: !cached });
    const headers: Record<string, string> = {};
    if (cached?.etag) {
      headers["If-None-Match"] = cached.etag;
    }
    fetch(url, Object.keys(headers).length ? { headers } : undefined)
      .then(async (res) => {
        if (res.status === 304 && cached) {
          return { payload: cached.payload, etag: res.headers.get("ETag") ?? cached.etag };
        }
        if (!res.ok) {
          throw new Error(await readHttpErrorDetail(res));
        }
        const data = (await res.json()) as AudioVisualPayload;
        return { payload: data, etag: res.headers.get("ETag") };
      })
      .then((entry) => {
        if (cancelled) return;
        visualCache.set(cacheKey, entry);
        if (visualCache.size > 64) {
          const oldest = visualCache.keys().next().value;
          if (oldest) visualCache.delete(oldest);
        }
        setState({ url, payload: entry.payload, error: null, loading: false });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setState({
          url,
          payload: null,
          error: err instanceof Error ? err.message : "Audio visual unavailable",
          loading: false,
        });
      });
    return () => {
      cancelled = true;
    };
  }, [url, cacheKey, hasExplicitVersion, preloaded]);

  return state;
}

function fmtMetric(value: number | null | undefined, unit: string): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return `${value.toFixed(1)} ${unit}`;
}

export function AudioVisualMonitor({
  sample = null,
  audioPath = null,
  preloaded = null,
  mtime = null,
  position = 0,
  duration: externalDuration = 0,
  defaultMode = "both",
  compact = false,
  onSeek,
  label = "Audio visual monitor",
}: {
  sample?: BoundRunArtifact | null;
  audioPath?: string | null;
  preloaded?: AudioVisualPayload | null;
  mtime?: number | string | null;
  position?: number;
  duration?: number;
  defaultMode?: AudioVisualMode;
  compact?: boolean;
  onSeek?: (seconds: number) => void;
  label?: string;
}) {
  const [mode, setMode] = useState<AudioVisualMode>(defaultMode);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const { payload, error, loading } = useAudioVisual(sample, audioPath, preloaded, mtime);

  const decoded = useMemo(() => {
    if (!payload) return null;
    try {
      const wfBytes = decodeBase64Bytes(payload.waveform_peaks_i8_b64);
      const waveform = new Int8Array(wfBytes.buffer, wfBytes.byteOffset, wfBytes.byteLength);
      const mel = decodeBase64Bytes(payload.mel_uint8_b64);
      return { waveform, mel };
    } catch {
      return null;
    }
  }, [payload]);

  const duration = externalDuration || payload?.duration_sec || 0;
  const width = 512;
  const height = mode === "both" ? (compact ? 96 : 128) : mode === "spectrogram" ? (compact ? 64 : 84) : (compact ? 42 : 54);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !payload || !decoded) return;
    let ctx: CanvasRenderingContext2D | null = null;
    try {
      ctx = canvas.getContext("2d");
    } catch {
      ctx = null;
    }
    if (!ctx) return;

    const styles = typeof getComputedStyle === "function" ? getComputedStyle(canvas) : null;
    const bgColor = styles?.getPropertyValue("--visual-bg").trim() || "#16171a";
    const waveColor = styles?.getPropertyValue("--accent").trim() || "#d8b482";
    const axisColor = styles?.getPropertyValue("--border-strong").trim() || "rgba(255,255,255,0.12)";
    const playheadColor = styles?.getPropertyValue("--brass").trim() || "#e7c68b";

    ctx.fillStyle = bgColor;
    ctx.fillRect(0, 0, width, height);

    const drawWaveform = (yTop: number, bandHeight: number) => {
      const mid = yTop + bandHeight / 2;
      ctx.strokeStyle = axisColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(0, mid);
      ctx.lineTo(width, mid);
      ctx.stroke();

      const bins = Math.min(payload.waveform_bins, Math.floor(decoded.waveform.length / 2));
      ctx.fillStyle = waveColor;
      const half = (bandHeight - 4) / 2;
      const barW = Math.max(1, width / Math.max(1, bins));
      for (let i = 0; i < bins; i += 1) {
        const lo = decoded.waveform[i * 2] / 127;
        const hi = decoded.waveform[i * 2 + 1] / 127;
        const y1 = mid - Math.max(-1, Math.min(1, hi)) * half;
        const y2 = mid - Math.max(-1, Math.min(1, lo)) * half;
        ctx.fillRect((i * width) / bins, y1, Math.max(1, barW - 0.15), Math.max(1, y2 - y1));
      }
    };

    const drawSpectrogram = (yTop: number, bandHeight: number) => {
      const frames = payload.mel_frames;
      const bands = payload.mel_bands;
      if (!frames || !bands || decoded.mel.length < frames * bands) return;
      if (typeof ctx.createImageData === "function") {
        const img = ctx.createImageData(width, bandHeight);
        const out = img.data;
        for (let py = 0; py < bandHeight; py += 1) {
          const band = Math.min(bands - 1, Math.max(0, Math.floor(((bandHeight - 1 - py) / Math.max(1, bandHeight - 1)) * (bands - 1))));
          for (let px = 0; px < width; px += 1) {
            const frame = Math.min(frames - 1, Math.floor((px / width) * frames));
            const val = decoded.mel[frame * bands + band];
            const off = (py * width + px) * 4;
            out[off] = MEL_LUT[val * 3];
            out[off + 1] = MEL_LUT[val * 3 + 1];
            out[off + 2] = MEL_LUT[val * 3 + 2];
            out[off + 3] = 255;
          }
        }
        ctx.putImageData(img, 0, yTop);
      }
    };

    if (mode === "waveform") {
      drawWaveform(0, height);
    } else if (mode === "spectrogram") {
      drawSpectrogram(0, height);
    } else {
      const wfHeight = Math.round(height * 0.38);
      drawWaveform(0, wfHeight);
      drawSpectrogram(wfHeight + 1, height - wfHeight - 1);
      ctx.fillStyle = axisColor;
      ctx.fillRect(0, wfHeight, width, 1);
    }

    if (duration > 0 && position >= 0) {
      const ratio = Math.max(0, Math.min(1, position / duration));
      const x = Math.round(ratio * width);
      ctx.fillStyle = playheadColor;
      ctx.fillRect(x, 0, 2, height);
    }
  }, [payload, decoded, mode, position, duration, height]);

  const handleScrub = (clientX: number, target: HTMLCanvasElement) => {
    if (!onSeek || duration <= 0) return;
    const rect = target.getBoundingClientRect();
    if (rect.width <= 0) return;
    const ratio = Math.max(0, Math.min(1, (clientX - rect.left) / rect.width));
    onSeek(ratio * duration);
  };

  const handleKeySeek = (event: React.KeyboardEvent<HTMLCanvasElement>) => {
    if (!onSeek || duration <= 0) return;
    const step = event.shiftKey ? 1 : 5;
    let next: number | null = null;
    if (event.key === "ArrowLeft") next = Math.max(0, position - step);
    else if (event.key === "ArrowRight") next = Math.min(duration, position + step);
    else if (event.key === "PageDown") next = Math.max(0, position - 15);
    else if (event.key === "PageUp") next = Math.min(duration, position + 15);
    else if (event.key === "Home") next = 0;
    else if (event.key === "End") next = duration;
    if (next !== null) {
      event.preventDefault();
      onSeek(next);
    }
  };

  const peakHot = payload?.true_peak_dbtp !== null && payload?.true_peak_dbtp !== undefined && payload.true_peak_dbtp > -0.3;

  return (
    <div className={`audio-visual-monitor ${compact ? "audio-visual-monitor--compact" : ""}`} role="region" aria-label={label}>
      <div className="audio-visual-head">
        <div className="audio-visual-modes" role="group" aria-label="Visual mode">
          {(["waveform", "spectrogram", "both"] as const).map((item) => (
            <button
              key={item}
              type="button"
              className={mode === item ? "active" : ""}
              aria-pressed={mode === item}
              onClick={() => setMode(item)}
            >
              {item === "waveform" ? "Wave" : item === "spectrogram" ? "Mel" : "Both"}
            </button>
          ))}
        </div>
        {payload ? (
          <div className="audio-visual-meters" aria-label="Loudness and peak meters">
            <span className="avm-pill" title="Integrated loudness (ITU-R BS.1770)">
              {fmtMetric(payload.integrated_lufs, "LUFS")}
            </span>
            <span
              className={`avm-pill ${peakHot ? "avm-pill--hot" : ""}`}
              title="4x oversampled true peak"
            >
              {fmtMetric(payload.true_peak_dbtp, "dBTP")}
            </span>
            {payload.dynamic_range_db !== null ? (
              <span className="avm-pill" title="Dynamic range (P95 - P10)">
                DR {payload.dynamic_range_db.toFixed(1)}
              </span>
            ) : null}
            {!compact ? (
              <span className="avm-pill avm-pill--muted">
                {(payload.sample_rate_hz / 1000).toFixed(1)}k · {payload.channels}ch
              </span>
            ) : null}
          </div>
        ) : null}
      </div>

      {payload && decoded ? (
        <canvas
          ref={canvasRef}
          className={`audio-visual-canvas ${onSeek && duration > 0 ? "audio-visual-canvas--seekable" : ""}`}
          width={width}
          height={height}
          role="img"
          tabIndex={onSeek && duration > 0 ? 0 : undefined}
          aria-keyshortcuts={onSeek && duration > 0 ? "ArrowLeft ArrowRight Home End PageUp PageDown" : undefined}
          aria-label={`${label}: ${mode}`}
          title={onSeek && duration > 0 ? "Click or use ArrowLeft / ArrowRight / Home / End to seek" : undefined}
          onClick={(event) => handleScrub(event.clientX, event.currentTarget)}
          onKeyDown={handleKeySeek}
        />
      ) : (
        <div className="audio-visual-placeholder" role={error ? "alert" : "status"}>
          {loading ? "Analyzing waveform & mel-spectrogram…" : error || "Select or render audio to inspect"}
        </div>
      )}
    </div>
  );
}
