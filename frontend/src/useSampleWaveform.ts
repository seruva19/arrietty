import { useEffect, useState } from "react";
import type { BoundRunArtifact } from "./studio-types";
import { audioWaveformPeaks } from "./SampleReviewControls";

export function artifactUrl(runId: string, artifactId: string) {
  return `/api/runs/${encodeURIComponent(runId)}/artifacts/${encodeURIComponent(artifactId)}/content`;
}

export function formatTime(seconds: number) {
  if (!Number.isFinite(seconds) || seconds < 0) return "0:00";
  const minutes = Math.floor(seconds / 60);
  return `${minutes}:${Math.floor(seconds % 60).toString().padStart(2, "0")}`;
}

type Waveform = {
  key: string;
  peaks: number[] | null;
  duration?: number;
  status: "loading" | "ready" | "unavailable";
};

export function useSampleWaveform(sample: BoundRunArtifact | null) {
  const url = sample ? artifactUrl(sample.run_id, sample.artifact_id) : null;
  const cacheKey = sample && url ? `${url}#${sample.modified_at ?? ""}:${sample.size_bytes ?? ""}:${sample.relative_path}` : null;
  const [waveform, setWaveform] = useState<Waveform | null>(null);
  // Decode only the selected sample. A later selection must never receive an earlier decode.
  useEffect(() => {
    if (!url || !cacheKey) return undefined;
    const key = cacheKey;
    const controller = new AbortController();
    let active = true;
    let audioContext: AudioContext | null = null;
    const closeContext = () => {
      const context = audioContext;
      audioContext = null;
      if (context) void context.close().catch(() => undefined);
    };
    setWaveform({ key, peaks: null, status: "loading" });
    const load = async () => {
      try {
        if (typeof window.AudioContext !== "function") throw new Error("Audio decoding is unavailable");
        const response = await fetch(url, { signal: controller.signal });
        if (!response.ok) throw new Error("Sample could not be fetched");
        const bytes = await response.arrayBuffer();
        if (!active) return;
        audioContext = new window.AudioContext();
        const decoded = await audioContext.decodeAudioData(bytes);
        if (active) setWaveform({ key, peaks: audioWaveformPeaks(decoded), duration: decoded.duration, status: "ready" });
      } catch {
        if (active) setWaveform({ key, peaks: null, status: "unavailable" });
      } finally {
        closeContext();
      }
    };
    void load();
    return () => {
      active = false;
      controller.abort();
      closeContext();
    };
  }, [cacheKey, url]);

  return waveform?.key === cacheKey ? waveform : null;
}
