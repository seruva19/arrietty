import { useState } from "react";
import type { BoundRunArtifact } from "./studio-types";
import { dawSyncController } from "./dawSync";

const AUDIO_EXT_RE = /\.(wav|flac|mp3|ogg|m4a|opus|aac|aiff?)$/i;
const MIDI_EXT_RE = /\.midi?$/i;

export function DawExportAction({
  artifacts,
  title = "Arrietty Export",
  compact = false,
}: {
  artifacts: BoundRunArtifact[];
  title?: string;
  compact?: boolean;
}) {
  const [busyFormat, setBusyFormat] = useState<"dawproject" | "rpp" | null>(null);
  const [status, setStatus] = useState<{ ok: boolean; text: string } | null>(null);

  const audioArtifacts = artifacts.filter(
    (item) => !item.is_directory && AUDIO_EXT_RE.test(item.name || item.relative_path || ""),
  );
  const midiArtifacts = artifacts.filter(
    (item) => !item.is_directory && MIDI_EXT_RE.test(item.name || item.relative_path || ""),
  );

  if (audioArtifacts.length === 0 && midiArtifacts.length === 0) {
    return null;
  }

  const runExport = async (format: "dawproject" | "rpp") => {
    setBusyFormat(format);
    setStatus(null);
    try {
      const bpm = dawSyncController.getState().bpm || 120;
      const response = await fetch("/api/studio/export-daw", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          format,
          title,
          bpm,
          audio_tracks: audioArtifacts.map((item) => ({
            name: item.name.replace(/\.[^.]+$/, "") || "Stem",
            audio_path: item.path || item.relative_path,
          })),
          midi_tracks: midiArtifacts.map((item) => ({
            name: item.name.replace(/\.[^.]+$/, "") || "MIDI",
            midi_path: item.path || item.relative_path,
          })),
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        setStatus({
          ok: false,
          text: data?.error?.message || data?.message || `DAW export failed (${response.status})`,
        });
      } else {
        const outPath = String(data?.output_path || "");
        const fileName = outPath.split(/[/\\]/).pop() || format;
        setStatus({ ok: true, text: `Exported ${fileName}` });
      }
    } catch (err) {
      setStatus({
        ok: false,
        text: err instanceof Error ? err.message : "Could not export DAW project.",
      });
    } finally {
      setBusyFormat(null);
    }
  };

  return (
    <span className={`daw-export-group ${compact ? "daw-export-group--compact" : ""}`}>
      <button
        type="button"
        className={compact ? "output-stage-btn" : "drawer-btn"}
        disabled={busyFormat !== null}
        title="Export tracks as Bitwig / Studio One / Cubase .dawproject v1.0 archive"
        onClick={() => void runExport("dawproject")}
      >
        {busyFormat === "dawproject" ? "Exporting…" : "Export .dawproject"}
      </button>
      <button
        type="button"
        className={compact ? "output-stage-btn" : "drawer-btn"}
        disabled={busyFormat !== null}
        title="Export tracks as REAPER .rpp session"
        onClick={() => void runExport("rpp")}
      >
        {busyFormat === "rpp" ? "Exporting…" : "Export .rpp"}
      </button>
      {status ? (
        <span
          className={`daw-export-status ${status.ok ? "is-ok" : "is-error"}`}
          role="status"
          title={status.text}
        >
          {status.text}
        </span>
      ) : null}
    </span>
  );
}
