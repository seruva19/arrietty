import { fetchJson } from "../studio-utils";

export type ScoreCheckStatus = "passed" | "failed" | "warning" | "skipped";

export type ScoreCheck = { id: string; label: string; status: ScoreCheckStatus; detail: string };

export type ScoreValidation = {
  target: string;
  format: string | null;
  ok: boolean;
  checks: ScoreCheck[];
  summary: { tracks?: number; notes?: number; bars?: number; seconds?: number };
};

export type ScoreExportFormat = "midi" | "musicxml" | "abc" | "yue2_abc";

export type ScoreExport = { filename: string; media_type: string; encoding: "base64" | "utf-8"; content: string };

export type ScoreImport = { score: string; warnings: string[]; format: string };

export function validateScoreRequest(score: string, target: string, context?: Record<string, unknown>) {
  return fetchJson<ScoreValidation>("/api/scores/validate", { method: "POST", body: JSON.stringify({ score, target, context }) });
}

export function exportScoreRequest(score: string, format: ScoreExportFormat) {
  return fetchJson<ScoreExport>("/api/scores/export", { method: "POST", body: JSON.stringify({ score, format }) });
}

function toBase64(bytes: Uint8Array): string {
  let binary = "";
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  return btoa(binary);
}

export async function importScoreRequest(file: File) {
  const content = toBase64(new Uint8Array(await file.arrayBuffer()));
  return fetchJson<ScoreImport>("/api/scores/import", { method: "POST", body: JSON.stringify({ filename: file.name, content }) });
}

/** Save an exported file through the browser. */
export function saveExport(result: ScoreExport): void {
  const bytes = result.encoding === "base64"
    ? Uint8Array.from(atob(result.content), (char) => char.charCodeAt(0))
    : new TextEncoder().encode(result.content);
  const url = URL.createObjectURL(new Blob([bytes], { type: result.media_type }));
  const link = document.createElement("a");
  link.href = url;
  link.download = result.filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
