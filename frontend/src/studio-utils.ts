import { audioSearchTerms } from "./studio-search";
import { generationProgress } from "./studio-run-progress";
import type { CatalogNodeType, GraphEdge, RunRecord } from "./studio-types";
import { readApiError } from "./studio-api-errors";

// The versioned key isolates current canvas snapshots from incompatible stored
// graphs that may share the same loopback origin.
export const STORAGE_KEY = "arrietty.nodecanvas.v4";

export async function fetchJson<T>(path: string, options?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!response.ok) throw await readApiError(response);
  return (await response.json()) as T;
}

export function deepClone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

export function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export function shortPath(value?: string | null): string {
  if (!value) {
    return "-";
  }
  return value.split(/[\\/]/).slice(-2).join("/");
}

export function formatValue(value: unknown): string {
  if (value === undefined || value === null || value === "") {
    return "-";
  }
  if (typeof value === "boolean") {
    return value ? "on" : "off";
  }
  if (typeof value === "number") {
    return Number.isInteger(value) ? String(value) : String(Number(value.toFixed(4)));
  }
  const text = String(value);
  if (text.includes("\\") || text.includes("/")) {
    return shortPath(text);
  }
  return text;
}

export function edgeId(edge: GraphEdge): string {
  return `${edge.source}:${edge.source_port}->${edge.target}:${edge.target_port}`;
}

export function toneForCategory(category: string): string {
  switch (category) {
    case "core":
      return "tone-core";
    case "data":
      return "tone-data";
    case "model":
      return "tone-model";
    case "training":
      return "tone-training";
    case "execution":
      return "tone-execution";
    default:
      return "tone-neutral";
  }
}

export function matchesNodeQuery(nodeType: CatalogNodeType, query: string): boolean {
  if (!query.trim()) {
    return true;
  }
  const haystack = [
    audioSearchTerms[nodeType.type] || "",
    nodeType.title,
    nodeType.category,
    nodeType.type,
    nodeType.description || "",
    nodeType.backend || "",
    ...(nodeType.capabilities || []),
    ...(nodeType.fields || []).map((field) => `${field.key} ${field.label}`),
  ]
    .join(" ")
    .toLowerCase();
  return haystack.includes(query.trim().toLowerCase());
}

export function computeRunProgress(run: RunRecord | null): string {
  if (!run) {
    return "0%";
  }
  const metrics = run.latest_metrics || {};
  const samples = Number(metrics.samples || 0);
  const pass1Done = Number(metrics.preprocess_pass_1 || 0);
  const pass1Total = Number(metrics.preprocess_pass_1_total || samples || 0);
  const pass2Done = Number(metrics.preprocess_pass_2 || 0);
  const pass2Total = Number(metrics.preprocess_pass_2_total || samples || 0);
  const shardRatio = Number(metrics.shard_percent || 0) / 100;
  const trainRatio = run.total_steps ? Number(run.current_step || 0) / Number(run.total_steps) : 0;
  let ratio = 0;
  if (run.status === "completed") {
    ratio = 1;
  } else if (run.run_mode === "generate" || run.stage === "generate") {
    const progress = generationProgress(run);
    return progress === undefined ? "—" : progress + "%";
  } else if (run.stage === "queued") {
    ratio = 0.02;
  } else if (run.stage === "download") {
    ratio = clamp(0.03 + shardRatio * 0.12, 0.03, 0.15);
  } else if (run.stage === "dataset") {
    ratio = 0.18;
  } else if (run.stage === "preprocess") {
    ratio = clamp(
      0.2 +
        (pass1Done / Math.max(pass1Total, 1)) * 0.18 +
        (pass2Done / Math.max(pass2Total, 1)) * 0.18 +
        shardRatio * 0.08,
      0.2,
      0.64,
    );
  } else if (run.stage === "train") {
    ratio = clamp(0.65 + trainRatio * 0.33, 0.65, 0.98);
  } else if (run.stage === "sample") {
    ratio = 0.92;
  }
  return `${Math.round(ratio * 100)}%`;
}
