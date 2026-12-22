import type { BackendSummary, GraphCatalog, GraphTemplateDescriptor, ReleaseReadiness } from "./studio-types";
import { backendFitsGpuProfile, type BackendGpuFit, type GpuConcreteProfileId } from "./gpu-profiles";

export const UNKNOWN_TASK = "__unknown__";

export const CANONICAL_TASK_ORDER: readonly string[] = [
  "Music & Song Generation",
  "Sound Effects & Foley",
  "Vocals, Singing & Speech",
  "MIDI & Symbolic Music",
  "Audio Processing & Stems",
  "Analysis & Transcription",
];

export const CANONICAL_SUBTASK_ORDER: Readonly<Record<string, readonly string[]>> = {
  "Music & Song Generation": [
    "Songs & Lyrics",
    "Instrumental & Text-to-Music",
    "Accompaniment & Stems",
  ],
  "Sound Effects & Foley": [
    "Text-to-SFX & Audio",
    "Video-to-Audio & Foley",
  ],
  "Vocals, Singing & Speech": [
    "Singing Synthesis (SVS)",
    "Voice Conversion (SVC / VC)",
    "Speech, Cloning & Editing",
  ],
  "MIDI & Symbolic Music": [
    "Symbolic Generation",
    "Editing & Arrangement",
    "MIDI-to-Audio Render",
  ],
  "Audio Processing & Stems": [
    "Source Separation",
    "Restoration & Mastering",
    "Transform & Neural Codecs",
  ],
  "Analysis & Transcription": [
    "Captioning & Audio LLMs",
    "Audio-to-MIDI Transcription",
    "Embeddings & Retrieval",
  ],
};

function compareTaskGroups(left: string, right: string): number {
  if (left === UNKNOWN_TASK) return right === UNKNOWN_TASK ? 0 : 1;
  if (right === UNKNOWN_TASK) return -1;
  const li = CANONICAL_TASK_ORDER.indexOf(left);
  const ri = CANONICAL_TASK_ORDER.indexOf(right);
  if (li !== -1 || ri !== -1) {
    if (li === -1) return 1;
    if (ri === -1) return -1;
    return li - ri;
  }
  return left.localeCompare(right);
}

export type TemplateFilters = {
  query: string;
  task: string;
  subtask?: string;
  license: "all" | "unknown" | ReleaseReadiness["license_status"];
  mode: "unset" | "all" | "inference" | "training";
  excludeNonCommercial: boolean;
  excludeGated: boolean;
  includeCompare?: boolean;
  fitsGpu?: boolean;
  verifiedOnGpu?: boolean;
};

export type GpuFitFilterContext = {
  effectiveProfile: GpuConcreteProfileId | null;
  backendFit?: Record<string, BackendGpuFit>;
};

export type TemplateGroup = {
  backend: string;
  name: string;
  summary: BackendSummary | undefined;
  templates: GraphTemplateDescriptor[];
};

export type TaskCount = {
  task: string;
  label: string;
  count: number;
};

export type SubtaskCount = {
  subtask: string;
  label: string;
  count: number;
};

export function collectTemplateTasks(catalog: GraphCatalog): string[] {
  const tasks = new Set<string>();
  for (const template of catalog.templates) {
    tasks.add(catalog.backend_summary?.[template.backend]?.task.group || UNKNOWN_TASK);
  }
  return Array.from(tasks).sort(compareTaskGroups);
}

/** Count matching unique models per task group (ignoring the current task & subtask filters). */
export function collectTaskCounts(
  catalog: GraphCatalog,
  filters: TemplateFilters,
  gpuFit?: GpuFitFilterContext,
): { total: number; items: TaskCount[] } {
  const allGroups = filterTemplateGroups(catalog, { ...filters, task: "all", subtask: "all" }, gpuFit);
  const counts = new Map<string, number>();
  for (const group of allGroups) {
    const task = group.summary?.task.group || UNKNOWN_TASK;
    counts.set(task, (counts.get(task) || 0) + 1);
  }
  const items = Array.from(counts.entries())
    .sort((left, right) => {
      if (left[0] === UNKNOWN_TASK) return right[0] === UNKNOWN_TASK ? 0 : 1;
      if (right[0] === UNKNOWN_TASK) return -1;
      const li = CANONICAL_TASK_ORDER.indexOf(left[0]);
      const ri = CANONICAL_TASK_ORDER.indexOf(right[0]);
      if (li !== -1 || ri !== -1) {
        if (li === -1) return 1;
        if (ri === -1) return -1;
        return li - ri;
      }
      return right[1] - left[1] || left[0].localeCompare(right[0]);
    })
    .map(([task, count]) => ({
      task,
      label: task === UNKNOWN_TASK ? "Other / Unclassified" : task,
      count,
    }));
  return { total: allGroups.length, items };
}

/** Count matching unique models per subtask within the active task group (ignoring current subtask filter). */
export function collectSubtaskCounts(
  catalog: GraphCatalog,
  filters: TemplateFilters,
  gpuFit?: GpuFitFilterContext,
): { total: number; items: SubtaskCount[] } {
  if (filters.task === "all" || filters.task === UNKNOWN_TASK) {
    return { total: 0, items: [] };
  }
  const groupMatches = filterTemplateGroups(catalog, { ...filters, subtask: "all" }, gpuFit);
  const counts = new Map<string, number>();
  for (const group of groupMatches) {
    const subtask = group.summary?.task.subtask?.trim();
    if (!subtask) continue;
    counts.set(subtask, (counts.get(subtask) || 0) + 1);
  }
  const order = CANONICAL_SUBTASK_ORDER[filters.task] ?? [];
  const items = Array.from(counts.entries())
    .sort((left, right) => {
      const li = order.indexOf(left[0]);
      const ri = order.indexOf(right[0]);
      if (li !== -1 || ri !== -1) {
        if (li === -1) return 1;
        if (ri === -1) return -1;
        return li - ri;
      }
      return right[1] - left[1] || left[0].localeCompare(right[0]);
    })
    .map(([subtask, count]) => ({
      subtask,
      label: subtask,
      count,
    }));
  return { total: groupMatches.length, items };
}

export function includesReview(template: GraphTemplateDescriptor): boolean {
  return /\breview$/i.test(template.name.trim()) || /(?:^|[_-])review$/i.test(template.variant ?? "");
}

export function workflowLabel(template: GraphTemplateDescriptor, model: string): string {
  const name = template.name.toLowerCase().startsWith(model.toLowerCase())
    ? template.name.slice(model.length) : template.name;
  const clean = (value: string) => value.replace(/(?:·\s*|-\s*)?>\s*/g, " — ").replace(/_/g, " ").trim()
    .replace(/\b(?:inference|training)(?:\s*\+?\s*review)?$|\breview$/i, "")
    .replace(/^[—–-]\s*|\s*[—–-]$/g, "").trim();
  return clean(template.variant ?? "") || clean(name) || "Default";
}

export function templateVariantPillLabel(template: GraphTemplateDescriptor, groupName: string): string {
  if (template.variant && template.variant.trim()) {
    return template.variant.trim().replace(/_/g, " ");
  }
  const stripped = template.name
    .replace(new RegExp(`^${groupName.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\s*[—–-]?\\s*`, "i"), "")
    .trim();
  if (stripped && stripped.length <= 24) return stripped;
  return template.mode === "inference" ? "Generate" : template.mode === "training" ? "Train" : "Default";
}

const GENERIC_NAME_TOKENS = /^(inference|training|generate|train|workflow|model|the|and|for|with|v\d+)$/i;

function tokenizeTemplateName(name: string): string[] {
  return name
    .split(/[\s—–\-:/()]+/)
    .map((token) => token.trim())
    .filter((token) => token.length >= 2 && !GENERIC_NAME_TOKENS.test(token));
}

function uniqueNameDisambiguator(template: GraphTemplateDescriptor, peers: GraphTemplateDescriptor[]): string | null {
  const peerTokenSets = peers
    .filter((item) => item.id !== template.id)
    .map((item) => new Set(tokenizeTemplateName(item.name).map((token) => token.toLocaleLowerCase())));
  const nameTokens = tokenizeTemplateName(template.name);
  for (let i = nameTokens.length - 1; i >= 0; i -= 1) {
    const lower = nameTokens[i].toLocaleLowerCase();
    if (peerTokenSets.every((peerTokens) => !peerTokens.has(lower))) {
      return lower;
    }
  }
  return null;
}

/** Build unique, human-scannable variant pill labels for every template in a model card. */
export function buildVariantPillLabels(templates: GraphTemplateDescriptor[], groupName: string): Map<string, string> {
  const baseLabels = new Map<string, string>();
  const buckets = new Map<string, GraphTemplateDescriptor[]>();
  for (const template of templates) {
    const base = templateVariantPillLabel(template, groupName);
    baseLabels.set(template.id, base);
    const key = base.toLocaleLowerCase();
    const list = buckets.get(key) ?? [];
    list.push(template);
    buckets.set(key, list);
  }
  const result = new Map<string, string>();
  for (const peers of buckets.values()) {
    if (peers.length <= 1) {
      const only = peers[0];
      result.set(only.id, baseLabels.get(only.id) ?? "Default");
      continue;
    }
    const base = baseLabels.get(peers[0].id) ?? "Default";
    const distinctModes = new Set(peers.map((item) => item.mode).filter(Boolean));
    const provisional = new Map<string, string>();
    const labelCounts = new Map<string, number>();

    for (const template of peers) {
      const nameTag = uniqueNameDisambiguator(template, peers);
      const label = nameTag ? `${base} · ${nameTag}` : base;
      provisional.set(template.id, label);
      labelCounts.set(label, (labelCounts.get(label) ?? 0) + 1);
    }

    const modeBuckets = new Map<string, GraphTemplateDescriptor[]>();
    for (const template of peers) {
      const label = provisional.get(template.id) ?? base;
      if ((labelCounts.get(label) ?? 0) <= 1) {
        result.set(template.id, label);
        continue;
      }
      const modeTag = distinctModes.size > 1
        ? (template.mode === "inference" ? "generate" : template.mode === "training" ? "train" : null)
        : null;
      const nextLabel = modeTag ? `${label} · ${modeTag}` : label;
      const list = modeBuckets.get(nextLabel) ?? [];
      list.push(template);
      modeBuckets.set(nextLabel, list);
    }

    for (const [label, colliding] of modeBuckets.entries()) {
      if (colliding.length === 1) {
        result.set(colliding[0].id, label);
      } else {
        colliding.forEach((template, idx) => {
          result.set(template.id, `${label} · #${idx + 1}`);
        });
      }
    }
  }
  return result;
}

function modeOrder(mode: GraphTemplateDescriptor["mode"]): number {
  return mode === "inference" ? 0 : mode === "training" ? 1 : 2;
}

/** Filter descriptors using only their explicit metadata and the compact card projection. */
export function filterTemplateGroups(
  catalog: GraphCatalog,
  filters: TemplateFilters,
  gpuFit?: GpuFitFilterContext,
): TemplateGroup[] {
  if (filters.mode === "unset") return [];
  const terms = filters.query.trim().toLocaleLowerCase().split(/\s+/).filter(Boolean);
  const nonReviewKeys = new Set<string>();
  if (!filters.includeCompare) {
    for (const template of catalog.templates) {
      if (!includesReview(template)) nonReviewKeys.add(`${template.backend}\0${template.mode ?? ""}`);
    }
  }
  const grouped = new Map<string, TemplateGroup>();
  for (const template of catalog.templates) {
    if (!filters.includeCompare && includesReview(template) && nonReviewKeys.has(`${template.backend}\0${template.mode ?? ""}`)) {
      continue;
    }
    const summary = catalog.backend_summary?.[template.backend];
    if (filters.mode !== "all" && template.mode !== filters.mode) continue;
    if (filters.task !== "all" && (summary?.task.group || UNKNOWN_TASK) !== filters.task) continue;
    if (filters.subtask && filters.subtask !== "all" && (summary?.task.subtask || "") !== filters.subtask) continue;
    if (filters.license !== "all" && (summary?.license_status || "unknown") !== filters.license) continue;
    if (filters.excludeNonCommercial && (summary?.non_commercial || summary?.license_status === "non_commercial")) continue;
    if (filters.excludeGated && summary?.gated) continue;
    if (filters.fitsGpu && gpuFit?.effectiveProfile && !backendFitsGpuProfile(template.backend, gpuFit.effectiveProfile, gpuFit.backendFit, summary)) {
      continue;
    }
    if (filters.verifiedOnGpu && !gpuFit?.backendFit?.[template.backend]?.verified_on_gpu) {
      continue;
    }
    const searchable = [
      template.name, template.backend, template.variant || "", template.mode || "",
      summary?.display_name || "", summary?.task.group || "", summary?.task.subtask || "", summary?.task.label || "",
      ...(summary?.upstream_search || []),
      ...(summary?.training.flatMap((item) => [item.kind, item.status, item.label]) || []),
      summary?.license_status || "", summary?.license_note || "", summary?.vram_label || "",
      summary?.non_commercial ? "non-commercial nc" : "", summary?.gated ? "gated" : "",
    ].join(" ").toLocaleLowerCase();
    if (!terms.every((term) => searchable.includes(term))) continue;
    let group = grouped.get(template.backend);
    if (!group) {
      group = { backend: template.backend, name: summary?.display_name || template.backend, summary, templates: [] };
      grouped.set(template.backend, group);
    }
    group.templates.push(template);
  }
  const groups = Array.from(grouped.values());
  for (const group of groups) {
    group.templates.sort((a, b) => modeOrder(a.mode) - modeOrder(b.mode) || a.name.localeCompare(b.name) || a.id.localeCompare(b.id));
  }
  return groups.sort((a, b) => a.name.localeCompare(b.name) || a.backend.localeCompare(b.backend));
}
