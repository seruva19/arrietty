import type { GraphSpec } from "./studio-types";
import type { EditorTab } from "./studio-model";

export type WorkflowTabOrigin = "draft" | "template" | "saved";
export type WorkflowTabStatusKind = "draft" | "template" | "saved" | "restored-draft" | "unsaved";

export type WorkflowTabStatus = {
  kind: WorkflowTabStatusKind;
  label: string;
  accessibleLabel: string;
  dirty: boolean;
  description: string;
};

function serializeStable(value: unknown): string | undefined {
  if (value === null || typeof value === "string" || typeof value === "boolean") {
    return JSON.stringify(value);
  }
  if (typeof value === "number") {
    return Number.isFinite(value) ? JSON.stringify(value) : "null";
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => serializeStable(item) ?? "null").join(",")}]`;
  }
  if (value !== null && typeof value === "object") {
    const parts: string[] = [];
    for (const key of Object.keys(value).sort()) {
      const serialized = serializeStable((value as Record<string, unknown>)[key]);
      if (serialized !== undefined) parts.push(`${JSON.stringify(key)}:${serialized}`);
    }
    return `{${parts.join(",")}}`;
  }
  return undefined;
}

export function workflowGraphDigest(graph: GraphSpec): string {
  // React Flow measures nodes while rendering. Those dimensions are not workflow edits.
  const nodes = graph.nodes.map(({ measured, ...node }: GraphSpec["nodes"][number] & { measured?: unknown }) => node);
  const serialized = serializeStable({ ...graph, nodes }) ?? "null";
  let h1 = 0xdeadbeef ^ serialized.length;
  let h2 = 0x41c6ce57 ^ serialized.length;
  for (let index = 0; index < serialized.length; index += 1) {
    const code = serialized.charCodeAt(index);
    h1 = Math.imul(h1 ^ code, 2654435761);
    h2 = Math.imul(h2 ^ code, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return `${serialized.length.toString(36)}-${(h1 >>> 0).toString(36)}-${(h2 >>> 0).toString(36)}`;
}

export function isWorkflowTabOrigin(value: unknown): value is WorkflowTabOrigin {
  return value === "draft" || value === "template" || value === "saved";
}

export function workflowTabMetadata(graph: GraphSpec, origin: WorkflowTabOrigin) {
  return { origin, baselineDigest: workflowGraphDigest(graph), restoredDraft: false };
}

export function markWorkflowTabSaved(tab: EditorTab, workflowId: string, savedGraph: GraphSpec): EditorTab {
  return {
    ...tab,
    workflowId,
    origin: "saved",
    baselineDigest: workflowGraphDigest(savedGraph),
    restoredDraft: false,
  };
}

export function normalizeWorkflowTabMetadata(tab: EditorTab, restoredDraft = tab.restoredDraft === true): EditorTab {
  const hadValidOrigin = isWorkflowTabOrigin(tab.origin);
  const next: EditorTab = { ...tab, restoredDraft };
  if (!hadValidOrigin) {
    delete next.origin;
  }
  if (typeof tab.baselineDigest !== "string" || !tab.baselineDigest.trim()) {
    delete next.baselineDigest;
  }
  if (!next.workflowId && !next.baselineDigest && !hadValidOrigin) {
    next.origin = "draft";
    next.baselineDigest = workflowGraphDigest(next.graph);
  }
  if (!next.workflowId && !next.origin) {
    next.origin = "draft";
  }
  return next;
}

export function workflowTabStatus(tab: Pick<EditorTab, "graph" | "workflowId" | "origin" | "baselineDigest" | "restoredDraft">): WorkflowTabStatus {
  const origin = isWorkflowTabOrigin(tab.origin) ? tab.origin : undefined;
  const hasBaseline = typeof tab.baselineDigest === "string" && Boolean(tab.baselineDigest.trim());
  const matchesBaseline = hasBaseline && workflowGraphDigest(tab.graph) === tab.baselineDigest;
  const restored = tab.restoredDraft === true;
  const incompleteSavedProvenance = (origin === "saved") !== Boolean(tab.workflowId);

  const unsavedLabel = restored ? "Restored · Unsaved" : "Unsaved";
  const accessibleUnsavedLabel = restored ? "restored local draft, unsaved changes" : "unsaved changes";
  if (!hasBaseline) {
    return {
      kind: "unsaved",
      label: unsavedLabel,
      accessibleLabel: accessibleUnsavedLabel,
      dirty: true,
      description: tab.workflowId
        ? "This copy has a saved workflow identity, but its saved revision is not recorded. Treat it as unsaved."
        : "The clean revision of this local copy is not recorded. Treat it as unsaved.",
    };
  }
  if (incompleteSavedProvenance) {
    return {
      kind: "unsaved",
      label: unsavedLabel,
      accessibleLabel: accessibleUnsavedLabel,
      dirty: true,
      description: "Saved-workflow provenance is incomplete for this copy. Treat it as unsaved.",
    };
  }
  if (!matchesBaseline) {
    const source = origin === "saved" && tab.workflowId
      ? "since the last explicit save"
      : origin === "template"
        ? "to this built-in template copy"
        : "in this local draft";
    return {
      kind: "unsaved",
      label: unsavedLabel,
      accessibleLabel: accessibleUnsavedLabel,
      dirty: true,
      description: `Unsaved changes ${source}.`,
    };
  }
  if (origin === "saved" && tab.workflowId) {
    return {
      kind: "saved",
      label: "Saved",
      accessibleLabel: "saved workflow",
      dirty: false,
      description: "Explicitly saved workflow. The open copy matches the saved revision.",
    };
  }
  if (origin === "template") {
    return {
      kind: "template",
      label: "Template",
      accessibleLabel: "built-in template copy",
      dirty: false,
      description: restored
        ? "Built-in template copy restored from browser storage. It has not been explicitly saved as a workflow."
        : "Newly opened built-in template copy. It has not been explicitly saved as a workflow.",
    };
  }
  if (restored) {
    return {
      kind: "restored-draft",
      label: "Restored draft",
      accessibleLabel: "restored local draft",
      dirty: false,
      description: "Local draft restored from browser storage. It has not been explicitly saved as a workflow.",
    };
  }
  return {
    kind: "draft",
    label: "Draft",
    accessibleLabel: "local draft",
    dirty: false,
    description: "Local draft. It has not been explicitly saved as a workflow.",
  };
}
