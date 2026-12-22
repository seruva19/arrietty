import { graphUsesKnownTypes, requireCurrentGraph } from "./studio-graph-format";
import { makeTabId, type EditorTab } from "./studio-model";
import { normalizeWorkflowTabMetadata } from "./studio-workflow-state";

export const MAX_RECENTLY_CLOSED_TABS = 5;

export function readRecentlyClosedTabs(value: unknown, knownTypes: Set<string>) {
  const tabs: EditorTab[] = [];
  const incompatible: unknown[] = [];
  if (value === undefined) return { tabs, incompatible };
  if (!Array.isArray(value)) return { tabs, incompatible: [{ recentlyClosedTabs: value }] };

  for (const item of value.slice(-MAX_RECENTLY_CLOSED_TABS)) {
    try {
      if (!item || typeof item !== "object" || Array.isArray(item)) throw new Error("Invalid closed tab");
      const graph = requireCurrentGraph(item.graph);
      if (!graphUsesKnownTypes(graph, knownTypes)) throw new Error("Unknown node type");
      const id = typeof item.id === "string" && item.id.trim() ? item.id : makeTabId();
      const selectedNodeId = typeof item.selectedNodeId === "string" && graph.nodes.some((node) => node.id === item.selectedNodeId)
        ? item.selectedNodeId : null;
      const tab: EditorTab = { id, graph, selectedNodeId };
      if (typeof item.workflowId === "string" && item.workflowId) tab.workflowId = item.workflowId;
      if (item.origin !== undefined) tab.origin = item.origin as EditorTab["origin"];
      if (typeof item.baselineDigest === "string") tab.baselineDigest = item.baselineDigest;
      if (typeof item.restoredDraft === "boolean") tab.restoredDraft = item.restoredDraft;
      const viewport = item.viewport;
      if (viewport && typeof viewport === "object" && Number.isFinite(viewport.x) && Number.isFinite(viewport.y)
          && Number.isFinite(viewport.zoom) && viewport.zoom > 0) {
        tab.viewport = { x: viewport.x, y: viewport.y, zoom: viewport.zoom };
      }
      tabs.push(normalizeWorkflowTabMetadata(tab));
    } catch {
      incompatible.push(item);
    }
  }
  return { tabs, incompatible };
}
