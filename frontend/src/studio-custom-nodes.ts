import type { CustomNodesStatus, GraphCatalog } from "./studio-types";
import { fetchJson } from "./studio-utils";

export const CUSTOM_NODE_CONFIG_KEYS = [
  "auto_scan_custom_nodes",
  "hot_reload_custom_nodes",
  "poll_interval_seconds",
  "strict_validation",
] as const;

export function customNodesConfigPayload(params: Record<string, unknown>): Record<string, unknown> {
  return Object.fromEntries(
    CUSTOM_NODE_CONFIG_KEYS
      .filter((key) => params[key] !== undefined)
      .map((key) => [key, params[key]]),
  );
}

/** Apply Custom Nodes control fields and refresh the catalog only on a server revision change. */
export async function postCustomNodesConfig(
  params: Record<string, unknown>,
  previousRevision: number | undefined,
  refreshCatalog: () => Promise<GraphCatalog>,
): Promise<CustomNodesStatus | null> {
  const payload = customNodesConfigPayload(params);
  if (!Object.keys(payload).length) return null;
  const status = await fetchJson<CustomNodesStatus>("/api/custom-nodes/config", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  if (status.revision !== previousRevision) await refreshCatalog();
  return status;
}
