import type { CatalogNodeType, CommandResult } from "./studio-types";
import { matchesNodeQuery } from "./studio-utils";

export function buildContextResults(
  visibleNodeTypes: CatalogNodeType[],
  query: string,
  menuOpen: boolean,
): CommandResult[] {
  if (!menuOpen) return [];
  return visibleNodeTypes
    .filter((nodeType) => matchesNodeQuery(nodeType, query))
    .map((nodeType) => ({
      nodeType,
      existingNodeId: null,
      blocked: false,
      note: nodeType.description || "",
    }))
    .slice(0, 40);
}
