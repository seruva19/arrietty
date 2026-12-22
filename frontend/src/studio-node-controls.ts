import type { CatalogNodeType, NodeControlState, NodeControlSupport } from "./studio-types";

export type NodeControlAction = "bypass" | "mute";

export const controlStateForAction: Record<NodeControlAction, Exclude<NodeControlState, "active">> = {
  bypass: "bypassed",
  mute: "muted",
};

export function nodeControlSupport(nodeType: CatalogNodeType | undefined): NodeControlSupport {
  return {
    bypass: nodeType?.control?.bypass === true,
    mute: nodeType?.control?.mute === true,
  };
}

export function nodeControlSupportHint(action: NodeControlAction): string {
  return action === "bypass"
    ? "Bypass is available only on pass-through processing and gate nodes."
    : "Mute is available only on review and observer nodes.";
}

export function nodeControlActionLabel(action: NodeControlAction, active: boolean): string {
  if (action === "bypass") return active ? "bypassed" : "bypass removed";
  return active ? "muted" : "mute removed";
}
