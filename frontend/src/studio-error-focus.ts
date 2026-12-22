import type { CatalogNodeType, GraphSpec } from "./studio-types";

export type GraphErrorTarget = {
  nodeId: string;
  fieldKey?: string;
  portKey?: string;
};

function escaped(value: string) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function identifierIndex(message: string, value: string) {
  if (!value.trim()) return -1;
  const match = new RegExp(`(^|[^a-z0-9_-])${escaped(value)}(?=$|[^a-z0-9_-])`, "i").exec(message);
  return match ? match.index + match[1].length : -1;
}

function fieldIndex(message: string, key: string, label: string) {
  const keyIndex = identifierIndex(message, key);
  const labelIndex = label.trim() ? message.toLowerCase().indexOf(label.trim().toLowerCase()) : -1;
  if (keyIndex < 0) return labelIndex;
  if (labelIndex < 0) return keyIndex;
  return Math.min(keyIndex, labelIndex);
}

/** Resolve backend validation text to an editor location without changing the error itself. */
export function identifyGraphErrorTarget(
  message: string,
  graph: GraphSpec,
  nodeTypeMap: Map<string, CatalogNodeType>,
): GraphErrorTarget | null {
  const explicitNodes = graph.nodes
    .map((node) => ({ node, index: identifierIndex(message, node.id) }))
    .filter(({ index }) => index >= 0)
    .sort((left, right) => left.index - right.index);

  let targetNode = explicitNodes[0]?.node;
  if (!targetNode) {
    const describedNodes = graph.nodes
      .map((node) => {
        const nodeType = nodeTypeMap.get(node.type);
        const indexes = [identifierIndex(message, node.type)];
        if (nodeType?.title) indexes.push(message.toLowerCase().indexOf(nodeType.title.toLowerCase()));
        return { node, index: indexes.filter((index) => index >= 0).sort((a, b) => a - b)[0] ?? -1 };
      })
      .filter(({ index }) => index >= 0)
      .sort((left, right) => left.index - right.index);
    if (describedNodes.length === 1) targetNode = describedNodes[0].node;
  }

  const fieldMatches = graph.nodes.flatMap((node) => {
    const fields = nodeTypeMap.get(node.type)?.fields || [];
    return fields
      .map((field) => ({ node, field, index: fieldIndex(message, field.key, field.label) }))
      .filter(({ index }) => index >= 0);
  });

  if (targetNode) {
    const field = fieldMatches
      .filter((match) => match.node.id === targetNode.id)
      .sort((left, right) => left.index - right.index)[0]?.field;
    return { nodeId: targetNode.id, ...(field ? { fieldKey: field.key } : {}) };
  }

  const matchingNodeIds = new Set(fieldMatches.map((match) => match.node.id));
  if (matchingNodeIds.size === 1) {
    const match = fieldMatches.sort((left, right) => left.index - right.index)[0];
    return { nodeId: match.node.id, fieldKey: match.field.key };
  }
  return null;
}

/** Focus the field after React has opened and rendered the inspector. */
export function focusGraphErrorTarget(target: GraphErrorTarget) {
  const panel = document.getElementById("workflow-tools-panel");
  if (!panel || panel.getAttribute("aria-hidden") === "true" || panel.hasAttribute("inert")) return false;
  // Canvas nodes can have the same data-node-id. Only focus the open inspector.
  const inspector = [...panel.querySelectorAll<HTMLElement>("[data-node-id]")]
    .find((element) => element.dataset.nodeId === target.nodeId);
  if (!inspector) return false;
  if (target.portKey) {
    const port = [...inspector.querySelectorAll<HTMLElement>("[data-input-port]")]
      .find((element) => element.dataset.inputPort === target.portKey);
    if (!port) return false;
    const inputs = port.closest("details");
    if (inputs) inputs.open = true;
    port.focus();
    return document.activeElement === port;
  }
  const field = target.fieldKey
    ? [...inspector.querySelectorAll<HTMLElement>("[data-field-key]")]
      .find((element) => element.dataset.fieldKey === target.fieldKey)
    : null;
  if (target.fieldKey && !field) return false;
  if (field?.closest("[hidden]")) {
    inspector.dispatchEvent(new Event("arrietty:reveal-inspector-field"));
    requestAnimationFrame(() => {
      if (inspector.isConnected && !field.closest("[hidden]")) focusGraphErrorTarget(target);
    });
    return false;
  }
  const selector = "input:not([disabled]), select:not([disabled]), textarea:not([disabled]), button:not([disabled]), [contenteditable='true'], [tabindex]:not([tabindex='-1'])";
  const focusTarget = field
    ? (field.matches(selector) ? field : field.querySelector<HTMLElement>(selector))
    : inspector;
  if (!focusTarget || focusTarget.closest("[hidden], [inert], [aria-hidden='true']")) return false;
  focusTarget.focus();
  if (focusTarget instanceof HTMLInputElement || focusTarget instanceof HTMLTextAreaElement) {
    focusTarget.select();
  }
  return document.activeElement === focusTarget;
}
