import type { GraphSpec } from "./studio-types";
import { deepClone } from "./studio-utils";
import { GRAPH_VERSION } from "./studio-version";

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/** Validate the current JSON graph format and return an independent layout copy. */
export function requireCurrentGraph(graph: unknown): GraphSpec {
  if (!isRecord(graph)) {
    throw new Error("Invalid graph shape: expected an object.");
  }

  const version = graph.version;
  if (!Object.prototype.hasOwnProperty.call(graph, "version") || version === undefined || version === null) {
    throw new Error(`Unsupported graph version: missing; expected ${GRAPH_VERSION}.`);
  }
  if (version !== GRAPH_VERSION) {
    const actual = typeof version === "string" ? JSON.stringify(version) : String(version);
    throw new Error(`Unsupported graph version: ${actual}; expected numeric version ${GRAPH_VERSION}.`);
  }

  if (typeof graph.name !== "string" || !Array.isArray(graph.nodes) || !Array.isArray(graph.edges)) {
    throw new Error("Invalid graph shape: expected a string name and node and edge arrays.");
  }
  graph.nodes.forEach((node: unknown, index: number) => {
    if (
      !isRecord(node) ||
      typeof node.id !== "string" ||
      typeof node.type !== "string" ||
      !isRecord(node.params) ||
      !isRecord(node.position) ||
      typeof node.position.x !== "number" ||
      !Number.isFinite(node.position.x) ||
      typeof node.position.y !== "number" ||
      !Number.isFinite(node.position.y)
    ) {
      throw new Error(`Invalid graph shape: node ${index} must have string id/type, object params, and a finite position.`);
    }
    if (
      node.control_state !== undefined &&
      (typeof node.control_state !== "string" || !["active", "bypassed", "muted"].includes(node.control_state))
    ) {
      throw new Error(`Invalid graph shape: node ${node.id} control_state must be active, bypassed, or muted.`);
    }
    if (node.hide_unused_optional_ports !== undefined && typeof node.hide_unused_optional_ports !== "boolean") {
      throw new Error(`Invalid graph shape: node ${node.id} hide_unused_optional_ports must be a boolean.`);
    }
  });
  graph.edges.forEach((edge: unknown, index: number) => {
    if (
      !isRecord(edge) ||
      typeof edge.source !== "string" ||
      typeof edge.source_port !== "string" ||
      typeof edge.target !== "string" ||
      typeof edge.target_port !== "string"
    ) {
      throw new Error(`Invalid graph shape: edge ${index} must have string endpoints and ports.`);
    }
  });

  return deepClone(graph as unknown as GraphSpec);
}

export function graphUsesKnownTypes(graph: GraphSpec, knownTypes: Set<string>): boolean {
  return graph.nodes.every((node) => knownTypes.has(node.type));
}
