import { describe, expect, it } from "vitest";
import { readWorkflowBundle } from "./workflow-export";
import { GRAPH_VERSION } from "./studio-version";
import type { GraphCatalog, GraphSpec } from "./studio-types";

const catalog: GraphCatalog = {
  version: GRAPH_VERSION, templates: [], saved_workflows: [],
  node_types: [{ type: "known", title: "Known", category: "model" }],
};
const graph: GraphSpec = {
  version: GRAPH_VERSION, name: "Saved workflow", edges: [],
  nodes: [{ id: "n1", type: "known", position: { x: 90, y: -200 }, params: { expert_setting: 31 } }],
};
const bundle = (value: GraphSpec) => JSON.stringify({ format: "arrietty-workflow-bundle", version: 1, graph: value });

describe("workflow bundle import", () => {
  it("preserves layout and expert settings", () => {
    expect(readWorkflowBundle(bundle(graph), catalog)).toEqual(graph);
  });

  it("rejects an unsupported version or an unavailable node type", () => {
    expect(() => readWorkflowBundle(bundle({ ...graph, version: 7 }), catalog)).toThrow("Unsupported graph version");
    expect(() => readWorkflowBundle(bundle({ ...graph, nodes: [{ ...graph.nodes[0], type: "missing" }] }), catalog))
      .toThrow("Unavailable node types: missing");
  });
});
