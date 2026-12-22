import { describe, expect, it } from "vitest";
import { graphUsesKnownTypes, requireCurrentGraph } from "./studio-graph-format";
import { layoutExampleGraph } from "./studio-layout";
import { makeEditorTab } from "./studio-model";
import type { GraphSpec } from "./studio-types";
import { GRAPH_VERSION } from "./studio-version";

function currentGraph(): GraphSpec {
  return {
    version: GRAPH_VERSION,
    name: "Current",
    nodes: [
      { id: "ace", type: "model_acestep", params: { nested: { labels: ["keep"] } }, position: { x: 913, y: 547 } },
      { id: "song", type: "model_songbloom", params: {}, position: { x: 600, y: 300 } },
      { id: "adapter", type: "lora_adapter", params: {}, position: { x: 900, y: 300 } },
      { id: "optimizer", type: "optimizer", params: {}, position: { x: 1200, y: 700 } },
    ],
    edges: [{ source: "adapter", source_port: "adapter", target: "optimizer", target_port: "adapter" }],
  };
}

describe("requireCurrentGraph", () => {
  it("accepts explicit version 8 and deeply clones without rewriting the graph", () => {
    expect(GRAPH_VERSION).toBe(8);
    const original = currentGraph();
    const before = JSON.stringify(original);
    const clone = requireCurrentGraph(original);

    expect(clone).toStrictEqual(original);
    expect(clone).not.toBe(original);
    expect(clone.nodes).not.toBe(original.nodes);
    expect(clone.nodes[0]).not.toBe(original.nodes[0]);
    expect(clone.nodes[0].params).not.toBe(original.nodes[0].params);
    expect(clone.nodes[0].position).not.toBe(original.nodes[0].position);
    expect(clone.edges).not.toBe(original.edges);
    expect(clone.edges[0]).not.toBe(original.edges[0]);

    (clone.nodes[0].params.nested as { labels: string[] }).labels.push("changed");
    clone.nodes[0].position.x = 999;
    clone.edges[0].target = "changed";
    expect(JSON.stringify(original)).toBe(before);
  });

  it("provides an independent current graph for layout and editor tabs", () => {
    const original = currentGraph();
    const before = JSON.stringify(original);
    const laidOut = layoutExampleGraph(requireCurrentGraph(original), new Map());
    expect(laidOut.nodes[0].position).not.toEqual(original.nodes[0].position);
    expect(JSON.stringify(original)).toBe(before);

    const tab = makeEditorTab(original, "tab-1");
    expect(tab.graph).toStrictEqual(original);
    expect(tab.graph).not.toBe(original);
    expect(tab.selectedNodeId).toBe("ace");
    expect(() => makeEditorTab(
      { name: "Missing", nodes: [], edges: [] } as unknown as GraphSpec,
      "invalid",
    )).toThrow("Unsupported graph version: missing; expected 8.");
  });

  it("rejects missing, old, future, null, and nonnumeric versions without mutation", () => {
    const base = currentGraph();
    const cases: Array<[unknown, string]> = [
      [{ name: base.name, nodes: base.nodes, edges: base.edges }, "Unsupported graph version: missing; expected 8."],
      [{ ...base, version: 7 }, "Unsupported graph version: 7; expected numeric version 8."],
      [{ ...base, version: 9 }, "Unsupported graph version: 9; expected numeric version 8."],
      [{ ...base, version: null }, "Unsupported graph version: missing; expected 8."],
      [{ ...base, version: "8" }, "Unsupported graph version: \"8\"; expected numeric version 8."],
    ];
    for (const [candidate, message] of cases) {
      const before = JSON.stringify(candidate);
      expect(() => requireCurrentGraph(candidate)).toThrow(message);
      expect(JSON.stringify(candidate)).toBe(before);
    }

    const inherited = Object.assign(Object.create({ version: GRAPH_VERSION }), {
      name: "Inherited", nodes: [], edges: [],
    });
    expect(() => requireCurrentGraph(inherited)).toThrow("Unsupported graph version: missing; expected 8.");
  });

  it("rejects malformed basic graph, node, position, and edge shapes", () => {
    const node = { id: "n", type: "optimizer", params: {}, position: { x: 0, y: 0 } };
    const malformed: unknown[] = [
      null,
      [],
      { version: 8, name: 42, nodes: [], edges: [] },
      { version: 8, name: "Bad", nodes: {}, edges: [] },
      { version: 8, name: "Bad", nodes: [], edges: null },
      { version: 8, name: "Bad", nodes: [null], edges: [] },
      { version: 8, name: "Bad", nodes: [{ ...node, params: [] }], edges: [] },
      { version: 8, name: "Bad", nodes: [{ ...node, position: { x: 0, y: NaN } }], edges: [] },
      { version: 8, name: "Bad", nodes: [], edges: [{ source: "n", source_port: "out", target: "m" }] },
    ];
    for (const candidate of malformed) {
      expect(() => requireCurrentGraph(candidate)).toThrow("Invalid graph shape");
    }
  });
});

describe("graphUsesKnownTypes", () => {
  it("continues to use catalog membership, including current model and optimizer names", () => {
    const graph = requireCurrentGraph(currentGraph());
    const known = new Set(["model_acestep", "model_songbloom", "lora_adapter", "optimizer"]);
    expect(graphUsesKnownTypes(graph, known)).toBe(true);
    expect(graphUsesKnownTypes(graph, new Set(["model_acestep", "model_songbloom", "lora_adapter"]))).toBe(false);
    expect(graphUsesKnownTypes({ ...graph, nodes: [] }, new Set<string>())).toBe(true);

    const custom = { ...graph, nodes: [{ ...graph.nodes[0], type: "catalog_custom" }] };
    expect(graphUsesKnownTypes(custom, new Set(["catalog_custom"]))).toBe(true);
  });
});
