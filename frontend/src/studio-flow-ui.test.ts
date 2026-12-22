import { describe, expect, it, vi } from "vitest";
import { buildFlowEdges, buildFlowNodes, summarizeNode } from "./studio-flow";
import { GRAPH_VERSION } from "./studio-version";
import type { CatalogNodeType, FieldSpec, GraphSpec } from "./studio-types";
import { visibleNodeFields } from "./studio-node-fields";

const graph: GraphSpec = {
  version: GRAPH_VERSION,
  name: "Preflight demo",
  nodes: [
    { id: "dataset", type: "dataset_source", params: { manifest: "data.csv", hidden_option: "x" }, position: { x: 0, y: 0 } },
    { id: "preflight", type: "training_preflight", params: {}, position: { x: 200, y: 0 } },
  ],
  edges: [],
};
const nodeTypeMap = new Map<string, CatalogNodeType>([
  ["dataset_source", {
    type: "dataset_source", title: "Dataset", category: "data", summary_fields: ["manifest"],
    description: "Detailed dataset configuration instructions.",
    fields: [
      { key: "manifest", label: "Manifest", kind: "path", default: "", required: true },
      { key: "hidden_option", label: "Advanced option", kind: "string", default: "" },
    ],
  }],
  ["training_preflight", { type: "training_preflight", title: "Training Preflight", category: "evaluation" }],
]);

describe("buildFlowNodes UI contracts", () => {
  it("summarizes enabled model optimizations without displaying defaults", () => {
    const type = "model_optimization";
    const fields: FieldSpec[] = [
      { key: "quantization_mode", label: "Frozen Weight Mode", kind: "select", default: "none" },
      { key: "gradient_checkpointing", label: "Gradient Checkpointing", kind: "boolean", default: false },
      { key: "offload_encoder", label: "Offload Encoder", kind: "boolean", default: false },
    ];
    const types = new Map<string, CatalogNodeType>([[type, {
      type, title: "Model Optimization", category: "training", fields, summary_fields: fields.map(({ key }) => key),
    }]]);
    const node = { id: "optimization", type, position: { x: 0, y: 0 },
      params: { quantization_mode: "nf4", gradient_checkpointing: true, offload_encoder: false } };
    const summary = summarizeNode(node.id, new Map([[node.id, node]]), types);
    expect(summary).toContain("Frozen Weight Mode: nf4");
    expect(summary).toContain("Gradient Checkpointing");
    expect(summary).not.toContain("Offload Encoder");
  });

  it("uses only the connected visible target duration and gives a sampler priority", () => {
    const source = (id: string, type: string, duration_seconds: number) =>
      ({ id, type, params: { duration_seconds }, position: { x: 0, y: 0 } });
    const output = source("out", "inference_test", 0);
    const prompt = source("prompt", "generation_prompt", 60);
    const sampler = source("sampler", "musicgen_sampling", 15);
    const other = source("other", "generation_prompt", 100);
    const duration = (sources: GraphSpec["nodes"]) => buildFlowNodes({
      graph: { ...graph, nodes: [output, ...sources, other],
        edges: sources.map(({ id }) => ({ source: id, source_port: id, target: output.id, target_port: id })) },
      nodeTypeMap, selectedNodeId: null, activeConnection: null, onDelete: vi.fn(), onParamChange: vi.fn(),
    })[0].data.targetDuration;
    expect(duration([sampler, prompt])).toBe(15);
    expect(duration([prompt])).toBe(60);
    expect(duration([{ ...prompt, hidden_fields: ["duration_seconds"] }])).toBeUndefined();
    expect(duration([])).toBeUndefined();
  });

  it("only exposes an inference preview on the node that produced it", () => {
    const type = "inference_test";
    const types = new Map(nodeTypeMap).set(type, { type, title: "Inference", category: "evaluation" });
    const workflow = { ...graph, nodes: ["a", "b"].map((id) => ({ id, type, params: {}, position: { x: 0, y: 0 } })) };
    const audio = { artifact_id: "one", kind: "sample", name: "result.wav", relative_path: "result.wav",
      size_bytes: 1, modified_at: 1, run_id: "run", run_label: "Run", workflow_name: graph.name };
    const [a, b] = buildFlowNodes({
      graph: workflow, nodeTypeMap: types, selectedNodeId: null, activeConnection: null,
      comparisonSamplesByNode: new Map([["a", [audio]]]), comparisonRunningByNode: new Set(["b"]),
      onDelete: vi.fn(), onParamChange: vi.fn(),
    });
    expect(a.data).toMatchObject({ comparisonSamples: [audio], comparisonRunning: false });
    expect(b.data).toMatchObject({ comparisonSamples: [], comparisonRunning: true });
  });
  it("keeps connection paths readable at the overview zoom floor", () => {
    const connectedGraph: GraphSpec = {
      ...graph,
      edges: [{ source: "dataset", source_port: "dataset", target: "preflight", target_port: "dataset" }],
    };
    expect(buildFlowEdges(connectedGraph)[0].style?.strokeWidth).toBe(2.1);
    expect(buildFlowEdges(connectedGraph, { selectedEdgeId: "dataset:dataset->preflight:dataset" })[0].style?.strokeWidth).toBe(3.2);
  });

  it("collapses logical stages and separates basic from advanced fields", () => {
    const nodes = buildFlowNodes({
      graph, nodeTypeMap, selectedNodeId: "dataset", activeConnection: null,
      collapsedStages: new Set(["data"]), onDelete: vi.fn(), onParamChange: vi.fn(),
    });
    const dataset = nodes.find((node) => node.id === "dataset")!;
    expect(dataset.hidden).toBe(true);
    expect(dataset.data.fields.map((field) => field.key)).toEqual(["manifest"]);
    expect(dataset.data.advancedFields.map((field) => field.key)).toEqual(["hidden_option"]);
  });

  it("feeds graph-wide blockers into the preflight node", () => {
    const nodes = buildFlowNodes({
      graph, nodeTypeMap, selectedNodeId: null, activeConnection: null,
      onDelete: vi.fn(), onParamChange: vi.fn(),
    });
    const items = nodes.find((node) => node.id === "preflight")!.data.preflightItems!;
    expect(items.find((item) => item.label === "Dataset")).toMatchObject({
      state: "warning", value: expect.stringContaining("Files unchecked"),
    });
    expect(items.find((item) => item.label === "Backend")?.state).toBe("error");
  });

  it("hides backend-inapplicable fields on a node instance", () => {
    const node = { ...graph.nodes[0], hidden_fields: ["hidden_option"] };
    expect(visibleNodeFields(node, nodeTypeMap.get("dataset_source")).map((field) => field.key)).toEqual(["manifest"]);
  });

  it("keeps detailed catalog descriptions out of the canvas summary", () => {
    const noSummaryGraph = {
      ...graph,
      nodes: graph.nodes.map((node) => node.id === "dataset" ? { ...node, params: {} } : node),
    };
    const nodes = buildFlowNodes({
      graph: noSummaryGraph, nodeTypeMap, selectedNodeId: null, activeConnection: null,
      onDelete: vi.fn(), onParamChange: vi.fn(),
    });

    expect(nodes.find((node) => node.id === "dataset")!.data.summary).toBe("");
  });

  it("marks every node for inline expansion when the Arrietty preference is enabled", () => {
    const nodes = buildFlowNodes({
      graph, nodeTypeMap, selectedNodeId: null, expandAllNodes: true, activeConnection: null,
      onDelete: vi.fn(), onParamChange: vi.fn(),
    });

    expect(nodes.every((node) => node.data.expandAllNodes)).toBe(true);
    expect(nodes.find((node) => node.id === "dataset")!.data.selected).toBe(false);
  });

  it("omits specialized inspector-only fields from canvas field data", () => {
    const specializedGraph: GraphSpec = {
      version: GRAPH_VERSION,
      name: "Specialized fields",
      nodes: [
        { id: "comparison", type: "cross_run_comparison", params: { selected_run_ids: "[\"run-a\"]", compare_base: true }, position: { x: 0, y: 0 } },
        { id: "coverage", type: "evaluation_coverage_report", params: { selected_run_id: "run-a", min_samples: 5, output_label: "coverage-out" }, position: { x: 200, y: 0 } },
      ],
      edges: [],
    };
    const specializedTypes = new Map<string, CatalogNodeType>([
      ["cross_run_comparison", {
        type: "cross_run_comparison", title: "Comparison", category: "evaluation", summary_fields: ["selected_run_ids", "compare_base"],
        fields: [
          { key: "selected_run_ids", label: "Selected run IDs", kind: "string", default: "[]" },
          { key: "compare_base", label: "Compare base", kind: "boolean", default: true },
        ],
      }],
      ["evaluation_coverage_report", {
        type: "evaluation_coverage_report", title: "Coverage", category: "evaluation", summary_fields: ["selected_run_id", "min_samples", "output_label"],
        fields: [
          { key: "selected_run_id", label: "Selected run", kind: "string", default: "" },
          { key: "selected_execution_id", label: "Selected execution", kind: "string", default: "" },
          { key: "group_by", label: "Group by", kind: "string", default: "" },
          { key: "confidence_percent", label: "Confidence", kind: "number", default: 95 },
          { key: "resamples", label: "Resamples", kind: "integer", default: 1000 },
          { key: "seed", label: "Seed", kind: "integer", default: 0 },
          { key: "min_samples", label: "Minimum samples", kind: "integer", default: 5 },
          { key: "output_label", label: "Output label", kind: "string", default: "" },
        ],
      }],
    ]);

    const nodes = buildFlowNodes({
      graph: specializedGraph, nodeTypeMap: specializedTypes, selectedNodeId: null, activeConnection: null,
      onDelete: vi.fn(), onParamChange: vi.fn(),
    });
    const keys = (id: string) => {
      const flowNode = nodes.find((node) => node.id === id)!;
      return [...flowNode.data.fields, ...flowNode.data.advancedFields].map((field) => field.key);
    };
    expect(keys("comparison")).toEqual(["compare_base"]);
    expect(keys("coverage")).toEqual(["output_label"]);
    const comparison = nodes.find((node) => node.id === "comparison")!;
    const coverage = nodes.find((node) => node.id === "coverage")!;
    expect(comparison.data.summary).toBe("Compare base: on");
    expect(coverage.data.summary).toBe("Output label: coverage-out");
  });

  it("builds a 150-node workflow without quadratic edge-count scans", () => {
    const largeType: CatalogNodeType = {
      type: "large_node", title: "Large node", category: "core",
      inputs: [{ key: "in", label: "In", kind: "dataset" }],
      outputs: [{ key: "out", label: "Out", kind: "dataset" }],
    };
    const nodes = Array.from({ length: 150 }, (_, index) => ({
      id: `node-${index}`,
      type: largeType.type,
      params: {},
      position: { x: (index % 15) * 260, y: Math.floor(index / 15) * 180 },
    }));
    const edges = nodes.slice(1).map((node, index) => ({
      source: nodes[index].id,
      source_port: "out",
      target: node.id,
      target_port: "in",
    }));
    const startedAt = performance.now();
    const flowNodes = buildFlowNodes({
      graph: { version: GRAPH_VERSION, name: "Large workflow", nodes, edges },
      nodeTypeMap: new Map([[largeType.type, largeType]]),
      selectedNodeId: null,
      activeConnection: null,
      onDelete: vi.fn(),
      onParamChange: vi.fn(),
    });

    expect(flowNodes).toHaveLength(150);
    expect(flowNodes[75].data.inputs[0].connectedCount).toBe(1);
    expect(flowNodes[75].data.outputs[0].connectedCount).toBe(1);
    expect(performance.now() - startedAt).toBeLessThan(500);
  });
});
