import { describe, expect, it } from "vitest";
import { inferenceCheckpointDisplay } from "./WorkflowReviewPanel";
import { GRAPH_VERSION } from "./studio-version";
import type { GraphEdge, GraphNode, GraphSpec } from "./studio-types";

function node(id: string, type: string, params: Record<string, unknown> = {}): GraphNode {
  return { id, type, params, position: { x: 0, y: 0 } };
}

function edge(source: string, target: string): GraphEdge {
  return { source, source_port: "checkpoints", target, target_port: "checkpoints" };
}

function display(nodes: GraphNode[], edges: GraphEdge[]) {
  const graph: GraphSpec = { version: GRAPH_VERSION, name: "Inference workflow", nodes, edges };
  return inferenceCheckpointDisplay(graph, nodes.find((item) => item.id === "inference")!);
}

describe("inference checkpoint display", () => {
  it("shows an explicitly selected checkpoint connected directly", () => {
    const result = display([
      node("stack", "checkpoint_index", { selected_checkpoint_name: "epoch-4", workflow_name: "Training" }),
      node("inference", "inference_demo"),
    ], [edge("stack", "inference")]);

    expect(result.name).toBe("epoch-4");
    expect(result.detail).toBe("from Training");
    expect(result.checkpoint?.id).toBe("stack");
  });

  it("traverses a quality gate to the selected checkpoint stack", () => {
    const result = display([
      node("stack", "checkpoint_index", { selected_checkpoint_name: "final_adapter", workflow_name: "EzAudio S3" }),
      node("quality", "adapter_quality_gate"),
      node("inference", "inference_ezaudio"),
    ], [edge("stack", "quality"), edge("quality", "inference")]);

    expect(result.name).toBe("final_adapter");
    expect(result.detail).toBe("from EzAudio S3");
  });

  it("uses Auto latest only when the resolved stack has no explicit selection", () => {
    const result = display([
      node("stack", "checkpoint_index", { workflow_name: "Training" }),
      node("quality", "adapter_quality_gate"),
      node("inference", "inference_demo"),
    ], [edge("stack", "quality"), edge("quality", "inference")]);

    expect(result.name).toBe("Auto latest");
    expect(result.checkpoint?.id).toBe("stack");
  });

  it("does not call a selected path Auto latest when its display name is absent", () => {
    const result = display([
      node("stack", "checkpoint_index", { selected_checkpoint_path: "/owned/run/final_adapter" }),
      node("inference", "inference_demo"),
    ], [edge("stack", "inference")]);

    expect(result.name).toBe("Selected checkpoint");
    expect(result.checkpoint?.id).toBe("stack");
  });

  it("reports a missing checkpoint stack as missing wiring", () => {
    const result = display([node("inference", "inference_demo")], []);

    expect(result).toEqual({ checkpoint: null, name: "No checkpoint stack", detail: "connect a Checkpoint Stack" });
  });

  it("terminates on cycles and still resolves one unique upstream stack", () => {
    const result = display([
      node("stack", "checkpoint_index", { selected_checkpoint_name: "safe" }),
      node("quality-a", "adapter_quality_gate"),
      node("quality-b", "adapter_quality_gate"),
      node("inference", "inference_demo"),
    ], [edge("stack", "quality-a"), edge("quality-a", "quality-b"), edge("quality-b", "quality-a"), edge("quality-b", "inference")]);

    expect(result.name).toBe("safe");
    expect(result.checkpoint?.id).toBe("stack");
  });

  it("reports ambiguous upstream stacks without choosing one", () => {
    const result = display([
      node("stack-a", "checkpoint_index", { selected_checkpoint_name: "first" }),
      node("stack-b", "checkpoint_index", { selected_checkpoint_name: "second" }),
      node("quality", "adapter_quality_gate"),
      node("inference", "inference_demo"),
    ], [edge("stack-a", "quality"), edge("stack-b", "quality"), edge("quality", "inference")]);

    expect(result).toEqual({ checkpoint: null, name: "Multiple checkpoint stacks", detail: "resolve graph wiring" });
  });
});
