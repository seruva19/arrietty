import { render, screen } from "@testing-library/react";
import type { ComponentType } from "react";
import { describe, expect, it, vi } from "vitest";
import simpleTemplate from "../../configs/acestep/workflow-inference.json";
import reviewTemplate from "../../configs/acestep/workflow-inference-review.json";
import { ArriettyNode, type ArriettyNodeData } from "./ArriettyNode";
import { NodeInspector } from "./NodeInspector";
import { buildFlowNodes } from "./studio-flow";
import type { CatalogNodeType, GraphNode, GraphSpec } from "./studio-types";

const CanvasNode = ArriettyNode as ComponentType<{ data: ArriettyNodeData }>;
const comparisonType: CatalogNodeType = {
  type: "inference_acestep",
  title: "ACE-Step Base vs LoRA Comparison",
  category: "evaluation",
  fields: [{ key: "compare_base", label: "Compare Base vs LoRA", kind: "boolean", default: true }],
};

function templateNode(template: { nodes: GraphNode[] }): GraphNode {
  const node = template.nodes.find((item) => item.type === "inference_acestep");
  if (!node) throw new Error("ACE-Step inference node missing from template");
  return node;
}

function checkTitles(node: GraphNode, nodeType: CatalogNodeType, title: string) {
  const graph: GraphSpec = { version: 1, name: "Title test", nodes: [node], edges: [] };
  const [canvas] = buildFlowNodes({
    graph, nodeTypeMap: new Map([[nodeType.type, nodeType]]), selectedNodeId: node.id,
    activeConnection: null, onDelete: vi.fn(), onParamChange: vi.fn(),
  });
  const { container, unmount } = render(<>
    <CanvasNode data={canvas.data} />
    <NodeInspector node={node} nodeType={nodeType} onParamChange={vi.fn()} />
  </>);
  expect(container.querySelector(".node-header-title")?.textContent).toBe(title);
  expect(screen.getByRole("heading", { name: title })).toBeTruthy();
  unmount();
}

describe("inference instance titles", () => {
  it("reflects comparison settings in canvas and inspector without changing catalog titles", () => {
    const simple = templateNode(simpleTemplate);
    const review = templateNode(reviewTemplate);
    expect(simple.params.compare_base).toBe(false);
    expect(review.params.compare_base).toBe(true);
    checkTitles(simple, comparisonType, "ACE-Step Inference");
    checkTitles(review, comparisonType, comparisonType.title);
    checkTitles({ ...simple, params: {} }, comparisonType, comparisonType.title);
    checkTitles({ ...simple, params: { compare_base: null } }, comparisonType, comparisonType.title);

    const fineTunedType: CatalogNodeType = {
      ...comparisonType,
      title: "Example Base vs Fine-tuned Comparison",
      fields: [{ key: "compare_base", label: "Compare Base vs Fine-tuned", kind: "boolean", default: false }],
    };
    checkTitles({ ...simple, params: {} }, fineTunedType, "Example Inference");
    checkTitles(review, fineTunedType, fineTunedType.title);

    const otherType = { ...comparisonType, type: "other_node" };
    checkTitles({ ...simple, type: otherType.type }, otherType, otherType.title);
    expect(comparisonType.title).toBe("ACE-Step Base vs LoRA Comparison");
    expect(simple.params.compare_base).toBe(false);
  });
});
