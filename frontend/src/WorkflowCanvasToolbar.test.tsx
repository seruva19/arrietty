import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { CollapsedStages } from "./StudioWorkspace";
import { WorkflowCanvasToolbar } from "./WorkflowCanvasToolbar";
import { commandPaletteShortcut } from "./studio-model";
import { GRAPH_VERSION } from "./studio-version";
import type { CatalogNodeType, GraphSpec } from "./studio-types";

const graph: GraphSpec = {
  version: GRAPH_VERSION,
  name: "Demo",
  nodes: [
    { id: "data", type: "dataset_source", params: {}, position: { x: 0, y: 0 } },
    { id: "trainer", type: "trainer_demo", params: {}, position: { x: 100, y: 0 } },
  ],
  edges: [{ source: "data", source_port: "dataset", target: "trainer", target_port: "dataset" }],
};
const nodeTypeMap = new Map<string, CatalogNodeType>([
  ["dataset_source", { type: "dataset_source", title: "Dataset", category: "data" }],
  ["trainer_demo", { type: "trainer_demo", title: "Trainer", category: "training" }],
]);

function openSelect(trigger: HTMLElement) {
  vi.spyOn(trigger.parentElement!, "getBoundingClientRect").mockReturnValue(new DOMRect(80, 420, 120, 32));
  fireEvent.click(trigger);
}

describe("WorkflowCanvasToolbar", () => {
  it("shows counts and expands only collapsed stages in this graph", () => {
    const toggle = vi.fn();
    render(<CollapsedStages graph={graph} nodeTypeMap={nodeTypeMap} collapsedStages={new Set(["data", "review"])} onToggleStage={toggle} />);
    expect(screen.getAllByRole("button")).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: "Expand data (1)" }));
    expect(toggle).toHaveBeenCalledWith("data");
  });

  it.each([["Win32", "Ctrl+K"], ["Linux x86_64", "Ctrl+K"], ["MacIntel", "⌘K"]])("labels quick add on %s", (platform, shortcut) => {
    expect(commandPaletteShortcut(platform)).toBe(shortcut);
  });

  it("navigates, focuses, and collapses logical stages", () => {
    const toggleStage = vi.fn();
    const jump = vi.fn();
    const toggleExpandAllNodes = vi.fn();
    const { container } = render(<WorkflowCanvasToolbar
      graph={graph} nodeTypeMap={nodeTypeMap} selectedNodeId="trainer" focusMode expandAllNodes={false} edgeVisibility="focus"
      onToggleFocus={vi.fn()} onToggleExpandAllNodes={toggleExpandAllNodes} onEdgeVisibilityChange={vi.fn()} onFit={vi.fn()} onJump={jump}
      onOpenPalette={vi.fn()} canUndo canRedo={false} onUndo={vi.fn()} onRedo={vi.fn()}
      onDuplicate={vi.fn()} onCopy={vi.fn()} onPaste={vi.fn()} saveState="Saved locally"
      collapsedStages={new Set(["data"])} onToggleStage={toggleStage}
    />);
    expect(screen.getByText("Focus").getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByTitle("Dataset → Trainer")).toBeTruthy();
    expect(container.querySelector(".canvas-dock-kbd")?.textContent).toBe(commandPaletteShortcut());
    const scrollRegion = container.querySelector(".canvas-toolbar-scroll")!;
    expect(scrollRegion.contains(screen.getByTitle("Fit workflow"))).toBe(true);
    expect(scrollRegion.contains(screen.getByText("More"))).toBe(false);
    const expandButton = screen.getByRole("button", { name: "Expand all nodes" });
    expect(expandButton.getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(expandButton);
    expect(toggleExpandAllNodes).toHaveBeenCalledOnce();
    expect(screen.getByText("data").getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByText("training").getAttribute("aria-pressed")).toBe("false");
    fireEvent.click(screen.getByRole("button", { name: "training" }));
    expect(toggleStage).toHaveBeenCalledWith("training");
    openSelect(screen.getByLabelText("Jump"));
    fireEvent.click(screen.getByRole("option", { name: "dataset · Dataset" }));
    expect(jump).toHaveBeenCalledWith("data");
  });
  it("distinguishes duplicate Jump destinations and selects the requested node", () => {
    const jump = vi.fn();
    const duplicateGraph: GraphSpec = {
      ...graph,
      nodes: [graph.nodes[0], { ...graph.nodes[0], id: "data-copy" }, graph.nodes[1]],
    };
    render(<WorkflowCanvasToolbar
      graph={duplicateGraph} nodeTypeMap={nodeTypeMap} selectedNodeId="data" focusMode={false} expandAllNodes={false} edgeVisibility="all"
      onToggleFocus={vi.fn()} onToggleExpandAllNodes={vi.fn()} onEdgeVisibilityChange={vi.fn()} onFit={vi.fn()} onJump={jump}
      onOpenPalette={vi.fn()} canUndo canRedo={false} onUndo={vi.fn()} onRedo={vi.fn()}
      onDuplicate={vi.fn()} onCopy={vi.fn()} onPaste={vi.fn()} saveState="Saved locally"
      collapsedStages={new Set()} onToggleStage={vi.fn()}
    />);
    fireEvent.click(screen.getByText("More"));
    openSelect(screen.getByLabelText("Jump"));
    expect(screen.getByRole("option", { name: "dataset · Dataset · data" })).toBeTruthy();
    expect(screen.getByRole("option", { name: "trainer · Trainer" })).toBeTruthy();
    fireEvent.click(screen.getByRole("option", { name: "dataset · Dataset · data-copy" }));
    expect(jump).toHaveBeenCalledOnce();
    expect(jump).toHaveBeenCalledWith("data-copy");
  });

  it("uses displayed instance titles to determine Jump label ambiguity", () => {
    const inferenceType: CatalogNodeType = {
      type: "inference_audio", title: "Audio Base Comparison", category: "evaluation",
      fields: [{ key: "compare_base", label: "Compare Base", kind: "boolean", default: true }],
    };
    const inferenceGraph: GraphSpec = {
      ...graph,
      nodes: [
        { id: "comparison", type: inferenceType.type, params: {}, position: { x: 0, y: 0 } },
        { id: "inference", type: inferenceType.type, params: { compare_base: false }, position: { x: 0, y: 0 } },
      ],
      edges: [],
    };
    render(<WorkflowCanvasToolbar
      graph={inferenceGraph} nodeTypeMap={new Map([[inferenceType.type, inferenceType]])} selectedNodeId={null} focusMode={false} expandAllNodes={false} edgeVisibility="all"
      onToggleFocus={vi.fn()} onToggleExpandAllNodes={vi.fn()} onEdgeVisibilityChange={vi.fn()} onFit={vi.fn()} onJump={vi.fn()}
      onOpenPalette={vi.fn()} canUndo={false} canRedo={false} onUndo={vi.fn()} onRedo={vi.fn()}
      onDuplicate={vi.fn()} onCopy={vi.fn()} onPaste={vi.fn()} saveState="Saved locally"
      collapsedStages={new Set()} onToggleStage={vi.fn()}
    />);
    expect(screen.getByText("Focus")).toHaveProperty("disabled", true);
    expect(screen.queryByText("training")).toBeNull();
    expect(screen.getByText("review")).toBeTruthy();
    expect(screen.getByText("Focus").title).toMatch(/Select a node/);
    fireEvent.click(screen.getByText("More"));
    openSelect(screen.getByLabelText("Jump"));
    expect(screen.getByRole("option", { name: "inference · Audio Base Comparison" })).toBeTruthy();
    expect(screen.getByRole("option", { name: "inference · Audio Inference" })).toBeTruthy();
  });

  it("auto-closes bottom dock popovers after selection and on Escape", () => {
    const onEdgeVisibilityChange = vi.fn();
    const onFit = vi.fn();
    const onToggleExpandAllNodes = vi.fn();
    const { container } = render(<WorkflowCanvasToolbar
      graph={graph} nodeTypeMap={nodeTypeMap} selectedNodeId="trainer" focusMode={false} expandAllNodes edgeVisibility="all"
      onToggleFocus={vi.fn()} onToggleExpandAllNodes={onToggleExpandAllNodes} onEdgeVisibilityChange={onEdgeVisibilityChange}
      onToggleFullHeightNodes={vi.fn()} onFit={onFit} onJump={vi.fn()} onOpenPalette={vi.fn()} canUndo={false} canRedo={false}
      onUndo={vi.fn()} onRedo={vi.fn()} onDuplicate={vi.fn()} onCopy={vi.fn()} onPaste={vi.fn()}
      saveState="Saved locally" collapsedStages={new Set()} onToggleStage={vi.fn()}
    />);

    const wireDetails = container.querySelector<HTMLDetailsElement>("details.canvas-wire-popover")!;
    wireDetails.open = true;
    openSelect(within(wireDetails).getByLabelText("Links"));
    const errorsOption = screen.getByRole("option", { name: "Errors" });
    fireEvent.pointerDown(errorsOption);
    expect(wireDetails.open).toBe(true);
    fireEvent.click(errorsOption);
    expect(onEdgeVisibilityChange).toHaveBeenCalledWith("errors");
    expect(wireDetails.open).toBe(false);

    wireDetails.open = true;
    openSelect(within(wireDetails).getByLabelText("Shape"));
    fireEvent.click(screen.getByRole("option", { name: "Straight" }));
    expect(wireDetails.open).toBe(false);

    const zoomDetails = container.querySelector<HTMLDetailsElement>("details.canvas-zoom-popover")!;
    zoomDetails.open = true;
    fireEvent.click(screen.getByRole("button", { name: "Fit view" }));
    expect(onFit).toHaveBeenCalledOnce();
    expect(zoomDetails.open).toBe(false);

    const moreDetails = container.querySelectorAll<HTMLDetailsElement>("details.canvas-more")[2];
    moreDetails.open = true;
    fireEvent.click(screen.getByRole("button", { name: "Expand all nodes" }));
    expect(onToggleExpandAllNodes).toHaveBeenCalledOnce();
    expect(moreDetails.open).toBe(false);

    moreDetails.open = true;
    expect(screen.getByText("Full height").classList.contains("canvas-dock-desktop-only")).toBe(true);
    expect(within(moreDetails).getByText(/Full height/).closest(".canvas-more-mobile-only")).toBeTruthy();
    fireEvent.click(within(moreDetails).getByText("Duplicate node"));
    expect(moreDetails.open).toBe(false);
    moreDetails.open = true;
    fireEvent.keyDown(document, { key: "Escape" });
    expect(moreDetails.open).toBe(false);
  });
});
