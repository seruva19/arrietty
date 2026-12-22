import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const here = dirname(fileURLToPath(import.meta.url));
const readStyle = (name: string) => readFileSync(resolve(here, "styles", name), "utf8").replace(/\s+/g, " ");
const readSource = (name: string) => readFileSync(resolve(here, name), "utf8").replace(/\s+/g, " ");

describe("canvas interaction CSS regression contracts", () => {
  it("places actions above the header and bounds the file browser", () => {
    const nodes = readStyle("nodes.css");
    expect(nodes).toMatch(/\.node-header-actions \{[^}]*bottom: 100%/);
    expect(nodes).toMatch(/\.node-help-tooltip \{[^}]*pointer-events: none/);
    const review = readStyle("review.css");
    expect(review).toMatch(/\.path-browser-search \{[^}]*position: sticky; top: 0;[^}]*background: var\(--surface-raised\)/);
    expect(review).toMatch(/\.path-browser-list \{[^}]*max-height: 280px; overflow-y: auto/);
  });

  it("does not disable pointer events on the edge container", () => {
    const canvasCss = readStyle("canvas.css");
    expect(canvasCss).not.toMatch(/\.canvas-area \.react-flow__edge \{[^}]*pointer-events: none/);
  });

  it("keeps keyboard edge deletion wired through graph updates", () => {
    const workspace = readSource("StudioWorkspace.tsx");
    const handlers = readSource("useStudioCanvasHandlers.ts");
    expect(workspace).toContain('deleteKeyCode={["Backspace", "Delete"]}');
    expect(workspace).toContain("onDelete={onDelete}");
    expect(workspace).not.toContain("onEdgesChange={onEdgesChange}");
    expect(handlers).toContain("new Set(edges.map(edge => edge.id))");
    expect(handlers).toContain("!removedEdges.has(edgeId(edge))");
  });

  it("layers active wire SVGs and delete anchors above cards and below menus", () => {
    const css = readStyle("canvas.css");
    expect(css).toMatch(/svg:has\([^{}]+:hover[^{}]+selected[^{}]+\{ z-index: 1050/);
    expect(css).toContain(".edge-action-anchor { z-index: 1150");
    expect(readStyle("context.css")).toMatch(/\.context-menu \{[^}]*z-index: 1400/);
    expect(css).toContain(".react-flow__minimap { z-index: 5");
  });

  it("raises an open node help tooltip above selected nodes", () => {
    const canvasCss = readStyle("canvas.css");
    expect(canvasCss).toContain(".canvas-area .react-flow__node:has(.node-help-tooltip--open) { z-index: 1100 !important; }");
    expect(canvasCss).toContain(".canvas-area .react-flow__node.selected { z-index: 1000 !important; }");
  });

  it("opens node help downward instead of toward the canvas top", () => {
    const nodesCss = readStyle("nodes.css");
    const tooltipBlock = /\.node-help-tooltip \{([^}]*)\}/.exec(nodesCss)?.[1] ?? "";
    expect(tooltipBlock).toContain("top: calc(100% + 6px)");
    expect(tooltipBlock).not.toContain("bottom:");
    expect(tooltipBlock).toContain("z-index: 40");
  });

  it("keeps node layout and all controls stable across zoom levels", () => {
    const overviewCss = readStyle("node-overview.css");
    expect(overviewCss).not.toMatch(/\.semantic-overview[^,{]*\.node-/);
    expect(overviewCss).not.toContain(".edge-action-btn");
    expect(readStyle("nodes.css")).toMatch(/\.node-compact-prompt \{[^}]*-webkit-line-clamp: 2/);
  });

  it("enables universal canvas panning over edges and node headers without inner scrollbars", () => {
    const workspace = readSource("StudioWorkspace.tsx");
    const nodeSource = readSource("ArriettyNode.tsx");
    expect(workspace).toContain("handleGraphMouseDownCapture");
    expect(workspace).toContain("canvas-universal-panning");
    expect(nodeSource).toContain("const isFullHeight = data.fullHeightNodes ?? true");
  });
});

it("extends compact ports and reserves space for both pinned drawers", () => {
  expect(readStyle("canvas.css")).toMatch(/\.react-flow__handle::after \{[^}]*inset: -6px;[^}]*width: 20px; height: 20px/);
  expect(readStyle("panels.css")).toContain(".app-layout.sidebar-pinned.right-panel-visible");
});

it("uses clean TrainingStageNavigation without floating canvas stage headings and omits Pin from full-viewport Model Hub", () => {
  const workspace = readSource("StudioWorkspace.tsx");
  expect(workspace).toContain("<TrainingStageNavigation");
  expect(workspace).not.toContain("workflow-stage-heading");
  const chooser = readSource("FirstRunChooser.tsx");
  expect(chooser).not.toContain("drawer-pin-btn");
  const tokens = readStyle("tokens.css");
  expect(tokens).toMatch(/input\[type="checkbox"\],\s*input\[type="radio"\],\s*input\[type="range"\]\s*\{[^}]*accent-color:/);
});
