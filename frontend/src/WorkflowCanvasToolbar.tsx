import { commandPaletteShortcut } from "./studio-model";
import { useCallback, useEffect, useRef, type SyntheticEvent } from "react";
import type { CatalogNodeType, GraphSpec } from "./studio-types";
import type { LayoutMode } from "./studio-layout";
import { CustomSelect } from "./CustomSelect";
import { nodeInstanceTitle } from "./studio-node-title";

export type EdgeVisibility = "all" | "focus" | "errors";
export type EdgePathStyle = "curve" | "rounded" | "straight";
export type WorkflowStage = "data" | "model" | "training" | "review";

export function workflowStage(type: CatalogNodeType | undefined): WorkflowStage {
  if (type?.category === "data" || type?.category === "control") return "data";
  if (type?.category === "model" || type?.role?.includes("model")) return "model";
  if (type?.category === "evaluation" || type?.type.startsWith("inference_")) return "review";
  if (type?.category === "training" || type?.role === "training_sink" || type?.type.startsWith("trainer_")) return "training";
  return type?.role === "inference_sink" || type?.category === "inference" ? "review" : "data";
}

export function stageCounts(graph: GraphSpec, types: Map<string, CatalogNodeType>) {
  const counts = new Map<WorkflowStage, number>();
  for (const node of graph.nodes) {
    const stage = workflowStage(types.get(node.type));
    counts.set(stage, (counts.get(stage) ?? 0) + 1);
  }
  return counts;
}

type WorkflowCanvasToolbarProps = {
  graph: GraphSpec;
  nodeTypeMap: Map<string, CatalogNodeType>;
  selectedNodeId: string | null;
  focusMode: boolean;
  expandAllNodes: boolean;
  fullHeightNodes?: boolean;
  layoutMode?: LayoutMode;
  edgeVisibility: EdgeVisibility;
  edgePathStyle?: EdgePathStyle;
  zoomPercent?: number;
  onZoomIn?: () => void;
  onZoomOut?: () => void;
  onZoomReset?: () => void;
  onToggleFocus: () => void;
  onToggleExpandAllNodes: () => void;
  onToggleFullHeightNodes?: () => void;
  onEdgeVisibilityChange: (value: EdgeVisibility) => void;
  onEdgePathStyleChange?: (value: EdgePathStyle) => void;
  onAutoAlign?: () => void;
  onAlignWithMode?: (mode: LayoutMode) => void;
  onFit: () => void;
  onJump: (nodeId: string) => void;
  onOpenPalette: () => void;
  canUndo: boolean;
  canRedo: boolean;
  onUndo: () => void;
  onRedo: () => void;
  onDuplicate: () => void;
  onCopy: () => void;
  onPaste: () => void;
  saveState: string;
  collapsedStages: Set<WorkflowStage>;
  onToggleStage: (stage: WorkflowStage) => void;
};

const preferredRoles = ["dataset", "trainer", "inference", "checkpoint", "output"];

function roleFor(type: CatalogNodeType | undefined) {
  const haystack = `${type?.role || ""} ${type?.type || ""}`.toLowerCase();
  return preferredRoles.find((role) => haystack.includes(role)) || type?.category || "node";
}

export function WorkflowCanvasToolbar(props: WorkflowCanvasToolbarProps) {
  const dockRef = useRef<HTMLDivElement | null>(null);
  const closeDockMenus = useCallback((except?: HTMLDetailsElement | null) => {
    const root = dockRef.current;
    if (!root) return;
    root.querySelectorAll<HTMLDetailsElement>("details.canvas-more[open]").forEach((details) => {
      if (details !== except) details.open = false;
    });
  }, []);

  useEffect(() => {
    const onPointerDown = (event: PointerEvent) => {
      const root = dockRef.current;
      if (!root) return;
      const target = event.target as Node | null;
      if (target instanceof Element && target.closest(".custom-select-menu--portal")) return;
      root.querySelectorAll<HTMLDetailsElement>("details.canvas-more[open]").forEach((details) => {
        if (!target || !details.contains(target)) details.open = false;
      });
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") closeDockMenus();
    };
    document.addEventListener("pointerdown", onPointerDown, true);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown, true);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [closeDockMenus]);

  const handleMenuToggle = useCallback((event: SyntheticEvent<HTMLDetailsElement>) => {
    if (event.currentTarget.open) closeDockMenus(event.currentTarget);
  }, [closeDockMenus]);

  const destinations = props.graph.nodes.map((node) => {
    const nodeType = props.nodeTypeMap.get(node.type);
    return { id: node.id, label: `${roleFor(nodeType)} · ${nodeInstanceTitle(node, nodeType)}` };
  });
  const labelCounts = new Map<string, number>();
  destinations.forEach(({ label }) => labelCounts.set(label, (labelCounts.get(label) || 0) + 1));
  const breadcrumb = (() => {
    if (!props.selectedNodeId) return [];
    const path: string[] = [];
    const visited = new Set<string>();
    let current: string | undefined = props.selectedNodeId;
    while (current && !visited.has(current) && path.length < 5) {
      visited.add(current);
      path.unshift(current);
      current = props.graph.edges.find((edge) => edge.target === current)?.source;
    }
    return path.map((id) => props.nodeTypeMap.get(props.graph.nodes.find((node) => node.id === id)?.type || "")?.title || id);
  })();
  return (
    <div ref={dockRef} className="canvas-toolbar canvas-dock nodrag" aria-label="Workflow navigation">
      <div className="canvas-toolbar-scroll">
        <button type="button" disabled={!props.canUndo} onClick={props.onUndo} title="Undo (Ctrl+Z)" aria-label="Undo">↶</button>
        <button type="button" disabled={!props.canRedo} onClick={props.onRedo} title="Redo (Ctrl+Shift+Z)" aria-label="Redo">↷</button>
        <span className="canvas-dock-sep" aria-hidden="true" />
        <button type="button" className="canvas-dock-add" onClick={props.onOpenPalette} title={`Command palette (${commandPaletteShortcut()})`}>
          <span className="canvas-dock-kbd">{commandPaletteShortcut()}</span> Add
        </button>
        {props.onAutoAlign ? (
          <button type="button" className="canvas-dock-desktop-only" onClick={props.onAutoAlign} title="Auto-align workflow">Auto-Align</button>
        ) : null}
        <button type="button" onClick={props.onFit} title="Fit workflow">Fit</button>
        {props.onToggleFullHeightNodes ? (
          <button
            type="button"
            className={`canvas-dock-desktop-only${props.fullHeightNodes ? " active" : ""}`}
            aria-pressed={Boolean(props.fullHeightNodes)}
            onClick={props.onToggleFullHeightNodes}
            title="Show all node controls at full height without internal scrollbars"
          >Full height</button>
        ) : null}
        <button
          type="button"
          className={props.focusMode ? "active" : ""}
          disabled={!props.selectedNodeId}
          onClick={props.onToggleFocus}
          aria-pressed={props.focusMode}
          title={props.selectedNodeId ? "Show the selected node and its dependencies" : "Select a node to focus its branch"}
        >Focus</button>
      </div>

      <span className="canvas-dock-sep" aria-hidden="true" />

      {props.onAlignWithMode ? (
        <details className="canvas-more canvas-align-popover" onToggle={handleMenuToggle}>
          <summary title="Choose auto-align layout mode" aria-label="Layout modes">Layout</summary>
          <div className="canvas-more-menu">
            <div className="canvas-more-heading">Auto-Align Layout</div>
            {([
              ["balanced", "Balanced (Wide grid)", "Split tall input columns for widescreen monitors"],
              ["flow", "Flow (Left → Right)", "Classic layered pipeline left to right"],
              ["compact", "Compact", "Tighter spacing for dense graphs"],
              ["topdown", "Top → Down", "Vertical pipeline flowing downward"],
            ] as const).map(([mode, label, hint]) => (
              <button
                key={mode}
                type="button"
                className={props.layoutMode === mode ? "active" : ""}
                aria-pressed={props.layoutMode === mode}
                title={hint}
                onClick={() => {
                  props.onAlignWithMode?.(mode);
                  closeDockMenus();
                }}
              >
                {label}
              </button>
            ))}
          </div>
        </details>
      ) : null}

      <details className="canvas-more canvas-zoom-popover" onToggle={handleMenuToggle}>
        <summary title="Canvas zoom controls" aria-label={`Zoom ${props.zoomPercent ?? 100}%`}>
          {props.zoomPercent ?? 100}%
        </summary>
        <div className="canvas-more-menu canvas-zoom-menu">
          <div className="canvas-more-heading">Zoom</div>
          <div className="canvas-zoom-actions">
            <button type="button" onClick={() => props.onZoomOut?.()} title="Zoom out" aria-label="Zoom out">−</button>
            <button type="button" onClick={() => { props.onZoomReset?.(); closeDockMenus(); }} title="Reset zoom to 100%" aria-label="Reset zoom to 100%">100%</button>
            <button type="button" onClick={() => props.onZoomIn?.()} title="Zoom in" aria-label="Zoom in">+</button>
          </div>
          <button type="button" onClick={() => { props.onFit(); closeDockMenus(); }}>Fit view</button>
        </div>
      </details>

      <details className="canvas-more canvas-wire-popover" onToggle={handleMenuToggle}>
        <summary title="Wire shape and link visibility">Wire Style</summary>
        <div className="canvas-more-menu">
          <div className="canvas-more-heading">Links &amp; Wire Style</div>
          <label className="canvas-toolbar-field canvas-toolbar-field--shape">
            <span>Shape</span>
            <CustomSelect preferredDirection="up" compact label="Shape" value={props.edgePathStyle || "curve"} onChange={(value) => { props.onEdgePathStyleChange?.(value as EdgePathStyle); closeDockMenus(); }} options={[
              { value: "curve", label: "Curves" }, { value: "rounded", label: "Rounded" }, { value: "straight", label: "Straight" },
            ]} />
          </label>
          <label className="canvas-toolbar-field canvas-toolbar-field--links">
            <span>Links</span>
            <CustomSelect preferredDirection="up" compact label="Links" value={props.edgeVisibility} onChange={(value) => { props.onEdgeVisibilityChange(value as EdgeVisibility); closeDockMenus(); }} options={[
              { value: "all", label: "All" }, { value: "focus", label: props.selectedNodeId ? "Active path" : "Active path (select a node)" }, { value: "errors", label: "Errors" },
            ]} />
          </label>
        </div>
      </details>

      <details className="canvas-more" onToggle={handleMenuToggle}>
        <summary title="Jump to node, expand nodes, collapse stages, duplicate/copy/paste">More</summary>
        <div className="canvas-more-menu">
          <div className="canvas-breadcrumb" title={breadcrumb.length ? breadcrumb.join(" → ") : props.graph.name}>
            {breadcrumb.length ? breadcrumb.join(" › ") : props.graph.name}
          </div>
          <label className="canvas-toolbar-field canvas-toolbar-field--jump" title="Jump to any node in workflow">
            <span>Jump</span>
            <CustomSelect preferredDirection="up" compact label="Jump" value="" placeholder="Node…" onChange={(value) => { if (value) { props.onJump(value); closeDockMenus(); } }} options={destinations.map((item) => ({
              value: item.id, label: (labelCounts.get(item.label) || 0) > 1 ? `${item.label} · ${item.id}` : item.label,
            }))} />
          </label>
          <button
            type="button"
            className={props.expandAllNodes ? "active" : ""}
            aria-pressed={props.expandAllNodes}
            onClick={() => { props.onToggleExpandAllNodes(); closeDockMenus(); }}
            title="Show descriptions and all editable fields on every node"
          >Expand all nodes</button>
          <div className="canvas-more-mobile-only">
            {props.onToggleFullHeightNodes ? (
              <button
                type="button"
                className={props.fullHeightNodes ? "active" : ""}
                aria-pressed={Boolean(props.fullHeightNodes)}
                onClick={() => { props.onToggleFullHeightNodes?.(); closeDockMenus(); }}
                title="Remove 180px height cap on node controls (no inner scrollbars)"
              >Full height nodes (no scroll)</button>
            ) : null}
            {props.onAutoAlign ? (
              <button
                type="button"
                onClick={() => {
                  props.onAutoAlign?.();
                  closeDockMenus();
                }}
                title="Auto-align workflow"
              >
                Auto-Align
              </button>
            ) : null}
            {props.onAlignWithMode ? (
              <>
                <div className="canvas-more-heading">Auto-Align Layout</div>
                {([
                  ["balanced", "Balanced (Wide grid)"],
                  ["flow", "Flow (Left → Right)"],
                  ["compact", "Compact"],
                  ["topdown", "Top → Down"],
                ] as const).map(([mode, label]) => (
                  <button
                    key={`mobile-${mode}`}
                    type="button"
                    className={props.layoutMode === mode ? "active" : ""}
                    aria-pressed={props.layoutMode === mode}
                    onClick={() => {
                      props.onAlignWithMode?.(mode);
                      closeDockMenus();
                    }}
                  >
                    {label}
                  </button>
                ))}
              </>
            ) : null}
            <div className="canvas-more-heading">Links &amp; Wire Style</div>
            <label className="canvas-toolbar-field canvas-toolbar-field--shape">
              <span>Shape</span>
              <CustomSelect preferredDirection="up" compact label="Shape (mobile)" value={props.edgePathStyle || "curve"} onChange={(value) => { props.onEdgePathStyleChange?.(value as EdgePathStyle); closeDockMenus(); }} options={[
                { value: "curve", label: "Curves" }, { value: "rounded", label: "Rounded" }, { value: "straight", label: "Straight" },
              ]} />
            </label>
            <label className="canvas-toolbar-field canvas-toolbar-field--links">
              <span>Links</span>
              <CustomSelect preferredDirection="up" compact label="Links (mobile)" value={props.edgeVisibility} onChange={(value) => { props.onEdgeVisibilityChange(value as EdgeVisibility); closeDockMenus(); }} options={[
                { value: "all", label: "All" }, { value: "focus", label: props.selectedNodeId ? "Active path" : "Active path (select a node)" }, { value: "errors", label: "Errors" },
              ]} />
            </label>
          </div>
          <div className="canvas-more-heading">Collapse Stages</div>
          <div className="canvas-stage-controls" aria-label="Collapse workflow stages">
            {[...stageCounts(props.graph, props.nodeTypeMap).keys()].map((stage) => (
              <button key={stage} type="button" aria-pressed={props.collapsedStages.has(stage)} className={props.collapsedStages.has(stage) ? "collapsed" : ""} onClick={() => { props.onToggleStage(stage); closeDockMenus(); }}>
                {stage}
              </button>
            ))}
          </div>
          <div className="canvas-more-heading">Node Actions</div>
          <button type="button" disabled={!props.selectedNodeId} onClick={() => { props.onDuplicate(); closeDockMenus(); }}>Duplicate node</button>
          <button type="button" disabled={!props.selectedNodeId} onClick={() => { props.onCopy(); closeDockMenus(); }}>Copy node</button>
          <button type="button" onClick={() => { props.onPaste(); closeDockMenus(); }}>Paste node</button>
        </div>
      </details>
    </div>
  );
}
