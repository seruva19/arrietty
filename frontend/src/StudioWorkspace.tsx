import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent, type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent, type RefObject } from "react";
import { nodeControlSupportHint } from "./studio-node-controls";
import * as ReactFlowModule from "@xyflow/react";
import {
  Background,
  BackgroundVariant,
  MiniMap,
  Panel,
  ReactFlow,
  type Connection,
  type Edge,
  type OnDelete,
  type FinalConnectionState,
  type HandleType,
  type Node,
  type NodeChange,
} from "@xyflow/react";

type SafeViewportApi = {
  getViewport: () => { x: number; y: number; zoom: number };
  setViewport: (viewport: { x: number; y: number; zoom: number }) => void;
};

const rawUseReactFlow: (() => Partial<SafeViewportApi>) | null = (() => {
  try {
    const candidate = (ReactFlowModule as { useReactFlow?: () => Partial<SafeViewportApi> }).useReactFlow;
    if (typeof candidate === "function") return candidate;
  } catch {
    // Partial @xyflow/react test mocks may omit useReactFlow.
  }
  return null;
})();

function useSafeReactFlowViewport(): SafeViewportApi | null {
  if (!rawUseReactFlow) return null;
  try {
    const instance = rawUseReactFlow();
    if (typeof instance?.getViewport === "function" && typeof instance?.setViewport === "function") {
      return instance as SafeViewportApi;
    }
  } catch {
    // Allow isolated StudioWorkspace unit tests rendered outside ReactFlowProvider.
  }
  return null;
}

function isEditableKeyboardTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  const tag = target.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
}
import { ArriettyEdge } from "./ArriettyEdge";
import { ArriettyNode, type ArriettyNodeData } from "./ArriettyNode";
import { ConnectionPickerMenu } from "./ConnectionPickerMenu";
import { StudioRightDrawer } from "./StudioRightDrawer";
import { resolveSetup, resolveSetupSink, StudioSetup } from "./StudioSetup";
import { ArrangeWorkspace, type ArrangeImportBundle } from "./daw/ArrangeWorkspace";
import type { ConnectionPickerOption, ConnectionPickerState } from "./studio-connection-picker";
import type { CommandResult, FieldSpec, GraphCatalog, GraphSpec, RunRecord } from "./studio-types";
import { catColors, catFallbackColor, type ContextMenuState, type EditorTab, type PanelMode } from "./studio-ui";
import { stageCounts, type EdgePathStyle, type EdgeVisibility, type WorkflowStage } from "./WorkflowCanvasToolbar";
import { aceXlStageHeadings } from "./studio-layout";
import { CANVAS_MIN_ZOOM, CANVAS_VIEWPORT_CHANGE, isOverviewZoom } from "./studio-viewport";
import { useViewportPopupPosition } from "./useViewportPopupPosition";
import type { PairedCommit } from "./studio-paired-checkpoint";
import { workflowPanelElementId, workflowTabElementId } from "./workflow-tab-ids";
import type { GpuProfileId, GpuProfileResponse } from "./gpu-profiles";

const nodeTypes = { arrietty: ArriettyNode };
const edgeTypes = { arrietty: ArriettyEdge };

export function CollapsedStages({ graph, nodeTypeMap, collapsedStages, onToggleStage }: Pick<StudioWorkspaceProps,
  "graph" | "nodeTypeMap" | "collapsedStages" | "onToggleStage">) {
  if (!collapsedStages?.size) return null;
  const counts = stageCounts(graph, nodeTypeMap);
  const stages = [...collapsedStages].filter((stage) => counts.has(stage));
  if (!stages.length) return null;
  return (
    <div className="collapsed-stages" role="group" aria-label="Collapsed stages">
      {stages.map((stage) => (
        <button key={stage} type="button" className="topbar-btn" onClick={() => onToggleStage(stage)}>
          Expand {stage} ({counts.get(stage)})
        </button>
      ))}
    </div>
  );
}

function TrainingStageNavigation({ graph, headings, onJump }: {
  graph: GraphSpec;
  headings: ReturnType<typeof aceXlStageHeadings>;
  onJump: (nodeId: string) => void;
}) {
  return (
    <Panel position="top-center" className="workflow-stage-navigation">
      <nav aria-label="Training stages">
        {headings.map(({ id, label }) => {
          const stageDestinations: Record<string, string> = {
            lora: "model",
            trainer: "runtime",
            "adapter-quality": "artifact-output",
          };
          const destinationId = stageDestinations[id] ?? id;
          const destination = graph.nodes.some((node) => node.id === destinationId) ? destinationId : id;
          return (
            <button key={id} type="button" className="topbar-btn"
              onClick={() => onJump(destination)}>
              {label}
            </button>
          );
        })}
      </nav>
    </Panel>
  );
}

type StudioWorkspaceProps = {
  graph: GraphSpec;
  editorTabId?: string | null;
  tabIds?: string[];
  tabs?: EditorTab[];
  onSelectTab?: (tabId: string) => void;
  workflowTabSetId?: string;
  workflowRunId?: string;
  runOutputId?: string;
  needsRunOutput?: boolean;
  catalog: GraphCatalog;
  gpuProfile?: GpuProfileId;
  gpuProfileInfo?: GpuProfileResponse | null;
  setupGroupsOverride?: ReturnType<typeof resolveSetup>;
  showSetupOverride?: boolean;
  onShowSetupChange?: (show: boolean) => void;
  showArrange?: boolean;
  hubOpen?: boolean;
  pendingArrangeImport?: ArrangeImportBundle | null;
  onArrangeImportConsumed?: () => void;
  onOpenInArrange?: (bundle: ArrangeImportBundle) => void;
  rightPanelMode: PanelMode;
  rightPanelOpen: boolean;
  rightPanelPinned: boolean;
  selectedRunId: string | null;
  selectedRun: RunRecord | null;
  selectedNodeId: string | null;
  runs: RunRecord[];
  runsError?: string | null;
  refreshRuns?: () => void;
  rfNodes: Node<ArriettyNodeData>[];
  rfEdges: Edge[];
  contextMenu: ContextMenuState;
  contextQuery: string;
  contextIndex: number;
  contextResults: CommandResult[];
  contextRef: RefObject<HTMLDivElement | null>;
  searchRef: RefObject<HTMLInputElement | null>;
  connectionPicker: ConnectionPickerState | null;
  connectionPickerQuery: string;
  connectionPickerIndex: number;
  connectionPickerResults: ConnectionPickerOption[];
  connectionPickerRef: RefObject<HTMLDivElement | null>;
  connectionPickerSearchRef: RefObject<HTMLInputElement | null>;
  saveWorkflow: (saveCopy?: boolean) => void;
  validateGraph: () => void;
  isValidating?: boolean;
  autoAlignGraph: () => void;
  autoAlignAndFitGraph: () => void;
  onGraphNameChange: (value: string) => void;
  openTemplate: (template: GraphCatalog["templates"][number]) => Promise<void>;
  loadSavedWorkflow: (slug: string) => Promise<void>;
  setRightPanelMode: (mode: PanelMode) => void;
  setRightPanelOpen: (value: boolean | ((current: boolean) => boolean)) => void;
  setRightPanelPinned: (value: boolean | ((current: boolean) => boolean)) => void;
  setSelectedRunId: (runId: string) => void;
  onParamChange: (nodeId: string, field: FieldSpec, value: unknown) => void;
  onParamsChange?: (nodeId: string, values: Record<string, unknown>) => void;
  onConnectPort?: (nodeId: string, portKey: string, anchor: HTMLElement, direction: "source" | "target") => void;
  onCommitPairedCheckpoint?: PairedCommit;
  launchGraph: (sinkNodeId?: string) => void;
  isLaunching: boolean;
  isWorkflowLoading: boolean;
  nodeTypeMap: Map<string, GraphCatalog["node_types"][number]>;
  focusMode: boolean;
  expandAllNodes: boolean;
  edgeVisibility: EdgeVisibility;
  toolbarOpen: boolean;
  edgePathStyle: EdgePathStyle;
  onToggleFocus: () => void;
  onToggleExpandAllNodes: () => void;
  onEdgeVisibilityChange: (value: EdgeVisibility) => void;
  onEdgePathStyleChange: (value: EdgePathStyle) => void;
  measuringLayout?: boolean;
  onFitWorkflow: () => void;
  onZoomChange?: (zoom: number) => void;
  onJumpToNode: (nodeId: string, stageOnly?: boolean) => void;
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
  onReplaceGraph: (graph: GraphSpec) => void;
  onImportWorkflow?: (graph: GraphSpec) => void;
  onMergeSubgraph: (nodes: GraphSpec["nodes"], edges: GraphSpec["edges"]) => void;
  onCanvasDragOver: (event: DragEvent<Element>) => void;
  onCanvasDrop: (event: DragEvent<Element>) => void;
  onCanvasViewportSaved?: (viewport: { x: number; y: number; zoom: number }) => void;
  onConnectStart: (
    event: MouseEvent | TouchEvent,
    params: { nodeId: string | null; handleId: string | null; handleType: HandleType | null },
  ) => void;
  onConnectEnd: (event: MouseEvent | TouchEvent, connectionState: FinalConnectionState) => void;
  onNodesChange: (changes: NodeChange[]) => void;
  onDelete: OnDelete;
  onConnect: (connection: Connection) => void;
  isValidConnection: (connection: Connection | Edge) => boolean;
  onNodeClick: (event: ReactMouseEvent, node: { id: string }) => void;
  onEdgeClick: (_event: unknown, edge: { id: string }) => void;
  onPaneClick: () => void;
  onPaneContextMenu: (event: ReactMouseEvent<Element> | MouseEvent) => void;
  setContextQuery: (value: string) => void;
  onContextMenuKeyDown: (event: ReactKeyboardEvent<HTMLInputElement>) => void;
  onContextMenuPick: (result: CommandResult, contextMenu: Exclude<ContextMenuState, null>) => void;
  setConnectionPickerQuery: (value: string) => void;
  onConnectionPickerKeyDown: (event: ReactKeyboardEvent<HTMLInputElement>) => void;
  onConnectionPickerPick: (option: ConnectionPickerOption, picker: ConnectionPickerState) => void;
};

export function StudioWorkspace({
  graph,
  editorTabId,
  tabIds = [],
  tabs = [],
  onSelectTab,
  workflowTabSetId = "workflow",
  workflowRunId,
  runOutputId,
  needsRunOutput,
  catalog,
  gpuProfile,
  gpuProfileInfo,
  setupGroupsOverride,
  showSetupOverride,
  onShowSetupChange,
  showArrange = false,
  hubOpen = false,
  pendingArrangeImport = null,
  onArrangeImportConsumed,
  onOpenInArrange,
  rightPanelMode,
  rightPanelOpen,
  rightPanelPinned,
  selectedRunId,
  selectedNodeId,
  runs,
  runsError = null,
  refreshRuns,
  rfNodes,
  rfEdges,
  contextMenu,
  contextQuery,
  contextIndex,
  contextResults,
  contextRef,
  searchRef,
  connectionPicker,
  connectionPickerQuery,
  connectionPickerIndex,
  connectionPickerResults,
  connectionPickerRef,
  connectionPickerSearchRef,
  saveWorkflow,
  validateGraph,
  isValidating = false,
  autoAlignGraph,
  autoAlignAndFitGraph,
  onGraphNameChange,
  openTemplate,
  loadSavedWorkflow,
  setRightPanelMode,
  setRightPanelOpen,
  setRightPanelPinned,
  setSelectedRunId,
  onParamChange,
  onParamsChange,
  onConnectPort,
  onCommitPairedCheckpoint,
  launchGraph,
  isLaunching,
  isWorkflowLoading,
  nodeTypeMap,
  onZoomChange,
  onJumpToNode,
  onReplaceGraph,
  onImportWorkflow,
  collapsedStages,
  onToggleStage,
  onMergeSubgraph,
  onCanvasDragOver,
  onCanvasDrop,
  onCanvasViewportSaved,
  onConnectStart,
  onConnectEnd,
  measuringLayout,
  onFitWorkflow,
  onNodesChange,
  onDelete,
  onConnect,
  isValidConnection,
  onDuplicate, onCopy,
  onNodeClick,
  onEdgeClick,
  onPaneClick,
  onPaneContextMenu,
  setContextQuery,
  onContextMenuKeyDown,
  onContextMenuPick,
  setConnectionPickerQuery,
  onConnectionPickerKeyDown,
  onConnectionPickerPick,
}: StudioWorkspaceProps) {
  const [nodeMenu, setNodeMenu] = useState<{ id: string; left: number; top: number } | null>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const menuNode = nodeMenu && rfNodes?.find(node => node.id === nodeMenu.id);
  useEffect(() => {
    if (!nodeMenu) return;
    const dismiss = (event: Event) => {
      if (!menuRef.current?.contains(event.target as Element)) setNodeMenu(null);
    };
    const escape = (event: KeyboardEvent) => { if (event.key === "Escape") setNodeMenu(null); };
    document.addEventListener("pointerdown", dismiss, true);
    document.addEventListener("click", dismiss, true);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", dismiss, true);
      document.removeEventListener("click", dismiss, true);
      document.removeEventListener("keydown", escape);
    };
  }, [nodeMenu]);
  const [mapOpen, setMapOpen] = useState(true);
  const stageHeadings = aceXlStageHeadings(graph);
  const [overviewMode, setOverviewMode] = useState(false);
  const [localSetupTab, setLocalSetupTab] = useState<string | null>(null);
  const [contextNavTick, setContextNavTick] = useState(0);
  useEffect(() => {
    if (!contextMenu || contextNavTick === 0) return;
    contextRef.current?.querySelector(".context-menu-item.highlighted")?.scrollIntoView?.({ block: "nearest" });
  }, [contextIndex, contextMenu, contextNavTick, contextRef]);
  const matchingWorkflowTabs = useMemo(() => {
    if (!contextMenu || !onSelectTab || !tabs.length) return [];
    const normalized = contextQuery.trim().toLowerCase();
    if (!normalized) return tabs.length > 1 ? tabs.slice(0, 6) : [];
    return tabs.filter((tab) => (tab.graph.name || "Workflow").toLowerCase().includes(normalized)).slice(0, 8);
  }, [contextMenu, contextQuery, onSelectTab, tabs]);
  const resolvedSetupGroups = useMemo(
    () => (setupGroupsOverride !== undefined ? null : resolveSetup(graph, nodeTypeMap, runOutputId)),
    [graph, nodeTypeMap, setupGroupsOverride, runOutputId],
  );
  const setupGroups = setupGroupsOverride !== undefined ? setupGroupsOverride : resolvedSetupGroups;
  const controlledSetup = typeof showSetupOverride === "boolean" && Boolean(onShowSetupChange);
  const showSetup = controlledSetup
    ? Boolean(setupGroups && editorTabId && showSetupOverride)
    : Boolean(setupGroups && editorTabId && localSetupTab === editorTabId);
  const contextPosition = useViewportPopupPosition(contextRef, contextMenu);
  const selectedNode = graph.nodes.find((node) => node.id === selectedNodeId) || null;
  const selectedNodeType = selectedNode
    ? catalog.node_types.find((nodeType) => nodeType.type === selectedNode.type) || null
    : null;
  const safeRfNodes = Array.isArray(rfNodes) ? rfNodes : [];
  const selectedNodeRenderData = selectedNode
    ? safeRfNodes.find((flowNode) => flowNode.id === selectedNode.id)?.data ?? null
    : null;
  const rfViewport = useSafeReactFlowViewport();
  const spacePanningRef = useRef(false);
  const activeUniversalPanCleanupRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.code === "Space" && !isEditableKeyboardTarget(event.target)) {
        spacePanningRef.current = true;
      }
    };
    const onKeyUp = (event: KeyboardEvent) => {
      if (event.code === "Space") spacePanningRef.current = false;
    };
    const onBlur = () => {
      spacePanningRef.current = false;
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
      activeUniversalPanCleanupRef.current?.();
      activeUniversalPanCleanupRef.current = null;
    };
  }, []);

  const handleGraphMouseDownCapture = useCallback((event: ReactMouseEvent<HTMLDivElement>) => {
    if (!rfViewport) return;
    const target = event.target as HTMLElement | null;
    if (!target) return;
    if (target.closest(".react-flow__minimap, .react-flow__controls, .canvas-empty, .workflow-stage-nav, .canvas-toolbar, .edge-action-btn")) {
      return;
    }
    const onNode = Boolean(target.closest(".react-flow__node"));
    const onEdge = Boolean(target.closest(".react-flow__edge, .edge-action-anchor"));
    const onNoPan = Boolean(target.closest(".nopan"));
    const onHandle = Boolean(target.closest(".react-flow__handle"));
    const isRightDragOverBlocked = event.button === 2 && (onNode || onEdge || onNoPan);
    const isSpaceDragOverBlocked = event.button === 0 && spacePanningRef.current && (onNode || onEdge || onNoPan);
    const isLeftDragOverEdge = event.button === 0 && !spacePanningRef.current && onEdge && !onHandle;
    const isMiddleDragOverNoPanOnly = event.button === 1 && onNoPan && !onNode && !onEdge;
    if (!isRightDragOverBlocked && !isSpaceDragOverBlocked && !isLeftDragOverEdge && !isMiddleDragOverNoPanOnly) {
      return;
    }
    event.stopPropagation();
    if (isSpaceDragOverBlocked || isMiddleDragOverNoPanOnly) {
      event.preventDefault();
    }
    activeUniversalPanCleanupRef.current?.();
    const startX = event.clientX;
    const startY = event.clientY;
    const startViewport = rfViewport.getViewport();
    const button = event.button;
    let moved = false;

    const cleanup = () => {
      window.removeEventListener("mousemove", handleMove);
      window.removeEventListener("mouseup", handleUp);
      window.removeEventListener("blur", handleUp);
      document.body.classList.remove("canvas-universal-panning");
      if (activeUniversalPanCleanupRef.current === cleanup) {
        activeUniversalPanCleanupRef.current = null;
      }
    };

    const handleMove = (moveEvent: MouseEvent) => {
      const dx = moveEvent.clientX - startX;
      const dy = moveEvent.clientY - startY;
      if (!moved && Math.hypot(dx, dy) >= 4) {
        moved = true;
        document.body.classList.add("canvas-universal-panning");
      }
      if (moved) {
        rfViewport.setViewport({
          x: startViewport.x + dx,
          y: startViewport.y + dy,
          zoom: startViewport.zoom,
        });
      }
    };

    const handleUp = () => {
      cleanup();
      if (!moved) return;
      onCanvasViewportSaved?.(rfViewport.getViewport());
      const suppressType = button === 2 ? "contextmenu" : button === 0 ? "click" : null;
      if (suppressType) {
        const suppress = (e: Event) => {
          e.preventDefault();
          e.stopPropagation();
        };
        window.addEventListener(suppressType, suppress, { capture: true, once: true });
        window.setTimeout(() => window.removeEventListener(suppressType, suppress, true), 120);
      }
    };

    activeUniversalPanCleanupRef.current = cleanup;
    window.addEventListener("mousemove", handleMove);
    window.addEventListener("mouseup", handleUp);
    window.addEventListener("blur", handleUp);
  }, [onCanvasViewportSaved, rfViewport]);

  const isStressGraph = safeRfNodes.length >= 60;
  return (
    <>
      <div
        className={`canvas-area atelier-canvas ${overviewMode ? "semantic-overview" : ""} ${isStressGraph ? "canvas-stress-graph" : ""}`}
        role={editorTabId ? "tabpanel" : undefined}
        id={editorTabId ? workflowPanelElementId(workflowTabSetId, editorTabId) : undefined}
        aria-labelledby={editorTabId ? workflowTabElementId(workflowTabSetId, editorTabId) : undefined}
        tabIndex={editorTabId && !hubOpen ? 0 : undefined}
        inert={hubOpen || undefined}
        aria-hidden={hubOpen || undefined}
      >
        {!showSetup && !showArrange && <CollapsedStages graph={graph} nodeTypeMap={nodeTypeMap} collapsedStages={collapsedStages} onToggleStage={onToggleStage} />}
        {!controlledSetup && setupGroups && editorTabId ? (
          <div className="studio-view-switch" role="group" aria-label="Workflow view">
            <button type="button" className="topbar-btn" aria-pressed={showSetup} onClick={() => setLocalSetupTab(editorTabId)}>Setup</button>
            <button type="button" className="topbar-btn" aria-pressed={!showSetup} onClick={() => setLocalSetupTab(null)}>Graph</button>
          </div>
        ) : null}
        {showArrange ? (
          <ArrangeWorkspace
            pendingImport={pendingArrangeImport}
            onImportConsumed={onArrangeImportConsumed}
          />
        ) : null}
        {showSetup && !showArrange && setupGroups ? (
          <StudioSetup
            key={editorTabId}
            groups={setupGroups}
            workflowName={graph.name}
            isLaunching={isLaunching}
            onLaunch={() => {
              const sink = resolveSetupSink(graph, nodeTypeMap, runOutputId);
              if (sink) launchGraph(sink.id);
            }}
            onOpenGraph={() => controlledSetup ? onShowSetupChange?.(false) : setLocalSetupTab(null)}
            onParamChange={onParamChange}
          />
        ) : null}
        <div
          className="studio-graph-view"
          inert={showSetup || showArrange}
          aria-hidden={(showSetup || showArrange) || undefined}
          onMouseDownCapture={handleGraphMouseDownCapture}
        >
        <ReactFlow
          nodes={rfNodes}
          edges={rfEdges}
          nodeTypes={nodeTypes}
          edgeTypes={edgeTypes}
          onDragOver={onCanvasDragOver}
          onDrop={onCanvasDrop}
          onConnectStart={onConnectStart}
          onConnectEnd={onConnectEnd}
          onNodesChange={onNodesChange}
          onDelete={onDelete}
          onConnect={onConnect}
          isValidConnection={isValidConnection}
          onNodeClick={onNodeClick}
          onNodeDoubleClick={(event, node) => {
            if (!(event.target as Element).closest("button, input, textarea, select, [contenteditable], .nodrag")) {
              node.data.onOpenInspector?.(node.id);
            }
          }}
          onEdgeClick={onEdgeClick}
          onPaneClick={onPaneClick}
          onNodeContextMenu={(event, node) => {
            event.preventDefault();
            event.stopPropagation();
            if (node.id !== selectedNodeId) onNodesChange([
              ...rfNodes.filter(item => item.selected).map(item => ({ type: "select" as const, id: item.id, selected: false })),
              { type: "select", id: node.id, selected: true },
            ]);
            setNodeMenu({ id: node.id, left: Math.max(8, Math.min(event.clientX, window.innerWidth - 232)),
              top: Math.max(8, Math.min(event.clientY, window.innerHeight - 260)) });
          }}
          onPaneContextMenu={onPaneContextMenu}
          multiSelectionKeyCode={["Control", "Meta", "Shift"]}
          deleteKeyCode={["Backspace", "Delete"]}
          panOnDrag={[0, 1, 2]}
          minZoom={CANVAS_MIN_ZOOM}
          maxZoom={4}
          onViewportChange={({ zoom }) => {
            setOverviewMode(isOverviewZoom(zoom));
            onZoomChange?.(zoom);
            window.dispatchEvent(new Event(CANVAS_VIEWPORT_CHANGE));
          }}
          onMoveEnd={(_event, viewport) => onCanvasViewportSaved?.(viewport)}
          onlyRenderVisibleElements={!measuringLayout}
          proOptions={{ hideAttribution: true }}
        >
          {stageHeadings.length ? <TrainingStageNavigation graph={graph} headings={stageHeadings} onJump={(nodeId) => onJumpToNode(nodeId, true)} /> : null}
          <Background variant={BackgroundVariant.Dots} gap={20} size={1} color="var(--bg-grid)" />
          {graph.nodes.length > 0 && (
            <button type="button" className="topbar-btn minimap-toggle"
              aria-expanded={mapOpen} aria-label={mapOpen ? "Collapse minimap" : "Expand minimap"}
              onClick={() => {
                setMapOpen(!mapOpen);
                onFitWorkflow();
              }}>
              {mapOpen ? "Map −" : "Map +"}
            </button>
          )}
          {graph.nodes.length && mapOpen ? (
            <MiniMap
              className="workflow-minimap"
              pannable
              zoomable
              nodeBorderRadius={6}
              nodeStrokeWidth={1.5}
              maskStrokeWidth={1.5}
              nodeColor={(node) => node.data?.styleTone === "terminal" ? "var(--map-output)" : "var(--map-node)"}
              nodeStrokeColor="var(--text-secondary)"
            />
          ) : null}
        </ReactFlow>

        {graph.nodes.length === 0 ? (
          <div className="canvas-empty">
            <button type="button" className="topbar-btn" style={{ pointerEvents: "auto" }} onClick={() => {
              setRightPanelMode("library");
              setRightPanelOpen(true);
            }}>Choose a template</button>
            <div className="canvas-empty-text">
              Use <span className="canvas-empty-kbd">Nodes</span> or{" "}
              <span className="canvas-empty-kbd">Right-click</span>
              <br />
              on the canvas to add nodes
            </div>
          </div>
        ) : null}
        </div>
      </div>

      {tabIds.filter((tabId) => tabId !== editorTabId).map((tabId) => (
        <div
          key={tabId}
          role="tabpanel"
          id={workflowPanelElementId(workflowTabSetId, tabId)}
          aria-labelledby={workflowTabElementId(workflowTabSetId, tabId)}
          hidden
        />
      ))}

      <StudioRightDrawer
        mode={rightPanelMode}
        open={rightPanelOpen}
        pinned={rightPanelPinned}
        graph={graph}
        editorTabId={editorTabId}
        workflowRunId={workflowRunId}
        runOutputId={runOutputId}
        needsRunOutput={needsRunOutput}
        catalog={catalog}
        gpuProfile={gpuProfile}
        gpuProfileInfo={gpuProfileInfo}
        runs={runs}
        runsError={runsError}
        refreshRuns={refreshRuns}
        selectedRunId={selectedRunId}
        selectedNode={selectedNode}
        selectedNodeType={selectedNodeType}
        selectedNodeRenderData={selectedNodeRenderData}
        setMode={(mode) => { setRightPanelMode(mode); setRightPanelOpen(true); }}
        setOpen={setRightPanelOpen}
        setPinned={setRightPanelPinned}
        setSelectedRunId={setSelectedRunId}
        onParamChange={onParamChange}
        onParamsChange={onParamsChange}
        onConnectPort={onConnectPort}
        onCommitPairedCheckpoint={onCommitPairedCheckpoint}
        saveWorkflow={saveWorkflow}
        validateGraph={validateGraph}
        isValidating={isValidating}
        autoAlignGraph={autoAlignGraph}
        autoAlignAndFitGraph={autoAlignAndFitGraph}
        onGraphNameChange={onGraphNameChange}
        openTemplate={openTemplate}
        loadSavedWorkflow={loadSavedWorkflow}
        launchGraph={launchGraph}
        isLaunching={isLaunching}
        isWorkflowLoading={isWorkflowLoading}
        onReplaceGraph={onReplaceGraph}
        onImportWorkflow={onImportWorkflow}
        onMergeSubgraph={onMergeSubgraph}
        onOpenInArrange={onOpenInArrange}
      />

      {nodeMenu && menuNode && (
        <div ref={menuRef} className="context-menu" role="menu" aria-label="Node actions"
          style={{ left: nodeMenu.left, top: nodeMenu.top }}>
          {([
            ["Duplicate", onDuplicate],
            ["Copy", onCopy],
            ...(["bypass", "mute"] as const).map(action => [
              action === "bypass" ? "Bypass" : "Mute",
              () => menuNode.data.onToggleControl?.(menuNode.id, action),
              menuNode.data.controlSupport?.[action] && menuNode.data.onToggleControl ? undefined : nodeControlSupportHint(action),
            ] as const),
            ["Inspect", () => menuNode.data.onOpenInspector?.(menuNode.id)],
            ["Delete", () => menuNode.data.onDelete(menuNode.id)],
          ] as const).map(([label, run, reason]) => (
            <button type="button" className="context-menu-item" role="menuitem" key={label}
              disabled={!!reason} aria-disabled={!!reason} title={reason}
              onClick={() => { setNodeMenu(null); run(); }}>{label}</button>
          ))}
        </div>
      )}
      {contextMenu ? (
        <div
          className="context-menu nowheel"
          ref={contextRef}
          style={contextPosition}
          role="dialog"
          aria-label="Add a node"
          onWheel={(event) => event.stopPropagation()}
        >
          <div className="context-menu-header">
            <input
              ref={searchRef}
              className="context-menu-search"
              value={contextQuery}
              onChange={(event) => setContextQuery(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "ArrowDown" || event.key === "ArrowUp") {
                  setContextNavTick((tick) => tick + 1);
                }
                onContextMenuKeyDown(event);
              }}
              placeholder={tabs.length > 1 && onSelectTab ? "Search nodes or workflows..." : "Search nodes..."}
              type="search"
              aria-label="Search nodes to add"
              autoFocus
            />
          </div>
          <div className="context-menu-list nowheel">
            {matchingWorkflowTabs.length > 0 && onSelectTab ? (
              <>
                <div className="context-menu-section-label">Open workflows</div>
                {matchingWorkflowTabs.map((tab) => {
                  const tabName = tab.graph.name || "Workflow";
                  const isCurrent = tab.id === editorTabId;
                  return (
                    <button
                      key={`tab:${tab.id}`}
                      type="button"
                      className="context-menu-item context-menu-item--workflow"
                      onClick={() => {
                        onSelectTab(tab.id);
                        onContextMenuKeyDown({
                          key: "Escape",
                          preventDefault() {},
                          stopPropagation() {},
                        } as unknown as ReactKeyboardEvent<HTMLInputElement>);
                      }}
                    >
                      <span
                        className="context-menu-item-dot"
                        style={{ background: isCurrent ? "var(--accent)" : "var(--brass)" }}
                        aria-hidden="true"
                      />
                      <span className="context-menu-item-title">{tabName}</span>
                      <span className="context-menu-item-info">{isCurrent ? "Active tab" : "Switch tab"}</span>
                    </button>
                  );
                })}
                {contextResults.length ? (
                  <div className="context-menu-section-label">Nodes</div>
                ) : null}
              </>
            ) : null}
            {contextResults.length ? (
              contextResults.map((result, index) => (
                <button
                  key={result.nodeType.type}
                  type="button"
                  className={`context-menu-item ${
                    index === contextIndex ? "highlighted" : ""
                  } ${result.blocked ? "blocked" : ""}`}
                  onClick={() => {
                    if (!result.blocked && contextMenu) {
                      onContextMenuPick(result, contextMenu);
                    }
                  }}
                >
                  <span
                    className="context-menu-item-dot"
                    style={{ background: catColors[result.nodeType.category] || catFallbackColor }}
                    aria-hidden="true"
                  />
                  <span className="context-menu-item-title">{result.nodeType.title}</span>
                  <span className="context-menu-item-info">{result.note}</span>
                </button>
              ))
            ) : matchingWorkflowTabs.length === 0 ? (
              <div className="context-menu-empty">No matching nodes</div>
            ) : null}
          </div>
        </div>
      ) : null}

      {connectionPicker ? (
        <ConnectionPickerMenu
          picker={connectionPicker}
          query={connectionPickerQuery}
          index={connectionPickerIndex}
          results={connectionPickerResults}
          menuRef={connectionPickerRef}
          searchRef={connectionPickerSearchRef}
          setQuery={setConnectionPickerQuery}
          onKeyDown={onConnectionPickerKeyDown}
          onPick={onConnectionPickerPick}
        />
      ) : null}
    </>
  );
}
