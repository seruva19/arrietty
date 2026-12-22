import { exportSessionRecovery } from "./workflow-export";
import { readLocalItem, writeLocalItem } from "./studio-storage";
import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { ReactFlowProvider, useReactFlow, useStoreApi } from "@xyflow/react";
import { StudioShell } from "./StudioShell";
import { FirstRunChooser } from "./FirstRunChooser";
import type { CustomNodesStatus, FieldSpec, GraphCatalog, RunRecord } from "./studio-types";
import { analyzeConnection } from "./studio-connection-logic";
import { buildConnectionPickerOptions, filterConnectionPickerOptions, type ConnectionPickerState } from "./studio-connection-picker";
import { failedProblems } from "./studio-graph-problems";
import { layoutGraph, resolveNodeOverlaps } from "./studio-layout";
import { canvasMotionDuration } from "./studio-viewport";
import {
  getInitialTheme,
  useCatalogBootstrap,
  useContextMenuDismissal,
  useCustomNodesLiveSync,
  useDismissibleFocusPanel,
  useEnsureActiveTab,
  useFitOnTabChange,
  usePersistEditorState,
  useResetContextIndex,
  useThemePersistence,
} from "./studio-effects";
import { useRunDocumentTitle, useRunEventFeed, useRunPolling } from "./studio-run-effects";
import { describeRunActivity } from "./studio-run-progress";
import {
  THEME_KEY, type ActiveConnection, type ContextMenuState, type PanelMode,
  type SidebarGrouping, type ThemeName,
} from "./studio-ui";
import { computeRunProgress, fetchJson } from "./studio-utils";
import { userErrorMessage } from "./studio-api-errors";
import { useStudioCanvasHandlers } from "./useStudioCanvasHandlers";
import { useConnectionPickerActions } from "./useConnectionPickerActions";
import { useConnectionReplacement } from "./useConnectionReplacement";
import { ConnectionReplacementConfirmation } from "./ConnectionReplacementConfirmation";
import { useStudioCommands, useStudioPreferences } from "./useStudioCommands";
import { useStudioStatus } from "./useStudioStatus";
import { useStudioTabs } from "./useStudioTabs";
import { useStudioDerivedModel } from "./useStudioDerivedModel";
import { isReviewNodeType } from "./studio-review-bindings";
import { useWorkflowEditorTools } from "./useWorkflowEditorTools";
import { useStudioFlowRendering } from "./useStudioFlowRendering";
import type { EdgePathStyle } from "./WorkflowCanvasToolbar";
import { buildContextResults } from "./studio-context-results";
import { focusGraphErrorTarget, identifyGraphErrorTarget } from "./studio-error-focus";
import {
  getInitialExpandAllNodes,
  getInitialFullHeightNodes,
  getInitialLayoutMode,
  persistExpandAllNodes,
  persistFullHeightNodes,
  persistLayoutMode,
} from "./studio-view-preferences";
import type { LayoutMode } from "./studio-layout";
import { usePairedCheckpointCommit } from "./usePairedCheckpointCommit";
import { useGraphValidation } from "./useGraphValidation";
import { useProblemFocus } from "./useProblemFocus";
import { markWorkflowTabSaved } from "./studio-workflow-state";
import { graphWithNodeParams } from "./studio-node-presets";
import { postCustomNodesConfig as postCustomNodesConfigRequest } from "./studio-custom-nodes";
import {
  fetchGpuProfile,
  gpuProfileShortLabel,
  persistGpuProfile,
  readStoredGpuProfile,
  type GpuProfileId,
  type GpuProfileResponse,
} from "./gpu-profiles";

function AppInner() {
  const reactFlow = useReactFlow();
  const contextRef = useRef<HTMLDivElement | null>(null);
  const searchRef = useRef<HTMLInputElement | null>(null);
  const connectionPickerRef = useRef<HTMLDivElement | null>(null);
  const connectionPickerSearchRef = useRef<HTMLInputElement | null>(null);
  const draggedTypeRef = useRef<string | null>(null);
  const fittedTabIdRef = useRef<string | null>(null);
  const catalogRequestRef = useRef(0);
  const [catalog, setCatalog] = useState<GraphCatalog>({ version: 8, node_types: [], templates: [], saved_workflows: [], backend_summary: {} });
  const [isCatalogLoading, setCatalogLoading] = useState(true);
  const [catalogLoadError, setCatalogLoadError] = useState<string | null>(null);
  const [showStartChooser, setShowStartChooser] = useState(false);
  const [selectedRunId, setSelectedRunId] = useState<string | null>(null);
  const [runs, setRuns] = useState<RunRecord[]>([]);
  const [gpuProfile, setGpuProfile] = useState<GpuProfileId>(() => readStoredGpuProfile());
  const [gpuProfileInfo, setGpuProfileInfo] = useState<GpuProfileResponse | null>(null);
  const { statusMessage, statusFeed, errorToast, dismissErrorToast, pushStatus } = useStudioStatus("");

  useEffect(() => {
    const controller = new AbortController();
    void fetchGpuProfile(controller.signal).then(
      (payload) => {
        if (!controller.signal.aborted && payload && typeof payload === "object" && "recommended_profile" in payload) {
          setGpuProfileInfo(payload);
        }
      },
      () => {
        // Optional hardware probe: fall back cleanly if offline or unmocked in tests.
      },
    );
    return () => controller.abort();
  }, []);

  const handleGpuProfileChange = useCallback((nextProfile: GpuProfileId) => {
    setGpuProfile(nextProfile);
    persistGpuProfile(nextProfile);
    pushStatus(`GPU profile: ${gpuProfileShortLabel(nextProfile, gpuProfileInfo)}`, "info", { source: "gpu-profile" });
  }, [gpuProfileInfo, pushStatus]);
  const {
    tabs,
    setTabs,
    activeTabId,
    setActiveTabId,
    recentlyClosedTabs,
    setRecentlyClosedTabs,
    graph,
    selectedNodeId,
    updateGraph,
    updateGraphTransient,
    setSelectedNodeId: setActiveSelectedNodeId,
    openGraphInNewTab,
    closeTab,
    restoreClosedTab,
    createTab,
    undo,
    redo,
    canUndo,
    canRedo,
  } = useStudioTabs(pushStatus);
  const savedWorkflowId = tabs.find((tab) => tab.id === activeTabId)?.workflowId;
  const workflowRunId = savedWorkflowId ?? (activeTabId ? `draft:${activeTabId}` : undefined);
  const commitPairedCheckpoint = usePairedCheckpointCommit(activeTabId, updateGraph);
  const [theme, setTheme] = useState<ThemeName>(() => getInitialTheme(THEME_KEY));
  const [sidebarQuery, setSidebarQuery] = useState("");
  const [collapsedCats, setCollapsedCats] = useState<Set<string>>(new Set());
  const [sidebarGrouping, setSidebarGroupingState] = useState<SidebarGrouping>("type");
  const [sidebarPinned, setSidebarPinned] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [rightPanelMode, setRightPanelMode] = useState<PanelMode>("workflow");
  const [rightPanelOpen, setRightPanelOpen] = useState(false);
  const [rightPanelPinned, setRightPanelPinned] = useState(false);
  const [canvasToolbarOpen, setCanvasToolbarOpen] = useState(true);
  const [expandAllNodes, setExpandAllNodes] = useState(getInitialExpandAllNodes);
  const [fullHeightNodes, setFullHeightNodes] = useState(getInitialFullHeightNodes);
  const [defaultLayout, setDefaultLayout] = useState<LayoutMode>(getInitialLayoutMode);
  const [tabLayouts, setTabLayouts] = useState<Record<string, LayoutMode>>({});
  const layoutMode = tabLayouts[activeTabId ?? ""] ?? defaultLayout;
  const [pendingLayout, setPendingLayout] = useState<{ fit: boolean; align: boolean } | null>(null);
  const requestLayout = useCallback((fit: boolean, align = true) => setPendingLayout({ fit, align }), []);
  const [edgePathStyle, setEdgePathStyle] = useState<EdgePathStyle>(() => {
    const saved = readLocalItem("sound-workflow-edge-style");
    return saved === "rounded" || saved === "straight" ? saved : "curve";
  });
  const [activeConnection, setActiveConnection] = useState<ActiveConnection>(null);
  const [contextMenu, setContextMenu] = useState<ContextMenuState>(null);
  const [contextQuery, setContextQuery] = useState("");
  const [contextIndex, setContextIndex] = useState(0);
  const [connectionPicker, setConnectionPicker] = useState<ConnectionPickerState | null>(null);
  const [connectionPickerQuery, setConnectionPickerQuery] = useState("");
  const [connectionPickerIndex, setConnectionPickerIndex] = useState(0);
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const {
    visibleNodeTypes,
    nodeTypeMap,
    graphNodeMap,
    selectedRun,
    sidebarGroups,
    sidebarGroupColors,
    scheduleFitView,
  } = useStudioDerivedModel({
    catalog, graph, runs, workflowId: workflowRunId, selectedRunId, sidebarQuery, sidebarGrouping, reactFlow,
  });
  const bothPinned = sidebarPinned && rightPanelPinned;
  useEffect(() => {
    if (!bothPinned) return;
    // Wait for the drawers' 160 ms width transition and React Flow's resize observer.
    const timer = window.setTimeout(scheduleFitView, 180);
    return () => window.clearTimeout(timer);
  }, [bothPinned, scheduleFitView]);

  const {
    connectionReplacement,
    requestConnectionReplacement,
    cancelConnectionReplacement,
    acceptConnectionReplacement,
  } = useConnectionReplacement({
    graph,
    nodeTypeMap,
    updateGraph,
    setSelectedNodeId: setActiveSelectedNodeId,
    pushStatus,
  });
  const flowStore = useStoreApi();
  useEffect(() => {
    if (!connectionReplacement) return;
    const clear = () => {
      flowStore.getState().cancelConnection();
      flowStore.setState({ connectionClickStartHandle: null });
    };
    clear();
    setActiveConnection(null);
    setConnectionPicker(null);
    return clear;
  }, [connectionReplacement, flowStore]);

  const awaitingSize = useRef(new Set<string>());
  const [selection, setSelection] = useState(new Set<string>());
  useEffect(() => { setSelection(new Set()); awaitingSize.current.clear(); }, [activeTabId]);
  const selectedIds = selectedNodeId && selection.has(selectedNodeId) ? selection : undefined;
  const editorTools = useWorkflowEditorTools({
    graph,
    tabsLength: tabs.length,
    selectedIds, awaitingSize,
    selectedNodeId,
    graphNodeMap,
    nodeTypeMap,
    reactFlow,
    searchRef,
    updateGraph,
    setContextMenu,
    setContextQuery,
    pushStatus,
    undo,
    redo,
  });
  const refreshCatalog = useCallback(async () => {
    const request = ++catalogRequestRef.current;
    const loaded = await fetchJson<GraphCatalog>("/api/graphs/catalog");
    if (request === catalogRequestRef.current) setCatalog(loaded);
    return loaded;
  }, []);
  const customNodesControlNode = useMemo(
    () => graph.nodes.find((node) => node.type === "custom_nodes") || null,
    [graph.nodes],
  );
  const customNodesSyncConfig = useMemo(() => {
    const server = catalog.custom_nodes?.config;
    const params = customNodesControlNode?.params || {};
    return {
      enabled: Boolean(params.auto_scan_custom_nodes ?? server?.auto_scan_custom_nodes ?? true)
        && Boolean(params.hot_reload_custom_nodes ?? server?.hot_reload_custom_nodes ?? true),
      pollIntervalSeconds: Number(params.poll_interval_seconds ?? server?.poll_interval_seconds ?? 2),
    };
  }, [catalog.custom_nodes?.config, customNodesControlNode]);
  const reportCustomNodesSyncError = useCallback((message: string) => {
    pushStatus(message, "warning", { source: "custom nodes", kind: "custom-nodes-sync" });
  }, [pushStatus]);
  useCustomNodesLiveSync({
    enabled: customNodesSyncConfig.enabled && !isCatalogLoading,
    pollIntervalSeconds: customNodesSyncConfig.pollIntervalSeconds,
    refreshCatalog,
    onError: reportCustomNodesSyncError,
  });
  const postCustomNodesConfig = useCallback(async (params: Record<string, unknown>) => {
    await postCustomNodesConfigRequest(params, catalog.custom_nodes?.revision, refreshCatalog);
  }, [catalog.custom_nodes?.revision, refreshCatalog]);
  const reloadCustomNodes = useCallback(async () => {
    try {
      const status = await fetchJson<CustomNodesStatus>("/api/custom-nodes/reload", { method: "POST" });
      await refreshCatalog();
      pushStatus(`Custom nodes reloaded: ${status.loaded_count} loaded, ${status.errors?.length || 0} error(s).`, "success", { source: "custom nodes", kind: "custom-nodes-reload" });
    } catch (error) {
      reportCustomNodesSyncError(error instanceof Error ? error.message : "Custom nodes could not be reloaded.");
    }
  }, [pushStatus, refreshCatalog, reportCustomNodesSyncError]);
  const syncCustomNodesNode = useCallback((nodeId: string, params: Record<string, unknown>) => {
    if (graphNodeMap.get(nodeId)?.type !== "custom_nodes") return;
    void postCustomNodesConfig(params).catch((error: unknown) => {
      reportCustomNodesSyncError(error instanceof Error ? error.message : "Custom nodes settings could not be applied.");
    });
  }, [graphNodeMap, postCustomNodesConfig, reportCustomNodesSyncError]);
  useThemePersistence(theme, THEME_KEY);
  useEnsureActiveTab(activeTabId, tabs, setActiveTabId);
  const restoreTabViewport = useCallback(() => {
    const saved = tabs.find(tab => tab.id === activeTabId)?.viewport;
    const valid = saved && Number.isFinite(saved.x) && Number.isFinite(saved.y) && Number.isFinite(saved.zoom) && saved.zoom > 0;
    if (valid) void reactFlow.setViewport(saved);
    if (graph.nodes.length) requestLayout(!valid, false);
    else setPendingLayout(null);
  }, [activeTabId, graph.nodes.length, reactFlow, requestLayout, tabs]);
  useFitOnTabChange(activeTabId, restoreTabViewport, fittedTabIdRef);
  const sessionRecovery = useRef<unknown[]>([]);
  const [catalogAttempt, retryCatalog] = useReducer((attempt: number) => attempt + 1, 0);
  const bootstrapCatalog = useCallback(async () => {
    try {
      return await refreshCatalog();
    } catch (error) {
      setCatalogLoadError(userErrorMessage(error));
      throw error;
    }
  }, [refreshCatalog, catalogAttempt]);
  const cancelCatalogBootstrap = useCatalogBootstrap({
    recovery: sessionRecovery,
    refreshCatalog: bootstrapCatalog,
    setTabs,
    setRecentlyClosedTabs,
    setActiveTabId,
    setSelectedRunId,
    setStatusMessage: pushStatus,
    setCatalogLoading,
    setShowStartChooser,
  });
  // Do not turn the provisional first-run blank into a restored session until
  // the user has selected a workflow or deliberately kept the blank canvas.
  const saveState = usePersistEditorState({ tabs, recentlyClosedTabs, activeTabId, selectedRunId, recovery: sessionRecovery, enabled: !isCatalogLoading && !showStartChooser });
  const { runsError, refreshRuns } = useRunPolling({ runs, setRuns, setSelectedRunId, setStatusMessage: pushStatus });
  useRunEventFeed({ runs, selectedRunId, pushStatus });
  useContextMenuDismissal(contextRef, setContextMenu);
  useResetContextIndex(contextQuery, setContextIndex);
  useResetContextIndex(connectionPickerQuery, setConnectionPickerIndex);
  useDismissibleFocusPanel(
    Boolean(connectionPicker),
    connectionPickerRef,
    connectionPickerSearchRef,
    setConnectionPicker,
  );
  const contextResults = useMemo(
    () => buildContextResults(visibleNodeTypes, contextQuery, Boolean(contextMenu)),
    [contextMenu, contextQuery, visibleNodeTypes],
  );

  const connectionPickerOptions = useMemo(
    () =>
      buildConnectionPickerOptions({
        graph,
        nodeTypeMap,
        visibleNodeTypes,
        picker: connectionPicker,
      }),
    [connectionPicker, graph, nodeTypeMap, visibleNodeTypes],
  );
  const connectionPickerResults = useMemo(
    () => filterConnectionPickerOptions(connectionPickerOptions, connectionPickerQuery),
    [connectionPickerOptions, connectionPickerQuery],
  );

  const updateNodeParam = useCallback(
    (nodeId: string, field: FieldSpec, value: unknown) => {
      const node = graphNodeMap.get(nodeId);
      const nextParams = { ...(node?.params || {}), [field.key]: value };
      updateGraph((current) => ({
        ...current,
        nodes: current.nodes.map((entry) =>
          entry.id === nodeId
            ? { ...entry, params: { ...entry.params, [field.key]: value } }
            : entry,
        ),
      }));
      syncCustomNodesNode(nodeId, nextParams);
    },
    [graphNodeMap, syncCustomNodesNode, updateGraph],
  );

  const updateNodeParams = useCallback(
    (nodeId: string, values: Record<string, unknown>) => {
      const node = graphNodeMap.get(nodeId);
      const nextParams = { ...(node?.params || {}), ...values };
      updateGraph((current) => graphWithNodeParams(current, nodeId, values));
      syncCustomNodesNode(nodeId, nextParams);
    },
    [graphNodeMap, syncCustomNodesNode, updateGraph],
  );

  const onGraphActionError = useCallback((error: unknown, kind: "preflight" | "launch") => {
    const message = error instanceof Error ? error.message : String(error || "Unknown workflow error");
    pushStatus(message, "error", { source: graph.name || "workflow", kind });
    const target = failedProblems(error, graph, nodeTypeMap).find((problem) => problem.target)?.target
      ?? identifyGraphErrorTarget(message, graph, nodeTypeMap);
    if (!target) return;
    editorTools.revealStage?.(target.nodeId);
    selectNodeInInspector(target.nodeId, {
      setSelectedEdgeId,
      setSelectedNodeId: setActiveSelectedNodeId,
      setRightPanelOpen,
      setRightPanelMode,
    });
    const node = graphNodeMap.get(target.nodeId);
    if (node) reactFlow.setCenter(node.position.x + 130, node.position.y + 80, { zoom: 1.15, duration: canvasMotionDuration(180) });
    window.setTimeout(() => focusGraphErrorTarget(target), 0);
  }, [editorTools.revealStage, graph, graphNodeMap, nodeTypeMap, pushStatus, reactFlow, setActiveSelectedNodeId]);

  const {
    saveWorkflow,
    loadSavedWorkflow,
    openTemplate,
    alignGraph,
    launchGraphForSink,
    stopRun,
    isLaunching,
    launchingSink,
    openingWorkflowLabel,
    cancelWorkflowOpen,
  } = useStudioCommands({
    graph, expandAllNodes, fullHeightNodes, layoutMode: defaultLayout,
    gpuProfile,
    gpuProfileInfo,
    activeTabId,
    selectedRun,
    nodeTypeMap,
    refreshCatalog,
    openGraphInNewTab,
    updateGraph,
    scheduleFitView,
    requestLayout,
    pushStatus,
    setSelectedRunId,
    setRightPanelMode,
    setRightPanelOpen,
    workflowId: savedWorkflowId,
    onWorkflowSaved: (tabId, workflowId, savedGraph) => {
      setTabs((current) => current.map((tab) => tab.id === tabId ? markWorkflowTabSaved(tab, workflowId, savedGraph) : tab));
    },
    onRunAccepted: (run) => {
      setRuns((current) => [run, ...current.filter((item) => item.run_id !== run.run_id)]);
      refreshRuns?.();
    },
    onGraphActionError,
  });
  const [outputByTab, setOutputByTab] = useState<Record<string, string>>({});
  const runOutputs = graph.nodes.filter((node) => {
    const role = nodeTypeMap.get(node.type)?.role;
    return role === "training_sink" || role === "inference_sink" || role === "evaluation_sink";
  });
  const runOutputIds = new Set(runOutputs.map((node) => node.id));
  const linkedUpstreamOutputs = new Set(
    graph.edges
      .filter((edge) => runOutputIds.has(edge.source) && runOutputIds.has(edge.target))
      .map((edge) => edge.source),
  );
  const terminalOutputs = runOutputs.filter((node) => !linkedUpstreamOutputs.has(node.id));
  const trainers = terminalOutputs.filter((node) => nodeTypeMap.get(node.type)?.role === "training_sink");
  const explicitOutput = activeTabId ? outputByTab[activeTabId] : undefined;
  const runOutputId = runOutputs.find((node) => node.id === explicitOutput)?.id
    ?? (runOutputs.length === 1
      ? runOutputs[0].id
      : trainers.length === 1
        ? trainers[0].id
        : linkedUpstreamOutputs.size > 0 && terminalOutputs.length === 1
          ? terminalOutputs[0].id
          : undefined);
  const validation = useGraphValidation(graph, nodeTypeMap, activeTabId, runOutputId);
  const selectProblemNode = useCallback((nodeId: string) => {
    editorTools.revealStage?.(nodeId);
    selectNodeInInspector(nodeId, {
      setSelectedEdgeId,
      setSelectedNodeId: setActiveSelectedNodeId,
      setRightPanelOpen,
      setRightPanelMode,
    });
    const node = graphNodeMap.get(nodeId);
    if (node) reactFlow.setCenter(node.position.x + 130, node.position.y + 80, { zoom: 1.15, duration: canvasMotionDuration(180) });
  }, [editorTools.revealStage, graphNodeMap, reactFlow, setActiveSelectedNodeId]);
  const selectProblem = useProblemFocus({
    activeTabId,
    semanticKey: validation.semanticKey,
    selectedNodeId,
    inspectorOpen: rightPanelOpen || rightPanelPinned,
    inspectorMode: rightPanelMode,
    selectNode: selectProblemNode,
  });
  const [manualHubOpen, setManualHubOpen] = useState(false);
  const hubVisible = showStartChooser || manualHubOpen;
  const openSelectedTemplate = useCallback((template: GraphCatalog["templates"][number]) => {
    cancelCatalogBootstrap();
    return openTemplate(template, () => {
      setShowStartChooser(false);
      setManualHubOpen(false);
    });
  }, [cancelCatalogBootstrap, openTemplate]);
  const openSelectedSavedWorkflow = useCallback((slug: string) => {
    cancelCatalogBootstrap();
    return loadSavedWorkflow(slug, () => {
      setShowStartChooser(false);
      setManualHubOpen(false);
    });
  }, [cancelCatalogBootstrap, loadSavedWorkflow]);
  const leaveStartChooser = useCallback(() => {
    cancelCatalogBootstrap();
    cancelWorkflowOpen();
    setShowStartChooser(false);
    setManualHubOpen(false);
  }, [cancelCatalogBootstrap, cancelWorkflowOpen]);
  // Also cover editing shortcuts and other graph changes made outside the
  // chooser. A pending selection must not take focus after manual editing.
  useEffect(() => {
    if (showStartChooser && (graph.name !== "Workflow" || graph.nodes.length > 0 || graph.edges.length > 0)) {
      cancelWorkflowOpen();
      setShowStartChooser(false);
    }
  }, [cancelWorkflowOpen, graph.edges.length, graph.name, graph.nodes.length, showStartChooser]);
  const runActivity = useMemo(
    () => describeRunActivity(selectedRun, graph, nodeTypeMap, isLaunching),
    [graph, isLaunching, nodeTypeMap, selectedRun],
  );
  const openNodeInspector = useCallback((nodeId: string) => {
    selectNodeInInspector(nodeId, {
      setSelectedEdgeId,
      setSelectedNodeId: setActiveSelectedNodeId,
      setRightPanelOpen,
      setRightPanelMode,
    });
  }, [setActiveSelectedNodeId, setSelectedEdgeId, setRightPanelMode, setRightPanelOpen]);
  const { rfNodes, rfEdges } = useStudioFlowRendering({
    workflowId: workflowRunId,
    vertical: layoutMode === "topdown",
    graph, runs, nodeTypeMap, selectedNodeId, expandAllNodes, fullHeightNodes, selectedEdgeId, edgePathStyle, setSelectedEdgeId, activeConnection,
    runActivity, launchingSink, focusedNodeIds: editorTools.focusedNodeIds, collapsedStages: editorTools.collapsedStages,
    visibleGraph: editorTools.visibleGraph, launchGraphForSink, updateGraph,
    setSelectedNodeId: setActiveSelectedNodeId, updateNodeParam, pushStatus,
    onOpenInspector: openNodeInspector,
  });
  const measured = rfNodes.length > 0 && rfNodes.every(n => n.hidden || (n.measured?.width && n.measured.height));
  // React Flow emits dimensions via onNodesChange. Restart the quiet frames
  // on every graph change and stop listening as soon as the transition ends.
  useEffect(() => {
    if (!pendingLayout || !measured) return;
    let frame = requestAnimationFrame(() => {
      frame = requestAnimationFrame(() => {
        const base = pendingLayout.align
          ? layoutGraph(graph, nodeTypeMap, "regular", expandAllNodes, layoutMode, fullHeightNodes)
          : graph;
        const nodes = resolveNodeOverlaps(base.nodes, nodeTypeMap, {
          gapX: 32, gapY: 24, expanded: expandAllNodes, fullHeight: fullHeightNodes,
        });
        if (nodes !== graph.nodes) {
          updateGraphTransient(current => current.nodes === graph.nodes ? { ...current, nodes } : current, false);
          // Verify the committed positions after React Flow has rendered them.
          setPendingLayout({ fit: pendingLayout.fit, align: false });
          return;
        }
        setPendingLayout(null);
        if (pendingLayout.fit) scheduleFitView();
      });
    });
    return () => cancelAnimationFrame(frame);
  }, [pendingLayout, measured, graph, updateGraphTransient, nodeTypeMap, expandAllNodes, layoutMode, fullHeightNodes, scheduleFitView]);

  const {
    addNode,
    onConnect,
    onConnectStart,
    onConnectEnd,
    onNodesChange,
    onDelete,
    onPaneContextMenu,
    onContextMenuKeyDown,
    onDragStart,
    onDragEnd,
    onCanvasDragOver,
    onCanvasDrop,
  } = useStudioCanvasHandlers({
    awaitingSize,
    graph,
    nodeTypeMap,
    reactFlow,
    draggedTypeRef,
    searchRef,
    contextMenu,
    contextResults,
    contextIndex,
    activeConnection,
    updateGraph,
    updateGraphTransient,
    requestConnectionReplacement,
    setActiveSelectedNodeId,
    setActiveConnection,
    setConnectionPicker,
    setConnectionPickerQuery,
    setConnectionPickerIndex,
    setSidebarOpen,
    setStatusMessage: pushStatus,
    setContextMenu,
    setContextQuery,
    setContextIndex,
  });

  const { onConnectionPickerPick, onConnectionPickerKeyDown } = useConnectionPickerActions({
    picker: connectionPicker,
    results: connectionPickerResults,
    index: connectionPickerIndex,
    graph,
    nodeTypeMap,
    onConnect,
    requestConnectionReplacement,
    updateGraph,
    setSelectedNodeId: setActiveSelectedNodeId,
    setPicker: setConnectionPicker,
    setQuery: setConnectionPickerQuery,
    setIndex: setConnectionPickerIndex,
    pushStatus,
  });
  const {
    toggleCategory,
    collapseAllGroups,
    expandAllGroups,
    setSidebarGrouping,
  } = useStudioPreferences({
    sidebarGroups,
    setCollapsedCats,
    setSidebarGroupingState,
  });

  const runStatus = selectedRun?.status || "idle";
  const runProgress = computeRunProgress(selectedRun);
  const progressNum = parseInt(runProgress, 10) || 0;
  useRunDocumentTitle({ graphName: graph.name, run: selectedRun, progress: progressNum, activity: runActivity, isLaunching });
  return (
    <>
    <StudioShell
      graph={graph}
      catalog={catalog}
      reloadCustomNodes={reloadCustomNodes}
      tabs={tabs}
      activeTabId={activeTabId}
      workflowRunId={workflowRunId}
      sidebarPinned={sidebarPinned}
      sidebarOpen={sidebarOpen}
      sidebarQuery={sidebarQuery}
      sidebarGroups={sidebarGroups}
      sidebarGroupColors={sidebarGroupColors}
      collapsedCats={collapsedCats}
      sidebarGrouping={sidebarGrouping}
      theme={theme}
      gpuProfile={gpuProfile}
      gpuProfileInfo={gpuProfileInfo}
      onGpuProfileChange={handleGpuProfileChange}
      rightPanelMode={rightPanelMode}
      rightPanelOpen={rightPanelOpen}
      rightPanelPinned={rightPanelPinned}
      canvasToolbarOpen={canvasToolbarOpen}
      selectedRun={selectedRun}
      selectedRunId={selectedRunId}
      selectedNodeId={selectedNodeId}
      runs={runs}
      runsError={runsError}
      refreshRuns={refreshRuns}
      statusMessage={statusMessage}
      statusFeed={statusFeed}
      errorToast={errorToast}
      dismissErrorToast={dismissErrorToast}
      runStatus={runStatus}
      runProgress={runProgress}
      progressNum={progressNum}
      isLaunching={isLaunching}
      isValidating={validation.isValidating}
      validationPhase={validation.phase}
      problems={validation.problems}
      problemsOpen={validation.open}
      onToggleProblems={validation.togglePanel}
      onSelectProblem={selectProblem}
      loadingMessage={isCatalogLoading ? "Loading catalog…" : openingWorkflowLabel}
      isWorkflowLoading={openingWorkflowLabel !== null}
      nodeTypeMap={nodeTypeMap}
      focusMode={editorTools.focusMode}
      expandAllNodes={expandAllNodes}
      fullHeightNodes={fullHeightNodes}
      layoutMode={layoutMode}
      edgeVisibility={editorTools.edgeVisibility}
      edgePathStyle={edgePathStyle}
      onToggleFocus={() => editorTools.setFocusMode((enabled) => !enabled)}
      onToggleExpandAllNodes={() => {
        setExpandAllNodes(!expandAllNodes);
        persistExpandAllNodes(!expandAllNodes);
        if (!expandAllNodes) {
          setFullHeightNodes(true);
          persistFullHeightNodes(true);
        }
        requestLayout(true);
      }}
      onToggleFullHeightNodes={() => {
        setFullHeightNodes(!fullHeightNodes);
        persistFullHeightNodes(!fullHeightNodes);
        if (!fullHeightNodes) {
          setExpandAllNodes(true);
          persistExpandAllNodes(true);
        }
        requestLayout(true);
      }}
      onEdgeVisibilityChange={editorTools.setEdgeVisibility}
      onEdgePathStyleChange={(value) => { setEdgePathStyle(value); writeLocalItem("sound-workflow-edge-style", value); }}
      onFitWorkflow={scheduleFitView}
      onZoomIn={() => { void reactFlow.zoomIn({ duration: canvasMotionDuration(140) }); }}
      onZoomOut={() => { void reactFlow.zoomOut({ duration: canvasMotionDuration(140) }); }}
      onZoomReset={() => { void reactFlow.zoomTo(1, { duration: canvasMotionDuration(160) }); }}
      onCanvasViewportSaved={(viewport) => setTabs((current) => {
        const saved = current.find((tab) => tab.id === activeTabId)?.viewport;
        if (!activeTabId || (saved?.x === viewport.x && saved.y === viewport.y && saved.zoom === viewport.zoom)) return current;
        return current.map((tab) => tab.id === activeTabId ? { ...tab, viewport } : tab);
      })}
      onJumpToNode={(nodeId, stageOnly) => {
        const node = graphNodeMap.get(nodeId);
        if (!node) return;
        editorTools.revealStage?.(nodeId);
        if (!stageOnly) openNodeInspector(nodeId);
        reactFlow.setCenter(node.position.x + 140, node.position.y + (stageOnly ? 150 : 80), {
          zoom: stageOnly ? 0.9 : 1.15, duration: canvasMotionDuration(180),
        });
      }}
      onOpenPalette={editorTools.openCommandPalette}
      onActiveNodeClick={() => {
        if (selectedRun?.error) {
          if (identifyGraphErrorTarget(selectedRun.error, graph, nodeTypeMap)) {
            onGraphActionError(new Error(selectedRun.error), "launch");
          } else {
            setRightPanelMode("runs");
            setRightPanelOpen(true);
          }
          return;
        }
        if (!runActivity.activeNodeId) return;
        setActiveSelectedNodeId(runActivity.activeNodeId); setRightPanelMode("runs"); setRightPanelOpen(true); setRightPanelPinned(true);
        const node = graphNodeMap.get(runActivity.activeNodeId);
        if (node) reactFlow.setCenter(node.position.x + 130, node.position.y + 80, { zoom: 1.15, duration: canvasMotionDuration(180) });
      }}
      canUndo={canUndo}
      canRedo={canRedo}
      onUndo={undo}
      onRedo={redo}
      onDuplicate={editorTools.duplicateSelectedNode}
      onCopy={editorTools.copySelectedNode}
      onPaste={() => { leaveStartChooser(); editorTools.pasteNode(); }}
      saveState={saveState}
      onExportRecovery={sessionRecovery.current.length ? () => exportSessionRecovery(sessionRecovery.current) : undefined}
      collapsedStages={editorTools.collapsedStages}
      onToggleStage={editorTools.toggleStage}
      onImportWorkflow={(nextGraph) => { leaveStartChooser(); openGraphInNewTab(nextGraph, `Imported ${nextGraph.name}`); }}
      onAddAudioInputNode={(uploadedPath, fileName) => {
        leaveStartChooser();
        const audioType = nodeTypeMap.get("audio_source") ?? {
          type: "audio_source",
          title: "Audio Source",
          category: "data",
          fields: [{ key: "path", label: "Audio File", kind: "path", default: "" }],
        };
        addNode(audioType, undefined, { path: uploadedPath });
        pushStatus(`Added Audio Source node for ${fileName}.`, "success", { source: "drop" });
      }}
      onDropStatus={(message, level) => pushStatus(message, level, { source: "drop" })}
      onReplaceGraph={(nextGraph) => { leaveStartChooser(); updateGraph(() => nextGraph); }}
      onMergeSubgraph={(nodes, edges) => { leaveStartChooser(); editorTools.mergeSubgraph(nodes, edges); }}
      runActivity={runActivity}
      measuringLayout={Boolean(pendingLayout)}
      onGraphReturn={() => requestLayout(true, false)}
      rfNodes={selectedIds && selectedIds.size > 1 ? rfNodes.map(node =>
        selectedIds.has(node.id) ? { ...node, selected: true, data: { ...node.data, selected: true } } : node) : rfNodes}
      rfEdges={rfEdges}
      contextMenu={contextMenu}
      contextQuery={contextQuery}
      contextIndex={contextIndex}
      contextResults={contextResults}
      contextRef={contextRef}
      searchRef={searchRef}
      connectionPicker={connectionPicker}
      connectionPickerQuery={connectionPickerQuery}
      connectionPickerIndex={connectionPickerIndex}
      connectionPickerResults={connectionPickerResults}
      connectionPickerRef={connectionPickerRef}
      connectionPickerSearchRef={connectionPickerSearchRef}
      setSidebarPinned={setSidebarPinned}
      setSidebarOpen={setSidebarOpen}
      setCanvasToolbarOpen={setCanvasToolbarOpen}
      setSidebarQuery={setSidebarQuery}
      toggleCategory={toggleCategory}
      collapseAllGroups={collapseAllGroups}
      expandAllGroups={expandAllGroups}
      setSidebarGrouping={setSidebarGrouping}
      onThemeChange={setTheme}
      hubOpen={hubVisible}
      onCloseModelHub={leaveStartChooser}
      onOpenModelHub={() => {
        if (hubVisible) {
          leaveStartChooser();
        } else {
          setSidebarPinned(false);
          setSidebarOpen(false);
          setManualHubOpen(true);
        }
      }}
      hubPanel={hubVisible ? (
        <FirstRunChooser
          catalog={catalog}
          openingLabel={openingWorkflowLabel}
          errorMessage={errorToast?.source === "workflow" ? errorToast.message : null}
          canDismiss={manualHubOpen && (graph.name !== "Workflow" || graph.nodes.length > 0 || graph.edges.length > 0)}
          gpuProfile={gpuProfile}
          gpuProfileInfo={gpuProfileInfo}
          onOpen={(template) => { void openSelectedTemplate(template); }}
          onOpenRecipeGraph={(nextGraph, title) => {
            leaveStartChooser();
            openGraphInNewTab(nextGraph, `Opened Golden Recipe ${title}`);
          }}
          onOpenSaved={(slug) => { void openSelectedSavedWorkflow(slug); }}
          onBlank={leaveStartChooser}
        />
      ) : null}
      onArrangeModeChange={(active) => { if (active) leaveStartChooser(); }}
      saveWorkflow={(saveCopy) => { leaveStartChooser(); void saveWorkflow(saveCopy).catch((error: Error) => pushStatus(error.message, "error", { source: "save" })); }}
      validateGraph={() => void validation.validate()}
      runOutputs={runOutputs}
      runOutputId={runOutputId}
      onRunOutputChange={(id) => {
        if (activeTabId) setOutputByTab((current) => ({ ...current, [activeTabId]: id }));
      }}
      autoAlignGraph={() => alignGraph(layoutMode === "compact" ? "compact" : "regular", false, expandAllNodes, layoutMode, fullHeightNodes)}
      autoAlignAndFitGraph={() => alignGraph(layoutMode === "compact" ? "compact" : "regular", true, expandAllNodes, layoutMode, fullHeightNodes)}
      onAlignWithMode={(mode) => {
        if (activeTabId) setTabLayouts(current => ({ ...current, [activeTabId]: mode }));
        setDefaultLayout(mode === "topdown" ? "balanced" : mode);
        persistLayoutMode(mode);
        alignGraph(mode === "compact" ? "compact" : "regular", true, expandAllNodes, mode, fullHeightNodes);
      }}
      launchGraph={(sinkNodeId) => void launchGraphForSink(sinkNodeId ?? runOutputId)}
      stopRun={() => void stopRun().catch((error: Error) => pushStatus(error.message, "error", { source: "stop" }))}
      createTab={() => { leaveStartChooser(); createTab(); }}
      setActiveTabId={(tabId) => { leaveStartChooser(); setActiveTabId(tabId); }}
      closeTab={(tabId) => { leaveStartChooser(); closeTab(tabId); }}
      lastClosedTab={recentlyClosedTabs[recentlyClosedTabs.length - 1]}
      restoreClosedTab={() => { leaveStartChooser(); restoreClosedTab(); }}
      onSidebarNodeAdd={(nodeType) => { leaveStartChooser(); addNode(nodeType); }}
      onSidebarNodeDragStart={onDragStart}
      onSidebarNodeDragEnd={onDragEnd}
      onGraphNameChange={(value) => { leaveStartChooser(); updateGraph((current) => ({ ...current, name: value })); }}
      openTemplate={openSelectedTemplate}
      loadSavedWorkflow={openSelectedSavedWorkflow}
      setRightPanelMode={setRightPanelMode}
      setRightPanelOpen={setRightPanelOpen}
      setRightPanelPinned={setRightPanelPinned}
      setSelectedRunId={setSelectedRunId}
      onParamChange={updateNodeParam}
      onParamsChange={updateNodeParams}
      onConnectPort={(nodeId, portKey, anchor, direction) => {
        const node = graphNodeMap.get(nodeId);
        if (!node) return;
        const bounds = anchor.getBoundingClientRect();
        setContextMenu(null);
        setConnectionPickerQuery("");
        setConnectionPickerIndex(0);
        setConnectionPicker({
          x: bounds.left, y: bounds.bottom, canvasX: node.position.x + (direction === "source" ? 320 : -320), canvasY: node.position.y,
          connection: { nodeId, handleId: portKey, handleType: direction }, returnFocus: anchor,
        });
      }}
      onCommitPairedCheckpoint={commitPairedCheckpoint}
      onCanvasDragOver={onCanvasDragOver}
      onCanvasDrop={(event) => { leaveStartChooser(); onCanvasDrop(event); }}
      onConnectStart={onConnectStart}
      onConnectEnd={onConnectEnd}
      onNodesChange={changes => {
        if (changes.some(change => change.type === "position")) setPendingLayout(null);
        const selections = changes.filter(change => change.type === "select");
        if (selections.length) {
          const next = new Set(selectedIds ?? (selectedNodeId ? [selectedNodeId] : []));
          for (const change of selections) change.selected ? next.add(change.id) : next.delete(change.id);
          setSelection(next);
          setActiveSelectedNodeId([...next].at(-1) ?? null);
        }
        onNodesChange(changes.filter(change => change.type !== "select"));
      }}
      onDelete={onDelete}
      onConnect={onConnect}
      isValidConnection={(connection) =>
        analyzeConnection({
          connection,
          graph,
          graphNodeMap,
          nodeTypeMap,
        }).semanticCompatible
      }
      onNodeClick={(event, node) => {
        if (event.ctrlKey || event.metaKey || event.shiftKey) return;
        const nodeType = graphNodeMap.get(node.id)?.type || "";
        if (rightPanelMode === "runs" && isReviewNodeType(nodeType)) {
          setSelectedEdgeId(null);
          setActiveSelectedNodeId(node.id);
          setRightPanelOpen(true);
        } else {
          openNodeInspector(node.id);
        }
      }}
      onEdgeClick={(_event, edge) => {
        setActiveSelectedNodeId(null);
        setSelectedEdgeId(edge.id);
      }}
      onPaneClick={() => {
        if (hubVisible) leaveStartChooser();
        setSelectedEdgeId(null);
        setActiveSelectedNodeId(null);
        setSidebarOpen(false);
        if (!rightPanelPinned) setRightPanelOpen(false);
      }}
      onPaneContextMenu={(event) => { leaveStartChooser(); onPaneContextMenu(event); }}
      setContextQuery={setContextQuery}
      onContextMenuKeyDown={onContextMenuKeyDown}
      onContextMenuPick={(result, menu) => { leaveStartChooser(); addNode(result.nodeType, { x: menu.canvasX, y: menu.canvasY }); }}
      setConnectionPickerQuery={setConnectionPickerQuery}
      onConnectionPickerKeyDown={onConnectionPickerKeyDown}
      onConnectionPickerPick={onConnectionPickerPick}
    />
    {connectionReplacement ? (
      <ConnectionReplacementConfirmation
        confirmation={connectionReplacement}
        onCancel={cancelConnectionReplacement}
        onAccept={acceptConnectionReplacement}
      />
    ) : null}
    {catalogLoadError && !isCatalogLoading ? (
      <section className="studio-start" aria-label="Catalog unavailable">
        <p role="alert">{catalogLoadError}</p>
        <button type="button" onClick={() => { setCatalogLoadError(null); retryCatalog(); }}>Retry catalog</button>
      </section>
    ) : null}
    </>
  );
}

export function selectNodeInInspector(nodeId: string, actions: {
  setSelectedEdgeId: (edgeId: string | null) => void;
  setSelectedNodeId: (nodeId: string | null) => void;
  setRightPanelOpen: (open: boolean) => void;
  setRightPanelMode: (mode: PanelMode) => void;
}) {
  actions.setSelectedEdgeId(null);
  actions.setSelectedNodeId(nodeId);
  actions.setRightPanelMode("inspector");
  actions.setRightPanelOpen(true);
}
export function App() {
  return (
    <ReactFlowProvider>
      <AppInner />
    </ReactFlowProvider>
  );
}
