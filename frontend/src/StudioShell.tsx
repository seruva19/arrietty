import { CloseIcon } from "./studio-icons";
import { useEffect, useId, useMemo, useState } from "react";
import { StudioChrome } from "./StudioChrome";
import { StudioDropOverlay } from "./StudioDropOverlay";
import { StudioWorkspace } from "./StudioWorkspace";
import { useStudioFileDrop } from "./useStudioFileDrop";
import { ProblemsPanel } from "./ProblemsPanel";
import { WorkflowCanvasToolbar } from "./WorkflowCanvasToolbar";
import { resolveSetup } from "./StudioSetup";
import { canAutoRunConditionalBranches } from "./studio-model";
import { runStatusLabel } from "./studio-run-progress";
import type { RunRecord } from "./studio-types";
import type { StudioShellProps } from "./studio-shell-types";
import type { ArrangeImportBundle } from "./daw/ArrangeWorkspace";

const LEFT_RAIL_PINNED_KEY = "arrietty.leftRailVisible.v2";

function getInitialLeftRailPinned(): boolean {
  if (typeof window === "undefined") return true;
  try {
    const saved = window.localStorage.getItem(LEFT_RAIL_PINNED_KEY);
    return saved === null ? true : saved === "true";
  } catch {
    return true;
  }
}

function formatStatusTime(timestamp: string): string {
  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) {
    return "";
  }
  return date.toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

export function compactStatusText(run: RunRecord | null, runProgress: string) {
  if (!run) {
    return "idle";
  }
  if (run.stage === "environment" && ["queued", "running"].includes(run.status)) {
    return runStatusLabel(run.status, "Preparing dependencies");
  }
  const label = runStatusLabel(run.status, run.stage);
  return runProgress ? `${label} · ${runProgress}` : label;
}

export function studioLayoutClassName({
  sidebarOpen,
  sidebarPinned,
  leftRailPinned = false,
  rightPanelVisible,
  rightPanelPinned,
  canvasToolbarOpen,
  problemsOpen = false,
}: {
  sidebarOpen: boolean;
  sidebarPinned: boolean;
  leftRailPinned?: boolean;
  rightPanelVisible: boolean;
  rightPanelPinned: boolean;
  canvasToolbarOpen: boolean;
  problemsOpen?: boolean;
}) {
  return [
    "app-layout",
    leftRailPinned && "left-rail-pinned",
    sidebarOpen && "sidebar-open",
    sidebarPinned && "sidebar-pinned",
    rightPanelVisible && "right-panel-visible",
    rightPanelPinned && "right-pinned",
    canvasToolbarOpen && "canvas-toolbar-open",
    problemsOpen && "problems-open",
  ].filter(Boolean).join(" ");
}

export function StudioShell({
  workflowRunId,
  graph,
  catalog,
  reloadCustomNodes,
  tabs,
  activeTabId,
  sidebarPinned,
  sidebarOpen,
  sidebarQuery,
  sidebarGroups,
  sidebarGroupColors,
  collapsedCats,
  sidebarGrouping,
  theme,
  gpuProfile,
  gpuProfileInfo,
  onGpuProfileChange,
  rightPanelMode,
  rightPanelOpen,
  rightPanelPinned,
  canvasToolbarOpen,
  selectedRun,
  selectedRunId,
  selectedNodeId,
  runs,
  runsError = null,
  refreshRuns,
  statusMessage,
  statusFeed,
  errorToast,
  dismissErrorToast,
  runStatus,
  runProgress,
  progressNum,
  isLaunching,
  isValidating = false,
  validationPhase = "idle",
  problems = [],
  problemsOpen = false,
  onToggleProblems = () => {},
  onSelectProblem,
  loadingMessage,
  isWorkflowLoading,
  nodeTypeMap,
  focusMode,
  expandAllNodes,
  edgeVisibility,
  edgePathStyle,
  onToggleFocus,
  onToggleExpandAllNodes,
  onEdgeVisibilityChange,
  onEdgePathStyleChange,
  onFitWorkflow,
  onZoomIn,
  onZoomOut,
  onZoomReset,
  onJumpToNode,
  onOpenPalette,
  onActiveNodeClick,
  canUndo,
  canRedo,
  onUndo,
  onRedo,
  onDuplicate,
  onCopy,
  onPaste,
  saveState,
  onExportRecovery,
  collapsedStages,
  onToggleStage,
  onReplaceGraph,
  onImportWorkflow,
  onAddAudioInputNode,
  onDropStatus,
  onMergeSubgraph,
  runActivity,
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
  setSidebarPinned,
  setSidebarOpen,
  setCanvasToolbarOpen,
  setSidebarQuery,
  toggleCategory,
  collapseAllGroups,
  expandAllGroups,
  setSidebarGrouping,
  onThemeChange,
  hubOpen = false,
  hubPanel,
  onOpenModelHub,
  onCloseModelHub,
  onArrangeModeChange,
  saveWorkflow,
  validateGraph,
  autoAlignGraph,
  autoAlignAndFitGraph,
  layoutMode,
  measuringLayout,
  onGraphReturn,
  onAlignWithMode,
  fullHeightNodes,
  onToggleFullHeightNodes,
  launchGraph,
  runOutputs = [],
  runOutputId,
  onRunOutputChange,
  stopRun,
  createTab,
  setActiveTabId,
  closeTab,
  lastClosedTab,
  restoreClosedTab,
  onSidebarNodeAdd,
  onSidebarNodeDragStart,
  onSidebarNodeDragEnd,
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
  onCanvasDragOver,
  onCanvasDrop,
  onCanvasViewportSaved,
  onConnectStart,
  onConnectEnd,
  onNodesChange,
  onDelete,
  onConnect,
  isValidConnection,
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
}: StudioShellProps) {
  const workflowTabSetId = useId();
  const workspaceTabId = tabs.some((tab) => tab.id === activeTabId) ? activeTabId : tabs[0]?.id ?? null;
  const [statusLogOpen, setStatusLogOpen] = useState(false);
  const [leftRailPinned, setLeftRailPinned] = useState<boolean>(getInitialLeftRailPinned);
  const [setupTab, setSetupTab] = useState<string | null>(null);
  const [showArrange, setShowArrange] = useState(false);
  const [pendingArrangeImport, setPendingArrangeImport] = useState<ArrangeImportBundle | null>(null);
  const [zoomPercent, setZoomPercent] = useState(100);
  const openInArrange = (bundle: ArrangeImportBundle) => {
    setPendingArrangeImport(bundle);
    setShowArrange(true);
    onArrangeModeChange?.(true);
  };
  const revealGraphView = () => {
    setShowArrange(false);
    onArrangeModeChange?.(false);
    setSetupTab(null);
    onGraphReturn?.();
  };
  const fileDrop = useStudioFileDrop({
    graph,
    catalog,
    onImportWorkflow: onImportWorkflow
      ? (imported) => {
          revealGraphView();
          onImportWorkflow(imported);
        }
      : undefined,
    onAddAudioInputNode: onAddAudioInputNode
      ? (uploadedPath, fileName) => {
          revealGraphView();
          onAddAudioInputNode(uploadedPath, fileName);
        }
      : undefined,
    onParamChange: (nodeId, field, value) => {
      revealGraphView();
      onParamChange(nodeId, field, value);
    },
    onOpenInArrange: openInArrange,
    onDropStatus,
  });
  useEffect(() => {
    try {
      window.localStorage.setItem(LEFT_RAIL_PINNED_KEY, String(leftRailPinned));
    } catch {
      // ignore storage errors
    }
  }, [leftRailPinned]);
  const setupGroups = useMemo(
    () => (nodeTypeMap ? resolveSetup(graph, nodeTypeMap, runOutputId) : null),
    [graph, nodeTypeMap, runOutputId],
  );
  const showSetup = Boolean(setupGroups && activeTabId && setupTab === activeTabId);
  const rightPanelVisible = rightPanelOpen || rightPanelPinned;
  const latestStatus = statusFeed[0] || null;
  const visibleSource = (source?: string) =>
    source && source.trim().toLowerCase() !== "arrietty" ? source : null;
  const footerMetrics = [
    { label: "nodes", value: String(graph.nodes.length) },
    { label: "links", value: String(graph.edges.length) },
    { label: "tabs", value: String(tabs.length) },
    { label: "run", value: compactStatusText(selectedRun, runProgress) },
  ];

  return (
    <div
      className={studioLayoutClassName({
        sidebarOpen,
        sidebarPinned,
        leftRailPinned,
        rightPanelVisible,
        rightPanelPinned,
        canvasToolbarOpen,
        problemsOpen,
      })}
      aria-busy={Boolean(loadingMessage)}
      {...fileDrop.captureHandlers}
    >
      <StudioChrome
        graph={graph}
        nodeTypeMap={nodeTypeMap}
        onReloadCustomNodes={reloadCustomNodes}
        tabs={tabs}
        activeTabId={workspaceTabId}
        workflowTabSetId={workflowTabSetId}
        sidebarPinned={sidebarPinned}
        sidebarOpen={sidebarOpen}
        leftRailPinned={leftRailPinned}
        canvasToolbarOpen={canvasToolbarOpen}
        rightPanelVisible={rightPanelVisible}
        sidebarQuery={sidebarQuery}
        sidebarGroups={sidebarGroups}
        sidebarGroupColors={sidebarGroupColors}
        collapsedCats={collapsedCats}
        sidebarGrouping={sidebarGrouping}
        theme={theme}
        gpuProfile={gpuProfile}
        gpuProfileInfo={gpuProfileInfo}
        onGpuProfileChange={onGpuProfileChange}
        selectedRun={selectedRun}
        statusMessage={statusMessage}
        runStatus={runStatus}
        runProgress={runProgress}
        progressNum={progressNum}
        isLaunching={isLaunching}
        isValidating={isValidating}
        validateGraph={validateGraph}
        runActivity={runActivity}
        hasSetupView={Boolean(setupGroups && activeTabId)}
        showSetup={showSetup}
        onShowSetupChange={(show) => {
          if (show) onCloseModelHub?.();
          setShowArrange(false);
          setSetupTab(show ? activeTabId : null);
          if (!show) onGraphReturn?.();
        }}
        showArrange={showArrange}
        onShowArrangeChange={(show) => {
          setShowArrange(show);
          onArrangeModeChange?.(show);
          if (!show && !showSetup) onGraphReturn?.();
        }}
        problemsCount={problems.length}
        problemsOpen={problemsOpen}
        onToggleProblems={onToggleProblems}
        onOpenPalette={onOpenPalette}
        hubOpen={hubOpen}
        onCloseModelHub={onCloseModelHub}
        onOpenModelHub={onOpenModelHub || (() => {
          setRightPanelMode("library");
          setRightPanelOpen(true);
        })}
        onOpenRuns={() => {
          setRightPanelMode("runs");
          setRightPanelOpen(true);
        }}
        onOpenWorkflow={() => {
          setRightPanelMode("workflow");
          setRightPanelOpen(true);
        }}
        setLeftRailPinned={setLeftRailPinned}
        setSidebarPinned={setSidebarPinned}
        setSidebarOpen={setSidebarOpen}
        setCanvasToolbarOpen={setCanvasToolbarOpen}
        onToggleRightPanel={() => {
          const visible = rightPanelOpen || rightPanelPinned;
          if (visible) setRightPanelPinned(false);
          setRightPanelOpen(!visible);
        }}
        setSidebarQuery={setSidebarQuery}
        toggleCategory={toggleCategory}
        collapseAllGroups={collapseAllGroups}
        expandAllGroups={expandAllGroups}
        setSidebarGrouping={setSidebarGrouping}
        onThemeChange={onThemeChange}
        launchGraph={launchGraph}
        runOutputs={runOutputs}
        runOutputId={runOutputId}
        onRunOutputChange={onRunOutputChange}
        stopRun={stopRun}
        createTab={createTab}
        setActiveTabId={setActiveTabId}
        closeTab={closeTab}
        lastClosedTab={lastClosedTab}
        restoreClosedTab={restoreClosedTab}
        savedWorkflows={catalog.saved_workflows}
        onOpenSavedWorkflow={loadSavedWorkflow}
        onSidebarNodeAdd={onSidebarNodeAdd}
        onSidebarNodeDragStart={onSidebarNodeDragStart}
        onSidebarNodeDragEnd={onSidebarNodeDragEnd}
        onActiveNodeClick={onActiveNodeClick}
      />

      <StudioWorkspace
        measuringLayout={measuringLayout}
        graph={graph}
        editorTabId={workspaceTabId}
        tabIds={tabs.map((tab) => tab.id)}
        tabs={tabs}
        onSelectTab={setActiveTabId}
        workflowTabSetId={workflowTabSetId}
        workflowRunId={workflowRunId}
        runOutputId={runOutputId}
        needsRunOutput={
          runOutputs.length > 1
          && !runOutputId
          && !canAutoRunConditionalBranches(graph, runOutputs, nodeTypeMap)
        }
        catalog={catalog}
        gpuProfile={gpuProfile}
        gpuProfileInfo={gpuProfileInfo}
        setupGroupsOverride={setupGroups}
        showSetupOverride={showSetup}
        onShowSetupChange={(show) => {
          setShowArrange(false);
          setSetupTab(show ? activeTabId : null);
          if (!show) onGraphReturn?.();
        }}
        showArrange={showArrange}
        hubOpen={Boolean(hubPanel)}
        pendingArrangeImport={pendingArrangeImport}
        onArrangeImportConsumed={() => setPendingArrangeImport(null)}
        onOpenInArrange={openInArrange}
        rightPanelMode={rightPanelMode}
        rightPanelOpen={rightPanelOpen}
        rightPanelPinned={rightPanelPinned}
        selectedRunId={selectedRunId}
        selectedRun={selectedRun}
        selectedNodeId={selectedNodeId}
        runs={runs}
        runsError={runsError}
        refreshRuns={refreshRuns}
        rfNodes={rfNodes}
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
        saveWorkflow={saveWorkflow}
        validateGraph={validateGraph}
        autoAlignGraph={autoAlignGraph}
        autoAlignAndFitGraph={autoAlignAndFitGraph}
        onGraphNameChange={onGraphNameChange}
        openTemplate={openTemplate}
        loadSavedWorkflow={loadSavedWorkflow}
        setRightPanelMode={setRightPanelMode}
        setRightPanelOpen={setRightPanelOpen}
        setRightPanelPinned={setRightPanelPinned}
        setSelectedRunId={setSelectedRunId}
        onParamChange={onParamChange}
        onParamsChange={onParamsChange}
        onConnectPort={onConnectPort}
        onCommitPairedCheckpoint={onCommitPairedCheckpoint}
        launchGraph={launchGraph}
        isLaunching={isLaunching}
        isValidating={isValidating}
        isWorkflowLoading={isWorkflowLoading}
        nodeTypeMap={nodeTypeMap}
        focusMode={focusMode}
        expandAllNodes={expandAllNodes}
        edgeVisibility={edgeVisibility}
        toolbarOpen={canvasToolbarOpen}
        edgePathStyle={edgePathStyle}
        onToggleFocus={onToggleFocus}
        onToggleExpandAllNodes={onToggleExpandAllNodes}
        onEdgeVisibilityChange={onEdgeVisibilityChange}
        onEdgePathStyleChange={onEdgePathStyleChange}
        onFitWorkflow={onFitWorkflow}
        onZoomChange={(zoom) => {
          const next = Math.max(10, Math.min(400, Math.round(zoom * 100)));
          setZoomPercent((prev) => (prev === next ? prev : next));
        }}
        onJumpToNode={onJumpToNode}
        onOpenPalette={onOpenPalette}
        canUndo={canUndo}
        canRedo={canRedo}
        onUndo={onUndo}
        onRedo={onRedo}
        onDuplicate={onDuplicate}
        onCopy={onCopy}
        onPaste={onPaste}
        saveState={saveState}
        collapsedStages={collapsedStages}
        onToggleStage={onToggleStage}
        onReplaceGraph={onReplaceGraph}
        onImportWorkflow={onImportWorkflow}
        onMergeSubgraph={onMergeSubgraph}
        onCanvasDragOver={onCanvasDragOver}
        onCanvasDrop={onCanvasDrop}
        onCanvasViewportSaved={onCanvasViewportSaved}
        onConnectStart={onConnectStart}
        onConnectEnd={onConnectEnd}
        onNodesChange={onNodesChange}
        onDelete={onDelete}
        onConnect={onConnect}
        isValidConnection={isValidConnection}
        onNodeClick={onNodeClick}
        onEdgeClick={onEdgeClick}
        onPaneClick={onPaneClick}
        onPaneContextMenu={onPaneContextMenu}
        setContextQuery={setContextQuery}
        onContextMenuKeyDown={onContextMenuKeyDown}
        onContextMenuPick={onContextMenuPick}
        setConnectionPickerQuery={setConnectionPickerQuery}
        onConnectionPickerKeyDown={onConnectionPickerKeyDown}
        onConnectionPickerPick={onConnectionPickerPick}
      />

      {hubPanel}

      <footer className="studio-footer" aria-label="Studio status and canvas controls">
        <div className="studio-footer-left">
          <ProblemsPanel
            problems={problems}
            phase={validationPhase}
            open={problemsOpen}
            onToggle={onToggleProblems}
            onSelectTarget={onSelectProblem}
            onValidate={validateGraph}
            isValidating={isValidating}
          />
        </div>

        <div className="studio-footer-center">
          {canvasToolbarOpen && !showSetup && !showArrange ? (
            <WorkflowCanvasToolbar
              graph={graph}
              nodeTypeMap={nodeTypeMap}
              selectedNodeId={selectedNodeId}
              focusMode={focusMode}
              expandAllNodes={expandAllNodes}
              fullHeightNodes={fullHeightNodes}
              layoutMode={layoutMode}
              edgeVisibility={edgeVisibility}
              edgePathStyle={edgePathStyle}
              zoomPercent={zoomPercent}
              onZoomIn={onZoomIn}
              onZoomOut={onZoomOut}
              onZoomReset={onZoomReset}
              onToggleFocus={onToggleFocus}
              onToggleExpandAllNodes={onToggleExpandAllNodes}
              onToggleFullHeightNodes={onToggleFullHeightNodes}
              onEdgeVisibilityChange={onEdgeVisibilityChange}
              onEdgePathStyleChange={onEdgePathStyleChange}
              onAutoAlign={autoAlignGraph}
              onAlignWithMode={onAlignWithMode}
              onFit={onFitWorkflow}
              onJump={onJumpToNode}
              onOpenPalette={onOpenPalette}
              canUndo={canUndo}
              canRedo={canRedo}
              onUndo={onUndo}
              onRedo={onRedo}
              onDuplicate={onDuplicate}
              onCopy={onCopy}
              onPaste={onPaste}
              saveState={saveState}
              collapsedStages={collapsedStages}
              onToggleStage={onToggleStage}
            />
          ) : null}
        </div>

        <div className="studio-footer-right">
          <div className={`status-bar ${onExportRecovery ? "status-bar--recovery" : ""}`} onKeyDown={(event) => {
            if (event.key === "Escape" && statusLogOpen) {
              event.stopPropagation();
              setStatusLogOpen(false);
            }
          }}>
            <div className="status-bar-main" role="status" aria-live="polite">
              {latestStatus ? (
                <div className={`status-chip status-chip--${latestStatus.level}`}>
                  {visibleSource(latestStatus.source) ? <span className="status-chip-source">{visibleSource(latestStatus.source)}</span> : null}
                  {latestStatus.kind ? <span className="status-chip-kind">{latestStatus.kind}</span> : null}
                  <span className="status-chip-message" title={latestStatus.message}>{latestStatus.message}</span>
                  <time className="status-chip-time" dateTime={latestStatus.timestamp}>
                    {formatStatusTime(latestStatus.timestamp)}
                  </time>
                </div>
              ) : (
                <div className="status-bar-empty">No events yet.</div>
              )}
            </div>

            {onExportRecovery ? <button type="button" className="topbar-btn status-recovery-btn" onClick={onExportRecovery}>Export recovery data</button> : null}

            <button
              type="button"
              className="status-log-trigger"
              aria-label="Recent events"
              title={`Recent events · ${saveState}`}
              aria-expanded={statusLogOpen}
              aria-controls="status-log-popover"
              onClick={() => setStatusLogOpen((open) => !open)}
            >
              <span>{graph.nodes.length} nodes</span>
              <span className="status-meta-dot" aria-hidden="true">·</span>
              <span>{graph.edges.length} links</span>
              {saveState ? (
                <>
                  <span className="status-meta-dot status-save-dot" aria-hidden="true">·</span>
                  <span className="status-save">{saveState}</span>
                </>
              ) : null}
            </button>

            <div className="status-bar-meta" aria-hidden="true">
              {footerMetrics.map((item) => (
                <div key={item.label} className="status-meta-pill">
                  <span className="status-meta-label">{item.label}</span>
                  <span className="status-meta-value">{item.value}</span>
                </div>
              ))}
            </div>

            <div id="status-log-popover" className="status-log-popover" role="region" aria-label="Recent events" hidden={!statusLogOpen}>
              <div className="status-log-header">Recent events</div>
              <div className="status-log-list">
                {statusFeed.length ? (
                  statusFeed.map((entry) => (
                    <div key={entry.id} className={`status-chip status-chip--${entry.level}`}>
                    {visibleSource(entry.source) ? <span className="status-chip-source">{visibleSource(entry.source)}</span> : null}
                    {entry.kind ? <span className="status-chip-kind">{entry.kind}</span> : null}
                    <span className="status-chip-message" title={entry.message}>{entry.message}</span>
                    <time className="status-chip-time" dateTime={entry.timestamp}>
                      {formatStatusTime(entry.timestamp)}
                    </time>
                    </div>
                  ))
                ) : (
                  <div className="status-bar-empty">No events yet.</div>
                )}
              </div>
            </div>
          </div>
        </div>
      </footer>

      {errorToast ? (
        <div className="error-toast" role="alert" aria-live="assertive" aria-atomic="true">
          <div className="error-toast-icon" aria-hidden="true">!</div>
          <div className="error-toast-copy">
            <strong>{errorToast.kind === "preflight" ? "Workflow preflight failed" : errorToast.kind === "launch" ? "Workflow launch failed" : "Workflow error"}</strong>
            <p>{errorToast.message}</p>
          </div>
          <button type="button" className="error-toast-dismiss" onClick={dismissErrorToast} aria-label="Dismiss error"><CloseIcon /></button>
        </div>
      ) : null}

      {loadingMessage ? <StudioLoadingIndicator message={loadingMessage} /> : null}
      <StudioDropOverlay
        dragActive={fileDrop.dragActive}
        plainMedia={fileDrop.plainMedia}
        importNotice={fileDrop.importNotice}
        midiTargets={fileDrop.midiTargets}
        uploading={fileDrop.uploading}
        uploadError={fileDrop.uploadError}
        onCancel={fileDrop.handleCancel}
        onDismissNotice={fileDrop.dismissImportNotice}
        onJumpToNode={(nodeId) => {
          revealGraphView();
          onJumpToNode(nodeId);
        }}
        onAddAudioInput={fileDrop.handleAddAudioInput}
        onOpenInArrange={fileDrop.handleOpenInArrange}
        onAttachMidi={fileDrop.handleAttachMidi}
        onUploadWorkspace={fileDrop.handleUploadWorkspace}
      />
    </div>
  );
}

export function StudioLoadingIndicator({ message }: { message: string }) {
  return (
    <div className="studio-loading-indicator" role="status" aria-live="polite" aria-atomic="true">
      <span className="studio-loading-spinner" aria-hidden="true" />
      <span>{message}</span>
    </div>
  );
}
