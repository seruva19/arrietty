import { commandPaletteShortcut } from "./studio-model";
import { useEffect, useLayoutEffect, useRef, useState, type DragEvent } from "react";
import type { CatalogNodeType, GraphCatalog, GraphSpec, RunRecord } from "./studio-types";
import { runStatusLabel, type RunActivity } from "./studio-run-progress";
import type { EditorTab, SidebarGrouping, ThemeName } from "./studio-ui";
import {
  ChevronIcon,
  CloseIcon,
  HubIcon,
  NodeLibraryIcon,
  PlayIcon,
  PlusIcon,
  StopIcon,
  ToolbarIcon,
  ValidateIcon,
  WorkflowIcon,
} from "./studio-icons";
import { ArriettyBrandMark } from "./ArriettyBrandMark";
import { PreflightPopover } from "./PreflightPopover";
import { DawSyncPopover } from "./DawSyncPopover";
import { ThemeCycleButton } from "./ThemeCycleButton";
import {
  DEFAULT_GPU_PROFILES,
  GPU_PROFILE_ORDER,
  gpuProfileShortLabel,
  gpuProfileTooltip,
  type GpuProfileId,
  type GpuProfileResponse,
} from "./gpu-profiles";
import { VirtualNodeList } from "./VirtualNodeList";
import { STUDIO_TERMS } from "./studio-terms";
import { canAutoRunConditionalBranches } from "./studio-model";
import { isExampleDataset, runBranchSummary } from "./studio-preflight";
import { workflowTabStatus } from "./studio-workflow-state";
import { workflowPanelElementId, workflowTabElementId } from "./workflow-tab-ids";

const WORKFLOW_AND_TEMPLATE_HELP = `${STUDIO_TERMS.workflow} ${STUDIO_TERMS.template}`;
const ARRIETTY_GITHUB_DOCS_URL = "https://github.com/seruva19/arrietty#readme";

type StudioChromeProps = {
  graph: GraphSpec;
  nodeTypeMap?: ReadonlyMap<string, CatalogNodeType>;
  onReloadCustomNodes?: () => void | Promise<void>;
  tabs: EditorTab[];
  activeTabId: string | null;
  workflowTabSetId?: string;
  sidebarPinned: boolean;
  sidebarOpen: boolean;
  leftRailPinned?: boolean;
  canvasToolbarOpen: boolean;
  rightPanelVisible: boolean;
  sidebarQuery: string;
  sidebarGroups: Map<string, GraphCatalog["node_types"][number][]>;
  sidebarGroupColors: Record<string, string>;
  collapsedCats: Set<string>;
  sidebarGrouping: SidebarGrouping;
  theme: ThemeName;
  gpuProfile?: GpuProfileId;
  gpuProfileInfo?: GpuProfileResponse | null;
  onGpuProfileChange?: (profile: GpuProfileId) => void;
  selectedRun: RunRecord | null;
  statusMessage: string;
  runStatus: string;
  runProgress: string;
  progressNum: number;
  isLaunching: boolean;
  isValidating?: boolean;
  runActivity: RunActivity;
  hasSetupView?: boolean;
  showSetup?: boolean;
  onShowSetupChange?: (show: boolean) => void;
  showArrange?: boolean;
  onShowArrangeChange?: (show: boolean) => void;
  problemsCount?: number;
  problemsOpen?: boolean;
  onToggleProblems?: () => void;
  onOpenPalette?: () => void;
  hubOpen?: boolean;
  onOpenModelHub?: () => void;
  onCloseModelHub?: () => void;
  onOpenRuns?: () => void;
  onOpenWorkflow?: () => void;
  setLeftRailPinned?: (value: boolean | ((current: boolean) => boolean)) => void;
  setSidebarPinned: (value: boolean | ((current: boolean) => boolean)) => void;
  setSidebarOpen: (value: boolean | ((current: boolean) => boolean)) => void;
  setCanvasToolbarOpen: (value: boolean | ((current: boolean) => boolean)) => void;
  onToggleRightPanel: () => void;
  setSidebarQuery: (value: string) => void;
  toggleCategory: (category: string) => void;
  collapseAllGroups: () => void;
  expandAllGroups: () => void;
  setSidebarGrouping: (value: SidebarGrouping) => void;
  onThemeChange: (theme: ThemeName) => void;
  validateGraph?: () => void;
  runOutputs?: GraphSpec["nodes"];
  runOutputId?: string;
  onRunOutputChange?: (id: string) => void;
  launchGraph: (sinkId?: string) => void;
  stopRun: () => void;
  createTab: () => void;
  setActiveTabId: (tabId: string) => void;
  closeTab: (tabId: string) => void;
  lastClosedTab?: EditorTab;
  restoreClosedTab?: () => void;
  savedWorkflows?: GraphCatalog["saved_workflows"];
  onOpenSavedWorkflow?: (slug: string) => void | Promise<void>;
  onSidebarNodeAdd: (nodeType: GraphCatalog["node_types"][number]) => void;
  onSidebarNodeDragStart: (event: DragEvent, nodeType: GraphCatalog["node_types"][number]) => void;
  onSidebarNodeDragEnd: () => void;
  onActiveNodeClick: () => void;
};

function TransportWave({ active }: { active: boolean }) {
  return (
    <div className={`transport-wave ${active ? "transport-wave--live" : ""}`} aria-hidden="true">
      <span className="transport-wave-bar transport-wave-bar--1" />
      <span className="transport-wave-bar transport-wave-bar--2" />
      <span className="transport-wave-bar transport-wave-bar--3" />
      <span className="transport-wave-bar transport-wave-bar--4" />
      <span className="transport-wave-bar transport-wave-bar--5" />
      <span className="transport-wave-bar transport-wave-bar--6" />
    </div>
  );
}

export function StudioChrome({
  graph,
  nodeTypeMap,
  onReloadCustomNodes,
  tabs,
  activeTabId,
  workflowTabSetId = "workflow",
  sidebarPinned,
  sidebarOpen,
  leftRailPinned = false,
  canvasToolbarOpen,
  rightPanelVisible,
  sidebarQuery,
  sidebarGroups,
  sidebarGroupColors,
  collapsedCats,
  sidebarGrouping,
  theme,
  gpuProfile = "auto",
  gpuProfileInfo = null,
  onGpuProfileChange,
  selectedRun,
  runStatus,
  runProgress,
  progressNum,
  isLaunching,
  isValidating = false,
  runActivity,
  hasSetupView = false,
  showSetup = false,
  onShowSetupChange,
  showArrange = false,
  onShowArrangeChange,
  onOpenPalette,
  hubOpen = false,
  onOpenModelHub,
  onCloseModelHub,
  savedWorkflows = [],
  onOpenSavedWorkflow,
  setSidebarPinned,
  setSidebarOpen,
  setCanvasToolbarOpen,
  onToggleRightPanel,
  setSidebarQuery,
  toggleCategory,
  collapseAllGroups,
  expandAllGroups,
  setSidebarGrouping,
  onThemeChange,
  validateGraph,
  runOutputs = [],
  runOutputId,
  onRunOutputChange,
  launchGraph,
  stopRun,
  createTab,
  setActiveTabId,
  closeTab,
  lastClosedTab,
  restoreClosedTab,
  onSidebarNodeAdd,
  onSidebarNodeDragStart,
  onSidebarNodeDragEnd,
  onActiveNodeClick,
}: StudioChromeProps) {
  const pendingTabFocus = useRef<{ closedId: string; targetId: string } | null>(null);
  const tabTrackRef = useRef<HTMLDivElement | null>(null);
  const selectedTabId = tabs.some((tab) => tab.id === activeTabId) ? activeTabId : tabs[0]?.id;
  useLayoutEffect(() => {
    const pending = pendingTabFocus.current;
    if (!pending || tabs.some((tab) => tab.id === pending.closedId)) return;
    pendingTabFocus.current = null;
    const targetId = tabs.some((tab) => tab.id === pending.targetId) ? pending.targetId : selectedTabId;
    if (targetId) document.getElementById(workflowTabElementId(workflowTabSetId, targetId))?.focus();
  }, [selectedTabId, tabs, workflowTabSetId]);

  useEffect(() => {
    const track = tabTrackRef.current;
    if (!selectedTabId || !track) return;
    const activeButton = document.getElementById(workflowTabElementId(workflowTabSetId, selectedTabId));
    const activeTab = activeButton?.closest<HTMLElement>(".workflow-tab") ?? activeButton;
    if (!activeTab) return;
    const revealActiveTab = () => {
      activeTab.scrollIntoView?.({ inline: "nearest", block: "nearest" });
    };
    revealActiveTab();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(revealActiveTab);
    observer.observe(track);
    observer.observe(activeTab);
    return () => observer.disconnect();
  }, [selectedTabId, tabs.length, workflowTabSetId]);

  const closeWorkflowTab = (tabId: string, viaDelete = false) => {
    if (tabs.length <= 1) return;
    const index = tabs.findIndex((tab) => tab.id === tabId);
    if (index < 0) return;
    const remaining = tabs.filter((tab) => tab.id !== tabId);
    const nextId = viaDelete
      ? remaining[Math.min(index, remaining.length - 1)].id
      : tabId === selectedTabId ? remaining[Math.max(0, index - 1)].id : selectedTabId!;
    pendingTabFocus.current = { closedId: tabId, targetId: nextId };
    closeTab(tabId);
    if (viaDelete) setActiveTabId(nextId);
  };

  const allowAutoConditionalBranches = canAutoRunConditionalBranches(graph, runOutputs, nodeTypeMap);
  const needsOutput = runOutputs.length > 1 && !runOutputId && !allowAutoConditionalBranches;
  const outputNode = runOutputs.find((node) => node.id === runOutputId);
  const summary = outputNode && runBranchSummary(graph, outputNode.id, runOutputs.map(({ id }) => id),
    nodeTypeMap?.get(outputNode.type)?.role === "training_sink");
  const sidebarVisible = sidebarOpen || sidebarPinned;
  const nodeCountLabel = `${graph.nodes.length} node${graph.nodes.length === 1 ? "" : "s"} in workflow`;
  const [preview, setPreview] = useState<{ type: string; query: string; grouping: SidebarGrouping } | null>(null);
  const candidates = [...sidebarGroups].flatMap(([category, nodes]) => collapsedCats.has(category) ? [] : nodes);
  const selectedCatalogNode = (preview?.query === sidebarQuery && preview.grouping === sidebarGrouping
    ? candidates.find(node => node.type === preview.type) : null) ?? (preview || sidebarQuery.trim() ? candidates[0] : null);
  const runWorkflow = (isLaunching ? tabs.find((tab) => tab.id === activeTabId)?.graph.name
    : selectedRun?.workflow_name || selectedRun?.project_name) || "Workflow";
  const runStage = runStatusLabel(isLaunching ? "starting" : selectedRun?.status || "idle", runActivity.stageLabel);
  const isRunActive = isLaunching || runStatus === "running" || selectedRun?.status === "running" || selectedRun?.status === "queued";
  const dependencySetup = selectedRun?.stage === "environment"
    && ["queued", "running"].includes(selectedRun.status);
  const runFeedback = selectedRun?.error && !isLaunching
    ? `${runWorkflow}: ${selectedRun.error}`
    : `${runWorkflow} \u00b7 ${runStage}`;

  const toggleNodesDrawer = () => {
    if (sidebarVisible) {
      setSidebarPinned(false);
      setSidebarOpen(false);
    } else {
      setSidebarOpen(true);
    }
  };

  const [leftPanelTab, setLeftPanelTab] = useState<"nodes" | "workflows">("nodes");
  const [workflowPanelQuery, setWorkflowPanelQuery] = useState("");
  const [tabSwitcherOpen, setTabSwitcherOpen] = useState(false);
  const [tabSwitcherQuery, setTabSwitcherQuery] = useState("");
  const tabSwitcherRef = useRef<HTMLDivElement | null>(null);
  const tabSwitcherInputRef = useRef<HTMLInputElement | null>(null);
  const utilsDetailsRef = useRef<HTMLDetailsElement | null>(null);

  useEffect(() => {
    const handlePointerDown = (event: PointerEvent) => {
      const details = utilsDetailsRef.current;
      if (details?.open && !details.contains(event.target as Node)) {
        details.removeAttribute("open");
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      const details = utilsDetailsRef.current;
      if (event.key === "Escape" && details?.open) {
        event.preventDefault();
        details.removeAttribute("open");
        details.querySelector("summary")?.focus();
      }
    };
    window.addEventListener("pointerdown", handlePointerDown);
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      window.removeEventListener("pointerdown", handlePointerDown);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, []);

  useEffect(() => {
    if (!tabSwitcherOpen) return;
    const handlePointerDown = (event: PointerEvent) => {
      if (tabSwitcherRef.current && !tabSwitcherRef.current.contains(event.target as Node)) {
        setTabSwitcherOpen(false);
      }
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setTabSwitcherOpen(false);
    };
    window.addEventListener("pointerdown", handlePointerDown);
    window.addEventListener("keydown", handleKeyDown);
    window.setTimeout(() => tabSwitcherInputRef.current?.focus(), 0);
    return () => {
      window.removeEventListener("pointerdown", handlePointerDown);
      window.removeEventListener("keydown", handleKeyDown);
    };
  }, [tabSwitcherOpen]);

  const toggleLeftPanel = (targetTab: "nodes" | "workflows") => {
    if (hubOpen) {
      onCloseModelHub?.();
      setLeftPanelTab(targetTab);
      setSidebarOpen(true);
      return;
    }
    if (leftPanelTab === targetTab) {
      toggleNodesDrawer();
    } else {
      setLeftPanelTab(targetTab);
      setSidebarOpen(true);
    }
  };

  const closeOtherTabs = (keepTabId: string | null) => {
    if (!keepTabId) return;
    tabs.forEach((tab) => {
      if (tab.id !== keepTabId) closeTab(tab.id);
    });
  };

  const normalizedWorkflowQuery = workflowPanelQuery.trim().toLowerCase();
  const filteredPanelTabs = normalizedWorkflowQuery
    ? tabs.filter((tab) => (tab.graph.name || "Workflow").toLowerCase().includes(normalizedWorkflowQuery))
    : tabs;
  const filteredSavedWorkflows = normalizedWorkflowQuery
    ? savedWorkflows.filter((item) =>
        `${item.name} ${item.slug}`.toLowerCase().includes(normalizedWorkflowQuery),
      )
    : savedWorkflows;

  const normalizedSwitcherQuery = tabSwitcherQuery.trim().toLowerCase();
  const filteredSwitcherTabs = normalizedSwitcherQuery
    ? tabs.filter((tab) => (tab.graph.name || "Workflow").toLowerCase().includes(normalizedSwitcherQuery))
    : tabs;

  return (
    <>
      <aside className={`sidebar ${leftRailPinned ? "sidebar--rail-pinned" : ""} ${sidebarVisible ? "sidebar--open" : ""}`} aria-label="Node library">
        <div
          className="sidebar-rail"
          aria-label="Studio rail"
        >
          <button
            type="button"
            className={`rail-labeled-btn ${hubOpen ? "active" : ""}`}
            title={hubOpen ? "Close Model Hub" : "Open Model Hub"}
            aria-label={hubOpen ? "Close Model Hub" : "Open Model Hub"}
            aria-expanded={hubOpen}
            onClick={() => onOpenModelHub ? onOpenModelHub() : onToggleRightPanel()}
          >
            <HubIcon />
            <span>Hub</span>
          </button>
          <button
            type="button"
            className={`rail-labeled-btn ${!hubOpen && sidebarVisible && leftPanelTab === "nodes" ? "active" : ""}`}
            title={!hubOpen && sidebarVisible && leftPanelTab === "nodes" ? "Close node library" : "Open node library"}
            aria-label={!hubOpen && sidebarVisible && leftPanelTab === "nodes" ? "Close node library" : "Open node library"}
            aria-controls="node-library-panel"
            aria-expanded={!hubOpen && sidebarVisible && leftPanelTab === "nodes"}
            onClick={() => toggleLeftPanel("nodes")}
          >
            <NodeLibraryIcon />
            <span>Nodes</span>
          </button>
          <button
            type="button"
            className={`rail-labeled-btn ${!hubOpen && sidebarVisible && leftPanelTab === "workflows" ? "active" : ""}`}
            title={!hubOpen && sidebarVisible && leftPanelTab === "workflows" ? "Close workflows panel" : "Open workflows panel"}
            aria-label={!hubOpen && sidebarVisible && leftPanelTab === "workflows" ? "Close workflows panel" : "Open workflows panel"}
            aria-controls="node-library-panel"
            aria-expanded={!hubOpen && sidebarVisible && leftPanelTab === "workflows"}
            onClick={() => toggleLeftPanel("workflows")}
          >
            <WorkflowIcon />
            <span>Flows</span>
          </button>
          <div className="rail-spacer" />
          <div className="rail-count" title={nodeCountLabel} aria-label={nodeCountLabel}>{graph.nodes.length} {graph.nodes.length === 1 ? "node" : "nodes"}</div>
        </div>
        <div
          id="node-library-panel"
          className="sidebar-panel"
          aria-hidden={!sidebarVisible}
          inert={!sidebarVisible ? true : undefined}
        >
          {leftPanelTab === "workflows" ? (
            <div className="sidebar-workflows-view">
              <div className="sidebar-panel-header">
                <span className="sidebar-panel-title">Workflows</span>
                <div className="sidebar-panel-actions">
                  <button
                    type="button"
                    className="sidebar-panel-action-btn"
                    onClick={createTab}
                    title="New workflow tab"
                    aria-label="New workflow tab"
                  >
                    + New
                  </button>
                  <button
                    type="button"
                    className="sidebar-panel-close"
                    onClick={() => { setSidebarPinned(false); setSidebarOpen(false); }}
                    title="Close panel"
                    aria-label="Close panel"
                  >
                    <CloseIcon />
                  </button>
                </div>
              </div>
              <div className="sidebar-search">
                <input
                  type="search"
                  className="sidebar-search-input"
                  value={workflowPanelQuery}
                  onChange={(event) => setWorkflowPanelQuery(event.target.value)}
                  placeholder="Search open & saved workflows..."
                  aria-label="Search workflows"
                />
              </div>
              <div className="sidebar-workflows-scroll">
                <div className="sidebar-workflows-section">
                  <div className="sidebar-workflows-section-head">
                    <span>Open tabs ({filteredPanelTabs.length})</span>
                    {tabs.length > 1 ? (
                      <button
                        type="button"
                        className="sidebar-workflows-link"
                        onClick={() => closeOtherTabs(selectedTabId)}
                      >
                        Close others
                      </button>
                    ) : null}
                  </div>
                  {filteredPanelTabs.length ? (
                    <div className="sidebar-workflows-list">
                      {filteredPanelTabs.map((tab) => {
                        const tabName = tab.graph.name || "Workflow";
                        const tabStatus = workflowTabStatus(tab);
                        const isActive = tab.id === selectedTabId;
                        return (
                          <div
                            key={tab.id}
                            className={`sidebar-workflow-row ${isActive ? "active" : ""}`}
                            data-workflow-state={tabStatus.kind}
                          >
                            <button
                              type="button"
                              className="sidebar-workflow-row-main"
                              onClick={() => setActiveTabId(tab.id)}
                              title={`${tabName} — ${tabStatus.description}`}
                            >
                              <span className="workflow-tab-dot" aria-hidden="true" />
                              <span className="sidebar-workflow-row-name">{tabName}</span>
                              <span className={`workflow-tab-state workflow-tab-state--${tabStatus.kind}`}>{tabStatus.label}</span>
                            </button>
                            {tabs.length > 1 ? (
                              <button
                                type="button"
                                className="sidebar-workflow-row-close"
                                onClick={() => closeTab(tab.id)}
                                aria-label={`Close ${tabName}`}
                                title={`Close ${tabName}`}
                              >
                                <CloseIcon />
                              </button>
                            ) : null}
                          </div>
                        );
                      })}
                    </div>
                  ) : (
                    <div className="sidebar-workflows-empty">No matching open tabs</div>
                  )}
                </div>
                {onOpenSavedWorkflow ? (
                  <div className="sidebar-workflows-section">
                    <div className="sidebar-workflows-section-head">
                      <span>Saved workflows ({filteredSavedWorkflows.length})</span>
                    </div>
                    {filteredSavedWorkflows.length ? (
                      <div className="sidebar-workflows-list">
                        {filteredSavedWorkflows.map((saved) => (
                          <div key={saved.slug} className="sidebar-workflow-row">
                            <button
                              type="button"
                              className="sidebar-workflow-row-main"
                              onClick={() => void onOpenSavedWorkflow(saved.slug)}
                              title={saved.slug}
                            >
                              <span className="sidebar-workflow-row-name">{saved.name}</span>
                              <span className="sidebar-workflow-row-meta">{saved.slug}</span>
                            </button>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <div className="sidebar-workflows-empty">
                        {savedWorkflows.length ? "No matching saved workflows" : "No saved workflows yet"}
                      </div>
                    )}
                  </div>
                ) : null}
              </div>
              <div className="sidebar-footer">
                <span>{tabs.length} open</span>
                <span>{savedWorkflows.length} saved</span>
              </div>
            </div>
          ) : (
            <>
              <div className="sidebar-panel-header">
                <span className="sidebar-panel-title">Nodes</span>
            <div className="sidebar-panel-actions">
              {onReloadCustomNodes ? (
                <button
                  type="button"
                  className="sidebar-toolbar-btn custom-nodes-reload-btn"
                  title="Scan and reload workspace custom nodes without restarting Studio"
                  onClick={() => void onReloadCustomNodes()}
                >
                  Reload Custom Nodes
                </button>
              ) : null}
              <button type="button" className={sidebarPinned ? "drawer-pin-btn active" : "drawer-pin-btn"} aria-pressed={sidebarPinned} aria-label="Pin Nodes"
                title={sidebarPinned ? "Unpin Nodes" : "Keep Nodes open after adding a node"}
                onClick={() => { setSidebarOpen(true); setSidebarPinned(!sidebarPinned); }}>Pin</button>
              <button
                type="button"
                className="drawer-close drawer-close--left"
                onClick={() => { setSidebarPinned(false); setSidebarOpen(false); }}
                title="Collapse node library"
                aria-label="Close node library"
              ><CloseIcon /></button>
            </div>
          </div>
          <div className="sidebar-search">
            <input
              value={sidebarQuery}
              onChange={(event) => setSidebarQuery(event.target.value)}
              placeholder="Search nodes..."
              type="search"
              aria-label="Search node library"
            />
            <div className="sidebar-toolbar">
              <div className="sidebar-toolbar-row sidebar-toolbar-row--segmented">
                <button
                  type="button"
                  className={`sidebar-toolbar-btn ${sidebarGrouping === "type" ? "active" : ""}`}
                  onClick={() => setSidebarGrouping("type")}
                  aria-pressed={sidebarGrouping === "type"}
                >
                  By Type
                </button>
                <button
                  type="button"
                  className={`sidebar-toolbar-btn ${sidebarGrouping === "model" ? "active" : ""}`}
                  onClick={() => setSidebarGrouping("model")}
                  aria-pressed={sidebarGrouping === "model"}
                >
                  By Model
                </button>
              </div>
              <div className="sidebar-toolbar-row">
                <button type="button" className="sidebar-toolbar-btn" onClick={collapseAllGroups}>
                  Collapse All
                </button>
                <button type="button" className="sidebar-toolbar-btn" onClick={expandAllGroups}>
                  Expand All
                </button>
              </div>
            </div>
          </div>

          <VirtualNodeList
            groups={sidebarGroups}
            groupColors={sidebarGroupColors}
            collapsed={collapsedCats}
            query={sidebarQuery}
            grouping={sidebarGrouping}
            visible={sidebarVisible}
            selected={selectedCatalogNode}
            onToggleCategory={toggleCategory}
            onSelectNode={node => setPreview({ type: node.type, query: sidebarQuery, grouping: sidebarGrouping })}
            onAddNode={onSidebarNodeAdd}
            onDragStart={onSidebarNodeDragStart}
            onDragEnd={onSidebarNodeDragEnd}
          />

          {selectedCatalogNode ? (
            <section className="sidebar-node-preview" aria-label={`${selectedCatalogNode.title} preview`}>
              <div className="sidebar-node-preview-heading">
                <div>
                  <div className="sidebar-node-preview-title">{selectedCatalogNode.title}</div>
                  <div className="sidebar-node-meta">
                    {selectedCatalogNode.backend
                      ? String(selectedCatalogNode.backend).replace("shao", "Shao")
                      : selectedCatalogNode.category}
                  </div>
                </div>
                <button
                  type="button"
                  className="sidebar-node-add"
                  onClick={() => onSidebarNodeAdd(selectedCatalogNode)}
                  aria-label={`Add ${selectedCatalogNode.title} to canvas`}
                >
                  <PlusIcon />
                  Add
                </button>
              </div>
              <p>{selectedCatalogNode.description || "No description is available for this node type."}</p>
            </section>
          ) : null}

          <div className="sidebar-footer">
            <span>{graph.nodes.length} nodes</span>
            <span>{graph.edges.length} links</span>
          </div>
            </>
          )}
        </div>
      </aside>

      <header className="topbar" aria-label="Studio workspace header">
        {/* Island 1: Brand + Adaptive Workflow Tabs + Inline Setup|Graph Switch */}
        <div className="topbar-island topbar-island--brand topbar-left">
          <ArriettyBrandMark
            compact
            subtitle=""
            href={ARRIETTY_GITHUB_DOCS_URL}
            title="Arrietty — Documentation on GitHub"
          />

          <div className="topbar-divider" aria-hidden="true" />

          <div className="tabbar">
            <div
              ref={tabTrackRef}
              className="tabbar-track"
              onWheel={(event) => {
                const track = tabTrackRef.current;
                if (!track || track.scrollWidth <= track.clientWidth) return;
                if (Math.abs(event.deltaY) > Math.abs(event.deltaX)) {
                  track.scrollLeft += event.deltaY;
                }
              }}
            >
              <div
                className="workflow-tablist"
                role={tabs.length ? "tablist" : undefined}
                aria-label={tabs.length ? "Workflows" : undefined}
                style={{ gridColumn: `1 / span ${Math.max(1, tabs.length)}` }}
              >
              {tabs.map((tab, index) => {
                const tabName = tab.graph.name || "Workflow";
                const tabStatus = workflowTabStatus(tab);
                return (
                  <div
                    key={tab.id}
                    className={`workflow-tab ${tabs.length > 1 ? "workflow-tab--closable" : ""} ${tab.id === selectedTabId ? "active" : ""}`}
                    data-workflow-state={tabStatus.kind}
                    role="presentation"
                    style={{ gridColumn: index + 1 }}
                  >
                    <button
                      type="button"
                      className="workflow-tab-main"
                      role="tab"
                      id={workflowTabElementId(workflowTabSetId, tab.id)}
                      aria-controls={workflowPanelElementId(workflowTabSetId, tab.id)}
                      aria-selected={tab.id === selectedTabId}
                      tabIndex={tab.id === selectedTabId ? 0 : -1}
                      onClick={() => setActiveTabId(tab.id)}
                      onKeyDown={(event) => {
                        const index = tabs.findIndex((item) => item.id === tab.id);
                        if (event.key === "Delete" && tabs.length > 1) {
                          event.preventDefault();
                          event.stopPropagation();
                          closeWorkflowTab(tab.id, true);
                          return;
                        }
                        const destinations: Record<string, number> = {
                          ArrowLeft: (index + tabs.length - 1) % tabs.length,
                          ArrowRight: (index + 1) % tabs.length,
                          Home: 0,
                          End: tabs.length - 1,
                        };
                        const destination = destinations[event.key];
                        if (typeof destination !== "number") return;
                        event.preventDefault();
                        setActiveTabId(tabs[destination].id);
                        event.currentTarget.closest(".tabbar-track")
                          ?.querySelectorAll<HTMLButtonElement>(".workflow-tab-main")[destination]?.focus();
                      }}
                      aria-keyshortcuts={tabs.length > 1 ? "ArrowLeft ArrowRight Home End Delete" : "ArrowLeft ArrowRight Home End"}
                      aria-label={`${tabName} — ${tabStatus.accessibleLabel}`}
                      title={`${tabName} — ${tabStatus.description}`}
                      aria-description={`${tabStatus.description} ${WORKFLOW_AND_TEMPLATE_HELP}`}
                    >
                      <span className="workflow-tab-dot" aria-hidden="true" />
                      <span className="workflow-tab-label">{tabName}</span>
                      <span className={`workflow-tab-state workflow-tab-state--${tabStatus.kind}`} aria-hidden="true">{tabStatus.label}</span>
                    </button>
                  </div>
                );
              })}
              </div>
              {tabs.length > 1 ? tabs.map((tab, index) => (
                <button
                  key={tab.id}
                  type="button"
                  className="workflow-tab-close"
                  style={{ gridColumn: index + 1 }}
                  onClick={() => closeWorkflowTab(tab.id)}
                  aria-label={`Close ${tab.graph.name || "workflow"}`}
                >
                  <CloseIcon />
                </button>
              )) : null}
            </div>
            <button
              type="button"
              className="workflow-tab-add"
              onClick={createTab}
              aria-label="New workflow tab"
              title={`New workflow tab. ${WORKFLOW_AND_TEMPLATE_HELP}`}
              aria-description={WORKFLOW_AND_TEMPLATE_HELP}
            >
              <PlusIcon />
            </button>
            <div className="workflow-tab-switcher-wrap" ref={tabSwitcherRef}>
              <button
                type="button"
                className={`workflow-tab-switcher ${tabSwitcherOpen ? "active" : ""}`}
                onClick={() => {
                  setTabSwitcherQuery("");
                  setTabSwitcherOpen((open) => !open);
                }}
                aria-label="All open workflows"
                aria-expanded={tabSwitcherOpen}
                aria-haspopup="dialog"
                title={`Search & switch open workflows (${tabs.length})`}
              >
                <span className="workflow-tab-switcher-count">{tabs.length}</span>
                <ChevronIcon className="workflow-tab-switcher-chevron" />
              </button>
              {tabSwitcherOpen ? (
                <div className="workflow-tab-popover" role="dialog" aria-label="Open workflows">
                  <div className="workflow-tab-popover-header">
                    <input
                      ref={tabSwitcherInputRef}
                      type="search"
                      className="workflow-tab-popover-search"
                      value={tabSwitcherQuery}
                      onChange={(event) => setTabSwitcherQuery(event.target.value)}
                      placeholder="Search open workflows..."
                      aria-label="Search open workflows"
                    />
                  </div>
                  <div className="workflow-tab-popover-list">
                    {filteredSwitcherTabs.length ? (
                      filteredSwitcherTabs.map((tab) => {
                        const tabName = tab.graph.name || "Workflow";
                        const tabStatus = workflowTabStatus(tab);
                        const isActive = tab.id === selectedTabId;
                        return (
                          <div
                            key={tab.id}
                            className={`workflow-tab-popover-item ${isActive ? "active" : ""}`}
                            data-workflow-state={tabStatus.kind}
                          >
                            <button
                              type="button"
                              className="workflow-tab-popover-main"
                              onClick={() => {
                                setActiveTabId(tab.id);
                                setTabSwitcherOpen(false);
                              }}
                              title={`${tabName} — ${tabStatus.description}`}
                            >
                              <span className="workflow-tab-dot" aria-hidden="true" />
                              <span className="workflow-tab-popover-name">{tabName}</span>
                              <span className={`workflow-tab-state workflow-tab-state--${tabStatus.kind}`}>{tabStatus.label}</span>
                            </button>
                            {tabs.length > 1 ? (
                              <button
                                type="button"
                                className="workflow-tab-popover-close"
                                onClick={() => closeTab(tab.id)}
                                aria-label={`Close ${tabName}`}
                                title={`Close ${tabName}`}
                              >
                                <CloseIcon />
                              </button>
                            ) : null}
                          </div>
                        );
                      })
                    ) : (
                      <div className="workflow-tab-popover-empty">No matching open workflows</div>
                    )}
                  </div>
                  <div className="workflow-tab-popover-footer">
                    <button
                      type="button"
                      className="workflow-tab-popover-action"
                      onClick={() => {
                        createTab();
                        setTabSwitcherOpen(false);
                      }}
                    >
                      + New workflow
                    </button>
                    {tabs.length > 1 ? (
                      <button
                        type="button"
                        className="workflow-tab-popover-action"
                        onClick={() => {
                          closeOtherTabs(selectedTabId);
                          setTabSwitcherOpen(false);
                        }}
                      >
                        Close others
                      </button>
                    ) : null}
                  </div>
                </div>
              ) : null}
            </div>
            {lastClosedTab && restoreClosedTab ? (
              <button
                type="button"
                className="workflow-tab-restore"
                onClick={restoreClosedTab}
                aria-label="Restore closed workflow"
                title={`Restore ${lastClosedTab.graph.name || "workflow"}`}
              >
                Restore closed
              </button>
            ) : null}
          </div>
        </div>

        {/* Center Zone: Setup | Graph | Arrange Switch */}
        <div className="topbar-center">
          {(hasSetupView && onShowSetupChange) || onShowArrangeChange ? (
            <div className="topbar-view-pill" role="group" aria-label="Workflow view">
              {hasSetupView && onShowSetupChange ? (
                <button
                  type="button"
                  className={`topbar-view-pill-btn ${showSetup && !showArrange ? "active" : ""}`}
                  aria-pressed={showSetup && !showArrange}
                  onClick={() => {
                    onShowArrangeChange?.(false);
                    onShowSetupChange(true);
                  }}
                >
                  Setup
                </button>
              ) : null}
              <button
                type="button"
                className={`topbar-view-pill-btn ${!showSetup && !showArrange ? "active" : ""}`}
                aria-pressed={!showSetup && !showArrange}
                onClick={() => {
                  onShowArrangeChange?.(false);
                  onShowSetupChange?.(false);
                }}
              >
                Graph
              </button>
              {onShowArrangeChange ? (
                <button
                  type="button"
                  className={`topbar-view-pill-btn ${showArrange ? "active" : ""}`}
                  aria-pressed={showArrange}
                  onClick={() => onShowArrangeChange(true)}
                >
                  Arrange
                </button>
              ) : null}
            </div>
          ) : null}
        </div>

        {/* Right Zone: Transport + Compact Telemetry + Theme + Utilities */}
        <div className="topbar-right">
          <div className="topbar-actions">
            <PreflightPopover
              graph={graph}
              nodeTypeMap={nodeTypeMap}
              vramGb={
                gpuProfile !== "auto"
                  ? (gpuProfileInfo?.profiles?.[gpuProfile] ?? DEFAULT_GPU_PROFILES[gpuProfile]).vram_gb
                  : (gpuProfileInfo?.vram_gb ?? null)
              }
            />
            <DawSyncPopover />
            <button
              type="button"
              className="topbar-btn topbar-btn--validate"
              disabled={isValidating || !validateGraph || needsOutput}
              aria-busy={isValidating}
              title={STUDIO_TERMS.validate}
              aria-description={STUDIO_TERMS.validate}
              onClick={validateGraph}
            >
              <ValidateIcon />
              <span className="topbar-btn-label">{isValidating ? "Validating…" : "Validate"}</span>
            </button>
            {runOutputs.length > 1 ? (
              <select
                className="topbar-run-output"
                aria-label="Run output"
                value={runOutputId ?? ""}
                disabled={isLaunching}
                onChange={(event) => onRunOutputChange?.(event.target.value)}
              >
                <option value="" disabled={!allowAutoConditionalBranches}>
                  {allowAutoConditionalBranches ? "All Switch branches (auto)" : "Choose output"}
                </option>
                {runOutputs.map((node) => (
                  <option key={node.id} value={node.id}>
                    {nodeTypeMap?.get(node.type)?.title ?? node.type} ({node.id})
                  </option>
                ))}
              </select>
            ) : null}
            <button
              type="button"
              className="topbar-btn topbar-btn--run"
              disabled={isLaunching || needsOutput}
              aria-busy={isLaunching}
              title={STUDIO_TERMS.run}
              aria-description={STUDIO_TERMS.run}
              onClick={() => launchGraph(runOutputId)}
            >
              <PlayIcon />
              {isLaunching ? "Starting…" : "Run"}
            </button>
            <button
              type="button"
              className="topbar-btn topbar-btn--stop"
              disabled={!selectedRun || !["queued", "running"].includes(selectedRun.status)}
              onClick={stopRun}
              title="Stop active run"
            >
              <StopIcon />
              <span className="topbar-btn-label">Stop</span>
            </button>
          </div>

          <div className="topbar-status">
            <span
              className={`topbar-dot ${
                isRunActive ? "running" : selectedRun?.status === "completed" ? "completed" : ""
              }`}
              aria-hidden="true"
            />
            {isRunActive ? <TransportWave active={isRunActive} /> : null}
            {dependencySetup || isLaunching || (isRunActive && runProgress === "—") ? (
              <progress aria-label={dependencySetup ? "Preparing dependencies" : "Run progress"} />
            ) : isRunActive || progressNum > 0 ? (
              <div className="run-bar">
                <div
                  className="run-bar-track"
                  role="progressbar"
                  aria-label="Run progress"
                  aria-valuemin={0}
                  aria-valuemax={100}
                  aria-valuenow={progressNum}
                >
                  <div className="run-bar-fill" style={{ width: `${progressNum}%` }} />
                </div>
                <span className="run-bar-text">{runProgress}</span>
              </div>
            ) : null}
            {isLaunching || selectedRun ? (
              <div
                className="topbar-status-label topbar-run-feedback"
                role="status"
                title={runFeedback}
                data-failed={selectedRun?.status === "failed" && !isLaunching}
              >
                {selectedRun?.error && !isLaunching ? (
                  <button
                    type="button"
                    className="topbar-run-error"
                    onClick={onActiveNodeClick}
                    title={runFeedback}
                    aria-label={`Inspect run error: ${runFeedback}`}
                  >
                    {runFeedback}
                  </button>
                ) : runFeedback}
              </div>
            ) : runActivity.activeNodeTitle ? (
              <button
                type="button"
                className="topbar-active-node"
                title={`Active: ${runActivity.activeNodeTitle}`}
                onClick={onActiveNodeClick}
              >
                Active: {runActivity.activeNodeTitle}
              </button>
            ) : null}
          </div>

          {summary && outputNode ? (
            <dl className="topbar-run-details" id="studio-run-details" popover="auto">
              <dt>Workflow</dt><dd>{graph.name}</dd>
              <dt>Run output</dt><dd>{nodeTypeMap?.get(outputNode.type)?.title ?? outputNode.type} ({outputNode.id})</dd>
              <dt>Model variant</dt><dd>{summary.variants.join(", ") || "Backend default"}</dd>
              <dt>Dataset</dt><dd>{summary.datasets.map((path) => isExampleDataset(path) ? `Example · ${path}` : path).join(", ") || "No dataset source connected"}</dd>
              <dt>Output folder</dt><dd>{summary.outputs.join(", ") || "Backend default"}</dd>
            </dl>
          ) : null}

          <div className="topbar-utility-group">
            <button
              type="button"
              className="topbar-btn topbar-mobile-toggle"
              onClick={toggleNodesDrawer}
              aria-controls="node-library-panel"
              aria-expanded={sidebarVisible}
            >
              {sidebarVisible ? "Close nodes" : "Nodes"}
            </button>
            <button
              type="button"
              className="topbar-btn topbar-mobile-toggle"
              onClick={onToggleRightPanel}
              title={`Workflow tools include templates. ${STUDIO_TERMS.template}`}
              aria-description={`Workflow tools include templates. ${STUDIO_TERMS.template}`}
              aria-controls="workflow-tools-panel"
              aria-expanded={rightPanelVisible}
            >
              {rightPanelVisible ? "Close tools" : "Tools"}
            </button>

            {onGpuProfileChange ? (
              <label
                className="topbar-gpu-profile"
                title={gpuProfileTooltip(gpuProfile, gpuProfileInfo)}
              >
                <span className="topbar-gpu-profile-tag" aria-hidden="true">GPU</span>
                <select
                  className="topbar-gpu-profile-select"
                  aria-label="GPU profile"
                  value={gpuProfile}
                  onChange={(event) => onGpuProfileChange(event.target.value as GpuProfileId)}
                >
                  {GPU_PROFILE_ORDER.map((id) => (
                    <option key={id} value={id}>
                      {id === "auto"
                        ? gpuProfileShortLabel("auto", gpuProfileInfo)
                        : (gpuProfileInfo?.profiles?.[id] ?? DEFAULT_GPU_PROFILES[id]).short_label}
                    </option>
                  ))}
                </select>
              </label>
            ) : null}

            <ThemeCycleButton theme={theme} onChange={onThemeChange} />

            <details ref={utilsDetailsRef} className="topbar-utils">
              <summary
                className="topbar-icon-btn"
                title="Studio layout & utilities"
                aria-label="Studio layout and utilities"
              >
                <ToolbarIcon />
              </summary>
              <div className="topbar-utils-menu">
                <button type="button" className="topbar-utils-item topbar-utils-mobile-item"
                  aria-controls="node-library-panel" aria-expanded={sidebarVisible}
                  onClick={(event) => {
                    event.currentTarget.closest("details")?.removeAttribute("open");
                    toggleNodesDrawer();
                  }}>
                  {sidebarVisible ? "Close node library" : "Node library"}
                </button>
                <button type="button" className="topbar-utils-item topbar-utils-mobile-item"
                  aria-controls="workflow-tools-panel" aria-expanded={rightPanelVisible}
                  onClick={(event) => {
                    event.currentTarget.closest("details")?.removeAttribute("open");
                    onToggleRightPanel();
                  }}>
                  {rightPanelVisible ? "Close workflow tools" : "Workflow tools"}
                </button>
                {runOutputs.length > 1 ? (
                  <label className="topbar-utils-item topbar-utils-mobile-item">
                    <span>Run output</span>
                    <select
                      className="topbar-run-output"
                      aria-label="Run output (mobile)"
                      value={runOutputId ?? ""}
                      disabled={isLaunching}
                      onChange={(event) => onRunOutputChange?.(event.target.value)}
                    >
                      <option value="" disabled={!allowAutoConditionalBranches}>
                  {allowAutoConditionalBranches ? "All Switch branches (auto)" : "Choose output"}
                </option>
                      {runOutputs.map((node) => (
                        <option key={node.id} value={node.id}>
                          {nodeTypeMap?.get(node.type)?.title ?? node.type} ({node.id})
                        </option>
                      ))}
                    </select>
                  </label>
                ) : null}
                {onOpenPalette ? (
                  <button
                    type="button"
                    className="topbar-utils-item"
                    onClick={onOpenPalette}
                    title={`Quick add module (${commandPaletteShortcut()})`}
                  >
                    <span>Command palette</span>
                    <kbd className="topbar-kbd">{commandPaletteShortcut()}</kbd>
                  </button>
                ) : null}
                {summary && outputNode ? (
                  <button
                    type="button"
                    className="topbar-utils-item"
                    aria-label="Run details"
                    popoverTarget="studio-run-details"
                  >
                    <span>Run details</span>
                  </button>
                ) : null}
                <button
                  type="button"
                  className={`topbar-utils-item ${canvasToolbarOpen ? "active" : ""}`}
                  onClick={() => setCanvasToolbarOpen((open) => !open)}
                  aria-label={canvasToolbarOpen ? "Hide canvas tools" : "Show canvas tools"}
                  aria-pressed={canvasToolbarOpen}
                >
                  <ToolbarIcon />
                  <span>{canvasToolbarOpen ? "Hide canvas dock" : "Show canvas dock"}</span>
                </button>
              </div>
            </details>
          </div>
        </div>
      </header>
    </>
  );
}
