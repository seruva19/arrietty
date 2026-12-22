import { useEffect, useRef, useState, type ReactNode } from "react";
import { NodeInspector } from "./NodeInspector";
import type { ArriettyNodeData } from "./ArriettyNode";
import { WorkflowReviewPanel } from "./WorkflowReviewPanel";
import {
  CloseIcon,
  AlignIcon,
  FitIcon,
  InspectorIcon,
  LibraryIcon,
  PinIcon,
  RunsIcon,
  SaveIcon,
  ValidateIcon,
  VersionsIcon,
  WorkflowIcon,
} from "./studio-icons";
import type { CatalogNodeType, FieldSpec, GraphCatalog, GraphNode, GraphSpec, RunRecord } from "./studio-types";
import type { PanelMode } from "./studio-ui";
import { WorkflowLibraryPanel } from "./WorkflowLibraryPanel";
import { WorkflowJobQueue } from "./WorkflowJobQueue";
import { TemplateBrowser } from "./TemplateBrowser";
import type { GpuProfileId, GpuProfileResponse } from "./gpu-profiles";
import { exportWorkflowBundle, readWorkflowBundle } from "./workflow-export";
import type { PairedCommit } from "./studio-paired-checkpoint";
import type { ArrangeImportBundle } from "./daw/ArrangeWorkspace";

type StudioRightDrawerProps = {
  mode: PanelMode;
  open: boolean;
  pinned: boolean;
  graph: GraphSpec;
  editorTabId?: string | null;
  workflowRunId?: string;
  runOutputId?: string;
  needsRunOutput?: boolean;
  catalog: GraphCatalog;
  gpuProfile?: GpuProfileId;
  gpuProfileInfo?: GpuProfileResponse | null;
  runs: RunRecord[];
  runsError?: string | null;
  refreshRuns?: () => void;
  selectedRunId: string | null;
  selectedNode: GraphNode | null;
  selectedNodeType: CatalogNodeType | null;
  selectedNodeRenderData?: ArriettyNodeData | null;
  setMode: (mode: PanelMode) => void;
  setOpen: (value: boolean | ((current: boolean) => boolean)) => void;
  setPinned: (value: boolean | ((current: boolean) => boolean)) => void;
  setSelectedRunId: (runId: string) => void;
  onParamChange: (nodeId: string, field: FieldSpec, value: unknown) => void;
  onParamsChange?: (nodeId: string, values: Record<string, unknown>) => void;
  onConnectPort?: (nodeId: string, portKey: string, anchor: HTMLElement, direction: "source" | "target") => void;
  onCommitPairedCheckpoint?: PairedCommit;
  saveWorkflow: (saveCopy?: boolean) => void;
  validateGraph: () => void;
  isValidating?: boolean;
  autoAlignGraph: () => void;
  autoAlignAndFitGraph: () => void;
  onGraphNameChange: (value: string) => void;
  openTemplate: (template: GraphCatalog["templates"][number]) => Promise<void>;
  loadSavedWorkflow: (slug: string) => Promise<void>;
  launchGraph: (sinkNodeId?: string) => void;
  isLaunching: boolean;
  isWorkflowLoading: boolean;
  onReplaceGraph: (graph: GraphSpec) => void;
  onImportWorkflow?: (graph: GraphSpec) => void;
  onMergeSubgraph: (nodes: GraphNode[], edges: GraphSpec["edges"]) => void;
  onOpenInArrange?: (bundle: ArrangeImportBundle) => void;
};

export function StudioRightDrawer(props: StudioRightDrawerProps) {
  const fileInput = useRef<HTMLInputElement>(null);
  const importRequest = useRef(0);
  const [importPreview, setImportPreview] = useState<GraphSpec | null>(null);
  const [importError, setImportError] = useState<string | null>(null);
  const [wideReview, setWideReview] = useState(false);

  async function previewImport(file: File) {
    const request = ++importRequest.current;
    setImportPreview(null);
    setImportError(null);
    try {
      const graph = readWorkflowBundle(await file.text(), props.catalog);
      if (request === importRequest.current) setImportPreview(graph);
    } catch (error) {
      if (request === importRequest.current) {
        setImportError(error instanceof Error ? error.message : "Could not read the workflow bundle.");
      }
    }
  }
  const autoFitContext = (() => {
    const typeByName = new Map(props.catalog.node_types.map((nt) => [nt.type, nt]));
    const nodeById = new Map(props.graph.nodes.map((n) => [n.id, n]));
    const allSinks = props.graph.nodes
      .map((node) => {
        const def = typeByName.get(node.type);
        if (def?.role !== "training_sink" && def?.role !== "inference_sink") return null;
        const backend = def.backend || node.type.replace(/^(training|inference)_/, "") || "";
        const runMode: "train" | "generate" = def.role === "inference_sink" ? "generate" : "train";
        const incomingEdges = props.graph.edges.filter((edge) => edge.target === node.id);
        const policyEdge =
          incomingEdges.find((edge) => {
            if (edge.target_port === "acemusic_policy") return true;
            const src = nodeById.get(edge.source);
            return src?.type === "acemusic_flash_policy";
          }) ??
          incomingEdges.find((edge) => {
            if (edge.target_port === "optimization") return false;
            const src = nodeById.get(edge.source);
            if (!src || src.type === "model_optimization") return false;
            const srcDef = typeByName.get(src.type);
            if (srcDef?.role === "optimization") return false;
            return typeof src.params?.training_target === "string" && Boolean(src.params.training_target.trim());
          });
        const policyNode = policyEdge ? nodeById.get(policyEdge.source) : undefined;
        const rawTarget =
          typeof policyNode?.params?.training_target === "string" && policyNode.params.training_target.trim()
            ? policyNode.params.training_target.trim()
            : typeof node.params?.training_target === "string" && node.params.training_target.trim()
              ? node.params.training_target.trim()
              : undefined;
        const precomputeEdge = incomingEdges.find((edge) => {
          if (edge.target_port === "precompute_cache") return true;
          return nodeById.get(edge.source)?.type === "precompute_cache";
        });
        return {
          nodeId: node.id,
          label: String(def.title || node.type),
          backend,
          runMode,
          targetComponent: rawTarget,
          precomputeCacheNodeId: precomputeEdge?.source,
        };
      })
      .filter((item): item is NonNullable<typeof item> => item !== null && Boolean(item.backend));

    if (allSinks.length === 0) {
      return { sinkTargets: [], ambiguous: false, active: undefined };
    }
    if (props.selectedNode) {
      const direct = allSinks.find((s) => s.nodeId === props.selectedNode?.id);
      if (direct) {
        return { sinkTargets: [direct], ambiguous: false, active: direct };
      }
      // BFS downstream from selected node to find connected sink(s).
      const adj = new Map<string, string[]>();
      for (const edge of props.graph.edges) {
        const list = adj.get(edge.source) || [];
        list.push(edge.target);
        adj.set(edge.source, list);
      }
      const visited = new Set<string>([props.selectedNode.id]);
      const queue = [props.selectedNode.id];
      const reachableSinkIds = new Set<string>();
      const sinkIdSet = new Set(allSinks.map((s) => s.nodeId));
      while (queue.length > 0) {
        const cur = queue.shift()!;
        for (const nxt of adj.get(cur) || []) {
          if (sinkIdSet.has(nxt)) reachableSinkIds.add(nxt);
          if (!visited.has(nxt)) {
            visited.add(nxt);
            queue.push(nxt);
          }
        }
      }
      const connectedSinks = allSinks.filter((s) => reachableSinkIds.has(s.nodeId));
      if (connectedSinks.length === 1) {
        return { sinkTargets: connectedSinks, ambiguous: false, active: connectedSinks[0] };
      }
      if (connectedSinks.length > 1) {
        return { sinkTargets: connectedSinks, ambiguous: true, active: undefined };
      }
    }
    if (allSinks.length === 1) {
      return { sinkTargets: allSinks, ambiguous: false, active: allSinks[0] };
    }
    return { sinkTargets: allSinks, ambiguous: true, active: undefined };
  })();
  const workspaceBackendHint = autoFitContext.active?.backend;
  const visible = props.open || props.pinned;
  useEffect(() => {
    if (!props.open || props.pinned) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented || event.isComposing) return;
      props.setOpen(false);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [props.open, props.pinned, props.setOpen]);
  const selectOrToggleMode = (mode: PanelMode) => {
    if (visible && props.mode === mode) {
      if (props.pinned) props.setPinned(false);
      props.setOpen(false);
      return;
    }
    props.setMode(mode);
    if (!visible) props.setOpen(true);
  };
  const railModes: Array<{
    mode: PanelMode;
    label: string;
    header: string;
    activeLabel: string;
    openLabel: string;
    activeTitle: string;
    openTitle: string;
    icon: ReactNode;
  }> = [
    {
      mode: "inspector",
      label: "Inspect",
      header: "Inspector",
      activeLabel: "Node inspector",
      openLabel: "Open Node inspector",
      activeTitle: "Node inspector",
      openTitle: "Open Node inspector & Studio panels",
      icon: <InspectorIcon />,
    },
    {
      mode: "runs",
      label: "Runs",
      header: "Runs",
      activeLabel: "Runs and artifacts",
      openLabel: "Open Runs and artifacts",
      activeTitle: "Runs and artifacts",
      openTitle: "Open Runs, logs & A/B audio review",
      icon: <RunsIcon />,
    },
    {
      mode: "workflow",
      label: "Workflow",
      header: "Workflow",
      activeLabel: "Workflow settings",
      openLabel: "Open Workflow settings",
      activeTitle: "Workflow settings",
      openTitle: "Open Workflow settings",
      icon: <WorkflowIcon />,
    },
    {
      mode: "library",
      label: "Library",
      header: "Library",
      activeLabel: "Workflow library",
      openLabel: "Open Workflow library",
      activeTitle: "Workflow library",
      openTitle: "Open Workflow library",
      icon: <LibraryIcon />,
    },
    {
      mode: "versions",
      label: "Versions",
      header: "Versions",
      activeLabel: "Versions and branches",
      openLabel: "Open Versions and branches",
      activeTitle: "Versions and branches",
      openTitle: "Open Versions and branches",
      icon: <VersionsIcon />,
    },
  ];
  const activeModeMeta = railModes.find((item) => item.mode === props.mode) ?? railModes[0];
  return (
    <aside
      className={`right-drawer mode-${props.mode} ${visible ? "open" : "collapsed"} ${props.pinned ? "pinned" : ""} ${visible && props.mode === "runs" && wideReview ? "wide-review" : ""}`}
      aria-label="Workflow tools and run details"
    >
      <div
        id="workflow-tools-panel"
        className="right-drawer-panel"
        aria-hidden={!visible}
        inert={!visible ? true : undefined}
      >
        <div className="right-drawer-topbar">
          <span className="right-drawer-panel-title">{activeModeMeta.header}</span>
          <div className="right-drawer-topbar-actions">
            <button
              type="button"
              className={`drawer-pin-btn ${props.pinned ? "active" : ""}`}
              onClick={() => {
                props.setPinned((current) => {
                  const next = !current;
                  if (next) props.setOpen(true);
                  return next;
                });
              }}
              title={props.pinned ? "Unpin right panel" : "Pin right panel"}
              aria-label={props.pinned ? "Unpin right panel" : "Pin right panel"}
              aria-pressed={props.pinned}
              aria-controls="workflow-tools-panel"
            ><PinIcon /></button>
            <button
              type="button"
              className="drawer-close"
              onClick={() => { props.setPinned(false); props.setOpen(false); }}
              title="Close panel (Esc)"
              aria-label="Close panel"
            ><CloseIcon /></button>
          </div>
        </div>
        {props.mode === "runs" ? (
          <WorkflowReviewPanel
            wideReview={wideReview}
            onToggleWideReview={() => setWideReview((wide) => !wide)}
            graph={props.graph}
            runs={props.runs}
            runsError={props.runsError}
            refreshRuns={props.refreshRuns}
            selectedRunId={props.selectedRunId}
            selectedNode={props.selectedNode}
            selectedNodeType={props.selectedNodeType}
            onSelectRun={props.setSelectedRunId}
            onOpenInArrange={props.onOpenInArrange}
            onParamChange={props.onParamChange}
            editorTabId={props.editorTabId}
            workflowRunId={props.workflowRunId}
            onCommitPairedCheckpoint={props.onCommitPairedCheckpoint}
            launchGraph={props.launchGraph}
            isLaunching={props.isLaunching}
          />
        ) : props.mode === "inspector" ? (
          <div className="drawer-section-stack inspector-pane">
            <header className="drawer-pane-header">
              <span className="panel-eyebrow"><b>Inspector</b><span>{props.graph.name}</span></span>
              {!props.selectedNode ? <h2>Node inspector</h2> : null}
            </header>
            <section className="drawer-card drawer-card--inspector">
              <NodeInspector
                node={props.selectedNode}
                nodeType={props.selectedNodeType}
                renderData={props.selectedNodeRenderData}
                onParamChange={props.onParamChange}
                onParamsChange={props.onParamsChange}
                onConnectPort={props.onConnectPort}
                workspaceBackendHint={workspaceBackendHint}
                workspaceRunModeHint={autoFitContext.active?.runMode}
                workspaceTargetComponentHint={autoFitContext.active?.targetComponent}
                workspaceSinkTargets={autoFitContext.sinkTargets}
                workspaceSinkAmbiguous={autoFitContext.ambiguous}
                onApplySinkParams={(sinkNodeId, patch) => {
                  const sinkNode = props.graph.nodes.find((n) => n.id === sinkNodeId);
                  if (!sinkNode || !props.onParamsChange) return;
                  props.onParamsChange(sinkNodeId, { ...sinkNode.params, ...patch });
                }}
              />
            </section>
          </div>
        ) : props.mode === "workflow" ? (
          <div className="drawer-section-stack inspector-pane">
            <header className="drawer-pane-header">
              <span className="panel-eyebrow"><b>Workflow</b><span>{props.graph.name}</span></span>
              <h2>Workflow settings</h2>
              <p>Save changes or create a separate copy.</p>
            </header>
            <section className="drawer-card">
              <label className="drawer-field">
                <span>Workflow name</span>
                <input value={props.graph.name} onChange={(event) => props.onGraphNameChange(event.target.value)} />
              </label>
              <div className="drawer-actions drawer-actions--grid">
                <button type="button" className="drawer-btn drawer-btn-primary" onClick={() => props.saveWorkflow()}><SaveIcon />Save</button>
                <button type="button" className="drawer-btn" onClick={() => props.saveWorkflow(true)}>Save as copy</button>
              </div>
            </section>
            <section className="drawer-card">
              <div className="drawer-section-header"><h2>Workflow tools</h2></div>
              <div className="drawer-actions drawer-actions--grid">
                <button type="button" className="drawer-btn drawer-grid-wide" onClick={props.validateGraph} disabled={props.isValidating} aria-busy={Boolean(props.isValidating)}><ValidateIcon />{props.isValidating ? "Validating…" : "Validate"}</button>
                <button type="button" className="drawer-btn" onClick={props.autoAlignGraph}><AlignIcon />Auto Align</button>
                <button
                  type="button"
                  className="drawer-btn"
                  onClick={() => {
                    props.autoAlignAndFitGraph();
                    if (!props.pinned) props.setOpen(false);
                  }}
                ><FitIcon />Align + Fit</button>
              </div>
            </section>
            <section className="drawer-card">
              <div className="drawer-section-header"><h2>Workflow bundles</h2></div>
              <div className="drawer-actions drawer-actions--grid">
                <button type="button" className="drawer-btn" onClick={() => exportWorkflowBundle(props.graph, props.catalog)}>Export Bundle</button>
                {props.onImportWorkflow ? (
                  <button type="button" className="drawer-btn" onClick={() => fileInput.current?.click()}>Import Bundle</button>
                ) : null}
                <input ref={fileInput} type="file" accept=".json,application/json" hidden onChange={(event) => {
                  const file = event.currentTarget.files?.[0];
                  event.currentTarget.value = "";
                  if (file) void previewImport(file);
                }} />
                {importError ? <p role="alert">{importError}</p> : null}
                {importPreview ? (
                  <div className="runtime-callout" role="group" aria-label="Workflow import preview">
                    <strong>{importPreview.name}</strong>
                    <small>Graph version {importPreview.version} · {importPreview.nodes.length} nodes · {importPreview.edges.length} links</small>
                    <button type="button" className="drawer-btn" onClick={() => {
                      props.onImportWorkflow?.(importPreview);
                      setImportPreview(null);
                    }}>Open in new tab</button>
                    <button type="button" className="drawer-btn" onClick={() => setImportPreview(null)}>Cancel import</button>
                  </div>
                ) : null}
              </div>
            </section>
            <WorkflowJobQueue
              graph={props.graph}
              sinkNodeId={props.runOutputId}
              needsOutput={props.needsRunOutput}
              workflowId={props.workflowRunId}
              onSelectRun={(runId) => { props.setSelectedRunId(runId); props.setMode("runs"); }}
            />
          </div>
        ) : props.mode === "library" ? (
          <div className="drawer-section-stack inspector-pane library-pane" aria-busy={props.isWorkflowLoading}>
            <header className="drawer-pane-header">
              <span className="panel-eyebrow"><b>Library</b><span>{props.graph.name}</span></span>
              <h2>Workflow library</h2>
              <p>Start from a template or open a saved workflow.</p>
            </header>
            <TemplateBrowser
              catalog={props.catalog}
              surface="library"
              gpuProfile={props.gpuProfile}
              gpuProfileInfo={props.gpuProfileInfo}
              onOpen={(template) => { void props.openTemplate(template); }}
            />
            <DrawerList
              title="Saved"
              empty="No saved workflows yet."
              items={props.catalog.saved_workflows.map((workflow) => ({
                id: workflow.slug, label: workflow.name, meta: workflow.slug,
                onClick: () => void props.loadSavedWorkflow(workflow.slug),
              }))}
            />
          </div>
        ) : (
          <div className="drawer-section-stack inspector-pane">
            <header className="drawer-pane-header">
              <span className="panel-eyebrow"><b>Versions</b><span>{props.graph.name}</span></span>
              <h2>Versions &amp; branches</h2>
              <p>Preview changes before restoring a snapshot or inserting a branch.</p>
            </header>
            <WorkflowLibraryPanel
              graph={props.graph}
              selectedNodeId={props.selectedNode?.id || null}
              onReplace={props.onReplaceGraph}
              onMerge={props.onMergeSubgraph}
            />
          </div>
        )}
      </div>
      <nav className="right-drawer-rail" aria-label="Right panel modes">
        {railModes.map((item) => {
          const active = visible && props.mode === item.mode;
          return (
            <button
              key={item.mode}
              type="button"
              className={`rail-labeled-btn ${active ? "active" : ""}`}
              onClick={() => selectOrToggleMode(item.mode)}
              title={visible ? item.activeTitle : item.openTitle}
              aria-label={visible ? item.activeLabel : item.openLabel}
              aria-controls="workflow-tools-panel"
              aria-expanded={active}
              aria-pressed={active}
              aria-current={active ? "page" : undefined}
            >
              {item.icon}
              <span>{item.label}</span>
            </button>
          );
        })}
      </nav>
    </aside>
  );
}

function DrawerList({ title, empty, items, searchable = false, disabled = false }: {
  title: string;
  empty: string;
  searchable?: boolean;
  disabled?: boolean;
  items: Array<{ id: string; label: string; meta: string; onClick: () => void }>;
}) {
  const [query, setQuery] = useState("");
  const normalizedQuery = query.trim().toLocaleLowerCase();
  const visibleItems = normalizedQuery
    ? items.filter((item) => item.label.toLocaleLowerCase().includes(normalizedQuery))
    : items;
  return (
    <section className="drawer-card drawer-list-card">
      <div className="drawer-section-header"><h2>{title}</h2></div>
      {searchable && <input
        className="drawer-list-search"
        type="search"
        aria-label={`Search ${title.toLocaleLowerCase()}`}
        placeholder={`Search ${title.toLocaleLowerCase()}…`}
        value={query}
        onChange={(event) => setQuery(event.target.value)}
      />}
      <div className="drawer-list">
        {visibleItems.length ? visibleItems.map((item) => (
          <button key={item.id} type="button" className="drawer-list-item" onClick={item.onClick} disabled={disabled}>
            <span>{item.label}</span><span className="drawer-list-meta">{item.meta}</span><span aria-hidden="true">→</span>
          </button>
        )) : <div className="drawer-empty">{normalizedQuery ? "No matching templates." : empty}</div>}
      </div>
    </section>
  );
}
