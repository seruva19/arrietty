import { useCallback, useEffect, useRef, useState, type Dispatch, type SetStateAction } from "react";
import { layoutExampleGraph, layoutGraph, type LayoutDensity, type LayoutMode } from "./studio-layout";
import {
  launchGraphRequest,
  loadTemplateRequest,
  loadWorkflowRequest,
  saveWorkflowRequest,
  stopRunRequest,
} from "./studio-requests";
import type { CatalogNodeType, GraphCatalog, GraphSpec, PushStatus, RunRecord } from "./studio-types";
import type { PanelMode, SidebarGrouping } from "./studio-ui";
import { requireCurrentGraph } from "./studio-ui";
import { userErrorMessage } from "./studio-api-errors";
import { deepClone } from "./studio-utils";
import type { WorkflowTabOrigin } from "./studio-workflow-state";
import {
  applyGpuProfileToGraph,
  DEFAULT_GPU_PROFILES,
  type GpuProfileId,
  type GpuProfileResponse,
} from "./gpu-profiles";

function compileWarningMessages(diagnostics: unknown): string[] {
  if (!Array.isArray(diagnostics)) return [];
  const messages: string[] = [];
  for (const item of diagnostics) {
    if (item === null || typeof item !== "object" || Array.isArray(item)) continue;
    const diagnostic = item as Record<string, unknown>;
    if (
      diagnostic.severity !== "warning" ||
      typeof diagnostic.message !== "string" ||
      !diagnostic.message.trim()
    ) continue;

    const message = diagnostic.message.trim();
    const context: string[] = [];
    for (const [key, label] of [
      ["backend", "backend"],
      ["field", "field"],
      ["node_id", "node"],
      ["node_type", "node type"],
      ["config_path", "config"],
    ] as const) {
      const value = diagnostic[key];
      if (typeof value === "string" && value.trim()) context.push(`${label}: ${value.trim()}`);
    }
    const prefix = context.length ? `[${context.join(", ")}] ` : "";
    messages.push(`${prefix}${message}`);
  }
  return messages;
}

type CommandArgs = {
  graph: GraphSpec;
  expandAllNodes?: boolean;
  fullHeightNodes?: boolean;
  layoutMode?: LayoutMode;
  gpuProfile?: GpuProfileId;
  gpuProfileInfo?: GpuProfileResponse | null;
  activeTabId: string | null;
  workflowId?: string;
  onWorkflowSaved?: (tabId: string, workflowId: string, savedGraph: GraphSpec) => void;
  selectedRun: RunRecord | null;
  onRunAccepted?: (run: RunRecord) => void;
  nodeTypeMap: Map<string, CatalogNodeType>;
  refreshCatalog: () => Promise<GraphCatalog>;
  openGraphInNewTab: (graph: GraphSpec, message: string, replaceEmptyTabId?: string | null, workflowId?: string, origin?: WorkflowTabOrigin) => void;
  updateGraph: (updater: (graph: GraphSpec) => GraphSpec) => void;
  scheduleFitView: () => void;
  requestLayout?: (fit: boolean) => void;
  pushStatus: PushStatus;
  setSelectedRunId: Dispatch<SetStateAction<string | null>>;
  setRightPanelMode: Dispatch<SetStateAction<PanelMode>>;
  setRightPanelOpen: Dispatch<SetStateAction<boolean>>;
  onGraphActionError: (error: unknown, kind: "launch") => void;
};

export function useStudioCommands(args: CommandArgs) {
  const launchInFlight = useRef(false);
  const [submission, setSubmission] = useState<{ tab: string | null; sink?: string } | null>(null);
  const isLaunching = submission !== null;
  const launchingSink = submission?.tab === args.activeTabId ? submission.sink : undefined;
  const [openingWorkflowLabel, setOpeningWorkflowLabel] = useState<string | null>(null);
  const openingWorkflowRef = useRef<{ controller: AbortController } | null>(null);
  const beginOpening = useCallback((label: string) => {
    openingWorkflowRef.current?.controller.abort();
    const request = { controller: new AbortController() };
    openingWorkflowRef.current = request;
    setOpeningWorkflowLabel(label);
    return request;
  }, []);
  const cancelWorkflowOpen = useCallback(() => {
    const request = openingWorkflowRef.current;
    if (!request) return;
    openingWorkflowRef.current = null;
    request.controller.abort();
    setOpeningWorkflowLabel(null);
  }, []);
  useEffect(() => { cancelWorkflowOpen(); }, [args.activeTabId, cancelWorkflowOpen]);
  useEffect(() => () => {
    const request = openingWorkflowRef.current;
    openingWorkflowRef.current = null;
    request?.controller.abort();
  }, []);
  const saving = useRef(false);
  const saveWorkflow = useCallback(async (saveCopy = false) => {
    if (saving.current) return;
    saving.current = true;
    const graphAtSave = deepClone(args.graph);
    try {
      const saved = await saveWorkflowRequest(graphAtSave, args.refreshCatalog, saveCopy ? undefined : args.workflowId);
      if (args.activeTabId) args.onWorkflowSaved?.(args.activeTabId, saved.slug, graphAtSave);
      args.pushStatus(`Saved ${saved.name}`, "success", { source: "workflow" });
    } catch (error) {
      args.pushStatus(`Unable to save workflow: ${userErrorMessage(error)}`, "error", { source: "workflow" });
    } finally {
      saving.current = false;
    }
  }, [args.graph, args.activeTabId, args.workflowId, args.onWorkflowSaved, args.pushStatus, args.refreshCatalog]);

  const loadSavedWorkflow = useCallback(async (slug: string, onOpened?: () => void) => {
    const request = beginOpening("Opening saved workflow…");
    try {
      const workflow = await loadWorkflowRequest(slug, request.controller.signal);
      if (openingWorkflowRef.current !== request) return;
      const graph = requireCurrentGraph(workflow.graph);
      args.openGraphInNewTab(graph, `Loaded ${workflow.name}`, args.activeTabId, workflow.slug);
      args.setRightPanelMode("workflow");
      onOpened?.();
    } catch (error) {
      if (openingWorkflowRef.current === request) {
        args.pushStatus(`Unable to load saved workflow: ${userErrorMessage(error)}`, "error", { source: "workflow" });
      }
    } finally {
      if (openingWorkflowRef.current === request) {
        openingWorkflowRef.current = null;
        setOpeningWorkflowLabel(null);
      }
    }
  }, [args.activeTabId, args.nodeTypeMap, args.openGraphInNewTab, args.pushStatus, args.setRightPanelMode, beginOpening]);

  const openTemplate = useCallback(async (template: GraphCatalog["templates"][number], onOpened?: () => void) => {
    const workflowName = template.name.replace(/\s+Inference\s*\+\s*Review$/i, " workflow with review");
    const request = beginOpening(`Opening ${workflowName}…`);
    try {
      const detail = await loadTemplateRequest(template.id, request.controller.signal);
      if (openingWorkflowRef.current !== request) return;
      // Yield so the loading indicator paints before a large graph is laid out.
      await new Promise<void>((resolve) => window.setTimeout(resolve, 0));
      if (openingWorkflowRef.current !== request) return;
      const parsedGraph = requireCurrentGraph(detail.graph);
      const profiled = args.gpuProfile
        ? applyGpuProfileToGraph(parsedGraph, args.gpuProfile, args.gpuProfileInfo, args.nodeTypeMap)
        : { graph: parsedGraph, appliedProfile: null, changedCount: 0 };
      const graph = layoutExampleGraph(
        profiled.graph,
        args.nodeTypeMap,
        args.expandAllNodes,
        args.fullHeightNodes,
        args.layoutMode === "topdown" ? "balanced" : args.layoutMode ?? "balanced",
      );
      const profileSuffix = profiled.changedCount > 0 && profiled.appliedProfile
        ? ` · GPU ${(args.gpuProfileInfo?.profiles?.[profiled.appliedProfile] ?? DEFAULT_GPU_PROFILES[profiled.appliedProfile]).short_label}`
        : "";
      args.openGraphInNewTab(graph, `Opened ${detail.name}${profileSuffix}`, args.activeTabId, undefined, "template");
      args.setRightPanelMode("workflow");
      onOpened?.();
    } catch (error) {
      if (openingWorkflowRef.current === request) {
        args.pushStatus(`Unable to open ${workflowName}: ${userErrorMessage(error)}`, "error", { source: "workflow" });
      }
    } finally {
      if (openingWorkflowRef.current === request) {
        openingWorkflowRef.current = null;
        setOpeningWorkflowLabel(null);
      }
    }
  }, [args.activeTabId, args.expandAllNodes, args.fullHeightNodes, args.gpuProfile, args.gpuProfileInfo, args.layoutMode, args.nodeTypeMap, args.openGraphInNewTab, args.pushStatus, args.setRightPanelMode, beginOpening]);

  const alignGraph = useCallback((
    density: LayoutDensity,
    fitView: boolean,
    expanded = args.expandAllNodes ?? false,
    mode?: LayoutMode,
    fullHeight = args.fullHeightNodes ?? true,
  ) => {
    const resolvedMode: LayoutMode = mode ?? (density === "compact" ? "compact" : "flow");
    args.updateGraph((current) => layoutGraph(current, args.nodeTypeMap, density, expanded, resolvedMode, fullHeight));
    const labels: Record<LayoutMode, string> = {
      balanced: "Aligned workflow (Balanced grid)",
      flow: "Aligned workflow (Left → Right)",
      compact: "Compacted workflow layout",
      topdown: "Aligned workflow (Top → Down)",
    };
    args.pushStatus(labels[resolvedMode], "info", {
      source: "layout",
    });
    if (args.requestLayout) args.requestLayout(fitView);
    else if (fitView) args.scheduleFitView();
  }, [args.expandAllNodes, args.nodeTypeMap, args.pushStatus, args.scheduleFitView, args.requestLayout, args.updateGraph]);

  const launchGraphForSink = useCallback(async (sinkNodeId?: string) => {
    if (launchInFlight.current) return;
    launchInFlight.current = true;
    setSubmission({ tab: args.activeTabId, sink: sinkNodeId });
    args.setRightPanelMode("runs");
    args.setRightPanelOpen(true);
    args.pushStatus("Submitting workflow…", "info", { source: args.graph.name || "workflow", kind: "launch" });
    try {
      const workflowId = args.workflowId ?? (args.activeTabId ? `draft:${args.activeTabId}` : undefined);
      const payload = await launchGraphRequest(args.graph, sinkNodeId, workflowId);
      if (payload.status && typeof payload.project_name === "string" && typeof payload.output_dir === "string"
        && typeof payload.stage === "string" && typeof payload.current_step === "number"
        && typeof payload.total_steps === "number" && payload.latest_metrics) {
        args.onRunAccepted?.({
          ...payload, status: payload.status, project_name: payload.project_name, output_dir: payload.output_dir,
          stage: payload.stage, current_step: payload.current_step, total_steps: payload.total_steps,
          latest_metrics: payload.latest_metrics,
        });
      }
      args.setSelectedRunId(payload.run_id);
      const meta = {
        source: args.graph.name || "workflow",
        runId: payload.run_id,
        kind: "launch",
      };
      args.pushStatus(`Launched ${payload.run_id}`, "success", meta);
      for (const message of compileWarningMessages(payload.diagnostics)) {
        args.pushStatus(message, "warning", meta);
      }
    } catch (error) {
      args.onGraphActionError(error, "launch");
    } finally {
      launchInFlight.current = false;
      setSubmission(null);
    }
  }, [args.graph, args.workflowId, args.activeTabId, args.onRunAccepted, args.onGraphActionError, args.pushStatus, args.setRightPanelMode, args.setRightPanelOpen, args.setSelectedRunId]);
  const launchGraph = useCallback(() => launchGraphForSink(), [launchGraphForSink]);

  const stopRun = useCallback(async () => {
    if (!args.selectedRun) return;
    await stopRunRequest(args.selectedRun.run_id);
    args.pushStatus(`Stopping ${args.selectedRun.run_id}`, "warning", {
      source: args.selectedRun.project_name,
      runId: args.selectedRun.run_id,
    });
  }, [args.pushStatus, args.selectedRun]);

  return {
    saveWorkflow, loadSavedWorkflow, openTemplate, alignGraph, launchGraph,
    launchGraphForSink, stopRun, isLaunching, launchingSink, openingWorkflowLabel, cancelWorkflowOpen,
  };
}

type PreferenceArgs = {
  sidebarGroups: Map<string, CatalogNodeType[]>;
  setCollapsedCats: Dispatch<SetStateAction<Set<string>>>;
  setSidebarGroupingState: Dispatch<SetStateAction<SidebarGrouping>>;
};

export function useStudioPreferences(args: PreferenceArgs) {
  const toggleCategory = useCallback((category: string) => {
    args.setCollapsedCats((current) => {
      const next = new Set(current);
      if (next.has(category)) next.delete(category);
      else next.add(category);
      return next;
    });
  }, [args.setCollapsedCats]);
  const collapseAllGroups = useCallback(
    () => args.setCollapsedCats(new Set(args.sidebarGroups.keys())),
    [args.setCollapsedCats, args.sidebarGroups],
  );
  const expandAllGroups = useCallback(() => args.setCollapsedCats(new Set()), [args.setCollapsedCats]);
  const setSidebarGrouping = useCallback((value: SidebarGrouping) => {
    args.setSidebarGroupingState(value);
    args.setCollapsedCats(new Set());
  }, [args.setCollapsedCats, args.setSidebarGroupingState]);
  return { toggleCategory, collapseAllGroups, expandAllGroups, setSidebarGrouping };
}
