import { useCallback, useMemo, type Dispatch, type SetStateAction } from "react";
import type { Edge } from "@xyflow/react";
import { buildFlowEdges, buildFlowNodes } from "./studio-flow";
import type { ActiveConnection } from "./studio-ui";
import type { BoundRunArtifact, CatalogNodeType, FieldSpec, GraphSpec, PushStatus, RunRecord } from "./studio-types";
import { describeRunActivity, generationProgress, type RunActivity } from "./studio-run-progress";
import { edgeId } from "./studio-utils";
import { useNodeTelemetry } from "./studio-node-telemetry";
import { useWorkflowReviewData } from "./useWorkflowReviewData";
import type { EdgePathStyle, WorkflowStage } from "./WorkflowCanvasToolbar";
import { controlStateForAction, nodeControlActionLabel, nodeControlSupport, nodeControlSupportHint, type NodeControlAction } from "./studio-node-controls";
import { nodeInstanceTitle } from "./studio-node-title";

type Args = {
  graph: GraphSpec;
  workflowId?: string;
  runs: RunRecord[];
  nodeTypeMap: Map<string, CatalogNodeType>;
  selectedNodeId: string | null;
  vertical?: boolean;
  expandAllNodes: boolean;
  fullHeightNodes?: boolean;
  selectedEdgeId: string | null;
  edgePathStyle: EdgePathStyle;
  setSelectedEdgeId: Dispatch<SetStateAction<string | null>>;
  activeConnection: ActiveConnection;
  runActivity: RunActivity;
  launchingSink?: string;
  focusedNodeIds: Set<string> | null;
  collapsedStages: Set<WorkflowStage>;
  visibleGraph: GraphSpec;
  launchGraphForSink: (nodeId?: string) => Promise<void>;
  updateGraph: (updater: (graph: GraphSpec) => GraphSpec) => void;
  setSelectedNodeId: (nodeId: string | null) => void;
  updateNodeParam: (nodeId: string, field: FieldSpec, value: unknown) => void;
  onOpenInspector?: (nodeId: string) => void;
  pushStatus: PushStatus;
};

const AUDIO_PREVIEW_NODE_TYPES = new Set([
  "audio_stem_mixer",
  "audio_postprocess",
  "audio_inspector",
  "audio_source",
  "audio_eq",
  "audio_dynamics",
  "audio_time_pitch",
  "audio_edit_stitch",
  "audio_mid_side",
  "audio_export_bundle",
]);

function isPreviewNodeType(nodeType: string): boolean {
  return nodeType.startsWith("inference_") || AUDIO_PREVIEW_NODE_TYPES.has(nodeType);
}

export function useStudioFlowRendering(args: Args): { rfNodes: ReturnType<typeof buildFlowNodes>; rfEdges: Edge[] } {
  const {
    graph, workflowId, runs, nodeTypeMap, selectedNodeId, vertical, expandAllNodes, fullHeightNodes = true, selectedEdgeId, edgePathStyle,
    activeConnection, runActivity, launchingSink, focusedNodeIds, collapsedStages,
    visibleGraph, launchGraphForSink, updateGraph, setSelectedNodeId,
    updateNodeParam, onOpenInspector, setSelectedEdgeId, pushStatus,
  } = args;
  const telemetryByNode = useNodeTelemetry(graph, runs);
  const recentOutputRuns = useMemo(() => {
    const outputs = new Set(graph.nodes.filter(({ type }) => isPreviewNodeType(type)).map(({ id }) => id));
    const seen = new Set<string>();
    return runs.filter((run) => {
      const id = run.sink_node_id;
      if (!id || !outputs.has(id) || seen.has(id) || !workflowId || run.workflow_id !== workflowId) return false;
      seen.add(id);
      return true;
    });
  }, [graph.nodes, runs, workflowId]);
  const latestRunIdByNode = useMemo(() => {
    const map = new Map<string, string>();
    for (const run of recentOutputRuns) {
      if (run.sink_node_id && !map.has(run.sink_node_id)) {
        map.set(run.sink_node_id, run.run_id);
      }
    }
    const latestWorkflowRun = workflowId
      ? runs.find((run) => run.workflow_id === workflowId && run.status === "completed")
        ?? runs.find((run) => run.workflow_id === workflowId)
      : undefined;
    if (latestWorkflowRun) {
      for (const node of graph.nodes) {
        if (node.type === "audio_stem_mixer" && !map.has(node.id)) {
          map.set(node.id, latestWorkflowRun.run_id);
        }
      }
    }
    return map;
  }, [recentOutputRuns, runs, workflowId, graph.nodes]);
  const comparisonReview = useWorkflowReviewData(recentOutputRuns, graph.name, "all", workflowId);
  const comparisonSamplesByNode = useMemo(() => {
    const outputs = new Map(comparisonReview.boundRuns.map((run) => [run.run_id, run.sink_node_id]));
    const symbolicOutputs = new Set(graph.nodes.filter(({ type }) => type === "inference_folkrnn").map(({ id }) => id));
    const samples = new Map<string, BoundRunArtifact[]>();
    for (const artifact of comparisonReview.artifacts) {
      const output = outputs.get(artifact.run_id);
      if (!output || artifact.is_directory) continue;
      const playable = symbolicOutputs.has(output) ? /\.abc$/i.test(artifact.relative_path)
        : artifact.kind === "sample" && /\.(wav|mp3|flac|ogg|opus|m4a|aac|webm|aiff?)$/i.test(artifact.relative_path);
      if (!playable) continue;
      const prior = samples.get(output);
      if (prior) prior.push(artifact);
      else samples.set(output, [artifact]);
    }
    return samples;
  }, [comparisonReview.artifacts, comparisonReview.boundRuns, graph.nodes]);
  const outputStates = useMemo(() => {
    const active = new Set<string>();
    const details = new Map<string, { runStageLabel?: string; outputProgress?: number; outputMessage?: string }>();
    for (const run of recentOutputRuns) {
      const id = run.sink_node_id!;
      if (["queued", "running", "stopping"].includes(run.status)) {
        active.add(id);
        details.set(id, {
          runStageLabel: run.status === "running" ? describeRunActivity(run, graph, nodeTypeMap, false).stageLabel
            : run.status === "queued" ? "Queued" : "Stopping",
          outputProgress: generationProgress(run),
        });
      } else {
        const outputMessage = comparisonReview.artifactError ? "Audio unavailable"
          : comparisonReview.loading ? "Checking audio…"
          : run.status === "completed" ? "No audio indexed" : run.status;
        details.set(id, { outputMessage });
      }
    }
    if (launchingSink) {
      active.add(launchingSink);
      details.set(launchingSink, { runStageLabel: "Submitting workflow" });
    }
    return { active, details };
  }, [recentOutputRuns, launchingSink, graph, nodeTypeMap, comparisonReview.artifactError, comparisonReview.loading]);

  const deleteNode = useCallback((nodeId: string) => {
    updateGraph((current) => ({
      ...current,
      nodes: current.nodes.filter((entry) => entry.id !== nodeId),
      edges: current.edges.filter((edge) => edge.source !== nodeId && edge.target !== nodeId),
    }));
    if (selectedNodeId === nodeId) setSelectedNodeId(null);
  }, [selectedNodeId, setSelectedNodeId, updateGraph]);

  const setOptionalPortsHidden = useCallback((nodeId: string, hidden: boolean) => {
    updateGraph((current) => ({
      ...current,
      nodes: current.nodes.map((entry) => entry.id === nodeId
        ? { ...entry, hide_unused_optional_ports: hidden }
        : entry),
    }));
  }, [updateGraph]);

  const toggleNodeControl = useCallback((nodeId: string, action: NodeControlAction) => {
    const node = graph.nodes.find((entry) => entry.id === nodeId);
    if (!node) return;
    const nodeType = nodeTypeMap.get(node.type);
    const title = nodeInstanceTitle(node, nodeType);
    const support = nodeControlSupport(nodeType);
    if (!support[action]) {
      pushStatus(`${title} does not support ${action}. ${nodeControlSupportHint(action)}`, "warning", { source: "graph" });
      return;
    }
    const targetState = controlStateForAction[action];
    const active = (node.control_state || "active") === targetState;
    updateGraph((current) => ({
      ...current,
      nodes: current.nodes.map((entry) => {
        if (entry.id !== nodeId) return entry;
        if ((entry.control_state || "active") === targetState) {
          const next = { ...entry };
          delete next.control_state;
          return next;
        }
        return { ...entry, control_state: targetState };
      }),
    }));
    pushStatus(
      active ? `${title} is active again.` : `${title} ${nodeControlActionLabel(action, true)}.`,
      "info",
      { source: "graph" },
    );
  }, [graph.nodes, nodeTypeMap, pushStatus, updateGraph]);

  const rfNodes = useMemo(() => buildFlowNodes({
    graph,
    nodeTypeMap,
    selectedNodeId,
    expandAllNodes,
    fullHeightNodes,
    activeConnection,
    activeRunNodeId: runActivity.activeNodeId,
    runStageLabel: runActivity.stageLabel,
    telemetryByNode,
    latestRunIdByNode,
    comparisonSamplesByNode,
    comparisonRunningByNode: outputStates.active,
    focusedNodeIds,
    collapsedStages,
    onRunComparison: launchGraphForSink,
    onToggleControl: toggleNodeControl,
    onSetOptionalPortsHidden: setOptionalPortsHidden,
    onDelete: deleteNode,
    onParamChange: updateNodeParam,
  }).map((node) => ({
    ...node,
    data: { ...node.data, vertical, ...outputStates.details.get(node.id), onOpenInspector },
  })), [
    activeConnection, collapsedStages, outputStates, latestRunIdByNode, comparisonSamplesByNode,
    deleteNode, focusedNodeIds, graph, launchGraphForSink, nodeTypeMap, runActivity.activeNodeId,
    runActivity.stageLabel, selectedNodeId, vertical, expandAllNodes, fullHeightNodes, telemetryByNode, updateNodeParam,
    onOpenInspector, toggleNodeControl, setOptionalPortsHidden,
  ]);

  const deleteEdge = useCallback((targetEdgeId: string) => {
    updateGraph((current) => ({ ...current, edges: current.edges.filter((edge) => edgeId(edge) !== targetEdgeId) }));
    setSelectedEdgeId((current) => current === targetEdgeId ? null : current);
    pushStatus("Removed edge", "info", { source: "graph" });
  }, [pushStatus, setSelectedEdgeId, updateGraph]);
  const rfEdges = useMemo(
    () => buildFlowEdges(visibleGraph, {
      selectedEdgeId,
      selectedNodeId,
      activeRunNodeId: runActivity.activeNodeId,
      nodeTypeMap,
      isStressGraph: visibleGraph.nodes.length >= 60,
      onDeleteEdge: deleteEdge,
      pathStyle: edgePathStyle,
    }),
    [deleteEdge, edgePathStyle, nodeTypeMap, runActivity.activeNodeId, selectedEdgeId, selectedNodeId, visibleGraph],
  );
  return { rfNodes, rfEdges };
}
