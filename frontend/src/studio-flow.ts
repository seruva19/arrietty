import type { Connection, Edge, Node } from "@xyflow/react";
import { portColors, portFallbackColor, stemPortColors, type ArriettyNodeData } from "./ArriettyNode";
import type { ArriettyEdgeData } from "./ArriettyEdge";
import { analyzeConnection } from "./studio-connection-logic";
import type { ActiveConnection } from "./studio-ui";
import type { BoundRunArtifact, CatalogNodeType, FieldSpec, GraphNode, GraphSpec } from "./studio-types";
import type { NodeTelemetry } from "./studio-node-telemetry";
import { edgeId, formatValue } from "./studio-utils";
import { buildTrainingPreflight } from "./studio-preflight";
import { workflowStage, type EdgePathStyle, type WorkflowStage } from "./WorkflowCanvasToolbar";
import { isInspectorOnlyNodeField, visibleNodeFields } from "./studio-node-fields";
import { nodeInstanceTitle } from "./studio-node-title";
import type { NodeControlAction } from "./studio-node-controls";

type ValidateArgs = {
  connection: Connection | Edge;
  graph: GraphSpec;
  graphNodeMap: Map<string, GraphNode>;
  nodeTypeMap: Map<string, CatalogNodeType>;
};

type BuildNodesArgs = {
  graph: GraphSpec;
  nodeTypeMap: Map<string, CatalogNodeType>;
  selectedNodeId: string | null;
  expandAllNodes?: boolean;
  fullHeightNodes?: boolean;
  activeConnection: ActiveConnection;
  activeRunNodeId?: string | null;
  runStageLabel?: string;
  telemetryByNode?: Record<string, NodeTelemetry>;
  latestRunIdByNode?: ReadonlyMap<string, string>;
  comparisonSamplesByNode?: ReadonlyMap<string, BoundRunArtifact[]>;
  comparisonRunningByNode?: ReadonlySet<string>;
  focusedNodeIds?: Set<string> | null;
  collapsedStages?: Set<WorkflowStage>;
  onRunComparison?: (nodeId: string) => void;
  onToggleControl?: (nodeId: string, action: NodeControlAction) => void;
  onSetOptionalPortsHidden?: (nodeId: string, hidden: boolean) => void;
  onDelete: (nodeId: string) => void;
  onParamChange: (nodeId: string, field: FieldSpec, rawValue: unknown) => void;
};

export function summarizeNode(
  nodeId: string,
  graphNodeMap: Map<string, GraphNode>,
  nodeTypeMap: Map<string, CatalogNodeType>,
): string {
  const node = graphNodeMap.get(nodeId);
  if (!node) {
    return "";
  }
  const nodeType = nodeTypeMap.get(node.type);
  const requestedSummaryKeys = new Set(nodeType?.summary_fields || []);
  const fields = visibleNodeFields(node, nodeType)
    .filter((field) => requestedSummaryKeys.has(field.key) && !isInspectorOnlyNodeField(node.type, field));
  const summaryFields = node.type === "model_optimization"
    ? fields.filter((field) => node.params[field.key] !== field.default)
    : fields;
  const parts = summaryFields.slice(0, 3)
    .map((field) => {
      const value = node.params[field.key];
      return value === undefined || value === null || value === ""
        ? null
        : `${field.label}: ${formatValue(value)}`;
    })
    .filter(Boolean);
  // Descriptions live in the selection-driven inspector. Canvas nodes retain
  // only concise configured values so hovering never reveals or reflows detail.
  return parts.join(" · ");
}

export function defaultParamsForType(nodeType: CatalogNodeType): Record<string, unknown> {
  const params: Record<string, unknown> = {};
  for (const field of nodeType.fields || []) {
    params[field.key] = field.default;
  }
  return params;
}

export function createNodeDraft(
  graph: GraphSpec,
  nodeType: CatalogNodeType,
  position?: { x: number; y: number },
): GraphNode {
  const baseId = nodeType.type.replace(/_/g, "-");
  let index = 1;
  while (graph.nodes.some((node) => node.id === `${baseId}-${index}`)) {
    index += 1;
  }
  const siblings = graph.nodes.filter((node) => node.type === nodeType.type).length;
  const base = nodeType.canvas || { x: 300, y: 300 };
  return {
    id: `${baseId}-${index}`,
    type: nodeType.type,
    params: defaultParamsForType(nodeType),
    position: position || { x: base.x + siblings * 40, y: base.y + siblings * 40 },
  };
}

export function validateConnection({
  connection,
  graph,
  graphNodeMap,
  nodeTypeMap,
}: ValidateArgs): { ok: boolean; reason?: string } {
  const analysis = analyzeConnection({
    connection,
    graph,
    graphNodeMap,
    nodeTypeMap,
  });
  return { ok: analysis.ok, reason: analysis.reason };
}

export function buildFlowNodes({
  graph,
  nodeTypeMap,
  selectedNodeId,
  expandAllNodes = false,
  fullHeightNodes = false,
  activeConnection,
  activeRunNodeId,
  runStageLabel,
  telemetryByNode = {},
  latestRunIdByNode,
  comparisonSamplesByNode,
  comparisonRunningByNode,
  focusedNodeIds = null,
  collapsedStages = new Set(),
  onRunComparison,
  onToggleControl,
  onSetOptionalPortsHidden,
  onDelete,
  onParamChange,
}: BuildNodesArgs): Node<ArriettyNodeData>[] {
  const graphNodeMap = new Map(graph.nodes.map((node) => [node.id, node]));
  const durations = new Map<string, number>();
  const inputEdgeCounts = new Map<string, number>();
  const outputEdgeCounts = new Map<string, number>();
  for (const edge of graph.edges) {
    const source = graphNodeMap.get(edge.source);
    if (source && !source.hidden_fields?.includes("duration_seconds")) {
      const seconds = Number(source.params.duration_seconds);
      // A model-specific sampler overrides the generic prompt duration.
      if (Number.isFinite(seconds) && seconds > 0 && (source.type !== "generation_prompt" || !durations.has(edge.target))) {
        durations.set(edge.target, seconds);
      }
    }
    const inputKey = `${edge.target}\u0000${edge.target_port}`;
    const outputKey = `${edge.source}\u0000${edge.source_port}`;
    inputEdgeCounts.set(inputKey, (inputEdgeCounts.get(inputKey) || 0) + 1);
    outputEdgeCounts.set(outputKey, (outputEdgeCounts.get(outputKey) || 0) + 1);
  }
  return graph.nodes.map((node) => {
    const nodeType = nodeTypeMap.get(node.type);
    const configuredFields = visibleNodeFields(node, nodeType)
      .filter((field) => !isInspectorOnlyNodeField(node.type, field));
    const summaryKeys = new Set(nodeType?.summary_fields || []);
    if (node.type === "runtime_acestep") {
      for (const key of ["epochs", "batch_size"]) summaryKeys.add(key);
    }
    const basicFields = summaryKeys.size
      ? configuredFields.filter((field) => summaryKeys.has(field.key) || field.required)
      : configuredFields.slice(0, 3);
    if (node.type === "runtime_acestep") {
      const priorities = ["epochs", "batch_size"];
      const priority = (field: FieldSpec) => {
        const index = priorities.indexOf(field.key);
        return index < 0 ? priorities.length : index;
      };
      basicFields.sort((left, right) => priority(left) - priority(right));
    }
    const basicKeys = new Set(basicFields.map((field) => field.key));
    const isSelected = selectedNodeId === node.id;
    const originNode = activeConnection?.nodeId === node.id;

    const baseInputs = [...(nodeType?.inputs || [])];
    if (node.type === "audio_stem_mixer") {
      const existingInputKeys = new Set(baseInputs.map((port) => port.key));
      const dynamicAux = new Set<string>();
      for (const edge of graph.edges) {
        if (edge.target === node.id && edge.target_port && /^aux_[1-9]\d*$/.test(edge.target_port)) {
          dynamicAux.add(edge.target_port);
        }
      }
      for (const paramKey of Object.keys(node.params || {})) {
        const match = paramKey.match(/^(aux_[1-9]\d*)_(?:gain_db|pan|mute|solo|invert_phase)$/);
        if (match) dynamicAux.add(match[1]);
      }
      for (const auxKey of Array.from(dynamicAux).sort()) {
        if (!existingInputKeys.has(auxKey)) {
          const suffix = auxKey.slice(4);
          baseInputs.push({ key: auxKey, label: `Aux ${suffix}`, kind: "audio", required: false });
          existingInputKeys.add(auxKey);
        }
      }
    }

    const inputs = baseInputs.map((port) => {
      const connectedCount = inputEdgeCounts.get(`${node.id}\u0000${port.key}`) || 0;
      const connected = connectedCount > 0;
      const active =
        activeConnection?.handleType === "target" &&
        activeConnection.nodeId === node.id &&
        activeConnection.handleId === port.key;
      const compatible = Boolean(
        activeConnection?.handleType === "source" &&
          analyzeConnection({
            connection: {
              source: activeConnection.nodeId,
              sourceHandle: activeConnection.handleId,
              target: node.id,
              targetHandle: port.key,
            },
            graph,
            graphNodeMap,
            nodeTypeMap,
          }).semanticCompatible,
      );
      return {
        ...port,
        connected,
        connectedCount,
        active,
        compatible,
        dimmed: Boolean(activeConnection) && !active && !compatible,
      };
    });

    const outputs = (nodeType?.outputs || []).map((port) => {
      const connectedCount = outputEdgeCounts.get(`${node.id}\u0000${port.key}`) || 0;
      const connected = connectedCount > 0;
      const active =
        activeConnection?.handleType === "source" &&
        activeConnection.nodeId === node.id &&
        activeConnection.handleId === port.key;
      const compatible = Boolean(
        activeConnection?.handleType === "target" &&
          analyzeConnection({
            connection: {
              source: node.id,
              sourceHandle: port.key,
              target: activeConnection.nodeId,
              targetHandle: activeConnection.handleId,
            },
            graph,
            graphNodeMap,
            nodeTypeMap,
          }).semanticCompatible,
      );
      return {
        ...port,
        connected,
        connectedCount,
        active,
        compatible,
        dimmed: Boolean(activeConnection) && !active && !compatible,
      };
    });

    const connectionCompatible = inputs.some((port) => port.compatible) || outputs.some((port) => port.compatible);

    return {
      id: node.id,
      type: "arrietty",
      position: node.position,
      selected: isSelected,
      dragging: node.dragging,
      measured: node.measured,
      width: node.width,
      height: node.height,
      data: {
        id: node.id,
        title: nodeInstanceTitle(node, nodeType),
        description: nodeType?.description || "",
        category: nodeType?.category || "neutral",
        summary: summarizeNode(node.id, graphNodeMap, nodeTypeMap),
        styleTone: node.type.startsWith("trainer_")
          ? "trainer"
          : (nodeType?.outputs?.length || 0) === 0
              || node.type.startsWith("inference_")
              || nodeType?.role === "inference_sink"
              || nodeType?.role === "training_sink"
            ? "terminal"
            : "default",
        selected: isSelected,
        expandAllNodes,
        fullHeightNodes,
        connectionOrigin: originNode,
        connectionCompatible,
        connectionMuted: Boolean(activeConnection) && !originNode && !connectionCompatible,
        focusMuted: Boolean(focusedNodeIds && !focusedNodeIds.has(node.id)),
        runActive: activeRunNodeId === node.id,
        runStageLabel: activeRunNodeId === node.id ? runStageLabel : undefined,
        nodeType: node.type,
        telemetry: telemetryByNode[node.id],
        latestRunId: latestRunIdByNode?.get(node.id) ?? null,
        targetDuration: durations.get(node.id),
        hiddenFields: node.hidden_fields,
        comparisonSamples:
          node.type.startsWith("inference_") ||
          node.type === "audio_stem_mixer" ||
          node.type === "audio_postprocess" ||
          node.type === "audio_inspector" ||
          node.type === "audio_source" ||
          node.type === "audio_eq" ||
          node.type === "audio_dynamics" ||
          node.type === "audio_time_pitch" ||
          node.type === "audio_edit_stitch" ||
          node.type === "audio_mid_side" ||
          node.type === "audio_export_bundle"
            ? comparisonSamplesByNode?.get(node.id) ?? []
            : undefined,
        comparisonRunning: node.type.startsWith("inference_") ? Boolean(comparisonRunningByNode?.has(node.id)) : undefined,
        inputs,
        outputs,
        fields: basicFields,
        advancedFields: configuredFields.filter((field) => !basicKeys.has(field.key)),
        preflightItems: node.type === "training_preflight" ? buildTrainingPreflight(graph, nodeTypeMap) : undefined,
        params: node.params,
        controlState: node.control_state || "active",
        controlSupport: nodeType?.control,
        hideUnusedOptionalPorts: node.hide_unused_optional_ports,
        onToggleControl,
        onSetOptionalPortsHidden,
        onDelete,
        onParamChange: (field, rawValue) => onParamChange(node.id, field, rawValue),
        onRunComparison: node.type.startsWith("inference_") ? () => onRunComparison?.(node.id) : undefined,
      },
      draggable: true,
      hidden: collapsedStages.has(workflowStage(nodeType)),
    };
  });
}

export function buildFlowEdges(
  graph: GraphSpec,
  {
    selectedEdgeId = null,
    selectedNodeId = null,
    activeRunNodeId = null,
    nodeTypeMap,
    isStressGraph = false,
    onDeleteEdge,
    pathStyle = "curve",
  }: {
    selectedEdgeId?: string | null;
    selectedNodeId?: string | null;
    activeRunNodeId?: string | null;
    nodeTypeMap?: Map<string, CatalogNodeType>;
    isStressGraph?: boolean;
    onDeleteEdge?: (edgeId: string) => void;
    pathStyle?: EdgePathStyle;
  } = {},
): Edge[] {
  const graphNodeMap = new Map(graph.nodes.map((node) => [node.id, node]));
  const hasSelectionContext = Boolean(selectedEdgeId || selectedNodeId);
  return graph.edges.map((edge) => {
    const id = edgeId(edge);
    const selected = id === selectedEdgeId;
    const sourceNode = graphNodeMap.get(edge.source);
    const sourceType = sourceNode ? nodeTypeMap?.get(sourceNode.type) : undefined;
    const sourcePortSpec = sourceType?.outputs?.find((port) => port.key === edge.source_port);
    const portKind = sourcePortSpec?.kind || edge.source_port;
    const stemKey = stemPortColors[edge.source_port]
      ? edge.source_port
      : stemPortColors[edge.target_port]
        ? edge.target_port
        : undefined;
    const matchedPortColor = (stemKey ? stemPortColors[stemKey] : undefined) || portColors[portKind] || portColors[edge.source_port];
    const portColor = matchedPortColor || (nodeTypeMap ? portFallbackColor : undefined);
    const isHighlighted = Boolean(selectedNodeId && (edge.source === selectedNodeId || edge.target === selectedNodeId));
    const isActiveBranch = Boolean(activeRunNodeId && (edge.source === activeRunNodeId || edge.target === activeRunNodeId));
    const isMuted = hasSelectionContext && !selected && !isHighlighted && !isActiveBranch;
    const edgeData: ArriettyEdgeData = {
      pathStyle,
      portColor,
      portKind,
      ...(stemKey ? { stemLabel: stemKey } : {}),
      isSelected: selected,
      isHighlighted,
      isActiveBranch,
      isMuted,
      simplified: isStressGraph,
      ...(onDeleteEdge ? { onDelete: () => onDeleteEdge(id) } : {}),
    };
    return {
      id,
      source: edge.source,
      sourceHandle: edge.source_port,
      target: edge.target,
      targetHandle: edge.target_port,
      type: "arrietty",
      selected,
      data: edgeData,
      style: {
        stroke: selected ? "var(--brass, var(--text))" : "var(--edge-stroke)",
        strokeWidth: selected ? 3.2 : isHighlighted || isActiveBranch ? 2.5 : 2.1,
      },
      animated: false,
    };
  });
}
