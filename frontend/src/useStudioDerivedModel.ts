import { useCallback, useMemo } from "react";
import type { ReactFlowInstance } from "@xyflow/react";
import type { GraphCatalog, GraphSpec, RunRecord } from "./studio-types";
import {
  catColors,
  groupByCategory,
  groupByModel,
  modelGroupColors,
  type SidebarGrouping,
} from "./studio-ui";
import { matchesNodeQuery } from "./studio-utils";
import { isTwoColumnFanIn } from "./studio-layout";
import { canvasFitOptions } from "./studio-viewport";
import { workflowBinding } from "./studio-review-bindings";

type DerivedModelArgs = {
  catalog: GraphCatalog;
  graph: GraphSpec;
  runs: RunRecord[];
  selectedRunId: string | null;
  workflowId?: string;
  sidebarQuery: string;
  sidebarGrouping: SidebarGrouping;
  reactFlow: ReactFlowInstance;
};

export function useStudioDerivedModel(args: DerivedModelArgs) {
  const visibleNodeTypes = useMemo(
    () => args.catalog.node_types.filter((nodeType) => !nodeType.ui_hidden),
    [args.catalog.node_types],
  );
  const nodeTypeMap = useMemo(
    () => new Map(args.catalog.node_types.map((nodeType) => [nodeType.type, nodeType])),
    [args.catalog.node_types],
  );
  const graphNodeMap = useMemo(
    () => new Map(args.graph.nodes.map((node) => [node.id, node])),
    [args.graph.nodes],
  );
  const selectedRun = useMemo(() => {
    const binding = workflowBinding(args.graph, null);
    const workflowRuns = args.runs.filter((run) => run.workflow_id && args.workflowId
      ? run.workflow_id === args.workflowId : String(run.workflow_name || run.project_name || "").trim() === binding);
    return workflowRuns.find((run) => run.run_id === args.selectedRunId) || workflowRuns[0] || null;
  }, [args.runs, args.selectedRunId, args.graph.name, args.workflowId]);
  const sidebarGroups = useMemo(() => {
    const filtered = args.sidebarQuery.trim()
      ? visibleNodeTypes.filter((nodeType) => matchesNodeQuery(nodeType, args.sidebarQuery))
      : visibleNodeTypes;
    return args.sidebarGrouping === "model"
      ? groupByModel(filtered, args.catalog.node_types)
      : groupByCategory(filtered, args.catalog.node_types);
  }, [args.sidebarGrouping, args.sidebarQuery, args.catalog.node_types, visibleNodeTypes]);
  const sidebarGroupColors = args.sidebarGrouping === "model" ? modelGroupColors : catColors;
  const extraFitPadding = args.graph.nodes.length <= 9 && isTwoColumnFanIn(args.graph);
  const scheduleFitView = useCallback(() => {
    window.requestAnimationFrame(() => {
      window.requestAnimationFrame(() => args.reactFlow.fitView(canvasFitOptions(extraFitPadding)));
    });
  }, [args.reactFlow, extraFitPadding]);
  return { visibleNodeTypes, nodeTypeMap, graphNodeMap, selectedRun, sidebarGroups, sidebarGroupColors, scheduleFitView };
}
