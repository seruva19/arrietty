import type { CatalogNodeType, FieldSpec, GraphNode } from "./studio-types";

const EVALUATION_COVERAGE_WIDGET_FIELDS = new Set([
  "selected_run_id",
  "selected_execution_id",
  "group_by",
  "confidence_percent",
  "resamples",
  "seed",
  "min_samples",
]);

export function isInspectorOnlyNodeField(nodeType: string, field: FieldSpec): boolean {
  if (nodeType === "audio_stem_mixer" && field.section?.endsWith(" Bus")) return true;
  if (nodeType === "cross_run_comparison" && field.key === "selected_run_ids") return true;
  return nodeType === "evaluation_coverage_report" && EVALUATION_COVERAGE_WIDGET_FIELDS.has(field.key);
}

export function visibleNodeFields(node: GraphNode, nodeType?: CatalogNodeType | null): FieldSpec[] {
  const hidden = new Set(node.hidden_fields || []);
  if (node.type === "graph_if_switch" && node.params.metric !== "selector") hidden.add("selector_value");
  return (nodeType?.fields || []).filter((field) => !hidden.has(field.key));
}
