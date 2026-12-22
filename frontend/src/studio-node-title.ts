import type { CatalogNodeType, GraphNode } from "./studio-types";

export function nodeInstanceTitle(node: GraphNode, nodeType?: CatalogNodeType | null): string {
  const title = nodeType?.title || node.type;
  if (!node.type.startsWith("inference_") || !nodeType) return title;

  const comparison = nodeType.fields?.find((field) => field.key === "compare_base");
  if ((node.params.compare_base ?? comparison?.default) !== false || !comparison?.label.startsWith("Compare ")) return title;

  const suffix = ` ${comparison.label.slice("Compare ".length)} Comparison`;
  return title.endsWith(suffix) ? `${title.slice(0, -suffix.length)} Inference` : title;
}
