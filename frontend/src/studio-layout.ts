import type { CatalogNodeType, GraphNode, GraphSpec } from "./studio-types";
import { CATEGORY_ORDER, TYPE_ORDER } from "./studio-layout-order";
import { isInspectorOnlyNodeField, visibleNodeFields } from "./studio-node-fields";

export type LayoutDensity = "regular" | "compact";
export type LayoutMode = "balanced" | "flow" | "compact" | "topdown";

const DEFAULT_WIDTH = 296;
const MAX_PLAUSIBLE_WIDTH = 720;
const MAX_PLAUSIBLE_HEIGHT = 1200;
export const INLINE_PARAMETERS_MAX_HEIGHT = 180;

type LayoutNodeSize = { width: number; height: number };

function positiveDimension(value: number | undefined): number | null {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}
function nodeRank(node: GraphNode, nodeTypeMap: Map<string, CatalogNodeType>): number {
  const direct = TYPE_ORDER[node.type];
  if (direct !== undefined) {
    return direct;
  }
  const nodeType = nodeTypeMap.get(node.type);
  const categoryRank = CATEGORY_ORDER[nodeType?.category || ""] ?? 999;
  return categoryRank * 100;
}

function visibleCanvasFieldSummary(
  node: GraphNode,
  nodeType: CatalogNodeType | undefined,
): { totalCount: number; basicCount: number; hasAdvanced: boolean; multilineBasicCount: number } {
  const configuredFields = visibleNodeFields(node, nodeType)
    .filter((field) => !isInspectorOnlyNodeField(node.type, field));
  const summaryKeys = new Set(nodeType?.summary_fields || []);
  if (node.type === "runtime_acestep") {
    summaryKeys.add("epochs");
    summaryKeys.add("batch_size");
  }
  const basicFields = summaryKeys.size
    ? configuredFields.filter((field) => summaryKeys.has(field.key) || field.required)
    : configuredFields.slice(0, 3);
  const shownFields = basicFields.length ? basicFields : configuredFields;
  const multilineBasicCount = shownFields.filter((field) =>
    field.kind === "multiline" || (field.key === "target_modules" && field.kind === "string"),
  ).length;
  return {
    totalCount: configuredFields.length,
    basicCount: shownFields.length,
    hasAdvanced: basicFields.length > 0 && configuredFields.length > basicFields.length,
    multilineBasicCount,
  };
}

function estimateHeight(
  node: GraphNode,
  nodeTypeMap: Map<string, CatalogNodeType>,
  density: LayoutDensity,
  expanded = true,
  fullHeight = false,
): number {
  const rawMeasuredHeight = positiveDimension(node.measured?.height) ?? positiveDimension(node.height);
  const measuredHeight = rawMeasuredHeight ? Math.min(rawMeasuredHeight, fullHeight ? 3200 : MAX_PLAUSIBLE_HEIGHT) : null;
  const nodeType = nodeTypeMap.get(node.type);
  const portRows = Math.max(nodeType?.inputs?.length ?? 0, nodeType?.outputs?.length ?? 0);
  const hasSummary = Boolean(nodeType?.summary_fields?.length || nodeType?.description);
  let estimatedHeight = density === "compact"
    ? 84 + portRows * 20 + (hasSummary ? 32 : 0)
    : 94 + portRows * 22 + (hasSummary ? 38 : 0);
  const fieldSummary = visibleCanvasFieldSummary(node, nodeType);
  if (node.type.startsWith("inference_") && node.type !== "inference_folkrnn") estimatedHeight += 90;
  if (!expanded && fieldSummary.totalCount) estimatedHeight += 24;
  if (expanded && fieldSummary.totalCount) {
    if (fullHeight) {
      const visibleFieldsHeight = 14
        + fieldSummary.basicCount * 58
        + fieldSummary.multilineBasicCount * 42
        + (fieldSummary.hasAdvanced ? 36 : 0);
      // Even a single required field needs its label, validation and control chrome.
      const inlineHeight = Math.min(INLINE_PARAMETERS_MAX_HEIGHT, 12 + fieldSummary.totalCount * 72);
      estimatedHeight += Math.max(inlineHeight, visibleFieldsHeight);
      if (nodeType?.fields?.some(field => field.required && !node.params[field.key])) estimatedHeight += 24;
    } else {
      const fieldsHeight = 12 + fieldSummary.totalCount * 72;
      estimatedHeight += Math.min(INLINE_PARAMETERS_MAX_HEIGHT, fieldsHeight);
    }
  }
  if (!measuredHeight) {
    return estimatedHeight;
  }
  // Respect individually expanded nodes even with the global switch off.
  return Math.max(measuredHeight, estimatedHeight);
}

function estimateWidth(node: GraphNode): number {
  const rawMeasuredWidth = positiveDimension(node.measured?.width) ?? positiveDimension(node.width);
  const measuredWidth = rawMeasuredWidth ? Math.min(rawMeasuredWidth, MAX_PLAUSIBLE_WIDTH) : null;
  // Selected nodes and smart nodes can be much wider than an overview card.
  // Honor that footprint while rejecting corrupted multi-thousand-pixel stale
  // measurements that would make a restored graph effectively unnavigable.
  return Math.max(DEFAULT_WIDTH, measuredWidth || 0);
}

export function estimateLayoutNodeSize(
  node: GraphNode,
  nodeTypeMap: Map<string, CatalogNodeType>,
  density: LayoutDensity = "regular",
  expanded = true,
): LayoutNodeSize {
  return {
    width: estimateWidth(node),
    height: estimateHeight(node, nodeTypeMap, density, expanded),
  };
}

type Spacing = { gapX: number; gapY: number; expanded?: boolean; fullHeight?: boolean };
const spacing = { gapX: 32, gapY: 24 };

function footprint(node: GraphNode, types: Map<string, CatalogNodeType>, options: Spacing) {
  const type = types.get(node.type);
  const terminal = type && (!type.outputs?.length || type.role === "training_sink" || type.role === "inference_sink"
    || node.type.startsWith("trainer_") || node.type.startsWith("inference_"));
  return {
    ...node.position,
    width: positiveDimension(node.measured?.width) ?? Math.max(terminal ? 308 : DEFAULT_WIDTH, estimateWidth(node)),
    height: positiveDimension(node.measured?.height)
      ?? estimateHeight(node, types, "regular", options.expanded, options.fullHeight),
  };
}

// A move down can only encounter obstacles with a larger bottom. Visiting
// obstacles in top order makes one sweep sufficient, even for nested boxes.
function clearBelow(box: ReturnType<typeof footprint>, obstacles: ReturnType<typeof footprint>[], gap: Spacing) {
  for (const other of obstacles) {
    if (box.x < other.x + other.width + gap.gapX && other.x < box.x + box.width + gap.gapX
      && box.y < other.y + other.height + gap.gapY && other.y < box.y + box.height + gap.gapY) {
      box.y = other.y + other.height + gap.gapY;
    }
  }
  return box;
}

export function placeAddedNode(node: GraphNode, existing: GraphNode[], types: Map<string, CatalogNodeType>) {
  const options = { ...spacing, expanded: true, fullHeight: true };
  const obstacles = existing.map(n => footprint(n, types, options)).sort((a, b) => a.y - b.y);
  const target = footprint(node, types, options);
  const candidates = [target.x, ...obstacles.map(b => b.x + b.width + spacing.gapX)];
  const distance = (b: typeof target) => Math.hypot(b.x - target.x, b.y - target.y);
  const { x, y } = candidates.map(x => clearBelow({ ...target, x }, obstacles, options))
    .sort((a, b) => distance(a) - distance(b))[0];
  return { ...node, position: { x, y } };
}

export function resolveNodeOverlaps(nodes: GraphNode[], types: Map<string, CatalogNodeType>, options: Spacing = spacing) {
  const placed: ReturnType<typeof footprint>[] = [];
  const moves = new Map<string, number>();
  for (const node of [...nodes].sort((a, b) => a.position.y - b.position.y || a.position.x - b.position.x)) {
    const box = clearBelow(footprint(node, types, options), placed, options);
    if (box.y !== node.position.y) moves.set(node.id, box.y);
    placed.push(box);
    placed.sort((a, b) => a.y - b.y);
  }
  return moves.size ? nodes.map(n => moves.has(n.id)
    ? { ...n, position: { ...n.position, y: moves.get(n.id)! } } : n) : nodes;
}

function averageNeighborOrder(
  nodeId: string,
  neighbors: Map<string, Set<string>>,
  orderById: Map<string, number>,
): number | null {
  const orderedNeighbors = [...(neighbors.get(nodeId) || [])].filter((neighborId) => orderById.has(neighborId));
  if (!orderedNeighbors.length) {
    return null;
  }
  const total = orderedNeighbors.reduce((sum, neighborId) => sum + (orderById.get(neighborId) || 0), 0);
  return total / orderedNeighbors.length;
}

function fallbackNodeSorter(a: GraphNode, b: GraphNode, nodeTypeMap: Map<string, CatalogNodeType>): number {
  const rank = nodeRank(a, nodeTypeMap) - nodeRank(b, nodeTypeMap);
  if (rank !== 0) {
    return rank;
  }
  const categoryRank =
    (CATEGORY_ORDER[nodeTypeMap.get(a.type)?.category || ""] ?? 999) -
    (CATEGORY_ORDER[nodeTypeMap.get(b.type)?.category || ""] ?? 999);
  if (categoryRank !== 0) {
    return categoryRank;
  }
  const y = (a.position?.y ?? 0) - (b.position?.y ?? 0);
  if (y !== 0) {
    return y;
  }
  const x = (a.position?.x ?? 0) - (b.position?.x ?? 0);
  if (x !== 0) {
    return x;
  }
  return a.id.localeCompare(b.id);
}

export function layoutGraph(
  graph: GraphSpec,
  nodeTypeMap: Map<string, CatalogNodeType>,
  density: LayoutDensity = "regular",
  expanded = true,
  mode?: LayoutMode,
  fullHeight = false,
): GraphSpec {
  if (!graph.nodes.length) {
    return graph;
  }

  const effectiveMode: LayoutMode = mode ?? (density === "compact" ? "compact" : "flow");
  const effectiveDensity: LayoutDensity = effectiveMode === "compact" ? "compact" : density;

  if (effectiveMode === "flow" || effectiveMode === "compact") {
    const fanIn = layoutFanIn(graph, nodeTypeMap, effectiveDensity, expanded, fullHeight);
    if (fanIn) return fanIn;
  }
  const horizontalGap = effectiveDensity === "compact" ? 96 : 176;
  const verticalGap = effectiveDensity === "compact" ? 36 : 48;
  const startX = 112;
  const startY = 92;
  const nodeIndex = new Map(graph.nodes.map((node) => [node.id, node]));
  const incoming = new Map<string, Set<string>>();
  const outgoing = new Map<string, Set<string>>();

  for (const node of graph.nodes) {
    incoming.set(node.id, new Set());
    outgoing.set(node.id, new Set());
  }
  for (const edge of graph.edges) {
    if (!nodeIndex.has(edge.source) || !nodeIndex.has(edge.target)) {
      continue;
    }
    if (edge.source === edge.target) {
      continue;
    }
    incoming.get(edge.target)!.add(edge.source);
    outgoing.get(edge.source)!.add(edge.target);
  }

  const indegree = new Map<string, number>();
  for (const node of graph.nodes) {
    indegree.set(node.id, incoming.get(node.id)?.size || 0);
  }

  const ready = graph.nodes
    .filter((node) => (indegree.get(node.id) || 0) === 0)
    .sort((a, b) => fallbackNodeSorter(a, b, nodeTypeMap));
  const depth = new Map<string, number>();

  for (const node of ready) {
    depth.set(node.id, 0);
  }

  while (ready.length) {
    const current = ready.shift()!;
    const currentDepth = depth.get(current.id) || 0;
    const children = [...(outgoing.get(current.id) || [])]
      .map((nodeId) => nodeIndex.get(nodeId)!)
      .sort((a, b) => fallbackNodeSorter(a, b, nodeTypeMap));

    for (const child of children) {
      depth.set(child.id, Math.max(depth.get(child.id) || 0, currentDepth + 1));
      indegree.set(child.id, (indegree.get(child.id) || 0) - 1);
      if ((indegree.get(child.id) || 0) === 0) {
        ready.push(child);
        ready.sort((a, b) => fallbackNodeSorter(a, b, nodeTypeMap));
      }
    }
  }

  for (const node of graph.nodes) {
    if (!depth.has(node.id)) {
      const parentDepths = [...(incoming.get(node.id) || [])]
        .map((parentId) => depth.get(parentId))
        .filter((value): value is number => value !== undefined);
      depth.set(node.id, parentDepths.length ? Math.max(...parentDepths) + 1 : 0);
    }
  }

  // ALAP tight-edge layering: pull source nodes and short branches rightward so
  // each sits adjacent to its consumers instead of piling up in column 0 with
  // full-canvas diagonal wires. Strictly preserves depth[source] < depth[target].
  const maxLayer = Math.max(0, ...depth.values());
  if (maxLayer >= 2) {
    const reverseNodes = [...graph.nodes].sort((a, b) => (depth.get(b.id) || 0) - (depth.get(a.id) || 0));
    for (let pass = 0; pass < 3; pass += 1) {
      let changed = false;
      for (const node of reverseNodes) {
        const children = [...(outgoing.get(node.id) || [])];
        if (!children.length) continue;
        let minChildLayer = Infinity;
        for (const childId of children) {
          const childLayer = depth.get(childId);
          if (childLayer !== undefined && childLayer < minChildLayer) minChildLayer = childLayer;
        }
        if (!Number.isFinite(minChildLayer)) continue;
        const currentLayer = depth.get(node.id) || 0;
        const targetLayer = minChildLayer - 1;
        if (targetLayer > currentLayer) {
          depth.set(node.id, targetLayer);
          changed = true;
        }
      }
      if (!changed) break;
    }
    // Re-normalize layer indices so the leftmost occupied layer starts at 0.
    const minOccupied = Math.min(...depth.values());
    if (minOccupied > 0) {
      for (const [id, layer] of depth.entries()) {
        depth.set(id, layer - minOccupied);
      }
    }
  }

  const layers = new Map<number, GraphNode[]>();
  for (const node of graph.nodes) {
    const layer = depth.get(node.id) || 0;
    if (!layers.has(layer)) {
      layers.set(layer, []);
    }
    layers.get(layer)!.push(node);
  }

  const orderedLayers = [...layers.entries()].sort((a, b) => a[0] - b[0]);
  for (const [, nodes] of orderedLayers) {
    nodes.sort((a, b) => fallbackNodeSorter(a, b, nodeTypeMap));
  }

  // Give long edges a virtual vertex in every layer they traverse. Without
  // these vertices a source and target several columns apart cannot influence
  // the ordering between them, which creates avoidable edge braids.
  const expandedLayers = new Map<number, string[]>();
  const expandedIncoming = new Map<string, Set<string>>();
  const expandedOutgoing = new Map<string, Set<string>>();
  for (const [layer, nodes] of orderedLayers) {
    expandedLayers.set(layer, nodes.map((node) => node.id));
    for (const node of nodes) {
      expandedIncoming.set(node.id, new Set());
      expandedOutgoing.set(node.id, new Set());
    }
  }
  const connectExpanded = (source: string, target: string) => {
    expandedOutgoing.get(source)!.add(target);
    expandedIncoming.get(target)!.add(source);
  };
  graph.edges.forEach((edge, edgeIndex) => {
    const sourceDepth = depth.get(edge.source);
    const targetDepth = depth.get(edge.target);
    if (sourceDepth === undefined || targetDepth === undefined || targetDepth <= sourceDepth) return;
    let previous = edge.source;
    for (let layer = sourceDepth + 1; layer < targetDepth; layer += 1) {
      const dummyId = `\u0000edge:${edgeIndex}:${layer}`;
      expandedLayers.get(layer)?.push(dummyId);
      expandedIncoming.set(dummyId, new Set());
      expandedOutgoing.set(dummyId, new Set());
      connectExpanded(previous, dummyId);
      previous = dummyId;
    }
    connectExpanded(previous, edge.target);
  });
  const orderedExpandedLayers = [...expandedLayers.entries()].sort((a, b) => a[0] - b[0]);

  const expandedLayerOrder = () => {
    const order = new Map<string, number>();
    for (const [, ids] of orderedExpandedLayers) {
      ids.forEach((id, index) => order.set(id, index));
    }
    return order;
  };
  const expandedFallbackSorter = (aId: string, bId: string) => {
    const a = nodeIndex.get(aId);
    const b = nodeIndex.get(bId);
    if (a && b) return fallbackNodeSorter(a, b, nodeTypeMap);
    if (a) return -1;
    if (b) return 1;
    return aId.localeCompare(bId);
  };
  const reorderExpandedLayer = (
    ids: string[],
    neighbors: Map<string, Set<string>>,
    order: Map<string, number>,
  ) => {
    ids.sort((aId, bId) => {
      const aNeighborOrder = averageNeighborOrder(aId, neighbors, order);
      const bNeighborOrder = averageNeighborOrder(bId, neighbors, order);
      if (aNeighborOrder !== null && bNeighborOrder !== null && aNeighborOrder !== bNeighborOrder) {
        return aNeighborOrder - bNeighborOrder;
      }
      if (aNeighborOrder !== null && bNeighborOrder === null) return -1;
      if (aNeighborOrder === null && bNeighborOrder !== null) return 1;
      return expandedFallbackSorter(aId, bId);
    });
  };

  // Alternating barycentric sweeps substantially reduce crossings in branched
  // workflows while keeping ordering deterministic for disconnected nodes.
  for (let pass = 0; pass < 6; pass += 1) {
    let order = expandedLayerOrder();
    for (let layerIndex = 1; layerIndex < orderedExpandedLayers.length; layerIndex += 1) {
      reorderExpandedLayer(orderedExpandedLayers[layerIndex][1], expandedIncoming, order);
      order = expandedLayerOrder();
    }
    order = expandedLayerOrder();
    for (let layerIndex = orderedExpandedLayers.length - 2; layerIndex >= 0; layerIndex -= 1) {
      reorderExpandedLayer(orderedExpandedLayers[layerIndex][1], expandedOutgoing, order);
      order = expandedLayerOrder();
    }
  }
  const finalExpandedOrder = expandedLayerOrder();
  for (const [, nodes] of orderedLayers) {
    nodes.sort((a, b) => (finalExpandedOrder.get(a.id) || 0) - (finalExpandedOrder.get(b.id) || 0));
  }

  const positioned = new Map<string, GraphNode>();

  if (effectiveMode === "topdown") {
    const rowGap = 76;
    const sizes = new Map(graph.nodes.map(node => [node.id, footprint(node, nodeTypeMap, {
      ...spacing, expanded, fullHeight,
    })]));
    const averageAspect = [...sizes.values()].reduce((sum, size) =>
      sum + (size.height + rowGap) / (size.width + 56), 0) / sizes.size;
    const capacity = Math.max(4, Math.ceil(Math.sqrt(graph.nodes.length * averageAspect * 16 / 9)));
    const rows = orderedLayers.flatMap(([, nodes]) => {
      const count = Math.ceil(nodes.length / capacity);
      return Array.from({ length: count }, (_, i) =>
        nodes.slice(Math.round(i * nodes.length / count), Math.round((i + 1) * nodes.length / count)));
    });
    const nodeColGap = 56;
    const rowWidths = rows.map((nodes) => nodes.reduce(
      (total, node, index) => total + sizes.get(node.id)!.width + (index ? nodeColGap : 0),
      0,
    ));
    const widestRow = Math.max(...rowWidths, DEFAULT_WIDTH);
    let yCursor = startY;
    rows.forEach((nodes, layerIndex) => {
      let xCursor = startX + (widestRow - rowWidths[layerIndex]) / 2;
      let maxRowHeight = 0;
      nodes.forEach((node) => {
        const { width, height } = sizes.get(node.id)!;
        maxRowHeight = Math.max(maxRowHeight, height);
        positioned.set(node.id, { ...node, position: { x: xCursor, y: yCursor } });
        xCursor += width + nodeColGap;
      });
      yCursor += maxRowHeight + rowGap;
    });
  } else if (effectiveMode === "balanced" || graph.nodes.length >= 12) {
    // Height-aware widescreen (16:9) sub-column packing + neighbor-aligned Y compaction.
    const balancedHorizGap = effectiveMode === "balanced" ? 116 : horizontalGap;
    const subColGap = 56;
    const balancedVertGap = effectiveMode === "compact" ? 24 : 28;
    const heightById = new Map<string, number>();
    const widthById = new Map<string, number>();
    let totalArea = 0;
    for (const node of graph.nodes) {
      const h = estimateHeight(node, nodeTypeMap, effectiveDensity, expanded, fullHeight);
      const w = estimateWidth(node);
      heightById.set(node.id, h);
      widthById.set(node.id, w);
      totalArea += (w + subColGap) * (h + balancedVertGap);
    }
    const targetColHeight = Math.max(640, Math.sqrt(totalArea / 1.8));

    const columns: Array<{ nodes: GraphNode[]; isSubCol: boolean }> = [];
    orderedLayers.forEach(([, nodes]) => {
      const layerHeight = nodes.reduce((sum, node, idx) => sum + (heightById.get(node.id) || 120) + (idx ? balancedVertGap : 0), 0);
      if (nodes.length <= 1 || layerHeight <= targetColHeight * 1.15) {
        columns.push({ nodes, isSubCol: false });
        return;
      }
      const colCount = Math.min(nodes.length, Math.max(2, Math.ceil(layerHeight / targetColHeight)));
      const idealSliceHeight = layerHeight / colCount;
      let cursor = 0;
      for (let colIdx = 0; colIdx < colCount && cursor < nodes.length; colIdx += 1) {
        const remainingCols = colCount - colIdx;
        const slice: GraphNode[] = [];
        let sliceHeight = 0;
        while (cursor < nodes.length) {
          const remainingNodes = nodes.length - cursor;
          const nextHeight = heightById.get(nodes[cursor].id) || 120;
          const projected = sliceHeight + (slice.length ? balancedVertGap : 0) + nextHeight;
          if (slice.length > 0 && remainingCols > 1 && projected > idealSliceHeight * 1.08 && remainingNodes >= remainingCols - 1) {
            break;
          }
          slice.push(nodes[cursor]);
          sliceHeight = projected;
          cursor += 1;
          if (remainingCols > 1 && nodes.length - cursor < remainingCols - 1) {
            break;
          }
        }
        if (slice.length) {
          columns.push({ nodes: slice, isSubCol: colIdx < colCount - 1 && cursor < nodes.length });
        }
      }
    });

    const colX: number[] = [];
    let xCursor = startX;
    columns.forEach(({ nodes, isSubCol }) => {
      colX.push(xCursor);
      const maxWidth = Math.max(...nodes.map((node) => widthById.get(node.id) || DEFAULT_WIDTH), DEFAULT_WIDTH);
      xCursor += maxWidth + (isSubCol ? subColGap : balancedHorizGap);
    });

    // Initial compact vertical stack per column, centered around the median column height.
    const yById = new Map<string, number>();
    const colHeights = columns.map(({ nodes }) => nodes.reduce(
      (sum, node, idx) => sum + (heightById.get(node.id) || 120) + (idx ? balancedVertGap : 0),
      0,
    ));
    const tallestCol = Math.max(...colHeights, 0);
    columns.forEach(({ nodes }, colIdx) => {
      let y = startY + (tallestCol - colHeights[colIdx]) / 2;
      for (const node of nodes) {
        yById.set(node.id, y);
        y += (heightById.get(node.id) || 120) + balancedVertGap;
      }
    });

    const alignColumnToNeighbors = (nodes: GraphNode[], neighborsMap: Map<string, Set<string>>, allowedNeighbors: Set<string>) => {
      if (!nodes.length) return;
      const desired = nodes.map((node) => {
        const h = heightById.get(node.id) || 120;
        const neighborCenters: number[] = [];
        for (const neighborId of neighborsMap.get(node.id) || []) {
          if (!allowedNeighbors.has(neighborId)) continue;
          const ny = yById.get(neighborId);
          if (ny === undefined) continue;
          neighborCenters.push(ny + (heightById.get(neighborId) || 120) / 2);
        }
        if (!neighborCenters.length) return null;
        neighborCenters.sort((a, b) => a - b);
        const mid = Math.floor(neighborCenters.length / 2);
        const medianCenter = neighborCenters.length % 2
          ? neighborCenters[mid]
          : (neighborCenters[mid - 1] + neighborCenters[mid]) / 2;
        return medianCenter - h / 2;
      });
      if (desired.every((value) => value === null)) return;

      // Forward collision-free sweep (push down) + backward sweep (pull up) averaged.
      const down = new Array<number>(nodes.length);
      for (let i = 0; i < nodes.length; i += 1) {
        const prevBottom = i > 0 ? down[i - 1] + (heightById.get(nodes[i - 1].id) || 120) + balancedVertGap : -Infinity;
        const target = desired[i] ?? (i > 0 ? prevBottom : (yById.get(nodes[i].id) || startY));
        down[i] = Math.max(prevBottom, target);
      }
      const up = new Array<number>(nodes.length);
      for (let i = nodes.length - 1; i >= 0; i -= 1) {
        const h = heightById.get(nodes[i].id) || 120;
        const nextTop = i < nodes.length - 1 ? up[i + 1] - balancedVertGap - h : Infinity;
        const target = desired[i] ?? (i < nodes.length - 1 ? nextTop : down[i]);
        up[i] = Math.min(nextTop, target);
      }
      const merged = nodes.map((_, i) => (down[i] + up[i]) / 2);
      // Final strict collision-free enforcement.
      for (let i = 1; i < nodes.length; i += 1) {
        const minTop = merged[i - 1] + (heightById.get(nodes[i - 1].id) || 120) + balancedVertGap;
        if (merged[i] < minTop) merged[i] = minTop;
      }
      nodes.forEach((node, i) => yById.set(node.id, merged[i]));
    };

    // Forward pass (align children to parents) + backward pass (align sources to consumers).
    const seenLeft = new Set<string>();
    for (let colIdx = 0; colIdx < columns.length; colIdx += 1) {
      if (colIdx > 0) alignColumnToNeighbors(columns[colIdx].nodes, incoming, seenLeft);
      columns[colIdx].nodes.forEach((node) => seenLeft.add(node.id));
    }
    const seenRight = new Set<string>();
    for (let colIdx = columns.length - 1; colIdx >= 0; colIdx -= 1) {
      if (colIdx < columns.length - 1) alignColumnToNeighbors(columns[colIdx].nodes, outgoing, seenRight);
      columns[colIdx].nodes.forEach((node) => seenRight.add(node.id));
    }

    const minY = Math.min(...yById.values());
    const yOffset = Number.isFinite(minY) ? startY - minY : 0;
    columns.forEach(({ nodes }, colIdx) => {
      const x = colX[colIdx];
      nodes.forEach((node) => {
        positioned.set(node.id, {
          ...node,
          position: { x, y: Math.round((yById.get(node.id) ?? startY) + yOffset) },
        });
      });
    });
  } else {
    const layerHeights = orderedLayers.map(([, nodes]) => nodes.reduce(
      (total, node, index) => total + estimateHeight(node, nodeTypeMap, effectiveDensity, expanded, fullHeight) + (index ? verticalGap : 0),
      0,
    ));
    const tallestLayer = Math.max(...layerHeights);
    let xCursor = startX;

    orderedLayers.forEach(([, nodes], layerIndex) => {
      const maxWidth = Math.max(...nodes.map((node) => estimateWidth(node)), DEFAULT_WIDTH);
      let yCursor = startY + (tallestLayer - layerHeights[layerIndex]) / 2;

      nodes.forEach((node) => {
        const height = estimateHeight(node, nodeTypeMap, effectiveDensity, expanded, fullHeight);
        positioned.set(node.id, {
          ...node,
          position: {
            x: xCursor,
            y: yCursor,
          },
        });
        yCursor += height + verticalGap;
      });

      xCursor += maxWidth + horizontalGap;
    });
  }

  return {
    ...graph,
    nodes: graph.nodes.map((node) => positioned.get(node.id) || node),
  };
}

const ACE_XL_COLUMNS = [
  ["dataset-source", "model", "runtime"],
  ["dataset-validator", "lora", "training-log"],
  ["caption-policy", "adapter-targeting", "model-assets"],
  ["clip-window", "optimizer", "model-optimization", "precompute-cache", "recipe"],
  ["scheduler", "checkpointing", "guidance", "timestep", "dataloader", "training-preflight"],
  ["trainer"],
  ["adapter-quality", "training-monitor", "sample-plan"],
  ["artifact-output", "sample-output"],
  ["checkpoint-stack"],
  ["inference-adapter-quality", "generation-prompt", "checkpoint-audio-evaluator"],
  ["inference", "audio-quality"],
  ["sample-stack"],
] as const;

const ACE_XL_STAGE_ANCHORS = [
  ["dataset-source", "Dataset"],
  ["lora", "Model and preparation"],
  ["trainer", "Training"],
  ["adapter-quality", "Results"],
] as const;

export function isAceXlTrainingGraph(graph: GraphSpec): boolean {
  return graph.nodes.some((node) => node.id === "trainer" && node.type === "trainer_acestep")
    && graph.nodes.some((node) => node.id === "model" && node.type === "model_acestep"
      && node.params.model_variant === "xl_base");
}

export function aceXlStageHeadings(graph: GraphSpec) {
  if (!isAceXlTrainingGraph(graph)) return [];
  const topY = Math.min(...graph.nodes.map((candidate) => candidate.position.y));
  return ACE_XL_STAGE_ANCHORS.flatMap(([id, label]) => {
    const node = graph.nodes.find((candidate) => candidate.id === id);
    return node ? [{ id, label, position: { x: node.position.x, y: topY } }] : [];
  });
}

function layoutAceXlTraining(graph: GraphSpec, types: Map<string, CatalogNodeType>, fullHeight = false): GraphSpec | null {
  if (!isAceXlTrainingGraph(graph)) return null;
  const byId = new Map(graph.nodes.map((node) => [node.id, node]));
  const columnById = new Map<string, number>();
  ACE_XL_COLUMNS.forEach((column, index) => column.forEach((id) => columnById.set(id, index)));
  if (graph.nodes.some((node) => !columnById.has(node.id))) return null;
  if (graph.edges.some(({ source, target }) => !(columnById.get(source)! < columnById.get(target)!))) return null;

  const positions = new Map<string, GraphNode["position"]>();
  const rowGap = fullHeight ? 32 : 48;
  let x = 112;
  for (let column = 0; column < ACE_XL_COLUMNS.length; column++) {
    const nodes = ACE_XL_COLUMNS[column].flatMap((id) => byId.get(id) ?? []);
    let y = 116;
    for (const node of nodes) {
      if (column >= 6 && ["sample-plan", "sample-output", "checkpoint-audio-evaluator", "audio-quality", "sample-stack"].includes(node.id)) {
        y = Math.max(y, 520);
      }
      positions.set(node.id, { x, y });
      y += estimateHeight(node, types, "regular", true, fullHeight) + rowGap;
    }
    x += Math.max(DEFAULT_WIDTH, ...nodes.map(estimateWidth)) + 130;
  }
  return { ...graph, nodes: graph.nodes.map((node) => ({ ...node, position: positions.get(node.id)! })) };
}

export function initialStageFocusNodeIds(graph: GraphSpec): string[] {
  if (graph.nodes.length <= 15) return [];
  const sorted = [...graph.nodes].sort(
    (left, right) => left.position.x - right.position.x || left.position.y - right.position.y,
  );
  const minX = sorted[0]?.position.x ?? 0;
  const firstBand = sorted.filter((node) => node.position.x <= minX + 640);
  const selected = firstBand.length >= 3 ? firstBand.slice(0, 8) : sorted.slice(0, 6);
  return selected.map((node) => node.id);
}

export function isTwoColumnFanIn(graph: GraphSpec): boolean {
  if (graph.nodes.length < 7 || graph.nodes.length > 11 || graph.edges.length !== graph.nodes.length - 1) return false;
  const sinkId = graph.edges[0].target;
  const inputs = new Set(graph.nodes.map((node) => node.id));
  if (!inputs.delete(sinkId)) return false;
  return graph.edges.every((edge) => edge.target === sinkId && inputs.delete(edge.source)) && !inputs.size;
}

/** Split a stack of independent inputs across two columns on open and align. */
function layoutFanIn(
  graph: GraphSpec,
  nodeTypeMap: Map<string, CatalogNodeType>,
  density: LayoutDensity,
  expanded: boolean,
  fullHeight = false,
): GraphSpec | null {
  if (!isTwoColumnFanIn(graph)) return null;
  const gap = density === "compact" ? (graph.nodes.length > 9 ? 12 : 24) : (graph.nodes.length > 9 ? 16 : 38);
  const columnGap = density === "compact" ? 72 : 100;
  const sinkId = graph.edges[0].target;
  const sources = graph.nodes.filter((node) => node.id !== sinkId);
  const positions = new Map<string, GraphNode["position"]>();
  let x = 112;
  const middle = Math.ceil(sources.length / 2);
  let bottom = 116;
  for (const column of [sources.slice(0, middle), sources.slice(middle)]) {
    let y = 116;
    for (const node of column) {
      positions.set(node.id, { x, y });
      y += estimateHeight(node, nodeTypeMap, density, expanded, fullHeight) + gap;
    }
    bottom = Math.max(bottom, y - gap);
    x += Math.max(...column.map(estimateWidth)) + columnGap;
  }
  const sink = graph.nodes.find((node) => node.id === sinkId)!;
  positions.set(sink.id, { x, y: Math.max(116, (116 + bottom - estimateHeight(sink, nodeTypeMap, density, expanded, fullHeight)) / 2) });
  return { ...graph, nodes: graph.nodes.map((node) => ({ ...node, position: positions.get(node.id)! })) };
}

/** Normalize catalog examples before their first fit without altering saved workflows. */
export function layoutExampleGraph(
  graph: GraphSpec,
  nodeTypeMap: Map<string, CatalogNodeType>,
  expanded = false,
  fullHeight = false,
  mode?: LayoutMode,
): GraphSpec {
  return (mode === "topdown" ? null : layoutAceXlTraining(graph, nodeTypeMap, fullHeight))
    ?? layoutGraph(graph, nodeTypeMap, "regular", expanded, mode, fullHeight);
}
