import { getViewportForBounds } from "@xyflow/react";
import { fitViewOptions } from "./studio-viewport";
import { describe, expect, it } from "vitest";
import { placeAddedNode, resolveNodeOverlaps, aceXlStageHeadings, estimateLayoutNodeSize, INLINE_PARAMETERS_MAX_HEIGHT, isTwoColumnFanIn, layoutExampleGraph, layoutGraph } from "./studio-layout";
import type { CatalogNodeType, FullGraphCatalog, GraphSpec } from "./studio-types";
import { GRAPH_VERSION } from "./studio-version";

const nodeType: CatalogNodeType = {
  type: "demo",
  title: "Demo",
  category: "data",
  inputs: [{ key: "input", label: "Input", kind: "dataset" }],
  outputs: [{ key: "output", label: "Output", kind: "dataset" }],
  fields: [{ key: "path", label: "Path", kind: "string", default: "" }],
};
const nodeTypeMap = new Map([[nodeType.type, nodeType]]);

function graph(edges: GraphSpec["edges"] = []): GraphSpec {
  return {
    version: GRAPH_VERSION,
    name: "Layout",
    nodes: [
      { id: "a", type: "demo", params: {}, position: { x: 0, y: 0 }, width: 280, height: 120 },
      { id: "b", type: "demo", params: {}, position: { x: 4, y: 4 }, width: 240, height: 120 },
    ],
    edges,
  };
}

function expectClear(nodes: GraphSpec["nodes"]) {
  for (const [i, a] of nodes.entries()) for (const b of nodes.slice(i + 1)) {
    const first = a.measured ?? estimateLayoutNodeSize(a, nodeTypeMap);
    const second = b.measured ?? estimateLayoutNodeSize(b, nodeTypeMap);
    expect(a.position.x + first.width + 32 <= b.position.x ||
      b.position.x + second.width + 32 <= a.position.x ||
      a.position.y + first.height + 24 <= b.position.y ||
      b.position.y + second.height + 24 <= a.position.y, a.id + "/" + b.id).toBe(true);
  }
}

it("clears repeated additions at the same command palette location", () => {
  const nodes: GraphSpec["nodes"] = [];
  for (let i = 0; i < 16; i++) {
    nodes.push(placeAddedNode({ ...graph().nodes[0], id: String(i) }, nodes, nodeTypeMap));
  }
  expectClear(nodes);
});

it("wraps wide vertical ranks and resolves late full-height measurements deterministically", () => {
  const nodes = Array.from({ length: 33 }, (_, i) => ({ ...graph().nodes[0], id: String(i) }));
  const wrapped = layoutGraph({ ...graph(), nodes }, nodeTypeMap, "regular", true, "topdown", true);
  expect(new Set(wrapped.nodes.map(n => n.position.y)).size).toBeGreaterThan(1);
  expectClear(wrapped.nodes);
  const measured = wrapped.nodes.map((n, i) => ({
    ...n, measured: { width: 262 + i % 3 * 20, height: i === 0 ? 3400 : 140 + i % 6 * 145 },
  }));
  const resolved = resolveNodeOverlaps(measured, nodeTypeMap);
  expectClear(resolved);
  expect(resolveNodeOverlaps(resolved, nodeTypeMap)).toBe(resolved);
  expect(resolveNodeOverlaps(measured, nodeTypeMap)).toEqual(resolved);
});

function overlappingNodePairs(
  value: GraphSpec,
  types: Map<string, CatalogNodeType>,
  expanded = true,
): string[] {
  const boxes = value.nodes.map((node) => {
    const size = estimateLayoutNodeSize(node, types, "regular", expanded);
    return {
      id: node.id,
      left: node.position.x,
      top: node.position.y,
      right: node.position.x + size.width,
      bottom: node.position.y + size.height,
    };
  });
  const overlaps: string[] = [];
  for (let left = 0; left < boxes.length; left += 1) {
    for (let right = left + 1; right < boxes.length; right += 1) {
      const a = boxes[left];
      const b = boxes[right];
      if (a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top) {
        overlaps.push(`${a.id}:${b.id}`);
      }
    }
  }
  return overlaps;
}

function edgeCrossingCount(value: GraphSpec, types: Map<string, CatalogNodeType>): number {
  const centers = new Map(value.nodes.map((node) => {
    const size = estimateLayoutNodeSize(node, types, "regular");
    return [node.id, { x: node.position.x + size.width / 2, y: node.position.y + size.height / 2 }];
  }));
  const segments = value.edges.flatMap((edge) => {
    const source = centers.get(edge.source);
    const target = centers.get(edge.target);
    return source && target ? [{ edge, source, target }] : [];
  });
  const orientation = (
    a: { x: number; y: number },
    b: { x: number; y: number },
    c: { x: number; y: number },
  ) => (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
  let crossings = 0;
  for (let left = 0; left < segments.length; left += 1) {
    for (let right = left + 1; right < segments.length; right += 1) {
      const a = segments[left];
      const b = segments[right];
      const endpoints = new Set([a.edge.source, a.edge.target, b.edge.source, b.edge.target]);
      if (endpoints.size < 4) continue;
      const first = orientation(a.source, a.target, b.source) * orientation(a.source, a.target, b.target);
      const second = orientation(b.source, b.target, a.source) * orientation(b.source, b.target, a.target);
      if (first < 0 && second < 0) crossings += 1;
    }
  }
  return crossings;
}

describe("layoutGraph spacing", () => {
  it("gives regular layers and rows enough collision clearance", () => {
    const rows = layoutGraph(graph(), nodeTypeMap, "regular").nodes;
    expect(rows[1].position.y - rows[0].position.y).toBeGreaterThanOrEqual(192);

    const columns = layoutGraph(graph([{
      source: "a", source_port: "output", target: "b", target_port: "input",
    }]), nodeTypeMap, "regular").nodes;
    expect(columns[1].position.x - columns[0].position.x).toBe(472);
  });

  it("keeps compact gaps while preserving structural collision clearance", () => {
    const rows = layoutGraph(graph(), nodeTypeMap, "compact").nodes;
    expect(rows[1].position.y - rows[0].position.y).toBe(140 + 84);

    const columns = layoutGraph(graph([{
      source: "a", source_port: "output", target: "b", target_port: "input",
    }]), nodeTypeMap, "compact").nodes;
    expect(columns[1].position.x - columns[0].position.x).toBe(392);
  });

  it("does not trust stale small measurements in regular mode", () => {
    const stale = graph();
    stale.nodes[0].height = undefined;
    stale.nodes[0].measured = { width: 240, height: 40 };
    const nodes = layoutGraph(stale, nodeTypeMap, "regular").nodes;

    expect(nodes[1].position.y - nodes[0].position.y).toBe(164 + 84);
  });

  it("does not reuse header-only overview measurements in compact mode", () => {
    const stale = graph();
    stale.nodes[0].height = undefined;
    stale.nodes[0].measured = { width: 240, height: 48 };
    const nodes = layoutGraph(stale, nodeTypeMap, "compact").nodes;

    expect(nodes[1].position.y - nodes[0].position.y).toBe(140 + 84);
  });

  it("estimates compact cards for inference and training status nodes without old large reserves", () => {
    for (const type of ["inference_demo", "training_monitor", "training_preflight"]) {
      const node = { id: type, type, params: {}, position: { x: 0, y: 0 } };
      const types = new Map([[type, { ...nodeType, type, fields: [] }]]);
      expect(estimateLayoutNodeSize(node, types)).toEqual({ width: 296, height: type === "inference_demo" ? 206 : 116 });
    }
  });

  it("reserves space for visible canvas fields up to the inline height limit", () => {
    const node = { id: "demo", type: "demo", params: {}, position: { x: 0, y: 0 } };
    const manyFields = Array.from({ length: 5 }, (_, index) => ({
      key: `field-${index}`, label: `Field ${index}`, kind: "string" as const, default: "",
    }));
    const size = (fields: typeof manyFields, hidden_fields: string[] = []) => estimateLayoutNodeSize(
      { ...node, hidden_fields }, new Map([["demo", { ...nodeType, fields }]]),
    ).height;
    expect(size([])).toBe(116);
    expect(size(manyFields.slice(0, 1))).toBe(116 + 84);
    expect(size(manyFields.slice(0, 2))).toBe(116 + 156);
    expect(size(manyFields)).toBe(116 + INLINE_PARAMETERS_MAX_HEIGHT);
    expect(size(manyFields, ["field-1", "field-2", "field-3", "field-4"])).toBe(116 + 84);

    const coverage = { ...node, type: "evaluation_coverage_report" };
    const coverageType = { ...nodeType, type: coverage.type, fields: [
      { key: "selected_run_id", label: "Run", kind: "string" as const, default: "" },
    ] };
    expect(estimateLayoutNodeSize(coverage, new Map([[coverage.type, coverageType]])).height).toBe(116);
  });

  it("normalizes example coordinates with spacious, bounded columns before fitting", () => {
    const stale = graph([{
      source: "a", source_port: "output", target: "b", target_port: "input",
    }]);
    stale.nodes[0].position = { x: -12000, y: 9000 };
    stale.nodes[0].measured = { width: 5000, height: 48 };
    stale.nodes[1].position = { x: 18000, y: -7000 };

    const nodes = layoutExampleGraph(stale, nodeTypeMap).nodes;

    expect(nodes[0].position).toEqual({ x: 112, y: 92 });
    expect(nodes[1].position.x - nodes[0].position.x).toBe(896);
    expect(nodes[1].position.y).toBe(92);
  });

  it("honors expanded smart-node dimensions without overlapping adjacent layers", () => {
    const expanded = graph([{
      source: "a", source_port: "output", target: "b", target_port: "input",
    }]);
    expanded.nodes[0] = {
      ...expanded.nodes[0],
      type: "inference_demo",
      measured: { width: 610, height: 540 },
    };
    const types = new Map([
      ...nodeTypeMap,
      ["inference_demo", { ...nodeType, type: "inference_demo" }],
    ]);
    const laidOut = layoutGraph(expanded, types, "regular");

    expect(laidOut.nodes[1].position.x - laidOut.nodes[0].position.x).toBe(786);
    expect(overlappingNodePairs(laidOut, types)).toEqual([]);
  });

  it("uses alternating sweeps to remove a simple branch crossing", () => {
    const branched: GraphSpec = {
      version: GRAPH_VERSION,
      name: "Crossing",
      nodes: ["a", "b", "c", "d"].map((id) => ({
        id, type: "demo", params: {}, position: { x: 0, y: 0 },
      })),
      edges: [
        { source: "a", source_port: "output", target: "d", target_port: "input" },
        { source: "b", source_port: "output", target: "c", target_port: "input" },
      ],
    };
    const nodes = new Map(layoutGraph(branched, nodeTypeMap).nodes.map((node) => [node.id, node]));

    expect(nodes.get("a")!.position.y).toBeLessThan(nodes.get("b")!.position.y);
    expect(nodes.get("d")!.position.y).toBeLessThan(nodes.get("c")!.position.y);
  });

  it("pulls late-consumer sources rightward via ALAP and packs tall layers compactly in balanced mode", () => {
    const dense: GraphSpec = {
      version: GRAPH_VERSION,
      name: "Dense",
      nodes: [
        ...["s1", "s2", "s3", "s4", "s5", "s6", "m1", "m2", "lateSrc", "sink"].map((id) => ({
          id, type: "demo", params: {}, position: { x: 0, y: 0 },
        })),
      ],
      edges: [
        { source: "s1", source_port: "output", target: "m1", target_port: "input" },
        { source: "s2", source_port: "output", target: "m1", target_port: "input" },
        { source: "s3", source_port: "output", target: "m1", target_port: "input" },
        { source: "s4", source_port: "output", target: "m1", target_port: "input" },
        { source: "s5", source_port: "output", target: "m1", target_port: "input" },
        { source: "s6", source_port: "output", target: "m1", target_port: "input" },
        { source: "m1", source_port: "output", target: "m2", target_port: "input" },
        { source: "m2", source_port: "output", target: "sink", target_port: "input" },
        { source: "lateSrc", source_port: "output", target: "sink", target_port: "input" },
      ],
    };
    const balanced = layoutGraph(dense, nodeTypeMap, "regular", true, "balanced", true);
    const flow = layoutGraph(dense, nodeTypeMap, "regular", true, "flow", true);
    const bNodes = new Map(balanced.nodes.map((n) => [n.id, n]));
    // lateSrc feeds sink (layer 3) so ALAP pulls it rightward past m1.
    expect(bNodes.get("lateSrc")!.position.x).toBeGreaterThan(bNodes.get("m1")!.position.x);
    expect(bNodes.get("lateSrc")!.position.x).toBeLessThan(bNodes.get("sink")!.position.x);
    const spanY = (g: GraphSpec) => Math.max(...g.nodes.map((n) => n.position.y)) - Math.min(...g.nodes.map((n) => n.position.y));
    expect(spanY(balanced)).toBeLessThan(spanY(flow));
    expect(overlappingNodePairs(balanced, nodeTypeMap, true)).toEqual([]);
  });
});

describe("generated template layout", () => {
  it("keeps every built-in template collision-free with consistently forward, bounded-crossing edges", async () => {
    const importNode = (specifier: string): Promise<Record<string, unknown>> => import(/* @vite-ignore */ specifier);
    const { execFileSync } = await importNode("node:child_process") as {
      execFileSync: (file: string, args: string[], options: Record<string, unknown>) => string;
    };
    const { resolve } = await importNode("node:path") as { resolve: (...paths: string[]) => string };
    const nodeProcess = (globalThis as typeof globalThis & {
      process: { cwd: () => string; env: Record<string, string | undefined>; platform: string };
    }).process;
    const repositoryRoot = resolve(nodeProcess.cwd());
    const python = nodeProcess.env.PYTHON || (nodeProcess.platform === "win32" ? "python" : "python3");
    const script = [
      "import json, sys",
      "from pathlib import Path",
      "root = Path(sys.argv[1])",
      "sys.path.insert(0, str(root / 'src'))",
      "from arrietty.graph_catalog import _node_type_catalog, _node_type_map",
      "from arrietty.graph_templates import _graph_templates",
      "definitions = _node_type_map(root)",
      "print(json.dumps({'node_types': _node_type_catalog(root, definitions), 'templates': _graph_templates(root, definitions)}))",
    ].join("; ");
    const catalog = JSON.parse(execFileSync(python, ["-c", script, repositoryRoot], {
      encoding: "utf8",
      maxBuffer: 32 * 1024 * 1024,
    })) as Pick<FullGraphCatalog, "node_types" | "templates">;
    const types = new Map(catalog.node_types.map((type) => [type.type, type]));
    const failures: string[] = [];
    const backwardEdges: string[] = [];
    const crossingFailures: string[] = [];

    for (const template of catalog.templates) {
      expect(template.graph.version).toBe(GRAPH_VERSION);
      const laidOut = layoutExampleGraph(template.graph, types);
      const overlaps = overlappingNodePairs(laidOut, types, false);
      const expanded = layoutExampleGraph(template.graph, types, true);
      overlaps.push(...overlappingNodePairs(expanded, types));
      if (overlaps.length) failures.push(`${template.name}: ${overlaps.slice(0, 4).join(", ")}`);
      const nodes = new Map(laidOut.nodes.map((node) => [node.id, node]));
      for (const edge of laidOut.edges) {
        const source = nodes.get(edge.source);
        const target = nodes.get(edge.target);
        if (source && target && target.position.x <= source.position.x) {
          backwardEdges.push(`${template.name}: ${edge.source}->${edge.target}`);
        }
      }
      const crossings = edgeCrossingCount(laidOut, types);
      // The crossing budget allows fan-in/fan-out intersections in dense templates.
      if (crossings > laidOut.edges.length * 2) {
        crossingFailures.push(`${template.name}: ${crossings}/${laidOut.edges.length}`);
      }
    }

    const baseInference = catalog.templates.find(({ name }) => name === "ACE-Step 1.5 Base — Preset Inference");
    expect(baseInference).toBeDefined();
    const compact = layoutExampleGraph(baseInference!.graph, types);
    const inputs = compact.nodes.filter(({ id }) => id !== "inference");
    const inputColumns = new Map<number, number>();
    for (const { position: { x } } of inputs) inputColumns.set(x, (inputColumns.get(x) ?? 0) + 1);
    expect([...inputColumns.values()]).toEqual([4, 4]);
    expect(overlappingNodePairs(compact, types, false)).toEqual([]);
    expect(layoutGraph(baseInference!.graph, types, "regular", false)).toEqual(compact);
    const x = Math.min(...compact.nodes.map((node) => node.position.x));
    const y = Math.min(...compact.nodes.map((node) => node.position.y));
    const width = Math.max(...compact.nodes.map((node) => node.position.x + estimateLayoutNodeSize(node, types, "regular", false).width)) - x;
    const height = Math.max(...compact.nodes.map((node) => node.position.y + estimateLayoutNodeSize(node, types, "regular", false).height)) - y;
    const { minZoom, maxZoom, padding } = fitViewOptions(isTwoColumnFanIn(compact));
    const fit = getViewportForBounds({ x, y, width, height }, 1440 - 56, 900 - 48 - 44, minZoom, maxZoom, padding);
    expect(fit.zoom).toBeGreaterThanOrEqual(0.8);
    expect(fit.zoom).toBeLessThanOrEqual(0.91);
    expect(compact.edges).toEqual(baseInference!.graph.edges);

    const xl = catalog.templates.find(({ graph }) =>
      aceXlStageHeadings(graph).length === 4 && graph.nodes.some(({ id }) => id === "sample-output"));
    expect(xl).toBeDefined();
    const staged = layoutExampleGraph(xl!.graph, types);
    const measured = staged.nodes.map((n, i) => ({
      ...n, measured: { width: i % 2 ? 308 : 262, height: 190 + (i % 7) * 157 },
    }));
    expectClear(resolveNodeOverlaps(measured, types));
    const headings = aceXlStageHeadings(staged);
    expect(headings.map(({ label }) => label)).toEqual(["Dataset", "Model and preparation", "Training", "Results"]);
    expect(headings.every(({ position }, index) => !index || position.x > headings[index - 1].position.x)).toBe(true);
    const minNodeY = Math.min(...staged.nodes.map(({ position }) => position.y));
    expect(headings.every(({ position }) => position.y === minNodeY)).toBe(true);
    expect(staged.nodes.find(({ id }) => id === "sample-output")!.position.y)
      .toBeGreaterThan(staged.nodes.find(({ id }) => id === "trainer")!.position.y);
    expect(staged.edges).toEqual(xl!.graph.edges);

    expect(catalog.templates.length).toBeGreaterThan(200);
    expect(failures).toEqual([]);
    expect(backwardEdges).toEqual([]);
    expect(crossingFailures).toEqual([]);
  }, 60_000);
});
