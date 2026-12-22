import { describe, expect, it } from "vitest";
import { canAutoRunConditionalBranches, catColors, categoryLabel, groupByBackend, groupByCategory, groupByModel } from "./studio-model";
import type { CatalogNodeType, GraphSpec } from "./studio-types";

describe("groupByModel", () => {
  it("creates a group for every catalog backend instead of collapsing unknown models into Shared", () => {
    const nodes: CatalogNodeType[] = [
      { type: "workspace", title: "Workspace", category: "core" },
      { type: "model_yue2", title: "YuE2 Model", category: "model", role: "model_source", backend: "yue2" },
      { type: "trainer_yue2", title: "YuE2 Trainer", category: "training", backend: "yue2" },
      { type: "model_lumina", title: "Lumina-T2Music Model", category: "model", role: "model_source", backend: "lumina_t2music" },
    ];

    const groups = groupByModel(nodes);

    expect([...groups.keys()]).toEqual(["Shared", "Lumina-T2Music", "YuE2"]);
    expect(groups.get("Shared")?.map((node) => node.type)).toEqual(["workspace"]);
    expect(groups.get("YuE2")?.map((node) => node.type)).toEqual(["model_yue2", "trainer_yue2"]);
  });
});

describe("backend-grouped categories", () => {
  it("keeps category keys and nodes intact and uses full-catalog labels after filtering", () => {
    const catalog: CatalogNodeType[] = [
      { type: "model_yue2", title: "YuE2 Model", category: "model", role: "model_source", backend: "yue2" },
      { type: "model_lumina", title: "Lumina-T2Music Model", category: "model", role: "model_source", backend: "lumina_t2music" },
      { type: "runtime_lumina", title: "Runtime", category: "runtime", backend: "lumina_t2music" },
      { type: "shared_checkpoint", title: "Checkpoint", category: "trainer" },
      { type: "trainer_yue2", title: "Trainer", category: "trainer", backend: "yue2" },
      { type: "sampler_lumina", title: "Sampler", category: "sampler", backend: "lumina_t2music" },
    ];
    const nodes = catalog.filter((node) => node.category !== "model");
    const groups = groupByCategory(nodes, catalog);
    expect([...groups.keys()]).toEqual(["trainer", "sampler", "runtime"]);
    expect([...groups.values()].flat().map((node) => node.type).sort()).toEqual(nodes.map((node) => node.type).sort());
    expect(groupByBackend(groups.get("trainer")!, groups.labelNodes).map(({ backend, label, nodes: members }) =>
      [backend, label, members.map((node) => node.type)])).toEqual([
      ["", "Shared", ["shared_checkpoint"]],
      ["yue2", "YuE2", ["trainer_yue2"]],
    ]);
    expect(groupByBackend(groups.get("sampler")!, groups.labelNodes)[0].label).toBe("Lumina-T2Music");
    const onlyTrainer = nodes.find((node) => node.type === "trainer_yue2")!;
    expect([...groupByModel([onlyTrainer], catalog).keys()]).toEqual(["YuE2"]);
    expect(categoryLabel("trainer")).toBe("Trainer");
    expect(categoryLabel("sampler")).toBe("Sampler");
    expect(categoryLabel("runtime")).toBe("Runtime");
    expect(categoryLabel("control")).toBe("Control");
    for (const key of ["trainer", "sampler", "runtime", "control"]) expect(catColors[key]).toBeTruthy();
    expect(catColors).not.toHaveProperty("execution");
  });

  it("does not merge different backends that have the same readable name", () => {
    const catalog: CatalogNodeType[] = [
      { type: "model_one", title: "Twin Model", category: "model", role: "model_source", backend: "one" },
      { type: "model_two", title: "Twin Model", category: "model", role: "model_source", backend: "two" },
      { type: "trainer_one", title: "One", category: "trainer", backend: "one" },
      { type: "trainer_two", title: "Two", category: "trainer", backend: "two" },
    ];
    expect(groupByBackend(catalog.slice(2), catalog).map(({ backend, label }) => [backend, label]))
      .toEqual([["one", "Twin"], ["two", "Twin"]]);
  });

  it("allows automatic multi-branch runs for If/Switch conditional endpoints", () => {
    const nodeTypeMap = new Map<string, CatalogNodeType>([
      ["audio_source", { type: "audio_source", title: "Audio Source", category: "data" }],
      ["graph_if_switch", { type: "graph_if_switch", title: "If / Switch", category: "control" }],
      ["audio_eq", { type: "audio_eq", title: "Parametric EQ", category: "evaluation", role: "evaluation_sink" }],
      ["audio_dynamics", { type: "audio_dynamics", title: "Dynamics", category: "evaluation", role: "evaluation_sink" }],
    ]);
    const switchGraph: GraphSpec = {
      version: 8,
      name: "Conditional",
      nodes: [
        { id: "src", type: "audio_source", params: {}, position: { x: 0, y: 0 } },
        { id: "sw", type: "graph_if_switch", params: {}, position: { x: 120, y: 0 } },
        { id: "true_eq", type: "audio_eq", params: {}, position: { x: 240, y: -60 } },
        { id: "false_dyn", type: "audio_dynamics", params: {}, position: { x: 240, y: 60 } },
      ],
      edges: [
        { source: "src", source_port: "audio", target: "sw", target_port: "audio" },
        { source: "sw", source_port: "true_branch", target: "true_eq", target_port: "audio" },
        { source: "sw", source_port: "false_branch", target: "false_dyn", target_port: "audio" },
      ],
    };
    const sinks = switchGraph.nodes.filter((n) => n.id === "true_eq" || n.id === "false_dyn");
    expect(canAutoRunConditionalBranches(switchGraph, sinks, nodeTypeMap)).toBe(true);

    // Unrelated parallel sinks without a Switch must still require explicit sink selection
    const unrelatedGraph: GraphSpec = { ...switchGraph, nodes: [switchGraph.nodes[0], ...sinks], edges: [] };
    expect(canAutoRunConditionalBranches(unrelatedGraph, sinks, nodeTypeMap)).toBe(false);

    // Two terminal sinks on the SAME switch branch (true_branch -> A, B) must require explicit sink selection
    const sameBranchFanoutGraph: GraphSpec = {
      ...switchGraph,
      edges: [
        { source: "src", source_port: "audio", target: "sw", target_port: "audio" },
        { source: "sw", source_port: "true_branch", target: "true_eq", target_port: "audio" },
        { source: "sw", source_port: "true_branch", target: "false_dyn", target_port: "audio" },
      ],
    };
    expect(canAutoRunConditionalBranches(sameBranchFanoutGraph, sinks, nodeTypeMap)).toBe(false);

    // Nested switch subdividing one branch into two terminal sinks is allowed (matches backend)
    const nestedGraph: GraphSpec = {
      version: 8,
      name: "Nested Switch",
      nodes: [
        { id: "src", type: "audio_source", params: {}, position: { x: 0, y: 0 } },
        { id: "sw1", type: "graph_if_switch", params: {}, position: { x: 100, y: 0 } },
        { id: "sw2", type: "graph_if_switch", params: {}, position: { x: 200, y: -60 } },
        { id: "eq_a", type: "audio_eq", params: {}, position: { x: 320, y: -90 } },
        { id: "eq_b", type: "audio_eq", params: {}, position: { x: 320, y: -30 } },
        { id: "dyn_c", type: "audio_dynamics", params: {}, position: { x: 320, y: 60 } },
      ],
      edges: [
        { source: "src", source_port: "audio", target: "sw1", target_port: "audio" },
        { source: "sw1", source_port: "true_branch", target: "sw2", target_port: "audio" },
        { source: "sw2", source_port: "true_branch", target: "eq_a", target_port: "audio" },
        { source: "sw2", source_port: "false_branch", target: "eq_b", target_port: "audio" },
        { source: "sw1", source_port: "false_branch", target: "dyn_c", target_port: "audio" },
      ],
    };
    const nestedSinks = nestedGraph.nodes.filter((n) => ["eq_a", "eq_b", "dyn_c"].includes(n.id));
    expect(canAutoRunConditionalBranches(nestedGraph, nestedSinks, nodeTypeMap)).toBe(true);
  });
});
