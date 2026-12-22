import { describe, expect, it } from "vitest";
import { buildTrainingPreflight, runBranchSummary } from "./studio-preflight";
import xlTraining from "../../configs/acestep/workflow-training.json";
import { GRAPH_VERSION } from "./studio-version";
import type { CatalogNodeType, GraphSpec } from "./studio-types";

const BACKEND_IDS = [
  "acestep", "audioldm", "audioldm2", "diffrhythm", "diffrhythm2", "fluxmusic", "funmusic",
  "heartlib", "jasco", "magnet", "minimax_music3", "muse", "musecontrollite", "musicgen",
  "musicgen_style", "musicldm", "mustango", "notagen", "openmusic", "shao", "songbloom",
  "songgen", "songgeneration", "stable_audio3", "stable_audio_open", "tango", "tango2", "versband", "yue",
] as const;

function preflightFor(backend: string) {
  const modelType = `model_${backend}`;
  const trainerType = `trainer_${backend}`;
  const graph: GraphSpec = {
    version: GRAPH_VERSION,
    name: backend,
    nodes: [
      { id: "model", type: modelType, params: {}, position: { x: 0, y: 0 } },
      { id: "trainer", type: trainerType, params: {}, position: { x: 200, y: 0 } },
    ],
    edges: [],
  };
  const nodeTypeMap = new Map<string, CatalogNodeType>([
    [modelType, { type: modelType, title: "Model", category: "model", role: "model_source", backend }],
    [trainerType, { type: trainerType, title: "Trainer", category: "execution", role: "training_sink", backend }],
  ]);
  return buildTrainingPreflight(graph, nodeTypeMap);
}

describe("buildTrainingPreflight", () => {
  it("summarizes the connected XL training path and follows its adapter output", () => {
    const graph: GraphSpec = {
      ...xlTraining,
      nodes: [{ id: "unused", type: "dataset_source", params: { manifest_csv: "unrelated.csv" }, position: { x: 0, y: 0 } }, ...xlTraining.nodes],
    };
    expect(runBranchSummary(graph, "trainer", ["trainer", "inference"], true)).toEqual({
      variants: ["xl_base"],
      datasets: ["datasets/example-manifest.csv"],
      outputs: [xlTraining.nodes.find((node) => node.id === "artifact-output")?.params.output_dir],
    });
  });

  it("shows which training target is configured and flags the shipped example manifest", () => {
    const graph: GraphSpec = {
      version: GRAPH_VERSION, name: "XL demo", edges: [],
      nodes: [
        { id: "data", type: "dataset_source", params: { manifest_csv: "./datasets/example-manifest.csv" }, position: { x: 0, y: 0 } },
        { id: "model", type: "model_acestep", params: { model_variant: "xl_base" }, position: { x: 0, y: 0 } },
        { id: "train-xl", type: "trainer_acestep", params: {}, position: { x: 0, y: 0 } },
      ],
    };
    const items = buildTrainingPreflight(graph, new Map());
    expect(items).toEqual(expect.arrayContaining([
      { label: "Workflow", value: "XL demo", state: "ready" },
      { label: "Model variant", value: "xl_base", state: "ready" },
      { label: "Training node", value: "trainer_acestep (train-xl)", state: "ready" },
      { label: "Dataset", value: "Example dataset · ./datasets/example-manifest.csv", state: "warning" },
    ]));
  });

  it("recognizes the model_<backend> convention for all published backend families", () => {
    expect(BACKEND_IDS).toHaveLength(29);
    for (const backend of BACKEND_IDS) {
      const backendItem = preflightFor(backend).find((item) => item.label === "Backend");
      expect(backendItem, backend).toMatchObject({ value: backend, state: "ready" });
    }
  });

  it("uses the model_source catalog role for non-standard model node names", () => {
    const graph: GraphSpec = {
      version: GRAPH_VERSION,
      name: "Custom",
      nodes: [
        { id: "model", type: "foundation_checkpoint", params: {}, position: { x: 0, y: 0 } },
        { id: "trainer", type: "trainer_custom", params: {}, position: { x: 200, y: 0 } },
      ],
      edges: [],
    };
    const nodeTypeMap = new Map<string, CatalogNodeType>([
      ["foundation_checkpoint", { type: "foundation_checkpoint", title: "Model", category: "model", role: "model_source" }],
      ["trainer_custom", { type: "trainer_custom", title: "Trainer", category: "execution", backend: "custom" }],
    ]);
    expect(buildTrainingPreflight(graph, nodeTypeMap).find((item) => item.label === "Backend")?.state).toBe("ready");
  });

  it("reports ConvRot8 as quantized frozen-weight storage", () => {
    const graph: GraphSpec = {
      version: GRAPH_VERSION,
      name: "ConvRot8",
      nodes: [
        { id: "model", type: "model_test", params: {}, position: { x: 0, y: 0 } },
        { id: "trainer", type: "trainer_test", params: {}, position: { x: 200, y: 0 } },
        { id: "optimization", type: "model_optimization", params: { quantization_mode: "convrot8" }, position: { x: 400, y: 0 } },
      ],
      edges: [],
    };
    const nodeTypeMap = new Map<string, CatalogNodeType>([
      ["model_test", { type: "model_test", title: "Model", category: "model", role: "model_source", backend: "test" }],
      ["trainer_test", { type: "trainer_test", title: "Trainer", category: "execution", role: "training_sink", backend: "test" }],
      ["model_optimization", { type: "model_optimization", title: "Optimization", category: "training" }],
    ]);

    expect(buildTrainingPreflight(graph, nodeTypeMap).find((item) => item.label === "Memory")?.value)
      .toContain("ConvRot8 frozen weights");
  });

  it("reports NF4 and memory requests without claiming non-strict options will run", () => {
    const graph: GraphSpec = {
      version: GRAPH_VERSION, name: "Memory", edges: [],
      nodes: [
        { id: "model", type: "model_test", params: {}, position: { x: 0, y: 0 } },
        { id: "trainer", type: "trainer_test", params: {}, position: { x: 200, y: 0 } },
        { id: "runtime", type: "runtime_test", params: { offload_encoder: true }, position: { x: 300, y: 0 } },
        { id: "optimization", type: "model_optimization", params: {
          quantization_mode: "nf4", gradient_checkpointing: true,
          block_swap_resident_fraction: 0.5, fail_if_unsupported: false,
        }, position: { x: 400, y: 0 } },
      ],
    };
    const nodeTypeMap = new Map<string, CatalogNodeType>([
      ["runtime_test", { type: "runtime_test", title: "Runtime", category: "execution", role: "runtime_policy" }],
    ]);
    const memory = buildTrainingPreflight(graph, nodeTypeMap).find((item) => item.label === "Memory");
    const value = memory?.value;
    expect(value).toContain("NF4 frozen weights");
    expect(value).toContain("gradient checkpointing");
    expect(value).toContain("encoder offload");
    expect(value).toContain("block swapping");
    expect(value).toContain("unsupported options may be skipped");
    expect(memory?.state).toBe("warning");
  });

  it("reports NF4 from the legacy quantization node", () => {
    const graph: GraphSpec = {
      version: GRAPH_VERSION, name: "Legacy", edges: [],
      nodes: [{ id: "quant", type: "frozen_model_quantization", params: { mode: "nf4" }, position: { x: 0, y: 0 } }],
    };
    expect(buildTrainingPreflight(graph, new Map()).find((item) => item.label === "Memory")?.value)
      .toContain("NF4 frozen weights");
  });
});
