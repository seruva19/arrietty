import type { CatalogNodeType, GraphSpec } from "./studio-types";
import { nodeFieldIssues } from "./studio-field-validation";
import { visibleNodeFields } from "./studio-node-fields";

export type PreflightItem = { label: string; value: string; state: "ready" | "warning" | "error" };

export function isExampleDataset(path: string) {
  return path.replace(/\\/g, "/").replace(/^\.\//, "") === "datasets/example-manifest.csv";
}

export function runBranchSummary(graph: GraphSpec, sinkId: string, sinkIds: readonly string[], training: boolean) {
  const sink = graph.nodes.find((node) => node.id === sinkId);
  if (!sink) return null;
  const inactive = new Set(sinkIds.filter((id) => id !== sinkId));
  const walk = (forward: boolean) => {
    const neighbors = new Map<string, string[]>();
    for (const edge of graph.edges) {
      const from = forward ? edge.source : edge.target;
      const to = forward ? edge.target : edge.source;
      if (inactive.has(from) || inactive.has(to)) continue;
      const adjacent = neighbors.get(from);
      if (adjacent) adjacent.push(to);
      else neighbors.set(from, [to]);
    }
    const seen = new Set([sinkId]);
    const pending = [sinkId];
    for (const id of pending) {
      for (const to of neighbors.get(id) ?? []) {
        if (seen.has(to)) continue;
        seen.add(to);
        pending.push(to);
      }
    }
    return graph.nodes.filter((node) => seen.has(node.id));
  };
  const inputs = walk(false);
  const variants = inputs.flatMap((node) => node.params.model_variant ? [String(node.params.model_variant)] : []);
  const datasets = inputs.filter(({ type }) => type === "dataset_source").flatMap(({ params }) =>
    ["manifest_csv", "dataset_json", "yue_jsonl", "audio_dir"].flatMap((key) => params[key] ? [String(params[key])] : []));
  const outputs = (training ? walk(true) : inputs).filter(({ type }) => type === "output_target")
    .flatMap(({ params }) => params.output_dir ? [String(params.output_dir)] : []);
  return {
    variants, datasets,
    outputs: outputs.length ? outputs : sink.params.workflow_output_dir ? [String(sink.params.workflow_output_dir)] : [],
  };
}

function findNode(graph: GraphSpec, predicate: (type: string) => boolean) {
  return graph.nodes.find((node) => predicate(node.type));
}

export function buildTrainingPreflight(graph: GraphSpec, nodeTypeMap: Map<string, CatalogNodeType>): PreflightItem[] {
  const dataset = findNode(graph, (type) => type === "dataset_source");
  const datasetSource = ["manifest_csv", "dataset_json", "yue_jsonl", "audio_dir", "manifest", "path"]
    .map((key) => dataset?.params[key])
    .find((value): value is string => typeof value === "string" && Boolean(value.trim()));
  const model = findNode(graph, (type) => {
    const catalogType = nodeTypeMap.get(type);
    return catalogType?.role === "model_source" || type.startsWith("model_") || type.endsWith("_model") || type === "model";
  });
  const trainer = findNode(graph, (type) => type.startsWith("trainer_"));
  const adapter = findNode(graph, (type) => type === "lora_adapter");
  const runtime = graph.nodes.find((node) => nodeTypeMap.get(node.type)?.role?.includes("runtime"));
  const output = findNode(graph, (type) => type === "output_target");
  const optimization = findNode(graph, (type) => type === "model_optimization");
  const blockSwapNode = findNode(graph, (type) => type === "block_swap");
  const quantization = optimization || findNode(graph, (type) => type === "frozen_model_quantization");
  const precompute = findNode(graph, (type) => type === "precompute_cache");
  const invalidFields = graph.nodes.flatMap((node) => nodeFieldIssues(visibleNodeFields(node, nodeTypeMap.get(node.type)), node.params));
  const missingPorts = graph.nodes.reduce((total, node) => {
    const required = (nodeTypeMap.get(node.type)?.inputs || []).filter((port) => port.required !== false);
    return total + required.filter((port) => !graph.edges.some((edge) => edge.target === node.id && edge.target_port === port.key)).length;
  }, 0);
  const backend = nodeTypeMap.get(trainer?.type || "")?.backend || trainer?.type.replace(/^trainer_/, "") || "missing";
  const modelVariant = model?.params.model_variant ?? nodeTypeMap.get(model?.type || "")?.fields?.find((field) => field.key === "model_variant")?.default;
  const exampleDataset = datasetSource && isExampleDataset(datasetSource);
  const quantizationMode = String(quantization?.params.quantization_mode ?? quantization?.params.mode ?? "none");
  const quantized = quantizationMode === "convrot8"
    ? "ConvRot8 frozen weights"
    : quantizationMode === "int8" ? "int8 frozen weights"
    : quantizationMode === "nf4" ? "NF4 frozen weights" : "full precision frozen weights";
  const offload = optimization?.params.phase_offload_mode === "cpu" ? "; CPU phase offload" : "";
  const checkpointing = optimization?.params.gradient_checkpointing || runtime?.params.gradient_checkpointing
    ? "; gradient checkpointing" : "";
  const encoderOffload = optimization?.params.offload_encoder || runtime?.params.offload_encoder
    ? "; encoder offload" : "";
  const blockSwapSource = blockSwapNode ?? optimization;
  const blockSwap = Number(blockSwapSource?.params.block_swap_count ?? 0) > 0
    || Number(blockSwapSource?.params.block_swap_resident_blocks ?? -1) >= 0
    || Number(blockSwapSource?.params.block_swap_resident_fraction ?? 1) < 1 ? "; block swapping" : "";
  const compatibility = quantization?.params.fail_if_unsupported === false
    ? "; unsupported options may be skipped" : "";
  const caches = [precompute?.params.vae_latents && "latents", precompute?.params.conditioning_embeddings && "conditioning"].filter(Boolean);
  return [
    { label: "Workflow", value: graph.name, state: "ready" },
    { label: "Backend", value: backend, state: trainer && model ? "ready" : "error" },
    { label: "Model variant", value: String(modelVariant || "Backend default"), state: model ? "ready" : "error" },
    { label: "Training node", value: trainer ? `${nodeTypeMap.get(trainer.type)?.title || trainer.type} (${trainer.id})` : "Missing", state: trainer ? "ready" : "error" },
    { label: "Dataset", value: exampleDataset ? `Example dataset · ${datasetSource}` : datasetSource ? `${datasetSource} · Files unchecked` : "Choose a dataset source", state: datasetSource ? "warning" : "error" },
    { label: "Server files", value: "File access is checked on the server", state: "warning" },
    { label: "LoRA", value: adapter ? `rank ${adapter.params.rank ?? "configured"}` : "missing", state: adapter ? "ready" : "error" },
    { label: "Runtime", value: runtime ? String(runtime.params.device || "configured") : "missing", state: runtime ? "ready" : "error" },
    { label: "Memory", value: `${quantized}${offload}${checkpointing}${encoderOffload}${blockSwap}; ${caches.length ? `cached ${caches.join(" + ")}` : "no precompute"}${compatibility}`, state: compatibility ? "warning" : "ready" },
    { label: "Output", value: output ? String(output.params.output_dir || "configured") : "missing", state: output ? "ready" : "error" },
    { label: "Graph checks", value: `${invalidFields.length} field · ${missingPorts} connection issue${missingPorts === 1 ? "" : "s"}`, state: invalidFields.length || missingPorts ? "error" : "ready" },
  ];
}
