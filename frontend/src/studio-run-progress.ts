import type { CatalogNodeType, GraphSpec, RunEvent, RunRecord } from "./studio-types";

export type RunActivity = {
  stageLabel: string;
  activeNodeId: string | null;
  activeNodeTitle: string | null;
};

const STAGE_LABELS: Record<string, string> = {
  idle: "Idle",
  queued: "Queued",
  environment: "Preparing dependencies",
  download: "Loading model",
  dataset: "Preparing dataset",
  preprocess: "Preprocessing audio",
  train: "Training adapter",
  sample: "Generating sample",
  generate: "Generating audio",
  completed: "Completed",
  failed: "Failed",
  cancelled: "Cancelled",
  stopping: "Stopping",
};

export function generationProgress(run: RunRecord): number | undefined {
  if (run.status !== "running" || !(run.total_steps > 0) || !Number.isFinite(run.current_step)) return undefined;
  return Math.max(0, Math.min(100, Math.round(run.current_step * 100 / run.total_steps)));
}

function stageKey(run: RunRecord | null): string {
  return String(run?.stage || run?.status || "idle").split(":", 1)[0].toLowerCase();
}

function activeNodeForStage(
  stage: string,
  runMode: string,
  graph: GraphSpec,
  nodeTypeMap: Map<string, CatalogNodeType>,
) {
  const nodes = graph.nodes.map((node) => ({ node, type: nodeTypeMap.get(node.type) }));
  const find = (...predicates: Array<(nodeType: string, category: string) => boolean>) => {
    for (const predicate of predicates) {
      const match = nodes.find(({ node, type }) => predicate(node.type, type?.category || ""));
      if (match) return match;
    }
    return null;
  };
  if (stage === "download") return find((type) => type.startsWith("model_"));
  if (stage === "queued" || stage === "dataset") {
    return find((type) => type === "dataset_source", (_type, category) => category === "data");
  }
  if (stage === "preprocess" || stage === "precompute") {
    return find(
      (type) => ["preprocess_materialize", "audio_resample", "silence_trim", "clip_window"].includes(type),
      (type) => type === "dataset_source",
      (_type, category) => category === "data",
    );
  }
  if (stage === "train") return find((type) => type.startsWith("trainer_"));
  if (stage === "completed") return null;
  if (stage === "generate" || (stage === "sample" && runMode === "generate")) {
    return find(
      (_type, category) => category === "execution",
      (type) => type.startsWith("inference_"),
    );
  }
  if (stage === "sample") {
    return find((type) => type === "sample_output", (type) => type.startsWith("trainer_"));
  }
  return null;
}

export function describeRunActivity(
  run: RunRecord | null,
  graph: GraphSpec,
  nodeTypeMap: Map<string, CatalogNodeType>,
  isLaunching: boolean,
): RunActivity {
  if (isLaunching) {
    return { stageLabel: "Submitting workflow", activeNodeId: null, activeNodeTitle: null };
  }
  const stage = stageKey(run);
  const sink = run?.sink_node_id && ["sample", "generate", "train"].includes(stage)
    ? graph.nodes.find((node) => node.id === run.sink_node_id) : null;
  const active = !run || !["queued", "running", "stopping"].includes(run.status) ? null
    : sink ? { node: sink, type: nodeTypeMap.get(sink.type) }
    : activeNodeForStage(stage, String(run.run_mode || "train").toLowerCase(), graph, nodeTypeMap);
  return {
    stageLabel: STAGE_LABELS[stage] || (stage ? stage.replace(/_/g, " ") : "Idle"),
    activeNodeId: active?.node.id || null,
    activeNodeTitle: active ? active.type?.title || active.node.type : null,
  };
}

/** Joins run status and stage for the topbar without duplicating them ("idle", never "idle · idle"). */
export function runStatusLabel(status: string, stageLabel: string): string {
  const left = status.trim();
  const right = stageLabel.trim();
  if (!right || right.toLowerCase() === left.toLowerCase()) return left;
  return `${left} · ${right}`;
}

const VISIBLE_EVENT_KINDS = new Set([
  "lifecycle", "failure", "control", "launch", "environment", "dataset", "download", "model",
  "epoch", "checkpoint", "sample", "generate", "done", "complete", "error",
]);

export function shouldSurfaceRunEvent(event: RunEvent): boolean {
  const level = event.level.trim().toLowerCase();
  return level === "error" || level === "warning" || VISIBLE_EVENT_KINDS.has(event.kind.toLowerCase());
}
