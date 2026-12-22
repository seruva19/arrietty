import { useEffect, useMemo, useState } from "react";
import type { GraphSpec, MetricPoint, RunRecord } from "./studio-types";
import { fetchJson } from "./studio-utils";

export type NodeTelemetry = {
  runId: string | null;
  status: string;
  stage: string;
  currentStep: number;
  totalSteps: number;
  loss: number | null;
  speed: number | null;
  vramMb: number | null;
  ramMb: number | null;
  etaSeconds: number | null;
  learningRate: number | null;
  lossHistory: number[];
};

type MonitorBinding = {
  nodeId: string;
  run: RunRecord | null;
  windowPoints: number;
};

const ACTIVE_STATES = new Set(["queued", "running", "stopping"]);

function workflowName(run: RunRecord) {
  return String(run.workflow_name || run.project_name || "").trim();
}

function metric(values: Record<string, unknown>, names: string[]) {
  for (const name of names) {
    const value = values[name];
    if (typeof value === "number" && Number.isFinite(value)) return value;
  }
  return null;
}

function monitorBindings(graph: GraphSpec, runs: RunRecord[]): MonitorBinding[] {
  return graph.nodes
    .filter((node) => node.type === "training_monitor")
    .map((node) => {
      const binding = String(node.params.workflow_name || graph.name || "").trim();
      const matching = runs.filter((run) => workflowName(run) === binding);
      const run = matching.find((candidate) => ACTIVE_STATES.has(candidate.status)) || matching[0] || null;
      return {
        nodeId: node.id,
        run,
        windowPoints: Math.max(Number(node.params.window_points || 120), 20),
      };
    });
}

function buildTelemetry(run: RunRecord | null, points: MetricPoint[], windowPoints: number): NodeTelemetry {
  if (!run) {
    return {
      runId: null,
      status: "idle",
      stage: "Waiting for bound run",
      currentStep: 0,
      totalSteps: 0,
      loss: null,
      speed: null,
      vramMb: null,
      ramMb: null,
      etaSeconds: null,
      learningRate: null,
      lossHistory: [],
    };
  }
  const latestPoint = points.at(-1)?.metrics || {};
  const values = { ...run.latest_metrics, ...latestPoint };
  const lossNames = ["loss", "train_loss", "total_loss"];
  const history = points
    .map((point) => metric(point.metrics, lossNames))
    .filter((value): value is number => value !== null)
    .slice(-windowPoints);
  return {
    runId: run.run_id,
    status: run.status,
    stage: run.stage,
    currentStep: run.current_step,
    totalSteps: run.total_steps,
    loss: metric(values, lossNames),
    speed: metric(values, ["steps_per_second", "throughput", "it_per_sec"]),
    vramMb: metric(values, ["vram_peak_mb", "vram_reserved_mb", "vram_process_mb", "peak_vram_mb"]),
    ramMb: metric(values, ["ram_rss_mb", "rss_mb", "memory_mb"]),
    etaSeconds: metric(values, ["eta_seconds"]),
    learningRate: metric(values, ["lr", "learning_rate"]),
    lossHistory: history,
  };
}

export function useNodeTelemetry(graph: GraphSpec, runs: RunRecord[]) {
  const bindings = useMemo(() => monitorBindings(graph, runs), [graph, runs]);
  const [history, setHistory] = useState<Record<string, MetricPoint[]>>({});
  const bindingKey = bindings
    .map(({ nodeId, run }) => `${nodeId}:${run?.run_id || "idle"}:${run?.status || ""}:${run?.current_step || 0}`)
    .join("|");

  useEffect(() => {
    const runIds = [...new Set(bindings.flatMap(({ run }) => run ? [run.run_id] : []))];
    if (!runIds.length) {
      setHistory({});
      return;
    }
    let cancelled = false;
    void Promise.all(runIds.map(async (runId) => [
      runId,
      await fetchJson<MetricPoint[]>(`/api/runs/${runId}/metrics`),
    ] as const)).then((entries) => {
      if (!cancelled) setHistory(Object.fromEntries(entries));
    }).catch(() => {
      if (!cancelled) setHistory({});
    });
    return () => { cancelled = true; };
  }, [bindingKey]);

  return useMemo(() => Object.fromEntries(bindings.map(({ nodeId, run, windowPoints }) => [
    nodeId,
    buildTelemetry(run, run ? history[run.run_id] || [] : [], windowPoints),
  ])), [bindings, history]);
}
