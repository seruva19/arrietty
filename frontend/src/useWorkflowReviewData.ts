import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { userErrorMessage } from "./studio-api-errors";
import type {
  ArtifactIndex,
  BoundMetricPoint,
  BoundRunArtifact,
  BoundRunEvent,
  MetricPoint,
  RunEvent,
  RunRecord,
} from "./studio-types";
import { fetchJson } from "./studio-utils";

function workflowName(run: RunRecord) {
  return String(run.workflow_name || run.project_name || "").trim();
}

export function useWorkflowReviewData(
  runs: RunRecord[],
  binding: string,
  scope: "all" | "latest" = "all",
  workflowId?: string,
  legacyRunId?: string,
) {
  const pageSize = 12;
  const [history, setHistory] = useState({ binding, workflowId, scope, query: "", page: 0 });
  const currentHistory = history.binding === binding && history.workflowId === workflowId && history.scope === scope ? history : null;
  const query = currentHistory?.query ?? "";
  const requestedPage = currentHistory?.page ?? 0;
  const matching = useMemo(() => {
    const search = query.trim().toLowerCase();
    return runs.filter((run) => (workflowId
      ? run.workflow_id === workflowId || (!run.workflow_id && run.run_id === legacyRunId)
      : workflowName(run) === binding)
      && (!search || [run.run_id, run.project_name, run.status, run.model_variant]
        .some((value) => value?.toLowerCase().includes(search))));
  }, [binding, query, runs, workflowId, legacyRunId]);
  const pageCount = Math.max(1, Math.ceil(matching.length / pageSize));
  const page = Math.min(requestedPage, pageCount - 1);
  const boundRuns = useMemo(() => scope === "latest" ? matching.slice(0, 1)
    : matching.slice(page * pageSize, (page + 1) * pageSize), [matching, page, scope]);
  const runKey = JSON.stringify([binding, workflowId, scope, boundRuns.map((run) => run.run_id)]);
  const active = boundRuns.some((run) => ["queued", "running", "stopping"].includes(run.status));
  const [snapshot, setSnapshot] = useState<{
    key: string;
    artifacts: BoundRunArtifact[];
    metrics: BoundMetricPoint[];
    events: BoundRunEvent[];
    error: string | null;
    artifactError: string | null;
  } | null>(null);
  const [loading, setLoading] = useState(false);
  const live = useRef(false);
  const generation = useRef(0);
  const inFlight = useRef<{ rerun: boolean } | null>(null);
  const previousActivity = useRef<{ key: typeof runKey; active: boolean } | null>(null);
  const latest = useRef({ key: runKey, runs: boundRuns });
  latest.current = { key: runKey, runs: boundRuns };

  const refresh = useCallback(async () => {
    const token = generation.current;
    const current = () => live.current && generation.current === token && latest.current.key === runKey;
    if (!current()) return;
    if (!latest.current.runs.length) {
      setSnapshot(null);
      setLoading(false);
      return;
    }
    if (inFlight.current) return;
    const request = { rerun: false };
    inFlight.current = request;
    setLoading(true);
    try {
      do {
        request.rerun = false;
        const requestRuns = latest.current.runs;
        if (!current()) break;
        const batches = await Promise.all(requestRuns.map(async (run) => {
          const [artifacts, metrics, events] = await Promise.allSettled([
            fetchJson<ArtifactIndex>(`/api/runs/${run.run_id}/artifacts?refresh=${["queued", "running", "stopping"].includes(run.status)}`),
            fetchJson<MetricPoint[]>(`/api/runs/${run.run_id}/metrics`),
            fetchJson<RunEvent[]>(`/api/runs/${run.run_id}/events.json?limit=80`),
          ]);
          return { run, artifacts, metrics, events };
        }));
        if (!current()) return;
        const read = <T,>(result: PromiseSettledResult<T>, resource: string, failures: Set<string>) => {
          if (result.status === "fulfilled") return result.value;
          failures.add(`${resource}: ${userErrorMessage(result.reason)}`);
        };
        setSnapshot((previous) => {
          const errors = new Set<string>();
          const artifactErrors = new Set<string>();
          const cached = previous?.key === runKey ? previous : null;
          const artifacts: BoundRunArtifact[] = [];
          const metrics: BoundMetricPoint[] = [];
          const events: BoundRunEvent[] = [];
          const currentRuns = new Map(latest.current.runs.map((run) => [run.run_id, run]));
          for (const batch of batches) {
            const run = currentRuns.get(batch.run.run_id) ?? batch.run;
            const runLabel = `${run.project_name} \u00b7 ${run.run_id.slice(0, 6)}`;
            const index = read(batch.artifacts, "Artifacts", artifactErrors);
            artifacts.push(...(index?.artifacts ?? cached?.artifacts.filter((item) => item.run_id === run.run_id) ?? [])
              .map((artifact) => ({ ...artifact, run_id: run.run_id, run_label: runLabel, workflow_name: workflowName(run) })));
            const points = read(batch.metrics, "Metrics", errors);
            metrics.push(...(points ?? cached?.metrics.filter((item) => item.run_id === run.run_id) ?? [])
              .map((point) => ({ ...point, run_id: run.run_id })));
            const runEvents = read(batch.events, "Events", errors);
            events.push(...(runEvents ?? cached?.events.filter((item) => item.run_id === run.run_id) ?? [])
              .map((event) => ({ ...event, run_id: run.run_id })));
          }
          events.sort((left, right) => right.timestamp.localeCompare(left.timestamp));
          return {
            key: runKey, artifacts, metrics, events,
            error: [...artifactErrors, ...errors].join(" \u00b7 ") || null,
            artifactError: [...artifactErrors].join(" \u00b7 ") || null,
          };
        });
      } while (current() && request.rerun);
    } finally {
      if (inFlight.current === request) {
        inFlight.current = null;
        if (current()) setLoading(false);
      }
    }
  }, [runKey]);

  useEffect(() => {
    live.current = true;
    generation.current += 1;
    void refresh();
    return () => {
      live.current = false;
      generation.current += 1;
      inFlight.current = null;
    };
  }, [refresh]);

  useEffect(() => {
    const previous = previousActivity.current;
    previousActivity.current = { key: runKey, active };
    if (previous && previous.key === runKey && previous.active !== active) {
      if (inFlight.current) inFlight.current.rerun = true;
      else void refresh();
    }
    const timer = active ? window.setInterval(() => void refresh(), 2500) : null;
    return () => {
      if (timer !== null) window.clearInterval(timer);
    };
  }, [active, refresh, runKey]);

  const data = snapshot?.key === runKey ? snapshot : null;
  return {
    boundRuns, artifacts: data?.artifacts ?? [], metrics: data?.metrics ?? [],
    events: data?.events ?? [], error: data?.error ?? null, artifactError: data?.artifactError ?? null,
    loading: boundRuns.length > 0 && (loading || !data), refresh,
    history: {
      query, page, pageCount, count: matching.length,
      setQuery: (value: string) => setHistory({ binding, workflowId, scope, query: value, page: 0 }),
      setPage: (value: number) => setHistory({ binding, workflowId, scope, query, page: Math.max(0, Math.min(value, pageCount - 1)) }),
    },
  };
}
