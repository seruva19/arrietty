import { useCallback, useEffect, useRef, useState } from "react";
import type { ArtifactIndex, MetricPoint, RunRecord } from "./studio-types";
import { userErrorMessage } from "./studio-api-errors";
import { fetchJson } from "./studio-utils";

const EMPTY_INDEX: ArtifactIndex = { version: 1, run_dir: "", artifacts: [] };

export function useRunReviewData(run: RunRecord | null) {
  const runId = run?.run_id ?? null;
  const active = !!run && ["queued", "running", "stopping"].includes(run.status);
  const [artifacts, setArtifacts] = useState<ArtifactIndex>(EMPTY_INDEX);
  const [metrics, setMetrics] = useState<MetricPoint[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const live = useRef(false);
  const generation = useRef(0);
  const inFlight = useRef<{ rerun: boolean } | null>(null);
  const previousActivity = useRef<{ key: string | null; active: boolean } | null>(null);
  const latestRun = useRef(run);
  latestRun.current = run;

  const refresh = useCallback(async () => {
    const token = generation.current;
    const current = () => live.current && generation.current === token &&
      (latestRun.current?.run_id ?? null) === runId;
    if (!current()) return;
    if (!latestRun.current) {
      setArtifacts(EMPTY_INDEX);
      setMetrics([]);
      setError(null);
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
        const requestRun = latestRun.current;
        if (!current() || !requestRun) break;
        const pending: Promise<unknown>[] = [];
        try {
          const artifactRequest = fetchJson<ArtifactIndex>(`/api/runs/${requestRun.run_id}/artifacts?refresh=${["queued", "running", "stopping"].includes(requestRun.status)}`);
          pending.push(artifactRequest);
          const metricRequest = fetchJson<MetricPoint[]>(`/api/runs/${requestRun.run_id}/metrics`);
          pending.push(metricRequest);
          const [nextArtifacts, nextMetrics] = await Promise.all([artifactRequest, metricRequest]);
          if (!current()) return;
          setArtifacts(nextArtifacts);
          setMetrics(nextMetrics);
          setError(null);
        } catch (reason) {
          if (current()) setError(userErrorMessage(reason));
        } finally {
          // A failed endpoint can leave its siblings in flight.
          await Promise.allSettled(pending);
        }
      } while (current() && request.rerun);
    } finally {
      if (inFlight.current === request) {
        inFlight.current = null;
        if (current()) setLoading(false);
      }
    }
  }, [runId]);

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
    previousActivity.current = { key: runId, active };
    if (previous && previous.key === runId && previous.active !== active) {
      if (inFlight.current) inFlight.current.rerun = true;
      else void refresh();
    }
    const timer = active ? window.setInterval(() => void refresh(), 5000) : null;
    return () => {
      if (timer !== null) window.clearInterval(timer);
    };
  }, [active, refresh, runId]);

  return { artifacts, metrics, error, loading, refresh };
}
