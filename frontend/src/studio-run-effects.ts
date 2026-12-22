import { useCallback, useEffect, useRef, useState } from "react";
import type { PushStatus, RunEvent, RunRecord, StatusLevel } from "./studio-types";
import { failureIdentity, userErrorMessage } from "./studio-api-errors";
import { shouldSurfaceRunEvent } from "./studio-run-progress";
import type { RunActivity } from "./studio-run-progress";
import { fetchJson } from "./studio-utils";

type RunPollingArgs = {
  runs: RunRecord[];
  setRuns: (value: RunRecord[] | ((current: RunRecord[]) => RunRecord[])) => void;
  setSelectedRunId: (value: string | ((current: string | null) => string | null)) => void;
  setStatusMessage: PushStatus;
};

export function useRunPolling({ runs, setRuns, setSelectedRunId, setStatusMessage }: RunPollingArgs) {
  const [runsError, setRunsError] = useState<string | null>(null);
  const [refreshVersion, setRefreshVersion] = useState(0);
  const refreshRuns = useCallback(() => setRefreshVersion((version) => version + 1), []);
  const failureRef = useRef<string | null>(null);
  const active = runs.some((run) => ["queued", "running", "stopping"].includes(run.status));
  useEffect(() => {
    let cancelled = false;
    let pending = false;
    const refreshRuns = async () => {
      if (cancelled || pending) return;
      pending = true;
      try {
        const payload = await fetchJson<RunRecord[]>("/api/runs");
        if (cancelled) return;
        setRuns(payload);
        setSelectedRunId((current) => current || payload[0]?.run_id || null);
        if (failureRef.current !== null) {
          failureRef.current = null;
          setRunsError(null);
        }
      } catch (error) {
        if (cancelled) return;
        const key = failureIdentity(error);
        if (failureRef.current !== key) {
          failureRef.current = key;
          const message = userErrorMessage(error);
          setRunsError(message);
          setStatusMessage(message, "error", { source: "runs" });
        }
      } finally {
        pending = false;
      }
    };
    void refreshRuns();
    const timer = window.setInterval(() => void refreshRuns(), active ? 1500 : 10000);
    return () => { cancelled = true; window.clearInterval(timer); };
  }, [active, refreshVersion, setRuns, setSelectedRunId, setStatusMessage]);
  return { runsError, refreshRuns };
}

function toStatusLevel(level: string): StatusLevel {
  const normalized = level.trim().toLowerCase();
  if (normalized === "error") return "error";
  if (normalized === "warning" || normalized === "warn") return "warning";
  if (normalized === "success") return "success";
  return "info";
}

type RunEventFeedArgs = {
  runs: RunRecord[];
  selectedRunId: string | null;
  pushStatus: PushStatus;
};

export function useRunEventFeed({ runs, selectedRunId, pushStatus }: RunEventFeedArgs) {
  const cursorsRef = useRef<Record<string, number>>({});
  const failureRef = useRef<string | null>(null);
  const runsRef = useRef<RunRecord[]>(runs);
  const watchedRuns = runs.filter(
    (run) => run.run_id === selectedRunId || ["queued", "running", "stopping"].includes(run.status),
  );
  const runKey = watchedRuns.map((run) => run.run_id).join("|");

  useEffect(() => { runsRef.current = runs; }, [runs]);
  useEffect(() => {
    const activeIds = new Set(runsRef.current.map((run) => run.run_id));
    for (const runId of Object.keys(cursorsRef.current)) {
      if (!activeIds.has(runId)) delete cursorsRef.current[runId];
    }
    if (!runKey) { failureRef.current = null; return; }
    let cancelled = false;
    let pending = false;
    const refreshEvents = async () => {
      if (cancelled || pending) return;
      pending = true;
      try {
        const watchedIds = new Set(runKey.split("|").filter(Boolean));
        const currentRuns = runsRef.current.filter((run) => watchedIds.has(run.run_id));
        const batches = await Promise.all(currentRuns.map(async (run) => {
          if (cursorsRef.current[run.run_id] === undefined
            && !["queued", "running", "stopping"].includes(run.status)) {
            // Do not replay historical terminal failures as fresh toasts.
            cursorsRef.current[run.run_id] = Number.MAX_SAFE_INTEGER;
            return { run, events: [] as RunEvent[] };
          }
          const after = cursorsRef.current[run.run_id] ?? -1;
          const events = await fetchJson<RunEvent[]>(
            `/api/runs/${run.run_id}/events.json?after=${after}&limit=32`,
          );
          return { run, events };
        }));
        if (cancelled) return;
        failureRef.current = null;
        const fresh = batches.flatMap(({ run, events }) => {
          const ordered = [...events].sort((left, right) => left.index - right.index);
          if (ordered.length) cursorsRef.current[run.run_id] = ordered[ordered.length - 1].index;
          return ordered.map((event) => ({ run, event }));
        });
        fresh.sort((left, right) => left.event.timestamp.localeCompare(right.event.timestamp));
        for (const { run, event } of fresh.filter(({ event }) => shouldSurfaceRunEvent(event))) {
          pushStatus(event.message, toStatusLevel(event.level), {
            source: run.project_name || run.run_id,
            runId: run.run_id,
            kind: event.kind,
            timestamp: event.timestamp,
            payload: event.payload,
          });
        }
      } catch (error) {
        if (cancelled) return;
        const key = JSON.stringify([runKey, failureIdentity(error)]);
        if (failureRef.current !== key) {
          failureRef.current = key;
          pushStatus(userErrorMessage(error), "error", { source: "events" });
        }
      } finally {
        pending = false;
      }
    };
    void refreshEvents();
    const timer = window.setInterval(() => void refreshEvents(), 3000);
    return () => { cancelled = true; window.clearInterval(timer); };
  }, [pushStatus, runKey]);
}

type RunDocumentTitleArgs = {
  graphName: string;
  run: RunRecord | null;
  progress: number;
  activity: RunActivity;
  isLaunching: boolean;
};

export function useRunDocumentTitle({
  graphName, run, progress, activity, isLaunching,
}: RunDocumentTitleArgs) {
  useEffect(() => {
    const workflow = graphName.trim() || "Untitled workflow";
    const appTitle = `${workflow} · Arrietty`;
    if (isLaunching) {
      document.title = `Starting… · ${appTitle}`;
    } else if (run && ["queued", "running", "stopping"].includes(run.status)) {
      const percentage = progress > 0 ? `${progress}% · ` : "";
      document.title = `${percentage}${activity.stageLabel} · ${appTitle}`;
    } else if (run?.status === "failed") {
      document.title = `Failed · ${appTitle}`;
    } else if (run?.status === "completed") {
      document.title = `Done · ${appTitle}`;
    } else {
      document.title = appTitle;
    }
  }, [activity.stageLabel, graphName, isLaunching, progress, run?.status]);
}
