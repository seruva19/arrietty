import { useCallback, useEffect, useState } from "react";
import type { GraphSpec } from "./studio-types";
import { userErrorMessage } from "./studio-api-errors";
import { fetchJson } from "./studio-utils";

type Job = {
  id: string;
  name: string;
  sink_node_id: string;
  status: string;
  cancel_requested: boolean;
  cancel_error?: string | null;
  run_id: string | null;
  error: string | null;
};
type Snapshot = { yaml: string; command: string };

export function WorkflowJobQueue({ graph, sinkNodeId, needsOutput, workflowId, onSelectRun }: {
  graph: GraphSpec;
  sinkNodeId?: string;
  needsOutput?: boolean;
  workflowId?: string;
  onSelectRun: (id: string) => void;
}) {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [snapshotLabel, setSnapshotLabel] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [copied, setCopied] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const result = await fetchJson<{ jobs: Job[] }>("/api/job-queue");
      setJobs(result.jobs);
    } catch (reason) {
      setError(userErrorMessage(reason));
    }
  }, []);
  useEffect(() => {
    void refresh();
    const timer = window.setInterval(() => void refresh(), 2000);
    return () => window.clearInterval(timer);
  }, [refresh]);

  const perform = async (action: () => Promise<void>) => {
    setBusy(true);
    setError(null);
    setCopied(false);
    try { await action(); } catch (reason) { setError(userErrorMessage(reason)); }
    finally { setBusy(false); }
  };
  const submit = (path: string) => fetchJson<Snapshot | Job>(path, {
    method: "POST",
    body: JSON.stringify({ graph, sink_node_id: sinkNodeId, workflow_id: workflowId }),
  });
  const action = (id: string, operation: "cancel" | "move", direction?: "up" | "down") => perform(async () => {
    await fetchJson(`/api/job-queue/${encodeURIComponent(id)}/${operation}`, {
      method: "POST", ...(direction ? { body: JSON.stringify({ direction }) } : {}),
    });
    await refresh();
  });
  const pending = jobs.filter((job) => job.status === "pending");

  return (
    <section className="drawer-card" aria-label="Job queue">
      <div className="drawer-section-header"><h2>Job queue</h2></div>
      <p>Queue captures the selected output and runs one job at a time.</p>
      {needsOutput ? <p>Choose a run output in the top bar first.</p> : null}
      <div className="drawer-actions drawer-actions--grid">
        <button type="button" className="drawer-btn" disabled={busy || needsOutput} onClick={() => void perform(async () => {
          await submit("/api/job-queue");
          await refresh();
        })}>Enqueue workflow</button>
        <button type="button" className="drawer-btn" disabled={busy || needsOutput} onClick={() => void perform(async () => {
          const value = await submit("/api/graphs/snapshot") as Snapshot;
          setSnapshot(value);
          setSnapshotLabel(`${graph.name || "Workflow"} · ${sinkNodeId || "selected output"} snapshot`);
        })}>View compiled YAML</button>
      </div>
      {error ? <p role="alert">{error}</p> : null}
      {jobs.length ? <ol aria-label="Queued jobs">
        {jobs.map((job) => {
          const index = pending.findIndex((item) => item.id === job.id);
          return <li key={job.id}>
            <strong>{job.name}</strong> · {job.sink_node_id} · {job.cancel_requested && ["dispatching", "running"].includes(job.status) ? "cancelling" : job.status}
            {job.error ? <p>{job.error}</p> : null}
            {job.cancel_error ? <p role="status">{job.cancel_error}</p> : null}
            <div className="drawer-actions">
              {job.status === "pending" ? <>
                <button type="button" className="drawer-btn" disabled={busy || index === 0} aria-label={`Move ${job.name} up`} onClick={() => void action(job.id, "move", "up")}>↑</button>
                <button type="button" className="drawer-btn" disabled={busy || index === pending.length - 1} aria-label={`Move ${job.name} down`} onClick={() => void action(job.id, "move", "down")}>↓</button>
              </> : null}
              {["pending", "dispatching", "running"].includes(job.status) && !job.cancel_requested ? <button type="button" className="drawer-btn" disabled={busy} onClick={() => void action(job.id, "cancel")}>Cancel {job.name}</button> : null}
              <button type="button" className="drawer-btn" disabled={busy} onClick={() => void perform(async () => {
                setSnapshot(await fetchJson<Snapshot>(`/api/job-queue/${encodeURIComponent(job.id)}/snapshot`));
                setSnapshotLabel(`${job.name} · ${job.sink_node_id}`);
              })}>View {job.name} snapshot</button>
              {job.run_id ? <button type="button" className="drawer-btn" onClick={() => onSelectRun(job.run_id!)}>Open run</button> : null}
            </div>
          </li>;
        })}
      </ol> : <p>No queued jobs.</p>}
      {snapshot ? <div role="region" aria-label="Compiled workflow snapshot">
        <h3>{snapshotLabel}</h3>
        <pre style={{ maxHeight: "18rem", overflow: "auto", whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{snapshot.yaml}</pre>
        <p>CLI command (use PowerShell on Windows):</p>
        <pre style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{snapshot.command}</pre>
        <button type="button" className="drawer-btn" disabled={busy} onClick={() => void perform(async () => {
          await navigator.clipboard.writeText(snapshot.command);
          setCopied(true);
        })}>Copy CLI command</button>
        {copied ? <span role="status">Copied</span> : null}
      </div> : null}
    </section>
  );
}
