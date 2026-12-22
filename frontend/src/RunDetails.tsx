import { useEffect, useState } from "react";
import type { RunRecord } from "./studio-types";
import { fetchJson } from "./studio-utils";

type LogStream = { text: string; truncated: boolean };
type LogSnapshot = { stdout: LogStream; stderr: LogStream };

export function RunPassport({ run }: { run: RunRecord }) {
  const passport = run.passport;
  const dataset = passport ? Object.entries(passport.dataset || {}) : [];
  return <section className="run-passport" aria-label="Run passport">
    <strong>Run passport</strong>
    <dl>
      <dt>Workflow</dt><dd>{passport?.workflow || run.workflow_name || run.project_name || "Unavailable"}</dd>
      <dt>Variant</dt><dd>{passport?.variant || run.model_variant || "Unavailable"}</dd>
      <dt>Dataset</dt><dd>{dataset.length ? dataset.map(([key, value]) => <div key={key}>{key}: {value}</div>) : "Unavailable"}</dd>
      <dt>Selected sink</dt><dd>{passport?.sink || run.sink_node_id || "Unavailable"}</dd>
      <dt>Output</dt><dd>{passport?.output || run.output_dir || "Unavailable"}</dd>
      {passport?.requested_output ? <><dt>Requested output</dt><dd>{passport.requested_output}</dd></> : null}
      {passport?.dsp_standin ? (
        <>
          <dt>Engine</dt>
          <dd><span className="node-dsp-standin-badge">DSP stand-in (not neural model)</span></dd>
        </>
      ) : null}
    </dl>
  </section>;
}

export function RunLogs({ run }: { run: RunRecord }) {
  const [stream, setStream] = useState<"stdout" | "stderr">("stdout");
  const [snapshot, setSnapshot] = useState<{ runId: string; logs: LogSnapshot | null; error: boolean } | null>(null);
  const active = ["queued", "running", "stopping"].includes(run.status);
  useEffect(() => {
    let cancelled = false;
    let pending = false;
    const refresh = async () => {
      if (pending) return;
      pending = true;
      try {
        const logs = await fetchJson<LogSnapshot>(`/api/runs/${encodeURIComponent(run.run_id)}/logs`);
        if (!cancelled) setSnapshot({ runId: run.run_id, logs, error: false });
      } catch {
        if (!cancelled) setSnapshot((previous) => ({
          runId: run.run_id, logs: previous?.runId === run.run_id ? previous.logs : null, error: true,
        }));
      } finally {
        pending = false;
      }
    };
    void refresh();
    const timer = active ? window.setInterval(() => void refresh(), 1500) : null;
    return () => { cancelled = true; if (timer !== null) window.clearInterval(timer); };
  }, [run.run_id, active]);
  const current = snapshot?.runId === run.run_id ? snapshot : null;
  const log = current?.logs?.[stream];
  return <section className="run-logs" aria-label="Run logs">
    <div className="stack-toolbar"><strong>Logs</strong>
      <div role="group" aria-label="Log stream">
        <button type="button" className="text-button" aria-pressed={stream === "stdout"} onClick={() => setStream("stdout")}>Stdout</button>
        <button type="button" className="text-button" aria-pressed={stream === "stderr"} onClick={() => setStream("stderr")}>Stderr</button>
      </div>
    </div>
    <small>Logs capture subprocess and isolated backend worker output. Shared in-process development output cannot be assigned to a run; see run events.</small>
    {current?.error ? <small role="status">Unable to refresh logs.</small> : null}
    {log?.truncated ? <small>Showing the most recent output; earlier text was discarded.</small> : null}
    <pre aria-label={`${stream} output`}>{log?.text || (current ? "No output yet." : "Loading logs…")}</pre>
  </section>;
}
