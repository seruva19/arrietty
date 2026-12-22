import { MetricsTimeline } from "./MetricsTimeline";
import { RunLogs, RunPassport } from "./RunDetails";
import type { BoundMetricPoint, BoundRunEvent, RunRecord } from "./studio-types";

type TrainingMonitorPanelProps = {
  runs: RunRecord[];
  metrics: BoundMetricPoint[];
  events: BoundRunEvent[];
  windowPoints: number;
  selectedRunId: string | null;
};

function findMetric(values: Record<string, unknown>, names: string[]) {
  for (const name of names) {
    const entry = values[name];
    if (typeof entry === "number" && Number.isFinite(entry)) return entry;
  }
  return null;
}

function formatDuration(seconds: number) {
  if (seconds < 60) return `${Math.round(seconds)}s`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ${Math.round(seconds % 60)}s`;
  return `${Math.floor(seconds / 3600)}h ${Math.round((seconds % 3600) / 60)}m`;
}

function formatKpi(kind: string, value: number | null) {
  if (value === null) return "—";
  if (kind === "memory") return value >= 1024 ? `${(value / 1024).toFixed(1)} GB` : `${value.toFixed(0)} MB`;
  if (kind === "speed") return `${value.toFixed(2)}/s`;
  if (kind === "eta") return formatDuration(value);
  if (kind === "loss") return value.toPrecision(4);
  if (kind === "lr") return value.toExponential(2);
  return value.toFixed(2);
}

export function TrainingMonitorPanel({
  runs,
  metrics,
  events,
  windowPoints,
  selectedRunId,
}: TrainingMonitorPanelProps) {
  const run = runs.find((candidate) => candidate.run_id === selectedRunId)
    || runs.find((candidate) => ["queued", "running", "stopping"].includes(candidate.status)) || runs[0] || null;
  if (!run) return <div className="review-empty">No runs are bound to this monitor yet.</div>;
  const points = metrics.filter((point) => point.run_id === run.run_id).slice(-windowPoints);
  const latestPoint = points.at(-1)?.metrics || {};
  const values = { ...run.latest_metrics, ...latestPoint };
  const loss = findMetric(values, ["loss", "train_loss", "total_loss"]);
  const speed = findMetric(values, ["steps_per_second", "throughput", "it_per_sec"]);
  const vram = findMetric(values, ["vram_peak_mb", "vram_reserved_mb", "vram_process_mb", "peak_vram_mb"]);
  const ram = findMetric(values, ["ram_rss_mb", "rss_mb", "memory_mb"]);
  const eta = findMetric(values, ["eta_seconds"]);
  const lr = findMetric(values, ["lr", "learning_rate"]);
  const progress = run.total_steps > 0 ? Math.min((run.current_step / run.total_steps) * 100, 100) : 0;
  const visibleEvents = events
    .filter((event) => event.run_id === run.run_id && !["log", "raw_log", "metric"].includes(event.kind))
    .slice(0, 8);

  return (
    <div className="training-monitor">
      <div className="monitor-run-head">
        <div>
          <span className={`run-state-dot state-${run.status}`} />
          <strong>{run.status}</strong>
          <small title={run.stage}>{run.stage}</small>
        </div>
        <code>{run.run_id.slice(0, 8)}</code>
      </div>
      <div className="monitor-progress">
        <span style={{ width: `${progress}%` }} />
      </div>
      <div className="telemetry-grid">
        <Kpi label="loss" value={formatKpi("loss", loss)} />
        <Kpi label="speed" value={formatKpi("speed", speed)} />
        <Kpi label="VRAM" value={formatKpi("memory", vram)} />
        <Kpi label="RAM" value={formatKpi("memory", ram)} />
        <Kpi label="ETA" value={formatKpi("eta", eta)} />
        <Kpi label="LR" value={formatKpi("lr", lr)} />
      </div>
      <div className="monitor-chart">
        <MetricsTimeline points={points} />
      </div>
      <div className="monitor-events">
        <div className="stack-toolbar"><span>Run events</span><span>{run.current_step}/{run.total_steps || "?"}</span></div>
        {visibleEvents.map((event) => (
          <div key={`${event.run_id}:${event.index}`} className={`monitor-event level-${event.level}`}>
            <span>{event.kind}</span>
            <p title={event.message}>{event.message}</p>
            <time>{new Date(event.timestamp).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</time>
          </div>
        ))}
        {!visibleEvents.length ? <div className="review-empty">Waiting for meaningful run events.</div> : null}
      </div>
      <RunPassport run={run} />
      <RunLogs run={run} />
    </div>
  );
}

function Kpi({ label, value }: { label: string; value: string }) {
  return <div className="telemetry-kpi"><span>{label}</span><strong>{value}</strong></div>;
}
