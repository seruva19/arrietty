import { useState } from "react";
import { DawExportAction } from "./DawExportAction";
import { EpochSampleStack } from "./EpochSampleStack";
import { ABCReviewPanel } from "./ABCReviewPanel";
import { AudioVisualMonitor } from "./AudioVisualMonitor";
import type { NodeTelemetry } from "./studio-node-telemetry";
import type { BoundRunArtifact } from "./studio-types";
import { isSupportedWorkflowMediaName, portableArtifactDownloadName } from "./audio-workflow-metadata";
import { artifactUrl } from "./useSampleWaveform";
import "./InspectorNodeWidgets.css";

function metricText(value: number | null, kind: "loss" | "speed" | "memory" | "eta" | "lr") {
  if (value === null) return "—";
  if (kind === "loss") return value.toPrecision(4);
  if (kind === "speed") return `${value.toFixed(2)}/s`;
  if (kind === "memory") return value >= 1024 ? `${(value / 1024).toFixed(1)}G` : `${value.toFixed(0)}M`;
  if (kind === "lr") return value.toExponential(1);
  if (value < 60) return `${Math.round(value)}s`;
  if (value < 3600) return `${Math.floor(value / 60)}m ${Math.round(value % 60)}s`;
  return `${Math.floor(value / 3600)}h ${Math.round((value % 3600) / 60)}m`;
}

function Metric({ label, value }: { label: string; value: string }) {
  return <div className="inspector-live-kpi"><span>{label}</span><strong>{value}</strong></div>;
}

function LossHistory({ values }: { values: number[] }) {
  if (values.length < 2) return <div className="inspector-live-empty">Waiting for loss history</div>;
  const low = Math.min(...values);
  const high = Math.max(...values);
  const spread = high - low || 1;
  const points = values.map((value, index) => {
    const x = (index / (values.length - 1)) * 100;
    const y = 26 - ((value - low) / spread) * 22;
    return `${x},${y}`;
  }).join(" ");
  return (
    <svg className="inspector-live-chart" viewBox="0 0 100 30" preserveAspectRatio="none" role="img" aria-label="Live loss history">
      <polyline points={points} />
    </svg>
  );
}

function artifactExportLabel(sample: BoundRunArtifact): string {
  const source = sample.relative_path || sample.name || "";
  const extMatch = /\.([a-z0-9]{2,5})$/i.exec(source);
  if (!extMatch) return "Download";
  const ext = extMatch[1].toUpperCase();
  if (["WAV", "FLAC", "MP3", "OGG", "M4A", "MIDI", "MID", "ABC"].includes(ext)) {
    return `Export ${ext}`;
  }
  return "Download";
}

export function OutputStageMonitor({
  samples,
  running = false,
  onOpenPaired,
}: {
  samples: BoundRunArtifact[];
  running?: boolean;
  onOpenPaired?: () => void;
}) {
  const [slot, setSlot] = useState<"base" | "lora">("lora");
  const baseSample = samples.find((item) => /(^|[^a-z0-9])base([^a-z0-9]|$)/i.test(`${item.relative_path} ${item.name}`)) || null;
  const loraSample = samples.find((item) => item !== baseSample && /(^|[^a-z0-9])(lora|trained|tuned|adapter|epoch)([^a-z0-9]|$)/i.test(`${item.relative_path} ${item.name}`))
    || samples.find((item) => item !== baseSample)
    || baseSample;
  const hasPair = Boolean(baseSample && loraSample && baseSample !== loraSample);
  const activeSample = running ? null : slot === "base" ? baseSample || loraSample : loraSample;
  const downloadHref = activeSample ? artifactUrl(activeSample.run_id, activeSample.artifact_id) : null;
  const canVisualize = Boolean(activeSample && /\.(wav|flac|mp3|ogg)$/i.test(activeSample.name || activeSample.relative_path || ""));

  return (
    <div className="output-stage" role="region" aria-label="Output Stage monitor">
      <div className="output-stage-head">
        <span className="output-stage-eyebrow">
          <span className={`output-stage-led ${running ? "output-stage-led--live" : activeSample ? "output-stage-led--ready" : ""}`} aria-hidden="true" />
          Output Stage
        </span>
        {hasPair && !running ? (
          <div className="output-stage-ab" role="group" aria-label="Stage source">
            <button type="button" className={slot === "base" ? "active" : ""} aria-pressed={slot === "base"} onClick={() => setSlot("base")}>BASE</button>
            <button type="button" className={slot === "lora" ? "active" : ""} aria-pressed={slot === "lora"} onClick={() => setSlot("lora")}>LORA</button>
          </div>
        ) : null}
        <span className="output-stage-mode-pill">{running ? "Running" : activeSample ? "Ready" : "Idle"}</span>
      </div>

      {canVisualize && activeSample ? (
        <AudioVisualMonitor sample={activeSample} defaultMode="both" compact label="Output stage waveform and mel spectrogram" />
      ) : null}

      <div className="output-stage-footer">
        <span className="output-stage-track" title={activeSample?.name || "No rendered take yet"}>
          {activeSample ? activeSample.name : running ? "Awaiting audio" : "Run workflow to monitor audio"}
        </span>
        <div className="output-stage-actions">
          {onOpenPaired && hasPair && !running ? (
            <button type="button" className="output-stage-btn" onClick={onOpenPaired}>Paired A/B</button>
          ) : null}
          {!running && samples.length > 0 ? (
            <DawExportAction artifacts={samples} title={activeSample?.name?.replace(/\.[^.]+$/, "") || "Output Stage"} compact />
          ) : null}
          {downloadHref && activeSample ? (
            <>
              <a className="output-stage-btn output-stage-btn--export" href={downloadHref} download={activeSample.name}>
                {artifactExportLabel(activeSample)}
              </a>
              {isSupportedWorkflowMediaName(activeSample.relative_path || activeSample.name) ? (
                <a
                  className="output-stage-btn"
                  href={`${downloadHref}?metadata=portable`}
                  download={portableArtifactDownloadName(activeSample.name || activeSample.relative_path)}
                  aria-label={`Share portable ${activeSample.name}`}
                >
                  Share Portable
                </a>
              ) : null}
            </>
          ) : null}
        </div>
      </div>
    </div>
  );
}

export function InspectorLiveMetrics({ telemetry }: { telemetry: NodeTelemetry }) {
  const progress = telemetry.totalSteps > 0
    ? Math.max(0, Math.min((telemetry.currentStep / telemetry.totalSteps) * 100, 100))
    : 0;
  const active = ["queued", "running", "stopping"].includes(telemetry.status);
  return (
    <section className="inspector-widget inspector-live" aria-label="Live training telemetry">
      <h4>Live training</h4>
      <div className="inspector-live-head">
        <span className={`inspector-live-dot ${active ? "inspector-live-dot--active" : ""}`} aria-hidden="true" />
        <strong>{telemetry.status}</strong><span>{telemetry.stage}</span>
        <span>{telemetry.currentStep}/{telemetry.totalSteps || "?"}</span>
      </div>
      <div className="inspector-live-progress" role="progressbar" aria-label="Training progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.round(progress)}>
        <span style={{ width: `${progress}%` }} />
      </div>
      <div className="inspector-live-grid">
        <Metric label="loss" value={metricText(telemetry.loss, "loss")} />
        <Metric label="speed" value={metricText(telemetry.speed, "speed")} />
        <Metric label="VRAM" value={metricText(telemetry.vramMb, "memory")} />
        <Metric label="RAM" value={metricText(telemetry.ramMb, "memory")} />
        <Metric label="ETA" value={metricText(telemetry.etaSeconds, "eta")} />
        <Metric label="LR" value={metricText(telemetry.learningRate, "lr")} />
      </div>
      <LossHistory values={telemetry.lossHistory} />
    </section>
  );
}

export function InspectorInferencePreview({ available, samples, running, compareBase, symbolic = false, onRunComparison }: {
  available: boolean;
  samples: BoundRunArtifact[];
  running: boolean;
  compareBase: boolean;
  symbolic?: boolean;
  onRunComparison?: () => void;
}) {
  const action = symbolic ? "ABC samples" : compareBase ? "comparison" : "samples";
  return (
    <section className="inspector-widget inspector-preview" aria-label={symbolic ? "ABC generation and review" : "Sample generation and playback"}>
      <h4>{symbolic ? "Scores" : "Samples"}</h4>
      {!symbolic && available ? <OutputStageMonitor samples={samples} running={running} /> : null}
      <button type="button" className="inspector-generate" disabled={running || !onRunComparison} onClick={() => onRunComparison?.()}>
        {running ? `Generating ${action}…` : `Generate ${action}`}
      </button>
      {symbolic ? <ABCReviewPanel artifacts={samples} loading={running} /> :
        available ? <EpochSampleStack samples={samples} compact /> : <p>Live sample data is unavailable.</p>}
    </section>
  );
}
