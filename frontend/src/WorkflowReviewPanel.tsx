import { useMemo, useState } from "react";
import { isSupportedWorkflowMediaName, portableArtifactDownloadName } from "./audio-workflow-metadata";
import { AdapterPackagePanel } from "./AdapterPackagePanel";
import { OutputStageMonitor } from "./InspectorNodeWidgets";
import { DawExportAction } from "./DawExportAction";
import type { ArrangeImportBundle } from "./daw/ArrangeWorkspace";
import { PairedReviewPanel } from "./PairedReviewPanel";
import type { PairedCommit } from "./studio-paired-checkpoint";
import { ABCReviewPanel } from "./ABCReviewPanel";
import { CheckpointStackPanel } from "./CheckpointStackPanel";
import { EpochSampleStack } from "./EpochSampleStack";
import { TrainingMonitorPanel } from "./TrainingMonitorPanel";
import { RunLogs, RunPassport } from "./RunDetails";
import { WorkflowBindingBar } from "./WorkflowBindingBar";
import {
  connectedSourceNode,
  runScope,
  transientField,
  upstreamSourceNodes,
  workflowBinding,
} from "./studio-review-bindings";
import type { BoundRunArtifact, CatalogNodeType, FieldSpec, GraphNode, GraphSpec, RunRecord } from "./studio-types";
import { useWorkflowReviewData } from "./useWorkflowReviewData";

type WorkflowReviewPanelProps = {
  wideReview?: boolean;
  onToggleWideReview?: () => void;
  graph: GraphSpec;
  runs: RunRecord[];
  runsError?: string | null;
  refreshRuns?: () => void;
  selectedRunId: string | null;
  selectedNode: GraphNode | null;
  selectedNodeType: CatalogNodeType | null;
  onSelectRun: (runId: string) => void;
  onParamChange: (nodeId: string, field: FieldSpec, value: unknown) => void;
  editorTabId?: string | null;
  workflowRunId?: string;
  onCommitPairedCheckpoint?: PairedCommit;
  launchGraph: (sinkNodeId?: string) => void;
  isLaunching: boolean;
  onOpenInArrange?: (bundle: ArrangeImportBundle) => void;
};

export function WorkflowReviewPanel(props: WorkflowReviewPanelProps) {
  const [view, setView] = useState<"activity" | "paired">("activity");
  const [legacyByWorkflow, setLegacyByWorkflow] = useState<Record<string, string>>({});
  const nodeType = props.selectedNode?.type || "";
  const isInference = nodeType.startsWith("inference_");
  const binding = isInference ? props.graph.name : workflowBinding(props.graph, props.selectedNode);
  const scope = isInference ? "all" : runScope(props.selectedNode);
  const workflowId = binding === props.graph.name.trim() ? props.workflowRunId : undefined;
  const sinkId = isInference ? props.selectedNode?.id : undefined;
  const legacyScope = JSON.stringify([workflowId, sinkId]);
  const legacyRuns = workflowId ? props.runs.filter((run) =>
    !run.workflow_id && (!sinkId || !run.sink_node_id || run.sink_node_id === sinkId)
    && (run.workflow_name || run.project_name).trim() === binding) : [];
  const legacyRunId = legacyRuns.find((run) => run.run_id === legacyByWorkflow[legacyScope])?.run_id;
  const scopedRuns = useMemo(() => sinkId ? props.runs.filter((run) =>
    run.sink_node_id === sinkId || (!run.sink_node_id && run.run_id === legacyRunId)) : props.runs,
  [legacyRunId, props.runs, sinkId]);
  const review = useWorkflowReviewData(scopedRuns, binding, scope, workflowId, legacyRunId);
  const samples = review.artifacts.filter((artifact) => artifact.kind === "sample");
  const setParam = (key: string, value: unknown) => {
    if (props.selectedNode) props.onParamChange(props.selectedNode.id, transientField(key), value);
  };

  return (
    <div className="runtime-panel">
      <header className="runtime-panel-header">
        <div>
          <span className="panel-eyebrow"><b>Runs</b><span>{binding}</span></span>
          <h2>Workflow runs</h2>
          <p>Runs and outputs produced by this workflow.</p>
        </div>
        <div className="review-header-actions">
          {props.onToggleWideReview ? <button type="button" className="panel-refresh"
            aria-pressed={props.wideReview} onClick={props.onToggleWideReview}>Wide view</button> : null}
          <button type="button" className="panel-refresh" onClick={() => { props.refreshRuns?.(); void review.refresh(); }}>
            {review.loading ? "Syncing" : "Refresh"}
          </button>
        </div>
      </header>

      {props.runsError ? <div className="review-error" role="alert">Unable to load runs. {props.runsError}</div> : null}
      {workflowId && legacyRuns.length ? (
        <label className="inspector-field">
          <span>Include older run</span>
          <select value={legacyRunId ?? ""} onChange={(event) => {
            const id = event.target.value;
            setLegacyByWorkflow((current) => ({ ...current, [legacyScope]: id }));
          }}>
            <option value="">Choose by run ID</option>
            {legacyRuns.map((run) => <option key={run.run_id} value={run.run_id}>{run.run_id} · {run.status}</option>)}
          </select>
          <small>These runs have no workflow ID. Check the run ID before including one.</small>
        </label>
      ) : null}

      <div className="stack-toolbar" role="group" aria-label="Review view">
        <button type="button" className="text-button" aria-pressed={view === "activity"} onClick={() => setView("activity")}>Activity</button>
        <button type="button" className="text-button" aria-pressed={view === "paired"} onClick={() => setView("paired")}>Paired A/B</button>
      </div>

      {scope === "all" && review.history ? (
        <div className="workflow-run-history">
          <label>
            <span>Search runs</span>
            <input type="search" value={review.history.query} placeholder="Name, ID, variant or status"
              onChange={(event) => review.history.setQuery(event.currentTarget.value)} />
          </label>
          <div className="stack-toolbar">
            <button type="button" className="drawer-btn" disabled={review.history.page === 0}
              onClick={() => review.history.setPage(review.history.page - 1)}>Newer</button>
            <span aria-live="polite">
              {review.history.count ? `Page ${review.history.page + 1} of ${review.history.pageCount}` : "No matching runs"}
            </span>
            <button type="button" className="drawer-btn" disabled={review.history.page + 1 >= review.history.pageCount}
              onClick={() => review.history.setPage(review.history.page + 1)}>Older</button>
          </div>
        </div>
      ) : null}

      {view === "paired" ? (
        <PairedReviewPanel
          key={JSON.stringify([props.editorTabId, binding, sinkId])}
          workflow={binding}
          graph={props.graph}
          selectedNode={props.selectedNode}
          samples={samples}
          samplesLoading={review.loading}
          samplesError={review.artifactError}
          onRefreshSamples={review.refresh}
          tabId={props.editorTabId}
          onCommit={props.onCommitPairedCheckpoint}
        />
      ) : <>
      {props.selectedNode && ["checkpoint_index", "epoch_sample_stack", "training_monitor", "metrics_timeline", "folkrnn_abc_review"].includes(nodeType) ? (
        <WorkflowBindingBar
          binding={binding}
          scope={scope}
          runs={props.runs}
          onBindingChange={(value) => setParam("workflow_name", value)}
          onScopeChange={(value) => setParam("run_scope", value)}
        />
      ) : null}

      {review.error ? <div className="review-error">{review.error}</div> : null}

      <div className="runtime-panel-content">
        {samples.length > 0 && nodeType !== "inference_folkrnn" ? (
          <OutputStageMonitor
            samples={samples}
            running={props.isLaunching}
            onOpenPaired={() => setView("paired")}
          />
        ) : null}
        {nodeType === "checkpoint_index" && props.selectedNode ? (
          <CheckpointStackPanel
            node={props.selectedNode}
            artifacts={review.artifacts}
            onParamChange={props.onParamChange}
            onSelectRun={props.onSelectRun}
          />
        ) : null}
        {nodeType === "epoch_sample_stack" ? <EpochSampleStack samples={samples} /> : null}
        {nodeType === "folkrnn_abc_review" ? <ABCReviewPanel artifacts={review.artifacts} loading={review.loading} /> : null}
        {["training_monitor", "metrics_timeline"].includes(nodeType) ? (
          <TrainingMonitorPanel
            runs={review.boundRuns}
            metrics={review.metrics}
            events={review.events}
            windowPoints={Number(props.selectedNode?.params.window_points || 120)}
            selectedRunId={props.selectedRunId}
          />
        ) : null}
        {isInference && props.selectedNode ? (
          <InferenceReview
            graph={props.graph}
            node={props.selectedNode}
            samples={samples}
            artifacts={review.artifacts}
            loading={review.loading}
            runs={review.boundRuns}
            metrics={review.metrics}
            events={review.events}
            selectedRunId={props.selectedRunId}
            launchGraph={props.launchGraph}
            isLaunching={props.isLaunching}
          />
        ) : null}
        {nodeType === "adapter_package" && props.selectedNode ? (
          <AdapterPackagePanel
            checkpointNode={connectedSourceNode(props.graph, props.selectedNode.id, "checkpoints")}
            workflow={binding}
            samples={samples}
            samplesLoading={review.loading}
            samplesError={review.artifactError}
          />
        ) : null}
        {!props.selectedNode || !(
          ["checkpoint_index", "epoch_sample_stack", "training_monitor", "metrics_timeline", "adapter_package", "folkrnn_abc_review"].includes(nodeType)
          || isInference
        ) ? (
          <WorkflowRunList runs={review.boundRuns} artifacts={review.artifacts} loading={review.loading} artifactsError={review.artifactError} events={review.events} runsError={props.runsError} selectedRunId={props.selectedRunId} onSelectRun={props.onSelectRun} onOpenInArrange={props.onOpenInArrange} />
        ) : null}
      </div>
      </>}
    </div>
  );
}

function InferenceReview(props: {
  graph: GraphSpec;
  node: GraphNode;
  samples: BoundRunArtifact[];
  artifacts: BoundRunArtifact[];
  loading: boolean;
  runs: RunRecord[];
  metrics: ReturnType<typeof useWorkflowReviewData>["metrics"];
  events: ReturnType<typeof useWorkflowReviewData>["events"];
  selectedRunId: string | null;
  launchGraph: (sinkNodeId?: string) => void;
  isLaunching: boolean;
}) {
  const display = inferenceCheckpointDisplay(props.graph, props.node);
  const checkpoint = display.checkpoint;
  return (
    <div className="inference-review">
      <div className="runtime-callout">
        <span>Checkpoint</span><strong>{display.name}</strong><small>{display.detail}</small>
      </div>
      <button
        type="button"
        className="drawer-btn drawer-btn-primary runtime-primary-action"
        disabled={!checkpoint || props.isLaunching}
        onClick={() => props.launchGraph(props.node.id)}
      >{props.isLaunching ? "Starting comparison…" : props.node.type === "inference_folkrnn" ? "Generate ABC samples" : "Generate base vs trained"}</button>
      <section className="runtime-subsection">
        {props.node.type === "inference_folkrnn" ? (
          <ABCReviewPanel artifacts={props.artifacts} loading={props.loading} />
        ) : (
          <><div className="stack-toolbar"><span>Base vs trained</span><span>{props.samples.length}</span></div><EpochSampleStack samples={props.samples} /></>
        )}
      </section>
      <section className="runtime-subsection">
        <div className="stack-toolbar"><span>Inference telemetry</span></div>
        <TrainingMonitorPanel runs={props.runs} metrics={props.metrics} events={props.events} windowPoints={80} selectedRunId={props.selectedRunId} />
      </section>
    </div>
  );
}

export function inferenceCheckpointDisplay(graph: GraphSpec, node: GraphNode) {
  const matches = upstreamSourceNodes(graph, node.id, "checkpoints", "checkpoint_index");
  if (!matches.length) {
    return { checkpoint: null, name: "No checkpoint stack", detail: "connect a Checkpoint Stack" };
  }
  if (matches.length > 1) {
    return { checkpoint: null, name: "Multiple checkpoint stacks", detail: "resolve graph wiring" };
  }
  const checkpoint = matches[0] || null;
  const selectedName = String(checkpoint?.params.selected_checkpoint_name || "").trim();
  const selectedPath = String(checkpoint?.params.selected_checkpoint_path || "").trim();
  return {
    checkpoint,
    name: selectedName || (selectedPath ? "Selected checkpoint" : "Auto latest"),
    detail: `from ${String(checkpoint?.params.workflow_name || graph.name)}`,
  };
}

function WorkflowRunList({ runs, artifacts, loading, artifactsError, events, runsError, selectedRunId, onSelectRun, onOpenInArrange }: {
  events: ReturnType<typeof useWorkflowReviewData>["events"];
  runs: RunRecord[];
  artifacts: BoundRunArtifact[];
  loading: boolean;
  artifactsError: string | null;
  runsError?: string | null;
  selectedRunId: string | null;
  onSelectRun: (runId: string) => void;
  onOpenInArrange?: (bundle: ArrangeImportBundle) => void;
}) {
  const [packageSource, setPackageSource] = useState<{ runId: string; artifactId: string } | null>(null);
  const [copyNotice, setCopyNotice] = useState<{ runId: string; message: string } | null>(null);
  if (!runs.length) return runsError ? null : <div className="review-empty">No runs belong to this workflow yet.</div>;
  const selectedRun = runs.find((run) => run.run_id === selectedRunId);
  const preparingDependencies = selectedRun?.stage === "environment"
    && ["queued", "running"].includes(selectedRun.status);
  const dependencyStep = events.filter((event) => event.run_id === selectedRunId && event.kind === "environment")
    .reduce<(typeof events)[number] | undefined>((latest, event) =>
      !latest || event.index > latest.index ? event : latest, undefined);
  const logScope = events.find((event) => event.run_id === selectedRunId && event.kind === "log_scope");
  const selectedArtifacts = artifacts.filter((artifact) => artifact.run_id === selectedRunId);
  return (
    <div className="workflow-run-list">
      <div className="run-selector" role="group" aria-label="Workflow runs">
        {runs.map((run) => (
          <button
            key={run.run_id}
            type="button"
            className={`workflow-run-row ${run.run_id === selectedRunId ? "active" : ""}`}
            aria-pressed={run.run_id === selectedRunId}
            onClick={() => onSelectRun(run.run_id)}
          >
            <span className={`run-state-dot state-${run.status}`} />
            <span><strong>{run.status}</strong><small>{run.stage} · {run.run_id.slice(0, 8)}</small></span>
            <code>{run.current_step}/{run.total_steps || "?"}</code>
          </button>
        ))}
      </div>
      {selectedRun ? (
        <section className="runtime-callout" aria-label="Selected run details">
          <span>Selected run</span>
          <strong>{selectedRun.status} · {preparingDependencies ? "Preparing dependencies" : selectedRun.stage}</strong>
          {preparingDependencies ? (
            <div role="status">
              <progress aria-label="Preparing dependencies" />
              <p>{dependencyStep?.message || "Preparing the backend environment…"}</p>
              <small>The first run can take several minutes while dependencies are installed.</small>
            </div>
          ) : null}
          <small>{selectedRun.run_id}</small>
          {selectedRun.sink_node_id ? <small>Run output {selectedRun.sink_node_id}</small> : null}
          {selectedRun.graph_path ? (
            <a href={`/api/runs/${encodeURIComponent(selectedRun.run_id)}/graph`} download>Download workflow snapshot</a>
          ) : null}
          {selectedRun.started_at ? <small>Started: {selectedRun.started_at}</small> : null}
          {selectedRun.finished_at ? <small>Finished: {selectedRun.finished_at}</small> : null}
          {selectedRun.error ? <small>Error: {selectedRun.error}</small> : null}
          {logScope ? <small>{logScope.message}</small> : null}
          <RunPassport run={selectedRun} />
          <RunLogs run={selectedRun} />
          <span>Artifacts</span>
          {selectedArtifacts.length > 0 ? (
            <div className="artifact-actions">
              <DawExportAction
                artifacts={selectedArtifacts}
                title={`Run ${selectedRun.run_id.slice(0, 8)}`}
              />
              {(() => {
                const arrangeItems = selectedArtifacts
                  .filter((a) => !a.is_directory && Boolean(a.path) && /\.(wav|flac|mp3|ogg|m4a|opus|aac|webm|aiff?|mid|midi)$/i.test(a.relative_path))
                  .map((a) => ({
                    name: a.name || a.relative_path.split(/[\\/]/).pop() || "Track",
                    sourcePath: a.path!,
                    kind: /\.(mid|midi)$/i.test(a.relative_path) ? ("midi" as const) : ("audio" as const),
                  }));
                return onOpenInArrange && arrangeItems.length > 0 ? (
                  <button
                    type="button"
                    className="drawer-btn"
                    onClick={() => onOpenInArrange({
                      title: `Run ${selectedRun.run_id.slice(0, 8)}`,
                      items: arrangeItems,
                    })}
                  >
                    Open in Arrange
                  </button>
                ) : null;
              })()}
            </div>
          ) : null}
          {selectedArtifacts.map((artifact) => {
            const url = `/api/runs/${encodeURIComponent(artifact.run_id)}/artifacts/${encodeURIComponent(artifact.artifact_id)}/content`;
            const audio = !artifact.is_directory && artifact.kind === "sample" && /\.(wav|flac|mp3|ogg|m4a|opus|aac|webm|aiff?)$/i.test(artifact.relative_path);
            return <div key={artifact.artifact_id} className="run-artifact">
              <strong>{artifact.name}</strong>
              <small>{artifact.kind} · {artifact.is_directory ? "Folder" : `${artifact.size_bytes.toLocaleString()} bytes`}</small>
              <small>{artifact.relative_path}</small>
              {audio ? <audio controls preload="none" src={url} aria-label={`Listen to ${artifact.relative_path}`} /> : null}
              <div className="artifact-actions">
                {artifact.path ? <button type="button" className="drawer-btn" aria-label={`Copy path for ${artifact.relative_path}`}
                  onClick={() => { void (async () => {
                    try {
                      await navigator.clipboard.writeText(artifact.path!);
                      setCopyNotice({ runId: artifact.run_id, message: "Path copied." });
                    } catch {
                      setCopyNotice({ runId: artifact.run_id, message: "Could not copy path." });
                    }
                  })(); }}>Copy path</button> : null}
                {!artifact.is_directory ? (
                  <a href={url} download aria-label={`Download ${artifact.relative_path}`}>Download</a>
                ) : null}
                {!artifact.is_directory && isSupportedWorkflowMediaName(artifact.relative_path || artifact.name) ? (
                  <a
                    href={`${url}?metadata=portable`}
                    download={portableArtifactDownloadName(artifact.name || artifact.relative_path)}
                    aria-label={`Share portable ${artifact.relative_path}`}
                  >
                    Share Portable
                  </a>
                ) : null}
                {["adapter", "checkpoint", "weights"].includes(artifact.kind) ? (
                  <button type="button" className="drawer-btn" aria-label={`Package ${artifact.relative_path}`}
                    onClick={() => setPackageSource({ runId: artifact.run_id, artifactId: artifact.artifact_id })}>Package…</button>
                ) : null}
              </div>
              {packageSource?.runId === artifact.run_id && packageSource.artifactId === artifact.artifact_id ? (
                <AdapterPackagePanel sourceArtifact={artifact} workflow={artifact.workflow_name} samples={selectedArtifacts} />
              ) : null}
            </div>;
          })}
          {!selectedArtifacts.length ? <small>{loading ? "Loading artifacts…" : artifactsError ? "Artifacts unavailable." : "No artifacts indexed."}</small> : null}
          {copyNotice?.runId === selectedRun.run_id ? <small role="status">{copyNotice.message}</small> : null}
        </section>
      ) : null}
    </div>
  );
}
