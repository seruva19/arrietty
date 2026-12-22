import type { BoundRunArtifact, FieldSpec, GraphNode } from "./studio-types";
import { transientField } from "./studio-review-bindings";

type CheckpointStackPanelProps = {
  node: GraphNode;
  artifacts: BoundRunArtifact[];
  onParamChange: (nodeId: string, field: FieldSpec, value: unknown) => void;
  onSelectRun: (runId: string) => void;
};

function checkpointLabel(artifact: BoundRunArtifact) {
  if (artifact.step !== null && artifact.step !== undefined) return `Step ${artifact.step}`;
  if (artifact.epoch !== null && artifact.epoch !== undefined) return `Epoch ${artifact.epoch}`;
  return artifact.kind === "adapter" ? "Final adapter" : artifact.kind;
}

function humanBytes(value: number) {
  if (!value) return "directory";
  if (value < 1024 ** 2) return `${(value / 1024).toFixed(1)} KiB`;
  return `${(value / 1024 ** 2).toFixed(1)} MiB`;
}

export function CheckpointStackPanel({
  node,
  artifacts,
  onParamChange,
  onSelectRun,
}: CheckpointStackPanelProps) {
  const checkpoints = artifacts
    .filter((artifact) => ["checkpoint", "adapter", "weights"].includes(artifact.kind))
    .sort((left, right) => right.modified_at - left.modified_at);
  const selectedId = String(node.params.selected_checkpoint_id || "");
  const selectedRun = String(node.params.selected_run_id || "");
  const patch = (key: string, value: unknown) => {
    onParamChange(node.id, transientField(key), value);
  };
  const select = (artifact: BoundRunArtifact) => {
    patch("selected_run_id", artifact.run_id);
    patch("selected_checkpoint_id", artifact.artifact_id);
    patch("selected_checkpoint_name", artifact.name);
    patch("selected_checkpoint_path", artifact.path || "");
    patch("selected_checkpoint_step", artifact.step ?? artifact.epoch ?? "");
    onSelectRun(artifact.run_id);
  };
  const automatic = !selectedId;

  return (
    <div className="checkpoint-stack">
      <div className="stack-toolbar">
        <span>{checkpoints.length} checkpoints</span>
        <button
          type="button"
          className={`text-button ${automatic ? "active" : ""}`}
          onClick={() => {
            patch("selected_run_id", "");
            patch("selected_checkpoint_id", "");
            patch("selected_checkpoint_name", "");
            patch("selected_checkpoint_path", "");
            patch("selected_checkpoint_step", "");
          }}
        >Auto latest</button>
      </div>
      {automatic ? <p className="review-hint">The newest available checkpoint will be used at launch.</p> : null}
      <div className="checkpoint-list">
        {checkpoints.map((artifact) => {
          const active = artifact.artifact_id === selectedId && artifact.run_id === selectedRun;
          return (
            <button
              key={`${artifact.run_id}:${artifact.artifact_id}`}
              type="button"
              className={`checkpoint-row ${active ? "active" : ""}`}
              onClick={() => select(artifact)}
            >
              <span className="checkpoint-marker" />
              <span className="checkpoint-copy">
                <strong>{checkpointLabel(artifact)}</strong>
                <small>{artifact.run_label} · {artifact.name}</small>
              </span>
              <span className="checkpoint-size">{humanBytes(artifact.size_bytes)}</span>
            </button>
          );
        })}
        {!checkpoints.length ? (
          <div className="review-empty">No checkpoints are indexed for this workflow yet.</div>
        ) : null}
      </div>
    </div>
  );
}
