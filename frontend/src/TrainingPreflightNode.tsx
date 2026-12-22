import type { PreflightItem } from "./studio-preflight";

export function TrainingPreflightNode({ items }: { items: PreflightItem[] }) {
  const errors = items.filter((item) => item.state === "error").length;
  const checksDatasetOnServer = items.some((item) => item.label === "Backend" && item.value === "acestep")
    && items.some((item) => item.label === "Dataset" && item.state === "warning");
  return (
    <div className="node-preflight nodrag nowheel">
      <div className={`node-preflight-status ${errors ? "error" : "ready"}`}>
        <span>{errors ? `${errors} blockers` : "Local graph checks passed"}</span>
        <strong>{errors ? "Fix graph" : "✓"}</strong>
      </div>
      {checksDatasetOnServer ? (
        <small>Use Validate to check the CSV manifest and its audio paths on the server.</small>
      ) : null}
      <div className="node-preflight-list">
        {items.map((item) => (
          <div key={item.label} className={`node-preflight-row ${item.state}`}>
            <span>{item.label}</span><strong>{item.value}</strong>
          </div>
        ))}
      </div>
    </div>
  );
}
