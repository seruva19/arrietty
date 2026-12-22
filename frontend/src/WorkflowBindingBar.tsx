import type { RunRecord } from "./studio-types";
import { workflowOptions } from "./studio-review-bindings";
import { CustomSelect } from "./CustomSelect";

type WorkflowBindingBarProps = {
  binding: string;
  scope: "all" | "latest";
  runs: RunRecord[];
  onBindingChange: (value: string) => void;
  onScopeChange: (value: "all" | "latest") => void;
};

export function WorkflowBindingBar({
  binding,
  scope,
  runs,
  onBindingChange,
  onScopeChange,
}: WorkflowBindingBarProps) {
  return (
    <div className="workflow-binding">
      <label>
        <span>Bound workflow</span>
        <CustomSelect label="Bound workflow" value={binding} onChange={onBindingChange} options={workflowOptions(runs, binding).map((name) => ({ value: name, label: name }))} />
      </label>
      <div className="panel-segmented" aria-label="Run scope">
        <button
          type="button"
          className={scope === "all" ? "active" : ""}
          onClick={() => onScopeChange("all")}
        >All runs</button>
        <button
          type="button"
          className={scope === "latest" ? "active" : ""}
          onClick={() => onScopeChange("latest")}
        >Latest</button>
      </div>
    </div>
  );
}
