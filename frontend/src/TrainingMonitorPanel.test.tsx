import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { TrainingMonitorPanel } from "./TrainingMonitorPanel";
import type { BoundRunEvent, RunRecord } from "./studio-types";

describe("training monitor events", () => {
  it("exposes full stage and event text when the display is truncated", () => {
    const run: RunRecord = {
      run_id: "run-1", project_name: "Demo", output_dir: "", status: "running",
      stage: "A long training stage", current_step: 1, total_steps: 10, latest_metrics: {},
    };
    const event: BoundRunEvent = {
      run_id: "run-1", index: 1, timestamp: "2026-12-01T10:00:00Z", level: "info", kind: "stage",
      message: "A long event message with details", payload: {},
    };
    render(<TrainingMonitorPanel runs={[run]} metrics={[]} events={[event]} windowPoints={20} selectedRunId="run-1" />);
    expect(screen.getByTitle(run.stage).textContent).toBe(run.stage);
    expect(screen.getByTitle(event.message).textContent).toBe(event.message);
  });
});
