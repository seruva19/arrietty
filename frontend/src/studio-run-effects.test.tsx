import { renderHook } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import type { RunActivity } from "./studio-run-progress";
import type { RunRecord } from "./studio-types";
import { useRunDocumentTitle } from "./studio-run-effects";

const idleActivity = { stageLabel: "Ready" } as RunActivity;

describe("run document title", () => {
  it("keeps the Arrietty product name in idle and launch titles", () => {
    const { rerender } = renderHook(
      ({ isLaunching }) => useRunDocumentTitle({
        graphName: "Demo graph",
        run: null,
        progress: 0,
        activity: idleActivity,
        isLaunching,
      }),
      { initialProps: { isLaunching: false } },
    );

    expect(document.title).toBe("Demo graph · Arrietty");
    rerender({ isLaunching: true });
    expect(document.title).toBe("Starting… · Demo graph · Arrietty");
  });

  it("keeps the Arrietty product name in active run titles", () => {
    useRunDocumentTitleForTest({ status: "running" }, 42, "Training");
    expect(document.title).toBe("42% · Training · Demo graph · Arrietty");
  });
});

function useRunDocumentTitleForTest(run: Partial<RunRecord>, progress: number, stageLabel: string) {
  renderHook(() => useRunDocumentTitle({
    graphName: "Demo graph",
    run: run as RunRecord,
    progress,
    activity: { ...idleActivity, stageLabel },
    isLaunching: false,
  }));
}
