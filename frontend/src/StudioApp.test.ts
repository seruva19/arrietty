import { describe, expect, it, vi } from "vitest";
import { selectNodeInInspector } from "./StudioApp";

describe("Studio node selection", () => {
  it("opens the Inspector for every canvas node", () => {
    const setSelectedEdgeId = vi.fn();
    const setSelectedNodeId = vi.fn();
    const setRightPanelMode = vi.fn();
    const setRightPanelOpen = vi.fn();

    selectNodeInInspector("training-monitor", {
      setSelectedEdgeId,
      setSelectedNodeId,
      setRightPanelMode,
      setRightPanelOpen,
    });

    expect(setSelectedEdgeId).toHaveBeenCalledWith(null);
    expect(setSelectedNodeId).toHaveBeenCalledWith("training-monitor");
    expect(setRightPanelMode).toHaveBeenCalledWith("inspector");
    expect(setRightPanelOpen).toHaveBeenCalledWith(true);
  });
});
