import { fireEvent, render, screen } from "@testing-library/react";
import type { ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";
import type { EdgeProps } from "@xyflow/react";
import { ArriettyEdge } from "./ArriettyEdge";

vi.mock("@xyflow/react", () => ({
  BaseEdge: ({ interactionWidth, path }: { interactionWidth?: number; path: string }) => (
    <svg data-testid="base-edge" data-interaction-width={interactionWidth} data-path={path} />
  ),
  EdgeLabelRenderer: ({ children }: { children: ReactNode }) => <>{children}</>,
  getBezierPath: () => ["M 0 0 L 10 10", 5, 5],
  getSmoothStepPath: () => ["M 0 0 L 10 10", 5, 5],
  getStraightPath: () => ["M 0 0 L 10 10", 5, 5],
}));

const edgeProps = {
  sourceX: 0,
  sourceY: 0,
  sourcePosition: "right",
  targetX: 10,
  targetY: 10,
  targetPosition: "left",
} as EdgeProps;

describe("ArriettyEdge", () => {
  it("uses a wide invisible interaction path so edges are clickable", () => {
    render(<ArriettyEdge {...edgeProps} />);
    expect(screen.getByTestId("base-edge").getAttribute("data-interaction-width")).toBe("16");
  });

  it("hides the midpoint delete action on idle unselected edges to avoid occluding cards", () => {
    render(<ArriettyEdge {...edgeProps} data={{ onDelete: vi.fn() }} />);
    expect(screen.queryByRole("button", { name: "Remove link" })).toBeNull();
  });

  it("keeps the midpoint delete action isolated and clickable when selected", () => {
    const onDelete = vi.fn();
    const canvasClick = vi.fn();
    render(<div onClick={canvasClick}><ArriettyEdge {...edgeProps} selected data={{ onDelete }} /></div>);
    fireEvent.click(screen.getByRole("button", { name: "Remove link" }));
    expect(onDelete).toHaveBeenCalledOnce();
    expect(canvasClick).not.toHaveBeenCalled();
  });

  it("reveals the midpoint delete action on edge hover and invokes onDelete cleanly", () => {
    const onDelete = vi.fn();
    const canvasClick = vi.fn();
    const { container } = render(
      <div onClick={canvasClick}><ArriettyEdge {...edgeProps} data={{ onDelete }} /></div>,
    );
    const hitPath = container.querySelector(".arrietty-edge-hover-target");
    expect(hitPath).not.toBeNull();
    fireEvent.mouseEnter(hitPath!);
    fireEvent.click(screen.getByRole("button", { name: "Remove link" }));
    expect(onDelete).toHaveBeenCalledOnce();
    expect(canvasClick).not.toHaveBeenCalled();
  });
});
