import { fireEvent, render, screen } from "@testing-library/react";
import { expect, it } from "vitest";
import { MetricsTimeline } from "./MetricsTimeline";

it("spaces observations by actual time and exposes exact values", () => {
  const point = (index: number, seconds: number, loss: number) => ({
    index, timestamp: new Date(seconds * 1000).toISOString(),
    kind: "metric", message: "", metrics: { loss },
  });
  const { container } = render(<MetricsTimeline points={[point(2, 60, 0.123456), point(0, 0, 1), point(1, 1, 0.9)]} />);
  const coordinates = container.querySelector("polyline")!.getAttribute("points")!.split(" ");
  expect(Number(coordinates[1].split(",")[0])).toBeCloseTo(100 / 60);
  expect(Number(coordinates[2].split(",")[0])).toBe(100);
  fireEvent.click(screen.getByText("Exact values"));
  expect(screen.getByRole("cell", { name: "0.123456" })).toBeTruthy();
});
