import { getViewportForBounds } from "@xyflow/react";
import { describe, expect, it, vi } from "vitest";
import {
  CANVAS_MIN_ZOOM,
  FIT_VIEW_MIN_ZOOM,
  FIT_VIEW_OPTIONS,
  OVERVIEW_ZOOM_THRESHOLD,
  isOverviewZoom,
  canvasMotionDuration,
  fitViewOptions,
  canvasFitOptions,
} from "./studio-viewport";

it("disables canvas motion when reduced motion is requested", () => {
  const matchMedia = vi.fn().mockReturnValue({ matches: true });
  vi.stubGlobal("matchMedia", matchMedia);
  try {
    expect(canvasMotionDuration(180)).toBe(0);
    expect(fitViewOptions()).toEqual({ ...FIT_VIEW_OPTIONS, duration: 0 });
    expect(matchMedia).toHaveBeenCalledWith("(prefers-reduced-motion: reduce)");
    matchMedia.mockReturnValue({ matches: false });
    expect(fitViewOptions()).toEqual(FIT_VIEW_OPTIONS);
  } finally { vi.unstubAllGlobals(); }
});

it("fits between the measured stage navigation and the map toggle", () => {
  const view = document.createElement("div");
  view.className = "studio-graph-view";
  view.innerHTML = '<div class="react-flow"><nav class="workflow-stage-navigation"></nav><button class="minimap-toggle"></button></div>';
  document.body.append(view);
  try {
    const canvas = view.firstElementChild!;
    canvas.getBoundingClientRect = () => new DOMRect(0, 60, 900, 600);
    canvas.children[0].getBoundingClientRect = () => new DOMRect(300, 70, 300, 52);
    canvas.children[1].getBoundingClientRect = () => new DOMRect(800, 500, 60, 28);
    const { minZoom, maxZoom, padding } = canvasFitOptions();
    const fit = getViewportForBounds({ x: 0, y: 0, width: 1200, height: 1900 }, 900, 600, minZoom, maxZoom, padding);
    expect(fit.y).toBeGreaterThan(62);
    expect(fit.y + 1900 * fit.zoom).toBeLessThan(440);
  } finally { view.remove(); }
});

type Bounds = { x: number; y: number; width: number; height: number };
type CanvasSize = { width: number; height: number };

function fittedViewport(bounds: Bounds, canvas: CanvasSize) {
  return getViewportForBounds(
    bounds,
    canvas.width,
    canvas.height,
    FIT_VIEW_OPTIONS.minZoom,
    FIT_VIEW_OPTIONS.maxZoom,
    FIT_VIEW_OPTIONS.padding,
  );
}

function expectFullyInsideCanvas(
  bounds: Bounds,
  canvas: CanvasSize,
  viewport: ReturnType<typeof getViewportForBounds>,
) {
  const { x, y, zoom } = viewport;
  expect(x + bounds.x * zoom).toBeGreaterThanOrEqual(0);
  expect(y + bounds.y * zoom).toBeGreaterThanOrEqual(0);
  expect(x + (bounds.x + bounds.width) * zoom).toBeLessThanOrEqual(canvas.width);
  expect(y + (bounds.y + bounds.height) * zoom).toBeLessThanOrEqual(canvas.height);
}

describe("studio viewport fit", () => {
  it("lets the canvas reach every automatic fit zoom", () => {
    expect(CANVAS_MIN_ZOOM).toBeGreaterThan(0);
    expect(CANVAS_MIN_ZOOM).toBeLessThanOrEqual(FIT_VIEW_MIN_ZOOM);
    expect(FIT_VIEW_OPTIONS.minZoom).toBe(FIT_VIEW_MIN_ZOOM);
  });

  it.each([
    {
      name: "tall",
      bounds: { x: -300, y: -200, width: 2100, height: 3200 },
      canvas: { width: 960, height: 700 },
      maxExpectedZoom: 0.5,
    },
    {
      name: "very wide",
      bounds: { x: 120, y: -600, width: 10500, height: 6000 },
      canvas: { width: 1000, height: 700 },
      maxExpectedZoom: 0.1,
    },
  ])("fits all bounds of a $name workflow inside the canvas", ({ bounds, canvas, maxExpectedZoom }) => {
    const viewport = fittedViewport(bounds, canvas);
    expect(viewport.zoom).toBeGreaterThanOrEqual(CANVAS_MIN_ZOOM);
    expect(viewport.zoom).toBeLessThan(maxExpectedZoom);
    expectFullyInsideCanvas(bounds, canvas, viewport);
    expect(isOverviewZoom(viewport.zoom)).toBe(true);
  });

  it("keeps a small workflow fully visible at a readable maximum zoom", () => {
    const bounds = { x: 250, y: -150, width: 200, height: 120 };
    const canvas = { width: 960, height: 700 };
    const viewport = fittedViewport(bounds, canvas);

    expect(viewport.zoom).toBe(FIT_VIEW_OPTIONS.maxZoom);
    expect(viewport.zoom).toBeGreaterThanOrEqual(1);
    expect(viewport.zoom).toBeLessThanOrEqual(1.5);
    expectFullyInsideCanvas(bounds, canvas, viewport);
    expect(isOverviewZoom(viewport.zoom)).toBe(false);
  });

  it("switches to overview detail only below the semantic threshold", () => {
    expect(isOverviewZoom(OVERVIEW_ZOOM_THRESHOLD - 0.01)).toBe(true);
    expect(isOverviewZoom(OVERVIEW_ZOOM_THRESHOLD)).toBe(false);
    expect(isOverviewZoom(1)).toBe(false);
  });
});
