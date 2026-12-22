// Fit large workflows at overview scale; users can zoom or pan to inspect details.
export const CANVAS_MIN_ZOOM = 0.05;
export const FIT_VIEW_MIN_ZOOM = CANVAS_MIN_ZOOM;
export const OVERVIEW_ZOOM_THRESHOLD = 0.72;
export const CANVAS_VIEWPORT_CHANGE = "arrietty:canvas-viewport-change";

export const FIT_VIEW_OPTIONS = {
  padding: 0.08,
  minZoom: FIT_VIEW_MIN_ZOOM,
  maxZoom: 1.2,
  duration: 260,
} as const;

export function canvasMotionDuration(duration: number): number {
  return globalThis.matchMedia?.("(prefers-reduced-motion: reduce)").matches ? 0 : duration;
}

export function fitViewOptions(extraPadding = false) {
  return {
    ...FIT_VIEW_OPTIONS,
    padding: extraPadding ? 0.19 : FIT_VIEW_OPTIONS.padding,
    duration: canvasMotionDuration(FIT_VIEW_OPTIONS.duration),
  };
}

export function canvasFitOptions(extraPadding = false) {
  const options = fitViewOptions(extraPadding);
  const canvas = document.querySelector(".studio-graph-view .react-flow");
  if (!canvas) return options;
  const bounds = canvas.getBoundingClientRect();
  const nav = canvas.querySelector(".workflow-stage-navigation")?.getBoundingClientRect();
  const toggle = canvas.querySelector(".minimap-toggle")?.getBoundingClientRect();
  const px = (value: number): `${number}px` => `${Math.ceil(value)}px`;
  return { ...options, padding: {
    x: options.padding,
    top: nav ? px(nav.bottom - bounds.top + 16) : options.padding,
    bottom: toggle ? px(bounds.bottom - toggle.top + 10) : options.padding,
  } };
}

export function isOverviewZoom(zoom: number): boolean {
  return zoom < OVERVIEW_ZOOM_THRESHOLD;
}
