import { useLayoutEffect, useState, type RefObject } from "react";

const VIEWPORT_MARGIN = 8;

export function clampPopupPosition(
  x: number,
  y: number,
  width: number,
  height: number,
  viewportWidth: number,
  viewportHeight: number,
) {
  const clamp = (value: number, size: number, viewportSize: number) => {
    const margin = Math.min(VIEWPORT_MARGIN, viewportSize / 2);
    return Math.max(margin, Math.min(value, viewportSize - size - margin));
  };
  return { left: clamp(x, width, viewportWidth), top: clamp(y, height, viewportHeight) };
}

export function useViewportPopupPosition(
  ref: RefObject<HTMLElement | null>,
  anchor: { x: number; y: number } | null,
) {
  const [position, setPosition] = useState({ left: 0, top: 0 });
  const x = anchor?.x;
  const y = anchor?.y;

  useLayoutEffect(() => {
    const element = ref.current;
    if (!element || x === undefined || y === undefined) return;
    const place = () => {
      const next = clampPopupPosition(x, y, element.offsetWidth, element.offsetHeight, window.innerWidth, window.innerHeight);
      setPosition((previous) => previous.left === next.left && previous.top === next.top ? previous : next);
    };
    place();
    window.addEventListener("resize", place);
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(place);
    observer?.observe(element);
    return () => {
      window.removeEventListener("resize", place);
      observer?.disconnect();
    };
  }, [ref, x, y]);

  return position;
}
