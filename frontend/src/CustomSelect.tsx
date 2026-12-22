import { useEffect, useId, useLayoutEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { CANVAS_VIEWPORT_CHANGE } from "./studio-viewport";
import { clampPopupPosition } from "./useViewportPopupPosition";

export type CustomSelectOption = {
  value: string;
  label: string;
  disabled?: boolean;
};

type CustomSelectProps = {
  value: string;
  options: CustomSelectOption[];
  onChange: (value: string) => void;
  label: string;
  placeholder?: string;
  compact?: boolean;
  preferredDirection?: "up" | "down" | "auto";
  className?: string;
  describedBy?: string;
  invalid?: boolean;
};

export function CustomSelect({
  value,
  options,
  onChange,
  label,
  placeholder = "Select…",
  compact = false,
  preferredDirection = "auto",
  className = "",
  describedBy,
  invalid,
}: CustomSelectProps) {
  const [open, setOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(-1);
  const rootRef = useRef<HTMLDivElement>(null);
  const menuRef = useRef<HTMLDivElement>(null);
  const [menuStyle, setMenuStyle] = useState<{ top: number; left: number; minWidth: number; maxHeight: number } | null>(null);
  const listId = useId();
  const selectedIndex = options.findIndex((option) => option.value === value);
  const selected = selectedIndex >= 0 ? options[selectedIndex] : null;

  useEffect(() => {
    if (!open) return;
    const dismiss = (event: PointerEvent) => {
      if (!rootRef.current?.contains(event.target as Node) && !menuRef.current?.contains(event.target as Node)) setOpen(false);
    };
    window.addEventListener("pointerdown", dismiss);
    return () => window.removeEventListener("pointerdown", dismiss);
  }, [open]);

  useLayoutEffect(() => {
    if (!open || !rootRef.current) {
      setMenuStyle(null);
      return;
    }
    let lastAnchor: DOMRect | undefined;
    const place = () => {
      const rect = rootRef.current?.getBoundingClientRect();
      lastAnchor = rect;
      const menu = menuRef.current;
      if (!menu || !rect || !rect.width || !rect.height || rect.right <= 0 || rect.bottom <= 0 ||
          rect.left >= window.innerWidth || rect.top >= window.innerHeight) {
        setMenuStyle(null);
        return;
      }
      const minWidth = Math.min(rect.width, Math.max(0, window.innerWidth - 16));
      // Apply the trigger width before measuring the actual content-sized menu.
      menu.style.minWidth = `${minWidth}px`;
      const menuWidth = menu.offsetWidth || minWidth;
      const naturalHeight = Math.min(280, menu.scrollHeight + menu.offsetHeight - menu.clientHeight || 240);
      const above = rect.top - 14;
      const below = window.innerHeight - rect.bottom - 14;
      const up = preferredDirection === "up"
        ? above >= naturalHeight || above >= below
        : below < naturalHeight && above > below;
      const maxHeight = Math.min(280, up ? above : below);
      if (maxHeight <= 0) {
        setMenuStyle(null);
        return;
      }
      const menuHeight = Math.min(naturalHeight, maxHeight);
      const preferredTop = up ? rect.top - menuHeight - 6 : rect.bottom + 6;
      const { left, top } = clampPopupPosition(rect.left, preferredTop, menuWidth, menuHeight, window.innerWidth, window.innerHeight);
      setMenuStyle((previous) => previous?.top === top && previous.left === left && previous.minWidth === minWidth && previous.maxHeight === maxHeight
        ? previous : { top, left, minWidth, maxHeight });
    };
    place();
    // Transforms during drawer transitions move the anchor without resizing it.
    let frame = 0;
    const trackAnchor = () => {
      const rect = rootRef.current?.getBoundingClientRect();
      if (rect?.left !== lastAnchor?.left || rect?.top !== lastAnchor?.top ||
          rect?.width !== lastAnchor?.width || rect?.height !== lastAnchor?.height) place();
      frame = requestAnimationFrame(trackAnchor);
    };
    frame = requestAnimationFrame(trackAnchor);
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true);
    const dismissOnCanvasMove = () => setOpen(false);
    window.addEventListener(CANVAS_VIEWPORT_CHANGE, dismissOnCanvasMove);
    const observer = typeof ResizeObserver === "undefined" ? null : new ResizeObserver(place);
    observer?.observe(rootRef.current);
    if (menuRef.current) observer?.observe(menuRef.current);
    return () => {
      window.removeEventListener("resize", place);
      window.removeEventListener("scroll", place, true);
      window.removeEventListener(CANVAS_VIEWPORT_CHANGE, dismissOnCanvasMove);
      cancelAnimationFrame(frame);
      observer?.disconnect();
    };
  }, [open, preferredDirection]);

  const move = (direction: 1 | -1) => {
    if (!options.length) return;
    let next = activeIndex >= 0 ? activeIndex : Math.max(selectedIndex, 0);
    for (let count = 0; count < options.length; count += 1) {
      next = (next + direction + options.length) % options.length;
      if (!options[next].disabled) break;
    }
    setActiveIndex(next);
  };

  const choose = (index: number) => {
    const option = options[index];
    if (!option || option.disabled) return;
    onChange(option.value);
    setActiveIndex(index);
    setOpen(false);
  };

  return (
    <div ref={rootRef} className={`custom-select ${compact ? "custom-select--compact" : ""} ${open ? "open" : ""} ${className}`.trim()}>
      <button
        type="button"
        className="custom-select-trigger"
        aria-label={label}
        aria-describedby={describedBy}
        aria-invalid={invalid}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={listId}
        onClick={() => {
          setOpen((current) => !current);
          setActiveIndex(selectedIndex >= 0 ? selectedIndex : 0);
        }}
        onKeyDown={(event) => {
          if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            event.preventDefault();
            if (!open) setOpen(true);
            move(event.key === "ArrowDown" ? 1 : -1);
          } else if (event.key === "Enter" || event.key === " ") {
            if (open && activeIndex >= 0) {
              event.preventDefault();
              choose(activeIndex);
            }
          } else if (event.key === "Escape") {
            setOpen(false);
          }
        }}
      >
        <span className={selected ? "" : "custom-select-placeholder"}>{selected?.label || placeholder}</span>
        <span className="custom-select-chevron" aria-hidden="true" />
      </button>
      {open ? createPortal(
        <div ref={menuRef} id={listId} className="custom-select-menu custom-select-menu--portal" role="listbox" aria-label={label} style={menuStyle ?? { visibility: "hidden" }}>
          {options.map((option, index) => (
            <button
              key={`${option.value}-${index}`}
              type="button"
              role="option"
              aria-selected={option.value === value}
              disabled={option.disabled}
              className={`${option.value === value ? "selected" : ""} ${index === activeIndex ? "active" : ""}`.trim()}
              onMouseEnter={() => setActiveIndex(index)}
              onClick={() => choose(index)}
            >
              <span>{option.label}</span>
              {option.value === value ? <span className="custom-select-check" aria-hidden="true">✓</span> : null}
            </button>
          ))}
        </div>, document.body,
      ) : null}
    </div>
  );
}
