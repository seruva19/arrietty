import { useEffect, type KeyboardEvent as ReactKeyboardEvent, type RefObject } from "react";
import { catColors } from "./studio-ui";
import type { ConnectionPickerOption, ConnectionPickerState } from "./studio-connection-picker";
import { useViewportPopupPosition } from "./useViewportPopupPosition";

type ConnectionPickerMenuProps = {
  picker: ConnectionPickerState;
  query: string;
  index: number;
  results: ConnectionPickerOption[];
  menuRef: RefObject<HTMLDivElement | null>;
  searchRef: RefObject<HTMLInputElement | null>;
  setQuery: (value: string) => void;
  onKeyDown: (event: ReactKeyboardEvent<HTMLInputElement>) => void;
  onPick: (option: ConnectionPickerOption, picker: ConnectionPickerState) => void;
};

export function ConnectionPickerMenu({
  picker,
  query,
  index,
  results,
  menuRef,
  searchRef,
  setQuery,
  onKeyDown,
  onPick,
}: ConnectionPickerMenuProps) {
  const position = useViewportPopupPosition(menuRef, picker);
  useEffect(() => {
    menuRef.current?.querySelector(".context-menu-item.highlighted")?.scrollIntoView?.({ block: "nearest" });
  }, [index, menuRef, results]);
  useEffect(() => {
    const anchor = picker.returnFocus;
    return () => {
      if (!anchor) return;
      queueMicrotask(() => {
        if (anchor.isConnected && document.activeElement === document.body) anchor.focus();
      });
    };
  }, [picker.returnFocus]);
  return (
    <div
      className="context-menu connection-picker-menu"
      ref={menuRef}
      style={position}
      role="dialog"
      aria-label="Connect a compatible node"
    >
      <div className="context-menu-hint">Compatible nodes</div>
      <input
        ref={searchRef}
        className="context-menu-search"
        value={query}
        onChange={(event) => setQuery(event.target.value)}
        onKeyDown={onKeyDown}
        placeholder="Search compatible nodes..."
        type="search"
        aria-label="Search compatible nodes"
        autoFocus
      />
      {results.length ? (
        results.map((result, resultIndex) => (
          <button
            key={result.id}
            type="button"
            className={`context-menu-item ${resultIndex === index ? "highlighted" : ""}`}
            onClick={() => onPick(result, picker)}
          >
            <span
              className="context-menu-item-dot"
              style={{ background: catColors[result.category] || "#6b7280" }}
              aria-hidden="true"
            />
            {result.label}
            <span className="context-menu-item-info">{result.note}</span>
          </button>
        ))
      ) : (
        <div className="context-menu-empty">No compatible nodes</div>
      )}
    </div>
  );
}
