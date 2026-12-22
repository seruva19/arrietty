import { createRef, useRef } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { clampPopupPosition, useViewportPopupPosition } from "./useViewportPopupPosition";
import { ConnectionPickerMenu } from "./ConnectionPickerMenu";
import type { ConnectionPickerOption, ConnectionPickerState } from "./studio-connection-picker";

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("viewport popup positioning", () => {
  it("keeps each edge inside the viewport using the measured size", () => {
    expect(clampPopupPosition(310, 190, 200, 120, 320, 240)).toEqual({ left: 112, top: 112 });
    expect(clampPopupPosition(-20, -40, 200, 120, 320, 240)).toEqual({ left: 8, top: 8 });
    expect(clampPopupPosition(30, 40, 80, 60, 320, 240)).toEqual({ left: 30, top: 40 });
  });

  it("repositions an open menu when the viewport changes", () => {
    vi.stubGlobal("innerWidth", 320);
    vi.stubGlobal("innerHeight", 240);
    vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(200);
    vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(120);
    function Menu() {
      const ref = useRef<HTMLDivElement>(null);
      const position = useViewportPopupPosition(ref, { x: 310, y: 190 });
      return <div ref={ref} role="dialog" style={position} />;
    }
    render(<Menu />);
    const menu = screen.getByRole("dialog");
    expect(menu.style.left).toBe("112px");
    expect(menu.style.top).toBe("112px");
    vi.stubGlobal("innerWidth", 260);
    vi.stubGlobal("innerHeight", 180);
    fireEvent(window, new Event("resize"));
    expect(menu.style.left).toBe("52px");
    expect(menu.style.top).toBe("52px");
  });

  it("clamps the connection picker without changing its graph coordinates", () => {
    vi.stubGlobal("innerWidth", 320);
    vi.stubGlobal("innerHeight", 240);
    vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(200);
    vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(120);
    const picker: ConnectionPickerState = {
      x: 310, y: 190, canvasX: 900, canvasY: 800,
      connection: { nodeId: "source", handleId: "out", handleType: "source" },
    };
    const option: ConnectionPickerOption = {
      id: "existing:target:in", kind: "existing", label: "Target", note: "Use existing", category: "data",
      connection: { source: "source", sourceHandle: "out", target: "target", targetHandle: "in" },
    };
    const onPick = vi.fn();
    render(<ConnectionPickerMenu picker={picker} query="" index={0} results={[option]}
      menuRef={createRef<HTMLDivElement>()} searchRef={createRef<HTMLInputElement>()}
      setQuery={vi.fn()} onKeyDown={vi.fn()} onPick={onPick} />);
    const menu = screen.getByRole("dialog", { name: "Connect a compatible node" });
    expect(menu.style.left).toBe("112px");
    expect(menu.style.top).toBe("112px");
    fireEvent.click(screen.getByRole("button", { name: /Target/ }));
    expect(onPick).toHaveBeenCalledWith(option, picker);
  });
});
