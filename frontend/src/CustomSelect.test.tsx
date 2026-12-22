import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CustomSelect } from "./CustomSelect";
import { CANVAS_VIEWPORT_CHANGE } from "./studio-viewport";

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("CustomSelect", () => {
  it("opens explicitly, exposes selection state, and chooses an option", () => {
    const onChange = vi.fn();
    render(<CustomSelect
      label="Shape"
      value="curve"
      onChange={onChange}
      options={[
        { value: "curve", label: "Curves" },
        { value: "straight", label: "Straight" },
      ]}
    />);

    const trigger = screen.getByLabelText("Shape");
    expect(trigger.getAttribute("aria-expanded")).toBe("false");
    expect(trigger.getAttribute("aria-describedby")).toBeNull();
    expect(trigger.getAttribute("aria-invalid")).toBeNull();
    vi.spyOn(trigger.parentElement!, "getBoundingClientRect").mockReturnValue(new DOMRect(30, 60, 120, 32));
    fireEvent.click(trigger);
    expect(trigger.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByRole("option", { name: "Curves" }).getAttribute("aria-selected")).toBe("true");
    fireEvent.click(screen.getByRole("option", { name: "Straight" }));
    expect(onChange).toHaveBeenCalledWith("straight");
  });

  it("connects optional descriptions and invalid state to the trigger", () => {
    const onChange = vi.fn();
    const options = [
      { value: "fast", label: "Fast" },
      { value: "slow", label: "Slow" },
    ];
    const { rerender } = render(
      <>
        <small id="speed-help">Choose a speed.</small>
        <small id="speed-error">Speed is required.</small>
        <CustomSelect label="Speed" value="" onChange={onChange} options={options} describedBy="speed-help speed-error" invalid />
      </>,
    );

    const trigger = screen.getByRole("button", { name: "Speed" });
    expect(trigger.getAttribute("aria-describedby")).toBe("speed-help speed-error");
    expect(trigger.getAttribute("aria-invalid")).toBe("true");
    expect(document.getElementById("speed-help")?.textContent).toBe("Choose a speed.");
    expect(document.getElementById("speed-error")?.textContent).toBe("Speed is required.");
    vi.spyOn(trigger.parentElement!, "getBoundingClientRect").mockReturnValue(new DOMRect(30, 60, 120, 32));
    fireEvent.click(trigger);
    fireEvent.click(screen.getByRole("option", { name: "Slow" }));
    expect(onChange).toHaveBeenCalledWith("slow");

    rerender(
      <>
        <small id="speed-help">Choose a speed.</small>
        <small id="speed-error">Speed is required.</small>
        <CustomSelect label="Speed" value="slow" onChange={onChange} options={options} describedBy="speed-help" invalid={false} />
      </>,
    );
    expect(trigger.textContent).toContain("Slow");
    expect(trigger.getAttribute("aria-describedby")).toBe("speed-help");
    expect(trigger.getAttribute("aria-invalid")).toBe("false");

    rerender(
      <>
        <small id="speed-help">Choose a speed.</small>
        <small id="speed-error">Speed is required.</small>
        <CustomSelect label="Speed" value="slow" onChange={onChange} options={options} />
      </>,
    );
    expect(trigger.getAttribute("aria-describedby")).toBeNull();
    expect(trigger.getAttribute("aria-invalid")).toBeNull();
  });

  it("hides invalid anchors and opens upward even with room below", () => {
    render(<CustomSelect label="Jump" preferredDirection="up" value="" options={[]} onChange={vi.fn()} />);
    const trigger = screen.getByLabelText("Jump");
    const rect = vi.spyOn(trigger.parentElement!, "getBoundingClientRect").mockReturnValue(new DOMRect());
    fireEvent.click(trigger);
    expect(screen.queryByRole("listbox")).toBeNull();
    rect.mockReturnValue(new DOMRect(80, 320, 100, 30));
    fireEvent.scroll(window);
    expect(screen.getByRole("listbox").style.top).toBe("74px");
    rect.mockReturnValue(new DOMRect(80, -100, 100, 30));
    fireEvent.resize(window);
    expect(screen.queryByRole("listbox")).toBeNull();
  });

  it("clamps to its measured menu width and closes when the canvas pans or zooms", () => {
    vi.stubGlobal("innerWidth", 400);
    vi.stubGlobal("innerHeight", 300);
    vi.spyOn(HTMLElement.prototype, "offsetWidth", "get").mockReturnValue(180);
    vi.spyOn(HTMLElement.prototype, "offsetHeight", "get").mockReturnValue(100);
    render(<CustomSelect label="Shape" value="curve" onChange={vi.fn()} options={[{ value: "curve", label: "Curves" }]} />);
    const trigger = screen.getByRole("button", { name: "Shape" });
    const root = trigger.parentElement!;
    vi.spyOn(root, "getBoundingClientRect").mockReturnValue({
      x: 290, y: 250, left: 290, right: 410, top: 250, bottom: 280, width: 120, height: 30, toJSON: () => ({}),
    });
    fireEvent.click(trigger);
    const menu = screen.getByRole("listbox", { name: "Shape" });
    expect(menu.style.left).toBe("212px");
    expect(menu.style.top).toBe("144px");
    expect(menu.style.minWidth).toBe("120px");
    fireEvent(window, new Event(CANVAS_VIEWPORT_CHANGE));
    expect(screen.queryByRole("listbox", { name: "Shape" })).toBeNull();
    expect(trigger.getAttribute("aria-expanded")).toBe("false");
  });
});
