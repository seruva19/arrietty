import { describe, expect, it, vi } from "vitest";
import {
  EXPAND_ALL_NODES_KEY, getInitialExpandAllNodes, getInitialFullHeightNodes, getInitialLayoutMode,
  persistExpandAllNodes, persistFullHeightNodes, persistLayoutMode,
} from "./studio-view-preferences";

it("uses view defaults and tolerates blocked reads and exhausted storage", () => {
  const storage = {
    getItem() { throw new DOMException("Blocked", "SecurityError"); },
    setItem() { throw new DOMException("Full", "QuotaExceededError"); },
  };
  expect(getInitialExpandAllNodes(storage)).toBe(true);
  expect(getInitialFullHeightNodes(storage)).toBe(true);
  expect(getInitialLayoutMode(storage)).toBe("balanced");
  persistExpandAllNodes(true, storage);
  persistFullHeightNodes(true, storage);
  persistLayoutMode("compact", storage);
});

it("keeps top-down local to its tab, including preferences from earlier sessions", () => {
  expect(getInitialLayoutMode({ getItem: () => "topdown" })).toBe("balanced");
  const setItem = vi.fn();
  persistLayoutMode("topdown", { setItem });
  expect(setItem).toHaveBeenCalledWith(expect.any(String), "balanced");
});

describe("expand-all-nodes and full-height preferences", () => {
  it("defaults to expanded full-height cards unless explicitly disabled", () => {
    expect(getInitialExpandAllNodes({ getItem: vi.fn(() => null) })).toBe(true);
    expect(getInitialExpandAllNodes({ getItem: vi.fn(() => "false") })).toBe(false);
    expect(getInitialExpandAllNodes({ getItem: vi.fn(() => "true") })).toBe(true);
    expect(getInitialFullHeightNodes({ getItem: vi.fn(() => null) })).toBe(true);
    expect(getInitialFullHeightNodes({ getItem: vi.fn(() => "false") })).toBe(false);
    expect(getInitialFullHeightNodes({ getItem: vi.fn(() => "true") })).toBe(true);
  });

  it("persists the toggle under the Studio preference key", () => {
    const setItem = vi.fn();
    persistExpandAllNodes(true, { setItem });
    expect(setItem).toHaveBeenCalledWith(EXPAND_ALL_NODES_KEY, "true");
  });
});
