import type { LayoutMode } from "./studio-layout";
import { readLocalItem, writeLocalItem } from "./studio-storage";

export const EXPAND_ALL_NODES_KEY = "arrietty:studio:expand-all-nodes";
export const FULL_HEIGHT_NODES_KEY = "arrietty:studio:full-height-nodes";
export const LAYOUT_MODE_KEY = "arrietty:studio:layout-mode";

export function getInitialExpandAllNodes(storage?: Pick<Storage, "getItem">) {
  return readLocalItem(EXPAND_ALL_NODES_KEY, storage) !== "false";
}

export function persistExpandAllNodes(enabled: boolean, storage?: Pick<Storage, "setItem">) {
  writeLocalItem(EXPAND_ALL_NODES_KEY, String(enabled), storage);
}

export function getInitialFullHeightNodes(storage?: Pick<Storage, "getItem">) {
  return readLocalItem(FULL_HEIGHT_NODES_KEY, storage) !== "false";
}

export function persistFullHeightNodes(enabled: boolean, storage?: Pick<Storage, "setItem">) {
  writeLocalItem(FULL_HEIGHT_NODES_KEY, String(enabled), storage);
}

export function getInitialLayoutMode(storage?: Pick<Storage, "getItem">): LayoutMode {
  const saved = readLocalItem(LAYOUT_MODE_KEY, storage);
  return saved === "balanced" || saved === "flow" || saved === "compact" ? saved : "balanced";
}

export function persistLayoutMode(mode: LayoutMode, storage?: Pick<Storage, "setItem">) {
  writeLocalItem(LAYOUT_MODE_KEY, mode === "topdown" ? "balanced" : mode, storage);
}
