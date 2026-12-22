import { describe, expect, it } from "vitest";
import type { CatalogNodeType, GraphNode, GraphSpec } from "./studio-types";
import {
  captureNodePresetParams,
  deleteNodeParamPreset,
  graphWithNodeParams,
  isFieldModified,
  NODE_PARAM_PRESETS_STORAGE_KEY,
  paramValuesEqual,
  readNodeParamPresets,
  resetNodeParams,
  upsertNodeParamPreset,
  writeNodeParamPresets,
  type NodeParamPreset,
} from "./studio-node-presets";

function memoryStorage() {
  const data = new Map<string, string>();
  return {
    getItem: (key: string) => data.get(key) ?? null,
    setItem: (key: string, value: string) => { data.set(key, value); },
  };
}

function nodeType(fields: CatalogNodeType["fields"]): CatalogNodeType {
  return { type: "editable", title: "Editable", category: "training", fields };
}

describe("studio node parameter presets", () => {
  it("compares structured values independent of object key order and detects falsy modifications", () => {
    expect(paramValuesEqual(
      { zero: 0, enabled: false, items: ["", null] },
      { items: ["", null], enabled: false, zero: 0 },
    )).toBe(true);
    expect(paramValuesEqual({ items: [0, false] }, { items: [false, 0] })).toBe(false);
    expect(isFieldModified({ enabled: false }, { key: "enabled", label: "Enabled", kind: "boolean", default: true })).toBe(true);
    expect(isFieldModified({ enabled: false }, { key: "enabled", label: "Enabled", kind: "boolean", default: false })).toBe(false);
    expect(isFieldModified({ batch: 0 }, { key: "batch", label: "Batch", kind: "integer", default: 0 })).toBe(false);
  });

  it("resets catalog fields while preserving unknown and falsy params", () => {
    const nestedDefault = { levels: [1, 2] };
    const type = nodeType([
      { key: "enabled", label: "Enabled", kind: "boolean", default: false },
      { key: "batch", label: "Batch", kind: "integer", default: 0 },
      { key: "optional", label: "Optional", kind: "string", default: "" },
      { key: "nested", label: "Nested", kind: "multiline", default: nestedDefault },
    ]);
    const current = { enabled: true, batch: 4, optional: "custom", unknown_false: false, unknown_zero: 0 };
    const reset = resetNodeParams(type, current);
    expect(reset).toEqual({
      enabled: false,
      batch: 0,
      optional: "",
      nested: { levels: [1, 2] },
      unknown_false: false,
      unknown_zero: 0,
    });
    expect(reset.nested).not.toBe(nestedDefault);
    expect(current.batch).toBe(4);
  });

  it("captures effective schema defaults and unknown params in a preset", () => {
    const type = nodeType([
      { key: "enabled", label: "Enabled", kind: "boolean", default: false },
      { key: "batch", label: "Batch", kind: "integer", default: 0 },
    ]);
    const node: GraphNode = {
      id: "node",
      type: "editable",
      params: { batch: 2, unknown_false: false, unknown_zero: 0 },
      position: { x: 0, y: 0 },
    };
    expect(captureNodePresetParams(node, type)).toEqual({
      enabled: false,
      batch: 2,
      unknown_false: false,
      unknown_zero: 0,
    });
  });

  it("merges batched params into the canonical graph without mutating or dropping unknown values", () => {
    const graph: GraphSpec = {
      version: 8,
      name: "Workflow",
      nodes: [{ id: "node", type: "editable", params: { keep: false, zero: 0 }, position: { x: 0, y: 0 } }],
      edges: [],
    };
    const next = graphWithNodeParams(graph, "node", { zero: 1, empty: "", nested: { enabled: false } });
    expect(next.nodes[0].params).toEqual({ keep: false, zero: 1, empty: "", nested: { enabled: false } });
    expect(graph.nodes[0].params).toEqual({ keep: false, zero: 0 });
  });

  it("persists, reads, overwrites and deletes named presets per node type", () => {
    const storage = memoryStorage();
    const preset: NodeParamPreset = {
      name: "Low cost",
      nodeType: "editable",
      updatedAt: "2026-12-10T00:00:00.000Z",
      params: { enabled: false, batch: 0, optional: "", missing: null, unknown: { active: false } },
    };
    writeNodeParamPresets([preset], storage);
    expect(readNodeParamPresets(storage)).toEqual([preset]);

    const replacement = { ...preset, params: { ...preset.params, batch: 2 } };
    writeNodeParamPresets(upsertNodeParamPreset(readNodeParamPresets(storage), replacement), storage);
    expect(readNodeParamPresets(storage)).toEqual([replacement]);
    writeNodeParamPresets(deleteNodeParamPreset(readNodeParamPresets(storage), "editable", "Low cost"), storage);
    expect(readNodeParamPresets(storage)).toEqual([]);
    expect(JSON.parse(storage.getItem(NODE_PARAM_PRESETS_STORAGE_KEY)!).presets).toEqual([]);
  });

  it("ignores corrupt or invalid preset storage", () => {
    const storage = memoryStorage();
    storage.setItem(NODE_PARAM_PRESETS_STORAGE_KEY, "not json");
    expect(readNodeParamPresets(storage)).toEqual([]);
    storage.setItem(NODE_PARAM_PRESETS_STORAGE_KEY, JSON.stringify({ version: 1, presets: [
      null,
      { name: "", nodeType: "editable", params: {} },
      { name: "bad", nodeType: "editable", params: [] },
    ] }));
    expect(readNodeParamPresets(storage)).toEqual([]);
  });
});
