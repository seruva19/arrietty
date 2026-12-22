import type { CatalogNodeType, FieldSpec, GraphNode, GraphSpec } from "./studio-types";

export const NODE_PARAM_PRESETS_STORAGE_KEY = "arrietty:studio:node-param-presets:v1";

export type NodeParamPreset = {
  name: string;
  nodeType: string;
  params: Record<string, unknown>;
  updatedAt: string;
};

type StorageLike = Pick<Storage, "getItem" | "setItem">;

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === "object" && !Array.isArray(value));
}

function defaultStorage(): StorageLike | null {
  if (typeof window === "undefined") return null;
  try {
    return window.localStorage;
  } catch {
    return null;
  }
}

export function cloneParamValue<T>(value: T): T {
  if (Array.isArray(value)) {
    return value.map((entry) => cloneParamValue(entry)) as T;
  }
  if (isRecord(value)) {
    const clone: Record<string, unknown> = {};
    for (const [key, entry] of Object.entries(value)) {
      clone[key] = cloneParamValue(entry);
    }
    return clone as T;
  }
  return value;
}

export function paramValuesEqual(left: unknown, right: unknown): boolean {
  if (Object.is(left, right)) return true;
  if (Array.isArray(left) || Array.isArray(right)) {
    return Array.isArray(left) && Array.isArray(right)
      && left.length === right.length
      && left.every((entry, index) => paramValuesEqual(entry, right[index]));
  }
  if (isRecord(left) && isRecord(right)) {
    const leftKeys = Object.keys(left);
    const rightKeys = Object.keys(right);
    return leftKeys.length === rightKeys.length
      && leftKeys.every((key) => Object.hasOwn(right, key) && paramValuesEqual(left[key], right[key]));
  }
  return false;
}

export function fieldParamValue(params: Record<string, unknown>, field: FieldSpec): unknown {
  return Object.hasOwn(params, field.key) ? params[field.key] : field.default;
}

export function isFieldModified(params: Record<string, unknown>, field: FieldSpec): boolean {
  return !paramValuesEqual(fieldParamValue(params, field), field.default);
}

export function resetNodeParams(nodeType: CatalogNodeType, params: Record<string, unknown>): Record<string, unknown> {
  const next = cloneParamValue(params);
  for (const field of nodeType.fields || []) {
    next[field.key] = cloneParamValue(field.default);
  }
  return next;
}

export function mergeNodeParams(
  current: Record<string, unknown>,
  values: Record<string, unknown>,
): Record<string, unknown> {
  return { ...cloneParamValue(current), ...cloneParamValue(values) };
}

export function applyNodePresetParams(
  nodeType: CatalogNodeType,
  current: Record<string, unknown>,
  presetParams: Record<string, unknown>,
): Record<string, unknown> {
  return mergeNodeParams(resetNodeParams(nodeType, current), presetParams);
}

export function captureNodePresetParams(node: GraphNode, nodeType: CatalogNodeType): Record<string, unknown> {
  const params = cloneParamValue(node.params);
  for (const field of nodeType.fields || []) {
    params[field.key] = cloneParamValue(fieldParamValue(node.params, field));
  }
  return params;
}

export function graphWithNodeParams(
  graph: GraphSpec,
  nodeId: string,
  values: Record<string, unknown>,
): GraphSpec {
  return {
    ...graph,
    nodes: graph.nodes.map((node) => node.id === nodeId
      ? { ...node, params: mergeNodeParams(node.params, values) }
      : node),
  };
}

function validPreset(value: unknown): NodeParamPreset | null {
  if (!isRecord(value)) return null;
  const name = typeof value.name === "string" ? value.name.trim() : "";
  const nodeType = typeof value.nodeType === "string" ? value.nodeType : "";
  if (!name || !nodeType || !isRecord(value.params)) return null;
  return {
    name,
    nodeType,
    params: cloneParamValue(value.params),
    updatedAt: typeof value.updatedAt === "string" ? value.updatedAt : "",
  };
}

function sortPresets(presets: NodeParamPreset[]): NodeParamPreset[] {
  return [...presets].sort((left, right) => left.name.localeCompare(right.name) || left.nodeType.localeCompare(right.nodeType));
}

export function readNodeParamPresets(storage: StorageLike | null = defaultStorage()): NodeParamPreset[] {
  if (!storage) return [];
  try {
    const raw = storage.getItem(NODE_PARAM_PRESETS_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!isRecord(parsed) || !Array.isArray(parsed.presets)) return [];
    const unique = new Map<string, NodeParamPreset>();
    for (const entry of parsed.presets) {
      const preset = validPreset(entry);
      if (preset) unique.set(`${preset.nodeType}\u0000${preset.name}`, preset);
    }
    return sortPresets([...unique.values()]);
  } catch {
    return [];
  }
}

export function writeNodeParamPresets(
  presets: NodeParamPreset[],
  storage: StorageLike | null = defaultStorage(),
): void {
  if (!storage) throw new Error("Preset storage is unavailable.");
  storage.setItem(NODE_PARAM_PRESETS_STORAGE_KEY, JSON.stringify({ version: 1, presets: sortPresets(presets) }));
}

export function upsertNodeParamPreset(presets: NodeParamPreset[], preset: NodeParamPreset): NodeParamPreset[] {
  const name = preset.name.trim();
  const normalized = { ...preset, name, params: cloneParamValue(preset.params) };
  return sortPresets([
    ...presets.filter((entry) => !(entry.nodeType === normalized.nodeType && entry.name === normalized.name)),
    normalized,
  ]);
}

export function deleteNodeParamPreset(
  presets: NodeParamPreset[],
  nodeType: string,
  name: string,
): NodeParamPreset[] {
  return sortPresets(presets.filter((entry) => !(entry.nodeType === nodeType && entry.name === name)));
}
