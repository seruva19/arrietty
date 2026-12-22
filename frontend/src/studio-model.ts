import type { CatalogNodeType, GraphSpec } from "./studio-types";
import { STORAGE_KEY } from "./studio-utils";
import { requireCurrentGraph } from "./studio-graph-format";
import { GRAPH_VERSION } from "./studio-version";
import { workflowTabMetadata, type WorkflowTabOrigin } from "./studio-workflow-state";

export const THEME_KEY = `${STORAGE_KEY}.theme`;
export function commandPaletteShortcut(platform = navigator.platform): string {
  return /^Mac/i.test(platform) ? "⌘K" : "Ctrl+K";
}

export const themeOptions = [
  { id: "moss", label: "Atelier" },
  { id: "paper", label: "Paper" },
  { id: "midnight", label: "Midnight" },
  { id: "dusk", label: "Dusk" },
  { id: "ocean", label: "Ocean" },
  { id: "ember", label: "Amber" },
] as const;

export const themeMetaColors: Record<(typeof themeOptions)[number]["id"], string> = {
  moss: "#0f1512",
  paper: "#ebe8e0",
  midnight: "#171a20",
  dusk: "#191724",
  ocean: "#102027",
  ember: "#211916",
};

export const catFallbackColor = "#6b7280";

export const catColors: Record<string, string> = {
  core: "#64748b",
  data: "#d99b38",
  prompt: "#dfb056",
  assets: "#6aa9f8",
  model: "#6aa9f8",
  training: "#b392f5",
  trainer: "#b392f5",
  sampler: "#43d3b8",
  runtime: "#56c2f0",
  evaluation: "#dfb056",
  terminal: "#d9ae59",
  workspace: "#8f7bdb",
  custom: "#e28f54",
  control: "#d4729a",
};

export type NodeRoleSilhouette = "cartridge" | "score" | "module" | "terminal";

export function nodeRoleSilhouette(
  category: string,
  styleTone: "default" | "trainer" | "terminal" = "default",
): NodeRoleSilhouette {
  const normalized = String(category || "").trim().toLowerCase();
  if (styleTone === "terminal" || styleTone === "trainer" || normalized === "terminal" || normalized === "trainer") {
    return "terminal";
  }
  if (normalized === "model" || normalized === "assets") {
    return "cartridge";
  }
  if (normalized === "custom") {
    return "cartridge";
  }
  if (normalized === "workspace") {
    return "module";
  }
  if (normalized === "prompt" || normalized === "evaluation" || normalized === "data") {
    return "score";
  }
  return "module";
}

export const modelGroupColors: Record<string, string> = {
  Shared: "#64748b",
  "ACE-Step": "#5f7fa3",
  "ACE Music V1 Flash": "#4f8f96",
  SongBloom: "#8b6fa3",
  YuE: "#4a8a79",
  SongGeneration: "#a36f58",
  DiffRhythm2: "#6f8aa3",
  HeartMuLa: "#8a5f7e",
  Shao: "#7b7560",
  "Stable Audio 3": "#6f8f78",
  FunMusic: "#88714f",
  Muse: "#735f91",
  MusicGen: "#507f8d",
  "OpenMusic / QA-MDT": "#6578a8",
  Mustango: "#8a6678",
  FluxMusic: "#687f9a",
  "DiffRhythm 1.2": "#607f8f",
  "Stable Audio Open": "#74886c",
  MuseControlLite: "#846f96",
};

export type ContextMenuState = { x: number; y: number; canvasX: number; canvasY: number } | null;
export type ThemeName = (typeof themeOptions)[number]["id"];
export type PanelMode = "inspector" | "workflow" | "library" | "versions" | "runs";
export type SidebarGrouping = "type" | "model";
export type EditorTab = { id: string; graph: GraphSpec; selectedNodeId: string | null; workflowId?: string; origin?: WorkflowTabOrigin; baselineDigest?: string; restoredDraft?: boolean; viewport?: { x: number; y: number; zoom: number } };
export type ActiveConnection = {
  nodeId: string;
  handleId: string;
  handleType: "source" | "target";
} | null;
export type PersistedEditorState = {
  recovery?: unknown[];
  activeTabId?: string | null;
  tabs?: EditorTab[];
  recentlyClosedTabs?: unknown;
  graph?: GraphSpec;
  selectedNodeId?: string | null;
  selectedRunId?: string | null;
};

export function isThemeName(value: string | null): value is ThemeName {
  return themeOptions.some((option) => option.id === value);
}

export const BACKEND_GROUPED_CATEGORIES = ["trainer", "sampler", "runtime"] as const;

export function isBackendGroupedCategory(category: string): boolean {
  return (BACKEND_GROUPED_CATEGORIES as readonly string[]).includes(category);
}

export function categoryLabel(category: string): string {
  const names: Record<string, string> = {
    trainer: "Trainer", sampler: "Sampler", runtime: "Runtime", workspace: "Workspace", custom: "Custom", control: "Control",
  };
  return names[category] || category;
}

// This remains a Map for existing collapse-all and sidebar consumers. The full
// catalog is only label context; its hidden nodes are never added to the groups.
export class CategoryGroups extends Map<string, CatalogNodeType[]> {
  constructor(readonly labelNodes: CatalogNodeType[]) {
    super();
  }
}

export function groupByCategory(
  nodes: CatalogNodeType[],
  labelNodes: CatalogNodeType[] = nodes,
): CategoryGroups {
  const grouped = new Map<string, CatalogNodeType[]>();
  for (const nodeType of nodes) {
    const category = nodeType.category || "other";
    grouped.set(category, [...(grouped.get(category) || []), nodeType]);
  }
  const result = new CategoryGroups(labelNodes);
  let insertedBackendGroups = false;
  for (const [category, members] of grouped) {
    if (!isBackendGroupedCategory(category)) {
      result.set(category, members);
    } else if (!insertedBackendGroups) {
      for (const key of BACKEND_GROUPED_CATEGORIES) {
        const categoryNodes = grouped.get(key);
        if (categoryNodes) result.set(key, categoryNodes);
      }
      insertedBackendGroups = true;
    }
  }
  return result;
}

export function groupByModel(nodes: CatalogNodeType[], labelNodes: CatalogNodeType[] = nodes): Map<string, CatalogNodeType[]> {
  const labels: Record<string, string> = {
    acestep: "ACE-Step",
    acemusic_flash: "ACE Music V1 Flash",
    songbloom: "SongBloom",
    yue: "YuE",
    songgeneration: "SongGeneration",
    diffrhythm2: "DiffRhythm2",
    heartlib: "HeartMuLa",
    shao: "Shao",
    stable_audio3: "Stable Audio 3",
    funmusic: "FunMusic",
    muse: "Muse",
    musicgen: "MusicGen",
    songgen: "SongGen",
    openmusic: "OpenMusic / QA-MDT",
    mustango: "Mustango",
    fluxmusic: "FluxMusic",
    audioldm: "AudioLDM",
    audioldm2: "AudioLDM2",
    tango: "TANGO",
    tango2: "TANGO 2",
    jasco: "JASCO",
    magnet: "MAGNeT",
    musicgen_style: "MusicGen Style",
    diffrhythm: "DiffRhythm 1.2",
    stable_audio_open: "Stable Audio Open",
    musecontrollite: "MuseControlLite",
    versband: "VersBand",
    notagen: "NotaGen",
    musicldm: "MusicLDM",
  };
  const backendLabels = new Map<string, string>();
  for (const nodeType of nodes) {
    const backend = String(nodeType.backend || "").trim();
    if (!backend || backendLabels.has(backend)) continue;
    const modelSource = labelNodes.find((candidate) => candidate.backend === backend && candidate.role === "model_source");
    const derived = modelSource?.title.replace(/\s+(?:base\s+)?model$/i, "").trim();
    backendLabels.set(
      backend,
      labels[backend] || derived || backend.split("_").map((part) => part ? part[0].toUpperCase() + part.slice(1) : part).join(" "),
    );
  }
  const grouped = new Map<string, CatalogNodeType[]>();
  for (const nodeType of nodes) {
    const label = backendLabels.get(String(nodeType.backend || "").trim()) || "Shared";
    grouped.set(label, [...(grouped.get(label) || []), nodeType]);
  }
  return new Map(
    [...grouped.entries()].sort(
      (left, right) => left[0] === "Shared" ? -1 : right[0] === "Shared" ? 1 : left[0].localeCompare(right[0]),
    ),
  );
}

export type BackendNodeGroup = { backend: string; label: string; nodes: CatalogNodeType[] };

/** Reuse model labels, but keep distinct backend IDs separate even if labels collide. */
export function groupByBackend(
  nodes: CatalogNodeType[],
  labelNodes: CatalogNodeType[] = nodes,
): BackendNodeGroup[] {
  const result: BackendNodeGroup[] = [];
  for (const [label, members] of groupByModel(nodes, labelNodes)) {
    const byBackend = new Map<string, CatalogNodeType[]>();
    for (const node of members) {
      const backend = String(node.backend || "").trim();
      const existing = byBackend.get(backend);
      if (existing) existing.push(node);
      else byBackend.set(backend, [node]);
    }
    for (const [backend, backendNodes] of byBackend) {
      result.push({ backend, label, nodes: backendNodes });
    }
  }
  return result.sort((left, right) => {
    if (!left.backend) return right.backend ? -1 : 0;
    if (!right.backend) return 1;
    return left.label.localeCompare(right.label) || left.backend.localeCompare(right.backend);
  });
}

export function createEmptyGraph(name = "Untitled"): GraphSpec {
  return { version: GRAPH_VERSION, name, nodes: [], edges: [] };
}

export function makeTabId(): string {
  return `tab-${Math.random().toString(36).slice(2, 10)}`;
}

export function makeEditorTab(graph: GraphSpec, id = makeTabId(), origin: WorkflowTabOrigin = "draft"): EditorTab {
  const cloned = requireCurrentGraph(graph);
  return { id, graph: cloned, selectedNodeId: cloned.nodes[0]?.id || null, ...workflowTabMetadata(cloned, origin) };
}

export function themeLabel(theme: ThemeName): string {
  return themeOptions.find((option) => option.id === theme)?.label || "Theme";
}

const AUDIO_FLOW_TARGET_PORTS = new Set([
  "audio", "midi", "annotation",
  "vocals", "drums", "bass", "other", "instrumental",
  "guitar", "piano", "ac_guitar", "e_guitar",
  "wind", "pitched_perc", "keys", "sitar", "sfx", "strings",
]);
const DYNAMIC_AUX_BUS_RE = /^aux_[1-9]\d*$/;

function isAudioFlowTargetPort(port?: string | null): boolean {
  if (!port) return false;
  return AUDIO_FLOW_TARGET_PORTS.has(port) || DYNAMIC_AUX_BUS_RE.test(port);
}

/**
 * Return true when a graph has multiple non-training terminal outputs that match backend
 * `conditional_branch_endpoints` (`graph_control_flow.py`), allowing automatic multi-branch
 * validation and execution without forcing the user to pick a single sink.
 */
export function canAutoRunConditionalBranches(
  graph: GraphSpec,
  runOutputs: GraphSpec["nodes"],
  nodeTypeMap?: ReadonlyMap<string, CatalogNodeType>,
): boolean {
  if (runOutputs.length <= 1) return false;
  const links = graph.edges.filter((edge) => isAudioFlowTargetPort(edge.target_port));
  if (links.length === 0) return false;

  const switchIds = new Set(
    graph.nodes.filter((node) => node.type === "graph_if_switch").map((node) => node.id),
  );
  if (switchIds.size === 0) return false;

  const outgoing = new Map<string, GraphSpec["edges"]>();
  const sources = new Set<string>();
  const targets = new Set<string>();
  for (const edge of links) {
    const bucket = outgoing.get(edge.source) ?? [];
    bucket.push(edge);
    outgoing.set(edge.source, bucket);
    sources.add(edge.source);
    targets.add(edge.target);
  }

  const terminalOutputs = runOutputs.filter((node) => !sources.has(node.id));
  if (terminalOutputs.length <= 1) return false;
  if (terminalOutputs.some((node) => nodeTypeMap?.get(node.type)?.role === "training_sink")) {
    return false;
  }

  const endpoints = new Set([...targets].filter((id) => !sources.has(id)));
  if (endpoints.size <= 1) return false;

  const reachFrom = (seeds: string[]): Set<string> => {
    const seen = new Set(seeds);
    const stack = [...seeds];
    while (stack.length > 0) {
      const cur = stack.pop()!;
      for (const edge of outgoing.get(cur) ?? []) {
        if (!seen.has(edge.target)) {
          seen.add(edge.target);
          stack.push(edge.target);
        }
      }
    }
    return seen;
  };

  const explainedEndpoints = new Set<string>();
  for (const swId of switchIds) {
    const swEdges = outgoing.get(swId) ?? [];
    let activeBranchCount = 0;
    for (const branch of ["true_branch", "false_branch"] as const) {
      const seeds = swEdges.filter((edge) => edge.source_port === branch).map((edge) => edge.target);
      if (seeds.length === 0) continue;
      const reached = reachFrom(seeds);
      const branchEps = new Set([...reached].filter((id) => endpoints.has(id)));
      const hasNestedSwitch = [...reached].some((id) => switchIds.has(id) && id !== swId);
      if (branchEps.size > 1 && !hasNestedSwitch) {
        return false;
      }
      activeBranchCount += 1;
      for (const ep of branchEps) explainedEndpoints.add(ep);
    }
    if (activeBranchCount < 2 && switchIds.size === 1) {
      return false;
    }
  }

  if (explainedEndpoints.size < 2) return false;
  for (const ep of endpoints) {
    if (!explainedEndpoints.has(ep)) return false;
  }
  return terminalOutputs.every((node) => endpoints.has(node.id));
}
