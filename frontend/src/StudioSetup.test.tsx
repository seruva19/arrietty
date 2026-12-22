import { createRef, type ComponentProps } from "react";
import { act, fireEvent, render, renderHook, screen } from "@testing-library/react";
import { beforeAll, expect, it, vi } from "vitest";
import aceTraining from "../../configs/acestep/workflow-training.json";
import aceInference from "../../configs/acestep/workflow-inference.json";
import scoreInference from "../../configs/nnsvs/workflow-inference.json";
import { resolveSetup, resolveSetupSink, StudioSetup } from "./StudioSetup";
import { StudioWorkspace } from "./StudioWorkspace";
import { graphSemanticKey } from "./studio-graph-problems";
import { useStudioTabs } from "./useStudioTabs";
import type { CatalogNodeType, FieldSpec, GraphSpec } from "./studio-types";

vi.mock("./StudioRightDrawer", () => ({ StudioRightDrawer: () => null }));
vi.mock("@xyflow/react", async (importOriginal) => ({
  ...await importOriginal<typeof import("@xyflow/react")>(),
  ReactFlow: ({ onNodeContextMenu }: { onNodeContextMenu: (event: React.MouseEvent, node: { id: string }) => void }) =>
    <button onContextMenu={event => onNodeContextMenu(event, { id: "target" })}>Canvas node</button>,
}));

type Fixture = {
  node_types: CatalogNodeType[];
  templates: { name: string; backend: string; graph: GraphSpec }[];
  tasks: Record<string, string>;
};
let fixture: Fixture;
let catalog: Map<string, CatalogNodeType>;

beforeAll(async () => {
  const importNode = (specifier: string): Promise<Record<string, unknown>> => import(/* @vite-ignore */ specifier);
  const { execFileSync } = await importNode("node:child_process") as {
    execFileSync: (file: string, args: string[], options: Record<string, unknown>) => string;
  };
  const { resolve } = await importNode("node:path") as { resolve: (...paths: string[]) => string };
  const process = (globalThis as typeof globalThis & {
    process: { cwd: () => string; env: Record<string, string | undefined>; platform: string };
  }).process;
  const root = resolve(process.cwd());
  const python = process.env.PYTHON || (process.platform === "win32" ? "python" : "python3");
  const script = [
    "import json, sys",
    "from pathlib import Path",
    "root = Path(sys.argv[1])",
    "sys.path.insert(0, str(root / 'src'))",
    "from arrietty.graph_catalog import _node_type_catalog, _node_type_map",
    "from arrietty.graph_templates import _template_entries, _build_template_entry",
    "from arrietty.backend_summary import backend_summaries",
    "definitions = _node_type_map(root)",
    "types = _node_type_catalog(root, definitions)",
    "types = [{k: d[k] for k in ('type', 'title', 'category', 'role', 'backend', 'fields', 'inputs', 'outputs', 'setup') if k in d} for d in types]",
    "templates = [{'name': (g := _build_template_entry(root, e, definitions))['name'], 'backend': e.backend, 'graph': g} for e in _template_entries(root)]",
    "print(json.dumps({'node_types': types, 'templates': templates, 'tasks': {k: v['task']['group'] for k, v in backend_summaries().items()}}))",
  ].join("; ");
  fixture = JSON.parse(execFileSync(python, ["-c", script, root], {
    encoding: "utf8", maxBuffer: 64 * 1024 * 1024,
  })) as Fixture;
  catalog = new Map(fixture.node_types.map((type) => [type.type, type]));
}, 60000);

it("projects every real catalog variant and runnable branch without changing the graph", () => {
  const failures: string[] = [];
  const backends = new Set<string>();
  const tasks = new Set<string>();
  for (const { name, backend, graph } of fixture.templates) {
    backends.add(backend);
    tasks.add(fixture.tasks[backend]);
    const original = JSON.stringify(graph);
    const sinks = graph.nodes.filter((node) => ["training_sink", "inference_sink"].includes(catalog.get(node.type)?.role || ""));
    if (!sinks.length) failures.push(`${name}: no runnable sink`);
    for (const sink of sinks) {
      const groups = resolveSetup(graph, catalog, sink.id);
      if (!groups) {
        failures.push(`${name}: ${sink.id} has no projection`);
        continue;
      }
      for (const group of groups) {
        if (group.node !== graph.nodes.find((node) => node.id === group.node.id)) failures.push(`${name}: copied node`);
        for (const field of group.fields) {
          if (group.node.hidden_fields?.includes(field.key)) failures.push(`${name}: exposed hidden ${field.key}`);
        }
      }
    }
    if (JSON.stringify(graph) !== original) failures.push(`${name}: mutated graph`);
  }
  expect([...backends].sort()).toEqual(Object.keys(fixture.tasks).sort());
  expect(backends.has("magenta_rt")).toBe(true);
  expect(tasks).toEqual(new Set(Object.values(fixture.tasks)));
  expect(tasks.has("Analysis & Transcription")).toBe(true);
  expect(tasks.size).toBe(6);
  expect(fixture.templates).toHaveLength(926);
  expect(failures).toEqual([]);
}, 30000);

it("supports legacy templates and fails closed for ambiguous or malformed custom graphs", () => {
  for (const graph of [aceTraining, aceInference, scoreInference] as GraphSpec[]) {
    expect(resolveSetup(graph, catalog)).not.toBeNull();
  }
  expect(resolveSetup(scoreInference as GraphSpec, catalog)!
    .find((group) => group.node.id === "score")?.fields.map((field) => field.key)).toContain("score");
  const graph = structuredClone(aceInference) as GraphSpec;
  const sink = resolveSetupSink(graph, catalog)!;
  expect(resolveSetup(graph, catalog, "missing")).toBeNull();
  expect(resolveSetup({ ...graph, nodes: [...graph.nodes, graph.nodes[0]] }, catalog)).toBeNull();
  expect(resolveSetup({ ...graph, edges: [...graph.edges, {
    source: sink.id, source_port: "samples", target: sink.id, target_port: "cycle",
  }] }, catalog)).toBeNull();
  expect(resolveSetup({ ...graph, edges: graph.edges.map((edge, index) => index ? edge : { ...edge, target_port: "unknown" }) }, catalog)).toBeNull();
  expect(resolveSetup({ ...graph, nodes: graph.nodes.map((node) => node.id === sink.id ? { ...node, type: "unknown" } : node) }, catalog)).toBeNull();
  expect(resolveSetup({ ...graph, edges: graph.edges.filter((edge) => edge.source !== "model") }, catalog)).toBeNull();
});

it("edits the canonical graph and its existing undo/redo history across task groups", () => {
  const reps = new Map<string, GraphSpec>();
  for (const { backend, graph } of fixture.templates) {
    if (!reps.has(fixture.tasks[backend]) && graph.nodes.some((node) => catalog.get(node.type)?.role === "training_sink")) {
      reps.set(fixture.tasks[backend], graph);
    }
  }
  expect(new Set(reps.keys())).toEqual(new Set(Object.values(fixture.tasks)));
  const { result } = renderHook(() => useStudioTabs(() => {}));
  for (const [task, template] of reps) {
    const graph = structuredClone(template);
    const model = graph.nodes.find((node) => catalog.get(node.type)?.role === "model_source")!;
    model.params.future_unknown_parameter = { nested: [task, 17] };
    const sink = resolveSetupSink(graph, catalog)!;
    act(() => result.current.openGraphInNewTab(graph, task));
    const before = graphSemanticKey(result.current.graph, catalog, result.current.activeTabId);
    const group = resolveSetup(result.current.graph, catalog, sink.id)!.find((item) => item.node.id === model.id)!;
    const field = group.fields[0];
    act(() => result.current.updateGraph((current) => ({
      ...current,
      nodes: current.nodes.map((node) => node.id === model.id
        ? { ...node, params: { ...node.params, [field.key]: "edited from setup" } } : node),
    })));
    expect(resolveSetup(result.current.graph, catalog, sink.id)!.find((item) => item.node.id === model.id)!.node.params[field.key]).toBe("edited from setup");
    expect(result.current.graph.nodes.find((node) => node.id === model.id)!.params.future_unknown_parameter).toEqual({ nested: [task, 17] });
    expect(result.current.graph.edges).toEqual(graph.edges);
    act(() => result.current.undo());
    expect(graphSemanticKey(result.current.graph, catalog, result.current.activeTabId)).toBe(before);
    act(() => result.current.redo());
    expect(result.current.graph.nodes.find((node) => node.id === model.id)!.params[field.key]).toBe("edited from setup");
  }
});

it("edits live values through the graph callback and follows the selected sink", () => {
  const graph = structuredClone(fixture.templates.find(({ backend, graph: entry }) =>
    backend === "acestep" && entry.nodes.some((node) => catalog.get(node.type)?.role === "training_sink"))!.graph);
  const trainer = resolveSetup(graph, catalog, "trainer")!;
  const inference = resolveSetup(graph, catalog, "inference")!;
  expect(trainer.some((item) => item.node.id === "lora")).toBe(true);
  expect(inference.some((item) => item.node.id === "lora")).toBe(false);
  expect(inference.some((item) => item.node.id === "generation-prompt")).toBe(true);
  expect(inference.find((item) => item.node.id === "generation-prompt")!.fields.map((field) => field.key))
    .toEqual(expect.arrayContaining(["style_prompt", "lyrics"]));
  expect(inference.flatMap((group) => group.fields.map((field) => field.key))).not.toContain("epochs");
  const onParamChange = vi.fn<(nodeId: string, field: FieldSpec, value: unknown) => void>();
  render(<StudioSetup groups={inference} onParamChange={onParamChange} />);
  const prompt = screen.getByRole("textbox", { name: /style prompt/i });
  fireEvent.change(prompt, { target: { value: "new style" } });
  expect(onParamChange).toHaveBeenCalledWith("generation-prompt", expect.objectContaining({ key: "style_prompt" }), "new style");
  expect(graph.nodes.find((node) => node.id === "generation-prompt")!.params.style_prompt).not.toBe("new style");
});

it("includes task inputs even when the canvas summary omits them", () => {
  for (const [backend, nodeType, expected] of [
    ["acestep_captioner", "acestep_captioner_condition", ["source_audio", "precision", "window_sec", "hop_sec", "full_song_mode"]],
    ["moss_music", "moss_music_condition", ["source_audio", "precision", "window_sec", "hop_sec", "full_song_mode"]],
    ["mufun", "mufun_condition", ["source_audio", "precision", "window_sec", "hop_sec", "full_song_mode"]],
    ["music_flamingo", "music_flamingo_condition", ["source_audio", "precision", "window_sec", "hop_sec", "full_song_mode"]],
    ["laion_music_whisper", "laion_music_whisper_condition", ["source_audio", "precision", "window_sec", "hop_sec", "full_song_mode"]],
    ["sonicverse", "sonicverse_condition", ["source_audio", "precision", "window_sec", "hop_sec", "full_song_mode"]],
    ["futga", "futga_condition", ["source_audio", "precision", "window_sec", "hop_sec", "full_song_mode"]],
    ["blap", "blap_condition", ["source_audio", "precision", "window_sec", "hop_sec", "full_song_mode"]],
    ["lp_music_caps", "lp_music_caps_condition", ["source_audio", "precision", "window_sec", "hop_sec", "full_song_mode"]],
    ["musilingo", "musilingo_condition", ["source_audio", "window_sec", "hop_sec", "full_song_mode", "precision", "question"]],
    ["songprep", "songprep_condition", ["source_audio", "precision"]],
    ["songformer", "songformer_condition", ["source_audio"]],
    ["tempo_rl_music", "tempo_rl_music_condition", ["source_audio", "precision", "window_sec", "hop_sec", "full_song_mode"]],
    ["vidmuse", "vidmuse_video", ["video_path"]],
    ["seedvc", "seedvc_conversion", ["source_audio", "reference_audio"]],
    ["yingmusic_singer_v1", "yingmusic_singer_v1_song", ["melody_path", "target_text", "reference_path", "reference_text"]],
  ] as const) {
    const graph = fixture.templates.find((entry) => entry.backend === backend
      && entry.graph.nodes.some((node) => catalog.get(node.type)?.role === "inference_sink")
      && !entry.graph.nodes.some((node) => catalog.get(node.type)?.role === "training_sink"))!.graph;
    const group = resolveSetup(graph, catalog)!.find((item) => item.node.type === nodeType)!;
    expect(group.fields.map((field) => field.key)).toEqual(expect.arrayContaining([...expected]));
  }
});

it("keeps training-only fields hidden in legacy inference graphs that lost presentation metadata", () => {
  const graph = structuredClone(fixture.templates.find(({ backend, graph: entry }) => backend === "yue"
    && !entry.nodes.some((node) => catalog.get(node.type)?.role === "training_sink"))!.graph);
  for (const node of graph.nodes) delete node.hidden_fields;
  const groups = resolveSetup(graph, catalog)!;
  const data = groups.find((group) => group.node.type === "yue_data_settings")!;
  expect(data.fields.map((field) => field.key)).not.toContain("data_split");
  expect(data.fields.map((field) => field.key)).not.toContain("train_iters");
  expect(groups.flatMap((group) => group.fields.map((field) => field.key))).not.toContain("epochs");
});

it("runs the same explicitly selected output shown in setup", () => {
  const graph = fixture.templates.find(({ backend, graph: entry }) =>
    backend === "acestep" && entry.nodes.some((node) => catalog.get(node.type)?.role === "training_sink"))!.graph;
  const launchGraph = vi.fn();
  const props = {
    graph, editorTabId: "tab", runOutputId: "inference", nodeTypeMap: catalog,
    catalog: { version: 8, node_types: fixture.node_types, templates: [], saved_workflows: [] },
    showSetupOverride: true, onShowSetupChange: vi.fn(), launchGraph, onParamChange: vi.fn(),
    rightPanelMode: "workflow", rightPanelOpen: false, rightPanelPinned: false,
    selectedRunId: null, selectedNodeId: null, runs: [], rfNodes: [], rfEdges: [],
    contextMenu: null, contextRef: createRef<HTMLDivElement>(), connectionPicker: null,
    isLaunching: false, isWorkflowLoading: false, toolbarOpen: false,
  } as unknown as ComponentProps<typeof StudioWorkspace>;
  const { rerender } = render(<StudioWorkspace {...props} />);
  fireEvent.click(screen.getByRole("button", { name: /Run workflow/i }));
  expect(launchGraph).toHaveBeenLastCalledWith("inference");
  rerender(<StudioWorkspace {...props} runOutputId="trainer" />);
  fireEvent.click(screen.getByRole("button", { name: /Run workflow/i }));
  expect(launchGraph).toHaveBeenLastCalledWith("trainer");
});

it("selects a right-clicked node and dismisses actions on execution or Escape", () => {
  const onNodesChange = vi.fn(), onDuplicate = vi.fn(), onDelete = vi.fn();
  const props = {
    contextRef: createRef<HTMLDivElement>(), graph: aceTraining, nodeTypeMap: catalog, editorTabId: "test", runs: [], rfEdges: [],
    rfNodes: [{ id: "target", data: { onDelete } }], onNodesChange, onDuplicate,
    catalog: { node_types: fixture.node_types, templates: [], saved_workflows: [] },
  } as unknown as ComponentProps<typeof StudioWorkspace>;
  render(<StudioWorkspace {...props} />);
  const open = () => fireEvent.contextMenu(screen.getByText("Canvas node"));
  expect(open()).toBe(false);
  expect(onNodesChange).toHaveBeenCalledWith([{ type: "select", id: "target", selected: true }]);
  expect(screen.getAllByRole("menuitem").map(item => item.textContent)).toEqual(["Duplicate", "Copy", "Bypass", "Mute", "Inspect", "Delete"]);
  fireEvent.click(screen.getByRole("menuitem", { name: "Duplicate" }));
  expect(onDuplicate).toHaveBeenCalledOnce();
  expect(screen.queryByRole("menu")).toBeNull();
  open();
  fireEvent.keyDown(document, { key: "Escape" });
  expect(screen.queryByRole("menu")).toBeNull();
  open();
  fireEvent.click(screen.getByRole("menuitem", { name: "Delete" }));
  expect(onDelete).toHaveBeenCalledWith("target");
});
