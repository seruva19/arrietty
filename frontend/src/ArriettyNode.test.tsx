import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { ReactFlowProvider } from "@xyflow/react";
import type { ComponentType, CSSProperties, ReactNode } from "react";
import { describe, expect, it, vi } from "vitest";
import { ArriettyNode, type ArriettyNodeData } from "./ArriettyNode";
import { catColors } from "./studio-ui";

vi.mock("@xyflow/react", () => ({
  Position: { Top: "top", Bottom: "bottom", Left: "left", Right: "right" },
  ReactFlowProvider: ({ children }: { children: ReactNode }) => <>{children}</>,
  Handle: ({ id, type, position, className, style }: {
    id?: string; type: string; position: string; className?: string; style?: CSSProperties;
  }) => <span data-testid="handle" data-handle-id={id} data-type={type} data-position={position} className={className} style={style} />,
}));

vi.mock("./score/ScoreField", () => ({
  ScoreField: ({ field }: { field: { label: string } }) => <div data-testid="score-heavy-editor">{field.label}</div>,
}));
vi.mock("./PromptSuiteField", () => ({
  PromptSuiteField: ({ field }: { field: { label: string } }) => <div data-testid="prompt-suite-heavy-editor">{field.label}</div>,
}));
vi.mock("./SongRegionsEditorField", () => ({
  SongRegionsEditorField: ({ field }: { field: { label: string } }) => <div data-testid="song-regions-heavy-editor">{field.label}</div>,
}));

const NodeForTest = ArriettyNode as ComponentType<{ data: ArriettyNodeData }>;

it("anchors vertical inputs above the node and outputs below", () => {
  const input = data().inputs[0];
  render(<NodeForTest data={data({ vertical: true, inputs: [input, { ...input, key: "second" }] })} />);
  const handles = screen.getAllByTestId("handle");
  expect(handles.map(h => h.dataset.position)).toEqual(["top", "top", "bottom"]);
  expect(handles[0].style.left).not.toEqual(handles[1].style.left);
});

function data(overrides: Partial<ArriettyNodeData> = {}): ArriettyNodeData {
  return {
    id: "dataset",
    title: "Dataset",
    description: "Choose the training manifest.",
    category: "data",
    summary: "Manifest: data.csv",
    styleTone: "default",
    selected: false,
    nodeType: "dataset_source",
    inputs: [{ key: "source", label: "Audio source", kind: "dataset_source", required: true, connected: false, connectedCount: 0, compatible: true }],
    outputs: [{ key: "result", label: "Dataset output", kind: "dataset", connected: true, connectedCount: 1 }],
    fields: [{ key: "manifest", label: "Manifest", kind: "string", default: "", required: true }],
    advancedFields: [{ key: "shuffle", label: "Shuffle", kind: "boolean", default: true }],
    params: { manifest: "data.csv", shuffle: true },
    onDelete: vi.fn(),
    onParamChange: vi.fn(),
    ...overrides,
  };
}

function element(nodeData: ArriettyNodeData) {
  return <ReactFlowProvider><NodeForTest data={nodeData} /></ReactFlowProvider>;
}

describe("canvas nodes", () => {
  it.each([
    { selected: false, expanded: false },
    { selected: true, expanded: false },
    { selected: false, expanded: true },
    { selected: true, expanded: true },
  ])("renders parameters according to expansion when selected=$selected and expanded=$expanded", ({ selected, expanded }) => {
    const { container } = render(element(data({ selected, expandAllNodes: expanded })));
    expect(Boolean(screen.queryByText("Manifest: data.csv"))).toBe(!expanded);
    expect(screen.getByRole("button", { name: "About this node" }).getAttribute("aria-describedby"))
      .toBe(screen.getByText("Choose the training manifest.").id);
    expect(Boolean(screen.queryByRole("textbox", { name: /^Manifest/ }))).toBe(expanded);
    expect(screen.queryByRole("switch", { name: "Shuffle" })).toBeNull();
    if (expanded) {
      fireEvent.click(screen.getByRole("button", { name: "Advanced (1)" }));
      expect(screen.getByRole("switch", { name: "Shuffle" })).toBeTruthy();
    }
    expect(screen.queryByLabelText("Dataset settings")).toBeNull();
    const handles = screen.getAllByTestId("handle");
    expect(handles).toHaveLength(2);
    expect(handles[0].getAttribute("data-handle-id")).toBe("source");
    expect(handles[0].getAttribute("data-type")).toBe("target");
    expect(handles[0].className).toContain("handle-compatible");
    expect(handles[1].getAttribute("data-type")).toBe("source");
    expect(screen.getByText("Audio source").closest(".node-port-label")?.className).toContain("required");
    expect(container.querySelector(".node-card")?.classList.contains("nodrag")).toBe(false);
  });

  it("opens parameters by default, edits inline, and collapses without clearing selection", () => {
    const onParamChange = vi.fn();
    render(element(data({ onParamChange })));
    fireEvent.change(screen.getByRole("textbox", { name: /^Manifest/ }), { target: { value: "new.csv" } });
    expect(onParamChange).toHaveBeenCalledWith(expect.objectContaining({ key: "manifest" }), "new.csv");
    fireEvent.click(screen.getByRole("button", { name: "Collapse parameters" }));
    expect(screen.queryByRole("textbox", { name: /^Manifest/ })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Expand parameters" }));
    expect(screen.getByRole("textbox", { name: /^Manifest/ })).toBeTruthy();
  });

  it("keeps validation and connection feedback visible", () => {
    const { container } = render(element(data({ params: { manifest: "" }, connectionOrigin: true })));
    expect(screen.getByLabelText("2 configuration issues")).toBeTruthy();
    expect(container.querySelector(".node-card.connection-origin")).toBeTruthy();
    expect(container.querySelector(".node-port-row.compatible")).toBeTruthy();
  });

  it("exposes a visible Controls toggle when collapsed and avoids expanding optional ports on connectionOrigin", () => {
    const optionalPorts = [
      { key: "model", label: "model", type: "model", required: true, connected: true, connectedCount: 1, compatible: false },
      { key: "assets", label: "model assets", type: "assets", required: true, connected: false, connectedCount: 0, compatible: false },
      { key: "opt1", label: "opt 1", type: "any", required: false, connected: false, connectedCount: 0, compatible: false },
      { key: "opt2", label: "opt 2", type: "any", required: false, connected: false, connectedCount: 0, compatible: false },
      { key: "opt3", label: "opt 3", type: "any", required: false, connected: false, connectedCount: 0, compatible: false },
    ];
    render(element(data({ expandAllNodes: false, connectionOrigin: true, inputs: optionalPorts })));
    // Origin node must NOT auto-expand optional ports when user presses a handle
    expect(screen.queryByText("opt 1")).toBeNull();
    expect(screen.getByRole("button", { name: /\+3 optional inputs/ })).toBeTruthy();
    // Collapsed node exposes inline Controls button and clicking opens parameters directly
    const controlsBtn = screen.getByRole("button", { name: /^Controls \(2\)/ });
    fireEvent.click(controlsBtn);
    expect(screen.getByRole("textbox", { name: /^Manifest/ })).toBeTruthy();
  });

  it("keeps monitor, preflight and inference cards brief without running jobs", () => {
    const run = vi.fn();
    const monitor = data({ nodeType: "training_monitor", selected: true, expandAllNodes: true, telemetry: {
      runId: "run", status: "running", stage: "Training", currentStep: 3, totalSteps: 12,
      loss: 0, speed: 2, vramMb: 100, ramMb: 200, etaSeconds: 10, learningRate: 0.001, lossHistory: [2, 1],
    } });
    const { container, rerender } = render(element(monitor));
    expect(screen.getByText("3/12")).toBeTruthy();
    expect(container.querySelector(".node-delete > svg[aria-hidden='true']")).toBeTruthy();
    expect(container.querySelector("svg:not(.node-delete > svg, .node-collapse > svg), .node-live-metrics, audio")).toBeNull();
    rerender(element(data({ nodeType: "training_preflight", selected: true, expandAllNodes: true,
      preflightItems: [{ label: "Manifest", value: "Missing", state: "error" }] as NonNullable<ArriettyNodeData["preflightItems"]>,
    })));
    expect(screen.getByText("1 blocker")).toBeTruthy();
    expect(container.querySelector(".node-preflight-list")).toBeNull();
    rerender(element(data({ nodeType: "inference_test", selected: true, expandAllNodes: true, onRunComparison: run,
      comparisonSamples: [{ artifact_id: "sample", kind: "sample", name: "history.wav", relative_path: "history.wav", size_bytes: 1, modified_at: 1, run_id: "run", run_label: "Run", workflow_name: "Workflow" }],
    })));
    expect(screen.queryByText("history.wav")).toBeNull();
    expect(screen.queryByRole("button", { name: /generate/i })).toBeNull();
    expect(container.querySelector(".sample-stack, audio")).toBeNull();
    expect(run).not.toHaveBeenCalled();
  });

  it("previews prompt and lyrics even when the summary only contains duration", () => {
    const prompt = data({ nodeType: "generation_prompt", expandAllNodes: false,
      summary: "Duration: 75", params: { style_prompt: "Warm Rhodes", lyrics: "Hold the night" } });
    const { container, rerender } = render(element(prompt));
    expect(container.querySelector(".node-compact-prompt")?.textContent).toBe("Warm Rhodes · Hold the night");
    rerender(element({ ...prompt, params: { style_prompt: " ", lyrics: "A second verse" } }));
    expect(container.querySelector(".node-compact-prompt")?.textContent).toBe("A second verse");
  });

  it("shows a silent idle timeline and only reports measured progress while rendering", () => {
    const output = data({ nodeType: "inference_acestep", styleTone: "terminal", targetDuration: 75 });
    const { container, rerender } = render(element(output));
    expect(screen.getByText("Idle · awaiting run")).toBeTruthy();
    expect(screen.getByText("Target 1:15")).toBeTruthy();
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Play" }).disabled).toBe(true);
    expect(container.textContent).not.toMatch(/Active|0:30/);
    expect(container.querySelector("audio, .node-hero-wave, .audio-waveform i")).toBeNull();
    rerender(element({ ...output, comparisonRunning: true, runStageLabel: "Loading model" }));
    expect(screen.getByText("Loading model")).toBeTruthy();
    expect(screen.getByRole("progressbar").hasAttribute("value")).toBe(false);
    rerender(element({ ...output, comparisonRunning: true, runActive: true, runStageLabel: "Generating audio", outputProgress: 47 }));
    expect(screen.getByRole<HTMLProgressElement>("progressbar", { name: "Generation progress" }).value).toBe(47);
    expect(screen.getByText("Generating audio")).toBeTruthy();
    expect(screen.getByRole<HTMLButtonElement>("button", { name: "Play" }).disabled).toBe(true);
  });

  it("decodes the bound take, seeks, follows playback and retires it on a new run", async () => {
    const decoded = { duration: 83, numberOfChannels: 1, length: 2, getChannelData: () => new Float32Array([0.25, 0.75]) };
    const close = vi.fn(async () => {});
    const fetchSample = vi.fn(async () => new Response(new Uint8Array([1])));
    vi.stubGlobal("fetch", fetchSample);
    vi.stubGlobal("AudioContext", class { close = close; decodeAudioData = async () => decoded; });
    try {
      const output = data({ nodeType: "inference_acestep", styleTone: "terminal", targetDuration: 75,
        comparisonSamples: [{ artifact_id: "take/a", kind: "sample", name: "mix.wav", relative_path: "mix.wav",
          size_bytes: 1, modified_at: 1, run_id: "run", run_label: "Run", workflow_name: "Workflow" }] });
      const { container, rerender } = render(element(output));
      await screen.findByText("0:00 / 1:23");
      expect(screen.getByText("Ready")).toBeTruthy();
      expect(fetchSample).toHaveBeenCalledWith("/api/runs/run/artifacts/take%2Fa/content", expect.objectContaining({ signal: expect.anything() }));
      expect(close).toHaveBeenCalledOnce();
      const audio = container.querySelector("audio")!;
      const playhead = screen.getByRole("button", { name: "Output playhead" });
      expect(playhead.firstElementChild?.getAttribute("style")).toContain("25%");
      expect(playhead.lastElementChild?.getAttribute("style")).toContain("75%");
      const play = vi.spyOn(audio, "play");
      const pause = vi.spyOn(audio, "pause");
      fireEvent.click(screen.getByRole("button", { name: "Play" }));
      expect(play).toHaveBeenCalled();
      fireEvent.playing(audio);
      fireEvent.keyDown(playhead, { key: "ArrowRight" });
      expect(audio.currentTime).toBe(5);
      audio.currentTime = 27;
      fireEvent.timeUpdate(audio);
      expect(screen.getByText("0:27 / 1:23")).toBeTruthy();
      fireEvent.click(screen.getByRole("button", { name: "Pause" }));
      expect(pause).toHaveBeenCalled();
      fireEvent.pause(audio);
      rerender(element({ ...output, comparisonRunning: true }));
      await waitFor(() => expect(container.querySelector("audio")).toBeNull());
      expect(screen.queryByText("Ready")).toBeNull();
      expect(screen.getByRole("progressbar")).toBeTruthy();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("opens the inspector by keyboard without intercepting nested actions", () => {
    const open = vi.fn();
    const onDelete = vi.fn();
    const canvasClick = vi.fn();
    render(<div onClick={canvasClick}>{element(data({ selected: true, onOpenInspector: open, onDelete }))}</div>);
    const card = screen.getByRole("group", { name: /Dataset node.*open inspector/i });
    card.focus();
    expect(document.activeElement).toBe(card);
    fireEvent.keyDown(card, { key: "Enter" });
    fireEvent.keyDown(card, { key: " " });
    fireEvent.keyDown(screen.getByRole("textbox", { name: /^Manifest/ }), { key: "Enter" });
    expect(open).toHaveBeenCalledTimes(2);
    expect(open).toHaveBeenLastCalledWith("dataset");
    const remove = screen.getByRole("button", { name: "Delete Dataset" });
    fireEvent.keyDown(remove, { key: "Enter" });
    fireEvent.click(remove);
    fireEvent.click(screen.getByRole("button", { name: "Collapse parameters" }));
    expect(open).toHaveBeenCalledTimes(2);
    expect(onDelete).toHaveBeenCalledWith("dataset");
    expect(canvasClick).not.toHaveBeenCalled();
  });

  it("hides inspector-only technical fields from canvas parameters", () => {
    const comparisonFields: ArriettyNodeData["fields"] = [
      { key: "selected_run_ids", label: "Selected run IDs", kind: "string", default: "[]" },
      { key: "compare_base", label: "Compare base", kind: "boolean", default: true },
    ];
    const { rerender } = render(element(data({
      nodeType: "cross_run_comparison",
      fields: comparisonFields,
      advancedFields: [],
      params: { selected_run_ids: "[]", compare_base: true },
    })));
    expect(screen.queryByText("Selected run IDs")).toBeNull();
    expect(screen.getByRole("switch", { name: "Compare base" })).toBeTruthy();

    const coverageFields: ArriettyNodeData["fields"] = [
      { key: "selected_run_id", label: "Selected run", kind: "string", default: "" },
      { key: "selected_execution_id", label: "Selected execution", kind: "string", default: "" },
      { key: "group_by", label: "Group by", kind: "string", default: "" },
      { key: "confidence_percent", label: "Confidence", kind: "number", default: 95 },
      { key: "resamples", label: "Resamples", kind: "integer", default: 1000 },
      { key: "seed", label: "Seed", kind: "integer", default: 0 },
      { key: "min_samples", label: "Minimum samples", kind: "integer", default: 5 },
      { key: "output_label", label: "Output label", kind: "string", default: "" },
    ];
    rerender(element(data({
      nodeType: "evaluation_coverage_report",
      fields: coverageFields,
      advancedFields: [],
      params: { output_label: "visible" },
    })));
    for (const label of ["Selected run", "Selected execution", "Group by", "Confidence", "Resamples", "Seed", "Minimum samples"]) {
      expect(screen.queryByText(label)).toBeNull();
    }
    expect(screen.getByRole("textbox", { name: /^Output label/ })).toBeTruthy();
  });

  it("uses compact inspector fallbacks for complex canvas fields", () => {
    const open = vi.fn();
    const score = JSON.stringify({
      format: "arrietty.score",
      version: 1,
      title: "Motif",
      ppq: 480,
      tempo: 120,
      meter: [4, 4],
      key: "C",
      bars: 1,
      tracks: [{ name: "Melody", program: 0, drum: false, notes: [{ pitch: 60, start: 0, duration: 240, velocity: 90 }] }],
      chords: [],
    });
    const { container } = render(element(data({
      fields: [
        { key: "score", label: "Score", kind: "score", default: null },
        { key: "suite", label: "Prompt suite", kind: "prompt_suite", default: null },
        { key: "regions", label: "Song regions", kind: "song_regions", default: null },
      ],
      advancedFields: [],
      params: {
        score,
        suite: { cases: [{}, {}], adapter_strengths: [1] },
        regions: { regions: [{}] },
      },
      onOpenInspector: open,
    })));

    expect(screen.getByText("1 note · 1 bar")).toBeTruthy();
    expect(screen.getByText("2 prompt cases · 1 strength")).toBeTruthy();
    expect(screen.getByText("1 region")).toBeTruthy();
    expect(screen.queryByTestId("score-heavy-editor")).toBeNull();
    expect(screen.queryByTestId("prompt-suite-heavy-editor")).toBeNull();
    expect(screen.queryByTestId("song-regions-heavy-editor")).toBeNull();
    expect(container.querySelector(".score-editor, .prompt-suite, .song-regions")).toBeNull();
    fireEvent.click(screen.getAllByRole("button", { name: "Edit in Inspector" })[0]);
    expect(open).toHaveBeenCalledWith("dataset");
  });

  it("lets command palette and Escape keys propagate from inline parameters", () => {
    const parentKeyDown = vi.fn();
    render(<div onKeyDown={parentKeyDown}>{element(data())}</div>);
    const input = screen.getByRole("textbox", { name: /^Manifest/ });
    fireEvent.keyDown(input, { key: "k", ctrlKey: true });
    expect(parentKeyDown).toHaveBeenCalledTimes(1);
    fireEvent.keyDown(input, { key: "K", metaKey: true });
    expect(parentKeyDown).toHaveBeenCalledTimes(2);
    fireEvent.keyDown(input, { key: "Escape" });
    expect(parentKeyDown).toHaveBeenCalledTimes(3);
    fireEvent.keyDown(input, { key: "a" });
    expect(parentKeyDown).toHaveBeenCalledTimes(3);
  });

  it("follows expansion defaults without render-time state updates", () => {
    const errorSpy = vi.spyOn(console, "error").mockImplementation(() => {});
    try {
      const { rerender } = render(element(data({ expandAllNodes: true })));
      fireEvent.click(screen.getByRole("button", { name: "Collapse parameters" }));
      expect(screen.queryByRole("textbox", { name: /^Manifest/ })).toBeNull();
      rerender(element(data({ expandAllNodes: false })));
      expect(screen.queryByRole("textbox", { name: /^Manifest/ })).toBeNull();
      const renderStateWarnings = errorSpy.mock.calls.filter(([message]) => String(message).includes("Cannot update a component"));
      expect(renderStateWarnings).toEqual([]);
    } finally {
      errorSpy.mockRestore();
    }
  });

  it("closes the node help tooltip with Escape", () => {
    render(element(data()));
    const help = screen.getByRole("button", { name: "About this node" });
    const tooltip = screen.getByText("Choose the training manifest.");
    expect(tooltip.className).not.toContain("node-help-tooltip--open");
    help.focus();
    fireEvent.focus(help);
    expect(document.activeElement).toBe(help);
    expect(tooltip.className).toContain("node-help-tooltip--open");
    fireEvent.keyDown(help, { key: "Escape" });
    expect(tooltip.className).not.toContain("node-help-tooltip--open");
    expect(document.activeElement).not.toBe(help);
    fireEvent.mouseEnter(help);
    expect(help.getAttribute("aria-expanded")).toBe("true");
    fireEvent.mouseLeave(help);
    expect(help.getAttribute("aria-expanded")).toBe("false");
    fireEvent.focus(help);
    fireEvent.click(help);
    expect(tooltip.className).toContain("node-help-tooltip--open");
    fireEvent.click(help);
    expect(tooltip.className).not.toContain("node-help-tooltip--open");
    fireEvent.click(help);
    expect(tooltip.className).toContain("node-help-tooltip--open");
    fireEvent.pointerDown(document.body);
    expect(tooltip.className).not.toContain("node-help-tooltip--open");
  });

  it("never applies optional-unconnected to output ports and collapses >2 unconnected optional inputs", () => {
    const { container } = render(element(data({
      inputs: [
        { key: "req", label: "Model", kind: "model", required: true, connected: false, connectedCount: 0 },
        { key: "opt1", label: "Lyrics", kind: "text", required: false, connected: false, connectedCount: 0 },
        { key: "opt2", label: "Ref audio", kind: "audio", required: false, connected: false, connectedCount: 0 },
        { key: "opt3", label: "Adapter", kind: "adapter", required: false, connected: false, connectedCount: 0 },
        { key: "opt4", label: "Seed", kind: "number", required: false, connected: false, connectedCount: 0 },
      ],
      outputs: [
        { key: "audio_out", label: "Rendered Audio", kind: "audio", required: false, connected: false, connectedCount: 0 },
      ],
    })));

    const outLabel = screen.getByText("Rendered Audio").closest(".node-port-label") as HTMLElement;
    expect(outLabel).toBeTruthy();
    expect(outLabel.className).not.toContain("optional-unconnected");
    expect(container.querySelector(".node-port-row.out.optional-unconnected")).toBeNull();

    const toggle = screen.getByRole("button", { name: /\+4 optional inputs/i });
    expect(toggle.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByText("Lyrics")).toBeNull();
    fireEvent.click(toggle);
    expect(toggle.getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByText("Lyrics")).toBeTruthy();
    expect(screen.getByText("Seed")).toBeTruthy();
  });

  it("syncs node header colors with shared catColors and renders all 4 role silhouettes", () => {
    const cases: Array<{ category: string; styleTone: ArriettyNodeData["styleTone"]; shape: string }> = [
      { category: "model", styleTone: "default", shape: "shape-cartridge" },
      { category: "prompt", styleTone: "default", shape: "shape-score" },
      { category: "sampler", styleTone: "default", shape: "shape-module" },
      { category: "terminal", styleTone: "terminal", shape: "shape-terminal" },
    ];
    for (const item of cases) {
      const { container, unmount } = render(element(data({ category: item.category, styleTone: item.styleTone })));
      const card = container.querySelector(".node-card") as HTMLElement;
      const header = container.querySelector(".node-header") as HTMLElement;
      expect(card.className).toContain(item.shape);
      expect(header.style.getPropertyValue("--node-cat-color")).toBe(catColors[item.category]);
      unmount();
    }
  });
});

it("disables unsupported processing controls and explains why", () => {
  const toggle = vi.fn();
  render(<NodeForTest data={data({ onToggleControl: toggle })} />);
  for (const name of ["Bypass Dataset", "Mute Dataset"]) {
    const button = screen.getByRole("button", { name });
    expect(button).toHaveProperty("disabled", true);
    expect(button.getAttribute("aria-disabled")).toBe("true");
    expect(button.title).toMatch(/available only/);
    fireEvent.click(button);
  }
  expect(toggle).not.toHaveBeenCalled();
});

it("opens the score inspector and preserves half-decibel bus gains", () => {
  const open = vi.fn();
  const { rerender } = render(element(data({ nodeType: "nnsvs_score", expandAllNodes: false, onOpenInspector: open })));
  fireEvent.click(screen.getByText("Edit in Inspector"));
  expect(open).toHaveBeenCalledWith("dataset");
  rerender(element(data({ nodeType: "audio_stem_mixer", expandAllNodes: true,
    params: { vocals_gain_db: 0.5, drums_gain_db: -0.5 } })));
  expect(screen.getByText("VOC +0.5 dB")).toBeTruthy();
  expect(screen.getByText("DRM -0.5 dB")).toBeTruthy();
  expect(screen.queryByText("Manifest: data.csv")).toBeNull();
});

it("renders bypassed nodes with ghost class and inline header arrow glyph without shifting layout", () => {
  const { container } = render(<NodeForTest data={data({ controlState: "bypassed" })} />);
  expect(container.querySelector(".node-card.control-bypassed")).toBeTruthy();
  const indicator = screen.getByRole("img", { name: "Bypassed" });
  expect(indicator.textContent).toBe("↷");
  expect(indicator.parentElement?.classList.contains("node-header")).toBe(true);
  expect(indicator.closest(".node-header-copy")).toBeNull();
  expect(screen.queryByText("BYPASS")).toBeNull();
});
