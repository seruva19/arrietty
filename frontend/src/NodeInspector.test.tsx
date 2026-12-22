import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { NodeInspector } from "./NodeInspector";
import type { ArriettyNodeData } from "./ArriettyNode";
import type { BoundRunArtifact, CatalogNodeType, FieldSpec, GraphNode } from "./studio-types";
import { focusGraphErrorTarget } from "./studio-error-focus";
import * as scoreRequests from "./score/score-requests";
import { NODE_PARAM_PRESETS_STORAGE_KEY } from "./studio-node-presets";

type WidgetProps = { node: GraphNode; nodeType: CatalogNodeType; onParamChange: (id: string, field: FieldSpec, value: unknown) => void };
type SpecialProps = { field: FieldSpec; value?: unknown; variant: string; params?: Record<string, unknown>; onChange: (value: unknown) => void };

vi.mock("./DatasetFolderBuilder", () => ({ DatasetFolderBuilder: ({ node, nodeType, onParamChange }: WidgetProps) => <button type="button" data-testid="dataset-builder" onClick={() => { const field = nodeType.fields?.[0]; if (field) onParamChange(node.id, field, "widget-value"); }}>Dataset builder</button> }));
vi.mock("./CrossRunComparison", () => ({ CrossRunComparison: ({ node, nodeType, onParamChange }: WidgetProps) => <button type="button" data-testid="cross-run" onClick={() => { const field = nodeType.fields?.[0]; if (field) onParamChange(node.id, field, "widget-value"); }}>Cross-run comparison</button> }));
vi.mock("./EvaluationCoverage", () => ({ EvaluationCoverage: ({ node, nodeType, onParamChange }: WidgetProps) => <button type="button" data-testid="coverage" onClick={() => { const field = nodeType.fields?.[0]; if (field) onParamChange(node.id, field, "widget-value"); }}>Evaluation coverage</button> }));
vi.mock("./score/ScoreField", () => ({ ScoreField: ({ field, value, variant, params, onChange }: SpecialProps) => <button type="button" data-testid="score" data-variant={variant} data-value={String(value)} data-context={String(params?.extra)} onClick={() => onChange("score-change")}>{field.label}</button> }));
vi.mock("./PromptSuiteField", () => ({ PromptSuiteField: ({ field, value, variant, onChange }: SpecialProps) => <button type="button" data-testid="suite" data-variant={variant} data-value={String(value)} onClick={() => onChange("suite-change")}>{field.label}</button> }));
vi.mock("./SongRegionsEditorField", () => ({ SongRegionsEditorField: ({ field, value, variant, onChange }: SpecialProps) => <button type="button" data-testid="regions" data-variant={variant} data-value={String(value)} onClick={() => onChange("regions-change")}>{field.label}</button> }));
vi.mock("./useSampleReviews", () => ({ useSampleReviews: () => ({ view: () => ({ rating: null, best: false, available: true, loading: false, saving: false, error: null }), rate: vi.fn(), markBest: vi.fn(), reload: vi.fn() }) }));
vi.mock("./SampleReviewControls", () => ({ AudioWaveform: ({ label }: { label: string }) => <span>{label}</span>, SampleRating: () => <span>Rating</span>, audioWaveformPeaks: () => [] }));

afterEach(() => {
  vi.unstubAllGlobals();
  window.localStorage.removeItem(NODE_PARAM_PRESETS_STORAGE_KEY);
});

function node(type: string, params: Record<string, unknown> = {}): GraphNode {
  return { id: "raw-technical-node-937", type, params, position: { x: 0, y: 0 } };
}
function nodeType(type: string, fields: FieldSpec[] = []): CatalogNodeType {
  return { type, title: "Human readable title", category: "training", fields };
}
function renderData(current: GraphNode, overrides: Partial<ArriettyNodeData> = {}): ArriettyNodeData {
  return { id: current.id, title: "Human readable title", description: "", category: "training", summary: "", styleTone: "default", selected: true, nodeType: current.type, inputs: [], outputs: [], fields: [], advancedFields: [], params: current.params, onDelete: vi.fn(), onParamChange: vi.fn(), ...overrides };
}

describe("NodeInspector primary editing", () => {
  it("finds changed fields and reveals a filtered field when opening a problem", async () => {
    const current = node("editable", { batch_size: 4 });
    const type = nodeType("editable", [
      { key: "batch_size", label: "Batch size", kind: "integer", default: 8, section: "Runtime" },
      { key: "manifest", label: "Manifest", kind: "string", default: "", required: true, section: "Inputs" },
    ]);
    render(<div id="workflow-tools-panel"><NodeInspector node={current} nodeType={type} onParamChange={vi.fn()} /></div>);
    fireEvent.change(screen.getByRole("searchbox", { name: "Find settings" }), { target: { value: "batch_size" } });
    expect(screen.getByRole("spinbutton", { name: "Batch size" })).toBeTruthy();
    expect(screen.queryByRole("textbox", { name: /Manifest/ })).toBeNull();
    fireEvent.click(screen.getByRole("checkbox", { name: "Changed only" }));
    focusGraphErrorTarget({ nodeId: current.id, fieldKey: "manifest" });
    await waitFor(() => expect(document.activeElement).toBe(screen.getByRole("textbox", { name: /Manifest/ })));
  });

  it("keeps Advanced collapsed by default while search reveals matches across sections", () => {
    const fields: FieldSpec[] = [
      { key: "alpha", label: "Alpha", kind: "string", default: "", section: "General" },
      { key: "beta", label: "Beta", kind: "string", default: "", section: "Advanced" },
      { key: "gamma", label: "Gamma", kind: "string", default: "", section: "Runtime" },
    ];
    const current = node("editable");
    render(<NodeInspector node={current} nodeType={nodeType(current.type, fields)} onParamChange={vi.fn()} />);

    const advancedToggle = screen.getByRole("button", { name: /Advanced/ });
    expect(advancedToggle.getAttribute("aria-expanded")).toBe("false");
    expect(screen.getByRole("textbox", { name: "Alpha" })).toBeTruthy();
    expect(screen.queryByRole("textbox", { name: "Beta" })).toBeNull();
    expect(screen.getByRole("textbox", { name: "Gamma" })).toBeTruthy();

    const searchbox = screen.getByRole("searchbox", { name: "Find settings" });
    fireEvent.change(searchbox, { target: { value: "beta" } });
    expect(screen.getByRole("button", { name: /Advanced/ }).getAttribute("aria-expanded")).toBe("true");
    expect(screen.queryByRole("textbox", { name: "Alpha" })).toBeNull();
    expect(screen.getByRole("textbox", { name: "Beta" })).toBeTruthy();
    expect(screen.queryByRole("textbox", { name: "Gamma" })).toBeNull();

    fireEvent.change(searchbox, { target: { value: "advanced" } });
    expect(screen.getByRole("textbox", { name: "Beta" })).toBeTruthy();
    fireEvent.change(searchbox, { target: { value: "" } });
    expect(screen.getByRole("button", { name: /Advanced/ }).getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByRole("textbox", { name: "Beta" })).toBeNull();
  });

  it("marks falsy modified values and resets single fields to exact defaults", () => {
    const fields: FieldSpec[] = [
      { key: "enabled", label: "Enabled", kind: "boolean", default: true, section: "General" },
      { key: "batch", label: "Batch", kind: "integer", default: 8, section: "General" },
      { key: "text", label: "Text", kind: "string", default: "stock", section: "General" },
    ];
    const current = node("editable", { enabled: false, batch: 0, text: "stock" });
    const onChange = vi.fn();
    render(<NodeInspector node={current} nodeType={nodeType(current.type, fields)} onParamChange={onChange} />);

    expect(screen.getAllByText("Modified")).toHaveLength(2);
    expect(screen.getByText("2 modified")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Reset Text to default" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Reset Enabled to default" }));
    fireEvent.click(screen.getByRole("button", { name: "Reset Batch to default" }));
    expect(onChange).toHaveBeenCalledWith(current.id, fields[0], true);
    expect(onChange).toHaveBeenCalledWith(current.id, fields[1], 8);
  });

  it("resets a node in one batched callback without dropping falsy or unknown params", () => {
    const fields: FieldSpec[] = [
      { key: "enabled", label: "Enabled", kind: "boolean", default: true, section: "General" },
      { key: "batch", label: "Batch", kind: "integer", default: 8, section: "General" },
      { key: "optional", label: "Optional", kind: "string", default: "", section: "Advanced" },
    ];
    const nested = { keep: true };
    const current = node("editable", {
      enabled: false,
      batch: 0,
      optional: "set",
      unknown_false: false,
      unknown_zero: 0,
      unknown_text: "",
      nested,
    });
    const onParamsChange = vi.fn();
    render(<NodeInspector node={current} nodeType={nodeType(current.type, fields)} onParamChange={vi.fn()} onParamsChange={onParamsChange} />);

    fireEvent.click(screen.getByText("Defaults & presets"));
    fireEvent.click(screen.getByRole("button", { name: "Reset node" }));
    expect(onParamsChange).toHaveBeenCalledTimes(1);
    const [nodeId, values] = onParamsChange.mock.calls[0] as [string, Record<string, unknown>];
    expect(nodeId).toBe(current.id);
    expect(values).toMatchObject({
      enabled: true,
      batch: 8,
      optional: "",
      unknown_false: false,
      unknown_zero: 0,
      unknown_text: "",
      nested: { keep: true },
    });
    expect(values.nested).not.toBe(nested);
  });

  it("saves, persists, applies and deletes named presets with falsy and unknown params", () => {
    const fields: FieldSpec[] = [
      { key: "enabled", label: "Enabled", kind: "boolean", default: true, section: "General" },
      { key: "batch", label: "Batch", kind: "integer", default: 8, section: "General" },
      { key: "optional", label: "Optional", kind: "string", default: "", section: "Advanced" },
    ];
    const type = nodeType("editable", fields);
    const current = node("editable", { enabled: false, batch: 0, unknown_false: false, unknown_zero: 0 });
    const first = render(<NodeInspector node={current} nodeType={type} onParamChange={vi.fn()} onParamsChange={vi.fn()} />);
    fireEvent.click(screen.getByText("Defaults & presets"));
    fireEvent.change(screen.getByLabelText("Preset name"), { target: { value: "Low cost" } });
    fireEvent.click(screen.getByRole("button", { name: "Save preset" }));
    expect(screen.getByText('Saved preset "Low cost".')).toBeTruthy();
    const stored = JSON.parse(window.localStorage.getItem(NODE_PARAM_PRESETS_STORAGE_KEY)!);
    expect(stored.presets).toHaveLength(1);
    expect(stored.presets[0].params).toMatchObject({ enabled: false, batch: 0, optional: "", unknown_false: false, unknown_zero: 0 });
    first.unmount();

    const nextNode = node("editable", { enabled: true, batch: 8, unknown_false: true, extra: "keep" });
    const onParamsChange = vi.fn();
    render(<NodeInspector node={nextNode} nodeType={type} onParamChange={vi.fn()} onParamsChange={onParamsChange} />);
    fireEvent.click(screen.getByText("Defaults & presets"));
    fireEvent.change(screen.getByLabelText("Saved preset"), { target: { value: "Low cost" } });
    fireEvent.click(screen.getByRole("button", { name: "Apply preset" }));
    expect(onParamsChange).toHaveBeenCalledTimes(1);
    const values = onParamsChange.mock.calls[0][1] as Record<string, unknown>;
    expect(values).toMatchObject({
      enabled: false,
      batch: 0,
      optional: "",
      unknown_false: false,
      unknown_zero: 0,
      extra: "keep",
    });

    fireEvent.click(screen.getByRole("button", { name: "Delete preset" }));
    expect(screen.getByText('Deleted preset "Low cost".')).toBeTruthy();
    expect(JSON.parse(window.localStorage.getItem(NODE_PARAM_PRESETS_STORAGE_KEY)!).presets).toEqual([]);
  });

  it("renders all visible sections, false and zero values, help IDs and error focus", () => {
    const fields: FieldSpec[] = [
      { key: "enabled", label: "Enabled", kind: "boolean", default: true, section: "General" },
      { key: "batch", label: "Batch", kind: "integer", default: 8, section: "General" },
      { key: "default_off", label: "Default off", kind: "boolean", default: false, section: "Advanced" },
      { key: "default_zero", label: "Default zero", kind: "number", default: 0, section: "Advanced" },
      { key: "manifest", label: "Manifest", kind: "string", default: "", required: true, help: "Choose a manifest.", section: "Advanced" },
      { key: "target_modules", label: "Target modules", kind: "string", default: "", section: "Advanced" },
      { key: "hidden", label: "Hidden field", kind: "string", default: "", section: "Advanced" },
    ];
    const current = { ...node("editable", { enabled: false, batch: 0 }), hidden_fields: ["hidden"] };
    const onChange = vi.fn();
    const { container } = render(<>
      <div data-node-id={current.id} data-field-key="manifest"><input aria-label="Canvas duplicate" /></div>
      <div id="workflow-tools-panel" className="right-drawer-panel" aria-hidden="false">
        <div className="drawer-section-stack inspector-pane">
          <section className="drawer-card drawer-card--inspector">
            <NodeInspector node={current} nodeType={nodeType(current.type, fields)} onParamChange={onChange} />
          </section>
        </div>
      </div>
    </>);
    expect(screen.getByRole("heading", { name: "Human readable title" })).toBeTruthy();
    expect(container.textContent).not.toContain(current.id);
    expect(container.querySelector("#workflow-tools-panel .node-inspector")?.getAttribute("data-node-id")).toBe(current.id);
    const advancedToggle = screen.getByRole("button", { name: /Advanced/ });
    expect(advancedToggle.getAttribute("aria-expanded")).toBe("false");
    expect(screen.queryByRole("switch", { name: "Default off" })).toBeNull();
    fireEvent.click(advancedToggle);
    expect(screen.getByRole("button", { name: /Advanced/ }).getAttribute("aria-expanded")).toBe("true");
    expect(screen.getByRole("switch", { name: "Enabled" }).getAttribute("aria-checked")).toBe("false");
    expect(screen.getByRole("switch", { name: "Default off" }).getAttribute("aria-checked")).toBe("false");
    expect((screen.getByRole("spinbutton", { name: "Batch" }) as HTMLInputElement).value).toBe("0");
    expect((screen.getByRole("spinbutton", { name: "Default zero" }) as HTMLInputElement).value).toBe("0");
    expect(screen.queryByText("Hidden field")).toBeNull();
    fireEvent.click(screen.getByRole("switch", { name: "Enabled" }));
    fireEvent.change(screen.getByRole("spinbutton", { name: "Batch" }), { target: { value: "2" } });
    expect(onChange).toHaveBeenCalledWith(current.id, fields[0], true);
    expect(onChange).toHaveBeenCalledWith(current.id, fields[1], 2);
    const targets = screen.getByRole("textbox", { name: "Target modules" });
    expect(targets.tagName).toBe("TEXTAREA");
    fireEvent.change(targets, { target: { value: "q_proj\nv_proj" } });
    expect(onChange).toHaveBeenCalledWith(current.id, fields[5], "q_proj\nv_proj");
    const manifest = screen.getByRole("textbox", { name: /Manifest/ });
    expect(manifest.getAttribute("aria-invalid")).toBe("true");
    const ids = (manifest.getAttribute("aria-describedby") || "").split(" ");
    expect(ids.map((id) => document.getElementById(id)?.textContent)).toEqual(["Choose a manifest.", "Required"]);

    const panel = container.querySelector<HTMLElement>("#workflow-tools-panel")!;
    const canvasCopy = screen.getByRole("textbox", { name: "Canvas duplicate" });
    const target = { nodeId: current.id, fieldKey: "manifest" };
    canvasCopy.focus();
    panel.setAttribute("aria-hidden", "true");
    expect(focusGraphErrorTarget(target)).toBe(false);
    expect(document.activeElement).toBe(canvasCopy);
    panel.setAttribute("aria-hidden", "false");
    panel.setAttribute("inert", "");
    expect(focusGraphErrorTarget(target)).toBe(false);
    expect(document.activeElement).toBe(canvasCopy);
    panel.removeAttribute("inert");
    const manifestField = manifest.closest<HTMLElement>("[data-field-key]");
    expect(manifestField).toBeTruthy();
    manifestField!.hidden = true;
    expect(focusGraphErrorTarget(target)).toBe(false);
    expect(document.activeElement).toBe(canvasCopy);
    manifestField!.hidden = false;
    expect(focusGraphErrorTarget({ nodeId: "another-node", fieldKey: "manifest" })).toBe(false);
    expect(focusGraphErrorTarget({ nodeId: current.id, fieldKey: "missing" })).toBe(false);
    expect(document.activeElement).toBe(canvasCopy);
    expect(focusGraphErrorTarget(target)).toBe(true);
    expect(document.activeElement).toBe(manifest);
  });

  it("marks numeric range and integer issues and forwards numeric edits", () => {
    const fields: FieldSpec[] = [
      { key: "rank", label: "Rank", kind: "number", default: 16, min: 1, max: 64 },
      { key: "steps", label: "Steps", kind: "integer", default: 1200, min: 1 },
    ];
    const current = node("editable", { rank: 128, steps: 1200.5 });
    const onChange = vi.fn();
    render(<NodeInspector node={current} nodeType={nodeType(current.type, fields)} onParamChange={onChange} />);
    const rank = screen.getByRole("spinbutton", { name: "Rank" });
    const steps = screen.getByRole("spinbutton", { name: "Steps" });
    expect(rank.getAttribute("aria-invalid")).toBe("true");
    expect(steps.getAttribute("aria-invalid")).toBe("true");
    expect(screen.getByText("Maximum 64")).toBeTruthy();
    expect(screen.getByText("Enter a whole number")).toBeTruthy();
    const descriptions = (control: HTMLElement) => (control.getAttribute("aria-describedby") || "")
      .split(" ").map((id) => document.getElementById(id)?.textContent);
    expect(descriptions(rank)).toContain("Maximum 64");
    expect(descriptions(steps)).toContain("Enter a whole number");
    fireEvent.change(steps, { target: { value: "1400" } });
    expect(onChange).toHaveBeenCalledWith(current.id, fields[1], 1400);
  });

  it("keeps structured editors and their callbacks in inspector mode", () => {
    const fields: FieldSpec[] = [
      { key: "score", label: "Score", kind: "score", default: null },
      { key: "suite", label: "Suite", kind: "prompt_suite", default: null },
      { key: "regions", label: "Regions", kind: "song_regions", default: null },
    ];
    const current = node("editable", { score: "s", suite: "p", regions: "r", extra: "context" });
    const onChange = vi.fn();
    const { container } = render(<NodeInspector node={current} nodeType={nodeType(current.type, fields)} onParamChange={onChange} />);
    for (const id of ["score", "suite", "regions"]) expect(screen.getByTestId(id).getAttribute("data-variant")).toBe("inspector");
    expect(Array.from(container.querySelectorAll('[data-testid="score"], [data-testid="suite"], [data-testid="regions"]'), (element) => element.getAttribute("data-testid"))).toEqual(["score", "suite", "regions"]);
    expect(["score", "suite", "regions"].map((id) => screen.getByTestId(id).getAttribute("data-value"))).toEqual(["s", "p", "r"]);
    expect(screen.getByTestId("score").getAttribute("data-context")).toBe("context");
    fireEvent.click(screen.getByTestId("score"));
    fireEvent.click(screen.getByTestId("suite"));
    fireEvent.click(screen.getByTestId("regions"));
    expect(onChange).toHaveBeenCalledWith(current.id, fields[0], "score-change");
    expect(onChange).toHaveBeenCalledWith(current.id, fields[1], "suite-change");
    expect(onChange).toHaveBeenCalledWith(current.id, fields[2], "regions-change");
  });

  it("moves full telemetry, preflight details and effective ranks into the inspector", () => {
    const monitor = node("training_monitor");
    const telemetry = { runId: "run", status: "running", stage: "Training", currentStep: 3, totalSteps: 12, loss: 0, speed: 2, vramMb: 100, ramMb: 200, etaSeconds: 10, learningRate: 0.001, lossHistory: [2, 1] };
    const { rerender } = render(<NodeInspector node={monitor} nodeType={nodeType(monitor.type)} renderData={renderData(monitor, { telemetry })} onParamChange={vi.fn()} />);
    expect(screen.getByRole("progressbar", { name: "Training progress" }).getAttribute("aria-valuenow")).toBe("25");
    expect(screen.getByText("0.000")).toBeTruthy();
    expect(screen.getByRole("img", { name: "Live loss history" })).toBeTruthy();
    const preflight = node("training_preflight");
    const preflightItems = [{ label: "Manifest", value: "Missing", state: "error" }] as NonNullable<ArriettyNodeData["preflightItems"]>;
    rerender(<NodeInspector node={preflight} nodeType={nodeType(preflight.type)} renderData={renderData(preflight, { preflightItems })} onParamChange={vi.fn()} />);
    expect(screen.getByText("Missing")).toBeTruthy();
    expect(screen.getByText("1 blockers")).toBeTruthy();
    const yue = node("yue2_training");
    const fields: FieldSpec[] = [
      { key: "objective", label: "Training mode", kind: "select", default: "paired", options: ["paired", "semantic"] },
      { key: "ar_rank", label: "AR rank", kind: "integer", default: 3 },
      { key: "nar_rank", label: "NAR rank", kind: "integer", default: 5 },
    ];
    rerender(<NodeInspector node={yue} nodeType={nodeType(yue.type, fields)} onParamChange={vi.fn()} />);
    expect(screen.getByText(/Paired: AR rank 3 · NAR rank 5/)).toBeTruthy();
  });

  it("previews symbolic output as ABC rather than an audio transport", async () => {
    const current = node("inference_folkrnn", {});
    const score: BoundRunArtifact = { artifact_id: "score", kind: "sample", name: "result.abc",
      relative_path: "out/result.abc", size_bytes: 12, modified_at: 1, run_id: "run", run_label: "Run", workflow_name: "Workflow" };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("X:1\nK:C\nCDEF")));
    render(<NodeInspector node={current} nodeType={nodeType(current.type, [])}
      renderData={renderData(current, { comparisonSamples: [score] })} onParamChange={vi.fn()} />);
    expect(screen.getByRole("button", { name: "Generate ABC samples" })).toBeTruthy();
    expect(await screen.findByText(/CDEF/)).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Play selected" })).toBeNull();
    const importScore = vi.spyOn(scoreRequests, "importScoreRequest").mockResolvedValue({ score: "imported-score", warnings: [], format: "abc" });
    try {
      fireEvent.click(screen.getByRole("button", { name: "Open ABC in editor" }));
      expect((await screen.findByRole("button", { name: "Score draft" })).getAttribute("data-value")).toBe("imported-score");
      expect(importScore.mock.calls[0][0].name).toBe("result.abc");
      expect(screen.getByText(/CDEF/)).toBeTruthy();
    } finally { importScore.mockRestore(); }
  });

  it("preserves playback and only invokes generation on an explicit click", () => {
    vi.stubGlobal("AudioContext", undefined);
    const field: FieldSpec = { key: "compare_base", label: "Compare base", kind: "boolean", default: true };
    const current = node("inference_test", { compare_base: false });
    const sample: BoundRunArtifact = { artifact_id: "sample", kind: "sample", name: "base.wav", relative_path: "comparison/base/base.wav", size_bytes: 1, modified_at: 1, run_id: "run", run_label: "Run", workflow_name: "Workflow" };
    const run = vi.fn();
    const live = renderData(current, { comparisonSamples: [sample], comparisonRunning: false, onRunComparison: run });
    const type = nodeType(current.type, [field]);
    const { rerender } = render(<NodeInspector node={current} nodeType={type} renderData={live} onParamChange={vi.fn()} />);
    expect(run).not.toHaveBeenCalled();
    const samplesButton = screen.getByRole("button", { name: "Generate samples" });
    expect(samplesButton.textContent).not.toMatch(/lora/i);
    expect(screen.getByRole("button", { name: "Play selected" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "A/B" })).toBeTruthy();
    fireEvent.click(samplesButton);
    expect(run).toHaveBeenCalledTimes(1);
    const defaultCompare = { ...current, params: {} };
    rerender(<NodeInspector node={defaultCompare} nodeType={type} renderData={live} onParamChange={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Generate comparison" }));
    expect(run).toHaveBeenCalledTimes(2);
    rerender(<NodeInspector node={defaultCompare} nodeType={type} renderData={{ ...live, comparisonRunning: true }} onParamChange={vi.fn()} />);
    const running = screen.getByRole("button", { name: "Generating comparison…" }) as HTMLButtonElement;
    expect(running.disabled).toBe(true);
    fireEvent.click(running);
    expect(run).toHaveBeenCalledTimes(2);
    rerender(<NodeInspector node={defaultCompare} nodeType={type} renderData={{ ...live, id: "another-node" }} onParamChange={vi.fn()} />);
    expect((screen.getByRole("button", { name: "Generate comparison" }) as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText("Live sample data is unavailable.")).toBeTruthy();
    expect(screen.queryByRole("button", { name: "Play selected" })).toBeNull();
    expect(run).toHaveBeenCalledTimes(2);
  });

  it.each([
    ["dataset_source", "dataset-builder", "manifest"],
    ["cross_run_comparison", "cross-run", "selected_run_ids"],
    ["evaluation_coverage_report", "coverage", "min_samples"],
  ])("retains the %s specialized inspector and callback", (type, testId, key) => {
    const field: FieldSpec = { key, label: "Special field", kind: "string", default: "" };
    const current = node(type);
    const onChange = vi.fn();
    render(<NodeInspector node={current} nodeType={nodeType(type, [field])} onParamChange={onChange} />);
    fireEvent.click(screen.getByTestId(testId));
    expect(onChange).toHaveBeenCalledWith(current.id, field, "widget-value");
    if (type !== "dataset_source") expect(screen.queryByText("Special field")).toBeNull();
  });
});

it("keeps Master settings alongside the console without duplicate bus fields", () => {
  const current = node("audio_stem_mixer", { vocals_mute: true });
  const type = nodeType(current.type, [
    { key: "vocals_mute", label: "Vocals mute", kind: "boolean", default: false, section: "Vocals Bus" },
    { key: "peak_limit_dbtp", label: "Master ceiling", kind: "number", default: -1, section: "Master" },
  ]);
  const change = vi.fn();
  const view = (mute: boolean) => <NodeInspector node={{ ...current, params: { vocals_mute: mute, vocals_solo: !mute } }}
    nodeType={type} onParamChange={vi.fn()} onParamsChange={change} />;
  const { rerender } = render(view(true));
  expect(screen.queryByText("Vocals Bus")).toBeNull();
  expect(screen.getByText("Master ceiling")).toBeTruthy();
  expect(screen.getByText("6 ch")).toBeTruthy();
  fireEvent.click(screen.getByText("All 16"));
  expect(screen.getByText("16 ch")).toBeTruthy();
  fireEvent.click(screen.getByLabelText("Solo Vocals"));
  expect(change).toHaveBeenCalledWith(current.id, { vocals_mute: false, vocals_solo: true });
  rerender(view(false));
  fireEvent.click(screen.getByLabelText("Mute Vocals"));
  expect(change).toHaveBeenCalledWith(current.id, { vocals_mute: true, vocals_solo: false });
});

it("shows the manual selector only for the selector metric", () => {
  const type = nodeType("graph_if_switch", [
    { key: "selector_value", label: "Manual selector", kind: "select", default: "true", options: ["true", "false"] },
  ]);
  const view = (metric: string) => <NodeInspector node={node(type.type, { metric })} nodeType={type} onParamChange={vi.fn()} />;
  const { rerender } = render(view("duration_sec"));
  expect(screen.queryByText("Manual selector")).toBeNull();
  rerender(view("selector"));
  expect(screen.getByText("Manual selector")).toBeTruthy();
});
