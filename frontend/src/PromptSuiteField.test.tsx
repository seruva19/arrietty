import { useEffect, useState } from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { NodeInspector } from "./NodeInspector";
import { NodeFieldEditor } from "./NodeFieldEditor";
import { fieldIssue, nodeFieldIssues } from "./studio-field-validation";
import type { CatalogNodeType, FieldSpec, GraphSpec, PushStatus } from "./studio-types";
import { GRAPH_VERSION } from "./studio-version";
import { useStudioTabs } from "./useStudioTabs";

const field: FieldSpec = { key: "prompt_suite", label: "Prompt Suite", kind: "prompt_suite", default: null, required: true };
const suiteNodeType: CatalogNodeType = { type: "prompt_suite_node", title: "Prompt suite", category: "evaluation", fields: [field] };
type SuiteState = {
  version: number;
  suite_id: string;
  cases: Array<Record<string, unknown> & { id: string }>;
  adapter_strengths: unknown;
};

// The peer is synthetic: the application edits through the inspector.
function Harness({ initial = null, onUpdate }: { initial?: unknown; onUpdate?: (value: unknown) => void }) {
  const [value, setValue] = useState<unknown>(initial);
  const params = { prompt_suite: value };
  const change = (next: unknown) => { setValue(next); onUpdate?.(next); };
  return (
    <>
      <div data-testid="primary"><NodeInspector node={{ id: "suite-node", type: suiteNodeType.type, params, position: { x: 0, y: 0 } }} nodeType={suiteNodeType} onParamChange={(_id, _field, next) => change(next)} /></div>
      <div data-testid="peer"><NodeFieldEditor field={field} value={value} params={params} onChange={change} /></div>
      <output data-testid="value">{JSON.stringify(value)}</output>
      <output data-testid="issue">{fieldIssue(field, value) || ""}</output>
    </>
  );
}

function current(): SuiteState {
  return JSON.parse(screen.getByTestId("value").textContent || "null") as SuiteState;
}

function group(container: HTMLElement, index: number) {
  const section = within(within(container).getByRole("group", { name: `Prompt case ${index}` }));
  const edit = section.getByRole("button", { name: `Edit case ${index}` });
  if (edit.getAttribute("aria-expanded") === "false") fireEvent.click(edit);
  return section;
}

function inputValue(element: HTMLElement): string {
  return (element as HTMLInputElement | HTMLTextAreaElement).value;
}

describe("PromptSuiteField integration", () => {
  it("duplicates the source values with a distinct case ID", () => {
    const source = { id: "original", style_prompt: "chamber strings", seeds: [3], reference_audio: "/audio/reference.wav" };
    render(<Harness initial={{ version: 1, suite_id: "suite", cases: [source], adapter_strengths: [1] }} />);
    const primary = within(screen.getByTestId("primary"));
    fireEvent.click(primary.getByRole("button", { name: "Duplicate case 1" }));
    expect(primary.getByRole("button", { name: "Edit case 1" }).getAttribute("aria-expanded")).toBe("false");
    expect(primary.getByRole("button", { name: "Edit case 2" }).getAttribute("aria-expanded")).toBe("true");
    const [original, copy] = current().cases;
    expect(original).toEqual(source);
    expect(copy).toMatchObject({ style_prompt: source.style_prompt, seeds: source.seeds, reference_audio: source.reference_audio });
    expect(copy.id).not.toBe(original.id);
  });

  it("creates, edits, removes and synchronizes rows between the inspector and a controlled peer", () => {
    const onUpdate = vi.fn();
    render(<Harness onUpdate={onUpdate} />);
    const primaryElement = screen.getByTestId("primary");
    const peerElement = screen.getByTestId("peer");
    const primary = within(primaryElement);
    const peer = within(peerElement);
    expect(onUpdate).not.toHaveBeenCalled();
    expect(primary.getByRole("button", { name: "Create suite" })).toBeTruthy();
    expect(peer.getByRole("button", { name: "Create suite" })).toBeTruthy();

    fireEvent.click(primary.getByRole("button", { name: "Create suite" }));
    expect(current().version).toBe(1);
    expect(current().cases).toEqual([]);
    expect(current().adapter_strengths).toEqual([1]);
    fireEvent.click(primary.getByRole("button", { name: "Add case" }));
    const firstId = current().cases[0].id;
    expect(firstId).toMatch(/^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$/);
    expect(current().cases[0].seeds).toEqual([]);
    expect(current().cases[0].duration_seconds).toBeNull();
    expect(current().cases[0].steps).toBeNull();
    expect(current().cases[0].cfg_strength).toBeNull();

    fireEvent.change(primary.getByRole("textbox", { name: "Suite ID" }), { target: { value: "review-suite" } });
    fireEvent.change(group(primaryElement, 1).getByRole("textbox", { name: "Style text" }), { target: { value: "warm strings" } });
    fireEvent.change(group(primaryElement, 1).getByRole("textbox", { name: "Seeds" }), { target: { value: "12, 7" } });
    const duration = group(primaryElement, 1).getByRole("textbox", { name: "Duration (seconds)" });
    fireEvent.change(duration, { target: { value: "1.0" } });
    expect(inputValue(duration)).toBe("1.0");
    fireEvent.change(duration, { target: { value: "1.05" } });
    fireEvent.change(group(primaryElement, 1).getByRole("textbox", { name: "Steps" }), { target: { value: "8" } });
    fireEvent.change(group(primaryElement, 1).getByRole("textbox", { name: "CFG strength" }), { target: { value: "2.5" } });
    expect(current().cases[0].duration_seconds).toBe(1.05);
    expect(current().cases[0].steps).toBe(8);
    expect(current().cases[0].cfg_strength).toBe(2.5);

    fireEvent.click(primary.getByRole("button", { name: "Add case" }));
    const secondId = current().cases[1].id;
    expect(secondId).not.toBe(firstId);
    fireEvent.change(group(primaryElement, 2).getByRole("textbox", { name: "Lyrics" }), { target: { value: "a verse" } });
    fireEvent.change(group(primaryElement, 2).getByRole("textbox", { name: "Reference audio path" }), { target: { value: "/audio/reference.wav" } });
    fireEvent.change(group(primaryElement, 2).getByRole("textbox", { name: "Seeds" }), { target: { value: "9, 10, 11" } });
    fireEvent.change(primary.getByRole("textbox", { name: "Adapter strengths" }), { target: { value: "0.5, 1" } });
    expect(current().cases.map((row) => row.id)).toEqual([firstId, secondId]);
    expect(current().cases[0].seeds).toEqual([12, 7]);
    expect(current().adapter_strengths).toEqual([0.5, 1]);
    expect(primaryElement.textContent).toContain("10 renders per checkpoint");
    expect(primaryElement.textContent).toContain("Requested audio duration per checkpoint: unknown");
    expect(inputValue(group(peerElement, 2).getByRole("textbox", { name: "Lyrics" }))).toBe("a verse");
    fireEvent.change(group(peerElement, 2).getByRole("textbox", { name: "Style text" }), { target: { value: "bright piano" } });
    expect(current().cases.map((row) => row.id)).toEqual([firstId, secondId]);
    expect(inputValue(group(primaryElement, 2).getByRole("textbox", { name: "Style text" }))).toBe("bright piano");

    fireEvent.click(peer.getByRole("button", { name: "Remove case 1" }));
    expect(current().cases.map((row) => row.id)).toEqual([secondId]);
    expect(primaryElement.textContent).toContain("6 renders per checkpoint");
    fireEvent.click(primary.getByRole("button", { name: "Add case" }));
    expect(current().cases[1].id).not.toBe(firstId);
    expect(current().cases[1].id).not.toBe(secondId);
    expect(current().cases[1].seeds).toEqual([]);
  });

  it("keeps invalid structured drafts visible and blocks graph field validation", () => {
    const initial = {
      version: 1, suite_id: "drafts", adapter_strengths: [1],
      cases: [{ id: "one", style_prompt: "one", seeds: [1] }, { id: "two", style_prompt: "two", seeds: [2] }],
    };
    render(<Harness initial={initial} />);
    const primaryElement = screen.getByTestId("primary");
    const peerElement = screen.getByTestId("peer");
    const primary = within(primaryElement);
    const seeds = group(primaryElement, 1).getByRole("textbox", { name: "Seeds" });
    fireEvent.change(seeds, { target: { value: "1, true, 3" } });
    expect(inputValue(seeds)).toBe("1, true, 3");
    expect(current().cases[0].seeds).toBe("1, true, 3");
    expect(nodeFieldIssues([field], { prompt_suite: current() })).toHaveLength(1);
    fireEvent.change(group(peerElement, 2).getByRole("textbox", { name: "Lyrics" }), { target: { value: "other edit" } });
    expect(inputValue(group(peerElement, 1).getByRole("textbox", { name: "Seeds" }))).toBe("1, true, 3");
    expect(current().cases[0].seeds).toBe("1, true, 3");
    fireEvent.change(seeds, { target: { value: "1, 3" } });
    expect(current().cases[0].seeds).toEqual([1, 3]);

    const duration = group(primaryElement, 1).getByRole("textbox", { name: "Duration (seconds)" });
    fireEvent.change(duration, { target: { value: "-3" } });
    expect(screen.getByTestId("issue").textContent).toMatch(/duration/i);
    fireEvent.change(duration, { target: { value: "1." } });
    expect(current().cases[0].duration_seconds).toBe("1.");
    expect(inputValue(group(peerElement, 1).getByRole("textbox", { name: "Duration (seconds)" }))).toBe("1.");
    fireEvent.change(duration, { target: { value: "" } });
    expect(current().cases[0].duration_seconds).toBeNull();
    const steps = group(primaryElement, 1).getByRole("textbox", { name: "Steps" });
    fireEvent.change(steps, { target: { value: "2.5" } });
    expect(screen.getByTestId("issue").textContent).toMatch(/steps/i);
    fireEvent.change(steps, { target: { value: "8" } });
    const cfg = group(primaryElement, 1).getByRole("textbox", { name: "CFG strength" });
    fireEvent.change(cfg, { target: { value: "false" } });
    expect(current().cases[0].cfg_strength).toBe("false");
    expect(screen.getByTestId("issue").textContent).toMatch(/CFG/i);
    fireEvent.change(cfg, { target: { value: "1.5" } });
    fireEvent.change(primary.getByRole("textbox", { name: "Adapter strengths" }), { target: { value: "1, 1" } });
    expect(screen.getByTestId("issue").textContent).toMatch(/duplicate/i);
    fireEvent.change(primary.getByRole("textbox", { name: "Adapter strengths" }), { target: { value: "0.5, 1" } });
    fireEvent.change(group(primaryElement, 2).getByRole("textbox", { name: "Case ID" }), { target: { value: "one" } });
    expect(screen.getByTestId("issue").textContent).toMatch(/duplicate/i);
    expect(current().cases).toHaveLength(2);
    fireEvent.change(group(primaryElement, 2).getByRole("textbox", { name: "Case ID" }), { target: { value: "two" } });
    expect(screen.getByTestId("issue").textContent).toBe("");
  });

  it("rejects future, duplicate, boolean and other invalid JSON imports without overwriting good data", () => {
    const initial = { version: 1, suite_id: "kept", cases: [{ id: "original", style_prompt: "saved", seeds: [7] }], adapter_strengths: [1] };
    const onUpdate = vi.fn();
    render(<Harness initial={initial} onUpdate={onUpdate} />);
    const primary = within(screen.getByTestId("primary"));
    fireEvent.click(primary.getByText("JSON import / export"));
    const json = primary.getByRole("textbox", { name: "Suite JSON" });
    const simple = { version: 1, suite_id: "other", cases: [{ id: "x", style_prompt: "text", seeds: [4] }] };
    const simpleJson = JSON.stringify(simple);
    const attempts: Array<[string, RegExp]> = [
      [JSON.stringify({ ...simple, version: 2 }), /version/i],
      [JSON.stringify({ ...simple, cases: [simple.cases[0], { ...simple.cases[0] }] }), /duplicate/i],
      [JSON.stringify({ ...simple, cases: [{ ...simple.cases[0], seeds: [true] }] }), /seed/i],
      [JSON.stringify({ ...simple, cases: [{ ...simple.cases[0], seeds: ["4"] }] }), /seed/i],
      [JSON.stringify({ ...simple, extra: true }), /unsupported/i],
      ['{"version":1,"version":1,"suite_id":"bad","cases":[{"id":"x","style_prompt":"x","seeds":[1]}]}', /duplicate JSON key/i],
      [simpleJson.replace("[4]", "[4.0]"), /integer JSON tokens/i],
      [simpleJson.replace("[4]", "[9007199254740993]"), /range/i],
    ];
    for (const [raw, expected] of attempts) {
      fireEvent.change(json, { target: { value: raw } });
      fireEvent.click(primary.getByRole("button", { name: "Import JSON" }));
      expect(primary.getByRole("alert").className).toContain("prompt-suite-error");
      expect(primary.getByRole("alert").textContent).toMatch(expected);
      expect(inputValue(json)).toBe(raw);
      expect(current()).toEqual(initial);
    }
    expect(onUpdate).not.toHaveBeenCalled();
    expect(screen.getByTestId("issue").textContent).toBe("");
  });

  it("imports and exports the normalized version 1 schema", () => {
    render(<Harness />);
    const primary = within(screen.getByTestId("primary"));
    fireEvent.click(primary.getByText("JSON import / export"));
    const json = primary.getByRole("textbox", { name: "Suite JSON" });
    const incoming = {
      version: 1, suite_id: "review", adapter_strengths: [1, 0.5],
      cases: [
        { id: "z", style_prompt: "night", reference_audio: "  /ref.wav  ", seeds: [9, 2], duration_seconds: 6, steps: 8, cfg_strength: 1.25 },
        { id: "a", lyrics: "verse", seeds: [3] },
      ],
    };
    const expected = {
      version: 1, suite_id: "review",
      cases: [
        { id: "a", style_prompt: "", lyrics: "verse", reference_audio: null, seeds: [3], duration_seconds: null, steps: null, cfg_strength: null },
        { id: "z", style_prompt: "night", lyrics: "", reference_audio: "/ref.wav", seeds: [2, 9], duration_seconds: 6, steps: 8, cfg_strength: 1.25 },
      ],
      adapter_strengths: [0.5, 1],
    };
    fireEvent.change(json, { target: { value: JSON.stringify(incoming) } });
    fireEvent.click(primary.getByRole("button", { name: "Import JSON" }));
    expect(current()).toEqual(expected);
    expect(screen.getByTestId("issue").textContent).toBe("");
    fireEvent.click(primary.getByRole("button", { name: "Export JSON" }));
    expect(JSON.parse(inputValue(json))).toEqual(expected);
    expect(screen.getByTestId("primary").textContent).toContain("6 renders per checkpoint");
    expect(screen.getByTestId("primary").textContent).toContain("Requested audio duration per checkpoint: unknown");
  });

  it("renders every case without changing a loaded suite", () => {
    const cases = Array.from({ length: 35 }, (_, index) => ({ id: `p-${String(index).padStart(2, "0")}`, style_prompt: `style ${index}`, seeds: [index, index + 100] }));
    const onChange = vi.fn();
    render(<NodeFieldEditor field={field} value={{ version: 1, suite_id: "large", cases }} onChange={onChange} />);
    expect(screen.getAllByRole("group", { name: /^Prompt case / })).toHaveLength(35);
    expect(document.body.textContent).toContain("70 renders per checkpoint");
    expect(onChange).not.toHaveBeenCalled();
  });
});

const noopStatus: PushStatus = () => {};

function TabsHarness() {
  const tabs = useStudioTabs(noopStatus);
  const open = tabs.openGraphInNewTab;
  useEffect(() => {
    open({
      version: GRAPH_VERSION, name: "Suite workflow", edges: [], nodes: [{
        id: "suite-node", type: "prompt_suite", position: { x: 0, y: 0 },
        params: { prompt_suite: { version: 1, suite_id: "saved", cases: [{ id: "kept", style_prompt: "warm", seeds: [4] }], adapter_strengths: [1] } },
      }],
    }, "Opened");
  }, [open]);
  const node = tabs.graph.nodes.find((entry) => entry.id === "suite-node");
  return (
    <>
      {node ? <NodeFieldEditor field={field} value={node.params.prompt_suite} onChange={(next) => tabs.updateGraph((graph) => ({
        ...graph,
        nodes: graph.nodes.map((entry) => entry.id === "suite-node" ? { ...entry, params: { ...entry.params, prompt_suite: next } } : entry),
      }))} /> : null}
      <button type="button" disabled={!tabs.canUndo} onClick={tabs.undo}>Undo</button>
      <button type="button" disabled={!tabs.canRedo} onClick={tabs.redo}>Redo</button>
      <output data-testid="graph">{JSON.stringify(tabs.graph)}</output>
    </>
  );
}

function tabSuite(): SuiteState {
  const graph = JSON.parse(screen.getByTestId("graph").textContent || "{}") as GraphSpec;
  return graph.nodes.find((node) => node.id === "suite-node")?.params.prompt_suite as SuiteState;
}

describe("PromptSuite graph values", () => {
  it("travels through graph JSON and the existing undo/redo history", () => {
    render(<TabsHarness />);
    const seeds = within(screen.getByRole("group", { name: "Prompt case 1" })).getByRole("textbox", { name: "Seeds" });
    fireEvent.change(seeds, { target: { value: "4, 9" } });
    expect(tabSuite().cases[0].seeds).toEqual([4, 9]);
    const persisted = JSON.parse(screen.getByTestId("graph").textContent || "{}") as GraphSpec;
    const persistedSuite = persisted.nodes[0].params.prompt_suite as SuiteState;
    expect(persistedSuite.cases[0].id).toBe("kept");
    expect(persistedSuite.cases[0].seeds).toEqual([4, 9]);
    fireEvent.change(seeds, { target: { value: "4, true" } });
    expect(nodeFieldIssues([field], { prompt_suite: tabSuite() })).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    expect(tabSuite().cases[0].seeds).toEqual([4, 9]);
    fireEvent.click(screen.getByRole("button", { name: "Undo" }));
    expect(tabSuite().cases[0].seeds).toEqual([4]);
    fireEvent.click(screen.getByRole("button", { name: "Redo" }));
    expect(tabSuite().cases[0].seeds).toEqual([4, 9]);
    expect(tabSuite().cases[0].id).toBe("kept");
  });

  it("preserves existing scalar and score validation behavior", () => {
    const integer: FieldSpec = { key: "steps", label: "Steps", kind: "integer", default: 1, min: 1 };
    const score: FieldSpec = { key: "score", label: "Score", kind: "score", default: null };
    expect(fieldIssue(integer, 1.5)).toBe("Enter a whole number");
    expect(fieldIssue(integer, 0)).toBe("Minimum 1");
    expect(fieldIssue(score, { target: "melody.mid", format: "midi" })).toBeNull();
  });
});
