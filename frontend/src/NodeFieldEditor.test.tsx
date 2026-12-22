import { useState } from "react";
import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { NodeFieldEditor } from "./NodeFieldEditor";
import type { FieldSpec } from "./studio-types";

vi.mock("./score/ScoreField", () => ({
  ScoreField: ({ field, value, params, variant, onChange }: {
    field: FieldSpec; value: unknown; params?: Record<string, unknown>; variant: string; onChange: (value: unknown) => void;
  }) => <button type="button" data-variant={variant} data-extra={String(params?.extra)} onClick={() => onChange(`score:${String(value)}`)}>{field.label}</button>,
}));
vi.mock("./PromptSuiteField", () => ({
  PromptSuiteField: ({ field, value, variant, onChange }: {
    field: FieldSpec; value: unknown; variant: string; onChange: (value: unknown) => void;
  }) => <button type="button" data-variant={variant} onClick={() => onChange(`suite:${String(value)}`)}>{field.label}</button>,
}));
vi.mock("./SongRegionsEditorField", () => ({
  SongRegionsEditorField: ({ field, value, variant, onChange }: {
    field: FieldSpec; value: unknown; variant: string; onChange: (value: unknown) => void;
  }) => <button type="button" data-variant={variant} onClick={() => onChange(`regions:${String(value)}`)}>{field.label}</button>,
}));

function ControlledEditor({ field, initialValue, onChange }: {
  field: FieldSpec;
  initialValue: unknown;
  onChange: (value: unknown) => void;
}) {
  const [value, setValue] = useState<unknown>(initialValue);
  return (
    <NodeFieldEditor field={field} value={value} onChange={(next) => {
      setValue(next);
      onChange(next);
    }} />
  );
}

function linkedDescriptions(control: HTMLElement) {
  const describedBy = control.getAttribute("aria-describedby");
  expect(describedBy).toBeTruthy();
  const ids = (describedBy ?? "").trim().split(/\s+/).filter(Boolean);
  expect(ids.length).toBeGreaterThan(0);
  expect(new Set(ids).size).toBe(ids.length);
  return ids.map((id) => {
    const matches = Array.from(document.querySelectorAll("[id]")).filter((element) => element.id === id);
    expect(matches).toHaveLength(1);
    return { id, text: matches[0]?.textContent ?? null };
  });
}

type EditableCase = {
  field: FieldSpec;
  find: () => HTMLInputElement | HTMLTextAreaElement;
  replacement: string;
  expected: string | number;
};

const editableCases: EditableCase[] = [
  {
    field: { key: "title", label: "Title", kind: "string", default: "Original", required: true, help: "Title help" },
    find: () => screen.getByRole("textbox", { name: /^Title/ }) as HTMLInputElement,
    replacement: "Edited",
    expected: "Edited",
  },
  {
    field: { key: "gain", label: "Gain", kind: "number", default: 2.5, min: 0, step: 0.5, required: true, help: "Gain help" },
    find: () => screen.getByRole("spinbutton", { name: /^Gain/ }) as HTMLInputElement,
    replacement: "0",
    expected: 0,
  },
  {
    field: { key: "steps", label: "Steps", kind: "integer", default: 6, min: 0, step: 1, required: true, help: "Steps help" },
    find: () => screen.getByRole("spinbutton", { name: /^Steps/ }) as HTMLInputElement,
    replacement: "0",
    expected: 0,
  },
  {
    field: { key: "notes", label: "Notes", kind: "multiline", default: "Original notes", required: true, help: "Notes help" },
    find: () => screen.getByRole("textbox", { name: /^Notes/ }) as HTMLTextAreaElement,
    replacement: "First line\nSecond line",
    expected: "First line\nSecond line",
  },
  {
    field: { key: "asset", label: "Asset path", kind: "path", default: "/data/original.wav", required: true, help: "Path help" },
    find: () => screen.getByLabelText(/^Asset path/) as HTMLInputElement,
    replacement: "/data/edited.wav",
    expected: "/data/edited.wav",
  },
];

describe("NodeFieldEditor", () => {
  for (const scenario of editableCases) {
    it.each([[undefined], [null]])(
      `keeps cleared ${scenario.field.kind} values empty with nonempty defaults (initial %s)`,
      (initialValue) => {
        const onChange = vi.fn();
        render(<ControlledEditor field={scenario.field} initialValue={initialValue} onChange={onChange} />);
        const control = scenario.find();
        expect(control.value).toBe(String(scenario.field.default));
        expect(control.getAttribute("aria-invalid")).toBe("false");
        const initialDescriptions = linkedDescriptions(control);
        expect(initialDescriptions.map(({ text }) => text)).toEqual([scenario.field.help]);

        fireEvent.change(control, { target: { value: "" } });
        expect(onChange).toHaveBeenLastCalledWith("");
        expect(control.value).toBe("");
        expect(control.getAttribute("aria-invalid")).toBe("true");
        const invalidDescriptions = linkedDescriptions(control);
        expect(invalidDescriptions).toHaveLength(2);
        expect(invalidDescriptions.map(({ text }) => text)).toContain(scenario.field.help);
        expect(invalidDescriptions.map(({ text }) => text)).toContain("Required");
        expect(invalidDescriptions.find(({ text }) => text === scenario.field.help)?.id).toBe(initialDescriptions[0]?.id);
        const errorId = invalidDescriptions.find(({ text }) => text === "Required")?.id;
        expect(errorId).toBeTruthy();

        fireEvent.change(control, { target: { value: scenario.replacement } });
        expect(onChange).toHaveBeenLastCalledWith(scenario.expected);
        expect(control.value).toBe(scenario.replacement);
        expect(control.getAttribute("aria-invalid")).toBe("false");
        expect(linkedDescriptions(control)).toEqual(initialDescriptions);
        expect(document.getElementById(errorId ?? "")).toBeNull();

        fireEvent.change(control, { target: { value: "" } });
        expect(onChange).toHaveBeenLastCalledWith("");
        expect(control.value).toBe("");
        expect(control.getAttribute("aria-invalid")).toBe("true");
        expect(linkedDescriptions(control).find(({ text }) => text === "Required")?.id).toBe(errorId);
      },
    );
  }

  it.each(["number", "integer"] as const)("preserves an initial and edited zero for %s", (kind) => {
    const field: FieldSpec = { key: "amount", label: "Amount", kind, default: 8, min: 0, required: true };
    const onChange = vi.fn();
    render(<ControlledEditor field={field} initialValue={0} onChange={onChange} />);
    const control = screen.getByRole("spinbutton", { name: /^Amount/ }) as HTMLInputElement;
    expect(control.value).toBe("0");
    expect(control.getAttribute("aria-invalid")).toBe("false");
    expect(control.getAttribute("aria-describedby")).toBeNull();
    fireEvent.change(control, { target: { value: "3" } });
    expect(onChange).toHaveBeenLastCalledWith(3);
    fireEvent.change(control, { target: { value: "0" } });
    expect(onChange).toHaveBeenLastCalledWith(0);
    expect(control.value).toBe("0");
    expect(control.getAttribute("aria-invalid")).toBe("false");
  });

  it("renders empty when both the value and default are missing", () => {
    const field: FieldSpec = { key: "missing", label: "Missing", kind: "string", default: null };
    const onChange = vi.fn();
    render(<NodeFieldEditor field={field} value={undefined} onChange={onChange} />);
    const control = screen.getByRole("textbox", { name: "Missing" }) as HTMLInputElement;
    expect(control.value).toBe("");
    expect(control.getAttribute("aria-describedby")).toBeNull();
    expect(onChange).not.toHaveBeenCalled();
  });

  it("links an error by itself and removes the link after correction", () => {
    const field: FieldSpec = { key: "name", label: "Name", kind: "string", default: "Fallback", required: true };
    const onChange = vi.fn();
    render(<ControlledEditor field={field} initialValue="" onChange={onChange} />);
    const control = screen.getByRole("textbox", { name: /^Name/ }) as HTMLInputElement;
    expect(control.value).toBe("");
    expect(control.getAttribute("aria-invalid")).toBe("true");
    expect(linkedDescriptions(control).map(({ text }) => text)).toEqual(["Required"]);
    fireEvent.change(control, { target: { value: "Present" } });
    expect(onChange).toHaveBeenLastCalledWith("Present");
    expect(control.getAttribute("aria-invalid")).toBe("false");
    expect(control.getAttribute("aria-describedby")).toBeNull();
  });

  it("updates numeric validation without hiding help", () => {
    const field: FieldSpec = {
      key: "bounded", label: "Bounded", kind: "integer", default: 2, min: 1, max: 10,
      help: "Use a whole number from 1 to 10.",
    };
    const onChange = vi.fn();
    render(<ControlledEditor field={field} initialValue={2} onChange={onChange} />);
    const control = screen.getByRole("spinbutton", { name: /^Bounded/ }) as HTMLInputElement;
    const initialDescriptions = linkedDescriptions(control);

    fireEvent.change(control, { target: { value: "2.5" } });
    expect(onChange).toHaveBeenLastCalledWith(2.5);
    expect(control.getAttribute("aria-invalid")).toBe("true");
    const wholeNumberDescriptions = linkedDescriptions(control);
    expect(wholeNumberDescriptions).toHaveLength(2);
    expect(wholeNumberDescriptions.map(({ text }) => text)).toEqual(expect.arrayContaining([field.help, "Enter a whole number"]));
    const errorId = wholeNumberDescriptions.find(({ text }) => text === "Enter a whole number")?.id;
    expect(errorId).toBeTruthy();

    fireEvent.change(control, { target: { value: "11" } });
    expect(onChange).toHaveBeenLastCalledWith(11);
    const maximumDescriptions = linkedDescriptions(control);
    expect(maximumDescriptions.map(({ text }) => text)).toEqual(expect.arrayContaining([field.help, "Maximum 10"]));
    expect(maximumDescriptions.find(({ text }) => text === "Maximum 10")?.id).toBe(errorId);

    fireEvent.change(control, { target: { value: "0" } });
    const minimumDescriptions = linkedDescriptions(control);
    expect(minimumDescriptions.map(({ text }) => text)).toEqual(expect.arrayContaining([field.help, "Minimum 1"]));
    expect(minimumDescriptions.find(({ text }) => text === "Minimum 1")?.id).toBe(errorId);

    fireEvent.change(control, { target: { value: "5" } });
    expect(onChange).toHaveBeenLastCalledWith(5);
    expect(control.getAttribute("aria-invalid")).toBe("false");
    expect(linkedDescriptions(control)).toEqual(initialDescriptions);
  });

  it("preserves false with a true default and exposes the switch label", () => {
    const field: FieldSpec = { key: "enabled", label: "Enabled", kind: "boolean", default: true, required: true, help: "Enabled help" };
    const onChange = vi.fn();
    render(<ControlledEditor field={field} initialValue={false} onChange={onChange} />);
    const toggle = screen.getByRole("switch", { name: "Enabled" });
    expect(toggle.getAttribute("aria-checked")).toBe("false");
    expect(toggle.getAttribute("aria-invalid")).toBe("false");
    const descriptions = linkedDescriptions(toggle);
    expect(descriptions.map(({ text }) => text)).toEqual(["Enabled help"]);
    fireEvent.click(toggle);
    expect(onChange).toHaveBeenLastCalledWith(true);
    expect(toggle.getAttribute("aria-checked")).toBe("true");
    fireEvent.click(toggle);
    expect(onChange).toHaveBeenLastCalledWith(false);
    expect(toggle.getAttribute("aria-checked")).toBe("false");
    expect(toggle.getAttribute("aria-invalid")).toBe("false");
    expect(linkedDescriptions(toggle)).toEqual(descriptions);
  });

  it("links both help and validation to an invalid switch", () => {
    const field: FieldSpec = { key: "ready", label: "Ready", kind: "boolean", default: true, required: true, help: "Ready help" };
    const onChange = vi.fn();
    render(<ControlledEditor field={field} initialValue="" onChange={onChange} />);
    const toggle = screen.getByRole("switch", { name: "Ready" });
    expect(toggle.getAttribute("aria-checked")).toBe("false");
    expect(toggle.getAttribute("aria-invalid")).toBe("true");
    const descriptions = linkedDescriptions(toggle);
    expect(descriptions).toHaveLength(2);
    expect(descriptions.map(({ text }) => text)).toEqual(expect.arrayContaining(["Ready help", "Required"]));
    const help = descriptions.find(({ text }) => text === "Ready help");
    expect(help).toBeDefined();
    fireEvent.click(toggle);
    expect(onChange).toHaveBeenLastCalledWith(true);
    expect(toggle.getAttribute("aria-checked")).toBe("true");
    expect(toggle.getAttribute("aria-invalid")).toBe("false");
    expect(linkedDescriptions(toggle)).toEqual([help]);
    expect(screen.getByRole("switch", { name: "Ready" })).toBe(toggle);
  });

  it("links select help and errors and still selects options", () => {
    const field: FieldSpec = {
      key: "mode", label: "Mode", kind: "select", default: "Fast", options: ["Fast", "Slow"],
      required: true, help: "Mode help",
    };
    const onChange = vi.fn();
    render(<ControlledEditor field={field} initialValue="" onChange={onChange} />);
    const trigger = screen.getByRole("button", { name: "Mode" });
    expect(trigger.textContent).toContain("Select…");
    expect(trigger.getAttribute("aria-invalid")).toBe("true");
    const descriptions = linkedDescriptions(trigger);
    expect(descriptions).toHaveLength(2);
    expect(descriptions.map(({ text }) => text)).toEqual(expect.arrayContaining(["Mode help", "Required"]));
    const help = descriptions.find(({ text }) => text === "Mode help");
    expect(help).toBeDefined();

    vi.spyOn(trigger.parentElement!, "getBoundingClientRect").mockReturnValue(new DOMRect(30, 60, 120, 32));
    fireEvent.click(trigger);
    expect(screen.getByRole("listbox", { name: "Mode" })).toBeTruthy();
    fireEvent.click(screen.getByRole("option", { name: "Slow" }));
    expect(onChange).toHaveBeenLastCalledWith("Slow");
    expect(trigger.textContent).toContain("Slow");
    expect(trigger.getAttribute("aria-invalid")).toBe("false");
    expect(linkedDescriptions(trigger)).toEqual([help]);

    fireEvent.click(trigger);
    expect(screen.getByRole("option", { name: "Slow" }).getAttribute("aria-selected")).toBe("true");
    fireEvent.click(screen.getByRole("option", { name: "Fast" }));
    expect(onChange).toHaveBeenLastCalledWith("Fast");
    expect(trigger.textContent).toContain("Fast");
  });

  it.each([[undefined], [null]])("uses switch and select defaults for missing values (%s)", (missing) => {
    const switchField: FieldSpec = { key: "enabled", label: "Enabled", kind: "boolean", default: true };
    const selectField: FieldSpec = { key: "mode", label: "Mode", kind: "select", default: "Fast", options: ["Fast", "Slow"] };
    const onChange = vi.fn();
    render(<>
      <NodeFieldEditor field={switchField} value={missing} onChange={onChange} />
      <NodeFieldEditor field={selectField} value={missing} onChange={onChange} />
    </>);
    expect(screen.getByRole("switch", { name: "Enabled" }).getAttribute("aria-checked")).toBe("true");
    expect(screen.getByRole("button", { name: "Mode" }).textContent).toContain("Fast");
    expect(onChange).not.toHaveBeenCalled();
  });

  it("uses zero and false defaults when values are missing", () => {
    const numberField: FieldSpec = { key: "zero", label: "Zero default", kind: "number", default: 0, required: true };
    const booleanField: FieldSpec = { key: "false", label: "False default", kind: "boolean", default: false, required: true };
    const onChange = vi.fn();
    render(<>
      <NodeFieldEditor field={numberField} value={undefined} onChange={onChange} />
      <NodeFieldEditor field={booleanField} value={null} onChange={onChange} />
    </>);
    const number = screen.getByRole("spinbutton", { name: /^Zero default/ }) as HTMLInputElement;
    const toggle = screen.getByRole("switch", { name: "False default" });
    expect(number.value).toBe("0");
    expect(number.getAttribute("aria-invalid")).toBe("false");
    expect(toggle.getAttribute("aria-checked")).toBe("false");
    expect(toggle.getAttribute("aria-invalid")).toBe("false");
    expect(onChange).not.toHaveBeenCalled();
  });

  it("keeps description IDs unique and stable for repeated field keys", () => {
    const field: FieldSpec = { key: "repeated", label: "Repeated", kind: "string", default: "Fallback", required: true, help: "Repeated help" };
    const onChange = vi.fn();
    const editors = (first: string, second: string) => <>
      <NodeFieldEditor field={field} value={first} onChange={onChange} />
      <NodeFieldEditor field={field} value={second} onChange={onChange} />
    </>;
    const { container, rerender } = render(editors("", ""));
    const controls = screen.getAllByRole("textbox");
    expect(controls).toHaveLength(2);
    const first = controls[0]!;
    const second = controls[1]!;
    const firstDescriptions = linkedDescriptions(first);
    const secondDescriptions = linkedDescriptions(second);
    expect(firstDescriptions).toHaveLength(2);
    expect(secondDescriptions).toHaveLength(2);
    expect(firstDescriptions.map(({ text }) => text)).toEqual(expect.arrayContaining(["Repeated help", "Required"]));
    expect(secondDescriptions.map(({ text }) => text)).toEqual(expect.arrayContaining(["Repeated help", "Required"]));
    expect(new Set([...firstDescriptions, ...secondDescriptions].map(({ id }) => id)).size).toBe(4);
    const ids = Array.from(container.querySelectorAll("[id]"), (element) => element.id);
    expect(new Set(ids).size).toBe(ids.length);

    rerender(editors("Valid", ""));
    expect(first.getAttribute("aria-invalid")).toBe("false");
    expect(linkedDescriptions(first)).toEqual(firstDescriptions.filter(({ text }) => text === "Repeated help"));
    expect(linkedDescriptions(second)).toEqual(secondDescriptions);
    rerender(editors("", ""));
    expect(linkedDescriptions(first)).toEqual(firstDescriptions);
    expect(linkedDescriptions(second)).toEqual(secondDescriptions);
  });

  it("preserves delegated values, variants, parameters, and callbacks", () => {
    const scoreField: FieldSpec = { key: "score", label: "Score", kind: "score", default: "score-default" };
    const suiteField: FieldSpec = { key: "suite", label: "Suite", kind: "prompt_suite", default: "suite-default" };
    const regionsField: FieldSpec = { key: "regions", label: "Regions", kind: "song_regions", default: "regions-default" };
    const onScore = vi.fn();
    const onSuite = vi.fn();
    const onRegions = vi.fn();
    render(<>
      <NodeFieldEditor field={scoreField} value={undefined} params={{ extra: "present" }} onChange={onScore} />
      <NodeFieldEditor field={suiteField} value="suite-value" onChange={onSuite} />
      <NodeFieldEditor field={regionsField} value={null} onChange={onRegions} />
    </>);
    const score = screen.getByRole("button", { name: "Score" });
    const suite = screen.getByRole("button", { name: "Suite" });
    const regions = screen.getByRole("button", { name: "Regions" });
    expect(score.getAttribute("data-extra")).toBe("present");
    for (const control of [score, suite, regions]) expect(control.getAttribute("data-variant")).toBe("inspector");
    fireEvent.click(score);
    fireEvent.click(suite);
    fireEvent.click(regions);
    expect(onScore).toHaveBeenCalledWith("score:undefined");
    expect(onSuite).toHaveBeenCalledWith("suite:suite-value");
    expect(onRegions).toHaveBeenCalledWith("regions:null");
  });

  it("replaces heavy editors with compact summaries and inspector actions in canvas mode", () => {
    const scoreField: FieldSpec = { key: "score", label: "Score", kind: "score", default: null };
    const suiteField: FieldSpec = { key: "suite", label: "Suite", kind: "prompt_suite", default: null };
    const regionsField: FieldSpec = { key: "regions", label: "Regions", kind: "song_regions", default: null };
    const open = vi.fn();
    const onChange = vi.fn();
    render(<>
      <NodeFieldEditor field={scoreField} value="" variant="canvas" onOpenInspector={open} onChange={onChange} />
      <NodeFieldEditor field={suiteField} value={{ cases: [{}], adapter_strengths: [1, 0.5] }} variant="canvas" onOpenInspector={open} onChange={onChange} />
      <NodeFieldEditor field={regionsField} value={{ regions: [{}, {}] }} variant="canvas" onOpenInspector={open} onChange={onChange} />
    </>);

    expect(screen.queryByRole("button", { name: "Score" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Suite" })).toBeNull();
    expect(screen.queryByRole("button", { name: "Regions" })).toBeNull();
    expect(screen.getByText("No score configured")).toBeTruthy();
    expect(screen.getByText("1 prompt case · 2 strengths")).toBeTruthy();
    expect(screen.getByText("2 regions")).toBeTruthy();
    fireEvent.click(screen.getAllByRole("button", { name: "Edit in Inspector" })[0]);
    expect(open).toHaveBeenCalledOnce();
    expect(onChange).not.toHaveBeenCalled();
  });
});

it("provides Browse for the batch input folder", async () => {
  render(<NodeFieldEditor field={{ key: "input_dir", label: "Input folder", kind: "path", default: "" }}
    value="" onChange={vi.fn()} />);
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(JSON.stringify({
    root: "/", directory: "/clips", entries: [{ path: "/clips/a.wav", name: "a.wav", is_dir: false }],
  }))));
  try {
    fireEvent.click(screen.getByText("Browse"));
    expect(await screen.findByText("Use folder")).toBeTruthy();
    expect(screen.getByRole("option")).toHaveProperty("disabled", true);
  } finally {
    vi.unstubAllGlobals();
  }
});
