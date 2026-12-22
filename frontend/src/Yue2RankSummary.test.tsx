import { useState } from "react";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { NodeInspector } from "./NodeInspector";
import type { CatalogNodeType, FieldSpec, GraphNode } from "./studio-types";

const trainingFields: FieldSpec[] = [
  { key: "objective", label: "Training Mode", kind: "select", section: "Training", default: "acoustic", options: ["semantic", "acoustic", "joint", "paired"] },
  { key: "ar_rank", label: "AR Rank", kind: "integer", section: "AR Planning", default: 8, min: 1 },
  { key: "ar_alpha", label: "AR Alpha", kind: "integer", section: "AR Planning", default: 8, min: 1 },
  { key: "nar_rank", label: "NAR Rank", kind: "integer", section: "NAR Timbre", default: 32, min: 1 },
  { key: "nar_alpha", label: "NAR Alpha", kind: "integer", section: "NAR Timbre", default: 48, min: 1 },
  { key: "cot", label: "Chain of Thought", kind: "select", section: "Training", default: "off", options: ["off", "melody", "full"] },
  { key: "gradient_checkpointing", label: "Gradient Checkpointing", kind: "boolean", section: "Memory", default: true },
];

function typeFor(fields: FieldSpec[], type = "yue2_training"): CatalogNodeType {
  return { type, title: type === "yue2_training" ? "YuE2 Training Objective" : "YuE2 Sampling", category: "training", fields };
}

function nodeFor(params: Record<string, unknown>, type = "yue2_training"): GraphNode {
  return { id: "recipe", type, params, position: { x: 0, y: 0 } };
}

function inspectorFor(params: Record<string, unknown>, fields: FieldSpec[], type = "yue2_training") {
  return <NodeInspector node={nodeFor(params, type)} nodeType={typeFor(fields, type)} onParamChange={() => {}} />;
}

function EditableNode({ onChange }: { onChange: (nodeId: string, field: FieldSpec, value: unknown) => void }) {
  const [params, setParams] = useState<Record<string, unknown>>({ objective: "paired", ar_rank: 3, nar_rank: 5 });
  return <NodeInspector node={nodeFor(params)} nodeType={typeFor(trainingFields)} onParamChange={(nodeId, field, value) => {
    onChange(nodeId, field, value);
    setParams((previous) => ({ ...previous, [field.key]: value }));
  }} />;
}

function chooseMode(mode: string) {
  const field = document.querySelector<HTMLElement>('.node-inspector [data-field-key="objective"]');
  expect(field).toBeTruthy();
  const control = field!.matches('select, button, [role="combobox"]')
    ? field!
    : within(field!).queryByRole("combobox") || within(field!).getByRole("button");
  control.focus();
  expect(document.activeElement).toBe(control);
  if (control instanceof HTMLSelectElement) {
    fireEvent.change(control, { target: { value: mode } });
  } else {
    fireEvent.click(control);
    fireEvent.click(screen.getByText(mode, { exact: true }));
  }
}

describe("YuE2 effective rank UI", () => {
  it("shows the paired 3/5 example, groups controls and updates after edits and mode changes", () => {
    const onChange = vi.fn();
    const { container } = render(<EditableNode onChange={onChange} />);
    const summary = screen.getByRole("status");
    expect(summary.textContent).toContain("Paired: AR rank 3 · NAR rank 5");
    expect(summary.textContent).toContain("generic LoRA Adapter rank is not used");
    expect(Array.from(container.querySelectorAll("fieldset.inspector-section"), (group) => group.querySelector(".inspector-section-toggle > span")?.textContent)).toEqual([
      "Training", "AR Planning", "NAR Timbre", "Memory",
    ]);
    const arRank = within(screen.getByRole("group", { name: /^AR Planning/ })).getByRole("spinbutton", { name: "AR Rank" });
    arRank.focus();
    expect(document.activeElement).toBe(arRank);
    fireEvent.change(arRank, { target: { value: "7" } });
    expect(onChange).toHaveBeenCalledWith("recipe", trainingFields[1], 7);
    expect(summary.textContent).toContain("AR rank 7 · NAR rank 5");
    const narRank = within(screen.getByRole("group", { name: /^NAR Timbre/ })).getByRole("spinbutton", { name: "NAR Rank" });
    fireEvent.change(narRank, { target: { value: "9" } });
    expect(onChange).toHaveBeenCalledWith("recipe", trainingFields[3], 9);
    expect(summary.textContent).toContain("AR rank 7 · NAR rank 9");
    for (const [mode, label] of [["semantic", "Semantic (AR)"], ["acoustic", "Acoustic (NAR)"], ["joint", "Joint (shared adapter)"]] as const) {
      chooseMode(mode);
      expect(onChange).toHaveBeenCalledWith("recipe", trainingFields[0], mode);
      expect(summary.textContent).toContain(label);
      expect(summary.textContent).toContain("LoRA Adapter rank/alpha and generic targets apply");
      expect(summary.textContent).toContain("AR/NAR rank/alpha/target fields affect paired stages only");
      expect(summary.textContent).not.toContain("AR rank 7");
    }
    chooseMode("paired");
    expect(summary.textContent).toContain("AR rank 7 · NAR rank 9");
  });

  it("resolves objective and ranks from field defaults, including advanced fields, without inventing values", () => {
    const mode = { ...trainingFields[0], default: "semantic" };
    const ar = { ...trainingFields[1], default: 13 };
    const nar = { ...trainingFields[3], default: 29, section: "Advanced" };
    const fields = [mode, ar, nar];
    const { rerender } = render(inspectorFor({}, fields));
    const summary = screen.getByRole("status");
    expect(screen.getByRole("group", { name: /^Advanced/ })).toBeTruthy();
    expect(summary.textContent).toContain("Semantic (AR)");
    rerender(inspectorFor({ objective: "paired" }, fields));
    expect(summary.textContent).toContain("AR rank 13 · NAR rank 29");
    rerender(inspectorFor({ objective: "paired", ar_rank: 3 }, fields));
    expect(summary.textContent).toContain("AR rank 3 · NAR rank 29");
    rerender(inspectorFor({ objective: "paired", ar_rank: "" }, fields));
    expect(summary.textContent).toContain("AR rank invalid · NAR rank 29");
    rerender(inspectorFor({ objective: "paired" }, [mode]));
    expect(summary.textContent).toContain("AR rank unavailable · NAR rank unavailable");
  });

  it("omits the rank summary for other nodes while retaining inspector sections", () => {
    render(inspectorFor({ objective: "acoustic" }, trainingFields, "yue2_sampling"));
    expect(screen.queryByRole("status")).toBeNull();
    expect(screen.getByRole("group", { name: /^Training/ })).toBeTruthy();
  });
});
