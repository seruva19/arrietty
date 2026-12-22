import { useState } from "react";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { NodeInspector } from "../NodeInspector";
import { NodeFieldEditor } from "../NodeFieldEditor";
import type { CatalogNodeType, FieldSpec } from "../studio-types";
import { parseScore, serializeScore } from "./score-model";

vi.mock("./score-requests", async (importOriginal) => {
  const original = await importOriginal<typeof import("./score-requests")>();
  return { ...original, saveExport: vi.fn() };
});

const field: FieldSpec = { key: "score", label: "Score", kind: "score", default: "", score: { target: "midi", format: "midi" } };
const scoreNodeType: CatalogNodeType = { type: "score_node", title: "Score node", category: "core", fields: [field] };
const imported = serializeScore(parseScore({
  title: "Imported song",
  tracks: [{ name: "Piano", notes: [{ pitch: 67, start: 0, duration: 960 }] }],
}));

// A synthetic controlled peer shares the inspector's graph value; callbacks change on rerender.
function ControlledFields() {
  const [value, setValue] = useState("");
  const [revision, setRevision] = useState(0);
  return <>
    <button type="button" onClick={() => setRevision((current) => current + 1)}>Rerender {revision}</button>
    <button type="button" onClick={() => setValue(imported)}>Load saved value</button>
    <output data-testid="graph-value">{value}</output>
    <div data-testid="primary-field"><NodeInspector node={{ id: "score-node", type: scoreNodeType.type, params: { score: value }, position: { x: 0, y: 0 } }} nodeType={scoreNodeType} onParamChange={(_id, _field, next) => setValue(String(next))} /></div>
    <div data-testid="peer-field"><NodeFieldEditor field={field} value={value} params={{ score: value }} onChange={(next) => setValue(String(next))} /></div>
  </>;
}

function graphNotes() {
  const value = screen.getByTestId("graph-value").textContent || "";
  return value ? parseScore(value).tracks.flatMap((track) => track.notes) : [];
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("controlled score fields", () => {
  it("preserves newer notes when an import finishes after a local edit", async () => {
    let finish!: (response: Response) => void;
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>((resolve) => { finish = resolve; })));
    render(<ControlledFields />);
    fireEvent.click(within(screen.getByTestId("primary-field")).getByRole("button", { name: "Open editor" }));
    const dialog = screen.getByRole("dialog");
    const input = dialog.querySelector("input[type='file']") as HTMLInputElement;
    const file = new File([], "delayed.mid");
    Object.defineProperty(file, "arrayBuffer", { value: async () => new ArrayBuffer(0) });
    await act(async () => fireEvent.change(input, { target: { files: [file] } }));
    fireEvent.keyDown(within(dialog).getByRole("application"), { key: "n" });
    await act(async () => finish(new Response(JSON.stringify({ score: imported, warnings: [] }))));
    expect(graphNotes()).toMatchObject([{ pitch: 60 }]);
    expect(within(dialog).getByText(/Import skipped because the score changed/)).toBeTruthy();
  });

  it("does not mark a newer draft ready when validation completes late", async () => {
    let finish!: (response: Response) => void;
    vi.stubGlobal("fetch", vi.fn(() => new Promise<Response>((resolve) => { finish = resolve; })));
    render(<ControlledFields />);
    const primary = within(screen.getByTestId("primary-field"));
    fireEvent.click(screen.getByRole("button", { name: "Load saved value" }));
    fireEvent.click(primary.getByRole("button", { name: "Check for MIDI" }));
    fireEvent.keyDown(primary.getByRole("application"), { key: "n" });
    expect(graphNotes()).toHaveLength(2);
    await act(async () => finish(new Response(JSON.stringify({ ok: true, checks: [] }))));
    expect(primary.queryByText("Ready for MIDI")).toBeNull();
    expect(primary.getByRole("button", { name: "Check for MIDI" })).not.toHaveProperty("disabled", true);
  });

  it("does not echo a stale score when external value and callback change together", () => {
    const onChange = vi.fn();
    const { rerender } = render(<NodeFieldEditor field={field} value="" params={{ score: "" }} onChange={(next) => onChange(next)} />);
    rerender(<NodeFieldEditor field={field} value={imported} params={{ score: imported }} onChange={(next) => onChange(next)} />);
    expect(onChange).not.toHaveBeenCalled();
    expect(screen.getByRole("button", { name: /G4, bar 1 beat 1/ })).toBeTruthy();
  });

  it("keeps imported notes through parent rerenders, close/reopen, export and undo", async () => {
    const fetchMock = vi.fn(async (url: string, _init?: RequestInit) => {
      if (url === "/api/scores/import") return { ok: true, status: 200, json: async () => ({ score: imported, warnings: [], format: "midi" }), text: async (): Promise<string> => "" };
      if (url === "/api/scores/export") return { ok: true, status: 200, json: async () => ({ filename: "score.mid", media_type: "audio/midi", encoding: "base64", content: "" }), text: async (): Promise<string> => "" };
      throw new Error(`Unexpected request: ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<ControlledFields />);
    fireEvent.click(within(screen.getByTestId("primary-field")).getByRole("button", { name: "Open editor" }));
    let dialog = screen.getByRole("dialog");
    const input = dialog.querySelector("input[type='file']") as HTMLInputElement;
    const file = new File([new Uint8Array([77, 84, 104, 100])], "song.mid", { type: "audio/midi" });
    Object.defineProperty(file, "arrayBuffer", { value: async () => new Uint8Array([77, 84, 104, 100]).buffer });
    await act(async () => { fireEvent.change(input, { target: { files: [file] } }); });
    await waitFor(() => expect(graphNotes()).toMatchObject([{ pitch: 67, duration: 960 }]));
    expect(within(dialog).getByRole("button", { name: /G4, bar 1 beat 1/ })).toBeTruthy();
    expect(within(screen.getByTestId("peer-field")).getByRole("button", { name: /G4, bar 1 beat 1/ })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: /Rerender/ }));
    fireEvent.click(within(dialog).getByRole("button", { name: "Close the score editor" }));
    fireEvent.click(within(screen.getByTestId("primary-field")).getByRole("button", { name: "Open editor" }));
    dialog = screen.getByRole("dialog");
    expect(within(dialog).getByRole("button", { name: /G4, bar 1 beat 1/ })).toBeTruthy();
    await act(async () => { fireEvent.change(within(dialog).getByLabelText("Export"), { target: { value: "midi" } }); });
    const exportCall = fetchMock.mock.calls.find(([url]) => url === "/api/scores/export");
    expect(exportCall).toBeDefined();
    const exported = JSON.parse(String(exportCall![1]!.body));
    expect(parseScore(exported.score).tracks[0].notes).toMatchObject([{ pitch: 67, duration: 960 }]);
    expect(exported.format).toBe("midi");

    fireEvent.click(within(dialog).getByRole("button", { name: "Undo" }));
    expect(graphNotes()).toHaveLength(0);
    fireEvent.click(within(dialog).getByRole("button", { name: "Redo" }));
    expect(graphNotes()).toMatchObject([{ pitch: 67, duration: 960 }]);
  });

  it("keeps drawn notes and accepts an external saved value across both fields", async () => {
    render(<ControlledFields />);
    fireEvent.click(within(screen.getByTestId("primary-field")).getByRole("button", { name: "Open editor" }));
    const dialog = screen.getByRole("dialog");
    fireEvent.keyDown(within(dialog).getByRole("application"), { key: "n" });
    await waitFor(() => expect(graphNotes()).toMatchObject([{ pitch: 60 }]));
    expect(within(screen.getByTestId("peer-field")).getByRole("button", { name: /C4, bar 1 beat 1/ })).toBeTruthy();
    fireEvent.click(within(dialog).getByRole("button", { name: "Close the score editor" }));
    fireEvent.click(screen.getByRole("button", { name: "Load saved value" }));
    await waitFor(() => expect(graphNotes()).toMatchObject([{ pitch: 67, duration: 960 }]));
    expect(within(screen.getByTestId("peer-field")).getByRole("button", { name: /G4, bar 1 beat 1/ })).toBeTruthy();
    expect(within(screen.getByTestId("primary-field")).getByRole("button", { name: /G4, bar 1 beat 1/ })).toBeTruthy();
  });
});
