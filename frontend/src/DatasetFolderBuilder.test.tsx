// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { NodeInspector } from "./NodeInspector";
import type { CatalogNodeType, FieldSpec, GraphNode } from "./studio-types";

const fields: FieldSpec[] = [
  { key: "manifest_csv", label: "Manifest CSV", kind: "path", default: "/project/default.csv", section: "Source" },
  { key: "dataset_json", label: "Dataset JSON", kind: "path", default: "", section: "Source" },
  { key: "audio_dir", label: "Audio Dir Override", kind: "path", default: "", section: "Source" },
  { key: "yue_jsonl", label: "YuE JSONL", kind: "path", default: "", section: "Source" },
];
const nodeType: CatalogNodeType = { type: "dataset_source", title: "Dataset Source", category: "data", fields };
const node = (id = "source-1", params: Record<string, unknown> = {}): GraphNode => ({
  id, type: "dataset_source", params, position: { x: 0, y: 0 },
});
const digest = "a".repeat(64);
const preview = {
  source_dir: "/project/music", policy: { recursive: false, instrumental: false },
  rows: [
    { audio_path: "/project/music/one.wav", lyrics_path: "/project/music/one.txt", caption: "First", duration_sec: 1 },
    { audio_path: "/project/music/two.wav", lyrics_path: "", caption: "Second", duration_sec: 2 },
  ],
  diagnostics: [], counts: { audio_files: 2, errors: 0, warnings: 0 }, can_save: true, source_digest: digest,
};
const saved = { manifest_path: "/project/output/dataset-manifests/example/manifest.csv", count: 2, source_digest: digest };
function response(body: unknown, status = 200): Response {
  return { ok: status >= 200 && status < 300, status, json: async () => body, text: async () => JSON.stringify(body) } as Response;
}
function enterFolder() {
  fireEvent.change(screen.getByLabelText(/Source folder/), { target: { value: "/project/music" } });
}

afterEach(() => { cleanup(); vi.unstubAllGlobals(); });

describe("Dataset folder builder", () => {
  it("previews and saves, then updates the selected node with the existing field spec", async () => {
    const fetchMock = vi.fn().mockResolvedValueOnce(response(preview)).mockResolvedValueOnce(response(saved, 201));
    vi.stubGlobal("fetch", fetchMock);
    const onParamChange = vi.fn();
    render(<NodeInspector node={node()} nodeType={nodeType} onParamChange={onParamChange} />);
    enterFolder();
    expect((screen.getByRole("button", { name: "Save manifest" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(screen.getByRole("button", { name: "Preview" }));
    await screen.findByText(/2 audio files/);
    expect(screen.getByText("Caption: First")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Save manifest" }));
    await waitFor(() => expect(onParamChange).toHaveBeenCalledWith("source-1", fields[0], saved.manifest_path));
    expect(onParamChange).toHaveBeenCalledTimes(1);
    const createOptions = fetchMock.mock.calls[1][1] as RequestInit;
    expect(JSON.parse(String(createOptions.body))).toEqual({
      source_dir: "/project/music", recursive: false, instrumental: false, source_digest: digest,
    });
  });

  it("discards an obsolete preview and releases busy state when the folder changes", async () => {
    let resolvePreview!: (value: Response) => void;
    const pending = new Promise<Response>((resolve) => { resolvePreview = resolve; });
    const fetchMock = vi.fn().mockReturnValueOnce(pending);
    vi.stubGlobal("fetch", fetchMock);
    render(<NodeInspector node={node()} nodeType={nodeType} onParamChange={vi.fn()} />);
    enterFolder();
    fireEvent.click(screen.getByRole("button", { name: "Preview" }));
    expect((screen.getByRole("button", { name: "Previewing…" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.change(screen.getByLabelText(/Source folder/), { target: { value: "/project/other" } });
    expect((fetchMock.mock.calls[0][1] as RequestInit).signal?.aborted).toBe(true);
    await act(async () => { resolvePreview(response(preview)); await pending; });
    expect(screen.queryByText("Caption: First")).toBeNull();
    expect((screen.getByRole("button", { name: "Preview" }) as HTMLButtonElement).disabled).toBe(false);
    expect((screen.getByRole("button", { name: "Save manifest" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("does not apply a save response after selecting another node", async () => {
    let resolveSave!: (value: Response) => void;
    const pending = new Promise<Response>((resolve) => { resolveSave = resolve; });
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(response(preview)).mockReturnValueOnce(pending));
    const onParamChange = vi.fn();
    const view = render(<NodeInspector node={node()} nodeType={nodeType} onParamChange={onParamChange} />);
    enterFolder();
    fireEvent.click(screen.getByRole("button", { name: "Preview" }));
    await screen.findByText(/2 audio files/);
    fireEvent.click(screen.getByRole("button", { name: "Save manifest" }));
    view.rerender(<NodeInspector node={node("source-2")} nodeType={nodeType} onParamChange={onParamChange} />);
    await act(async () => { resolveSave(response(saved, 201)); await pending; });
    expect(onParamChange).not.toHaveBeenCalled();
  });

  it("shows diagnostics before save and blocks competing source fields", async () => {
    const broken = {
      ...preview, diagnostics: [{ path: "bad.wav", severity: "error", message: "Audio is unreadable." }],
      counts: { audio_files: 2, errors: 1, warnings: 0 }, can_save: false,
    };
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(response(broken)));
    render(<NodeInspector node={node("source-1", { dataset_json: "/project/active.json" })} nodeType={nodeType} onParamChange={vi.fn()} />);
    enterFolder();
    fireEvent.click(screen.getByRole("button", { name: "Preview" }));
    expect(await screen.findByText("Audio is unreadable.")).toBeTruthy();
    expect(screen.getByText(/Clear Dataset JSON and YuE JSONL/)).toBeTruthy();
    expect((screen.getByRole("button", { name: "Save manifest" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("shows request errors and is absent from other node types", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValueOnce(response({ code: "dataset.scan_failed", message: "Cannot scan folder.", hint: null }, 400)));
    const view = render(<NodeInspector node={node()} nodeType={nodeType} onParamChange={vi.fn()} />);
    enterFolder();
    fireEvent.click(screen.getByRole("button", { name: "Preview" }));
    expect((await screen.findByRole("alert")).textContent).toContain("Cannot scan folder.");
    const other: CatalogNodeType = { type: "trainer", title: "Trainer", category: "training", fields: [] };
    view.rerender(<NodeInspector node={{ ...node(), type: "trainer" }} nodeType={other} onParamChange={vi.fn()} />);
    expect(screen.queryByLabelText("Build manifest from folder")).toBeNull();
  });
});
