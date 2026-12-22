// @vitest-environment jsdom
import { useState } from "react";
import { act, fireEvent, render, renderHook, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useStudioTabs } from "./useStudioTabs";
import { createEmptyGraph, makeEditorTab } from "./studio-ui";
import { ServerPathField } from "./ServerPathField";

function response(body: unknown, status = 200): Response {
  return { ok: status >= 200 && status < 300, status, json: async () => body, text: async () => JSON.stringify(body) } as Response;
}

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  return { promise, resolve, reject };
}

function Harness({ initial = "/project", onChange }: { initial?: string; onChange?: (value: string) => void }) {
  const [value, setValue] = useState(initial);
  return (
    <>
      <ServerPathField value={value} invalid={false} onChange={(next) => { setValue(next); onChange?.(next); }} />
      <output data-testid="path-value">{value}</output>
    </>
  );
}

afterEach(() => { vi.unstubAllGlobals(); });

describe("ServerPathField", () => {
  it.each([false, true])("keeps a pending upload scoped to its tab (closed=%s)", async closed => {
    const upload = deferred<Response>();
    vi.stubGlobal("fetch", vi.fn(() => upload.promise));
    const { result } = renderHook(() => useStudioTabs(vi.fn()));
    const graph = { ...createEmptyGraph(), nodes: [{ id: "shared", type: "audio", params: {}, position: { x: 0, y: 0 } }] };
    act(() => {
      result.current.setTabs([makeEditorTab(graph, "a"), makeEditorTab(graph, "b")]);
      result.current.setActiveTabId("a");
    });
    const field = () => {
      const { updateGraph } = result.current;
      return <ServerPathField value="" invalid={false} onChange={path => updateGraph(current => ({
        ...current, nodes: current.nodes.map(node => ({ ...node, params: { path } })),
      }))} />;
    };
    const view = render(field());
    fireEvent.drop(screen.getByRole("textbox"), { dataTransfer: { files: [new File(["audio"], "take.wav")] } });
    act(() => {
      result.current.setActiveTabId("b");
      if (closed) result.current.closeTab("a");
    });
    view.rerender(field());
    await act(async () => upload.resolve(response({ path: "/take.wav" }, 201)));
    expect(result.current.graph.nodes[0].params).toEqual({});
    expect(result.current.canUndo).toBe(false);
    expect(result.current.tabs.find(tab => tab.id === "a")?.graph.nodes[0].params)
      .toEqual(closed ? undefined : { path: "/take.wav" });
  });

  it("uploads dropped media, then exposes an inline audio source", async () => {
    const fetchMock = vi.fn().mockResolvedValue(response({ path: "/project/studio_uploads/take.wav" }, 201));
    vi.stubGlobal("fetch", fetchMock);
    render(<Harness />);
    const file = new File(["RIFF"], "take.wav", { type: "audio/wav" });
    fireEvent.drop(screen.getByRole("textbox"), { dataTransfer: { files: [file] } });
    fireEvent.click(await screen.findByRole("button", { name: "Audition" }));
    expect(screen.getByLabelText("Audition audio").getAttribute("src")).toBe(
      "/api/files/audition?path=%2Fproject%2Fstudio_uploads%2Ftake.wav",
    );
    expect(fetchMock).toHaveBeenCalledWith("/api/files/upload?name=take.wav", expect.objectContaining({ body: file, method: "POST" }));
  });

  it("searches the server directory and selects a file on the next page", async () => {
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const { searchParams } = new URL(String(input), "http://localhost");
      const offset = Number(searchParams.get("offset"));
      const searched = searchParams.get("q") === "track-200";
      const last = offset === 200 || searched;
      return Promise.resolve(response({
        root: "/project", directory: "/project", offset,
        total: searched ? 1 : 201, next_offset: last ? null : 200,
        entries: Array.from({ length: last ? 1 : 200 }, (_, index) => {
          const name = `track-${last ? 200 : index}.wav`;
          return { name, path: `/project/${name}`, is_dir: false };
        }),
      }));
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<Harness />);
    fireEvent.click(screen.getByRole("button", { name: "Browse" }));
    expect(await screen.findByText("1-200 of 201")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(await screen.findByText("201-201 of 201")).toBeTruthy();
    fireEvent.click(screen.getByRole("option", { name: /track-200/ }));
    expect(screen.getByTestId("path-value").textContent).toBe("/project/track-200.wav");
    fireEvent.click(screen.getByRole("button", { name: "Browse" }));
    const search = await screen.findByRole("searchbox", { name: "Search this folder" });
    fireEvent.change(search, { target: { value: "track-200" } });
    fireEvent.click(screen.getByRole("button", { name: "Search" }));
    expect(await screen.findByRole("option", { name: /track-200/ })).toBeTruthy();
    expect(screen.getAllByRole("option")).toHaveLength(1);
  });

  it("opens a visible browser, navigates folders and selects files", async () => {
    const first = deferred<Response>();
    const payloads: Record<string, unknown> = {
      "/project/music": {
        root: "/project",
        directory: "/project/music",
        entries: [{ name: "take.wav", path: "/project/music/take.wav", is_dir: false }],
      },
    };
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const url = new URL(String(input), "http://localhost");
      const path = url.searchParams.get("path") || "";
      if (path === "/project") return first.promise;
      const payload = payloads[path];
      if (!payload) return Promise.reject(new Error(`Unexpected path ${path}`));
      return Promise.resolve(response(payload));
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<Harness />);

    fireEvent.click(screen.getByRole("button", { name: "Browse" }));
    expect(screen.getByText("Loading…")).toBeTruthy();
    expect(fetchMock.mock.calls[0][0]).toBe("/api/files?path=%2Fproject");

    await act(async () => {
      first.resolve(response({
        root: "/project",
        directory: "/project",
        entries: [
          { name: "music", path: "/project/music", is_dir: true },
          { name: "notes.txt", path: "/project/notes.txt", is_dir: false },
        ],
      }));
    });
    const folder = await screen.findByRole("option", { name: /music/ });
    expect(screen.getByText("notes.txt")).toBeTruthy();

    fireEvent.click(folder);
    expect(screen.getByTestId("path-value").textContent).toBe("/project");
    const file = await screen.findByRole("option", { name: /take\.wav/ });
    expect(fetchMock.mock.calls[1][0]).toBe("/api/files?path=%2Fproject%2Fmusic");

    fireEvent.click(file);
    expect(screen.getByTestId("path-value").textContent).toBe("/project/music/take.wav");
    expect(screen.queryByRole("listbox")).toBeNull();
  });

  it("selects the current folder, shows an empty state and closes on Escape", async () => {
    const fetchMock = vi.fn().mockResolvedValue(response({ root: "/project", directory: "/project/music", entries: [] }));
    vi.stubGlobal("fetch", fetchMock);
    const onChange = vi.fn();
    render(<Harness initial="/project/music" onChange={onChange} />);

    fireEvent.click(screen.getByRole("button", { name: "Browse" }));
    expect(await screen.findByText("This folder is empty.")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Use folder" }));
    expect(onChange).toHaveBeenCalledWith("/project/music");
    expect(screen.queryByRole("listbox")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Browse" }));
    expect(await screen.findByText("This folder is empty.")).toBeTruthy();
    fireEvent.keyDown(screen.getByPlaceholderText("Server path"), { key: "Escape" });
    expect(screen.queryByText("This folder is empty.")).toBeNull();
  });

  it("navigates back to parent folders", async () => {
    const payloads: Record<string, unknown> = {
      "/project": {
        root: "/project",
        directory: "/project",
        entries: [{ name: "music", path: "/project/music", is_dir: true }],
      },
      "/project/music": { root: "/project", directory: "/project/music", entries: [] },
    };
    const fetchMock = vi.fn((input: RequestInfo | URL) => {
      const url = new URL(String(input), "http://localhost");
      const path = url.searchParams.get("path") || "";
      return Promise.resolve(response(payloads[path]));
    });
    vi.stubGlobal("fetch", fetchMock);
    render(<Harness />);

    fireEvent.click(screen.getByRole("button", { name: "Browse" }));
    fireEvent.click(await screen.findByRole("option", { name: /music/ }));
    expect(await screen.findByText("This folder is empty.")).toBeTruthy();
    expect(screen.getByText("/project/music")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Up" }));
    expect(await screen.findByRole("option", { name: /music/ })).toBeTruthy();
    expect(fetchMock.mock.calls[2][0]).toBe("/api/files?path=%2Fproject");
  });

  it("closes when clicking outside the browser", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(response({
      root: "/project",
      directory: "/project",
      entries: [{ name: "music", path: "/project/music", is_dir: true }],
    })));
    render(<Harness />);
    fireEvent.click(screen.getByRole("button", { name: "Browse" }));
    expect(await screen.findByRole("listbox")).toBeTruthy();
    fireEvent.pointerDown(document.body);
    expect(screen.queryByRole("listbox")).toBeNull();
  });

  it("shows browse errors inside the dropdown", async () => {
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new Error("Network down")));
    render(<Harness />);
    fireEvent.click(screen.getByRole("button", { name: "Browse" }));
    expect((await screen.findByRole("alert")).textContent).toContain("Network down");
    expect(screen.queryByText("This folder is empty.")).toBeNull();
  });

  it("keeps manual typing independent and does not query the server until Browse", () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    render(<Harness initial="" />);
    fireEvent.change(screen.getByPlaceholderText("Server path"), { target: { value: "/project/manual.wav" } });
    expect(screen.getByTestId("path-value").textContent).toBe("/project/manual.wav");
    expect(fetchMock).not.toHaveBeenCalled();
  });
});
