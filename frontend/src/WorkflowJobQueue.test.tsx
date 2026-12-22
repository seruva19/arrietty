import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { WorkflowJobQueue } from "./WorkflowJobQueue";
import type { GraphSpec } from "./studio-types";

const graph: GraphSpec = { version: 8, name: "My workflow", nodes: [], edges: [] };

function response(payload: unknown) {
  return { ok: true, json: async () => payload } as Response;
}

afterEach(() => vi.restoreAllMocks());

describe("WorkflowJobQueue", () => {
  it("submits the selected output and displays/copies its compiled snapshot", async () => {
    const fetch = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, options) => {
      const path = String(input);
      if (path === "/api/job-queue" && options?.method !== "POST") return response({ jobs: [] });
      if (path === "/api/job-queue") return response({ id: "queued" });
      if (path === "/api/graphs/snapshot") return response({ yaml: "run_mode: generate\n", command: "arrietty generate --config '/tmp/a b.yaml'" });
      throw new Error(`Unexpected request: ${path}`);
    });
    const copy = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText: copy } });
    render(<WorkflowJobQueue graph={graph} sinkNodeId="inference-2" workflowId="draft:1" onSelectRun={vi.fn()} />);

    fireEvent.click(screen.getByRole("button", { name: "Enqueue workflow" }));
    await waitFor(() => expect(fetch).toHaveBeenCalledWith("/api/job-queue", expect.objectContaining({ method: "POST" })));
    const enqueueCall = fetch.mock.calls.find(([path, options]) => path === "/api/job-queue" && options?.method === "POST");
    expect(JSON.parse(String(enqueueCall?.[1]?.body))).toEqual({ graph, sink_node_id: "inference-2", workflow_id: "draft:1" });
    await waitFor(() => expect((screen.getByRole("button", { name: "View compiled YAML" }) as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getByRole("button", { name: "View compiled YAML" }));
    expect(await screen.findByText("run_mode: generate")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Copy CLI command" }));
    await waitFor(() => expect(copy).toHaveBeenCalledWith("arrietty generate --config '/tmp/a b.yaml'"));
    expect((await screen.findByRole("status")).textContent).toBe("Copied");
  });

  it("reorders and cancels pending jobs and opens the stored snapshot", async () => {
    const jobs = [
      { id: "a", name: "First", sink_node_id: "one", status: "running", cancel_requested: false, run_id: "run1", error: null },
      { id: "b", name: "Second", sink_node_id: "two", status: "pending", cancel_requested: false, run_id: null, error: null },
      { id: "c", name: "Third", sink_node_id: "three", status: "pending", cancel_requested: false, run_id: null, error: null },
    ];
    const fetch = vi.spyOn(globalThis, "fetch").mockImplementation(async (input) => {
      const path = String(input);
      if (path === "/api/job-queue") return response({ jobs });
      if (path.endsWith("/snapshot")) return response({ yaml: "stored: yes", command: "arrietty train --config stored.yaml" });
      return response({});
    });
    const onSelectRun = vi.fn();
    render(<WorkflowJobQueue graph={graph} sinkNodeId="three" onSelectRun={onSelectRun} />);
    const list = await screen.findByRole("list", { name: "Queued jobs" });
    expect((within(list).getByRole("button", { name: "Move Second up" }) as HTMLButtonElement).disabled).toBe(true);
    fireEvent.click(within(list).getByRole("button", { name: "Move Third up" }));
    await waitFor(() => expect(fetch).toHaveBeenCalledWith("/api/job-queue/c/move", expect.objectContaining({ body: JSON.stringify({ direction: "up" }) })));
    await waitFor(() => expect((within(list).getByRole("button", { name: "Cancel Second" }) as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(within(list).getByRole("button", { name: "Cancel Second" }));
    await waitFor(() => expect(fetch).toHaveBeenCalledWith("/api/job-queue/b/cancel", expect.objectContaining({ method: "POST" })));
    await waitFor(() => expect((within(list).getByRole("button", { name: "View Third snapshot" }) as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(within(list).getByRole("button", { name: "View Third snapshot" }));
    expect(await screen.findByText("stored: yes")).toBeTruthy();
    fireEvent.click(within(list).getByRole("button", { name: "Open run" }));
    expect(onSelectRun).toHaveBeenCalledWith("run1");
  });

  it("requires selecting an output when the workflow is ambiguous", () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(response({ jobs: [] }));
    render(<WorkflowJobQueue graph={graph} needsOutput onSelectRun={vi.fn()} />);
    expect((screen.getByRole("button", { name: "Enqueue workflow" }) as HTMLButtonElement).disabled).toBe(true);
    expect((screen.getByRole("button", { name: "View compiled YAML" }) as HTMLButtonElement).disabled).toBe(true);
  });
});
