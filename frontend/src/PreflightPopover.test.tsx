import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { PreflightPopover } from "./PreflightPopover";
import type { GraphSpec } from "./studio-types";

const SAMPLE_GRAPH: GraphSpec = {
  version: 1,
  name: "ACE-Step Song",
  nodes: [{ id: "m1", type: "model_acestep", params: { backend: "acestep" }, position: { x: 0, y: 0 } }],
  edges: [],
};

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("PreflightPopover", () => {
  it("loads preflight checks and submits confirmed dry-run with plan_digest", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          backend_id: "acestep",
          display_name: "ACE-Step",
          status: "needs_prepare",
          plan_digest: "a".repeat(64),
          vram_gb: 24,
          checks: [
            { id: "graph", label: "Graph validation", state: "ready", detail: "Workflow structure valid" },
            { id: "environment", label: "Isolated environment", state: "warning", detail: "Environment missing" },
          ],
          actions: [
            { kind: "prepare_environment", summary: "Prepare isolated uv environment for ACE-Step" },
          ],
          weights: { supply_mode: "managed_download", gated: false, manual_weights: false, hf_token_present: false },
        }),
      })
      .mockResolvedValueOnce({
        ok: true,
        status: 200,
        json: async () => ({
          ok: true,
          dry_run: true,
          backend_id: "acestep",
          plan_digest: "a".repeat(64),
          steps: [{ kind: "prepare_environment", dry_run: true }],
        }),
      });
    vi.stubGlobal("fetch", fetchMock);

    render(<PreflightPopover graph={SAMPLE_GRAPH} vramGb={24} />);
    fireEvent.click(screen.getByRole("button", { name: "Run preflight check" }));

    await waitFor(() => {
      expect(screen.getByRole("dialog", { name: "Studio Run Preflight" })).toBeTruthy();
      expect(screen.getByText(/Run Preflight · ACE-Step/)).toBeTruthy();
    });

    const dryRunBtn = screen.getByRole("button", { name: "Dry-Run Plan" }) as HTMLButtonElement;
    expect(dryRunBtn.disabled).toBe(true);

    fireEvent.click(screen.getByRole("checkbox"));
    expect(dryRunBtn.disabled).toBe(false);
    fireEvent.click(dryRunBtn);

    await waitFor(() => {
      expect(screen.getByRole("status").textContent).toContain("Dry-run verified");
    });

    const [, prepareInit] = fetchMock.mock.calls[1];
    const body = JSON.parse(String(prepareInit.body));
    expect(body.confirmed).toBe(true);
    expect(body.dry_run).toBe(true);
    expect(body.plan_digest).toBe("a".repeat(64));
  });
});
