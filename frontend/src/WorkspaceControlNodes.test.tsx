import { act, fireEvent, render, renderHook, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { NodeInspector } from "./NodeInspector";
import { catColors, categoryLabel, nodeRoleSilhouette } from "./studio-model";
import { postCustomNodesConfig } from "./studio-custom-nodes";
import { useCustomNodesLiveSync } from "./studio-effects";
import type { CatalogNodeType, GraphCatalog, GraphNode } from "./studio-types";

function response(body: unknown, status = 200): Response {
  return {
    ok: status >= 200 && status < 300,
    status,
    json: async () => body,
    text: async () => JSON.stringify(body),
  } as Response;
}

function workspaceNode(type: string, params: Record<string, unknown> = {}): GraphNode {
  return { id: `${type}-1`, type, params, position: { x: 0, y: 0 } };
}

function workspaceType(type: string): CatalogNodeType {
  return { type, title: type, category: "workspace", role: "workspace_control", singleton: true, inputs: [], outputs: [], fields: [] };
}

function renderWorkspaceInspector(type: string, params: Record<string, unknown> = {}, backendHint?: string) {
  return render(
    <NodeInspector
      node={workspaceNode(type, params)}
      nodeType={workspaceType(type)}
      onParamChange={vi.fn()}
      workspaceBackendHint={backendHint}
    />,
  );
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe("workspace and custom catalog presentation", () => {
  it("has labels, colors and silhouettes for both categories", () => {
    expect(categoryLabel("workspace")).toBe("Workspace");
    expect(categoryLabel("custom")).toBe("Custom");
    expect(catColors.workspace).toMatch(/^#/);
    expect(catColors.custom).toMatch(/^#/);
    expect(nodeRoleSilhouette("workspace")).toBe("module");
    expect(nodeRoleSilhouette("custom")).toBe("cartridge");
  });
});

describe("custom nodes live synchronization", () => {
  it("posts edited control fields and refreshes only when the revision changes", async () => {
    const calls: Array<{ url: string; init?: RequestInit }> = [];
    vi.stubGlobal("fetch", vi.fn(async (url: string, init?: RequestInit) => {
      calls.push({ url, init });
      return response({ revision: 8, loaded_count: 1 });
    }));
    const refreshCatalog = vi.fn(async () => ({ version: 8, node_types: [], templates: [], saved_workflows: [] }) as GraphCatalog);

    await postCustomNodesConfig({ auto_scan_custom_nodes: true, poll_interval_seconds: 3, ignored: true }, 7, refreshCatalog);

    expect(calls).toHaveLength(1);
    expect(calls[0].url).toBe("/api/custom-nodes/config");
    expect(calls[0].init?.method).toBe("POST");
    expect(JSON.parse(String(calls[0].init?.body))).toEqual({ auto_scan_custom_nodes: true, poll_interval_seconds: 3 });
    expect(refreshCatalog).toHaveBeenCalledTimes(1);

    await postCustomNodesConfig({ strict_validation: true }, 8, refreshCatalog);
    expect(refreshCatalog).toHaveBeenCalledTimes(1);
  });

  it("polls status revisions and refreshes the catalog after an increment", async () => {
    vi.useFakeTimers();
    let revision = 1;
    const fetchMock = vi.fn(async () => response({ revision, loaded_count: 0 }));
    vi.stubGlobal("fetch", fetchMock);
    const refreshCatalog = vi.fn(async () => ({ version: 8, node_types: [], templates: [], saved_workflows: [] }) as GraphCatalog);

    renderHook(() => useCustomNodesLiveSync({ enabled: true, pollIntervalSeconds: 1, refreshCatalog }));
    await act(async () => undefined);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(refreshCatalog).not.toHaveBeenCalled();

    revision = 2;
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1000);
    });
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(refreshCatalog).toHaveBeenCalledTimes(1);
  });
});

describe("NodeInspector workspace panels", () => {
  it("shows custom node status, errors and reloads on demand", async () => {
    const initial = {
      directory: "F:/workspace/custom_nodes",
      revision: 3,
      loaded_count: 2,
      errors: [{ file: "broken.py", error: "SyntaxError: bad input" }],
      config: { auto_scan_custom_nodes: true, hot_reload_custom_nodes: true, poll_interval_seconds: 2, strict_validation: true },
    };
    const reloaded = { ...initial, revision: 4, loaded_count: 3, errors: [] };
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url === "/api/custom-nodes/reload" && init?.method === "POST") return response(reloaded);
      if (url === "/api/custom-nodes/status") return response(initial);
      throw new Error(`unexpected ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWorkspaceInspector("custom_nodes");

    expect(await screen.findByText("F:/workspace/custom_nodes")).toBeTruthy();
    expect(screen.getByText(/revision 3/)).toBeTruthy();
    expect(screen.getByText(/broken\.py: SyntaxError/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Scan / Reload Now" }));
    await waitFor(() => expect(screen.getByText(/revision 4/)).toBeTruthy());
    expect(fetchMock).toHaveBeenCalledWith("/api/custom-nodes/reload", expect.objectContaining({ method: "POST" }));
  });

  it("shows hardware status and flushes VRAM", async () => {
    const hardware = {
      platform: "windows",
      python_version: "3.11",
      cpu_count: 16,
      cuda: { available: true, devices: [{ index: 0, name: "RTX", total_memory_bytes: 16 * 1024 ** 3, allocated_memory_bytes: 4 * 1024 ** 3 }] },
    };
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url === "/api/workspace/hardware") return response(hardware);
      if (url === "/api/workspace/hardware/flush-vram" && init?.method === "POST") return response({ python_objects_collected: 12, cuda: { available: true } });
      throw new Error(`unexpected ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWorkspaceInspector("hardware_guard");

    expect(await screen.findByText(/RTX/)).toBeTruthy();
    expect(screen.getByText(/4\.0 GiB used \/ 16\.0 GiB total/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Flush VRAM" }));
    expect(await screen.findByText(/12 objects/)).toBeTruthy();
    expect(fetchMock).toHaveBeenCalledWith("/api/workspace/hardware/flush-vram", expect.objectContaining({ method: "POST" }));
  });

  it("shows backend environment status and prepares it", async () => {
    const environment = { install_status: "installed", install_error: null, environment_bytes: 1024 ** 2, disk_free_bytes: 10 * 1024 ** 3, hf_token_present: true };
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url === "/api/environments/acestep") return response(environment);
      if (url === "/api/environments/acestep/prepare" && init?.method === "POST") return response({ install_status: "installed" });
      throw new Error(`unexpected ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWorkspaceInspector("python_environment", { backend: "auto" }, "acestep");

    expect(await screen.findByText(/acestep \(auto\)/)).toBeTruthy();
    expect(screen.getByText(/Status:/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Prepare / Verify" }));
    expect(await screen.findByText("Environment prepared and verified.")).toBeTruthy();
  });

  it("previews cache pruning before exposing the destructive apply action", async () => {
    const cache = { checkpoints_bytes: 2 * 1024 ** 3, hf_cache_bytes: 512 * 1024 ** 2, prune_scopes: ["cache"] };
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url === "/api/workspace/cache/status") return response(cache);
      if (url === "/api/workspace/cache/prune" && init?.method === "POST") {
        return response({ dry_run: true, candidate_count: 2, candidate_bytes: 128 * 1024 ** 2, removed_files: 0, removed_bytes: 0, errors: [] });
      }
      throw new Error(`unexpected ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWorkspaceInspector("weights_cache", { cache_limit_gb: 20, hf_hub_offline: true });

    expect(await screen.findByText(/2\.0 GiB/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Preview / Prune Cache" }));
    expect(await screen.findByText(/Preview: 2 cache file/)).toBeTruthy();
    expect(screen.getByRole("button", { name: "Apply prune" })).toBeTruthy();
    const body = JSON.parse(String(fetchMock.mock.calls.find(([url]) => url === "/api/workspace/cache/prune")?.[1]?.body));
    expect(body).toEqual({ limit_gb: 20, dry_run: true });
  });

  it("shows watch inbox status and scans it manually", async () => {
    const status = {
      inbox_dir: "F:/workspace/watch_inbox",
      outbox_dir: "F:/workspace/watch_outbox",
      config: { enabled: true, auto_launch_mode: "compile_only" },
      detected_count: 4,
      errors: [],
    };
    const scanned = { ...status, detected_count: 5, new_count: 1 };
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url === "/api/workspace/watch/status") return response(status);
      if (url === "/api/workspace/watch/scan" && init?.method === "POST") return response(scanned);
      throw new Error(`unexpected ${url}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    renderWorkspaceInspector("watch_folder", { enabled: true });

    expect(await screen.findByText("F:/workspace/watch_inbox")).toBeTruthy();
    expect(screen.getByText(/4 file\(s\)/)).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Scan Inbox Now" }));
    expect(await screen.findByText("Scan complete: 1 new file(s).")).toBeTruthy();
  });

  it("shows compact seed and loudness policy summaries", () => {
    renderWorkspaceInspector("seed_recipe", { seed_mode: "increment", master_seed: 99, deterministic_algorithms: true });
    expect(screen.getByText(/increment · master seed 99/)).toBeTruthy();
    expect(screen.getByText(/Deterministic algorithms:/)).toBeTruthy();

    renderWorkspaceInspector("monitor_loudness", { target_lufs: -16, export_format: "flac", normalize_on_export: true });
    expect(screen.getByText(/-16\.0 LUFS · export flac/)).toBeTruthy();
    expect(screen.getByText(/Normalize on export:/)).toBeTruthy();
  });
});
