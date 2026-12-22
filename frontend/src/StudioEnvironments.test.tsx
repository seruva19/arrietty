// @vitest-environment jsdom
import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, expect, it, vi } from "vitest";
import { StudioEnvironments } from "./StudioEnvironments";
import type { BackendSummary } from "./studio-types";

afterEach(() => vi.unstubAllGlobals());

it("checks only the selected backend and refreshes after explicit preparation", async () => {
  const status = {
    install_status: "missing", environment_bytes: 0, disk_free_bytes: 2 ** 30, disk_total_bytes: 2 ** 31,
    hf_token_present: false, weight_checks: [{ config: "inference.yaml", variant: "small", missing: ["weights.bin"] }],
  };
  const fetchMock = vi.fn()
    .mockResolvedValueOnce(Response.json(status))
    .mockResolvedValueOnce(Response.json({ install_status: "installed" }))
    .mockResolvedValueOnce(Response.json({ ...status, install_status: "installed" }));
  vi.stubGlobal("fetch", fetchMock);
  render(<StudioEnvironments backends={{ musicgen: { display_name: "MusicGen", gated: true } as BackendSummary }} />);
  expect(fetchMock).not.toHaveBeenCalled();
  fireEvent.click(screen.getByText("Environments & Assets"));
  fireEvent.change(screen.getByLabelText("Backend"), { target: { value: "musicgen" } });
  expect(await screen.findByText(/Missing weights.bin/)).toBeTruthy();
  expect(screen.getByText("Missing · gated model")).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Prepare" }));
  expect(await screen.findByText("installed")).toBeTruthy();
  expect(fetchMock.mock.calls.map(([url, options]) => [url, options.method])).toEqual([
    ["/api/environments/musicgen", undefined],
    ["/api/environments/musicgen/prepare", "POST"],
    ["/api/environments/musicgen", undefined],
  ]);
});

it("lazily loads storage & cache summary, verifies HF token, and cleans cache targets", async () => {
  const summaryInitial = {
    disk_free_bytes: 50 * 2 ** 30,
    disk_total_bytes: 100 * 2 ** 30,
    hf_token_present: true,
    env_root: "/tmp/envs",
    hf_cache_root: "/tmp/hf",
    total_env_bytes: 2 * 2 ** 30,
    total_cache_bytes: 3 * 2 ** 30,
    environments: [{ name: "acestep", bytes: 2 * 2 ** 30, path: "/tmp/envs/acestep" }],
    weight_caches: [{ name: "models--facebook--musicgen-small", repo_id: "facebook/musicgen-small", bytes: 3 * 2 ** 30, path: "/tmp/hf/models--facebook--musicgen-small" }],
  };
  const summaryAfter = { ...summaryInitial, total_cache_bytes: 0, weight_caches: [] };
  const fetchMock = vi.fn()
    .mockResolvedValueOnce(Response.json(summaryInitial))
    .mockResolvedValueOnce(Response.json({ present: true, valid: true, username: "akane", error: null, backend: null, repo_id: null, gated_access: null }))
    .mockResolvedValueOnce(Response.json({ deleted: true, target_type: "hf_cache", target_name: "models--facebook--musicgen-small", freed_bytes: 3 * 2 ** 30 }))
    .mockResolvedValueOnce(Response.json(summaryAfter));
  vi.stubGlobal("fetch", fetchMock);

  render(<StudioEnvironments backends={{ musicgen: { display_name: "MusicGen", gated: false } as BackendSummary }} />);
  expect(fetchMock).not.toHaveBeenCalled();

  fireEvent.click(screen.getByText("Environments & Assets"));
  fireEvent.click(screen.getByRole("tab", { name: "Storage & Cache" }));

  expect(await screen.findByText("facebook/musicgen-small")).toBeTruthy();
  expect(screen.getByText("3.00 GiB")).toBeTruthy();

  fireEvent.click(screen.getByRole("button", { name: "Verify HF token" }));
  expect(await screen.findByText(/HF token valid \(akane\)/)).toBeTruthy();

  fireEvent.click(screen.getByRole("button", { name: "Clean" }));
  expect(screen.getByRole("alertdialog", { name: "Confirm cache removal" })).toBeTruthy();
  expect(screen.getByText("/tmp/hf/models--facebook--musicgen-small")).toBeTruthy();
  expect(screen.getByText(/shared Hugging Face cache/i)).toBeTruthy();
  fireEvent.click(screen.getByRole("button", { name: "Confirm delete" }));
  expect(await screen.findByText(/Freed 3\.00 GiB from models--facebook--musicgen-small/)).toBeTruthy();
});
