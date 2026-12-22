import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { EpochSampleStack } from "./EpochSampleStack";
import type { BoundRunArtifact, ReviewBestRecord, ReviewRatingRecord, ReviewRef, ReviewSource, ReviewValue } from "./studio-types";

const mockReviews = vi.hoisted(() => ({ query: vi.fn(), rating: vi.fn(), best: vi.fn() }));
vi.mock("./studio-review-requests", () => ({
  queryReviews: mockReviews.query,
  saveRating: mockReviews.rating,
  saveBest: mockReviews.best,
}));

beforeEach(() => {
  localStorage.clear();
  vi.mocked(HTMLMediaElement.prototype.play).mockClear();
  vi.mocked(HTMLMediaElement.prototype.pause).mockClear();
  mockReviews.query.mockReset();
  mockReviews.rating.mockReset();
  mockReviews.best.mockReset();
  const ratings = new Map<string, ReviewRatingRecord>();
  let best: ReviewBestRecord = { workflow: "Demo", version: 0, run_id: null, artifact_id: null, source: null, updated_at: null };
  const key = (ref: ReviewRef) => JSON.stringify([ref.run_id, ref.artifact_id]);
  mockReviews.query.mockImplementation(async (refs: ReviewRef[]) => ({
    scope: "project-local",
    ratings: refs.map((ref) => ratings.get(key(ref)) || { ...ref, workflow: "Demo", version: 0, value: null, source: null, updated_at: null }),
    bests: [best],
  }));
  mockReviews.rating.mockImplementation(async (ref: ReviewRef, value: ReviewValue, expected: number, source: ReviewSource) => {
    const record: ReviewRatingRecord = { ...ref, workflow: "Demo", version: expected + 1, value, source, updated_at: "now" };
    ratings.set(key(ref), record);
    return record;
  });
  mockReviews.best.mockImplementation(async (ref: ReviewRef, selected: boolean, expected: number, source: ReviewSource) => {
    best = { workflow: "Demo", version: expected + 1, run_id: selected ? ref.run_id : null, artifact_id: selected ? ref.artifact_id : null, source, updated_at: "now" };
    return best;
  });
});

function sample(id: string, path: string): BoundRunArtifact {
  return {
    artifact_id: id, kind: "sample", name: path.split("/").at(-1) || `${id}.wav`, relative_path: path,
    size_bytes: 10, modified_at: 1, run_id: "run-1", run_label: "Run 1", workflow_name: "Demo",
  };
}

function decoded(first: number, second: number): AudioBuffer {
  const channel = new Float32Array(84);
  channel.fill(first, 0, 42);
  channel.fill(second, 42);
  return { length: channel.length, numberOfChannels: 1, getChannelData: () => channel } as unknown as AudioBuffer;
}

function heights(button: HTMLElement) {
  return [...button.querySelectorAll("i")].map((bar) => Number.parseFloat(bar.style.height));
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("EpochSampleStack", () => {
  it("offers labeled A/B playback for matching sweep samples from one run", async () => {
    const first = { ...sample("p1", "samples/sweep-01/render.wav"), sweep_id: "sweep-01", sweep_label: "seed=4 · cfg_scale=1.0" };
    const second = { ...sample("p2", "samples/sweep-02/render.wav"), sweep_id: "sweep-02", sweep_label: "seed=4 · cfg_scale=2.0" };
    const other = { ...second, artifact_id: "p3", run_id: "other-run", sweep_label: "seed=99" };
    const otherTrack = { ...second, ...sample("other", "samples/sweep-02/other.wav") };
    render(<EpochSampleStack samples={[second, other, otherTrack, first]} compact />);
    const chooser = await screen.findByRole("button", { name: "Compare sweep point" });
    vi.spyOn(chooser.parentElement!, "getBoundingClientRect").mockReturnValue(new DOMRect(30, 60, 120, 32));
    fireEvent.click(chooser);
    const options = within(screen.getByRole("listbox", { name: "Compare sweep point" }));
    expect(options.queryByRole("option", { name: /seed=99/ })).toBeNull();
    expect(options.queryByRole("option", { name: /other.wav/ })).toBeNull();
    fireEvent.click(options.getByRole("option", { name: /cfg_scale=2\.0/ }));
    const pair = within(screen.getByRole("group", { name: "Parameter Sweep A/B" }));
    expect(pair.getByLabelText("Audio A · seed=4 · cfg_scale=1.0 · render.wav").getAttribute("src")).toContain("/p1/content");
    expect(pair.getByLabelText("Audio B · seed=4 · cfg_scale=2.0 · render.wav").getAttribute("src")).toContain("/p2/content");
    expect(screen.getByRole("button", { name: "Play selected" })).toHaveProperty("disabled", true);
  });

  it("reports rejected audio playback and permits a retry", async () => {
    const { container } = render(<EpochSampleStack samples={[sample("clip", "samples/clip.wav")]} />);
    const player = container.querySelector("audio")!;
    const play = vi.spyOn(player, "play").mockRejectedValueOnce(new Error("Unsupported codec")).mockResolvedValueOnce();
    fireEvent.click(screen.getByRole("button", { name: "Play selected" }));
    expect(await screen.findByText("Could not play this sample. Press Play to retry.")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Play selected" }));
    expect(await screen.findByRole("button", { name: "Pause selected" })).toBeTruthy();
    expect(play).toHaveBeenCalledTimes(2);
  });

  it("seeks with the keyboard on the selected waveform", () => {
    const { container } = render(<EpochSampleStack samples={[sample("clip", "samples/clip.wav")]} />);
    const player = container.querySelector("audio")!;
    Object.defineProperty(player, "duration", { configurable: true, value: 30 });
    fireEvent.loadedMetadata(player);
    const waveform = screen.getByRole("button", { name: "Selected sample playhead" });
    for (let step = 0; step < 3; step++) fireEvent.keyDown(waveform, { key: "ArrowRight" });
    expect(player.currentTime).toBe(15);
    fireEvent.keyDown(waveform, { key: "End" });
    expect(player.currentTime).toBe(30);
  });

  it("pauses a retained player when the sample list changes, but not on an ordinary rerender", async () => {
    const first = sample("base", "comparison/base/base.wav");
    const { container, rerender } = render(<EpochSampleStack samples={[first]} />);
    const player = container.querySelector("audio") as HTMLAudioElement;
    const pause = vi.spyOn(player, "pause");
    pause.mockClear();
    fireEvent.click(screen.getByRole("button", { name: "Play selected" }));
    await screen.findByRole("button", { name: "Pause selected" });
    rerender(<EpochSampleStack samples={[{ ...first }]} />);
    expect(pause).not.toHaveBeenCalled();
    rerender(<EpochSampleStack samples={[first, sample("other", "comparison/lora/other.wav")]} />);
    expect(pause).toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Play selected" })).toBeTruthy();
  });

  it("pauses a playing player removed from the sample list", async () => {
    const first = sample("base", "comparison/base/base.wav");
    const second = sample("other", "comparison/lora/other.wav");
    const { container, rerender } = render(<EpochSampleStack samples={[first, second]} />);
    const player = container.querySelector("audio") as HTMLAudioElement;
    const pause = vi.spyOn(player, "pause");
    pause.mockClear();
    fireEvent.click(screen.getByRole("button", { name: "Play selected" }));
    await screen.findByRole("button", { name: "Pause selected" });
    rerender(<EpochSampleStack samples={[second]} />);
    expect(pause).toHaveBeenCalled();
    expect(screen.getByRole("button", { name: "Play selected" })).toBeTruthy();
  });

  it("ignores a pending play completion after the sample list changes", async () => {
    const { container, rerender } = render(<EpochSampleStack samples={[sample("base", "comparison/base/base.wav")]} />);
    const player = container.querySelector("audio") as HTMLAudioElement;
    let finishPlay!: () => void;
    vi.spyOn(player, "play").mockImplementation(() => new Promise<void>((resolve) => { finishPlay = resolve; }));
    const pause = vi.spyOn(player, "pause");
    pause.mockClear();
    fireEvent.click(screen.getByRole("button", { name: "Play selected" }));
    rerender(<EpochSampleStack samples={[sample("other", "comparison/lora/other.wav")]} />);
    expect(pause).toHaveBeenCalled();
    await act(async () => { finishPlay(); });
    expect(screen.getByRole("button", { name: "Play selected" })).toBeTruthy();
  });

  it("labels the comparison side as Trained without assuming an adapter kind", () => {
    render(<EpochSampleStack samples={[
      sample("base", "comparison/base/base.wav"), sample("other", "comparison/lora/other.wav"),
    ]} />);

    expect(screen.getByRole("button", { name: "B · Trained" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "A · Base" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: "B · LoRA" })).toBeNull();
    expect(screen.getByText(/Choose Base or Trained\./)).toBeTruthy();
    expect(screen.queryByText(/LoRA/)).toBeNull();
    expect(screen.getByRole("button", { name: "Base model playhead" })).toBeTruthy();
    expect(screen.getByRole("button", { name: "Trained playhead" })).toBeTruthy();
  });

  it("matches the selected case and run even when another trained result sorts first", () => {
    const base = sample("base-current", "comparison/base/case-b/seed-9.wav");
    const otherCase = sample("trained-wrong-case", "comparison/lora/case-a/seed-9.wav");
    const otherRun = {
      ...sample("trained-wrong-run", "comparison/lora/case-b/seed-9.wav"),
      run_id: "run-other", run_label: "Other run",
    };
    const match = sample("trained-current", "comparison/lora/case-b/seed-9.wav");
    const { container, rerender } = render(<EpochSampleStack samples={[base]} />);
    rerender(<EpochSampleStack samples={[otherCase, otherRun, base, match]} />);
    fireEvent.click(screen.getByRole("button", { name: /B .* Trained/ }));
    expect(container.querySelector(".sample-row.active audio")?.getAttribute("src")).toContain("trained-current");
    fireEvent.click(screen.getByRole("button", { name: /A .* Base/ }));
    rerender(<EpochSampleStack samples={[otherCase, otherRun, base]} />);
    expect(screen.getByRole("button", { name: "A/B" })).toHaveProperty("disabled", true);
    expect(screen.getByText("No unambiguous counterpart for this sample.")).toBeTruthy();
  });

  it("switches A/B without starting both tracks and restores the server best on remount", async () => {
    const samples = [sample("base", "comparison/base/shared.wav"), sample("lora", "comparison/lora/shared.wav")];
    const { container, unmount } = render(<EpochSampleStack samples={samples} />);
    expect(container.querySelectorAll(".sample-row.active")).toHaveLength(1);
    fireEvent.click(screen.getByRole("button", { name: "B · Trained" }));
    expect(container.querySelector(".sample-row.active")?.textContent).toContain("Trained");
    expect(container.querySelector(".sample-row.active")?.textContent).not.toContain("LoRA");
    expect(HTMLMediaElement.prototype.play).not.toHaveBeenCalled();
    await waitFor(() => expect((screen.getAllByRole("button", { name: "Mark best" })[1] as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(screen.getAllByRole("button", { name: "Mark best" })[1]);
    await waitFor(() => expect(screen.getByRole("button", { name: "Best ✓" })).toBeTruthy());
    expect(mockReviews.best).toHaveBeenCalledWith({ run_id: "run-1", artifact_id: "lora" }, true, 0, "user");
    expect(localStorage.getItem("arrietty:best-sample:Demo")).toBeNull();
    unmount();
    render(<EpochSampleStack samples={samples} />);
    await waitFor(() => expect(screen.getByRole("button", { name: "Best ✓" })).toBeTruthy());
    expect(mockReviews.query).toHaveBeenCalledTimes(2);
  });

  it("offers symbolic samples as downloads without treating MIDI as audio", () => {
    const { container } = render(<EpochSampleStack samples={[
      sample("midi", "samples/sample.mid"),
      sample("audio", "samples/sample.wav"),
    ]} />);

    expect(screen.getByRole("link", { name: "Download sample.mid" }).getAttribute("href"))
      .toBe("/api/runs/run-1/artifacts/midi/content");
    expect(container.querySelectorAll("audio")).toHaveLength(1);
    expect((screen.getByRole("button", { name: "Play selected" }) as HTMLButtonElement).disabled).toBe(true);
  });

  it("shares the selected audio envelope and uses its own duration for seeking", async () => {
    const close = vi.fn(async () => undefined);
    class FakeAudioContext {
      decodeAudioData = vi.fn(async (bytes: ArrayBuffer) => new Uint8Array(bytes)[0] === 1 ? decoded(0, 0.8) : decoded(0.4, 0.1));
      close = close;
    }
    const fetchMock = vi.fn(async (url: string) => ({
      ok: true, arrayBuffer: async () => new Uint8Array([url.includes("/base/") ? 1 : 2]).buffer,
    }));
    vi.stubGlobal("AudioContext", FakeAudioContext);
    vi.stubGlobal("fetch", fetchMock);
    const { container } = render(<EpochSampleStack samples={[
      sample("base", "comparison/base/shared.wav"), sample("lora", "comparison/lora/shared.wav"),
    ]} />);
    const master = screen.getByRole("button", { name: "Selected sample playhead" });
    await waitFor(() => expect(heights(master)).toHaveLength(42));
    expect(heights(master)[0]).toBe(0);
    expect(heights(master)[41]).toBeCloseTo(80);
    const baseRow = container.querySelector(".sample-row.active") as HTMLElement;
    expect(heights(within(baseRow).getByRole("button", { name: "Base model playhead" }))).toEqual(heights(master));
    expect(fetchMock).toHaveBeenCalledTimes(1);

    const players = container.querySelectorAll("audio");
    Object.defineProperty(players[0], "duration", { configurable: true, value: 10 });
    Object.defineProperty(players[1], "duration", { configurable: true, value: 20 });
    fireEvent.loadedMetadata(players[0]);
    fireEvent.loadedMetadata(players[1]);
    vi.spyOn(master, "getBoundingClientRect").mockReturnValue({ left: 10, width: 100 } as DOMRect);
    fireEvent.click(master, { clientX: 60 });
    expect(players[0].currentTime).toBe(5);
    fireEvent.click(screen.getByRole("button", { name: "B · Trained" }));
    await waitFor(() => expect(heights(master)[0]).toBeCloseTo(40));
    expect(heights(master)[41]).toBeCloseTo(10);
    expect(fetchMock).toHaveBeenCalledTimes(2);
    fireEvent.click(master, { clientX: 60 });
    expect(players[1].currentTime).toBe(10);
    await waitFor(() => expect(close).toHaveBeenCalledTimes(2));
  });

  it("aborts old fetches, closes old contexts and ignores a late decode", async () => {
    const pending: Array<(value: AudioBuffer) => void> = [];
    const closes: Array<ReturnType<typeof vi.fn>> = [];
    const signals: AbortSignal[] = [];
    class FakeAudioContext {
      close = vi.fn(async () => undefined);
      constructor() { closes.push(this.close); }
      decodeAudioData = vi.fn(() => new Promise<AudioBuffer>((resolve) => pending.push(resolve)));
    }
    const fetchMock = vi.fn(async (_url: string, init: RequestInit) => {
      signals.push(init.signal as AbortSignal);
      return { ok: true, arrayBuffer: async () => new ArrayBuffer(1) };
    });
    vi.stubGlobal("AudioContext", FakeAudioContext);
    vi.stubGlobal("fetch", fetchMock);
    render(<EpochSampleStack samples={[
      sample("base", "comparison/base/shared.wav"), sample("lora", "comparison/lora/shared.wav"),
    ]} />);
    await waitFor(() => expect(pending).toHaveLength(1));
    fireEvent.click(screen.getByRole("button", { name: "B · Trained" }));
    await waitFor(() => expect(pending).toHaveLength(2));
    expect(signals[0].aborted).toBe(true);
    expect(closes[0]).toHaveBeenCalledTimes(1);
    await act(async () => { pending[1](decoded(0.8, 0.8)); });
    const master = screen.getByRole("button", { name: "Selected sample playhead" });
    await waitFor(() => expect(heights(master)[0]).toBeCloseTo(80));
    await act(async () => { pending[0](decoded(0.1, 0.1)); });
    expect(heights(master)[0]).toBeCloseTo(80);
    expect(closes[0]).toHaveBeenCalledTimes(1);
    expect(closes[1]).toHaveBeenCalledTimes(1);
  });

  it("keeps the paused selected player in sync when switching samples", async () => {
    vi.stubGlobal("AudioContext", undefined);
    const { container } = render(<EpochSampleStack samples={[
      sample("base", "comparison/base/shared.wav"), sample("lora", "comparison/lora/shared.wav"),
    ]} />);
    const players = container.querySelectorAll("audio");
    Object.defineProperty(players[0], "duration", { configurable: true, value: 10 });
    Object.defineProperty(players[1], "duration", { configurable: true, value: 20 });
    fireEvent.loadedMetadata(players[0]);
    fireEvent.loadedMetadata(players[1]);
    const master = screen.getByRole("button", { name: "Selected sample playhead" });
    vi.spyOn(master, "getBoundingClientRect").mockReturnValue({ left: 0, width: 100 } as DOMRect);
    fireEvent.click(master, { clientX: 50 });
    expect(players[0].currentTime).toBe(5);
    fireEvent.click(screen.getByRole("button", { name: "B · Trained" }));
    await waitFor(() => expect(container.querySelector(".sample-row.active")?.textContent).toContain("Trained"));
    expect(container.querySelector(".sample-master-controls > span")?.textContent).toBe("0:05");
    expect(players[1].currentTime).toBe(5);
  });

  it("keeps the clicked time when seeking an unselected row", async () => {
    vi.stubGlobal("AudioContext", undefined);
    const { container } = render(<EpochSampleStack samples={[
      sample("base", "comparison/base/shared.wav"), sample("lora", "comparison/lora/shared.wav"),
    ]} />);
    const players = container.querySelectorAll("audio");
    Object.defineProperty(players[0], "duration", { configurable: true, value: 10 });
    Object.defineProperty(players[1], "duration", { configurable: true, value: 20 });
    fireEvent.loadedMetadata(players[0]);
    fireEvent.loadedMetadata(players[1]);
    const row = screen.getByRole("button", { name: "Trained playhead" });
    vi.spyOn(row, "getBoundingClientRect").mockReturnValue({ left: 0, width: 100 } as DOMRect);
    fireEvent.click(row, { clientX: 25 });
    await waitFor(() => expect(container.querySelector(".sample-row.active")?.textContent).toContain("Trained"));
    expect(container.querySelector(".sample-master-controls > span")?.textContent).toBe("0:05");
    expect(players[1].currentTime).toBe(5);
    fireEvent.click(screen.getByRole("button", { name: "Play selected" }));
    await waitFor(() => expect(players[1].currentTime).toBe(5));
  });

  it.each(["http", "decode", "unsupported"])("shows honest fallback and keeps seeking on %s failure", async (kind) => {
    const close = vi.fn(async () => undefined);
    class FakeAudioContext {
      decodeAudioData = vi.fn(async () => { throw new Error("bad audio"); });
      close = close;
    }
    vi.stubGlobal("AudioContext", kind === "unsupported" ? undefined : FakeAudioContext);
    vi.stubGlobal("fetch", vi.fn(async () => ({ ok: kind !== "http", arrayBuffer: async () => new ArrayBuffer(1) })));
    const { container } = render(<EpochSampleStack samples={[sample("base", "comparison/base/shared.wav")]} />);
    await waitFor(() => expect(screen.getAllByText("Waveform unavailable").length).toBeGreaterThan(0));
    const player = container.querySelector("audio") as HTMLAudioElement;
    Object.defineProperty(player, "duration", { configurable: true, value: 8 });
    fireEvent.loadedMetadata(player);
    const master = screen.getByRole("button", { name: "Selected sample playhead" });
    expect((master as HTMLButtonElement).disabled).toBe(false);
    expect(heights(master)).toEqual([]);
    vi.spyOn(master, "getBoundingClientRect").mockReturnValue({ left: 0, width: 100 } as DOMRect);
    fireEvent.click(master, { clientX: 50 });
    expect(player.currentTime).toBe(4);
    if (kind === "decode") expect(close).toHaveBeenCalledTimes(1);
  });
});
