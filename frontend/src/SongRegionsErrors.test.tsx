import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { SongRegionsEditorField } from "./SongRegionsEditorField";
import type { FieldSpec } from "./studio-types";

const field: FieldSpec = { key: "regions", label: "Regions", kind: "song_regions", default: null };
const audioRef = { kind: "audio", version: 1, path: "/project/audio.wav" };
const manifest = { kind: "region_manifest", version: 1, producer: "song_regions_editor", coordinate_system: "source_relative",
  audio_ref: audioRef, source_id: "s", parent_id: "p", parent_bounds: null, regions: [] };
const info = { audio_ref: audioRef, frames: 44100, sample_rate_hz: 44100, channels: 1,
  duration_ns: 1000000000, duration_sec: "1", duration_is_exact: true, size_bytes: 100 };
function response(status: number, payload: unknown): Response {
  return new Response(JSON.stringify(payload), { status, headers: { "Content-Type": "application/json" } });
}

afterEach(() => { cleanup(); vi.unstubAllGlobals(); vi.restoreAllMocks(); });

describe("song region HTTP errors", () => {
  it("shows import errors and safe non-JSON fallbacks", async () => {
    const fetcher = vi.fn()
      .mockResolvedValueOnce(response(422, { code: "regions.invalid", message: "Cannot import regions.", hint: "Fix the boundaries.", issues: [{ field: "regions" }] }))
      .mockResolvedValueOnce(new Response("<html>private</html>", { status: 502, headers: { "Content-Type": "text/html" } }));
    vi.stubGlobal("fetch", fetcher);
    render(<SongRegionsEditorField field={field} value={null} variant="inspector" onChange={vi.fn()} />);
    fireEvent.click(screen.getByText("JSON import / export"));
    fireEvent.change(screen.getByLabelText("Region JSON"), { target: { value: "{}" } });
    fireEvent.click(screen.getByRole("button", { name: "Import JSON" }));
    expect(await screen.findByText("Cannot import regions. Hint: Fix the boundaries.")).toBeTruthy();
    expect(fetcher.mock.calls[0][1]).toMatchObject({ method: "POST", headers: { "Content-Type": "application/json" } });
    expect(JSON.parse(String(fetcher.mock.calls[0][1].body))).toEqual({ text: "{}", base: null });
    fireEvent.click(screen.getByRole("button", { name: "Import JSON" }));
    expect(await screen.findByText("Request failed: 502")).toBeTruthy();
  });

  it("shows source-info errors and preserves the abort signal", async () => {
    const fetcher = vi.fn().mockImplementation(async () => response(404, { code: "audio.missing", message: "Source missing.", hint: "Choose another file." }));
    vi.stubGlobal("fetch", fetcher);
    render(<SongRegionsEditorField field={field} value={manifest} variant="inspector" onChange={vi.fn()} />);
    expect(await screen.findByText("Source missing. Hint: Choose another file.")).toBeTruthy();
    expect(fetcher.mock.calls[0][0]).toContain("/api/song-regions/source-info?audio_ref=");
    expect(fetcher.mock.calls[0][1].signal).toBeInstanceOf(AbortSignal);
  });

  it("parses waveform HTTP errors without changing successful audio handling", async () => {
    class FakeAudioContext {
      sampleRate = 44100;
      async close() { return undefined; }
    }
    vi.stubGlobal("AudioContext", FakeAudioContext);
    vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined);
    let resolveInfo!: (value: Response) => void;
    const pendingInfo = new Promise<Response>((resolve) => { resolveInfo = resolve; });
    const fetcher = vi.fn()
      .mockReturnValueOnce(pendingInfo)
      .mockResolvedValueOnce(response(503, { code: "audio.unavailable", message: "Waveform unavailable.", hint: "Retry audio." }));
    vi.stubGlobal("fetch", fetcher);
    render(<SongRegionsEditorField field={field} value={manifest} variant="inspector" onChange={vi.fn()} />);
    expect(screen.getByText("Loading waveform...")).toBeTruthy();
    resolveInfo(response(200, info));
    const feedback = await screen.findByText("Waveform unavailable. Hint: Retry audio. Playback may still be available.");
    expect(feedback.textContent).toContain("Waveform unavailable.");
    expect(feedback.textContent).toContain("Hint: Retry audio.");
    const audio = screen.getByTestId("song-regions-audio");
    expect(audio.getAttribute("src")).toContain("/api/song-regions/source-audio?audio_ref=");
    fireEvent.loadedMetadata(audio);
    expect(screen.getByRole("button", { name: "Play source" })).toHaveProperty("disabled", false);
    expect(fetcher.mock.calls[1][0]).toContain("/api/song-regions/source-audio?audio_ref=");
    expect(fetcher.mock.calls[1][1].signal).toBeInstanceOf(AbortSignal);
  });
});
