// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { SongRegionsEditorField } from "./SongRegionsEditorField";
import type { FieldSpec } from "./studio-types";

const FIELD: FieldSpec = {
  key: "song_regions",
  label: "Song regions",
  kind: "song_regions",
  default: null,
};

function makeManifest() {
  return {
    kind: "region_manifest",
    version: 1,
    producer: "song_regions_editor",
    coordinate_system: "source_relative",
    audio_ref: { kind: "audio", version: 1, path: "audio/song.wav" },
    source_id: "source-1",
    parent_id: "parent-1",
    parent_bounds: null,
    regions: [
      {
        id: "region-1",
        region_id: "region-1",
        source_id: "source-1",
        parent_id: "parent-1",
        audio_path: "audio/song.wav",
        start_ns: 1_200_000_000,
        start_sec: "1.2",
        end_ns: 3_700_000_000,
        end_sec: "3.7",
      },
    ],
  };
}

describe("SongRegionsEditorField Repaint / LEGO / BPM-Snap / Loop", () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("snaps region to BPM bars and calls POST /api/song-regions/edit for LEGO Add Stem", async () => {
    const onChange = vi.fn();
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url.startsWith("/api/song-regions/source-info")) {
        return new Response(
          JSON.stringify({
            audio_ref: { kind: "audio", version: 1, path: "audio/song.wav" },
            frames: 44100 * 10,
            sample_rate_hz: 44100,
            channels: 2,
            duration_ns: 10_000_000_000,
            duration_sec: "10",
            duration_is_exact: true,
            size_bytes: 1_764_000,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/song-regions/edit") {
        const body = JSON.parse(String(init?.body || "{}"));
        expect(body.mode).toBe("lego_add");
        expect(body.backend_id).toBe("musicgen_stem");
        expect(body.target_stem).toBe("bass");
        return new Response(
          JSON.stringify({
            ok: true,
            mode: "lego_add",
            backend_id: "musicgen_stem",
            start_ns: 2_000_000_000,
            end_ns: 4_000_000_000,
            bpm: 120,
            snap_bars: 1,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(new Uint8Array(0), { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<SongRegionsEditorField field={FIELD} value={makeManifest()} variant="inspector" onChange={onChange} />);
    await screen.findByText(/Source end: 10 s/i);

    fireEvent.click(screen.getByRole("button", { name: "Snap to BPM" }));
    expect(onChange).toHaveBeenCalledTimes(1);
    const updated = onChange.mock.calls[0][0];
    // At 120 BPM, 1 bar (4 beats) = 2.0s; 1.2s snaps to 2.0s and 3.7s snaps to 4.0s
    expect(updated.regions[0].start_ns).toBe(2_000_000_000);
    expect(updated.regions[0].end_ns).toBe(4_000_000_000);

    fireEvent.change(screen.getByLabelText("Region 1 edit mode"), { target: { value: "lego_add" } });
    fireEvent.change(screen.getByLabelText("Region 1 edit backend"), { target: { value: "musicgen_stem" } });
    fireEvent.change(screen.getByLabelText("Region 1 target stem"), { target: { value: "bass" } });
    fireEvent.change(screen.getByLabelText("Region 1 edit prompt"), { target: { value: "warm analog synth bass" } });
    fireEvent.click(screen.getByRole("button", { name: "Apply Edit" }));

    await waitFor(() => {
      expect(screen.getByRole("status").textContent).toContain("lego add via musicgen_stem");
    });
  });

  it("supports looping region audition, guards Edited until edit exists, and preserves position", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url.startsWith("/api/song-regions/source-info")) {
        return new Response(
          JSON.stringify({
            audio_ref: { kind: "audio", version: 1, path: "audio/song.wav" },
            frames: 44100 * 10,
            sample_rate_hz: 44100,
            channels: 2,
            duration_ns: 10_000_000_000,
            duration_sec: "10",
            duration_is_exact: true,
            size_bytes: 1_764_000,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/song-regions/edit") {
        return new Response(
          JSON.stringify({
            ok: true,
            mode: "repaint",
            backend_id: "acestep",
            start_ns: 1_200_000_000,
            end_ns: 3_700_000_000,
            edited_audio_url: "/api/song-regions/edited/test-repaint.wav",
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(new Uint8Array(0), { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);
    vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined);

    render(<SongRegionsEditorField field={FIELD} value={makeManifest()} variant="inspector" onChange={vi.fn()} />);
    await screen.findByText(/Source end: 10 s/i);

    // Select region 1; Edited must be disabled before an edit has completed
    fireEvent.click(screen.getByRole("button", { name: "Select region" }));
    const editedBtn = screen.getByRole("button", { name: "Edited" }) as HTMLButtonElement;
    expect(editedBtn.disabled).toBe(true);

    // Apply edit -> Edited becomes enabled
    fireEvent.click(screen.getByRole("button", { name: "Apply Edit" }));
    await waitFor(() => expect(editedBtn.disabled).toBe(false));

    const audio = screen.getByTestId("song-regions-audio") as HTMLAudioElement;
    fireEvent.loadedMetadata(audio);

    const loopBox = screen.getByRole("checkbox", { name: "Loop region" });
    fireEvent.click(loopBox);

    fireEvent.click(screen.getByRole("button", { name: "Audition region" }));
    await waitFor(() => expect(audio.currentTime).toBeCloseTo(1.2, 2));

    // Simulate reaching end of region while loop is enabled -> wraps back to start (1.2s)
    audio.currentTime = 3.8;
    fireEvent.timeUpdate(audio);
    expect(audio.currentTime).toBeCloseTo(1.2, 2);

    // Simulate ended event at EOF while looping -> keeps looping instead of stopping
    audio.currentTime = 3.8;
    fireEvent.ended(audio);
    expect(audio.currentTime).toBeCloseTo(1.2, 2);

    // Switch Orig -> Edited preserves playback position
    audio.currentTime = 2.1;
    fireEvent.click(editedBtn);
    const editedAudio = screen.getByTestId("song-regions-edited-audio") as HTMLAudioElement;
    expect(editedAudio.currentTime).toBeCloseTo(2.1, 2);

    // Seeking while on Edited updates active audio element so switching back to Orig keeps new position
    const playhead = screen.getByLabelText("Playhead (seconds)");
    fireEvent.change(playhead, { target: { value: "5.5" } });
    expect(editedAudio.currentTime).toBeCloseTo(5.5, 2);
    fireEvent.click(screen.getByRole("button", { name: "Orig" }));
    expect(audio.currentTime).toBeCloseTo(5.5, 2);
  });

  it("handles prototype-named region_id safely and blocks snap exceeding parent_bounds", async () => {
    const onChange = vi.fn();
    const manifest = makeManifest();
    manifest.parent_bounds = {
      start_ns: 1_100_000_000,
      start_sec: "1.1",
      end_ns: 3_000_000_000,
      end_sec: "3.0",
    } as never;
    manifest.regions[0].region_id = "constructor";
    manifest.regions[0].id = "constructor";
    manifest.regions[0].start_ns = 1_200_000_000;
    manifest.regions[0].start_sec = "1.2";
    manifest.regions[0].end_ns = 2_800_000_000;
    manifest.regions[0].end_sec = "2.8";

    const fetchMock = vi.fn(async (url: string) => {
      if (url.startsWith("/api/song-regions/source-info")) {
        return new Response(
          JSON.stringify({
            audio_ref: { kind: "audio", version: 1, path: "audio/song.wav" },
            frames: 44100 * 10,
            sample_rate_hz: 44100,
            channels: 2,
            duration_ns: 10_000_000_000,
            duration_sec: "10",
            duration_is_exact: true,
            size_bytes: 1_764_000,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(new Uint8Array(0), { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(<SongRegionsEditorField field={FIELD} value={manifest} variant="inspector" onChange={onChange} />);
    await screen.findByText(/Source end: 10 s/i);

    fireEvent.click(screen.getByRole("button", { name: "Snap to BPM" }));
    expect(onChange).not.toHaveBeenCalled();
    expect(screen.getByRole("alert").textContent).toContain("parent bounds");
  });
});
