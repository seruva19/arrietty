import { fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AudioVisualMonitor, clearAudioVisualCache, type AudioVisualPayload } from "./AudioVisualMonitor";
import { StemMixerPanel } from "./StemMixerPanel";
import type { CatalogNodeType, GraphNode } from "./studio-types";

function sampleVisualPayload(): AudioVisualPayload {
  const wf = new Int8Array(512 * 2);
  for (let i = 0; i < 512; i += 1) {
    wf[i * 2] = -64;
    wf[i * 2 + 1] = 64;
  }
  const mel = new Uint8Array(256 * 64);
  mel.fill(128);
  const toB64 = (bytes: Uint8Array) => {
    let out = "";
    for (let i = 0; i < bytes.length; i += 1) out += String.fromCharCode(bytes[i]);
    return btoa(out);
  };
  return {
    version: 1,
    duration_sec: 4.0,
    sample_rate_hz: 48000,
    channels: 2,
    sample_peak: 0.85,
    true_peak_dbtp: -1.1,
    integrated_lufs: -14.2,
    rms_db: -15.0,
    dynamic_range_db: 7.4,
    clipped_frames: 0,
    silence_fraction: 0.05,
    waveform_bins: 512,
    waveform_peaks_i8_b64: toB64(new Uint8Array(wf.buffer)),
    mel_frames: 256,
    mel_bands: 64,
    mel_db_min: -85,
    mel_db_max: 0,
    mel_uint8_b64: toB64(mel),
  };
}

describe("AudioVisualMonitor", () => {
  it("renders loudness/peak/DR meters and toggles Waveform, Mel, Both modes", () => {
    const onSeek = vi.fn();
    render(<AudioVisualMonitor preloaded={sampleVisualPayload()} onSeek={onSeek} />);

    expect(screen.getByText("-14.2 LUFS")).toBeTruthy();
    expect(screen.getByText("-1.1 dBTP")).toBeTruthy();
    expect(screen.getByText("DR 7.4")).toBeTruthy();
    expect(screen.getByText("48.0k · 2ch")).toBeTruthy();

    const waveBtn = screen.getByRole("button", { name: "Wave" });
    const melBtn = screen.getByRole("button", { name: "Mel" });
    const bothBtn = screen.getByRole("button", { name: "Both" });
    expect(bothBtn.getAttribute("aria-pressed")).toBe("true");

    fireEvent.click(melBtn);
    expect(melBtn.getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByRole("img", { name: /spectrogram/i })).toBeTruthy();

    fireEvent.click(waveBtn);
    expect(waveBtn.getAttribute("aria-pressed")).toBe("true");
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    clearAudioVisualCache();
  });

  it("supports keyboard seeking on the visual canvas", () => {
    const onSeek = vi.fn();
    render(
      <AudioVisualMonitor
        preloaded={sampleVisualPayload()}
        position={2.0}
        duration={10.0}
        onSeek={onSeek}
      />,
    );
    const canvas = screen.getByRole("img", { name: /both/i });
    fireEvent.keyDown(canvas, { key: "ArrowRight" });
    expect(onSeek).toHaveBeenLastCalledWith(7.0);
    fireEvent.keyDown(canvas, { key: "ArrowLeft", shiftKey: true });
    expect(onSeek).toHaveBeenLastCalledWith(1.0);
    fireEvent.keyDown(canvas, { key: "Home" });
    expect(onSeek).toHaveBeenLastCalledWith(0);
    fireEvent.keyDown(canvas, { key: "End" });
    expect(onSeek).toHaveBeenLastCalledWith(10.0);
  });

  it("propagates backend HTTP error messages and invalidates cache on mtime change", async () => {
    const fetchMock = vi.fn()
      .mockResolvedValueOnce(
        new Response(JSON.stringify({ message: "Audio exceeds limit" }), {
          status: 400,
          headers: { "Content-Type": "application/json" },
        }),
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(sampleVisualPayload()), {
          status: 200,
          headers: { "Content-Type": "application/json", ETag: '"100-500"' },
        }),
      );
    vi.stubGlobal("fetch", fetchMock);

    const { rerender } = render(<AudioVisualMonitor audioPath="out.wav" mtime={1} />);
    expect(await screen.findByText(/Audio exceeds limit \(400\)/)).toBeTruthy();

    rerender(<AudioVisualMonitor audioPath="out.wav" mtime={2} />);
    expect(await screen.findByText("-14.2 LUFS")).toBeTruthy();
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });
});

describe("StemMixerPanel", () => {
  it("updates gain, pan, mute and solo params for stem buses", () => {
    const onParamChange = vi.fn();
    const node: GraphNode = {
      id: "mixer-1",
      type: "audio_stem_mixer",
      position: { x: 0, y: 0 },
      params: { vocals_gain_db: 0, vocals_pan: 0, vocals_mute: false, vocals_solo: false },
    };
    const nodeType: CatalogNodeType = {
      type: "audio_stem_mixer",
      title: "Stem Mixer",
      category: "data",
      description: "Mix stems",
      inputs: [{ key: "vocals", label: "vocals", kind: "audio" }],
      outputs: [{ key: "audio", label: "mixed audio", kind: "audio" }],
      fields: [
        { key: "vocals_gain_db", label: "Vocals gain", kind: "number", default: 0, min: -48, max: 12 },
        { key: "vocals_pan", label: "Vocals pan", kind: "number", default: 0, min: -1, max: 1 },
        { key: "vocals_mute", label: "Vocals mute", kind: "boolean", default: false },
        { key: "vocals_solo", label: "Vocals solo", kind: "boolean", default: false },
      ],
    };

    render(
      <StemMixerPanel
        node={node}
        nodeType={nodeType}
        inputPorts={[{ key: "vocals", label: "vocals", kind: "audio", connected: true, connectedCount: 1 }]}
        onParamChange={onParamChange}
      />,
    );

    expect(screen.getByText("linked")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Mute Vocals" }));
    expect(onParamChange).toHaveBeenCalledWith("mixer-1", expect.objectContaining({ key: "vocals_mute" }), true);

    fireEvent.click(screen.getByRole("button", { name: "Solo Vocals" }));
    expect(onParamChange).toHaveBeenCalledWith("mixer-1", expect.objectContaining({ key: "vocals_solo" }), true);

    fireEvent.change(screen.getByLabelText("Vocals gain dB"), { target: { value: "3.5" } });
    expect(onParamChange).toHaveBeenCalledWith("mixer-1", expect.objectContaining({ key: "vocals_gain_db" }), 3.5);
  });
});
