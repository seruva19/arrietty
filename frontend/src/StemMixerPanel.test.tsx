// @vitest-environment jsdom
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { StemMixerPanel } from "./StemMixerPanel";
import type { CatalogNodeType, GraphNode } from "./studio-types";
import { computeMixRouting, computePanGains, WebAudioStemMixerEngine } from "./webAudioStemMixer";

function createMockAudioContext() {
  const createdSources: Array<{
    buffer: AudioBuffer | null;
    connect: ReturnType<typeof vi.fn>;
    disconnect: ReturnType<typeof vi.fn>;
    start: ReturnType<typeof vi.fn>;
    stop: ReturnType<typeof vi.fn>;
    onended: (() => void) | null;
  }> = [];
  const createdGains: Array<{
    gain: { value: number; setTargetAtTime: ReturnType<typeof vi.fn> };
    connect: ReturnType<typeof vi.fn>;
    disconnect: ReturnType<typeof vi.fn>;
  }> = [];
  const createdPanners: Array<{
    pan: { value: number; setTargetAtTime: ReturnType<typeof vi.fn> };
    connect: ReturnType<typeof vi.fn>;
    disconnect: ReturnType<typeof vi.fn>;
  }> = [];

  const close = vi.fn().mockResolvedValue(undefined);
  const resume = vi.fn().mockResolvedValue(undefined);
  const decodeAudioData = vi.fn().mockImplementation(async () => ({
    duration: 4.5,
    length: 4.5 * 44100,
    numberOfChannels: 2,
    sampleRate: 44100,
  }));

  class MockAudioContext {
    currentTime = 10.0;
    state = "running";
    destination = {};
    close = close;
    resume = resume;
    decodeAudioData = decodeAudioData;

    createGain() {
      const node = {
        gain: { value: 1, setTargetAtTime: vi.fn() },
        connect: vi.fn(),
        disconnect: vi.fn(),
      };
      createdGains.push(node);
      return node;
    }

    createChannelSplitter() {
      return { connect: vi.fn(), disconnect: vi.fn() };
    }

    createChannelMerger() {
      return { connect: vi.fn(), disconnect: vi.fn() };
    }

    createStereoPanner() {
      const node = {
        pan: { value: 0, setTargetAtTime: vi.fn() },
        connect: vi.fn(),
        disconnect: vi.fn(),
      };
      createdPanners.push(node);
      return node;
    }

    createAnalyser() {
      return {
        fftSize: 256,
        connect: vi.fn(),
        disconnect: vi.fn(),
        getFloatTimeDomainData: vi.fn((arr: Float32Array) => {
          arr.fill(0.4);
        }),
      };
    }

    createBufferSource() {
      const node = {
        buffer: null as AudioBuffer | null,
        connect: vi.fn(),
        disconnect: vi.fn(),
        start: vi.fn(),
        stop: vi.fn(),
        onended: null as (() => void) | null,
      };
      createdSources.push(node);
      return node;
    }
  }

  return { MockAudioContext, createdSources, createdGains, createdPanners, close, resume, decodeAudioData };
}

describe("webAudioStemMixer math and lifecycle", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    delete (window as unknown as Record<string, unknown>).AudioContext;
  });

  it("matches backend gain, solo/mute, phase invert and loudness-matched A/B routing", () => {
    const buses = [
      { key: "vocals", gainDb: 6, pan: -0.5, mute: false, solo: false, invertPhase: false, integratedLufs: -14 },
      { key: "piano", gainDb: 0, pan: 0.25, mute: false, solo: false, invertPhase: true, integratedLufs: -18 },
      { key: "drums", gainDb: 0, pan: 0, mute: true, solo: false, invertPhase: false, integratedLufs: -16 },
    ];

    const mix = computeMixRouting(buses, "mix", true);
    expect(mix.busLinearGains.vocals).toBeCloseTo(Math.pow(10, 6 / 20), 4);
    expect(mix.busLinearGains.piano).toBeCloseTo(-1.0, 4);
    expect(mix.busLinearGains.drums).toBe(0);
    expect(mix.busPans.vocals).toBe(-0.5);
    expect(mix.abCompensationDb).toBe(0);

    const origMatched = computeMixRouting(buses, "original", true);
    expect(origMatched.busLinearGains.vocals).toBe(1);
    expect(origMatched.busLinearGains.piano).toBe(1);
    expect(origMatched.busLinearGains.drums).toBe(1);
    expect(origMatched.busPans.vocals).toBe(0);
    expect(origMatched.abCompensationDb).toBeGreaterThan(0);

    const origUnmatched = computeMixRouting(buses, "original", false);
    expect(origUnmatched.abCompensationGain).toBe(1);

    // Backend pan law parity: center pan=0 is exact unity (1.0, 1.0), extremes are (sqrt(2), 0) / (0, sqrt(2)).
    expect(computePanGains(0).left).toBeCloseTo(1.0, 6);
    expect(computePanGains(0).right).toBeCloseTo(1.0, 6);
    expect(computePanGains(-1).left).toBeCloseTo(Math.SQRT2, 6);
    expect(computePanGains(-1).right).toBeCloseTo(0.0, 6);
    expect(computePanGains(1).left).toBeCloseTo(0.0, 6);
    expect(computePanGains(1).right).toBeCloseTo(Math.SQRT2, 6);
  });

  it("starts all stems at the exact same AudioContext timestamp and disposes AudioContext cleanly", async () => {
    const mock = createMockAudioContext();
    (window as unknown as Record<string, unknown>).AudioContext = mock.MockAudioContext;
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      arrayBuffer: async () => new ArrayBuffer(64),
    });

    const engine = new WebAudioStemMixerEngine(fetchMock as unknown as typeof fetch);
    const loaded = await engine.loadStems([
      { key: "vocals", label: "Vocals", previewUrl: "/api/files/audition?path=v.wav", integratedLufs: -14 },
      { key: "piano", label: "Piano", previewUrl: "/api/files/audition?path=p.wav", integratedLufs: -18 },
    ]);
    expect(loaded.loadedKeys).toEqual(["vocals", "piano"]);
    expect(loaded.durationSec).toBe(4.5);

    await engine.play(0.5);
    expect(mock.createdSources).toHaveLength(2);
    const t0 = mock.createdSources[0].start.mock.calls[0][0];
    const t1 = mock.createdSources[1].start.mock.calls[0][0];
    expect(t0).toBe(t1);
    expect(mock.createdSources[0].start.mock.calls[0][1]).toBe(0.5);

    // Live param tweak requires zero additional fetches, and solo on an unconnected bus must not mute loaded stems.
    engine.applyParams(
      [
        { key: "vocals", gainDb: -6, pan: 0.4, mute: false, solo: false, invertPhase: true, integratedLufs: -14 },
        { key: "piano", gainDb: 0, pan: -0.2, mute: false, solo: false, invertPhase: false, integratedLufs: -18 },
        { key: "unconnected_bus", gainDb: 0, pan: 0, mute: false, solo: true, invertPhase: false, integratedLufs: -18 },
      ],
      "mix",
      true,
    );
    expect(fetchMock).toHaveBeenCalledTimes(2);
    const vocalsGain = mock.createdGains[1]; // index 0 is masterGain, 1=vocals gain, 2=vocals L, 3=vocals R
    const lastCall = vocalsGain.gain.setTargetAtTime.mock.calls.at(-1);
    expect(lastCall?.[0]).toBeCloseTo(-Math.pow(10, -6 / 20), 4);
    const vocalsLeft = mock.createdGains[2];
    const vocalsRight = mock.createdGains[3];
    expect(vocalsLeft.gain.setTargetAtTime.mock.calls.at(-1)?.[0]).toBeCloseTo(computePanGains(0.4).left, 5);
    expect(vocalsRight.gain.setTargetAtTime.mock.calls.at(-1)?.[0]).toBeCloseTo(computePanGains(0.4).right, 5);

    const meters = engine.readMeters();
    expect(meters.playing).toBe(true);
    expect(meters.masterPeak).toBeCloseTo(0.4, 3);

    // Replacing a URL stops active playback immediately so stale sources cannot keep playing.
    await engine.loadStems([
      { key: "vocals", label: "Vocals", previewUrl: "/api/files/audition?path=v2.wav", integratedLufs: -14 },
    ]);
    expect(mock.createdSources[0].stop).toHaveBeenCalled();
    expect(engine.readMeters().playing).toBe(false);

    // trim_shortest clamps playback duration to the shortest loaded stem.
    mock.decodeAudioData
      .mockResolvedValueOnce({ duration: 2.0, length: 88200, numberOfChannels: 2, sampleRate: 44100 })
      .mockResolvedValueOnce({ duration: 6.0, length: 264600, numberOfChannels: 2, sampleRate: 44100 });
    const trimmed = await engine.loadStems(
      [
        { key: "short", label: "Short", previewUrl: "/api/files/audition?path=s.wav" },
        { key: "long", label: "Long", previewUrl: "/api/files/audition?path=l.wav" },
      ],
      "trim_shortest",
    );
    expect(trimmed.durationSec).toBe(2.0);
    await engine.play(0.5);
    expect(mock.createdSources.at(-1)?.start).toHaveBeenCalledWith(expect.any(Number), 0.5, 1.5);

    engine.dispose();
    expect(mock.close).toHaveBeenCalledTimes(1);
  });
});

describe("StemMixerPanel dynamic N-channel & WebAudio UI", () => {
  afterEach(() => {
    vi.restoreAllMocks();
    delete (window as unknown as Record<string, unknown>).AudioContext;
  });

  const mixerNodeType: CatalogNodeType = {
    type: "audio_stem_mixer",
    title: "Stem Mixer",
    category: "data",
    description: "Mix N stems",
    inputs: [],
    outputs: [{ key: "audio", label: "mixed audio", kind: "audio" }],
    fields: [
      { key: "vocals_gain_db", label: "Vocals gain", kind: "number", default: 0, min: -48, max: 12 },
      { key: "vocals_invert_phase", label: "Vocals invert phase", kind: "boolean", default: false },
      { key: "ac_guitar_gain_db", label: "Acoustic Guitar gain", kind: "number", default: 0, min: -48, max: 12 },
      { key: "ac_guitar_invert_phase", label: "Acoustic Guitar invert phase", kind: "boolean", default: false },
    ],
  };

  it("renders dynamic DeFormer + aux buses, toggles phase invert, and cleans up WebAudio on unmount", async () => {
    const mock = createMockAudioContext();
    (window as unknown as Record<string, unknown>).AudioContext = mock.MockAudioContext;
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      status: 200,
      arrayBuffer: async () => new ArrayBuffer(32),
    });
    vi.stubGlobal("fetch", fetchMock);

    const onParamChange = vi.fn();
    const node: GraphNode = {
      id: "mixer-deformer",
      type: "audio_stem_mixer",
      position: { x: 0, y: 0 },
      params: { vocals_gain_db: 2, ac_guitar_invert_phase: false, aux_1_gain_db: -3 },
    };

    const { unmount } = render(
      <StemMixerPanel
        node={node}
        nodeType={mixerNodeType}
        inputPorts={[
          { key: "vocals", label: "Vocals", kind: "audio", connected: true, connectedCount: 1 },
          { key: "ac_guitar", label: "Acoustic Guitar", kind: "audio", connected: true, connectedCount: 1 },
          { key: "aux_1", label: "aux_1", kind: "audio", connected: true, connectedCount: 1 },
        ]}
        previewStems={[
          { key: "vocals", label: "Vocals", previewUrl: "/api/files/audition?path=vocals.wav", integratedLufs: -14 },
          { key: "ac_guitar", label: "Acoustic Guitar", previewUrl: "/api/files/audition?path=ac.wav", integratedLufs: -19 },
          { key: "aux_1", label: "Aux 1", previewUrl: "/api/files/audition?path=aux1.wav", integratedLufs: -21 },
        ]}
        onParamChange={onParamChange}
      />,
    );

    expect(screen.getByText("Acoustic Guitar")).toBeTruthy();
    expect(screen.getByText("Aux 1")).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Invert phase Acoustic Guitar" }));
    expect(onParamChange).toHaveBeenCalledWith(
      "mixer-deformer",
      expect.objectContaining({ key: "ac_guitar_invert_phase" }),
      true,
    );

    const playBtn = screen.getByRole("button", { name: "Play live stem mix" });
    await waitFor(() => expect((playBtn as HTMLButtonElement).disabled).toBe(false));
    fireEvent.click(playBtn);
    await waitFor(() => expect(screen.getByRole("button", { name: "Pause live stem mix" })).toBeTruthy());

    // Switch A/B to Original and verify zero extra network calls
    fireEvent.click(screen.getByRole("button", { name: "Original" }));
    expect(screen.getByRole("button", { name: "Original" }).getAttribute("aria-pressed")).toBe("true");
    expect(fetchMock).toHaveBeenCalledTimes(3);

    unmount();
    expect(mock.close).toHaveBeenCalledTimes(1);
  });
});
