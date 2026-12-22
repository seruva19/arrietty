export type StemBusConfig = {
  key: string;
  gainDb: number;
  pan: number;
  mute: boolean;
  solo: boolean;
  invertPhase: boolean;
  integratedLufs?: number | null;
  rmsDbfs?: number | null;
};

export type LiveStemSource = {
  key: string;
  label: string;
  previewUrl: string;
  integratedLufs?: number | null;
  rmsDbfs?: number | null;
  peakDbfs?: number | null;
  durationSec?: number | null;
};

export type AbMode = "mix" | "original";
export type AlignMode = "pad_longest" | "trim_shortest";

/**
 * Exact backend stereo balance pan law (matches `audio_dsp.mix_stems`):
 * `angle = (pan + 1) * (pi / 4)`, `left = cos(angle) * sqrt(2)`, `right = sin(angle) * sqrt(2)`.
 * Center (`pan = 0`) yields unity `(1.0, 1.0)` with zero cross-channel bleed.
 */
export function computePanGains(pan: number): { left: number; right: number } {
  const clamped = clampNumber(pan, -1, 1);
  const angle = (clamped + 1.0) * (Math.PI / 4.0);
  return {
    left: Math.cos(angle) * Math.SQRT2,
    right: Math.sin(angle) * Math.SQRT2,
  };
}

export type MeterSnapshot = {
  masterPeak: number;
  masterPeakDbfs: number;
  busPeaks: Record<string, number>;
  positionSec: number;
  durationSec: number;
  playing: boolean;
};

export function clampNumber(value: number, min: number, max: number): number {
  if (!Number.isFinite(value)) return min;
  return Math.max(min, Math.min(max, value));
}

export function dbToLinear(db: number): number {
  return Math.pow(10, db / 20);
}

export function linearToDbfs(peak: number): number {
  if (!Number.isFinite(peak) || peak <= 1e-6) return -120;
  return Math.max(-120, 20 * Math.log10(peak));
}

/**
 * Compute per-bus effective signed linear gain and loudness-matched A/B compensation.
 * Matches backend `audio_dsp.mix_stems` gain/mute/solo/phase semantics.
 */
export function computeMixRouting(
  buses: StemBusConfig[],
  abMode: AbMode,
  loudnessMatch: boolean,
): {
  busLinearGains: Record<string, number>;
  busPans: Record<string, number>;
  abCompensationGain: number;
  abCompensationDb: number;
} {
  const anySolo = buses.some((bus) => bus.solo);
  const busLinearGains: Record<string, number> = {};
  const busPans: Record<string, number> = {};

  let originalPower = 0;
  let mixPower = 0;

  for (const bus of buses) {
    const baseDb = typeof bus.integratedLufs === "number" && Number.isFinite(bus.integratedLufs)
      ? bus.integratedLufs
      : typeof bus.rmsDbfs === "number" && Number.isFinite(bus.rmsDbfs)
        ? bus.rmsDbfs
        : -18;
    const basePower = Math.pow(10, baseDb / 10);
    originalPower += basePower;

    const gainDb = clampNumber(bus.gainDb, -48, 12);
    const linear = dbToLinear(gainDb);
    const active = anySolo ? bus.solo : !bus.mute;
    const sign = bus.invertPhase ? -1 : 1;

    if (active) {
      mixPower += basePower * linear * linear;
    }

    if (abMode === "original") {
      busLinearGains[bus.key] = 1.0;
      busPans[bus.key] = 0.0;
    } else {
      busLinearGains[bus.key] = active ? linear * sign : 0.0;
      busPans[bus.key] = clampNumber(bus.pan, -1, 1);
    }
  }

  let abCompensationDb = 0;
  let abCompensationGain = 1.0;
  if (loudnessMatch && abMode === "original" && originalPower > 0 && mixPower > 0) {
    const ratio = Math.sqrt(mixPower / originalPower);
    abCompensationDb = clampNumber(20 * Math.log10(ratio), -18, 18);
    abCompensationGain = dbToLinear(abCompensationDb);
  }

  return { busLinearGains, busPans, abCompensationGain, abCompensationDb };
}

type BusNodes = {
  source: AudioBufferSourceNode | null;
  gain: GainNode;
  splitter: ChannelSplitterNode | null;
  leftGain: GainNode | null;
  rightGain: GainNode | null;
  merger: ChannelMergerNode | null;
  analyser: AnalyserNode | null;
  meterBuf: Float32Array<ArrayBuffer> | null;
};

type AudioContextCtor = typeof AudioContext;

function resolveAudioContextCtor(): AudioContextCtor | null {
  if (typeof window === "undefined") return null;
  const win = window as unknown as {
    AudioContext?: AudioContextCtor;
    webkitAudioContext?: AudioContextCtor;
  };
  return win.AudioContext || win.webkitAudioContext || null;
}

export class WebAudioStemMixerEngine {
  private ctx: AudioContext | null = null;
  private masterGain: GainNode | null = null;
  private masterAnalyser: AnalyserNode | null = null;
  private masterMeterBuf: Float32Array<ArrayBuffer> | null = null;
  private buffers = new Map<string, { url: string; buffer: AudioBuffer }>();
  private busNodes = new Map<string, BusNodes>();
  private abortController: AbortController | null = null;
  private disposed = false;

  private playing = false;
  private startedAtCtxTime = 0;
  private startOffsetSec = 0;
  private durationSec = 0;
  private alignMode: AlignMode = "pad_longest";
  private lastConfigs: StemBusConfig[] = [];
  private lastAbMode: AbMode = "mix";
  private lastLoudnessMatch = true;
  private onEndedCallback: (() => void) | null = null;

  constructor(private readonly fetchImpl: typeof fetch = fetch) {}

  static isSupported(): boolean {
    return resolveAudioContextCtor() !== null;
  }

  private ensureContext(): AudioContext {
    if (this.disposed) {
      throw new Error("WebAudioStemMixerEngine has been disposed.");
    }
    if (!this.ctx) {
      const Ctor = resolveAudioContextCtor();
      if (!Ctor) {
        throw new Error("WebAudio API is unavailable in this browser.");
      }
      this.ctx = new Ctor();
      this.masterGain = this.ctx.createGain();
      if (typeof this.ctx.createAnalyser === "function") {
        this.masterAnalyser = this.ctx.createAnalyser();
        this.masterAnalyser.fftSize = 256;
        this.masterMeterBuf = new Float32Array(new ArrayBuffer(this.masterAnalyser.fftSize * 4));
        this.masterGain.connect(this.masterAnalyser);
        this.masterAnalyser.connect(this.ctx.destination);
      } else {
        this.masterGain.connect(this.ctx.destination);
      }
    }
    return this.ctx;
  }

  private ensureBusGraph(key: string): BusNodes {
    const existing = this.busNodes.get(key);
    if (existing) return existing;
    const ctx = this.ensureContext();
    const gain = ctx.createGain();
    // Force explicit 2-channel upmix before splitting so mono buffers duplicate identically to L & R
    // (matching backend `np.repeat(audio, 2, axis=1)` with 0 dB center unity gain).
    try {
      gain.channelCount = 2;
      gain.channelCountMode = "explicit";
      gain.channelInterpretation = "speakers";
    } catch {
      // Some lightweight test mocks do not define channelCount setters.
    }
    let splitter: ChannelSplitterNode | null = null;
    let leftGain: GainNode | null = null;
    let rightGain: GainNode | null = null;
    let merger: ChannelMergerNode | null = null;
    const analyser = typeof ctx.createAnalyser === "function" ? ctx.createAnalyser() : null;
    let meterBuf: Float32Array<ArrayBuffer> | null = null;
    if (analyser) {
      analyser.fftSize = 256;
      meterBuf = new Float32Array(new ArrayBuffer(analyser.fftSize * 4));
    }
    let tail: AudioNode = gain;
    if (typeof ctx.createChannelSplitter === "function" && typeof ctx.createChannelMerger === "function") {
      splitter = ctx.createChannelSplitter(2);
      leftGain = ctx.createGain();
      rightGain = ctx.createGain();
      merger = ctx.createChannelMerger(2);
      gain.connect(splitter);
      splitter.connect(leftGain, 0);
      splitter.connect(rightGain, 1);
      leftGain.connect(merger, 0, 0);
      rightGain.connect(merger, 0, 1);
      tail = merger;
    }
    if (analyser) {
      tail.connect(analyser);
      tail = analyser;
    }
    if (this.masterGain) {
      tail.connect(this.masterGain);
    }
    const bundle: BusNodes = { source: null, gain, splitter, leftGain, rightGain, merger, analyser, meterBuf };
    this.busNodes.set(key, bundle);
    return bundle;
  }

  setAlignMode(alignMode: AlignMode): number {
    this.alignMode = alignMode;
    this.recomputeDuration();
    return this.durationSec;
  }

  private recomputeDuration(): void {
    if (this.buffers.size === 0) {
      this.durationSec = 0;
      return;
    }
    let maxDuration = 0;
    let minDuration = Number.POSITIVE_INFINITY;
    for (const entry of this.buffers.values()) {
      const dur = entry.buffer.duration || 0;
      maxDuration = Math.max(maxDuration, dur);
      if (dur > 0) {
        minDuration = Math.min(minDuration, dur);
      }
    }
    this.durationSec =
      this.alignMode === "trim_shortest" && Number.isFinite(minDuration)
        ? minDuration
        : maxDuration;
  }

  clearStems(): void {
    this.abortController?.abort();
    this.abortController = null;
    this.stop();
    for (const key of Array.from(this.busNodes.keys())) {
      this.teardownBus(key);
    }
    this.buffers.clear();
    this.durationSec = 0;
  }

  async loadStems(
    sources: LiveStemSource[],
    alignMode: AlignMode = this.alignMode,
  ): Promise<{ loadedKeys: string[]; durationSec: number }> {
    if (this.disposed) return { loadedKeys: [], durationSec: 0 };
    this.alignMode = alignMode;
    this.abortController?.abort();
    const controller = new AbortController();
    this.abortController = controller;

    if (sources.length === 0) {
      this.clearStems();
      return { loadedKeys: [], durationSec: 0 };
    }

    // Deduplicate sources by key (last entry wins if duplicate) and detect removed/replaced URLs.
    const uniqueSources = new Map<string, LiveStemSource>();
    for (const src of sources) {
      uniqueSources.set(src.key, src);
    }
    const orderedSources = Array.from(uniqueSources.values());

    let topologyChanged = false;
    for (const [key, cached] of Array.from(this.buffers.entries())) {
      const next = uniqueSources.get(key);
      if (!next || next.previewUrl !== cached.url) {
        topologyChanged = true;
        this.buffers.delete(key);
        this.teardownBus(key);
      }
    }
    for (const key of Array.from(this.busNodes.keys())) {
      if (!uniqueSources.has(key)) {
        topologyChanged = true;
        this.teardownBus(key);
      }
    }
    if (topologyChanged && this.playing) {
      this.stop();
    }

    const ctx = this.ensureContext();
    await Promise.all(
      orderedSources.map(async (stem) => {
        const cached = this.buffers.get(stem.key);
        if (cached && cached.url === stem.previewUrl) {
          this.ensureBusGraph(stem.key);
          return;
        }
        const response = await this.fetchImpl(stem.previewUrl, { signal: controller.signal });
        if (!response.ok) {
          throw new Error(`Failed to fetch stem "${stem.label}" (HTTP ${response.status}).`);
        }
        const raw = await response.arrayBuffer();
        if (this.disposed || controller.signal.aborted) return;
        const decoded = await ctx.decodeAudioData(raw.slice(0));
        if (this.disposed || controller.signal.aborted) return;
        this.buffers.set(stem.key, { url: stem.previewUrl, buffer: decoded });
        this.ensureBusGraph(stem.key);
      }),
    );

    if (this.disposed || controller.signal.aborted) {
      return { loadedKeys: [], durationSec: 0 };
    }

    this.recomputeDuration();
    this.applyParams(this.lastConfigs, this.lastAbMode, this.lastLoudnessMatch);
    return { loadedKeys: Array.from(this.buffers.keys()), durationSec: this.durationSec };
  }

  applyParams(configs: StemBusConfig[], abMode: AbMode, loudnessMatch: boolean): { abCompensationDb: number } {
    this.lastConfigs = configs;
    this.lastAbMode = abMode;
    this.lastLoudnessMatch = loudnessMatch;

    // Restrict solo & A/B loudness compensation strictly to currently loaded/playable stems when loaded.
    const effectiveConfigs = this.buffers.size > 0
      ? configs.filter((cfg) => this.buffers.has(cfg.key))
      : configs;

    const { busLinearGains, busPans, abCompensationGain, abCompensationDb } = computeMixRouting(
      effectiveConfigs,
      abMode,
      loudnessMatch,
    );

    if (!this.ctx || this.disposed) {
      return { abCompensationDb };
    }
    const now = this.ctx.currentTime;
    const smoothSec = 0.004;

    if (this.masterGain) {
      if (typeof this.masterGain.gain.setTargetAtTime === "function") {
        this.masterGain.gain.setTargetAtTime(abCompensationGain, now, smoothSec);
      } else {
        this.masterGain.gain.value = abCompensationGain;
      }
    }

    for (const [key, nodes] of this.busNodes.entries()) {
      const targetGain = key in busLinearGains ? busLinearGains[key] : (abMode === "original" ? 1.0 : 0.0);
      const targetPan = key in busPans ? busPans[key] : 0.0;
      const { left: leftPanGain, right: rightPanGain } = computePanGains(targetPan);
      if (typeof nodes.gain.gain.setTargetAtTime === "function") {
        nodes.gain.gain.setTargetAtTime(targetGain, now, smoothSec);
      } else {
        nodes.gain.gain.value = targetGain;
      }
      if (nodes.leftGain && nodes.rightGain) {
        if (typeof nodes.leftGain.gain.setTargetAtTime === "function") {
          nodes.leftGain.gain.setTargetAtTime(leftPanGain, now, smoothSec);
          nodes.rightGain.gain.setTargetAtTime(rightPanGain, now, smoothSec);
        } else {
          nodes.leftGain.gain.value = leftPanGain;
          nodes.rightGain.gain.value = rightPanGain;
        }
      }
    }

    return { abCompensationDb };
  }

  async play(offsetSec?: number, onEnded?: () => void): Promise<void> {
    if (this.disposed || this.buffers.size === 0) return;
    const ctx = this.ensureContext();
    if (ctx.state === "suspended" && typeof ctx.resume === "function") {
      await ctx.resume();
    }
    this.stopSourcesOnly();
    this.recomputeDuration();

    const seek = clampNumber(
      offsetSec !== undefined ? offsetSec : this.startOffsetSec,
      0,
      Math.max(0, this.durationSec - 0.01),
    );
    this.onEndedCallback = onEnded ?? null;
    this.applyParams(this.lastConfigs, this.lastAbMode, this.lastLoudnessMatch);

    // Sample-accurate synchronized start across all N buses.
    const startAt = ctx.currentTime + 0.025;
    let watchedKey = "";
    let watchedDur = this.alignMode === "trim_shortest" ? Number.POSITIVE_INFINITY : -1;
    for (const [key, entry] of this.buffers.entries()) {
      const nodes = this.ensureBusGraph(key);
      const source = ctx.createBufferSource();
      source.buffer = entry.buffer;
      source.connect(nodes.gain);
      nodes.source = source;
      if (this.alignMode === "trim_shortest") {
        if (entry.buffer.duration > 0 && entry.buffer.duration < watchedDur) {
          watchedDur = entry.buffer.duration;
          watchedKey = key;
        }
      } else if (entry.buffer.duration > watchedDur) {
        watchedDur = entry.buffer.duration;
        watchedKey = key;
      }
    }

    const trimRemaining = this.alignMode === "trim_shortest" ? Math.max(0.001, this.durationSec - seek) : null;
    for (const [key, entry] of this.buffers.entries()) {
      const nodes = this.busNodes.get(key);
      if (!nodes?.source) continue;
      if (seek < entry.buffer.duration) {
        if (trimRemaining !== null) {
          nodes.source.start(startAt, seek, trimRemaining);
        } else {
          nodes.source.start(startAt, seek);
        }
      }
      if (key === watchedKey) {
        const watched = nodes.source;
        watched.onended = () => {
          if (nodes.source === watched && this.playing) {
            this.playing = false;
            this.startOffsetSec = 0;
            this.onEndedCallback?.();
          }
        };
      }
    }

    this.startedAtCtxTime = startAt;
    this.startOffsetSec = seek;
    this.playing = true;
  }

  pause(): number {
    const pos = this.getCurrentPositionSec();
    this.stopSourcesOnly();
    this.playing = false;
    this.startOffsetSec = pos;
    return pos;
  }

  stop(): void {
    this.stopSourcesOnly();
    this.playing = false;
    this.startOffsetSec = 0;
  }

  async seek(positionSec: number): Promise<void> {
    const clamped = clampNumber(positionSec, 0, this.durationSec);
    if (this.playing) {
      await this.play(clamped, this.onEndedCallback ?? undefined);
    } else {
      this.startOffsetSec = clamped;
    }
  }

  getCurrentPositionSec(): number {
    if (!this.playing || !this.ctx) {
      return this.startOffsetSec;
    }
    const elapsed = Math.max(0, this.ctx.currentTime - this.startedAtCtxTime);
    return clampNumber(this.startOffsetSec + elapsed, 0, this.durationSec);
  }

  readMeters(): MeterSnapshot {
    const busPeaks: Record<string, number> = {};
    for (const [key, nodes] of this.busNodes.entries()) {
      busPeaks[key] = this.playing ? this.sampleAnalyserPeak(nodes.analyser, nodes.meterBuf) : 0;
    }
    const masterPeak = this.playing ? this.sampleAnalyserPeak(this.masterAnalyser, this.masterMeterBuf) : 0;
    return {
      masterPeak,
      masterPeakDbfs: linearToDbfs(masterPeak),
      busPeaks,
      positionSec: this.getCurrentPositionSec(),
      durationSec: this.durationSec,
      playing: this.playing,
    };
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.abortController?.abort();
    this.abortController = null;
    this.stopSourcesOnly();
    for (const key of Array.from(this.busNodes.keys())) {
      this.teardownBus(key);
    }
    this.masterGain?.disconnect();
    this.masterAnalyser?.disconnect();
    this.masterGain = null;
    this.masterAnalyser = null;
    this.masterMeterBuf = null;
    this.buffers.clear();
    if (this.ctx) {
      const ctx = this.ctx;
      this.ctx = null;
      if (typeof ctx.close === "function") {
        void ctx.close().catch(() => {});
      }
    }
  }

  private sampleAnalyserPeak(analyser: AnalyserNode | null, buf: Float32Array<ArrayBuffer> | null): number {
    if (!analyser || !buf || typeof analyser.getFloatTimeDomainData !== "function") return 0;
    analyser.getFloatTimeDomainData(buf);
    let peak = 0;
    for (let i = 0; i < buf.length; i += 1) {
      const abs = Math.abs(buf[i]);
      if (abs > peak) peak = abs;
    }
    return clampNumber(peak, 0, 1);
  }

  private stopSourcesOnly(): void {
    for (const nodes of this.busNodes.values()) {
      if (nodes.source) {
        nodes.source.onended = null;
        try {
          nodes.source.stop();
        } catch {
          // Source may have already stopped or not started yet.
        }
        try {
          nodes.source.disconnect();
        } catch {
          // Ignore disconnect errors on ended nodes.
        }
        nodes.source = null;
      }
    }
  }

  private teardownBus(key: string): void {
    const nodes = this.busNodes.get(key);
    if (!nodes) return;
    if (nodes.source) {
      nodes.source.onended = null;
      try {
        nodes.source.stop();
      } catch {
        // ignore
      }
      try {
        nodes.source.disconnect();
      } catch {
        // ignore
      }
    }
    try {
      nodes.gain.disconnect();
      nodes.splitter?.disconnect();
      nodes.leftGain?.disconnect();
      nodes.rightGain?.disconnect();
      nodes.merger?.disconnect();
      nodes.analyser?.disconnect();
    } catch {
      // ignore
    }
    this.busNodes.delete(key);
  }
}
