/**
 * Multi-track WebAudio playback engine for Arrietty Arrange (`arrietty.daw.v1`).
 *
 * Parity invariants:
 * - Reuses `computePanGains`, `dbToLinear`, `linearToDbfs` from `../webAudioStemMixer`.
 * - Uses `ChannelSplitterNode(2)` + 2 `GainNode`s + `ChannelMergerNode(2)` for exact
 *   stereo balance pan (NEVER `StereoPannerNode`).
 * - Per-track 3-band `BiquadFilterNode` + `DynamicsCompressorNode`.
 * - Shared procedural stereo `ConvolverNode` reverb (loaded via `/api/daw/reverb-ir` with
 *   deterministic offline fallback) + BPM-synced `DelayNode` with HPF feedback.
 * - Automation curves pre-sampled in dB domain at 100 Hz control rate (`setValueCurveAtTime`).
 * - Synchronized inline MIDI note playback.
 */

import { computePanGains, dbToLinear, linearToDbfs } from "../webAudioStemMixer";
import { dbToLinearMuted, evalAutomationCurve } from "./dawParityMath";
import type { DawProjectDocument, DawTrack } from "./dawProjectState";

const AUTOMATION_CONTROL_HZ = 100;

interface ActivePlaybackNodes {
  sources: AudioScheduledSourceNode[];
  nodes: AudioNode[];
  masterAnalyser: AnalyserNode | null;
}

export interface DawMeterSnapshot {
  masterPeakDbfs: number;
  playheadSec: number;
  playing: boolean;
}

function buildFallbackReverbIr(ctx: AudioContext, decaySec: number): AudioBuffer {
  const sr = ctx.sampleRate;
  const clamped = Math.max(0.1, Math.min(8.0, decaySec));
  const length = Math.max(64, Math.round(Math.min(clamped * 1.5, 8.0) * sr));
  const buffer = ctx.createBuffer(2, length, sr);
  // Deterministic Mulberry32 PRNG for zero external asset dependency
  let seed = 20260601;
  const nextRand = () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296 - 0.5;
  };
  // Match Python generate_reverb_ir: 4 ms Hann onset + 1-pole ~4.5 kHz LPF damping + unit-L2 per channel
  const onsetN = Math.min(length, Math.max(2, Math.round(0.004 * sr)));
  const cutoff = Math.min(4500.0, 0.42 * sr);
  const rc = 1.0 / (2.0 * Math.PI * cutoff);
  const dt = 1.0 / sr;
  const alpha = dt / (rc + dt);
  for (let ch = 0; ch < 2; ch++) {
    const data = buffer.getChannelData(ch);
    let lpState = 0;
    let sumSq = 0;
    for (let i = 0; i < length; i++) {
      const t = i / sr;
      let env = Math.exp((-6.907755278982137 * t) / clamped);
      if (i < onsetN) {
        env *= 0.5 * (1.0 - Math.cos((Math.PI * i) / Math.max(1, onsetN - 1)));
      }
      const raw = nextRand() * env;
      lpState = lpState + alpha * (raw - lpState);
      data[i] = lpState;
      sumSq += lpState * lpState;
    }
    const l2 = Math.sqrt(sumSq);
    if (l2 > 1e-12) {
      for (let i = 0; i < length; i++) {
        data[i] /= l2;
      }
    }
  }
  return buffer;
}

export class DawAudioEngine {
  private ctx: AudioContext | null = null;
  private bufferCache = new Map<string, AudioBuffer>();
  private active: ActivePlaybackNodes | null = null;
  private startCtxTime = 0;
  private startOffsetSec = 0;
  private playing = false;
  private meterScratch = new Float32Array(256);

  private ensureContext(): AudioContext {
    if (!this.ctx) {
      const Ctor = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.ctx = new Ctor();
    }
    return this.ctx;
  }

  public getOutputLatencyMs(): number {
    if (!this.ctx) return 0;
    const base = typeof this.ctx.baseLatency === "number" ? this.ctx.baseLatency : 0;
    const out = typeof this.ctx.outputLatency === "number" ? this.ctx.outputLatency : 0;
    return Math.max(0, (base + out) * 1000);
  }

  public isPlaying(): boolean {
    return this.playing;
  }

  public getCurrentPlayheadSec(): number {
    if (!this.playing || !this.ctx) return this.startOffsetSec;
    return Math.max(0, this.startOffsetSec + (this.ctx.currentTime - this.startCtxTime));
  }

  public getMeterSnapshot(): DawMeterSnapshot {
    let peak = 0;
    if (this.playing && this.active?.masterAnalyser) {
      this.active.masterAnalyser.getFloatTimeDomainData(this.meterScratch);
      for (let i = 0; i < this.meterScratch.length; i++) {
        const a = Math.abs(this.meterScratch[i]);
        if (a > peak) peak = a;
      }
    }
    return {
      masterPeakDbfs: linearToDbfs(peak),
      playheadSec: this.getCurrentPlayheadSec(),
      playing: this.playing,
    };
  }

  private async loadAudioBuffer(url: string): Promise<AudioBuffer | null> {
    const cached = this.bufferCache.get(url);
    if (cached) return cached;
    try {
      const resp = await fetch(url);
      if (!resp.ok) return null;
      const arr = await resp.arrayBuffer();
      const ctx = this.ensureContext();
      const decoded = await ctx.decodeAudioData(arr);
      this.bufferCache.set(url, decoded);
      return decoded;
    } catch {
      return null;
    }
  }

  private async loadReverbIr(decaySec: number): Promise<AudioBuffer> {
    const ctx = this.ensureContext();
    const key = `__reverb_ir_${decaySec.toFixed(2)}_${ctx.sampleRate}`;
    const cached = this.bufferCache.get(key);
    if (cached) return cached;
    const url = `/api/daw/reverb-ir?decay_sec=${encodeURIComponent(decaySec.toFixed(3))}&sr=${ctx.sampleRate}`;
    const fetched = await this.loadAudioBuffer(url);
    if (fetched) {
      this.bufferCache.set(key, fetched);
      return fetched;
    }
    const fallback = buildFallbackReverbIr(ctx, decaySec);
    this.bufferCache.set(key, fallback);
    return fallback;
  }

  private scheduleLinearCurveFromDbLane(
    param: AudioParam,
    points: ReadonlyArray<readonly [number, number]>,
    fromSec: number,
    durationSec: number,
    whenCtx: number,
  ): void {
    const samples = Math.max(2, Math.ceil(durationSec * AUTOMATION_CONTROL_HZ) + 1);
    const curve = new Float32Array(samples);
    for (let i = 0; i < samples; i++) {
      const t = fromSec + (i / (samples - 1)) * durationSec;
      curve[i] = dbToLinearMuted(evalAutomationCurve(points, t));
    }
    param.setValueCurveAtTime(curve, whenCtx, Math.max(0.01, durationSec));
  }

  private createStereoBalancePanNode(
    ctx: AudioContext,
    pan: number,
  ): { input: GainNode; output: ChannelMergerNode; leftGain: GainNode; rightGain: GainNode } {
    const input = ctx.createGain();
    const splitter = ctx.createChannelSplitter(2);
    const leftGain = ctx.createGain();
    const rightGain = ctx.createGain();
    const merger = ctx.createChannelMerger(2);
    const { left, right } = computePanGains(pan);
    leftGain.gain.value = left;
    rightGain.gain.value = right;
    input.connect(splitter);
    splitter.connect(leftGain, 0);
    splitter.connect(rightGain, 1);
    leftGain.connect(merger, 0, 0);
    rightGain.connect(merger, 0, 1);
    return { input, output: merger, leftGain, rightGain };
  }

  private attachChannelStrip(ctx: AudioContext, track: DawTrack, input: AudioNode): AudioNode {
    let tail: AudioNode = input;
    const strip = track.channel_strip;
    const nyqCap = 0.45 * ctx.sampleRate;

    if (Math.abs(strip.eq_low_db) > 1e-3) {
      const low = ctx.createBiquadFilter();
      low.type = "lowshelf";
      low.frequency.value = Math.min(120, nyqCap);
      low.gain.value = strip.eq_low_db;
      tail.connect(low);
      tail = low;
    }
    if (Math.abs(strip.eq_mid_db) > 1e-3) {
      const mid = ctx.createBiquadFilter();
      mid.type = "peaking";
      mid.frequency.value = Math.min(1200, nyqCap);
      mid.Q.value = 1.0;
      mid.gain.value = strip.eq_mid_db;
      tail.connect(mid);
      tail = mid;
    }
    if (Math.abs(strip.eq_high_db) > 1e-3) {
      const high = ctx.createBiquadFilter();
      high.type = "highshelf";
      high.frequency.value = Math.min(8000, nyqCap);
      high.gain.value = strip.eq_high_db;
      tail.connect(high);
      tail = high;
    }
    if (strip.comp_ratio > 1.0) {
      const comp = ctx.createDynamicsCompressor();
      comp.threshold.value = strip.comp_threshold_db;
      comp.ratio.value = strip.comp_ratio;
      comp.knee.value = 6.0;
      comp.attack.value = 0.01;
      comp.release.value = 0.12;
      tail.connect(comp);
      tail = comp;
    }
    return tail;
  }

  public async play(doc: DawProjectDocument, fromSec = 0): Promise<void> {
    this.stop();
    const ctx = this.ensureContext();
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    const sources: AudioScheduledSourceNode[] = [];
    const nodes: AudioNode[] = [];

    const masterGain = ctx.createGain();
    masterGain.gain.value = dbToLinearMuted(doc.master_gain_db);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    masterGain.connect(analyser);
    analyser.connect(ctx.destination);
    nodes.push(masterGain, analyser);

    // Shared Reverb Send Bus (raw unit-L2 convolution matching Python fftconvolve)
    const reverbSum = ctx.createGain();
    const convolver = ctx.createConvolver();
    convolver.normalize = false;
    convolver.buffer = await this.loadReverbIr(doc.reverb_decay_sec);
    reverbSum.connect(convolver);
    const revRetTrack = doc.tracks.find((t) => t.kind === "send_return" && t.send_bus === "reverb");
    const reverbOutGain = ctx.createGain();
    reverbOutGain.gain.value = revRetTrack?.mute ? 0 : dbToLinearMuted(revRetTrack?.gain_db ?? 0);
    convolver.connect(reverbOutGain);
    reverbOutGain.connect(masterGain);
    nodes.push(reverbSum, convolver, reverbOutGain);

    // Shared BPM-synced Delay Send Bus with 150 Hz feedback HPF
    const delaySum = ctx.createGain();
    const delaySec = Math.max(0.01, Math.min(4.0, (60.0 / doc.bpm) * doc.delay_subdivision));
    const delayNode = ctx.createDelay(4.5);
    delayNode.delayTime.value = delaySec;
    const delayHpf = ctx.createBiquadFilter();
    delayHpf.type = "highpass";
    delayHpf.frequency.value = Math.min(150, 0.4 * ctx.sampleRate);
    const delayFb = ctx.createGain();
    delayFb.gain.value = Math.max(0, Math.min(0.85, doc.delay_feedback));
    const delRetTrack = doc.tracks.find((t) => t.kind === "send_return" && t.send_bus === "delay");
    const delayOutGain = ctx.createGain();
    delayOutGain.gain.value = delRetTrack?.mute ? 0 : dbToLinearMuted(delRetTrack?.gain_db ?? 0);

    delaySum.connect(delayNode);
    delayNode.connect(delayHpf);
    delayHpf.connect(delayFb);
    delayFb.connect(delayNode);
    delayNode.connect(delayOutGain);
    delayOutGain.connect(masterGain);
    nodes.push(delaySum, delayNode, delayHpf, delayFb, delayOutGain);

    const contentTracks = doc.tracks.filter((t) => t.kind === "audio" || t.kind === "midi");
    const anySolo = contentTracks.some((t) => t.solo);
    const whenStart = ctx.currentTime + 0.04;
    let maxEnd = fromSec + 1.0;

    for (const track of contentTracks) {
      const audible = anySolo ? track.solo : !track.mute;
      if (!audible) continue;

      const trackSum = ctx.createGain();
      const postStrip = this.attachChannelStrip(ctx, track, trackSum);

      const faderGain = ctx.createGain();
      const sign = track.invert_phase ? -1 : 1;
      const volLane = track.automation_lanes.find((l) => l.param_id === "volume");
      const trackEnd = track.clips.reduce((acc, c) => Math.max(acc, c.start_sec + c.duration_sec), fromSec + 1.0);
      if (trackEnd > maxEnd) maxEnd = trackEnd;

      if (volLane && volLane.points.length > 0 && !track.invert_phase) {
        this.scheduleLinearCurveFromDbLane(faderGain.gain, volLane.points, fromSec, Math.max(0.1, trackEnd - fromSec), whenStart);
      } else {
        faderGain.gain.value = sign * dbToLinearMuted(track.gain_db);
      }
      postStrip.connect(faderGain);

      // Post-fader sends
      const revSendGain = ctx.createGain();
      revSendGain.gain.value = dbToLinearMuted(track.sends.reverb_db);
      faderGain.connect(revSendGain);
      revSendGain.connect(reverbSum);

      const delSendGain = ctx.createGain();
      delSendGain.gain.value = dbToLinearMuted(track.sends.delay_db);
      faderGain.connect(delSendGain);
      delSendGain.connect(delaySum);

      // Exact Stereo Balance Pan (ChannelSplitter + 2 GainNodes + ChannelMerger)
      const panner = this.createStereoBalancePanNode(ctx, track.pan);
      faderGain.connect(panner.input);
      panner.output.connect(masterGain);
      nodes.push(trackSum, faderGain, revSendGain, delSendGain, panner.input, panner.output);

      for (const clip of track.clips) {
        const clipEnd = clip.start_sec + clip.duration_sec;
        if (clipEnd <= fromSec) continue;
        const activeTake = clip.takes.find((tk) => tk.id === clip.active_take_id);
        if (!activeTake) continue;

        if (clip.kind === "audio" && activeTake.audio_path) {
          const mediaRel = activeTake.audio_path.replace(/^\/+/, "");
          const url = `/api/daw/projects/${encodeURIComponent(doc.slug)}/media/${mediaRel}`;
          const buf = await this.loadAudioBuffer(url);
          if (!buf) continue;
          const src = ctx.createBufferSource();
          src.buffer = buf;
          const clipGain = ctx.createGain();
          const baseClipLin = clip.gain_db <= -59.5 ? 0 : dbToLinear(clip.gain_db);
          clipGain.gain.value = baseClipLin;
          src.connect(clipGain);
          clipGain.connect(trackSum);

          const skip = Math.max(0, fromSec - clip.start_sec);
          const playWhen = whenStart + Math.max(0, clip.start_sec - fromSec);
          const playOffset = clip.offset_sec + skip;
          const playDur = Math.max(0.005, clip.duration_sec - skip);
          src.start(playWhen, playOffset, playDur);
          sources.push(src);
        } else if (clip.kind === "midi" && activeTake.notes.length > 0) {
          for (const note of activeTake.notes) {
            const noteStartAbs = clip.start_sec + note.start_sec - clip.offset_sec;
            const noteEndAbs = noteStartAbs + note.duration_sec;
            if (noteEndAbs <= fromSec || noteStartAbs >= clipEnd) continue;
            const osc = ctx.createOscillator();
            osc.type = "triangle";
            osc.frequency.value = 440 * Math.pow(2, (note.pitch - 69) / 12);
            const env = ctx.createGain();
            const amp = 0.18 * Math.max(0, Math.min(1, note.velocity / 127));
            const t0 = whenStart + Math.max(0, noteStartAbs - fromSec);
            const dur = Math.max(0.02, Math.min(noteEndAbs, clipEnd) - Math.max(noteStartAbs, fromSec));
            env.gain.setValueAtTime(0.0001, t0);
            env.gain.linearRampToValueAtTime(amp, t0 + Math.min(0.01, dur * 0.25));
            env.gain.setValueAtTime(amp, t0 + Math.max(0.01, dur - 0.02));
            env.gain.linearRampToValueAtTime(0.0001, t0 + dur);
            osc.connect(env);
            env.connect(trackSum);
            osc.start(t0);
            osc.stop(t0 + dur + 0.01);
            sources.push(osc);
          }
        }
      }
    }

    this.active = { sources, nodes, masterAnalyser: analyser };
    this.startCtxTime = whenStart;
    this.startOffsetSec = fromSec;
    this.playing = true;
  }

  public stop(): void {
    if (this.active) {
      for (const src of this.active.sources) {
        try {
          src.stop();
          src.disconnect();
        } catch {
          // Ignore already stopped sources
        }
      }
      for (const node of this.active.nodes) {
        try {
          node.disconnect();
        } catch {
          // Ignore disconnect errors
        }
      }
      this.active = null;
    }
    this.playing = false;
  }

  public dispose(): void {
    this.stop();
    if (this.ctx) {
      void this.ctx.close();
      this.ctx = null;
    }
    this.bufferCache.clear();
  }
}
