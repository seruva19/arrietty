/**
 * A small Web Audio synthesiser for previewing a score: one oscillator voice per note shaped by the General MIDI
 * family of the track's program, and noise/sine drum voices on drum tracks. It is a sketch of the arrangement, not a
 * rendering of what any backend will produce.
 */
import { barTicks, beatTicks, noteEnd, ticksToSeconds, totalTicks, type Score } from "./score-model";

type Voice = { wave: OscillatorType; attack: number; decay: number; sustain: number; release: number; cutoff: number; gain: number };

const FAMILY_VOICES: Voice[] = [
  { wave: "triangle", attack: 0.004, decay: 0.6, sustain: 0.25, release: 0.25, cutoff: 5000, gain: 0.5 }, // piano
  { wave: "sine", attack: 0.002, decay: 0.8, sustain: 0.05, release: 0.4, cutoff: 8000, gain: 0.5 }, // chromatic perc
  { wave: "square", attack: 0.01, decay: 0.1, sustain: 0.8, release: 0.08, cutoff: 3000, gain: 0.22 }, // organ
  { wave: "sawtooth", attack: 0.003, decay: 0.5, sustain: 0.2, release: 0.2, cutoff: 2400, gain: 0.3 }, // guitar
  { wave: "sawtooth", attack: 0.005, decay: 0.3, sustain: 0.6, release: 0.1, cutoff: 900, gain: 0.45 }, // bass
  { wave: "sawtooth", attack: 0.09, decay: 0.2, sustain: 0.8, release: 0.3, cutoff: 3200, gain: 0.25 }, // strings
  { wave: "sawtooth", attack: 0.12, decay: 0.2, sustain: 0.8, release: 0.4, cutoff: 2800, gain: 0.22 }, // ensemble
  { wave: "sawtooth", attack: 0.03, decay: 0.2, sustain: 0.75, release: 0.12, cutoff: 2600, gain: 0.25 }, // brass
  { wave: "square", attack: 0.02, decay: 0.2, sustain: 0.7, release: 0.1, cutoff: 2200, gain: 0.22 }, // reed
  { wave: "sine", attack: 0.05, decay: 0.2, sustain: 0.8, release: 0.15, cutoff: 6000, gain: 0.45 }, // pipe
  { wave: "square", attack: 0.005, decay: 0.2, sustain: 0.7, release: 0.1, cutoff: 4000, gain: 0.2 }, // synth lead
  { wave: "sawtooth", attack: 0.3, decay: 0.4, sustain: 0.8, release: 0.6, cutoff: 1800, gain: 0.2 }, // synth pad
];
const DEFAULT_VOICE = FAMILY_VOICES[0];
const LOOKAHEAD_SECONDS = 0.15;
const TICK_MS = 25;

type AudioContextClass = typeof AudioContext;

function audioContextClass(): AudioContextClass | null {
  const scope = globalThis as unknown as { AudioContext?: AudioContextClass; webkitAudioContext?: AudioContextClass };
  return scope.AudioContext || scope.webkitAudioContext || null;
}

export type PlayOptions = {
  fromTick: number;
  toTick?: number;
  loop?: boolean;
  metronome?: boolean;
  muted?: ReadonlySet<number>;
  onEnd?: () => void;
};

type Scheduled = { tick: number; kind: "note" | "click"; pitch: number; duration: number; velocity: number; program: number; drum: boolean; accent?: boolean };

export class ScoreSynth {
  private context: AudioContext | null = null;
  private master: GainNode | null = null;
  private noise: AudioBuffer | null = null;
  private timer: ReturnType<typeof setInterval> | null = null;
  private events: Scheduled[] = [];
  private cursor = 0;
  private startTime = 0;
  private fromTick = 0;
  private toTick = 0;
  private score: Score | null = null;
  private options: PlayOptions | null = null;
  private live = new Set<AudioScheduledSourceNode>();

  static available(): boolean {
    return audioContextClass() !== null;
  }

  get playing(): boolean {
    return this.timer !== null;
  }

  private ensure(): AudioContext | null {
    if (this.context) return this.context;
    const Context = audioContextClass();
    if (!Context) return null;
    const context = new Context();
    const compressor = context.createDynamicsCompressor();
    const master = context.createGain();
    master.gain.value = 0.6;
    master.connect(compressor);
    compressor.connect(context.destination);
    this.context = context;
    this.master = master;
    return context;
  }

  /** The playhead position in ticks, looping when asked. */
  currentTick(): number {
    if (!this.context || !this.score || !this.timer) return this.fromTick;
    const elapsed = Math.max(0, this.context.currentTime - this.startTime);
    const ticks = this.fromTick + (elapsed * this.score.tempo * this.score.ppq) / 60;
    return ticks;
  }

  play(score: Score, options: PlayOptions): boolean {
    const context = this.ensure();
    if (!context) return false;
    this.stop(false);
    void context.resume?.();
    this.score = score;
    this.options = options;
    this.fromTick = Math.max(0, options.fromTick);
    this.toTick = Math.min(options.toTick ?? totalTicks(score), totalTicks(score));
    if (this.toTick <= this.fromTick) this.fromTick = 0;
    this.events = this.collect(score, options);
    this.cursor = 0;
    this.startTime = context.currentTime + 0.05;
    this.timer = setInterval(() => this.pump(), TICK_MS);
    this.pump();
    return true;
  }

  private collect(score: Score, options: PlayOptions): Scheduled[] {
    const events: Scheduled[] = [];
    score.tracks.forEach((track, index) => {
      if (options.muted?.has(index)) return;
      for (const note of track.notes) {
        if (noteEnd(note) <= this.fromTick || note.start >= this.toTick) continue;
        const start = Math.max(note.start, this.fromTick);
        events.push({ tick: start, kind: "note", pitch: note.pitch, duration: Math.min(noteEnd(note), this.toTick) - start, velocity: note.velocity, program: track.program, drum: track.drum });
      }
    });
    if (options.metronome) {
      const beat = beatTicks(score);
      for (let tick = Math.ceil(this.fromTick / beat) * beat; tick < this.toTick; tick += beat) {
        events.push({ tick, kind: "click", pitch: 0, duration: 0, velocity: 80, program: 0, drum: true, accent: tick % barTicks(score) === 0 });
      }
    }
    return events.sort((a, b) => a.tick - b.tick);
  }

  private pump(): void {
    const context = this.context;
    const score = this.score;
    if (!context || !score || !this.master) return;
    const now = context.currentTime;
    const horizonTick = this.fromTick + ((now + LOOKAHEAD_SECONDS - this.startTime) * score.tempo * score.ppq) / 60;
    while (this.cursor < this.events.length && this.events[this.cursor].tick <= horizonTick) {
      const event = this.events[this.cursor];
      const when = this.startTime + ticksToSeconds(score, event.tick - this.fromTick);
      if (event.kind === "click") this.click(when, Boolean(event.accent));
      else if (event.drum) this.drum(event.pitch, event.velocity, when);
      else this.tone(event.pitch, event.velocity, event.program, when, ticksToSeconds(score, event.duration));
      this.cursor += 1;
    }
    if (this.currentTick() >= this.toTick) {
      if (this.options?.loop) {
        const options = this.options;
        this.play(score, options);
      } else {
        const done = this.options?.onEnd;
        this.stop(false);
        done?.();
      }
    }
  }

  stop(silence = true): void {
    if (this.timer) clearInterval(this.timer);
    this.timer = null;
    if (silence && this.context) {
      const now = this.context.currentTime;
      this.live.forEach((node) => {
        try {
          node.stop(now + 0.02);
        } catch {
          /* already stopped */
        }
      });
      this.live.clear();
    }
  }

  /** A short blip when a note is drawn or dragged to a new pitch. */
  audition(pitch: number, program: number, drum: boolean, velocity = 90): void {
    const context = this.ensure();
    if (!context) return;
    void context.resume?.();
    const when = context.currentTime + 0.01;
    if (drum) this.drum(pitch, velocity, when);
    else this.tone(pitch, velocity, program, when, 0.18);
  }

  dispose(): void {
    this.stop();
    void this.context?.close?.();
    this.context = null;
    this.master = null;
  }

  private track(node: AudioScheduledSourceNode, stopAt: number): void {
    this.live.add(node);
    node.onended = () => this.live.delete(node);
    node.stop(stopAt);
  }

  private tone(pitch: number, velocity: number, program: number, when: number, seconds: number): void {
    const context = this.context!;
    const voice = FAMILY_VOICES[Math.floor(program / 8)] || DEFAULT_VOICE;
    const oscillator = context.createOscillator();
    oscillator.type = voice.wave;
    oscillator.frequency.value = 440 * 2 ** ((pitch - 69) / 12);
    const filter = context.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.value = voice.cutoff;
    const gain = context.createGain();
    const peak = voice.gain * (velocity / 127);
    const hold = Math.max(when + voice.attack, when + seconds);
    gain.gain.setValueAtTime(0.0001, when);
    gain.gain.linearRampToValueAtTime(peak, when + voice.attack);
    gain.gain.setTargetAtTime(peak * voice.sustain, when + voice.attack, voice.decay / 3);
    gain.gain.setTargetAtTime(0.0001, hold, voice.release / 3);
    oscillator.connect(filter).connect(gain).connect(this.master!);
    oscillator.start(when);
    this.track(oscillator, hold + voice.release + 0.05);
  }

  private noiseBuffer(): AudioBuffer {
    if (this.noise) return this.noise;
    const context = this.context!;
    const buffer = context.createBuffer(1, context.sampleRate, context.sampleRate);
    const data = buffer.getChannelData(0);
    let seed = 22_222;
    for (let i = 0; i < data.length; i += 1) {
      seed = (seed * 16_807) % 2_147_483_647;
      data[i] = (seed / 2_147_483_647) * 2 - 1;
    }
    this.noise = buffer;
    return buffer;
  }

  private burst(when: number, decay: number, peak: number, type: BiquadFilterType, frequency: number): void {
    const context = this.context!;
    const source = context.createBufferSource();
    source.buffer = this.noiseBuffer();
    const filter = context.createBiquadFilter();
    filter.type = type;
    filter.frequency.value = frequency;
    const gain = context.createGain();
    gain.gain.setValueAtTime(peak, when);
    gain.gain.exponentialRampToValueAtTime(0.0001, when + decay);
    source.connect(filter).connect(gain).connect(this.master!);
    source.start(when);
    this.track(source, when + decay + 0.02);
  }

  private sweep(when: number, from: number, to: number, decay: number, peak: number): void {
    const context = this.context!;
    const oscillator = context.createOscillator();
    oscillator.type = "sine";
    oscillator.frequency.setValueAtTime(from, when);
    oscillator.frequency.exponentialRampToValueAtTime(to, when + decay * 0.6);
    const gain = context.createGain();
    gain.gain.setValueAtTime(peak, when);
    gain.gain.exponentialRampToValueAtTime(0.0001, when + decay);
    oscillator.connect(gain).connect(this.master!);
    oscillator.start(when);
    this.track(oscillator, when + decay + 0.02);
  }

  private drum(pitch: number, velocity: number, when: number): void {
    const level = velocity / 127;
    if (pitch === 35 || pitch === 36) this.sweep(when, 150, 45, 0.32, 0.9 * level);
    else if (pitch === 38 || pitch === 40) {
      this.burst(when, 0.18, 0.5 * level, "highpass", 1200);
      this.sweep(when, 220, 160, 0.1, 0.3 * level);
    } else if (pitch === 39) this.burst(when, 0.12, 0.5 * level, "bandpass", 1500);
    else if (pitch === 42 || pitch === 44) this.burst(when, 0.05, 0.3 * level, "highpass", 7000);
    else if (pitch === 46) this.burst(when, 0.3, 0.3 * level, "highpass", 7000);
    else if ([49, 51, 52, 53, 55, 57, 59].includes(pitch)) this.burst(when, 0.9, 0.25 * level, "highpass", 5000);
    else if (pitch >= 41 && pitch <= 50) this.sweep(when, 80 + (pitch - 41) * 18, 60 + (pitch - 41) * 12, 0.28, 0.6 * level);
    else this.burst(when, 0.08, 0.3 * level, "bandpass", 2500);
  }

  private click(when: number, accent: boolean): void {
    const context = this.context!;
    const oscillator = context.createOscillator();
    oscillator.frequency.value = accent ? 1760 : 1320;
    const gain = context.createGain();
    gain.gain.setValueAtTime(accent ? 0.35 : 0.2, when);
    gain.gain.exponentialRampToValueAtTime(0.0001, when + 0.04);
    oscillator.connect(gain).connect(this.master!);
    oscillator.start(when);
    this.track(oscillator, when + 0.06);
  }
}
