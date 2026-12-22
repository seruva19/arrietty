/**
 * Live Mic audio recorder (offline PCM16 WAV encoder + latency-compensated upload)
 * and WebMIDI note recorder with optional quantization (`off | 1/8 | 1/16`).
 */

import { parseWebMidiMessage } from "./dawParityMath";
import type { DawMidiNote, DawTake } from "./dawProjectState";

export type MidiQuantizeMode = "off" | "1/8" | "1/16";

/** Encode mono or interleaved multi-channel float32 samples into a valid RIFF/WAVE PCM16 buffer. */
export function encodePcm16Wav(channels: Float32Array[], sampleRate: number): ArrayBuffer {
  const numChannels = Math.max(1, channels.length);
  const numFrames = channels[0]?.length ?? 0;
  const bytesPerSample = 2;
  const dataBytes = numFrames * numChannels * bytesPerSample;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  const writeStr = (offset: number, text: string) => {
    for (let i = 0; i < text.length; i++) {
      view.setUint8(offset + i, text.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM chunk size
  view.setUint16(20, 1, true); // PCM format
  view.setUint16(22, numChannels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * numChannels * bytesPerSample, true);
  view.setUint16(32, numChannels * bytesPerSample, true);
  view.setUint16(34, 16, true); // bits per sample
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < numFrames; i++) {
    for (let ch = 0; ch < numChannels; ch++) {
      const sample = Math.max(-1, Math.min(1, channels[ch][i] ?? 0));
      view.setInt16(offset, sample < 0 ? Math.round(sample * 0x8000) : Math.round(sample * 0x7fff), true);
      offset += 2;
    }
  }
  return buffer;
}

export function quantizeMidiNotes(
  notes: DawMidiNote[],
  bpm: number,
  mode: MidiQuantizeMode,
): DawMidiNote[] {
  if (mode === "off") return notes;
  const beatSec = 60.0 / Math.max(20, bpm);
  const step = mode === "1/8" ? beatSec * 0.5 : beatSec * 0.25;
  return notes.map((n) => ({
    ...n,
    start_sec: Math.max(0, Math.round(n.start_sec / step) * step),
    duration_sec: Math.max(step * 0.5, Math.round(n.duration_sec / step) * step),
  }));
}

export interface MicRecordingOptions {
  countInBars: 0 | 1 | 2;
  bpm: number;
  timeSigNum: number;
  monitor: boolean;
  userOffsetMs: number;
  onCountInTick?: (beatsLeft: number) => void;
}

export class DawMicRecorder {
  private stream: MediaStream | null = null;
  private ctx: AudioContext | null = null;
  private processor: ScriptProcessorNode | null = null;
  private chunks: Float32Array[] = [];
  private sampleRate = 48000;
  private recording = false;

  public async start(options: MicRecordingOptions): Promise<void> {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Microphone recording is unavailable in this browser context.");
    }
    // Disable browser speech processing to preserve raw studio tone
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });

    const Ctor = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    this.ctx = new Ctor();
    this.sampleRate = this.ctx.sampleRate;
    const totalCountInBeats = options.countInBars * Math.max(1, options.timeSigNum);
    const beatMs = (60.0 / Math.max(20, options.bpm)) * 1000;
    for (let left = totalCountInBeats; left > 0; left--) {
      options.onCountInTick?.(left);
      await new Promise((resolve) => window.setTimeout(resolve, beatMs));
    }
    options.onCountInTick?.(0);

    const src = this.ctx.createMediaStreamSource(this.stream);
    this.processor = this.ctx.createScriptProcessor(2048, 1, 1);
    this.chunks = [];
    this.recording = true;
    this.processor.onaudioprocess = (ev) => {
      if (!this.recording) return;
      const input = ev.inputBuffer.getChannelData(0);
      this.chunks.push(new Float32Array(input));
    };
    src.connect(this.processor);
    if (options.monitor) {
      src.connect(this.ctx.destination);
    }
    this.processor.connect(this.ctx.destination);
  }

  public stopAndEncode(userOffsetMs: number): { wavBuffer: ArrayBuffer; latencyMs: number; durationSec: number } {
    this.recording = false;
    const base = typeof this.ctx?.baseLatency === "number" ? this.ctx.baseLatency : 0;
    const out = typeof this.ctx?.outputLatency === "number" ? this.ctx.outputLatency : 0;
    const latencyMs = Math.max(0, (base + out) * 1000 + userOffsetMs);

    const totalLen = this.chunks.reduce((sum, c) => sum + c.length, 0);
    const merged = new Float32Array(totalLen);
    let pos = 0;
    for (const c of this.chunks) {
      merged.set(c, pos);
      pos += c.length;
    }

    this.processor?.disconnect();
    this.stream?.getTracks().forEach((t) => t.stop());
    if (this.ctx) {
      void this.ctx.close();
    }
    this.processor = null;
    this.stream = null;
    this.ctx = null;

    const wavBuffer = encodePcm16Wav([merged], this.sampleRate);
    return {
      wavBuffer,
      latencyMs,
      durationSec: totalLen / Math.max(1, this.sampleRate),
    };
  }
}

export async function uploadRecordedTake(
  slug: string,
  wavBuffer: ArrayBuffer,
  latencyMs: number,
  label = "Mic Take",
): Promise<DawTake> {
  const url = `/api/daw/projects/${encodeURIComponent(slug)}/takes/upload?latency_ms=${encodeURIComponent(
    latencyMs.toFixed(2),
  )}&label=${encodeURIComponent(label)}`;
  const resp = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "audio/wav" },
    body: wavBuffer,
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`Upload failed (${resp.status}): ${text}`);
  }
  return (await resp.json()) as DawTake;
}

export class DawWebMidiRecorder {
  private activeNotes = new Map<number, { startSec: number; velocity: number }>();
  private recorded: DawMidiNote[] = [];
  private startPerfMs = 0;
  private listening = false;
  private boundInputs: Array<{ input: { onmidimessage: unknown } }> = [];

  public async start(): Promise<string[]> {
    const nav = navigator as Navigator & {
      requestMIDIAccess?: () => Promise<{
        inputs: {
          forEach: (
            cb: (input: { name?: string | null; onmidimessage: ((ev: { data: Uint8Array | null }) => void) | null }) => void,
          ) => void;
        };
      }>;
    };
    if (!nav.requestMIDIAccess) {
      throw new Error("WebMIDI is not supported by this browser.");
    }
    const access = await nav.requestMIDIAccess();
    this.recorded = [];
    this.activeNotes.clear();
    this.startPerfMs = performance.now();
    this.listening = true;
    const names: string[] = [];

    access.inputs.forEach((input) => {
      names.push(input.name || "MIDI Input");
      input.onmidimessage = (ev) => {
        if (!this.listening || !ev.data) return;
        const msg = parseWebMidiMessage(ev.data);
        const nowSec = Math.max(0, (performance.now() - this.startPerfMs) / 1000);
        if (msg.kind === "note_on") {
          this.activeNotes.set(msg.pitch, { startSec: nowSec, velocity: msg.velocity });
        } else if (msg.kind === "note_off") {
          const open = this.activeNotes.get(msg.pitch);
          if (open) {
            this.activeNotes.delete(msg.pitch);
            this.recorded.push({
              pitch: msg.pitch,
              start_sec: open.startSec,
              duration_sec: Math.max(0.05, nowSec - open.startSec),
              velocity: open.velocity,
            });
          }
        }
      };
      this.boundInputs.push({ input });
    });
    return names;
  }

  public stop(bpm: number, quantize: MidiQuantizeMode): DawMidiNote[] {
    this.listening = false;
    const endSec = Math.max(0, (performance.now() - this.startPerfMs) / 1000);
    for (const [pitch, open] of this.activeNotes.entries()) {
      this.recorded.push({
        pitch,
        start_sec: open.startSec,
        duration_sec: Math.max(0.05, endSec - open.startSec),
        velocity: open.velocity,
      });
    }
    this.activeNotes.clear();
    for (const entry of this.boundInputs) {
      entry.input.onmidimessage = null;
    }
    this.boundInputs = [];
    const sorted = [...this.recorded].sort((a, b) => a.start_sec - b.start_sec || a.pitch - b.pitch);
    return quantizeMidiNotes(sorted, bpm, quantize);
  }
}
