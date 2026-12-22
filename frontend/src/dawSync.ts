/**
 * Offline WebMIDI (Clock 24 PPQN, Start/Stop/Continue, SPP, CC + MIDI Learn)
 * and strictly local 127.0.0.1 UDP OSC transport bridge controller.
 */

export const MIDI_CLOCK = 0xf8;
export const MIDI_START = 0xfa;
export const MIDI_CONTINUE = 0xfb;
export const MIDI_STOP = 0xfc;
export const MIDI_SPP = 0xf2;
export const MIDI_CC_STATUS_BASE = 0xb0;

export type MidiPortSummary = {
  id: string;
  name: string;
  manufacturer: string;
};

export type OscBridgeStatus = {
  enabled: boolean;
  host: string;
  listen_port: number;
  target_host: string;
  target_port: number;
  running: boolean;
  received_count: number;
  sent_count: number;
  last_message: { address: string; args: unknown[]; timestamp?: number } | null;
};

export type ParsedMidiEvent =
  | { kind: "clock" }
  | { kind: "start" }
  | { kind: "continue" }
  | { kind: "stop" }
  | { kind: "spp"; sixteenthBeats: number }
  | {
      kind: "cc";
      channel: number;
      cc: number;
      value: number;
      normalized: number;
      steeringScale: number;
    };

export function ccToSteeringScale(value: number): number {
  const clamped = Math.max(0, Math.min(127, Math.round(value)));
  const scaled = (clamped / 127) * 4 - 2;
  return Math.round(scaled * 100) / 100;
}

export function encodeMidiSpp(sixteenthBeats: number): Uint8Array {
  const clamped = Math.max(0, Math.min(16383, Math.floor(sixteenthBeats)));
  return new Uint8Array([MIDI_SPP, clamped & 0x7f, (clamped >> 7) & 0x7f]);
}

export function decodeMidiSpp(data: Uint8Array | number[]): number | null {
  if (!data || data.length < 3 || data[0] !== MIDI_SPP) return null;
  return (data[1] & 0x7f) | ((data[2] & 0x7f) << 7);
}

export function parseMidiMessage(data: Uint8Array | number[]): ParsedMidiEvent | null {
  if (!data || data.length === 0) return null;
  const status = data[0];
  if (status === MIDI_CLOCK) return { kind: "clock" };
  if (status === MIDI_START) return { kind: "start" };
  if (status === MIDI_CONTINUE) return { kind: "continue" };
  if (status === MIDI_STOP) return { kind: "stop" };
  if (status === MIDI_SPP) {
    const pos = decodeMidiSpp(data);
    return pos === null ? null : { kind: "spp", sixteenthBeats: pos };
  }
  if ((status & 0xf0) === MIDI_CC_STATUS_BASE && data.length >= 3) {
    const channel = (status & 0x0f) + 1;
    const cc = data[1] & 0x7f;
    const value = data[2] & 0x7f;
    return {
      kind: "cc",
      channel,
      cc,
      value,
      normalized: value / 127,
      steeringScale: ccToSteeringScale(value),
    };
  }
  return null;
}

export class BpmClockTracker {
  private timestamps: number[] = [];
  private readonly maxWindow = 24;

  reset(): void {
    this.timestamps = [];
  }

  pushTick(timestampMs: number): number | null {
    if (!Number.isFinite(timestampMs)) return null;
    if (this.timestamps.length > 0) {
      const delta = timestampMs - this.timestamps[this.timestamps.length - 1];
      if (delta <= 0 || delta > 500) {
        this.timestamps = [timestampMs];
        return null;
      }
    }
    this.timestamps.push(timestampMs);
    if (this.timestamps.length > this.maxWindow) {
      this.timestamps.shift();
    }
    if (this.timestamps.length < 4) return null;
    const totalMs = this.timestamps[this.timestamps.length - 1] - this.timestamps[0];
    if (totalMs <= 0) return null;
    const avgTickMs = totalMs / (this.timestamps.length - 1);
    const bpm = 60_000 / (avgTickMs * 24);
    if (bpm < 20 || bpm > 300) return null;
    return Math.round(bpm * 10) / 10;
  }
}

export type MidiLearnTarget = {
  targetId: string;
  label: string;
  onBound: (cc: number, channel: number) => void;
};

export type DawSyncState = {
  bpm: number;
  transport: "stopped" | "playing";
  sppSixteenths: number;
  midiSupported: boolean;
  midiConnected: boolean;
  midiError: string | null;
  midiInputs: MidiPortSummary[];
  midiOutputs: MidiPortSummary[];
  selectedInputId: string;
  selectedOutputId: string;
  sendClock: boolean;
  midiLearnTarget: { targetId: string; label: string } | null;
  lastCcEvent: { channel: number; cc: number; value: number; steeringScale: number } | null;
  oscStatus: OscBridgeStatus | null;
  oscError: string | null;
};

type MidiInputLike = {
  id: string;
  name?: string | null;
  manufacturer?: string | null;
  onmidimessage: ((event: { data: Uint8Array | null; timeStamp?: number }) => void) | null;
};

type MidiOutputLike = {
  id: string;
  name?: string | null;
  manufacturer?: string | null;
  send: (data: number[] | Uint8Array) => void;
};

type MidiAccessLike = {
  inputs: ReadonlyMap<string, MidiInputLike>;
  outputs: ReadonlyMap<string, MidiOutputLike>;
  onstatechange: (() => void) | null;
};

type StateListener = (state: DawSyncState) => void;
type CcListener = (value: number, steeringScale: number, channel: number) => void;

export class DawSyncController {
  private state: DawSyncState;
  private listeners = new Set<StateListener>();
  private ccListeners = new Map<number, Set<CcListener>>();
  private learnTarget: MidiLearnTarget | null = null;
  private midiAccess: MidiAccessLike | null = null;
  private boundInput: MidiInputLike | null = null;
  private clockTracker = new BpmClockTracker();
  private clockTimer: ReturnType<typeof setInterval> | null = null;

  constructor() {
    const midiSupported = typeof navigator !== "undefined" && typeof (navigator as { requestMIDIAccess?: unknown }).requestMIDIAccess === "function";
    this.state = {
      bpm: 120,
      transport: "stopped",
      sppSixteenths: 0,
      midiSupported,
      midiConnected: false,
      midiError: null,
      midiInputs: [],
      midiOutputs: [],
      selectedInputId: "",
      selectedOutputId: "",
      sendClock: false,
      midiLearnTarget: null,
      lastCcEvent: null,
      oscStatus: null,
      oscError: null,
    };
  }

  getState(): DawSyncState {
    return this.state;
  }

  subscribe(listener: StateListener): () => void {
    this.listeners.add(listener);
    listener(this.state);
    return () => {
      this.listeners.delete(listener);
    };
  }

  private emit(patch: Partial<DawSyncState>): void {
    this.state = { ...this.state, ...patch };
    for (const listener of this.listeners) {
      listener(this.state);
    }
  }

  setBpm(bpm: number): void {
    if (!Number.isFinite(bpm)) return;
    const clamped = Math.max(20, Math.min(300, Math.round(bpm * 10) / 10));
    this.emit({ bpm: clamped });
    if (this.state.sendClock && this.state.transport === "playing") {
      this.restartClockTimer();
    }
  }

  async connectWebMidi(): Promise<boolean> {
    const nav =
      typeof navigator !== "undefined"
        ? (navigator as unknown as { requestMIDIAccess?: (opts?: { sysex?: boolean }) => Promise<MidiAccessLike> })
        : null;
    if (!nav || typeof nav.requestMIDIAccess !== "function") {
      this.emit({
        midiSupported: false,
        midiConnected: false,
        midiError: "WebMIDI is unavailable in this browser. Local OSC sync still works.",
      });
      return false;
    }
    try {
      const access = await nav.requestMIDIAccess({ sysex: false });
      this.midiAccess = access;
      access.onstatechange = () => this.refreshMidiPorts();
      this.emit({ midiSupported: true, midiConnected: true, midiError: null });
      this.refreshMidiPorts();
      return true;
    } catch (err) {
      this.emit({
        midiConnected: false,
        midiError: err instanceof Error ? err.message : "Could not open WebMIDI access.",
      });
      return false;
    }
  }

  refreshMidiPorts(): void {
    if (!this.midiAccess) return;
    const inputs: MidiPortSummary[] = [];
    const outputs: MidiPortSummary[] = [];
    this.midiAccess.inputs.forEach((port) => {
      inputs.push({ id: port.id, name: port.name || port.id, manufacturer: port.manufacturer || "" });
    });
    this.midiAccess.outputs.forEach((port) => {
      outputs.push({ id: port.id, name: port.name || port.id, manufacturer: port.manufacturer || "" });
    });
    const nextIn = inputs.some((p) => p.id === this.state.selectedInputId)
      ? this.state.selectedInputId
      : inputs[0]?.id || "";
    const nextOut = outputs.some((p) => p.id === this.state.selectedOutputId)
      ? this.state.selectedOutputId
      : outputs[0]?.id || "";
    this.emit({ midiInputs: inputs, midiOutputs: outputs, selectedInputId: nextIn, selectedOutputId: nextOut });
    this.bindMidiInput(nextIn);
  }

  selectInput(portId: string): void {
    this.emit({ selectedInputId: portId });
    this.bindMidiInput(portId);
  }

  selectOutput(portId: string): void {
    this.emit({ selectedOutputId: portId });
  }

  private bindMidiInput(portId: string): void {
    if (this.boundInput) {
      this.boundInput.onmidimessage = null;
      this.boundInput = null;
    }
    if (!this.midiAccess || !portId) return;
    const port = this.midiAccess.inputs.get(portId);
    if (!port) return;
    this.boundInput = port;
    port.onmidimessage = (event) => {
      if (!event.data) return;
      this.handleMidiBytes(event.data, event.timeStamp ?? performance.now());
    };
  }

  handleMidiBytes(data: Uint8Array | number[], timestampMs = Date.now()): void {
    const parsed = parseMidiMessage(data);
    if (!parsed) return;
    switch (parsed.kind) {
      case "clock": {
        const estimated = this.clockTracker.pushTick(timestampMs);
        if (estimated !== null && estimated !== this.state.bpm) {
          this.emit({ bpm: estimated });
        }
        break;
      }
      case "start":
        this.clockTracker.reset();
        this.emit({ transport: "playing", sppSixteenths: 0 });
        break;
      case "continue":
        this.emit({ transport: "playing" });
        break;
      case "stop":
        this.emit({ transport: "stopped" });
        break;
      case "spp":
        this.emit({ sppSixteenths: parsed.sixteenthBeats });
        break;
      case "cc": {
        this.emit({
          lastCcEvent: {
            channel: parsed.channel,
            cc: parsed.cc,
            value: parsed.value,
            steeringScale: parsed.steeringScale,
          },
        });
        if (this.learnTarget) {
          const target = this.learnTarget;
          this.learnTarget = null;
          this.emit({ midiLearnTarget: null });
          target.onBound(parsed.cc, parsed.channel);
        }
        const subs = this.ccListeners.get(parsed.cc);
        if (subs) {
          for (const fn of subs) {
            fn(parsed.value, parsed.steeringScale, parsed.channel);
          }
        }
        break;
      }
    }
  }

  armMidiLearn(target: MidiLearnTarget): void {
    this.learnTarget = target;
    this.emit({ midiLearnTarget: { targetId: target.targetId, label: target.label } });
  }

  cancelMidiLearn(): void {
    this.learnTarget = null;
    this.emit({ midiLearnTarget: null });
  }

  subscribeCc(cc: number, listener: CcListener): () => void {
    let set = this.ccListeners.get(cc);
    if (!set) {
      set = new Set<CcListener>();
      this.ccListeners.set(cc, set);
    }
    set.add(listener);
    return () => {
      set?.delete(listener);
      if (set && set.size === 0) {
        this.ccListeners.delete(cc);
      }
    };
  }

  private getActiveOutput(): MidiOutputLike | null {
    if (!this.midiAccess || !this.state.selectedOutputId) return null;
    return this.midiAccess.outputs.get(this.state.selectedOutputId) || null;
  }

  sendMidiTransport(kind: "start" | "stop" | "continue", sppSixteenths?: number): void {
    const out = this.getActiveOutput();
    if (typeof sppSixteenths === "number") {
      out?.send(encodeMidiSpp(sppSixteenths));
      this.emit({ sppSixteenths });
    }
    if (kind === "start") {
      out?.send(new Uint8Array([MIDI_START]));
      this.emit({ transport: "playing", sppSixteenths: sppSixteenths ?? 0 });
      if (this.state.sendClock) this.restartClockTimer();
    } else if (kind === "continue") {
      out?.send(new Uint8Array([MIDI_CONTINUE]));
      this.emit({ transport: "playing" });
      if (this.state.sendClock) this.restartClockTimer();
    } else {
      out?.send(new Uint8Array([MIDI_STOP]));
      this.stopClockTimer();
      this.emit({ transport: "stopped" });
    }
  }

  setSendClock(enabled: boolean): void {
    this.emit({ sendClock: enabled });
    if (enabled && this.state.transport === "playing") {
      this.restartClockTimer();
    } else {
      this.stopClockTimer();
    }
  }

  private restartClockTimer(): void {
    this.stopClockTimer();
    const intervalMs = Math.max(5, 60_000 / (this.state.bpm * 24));
    this.clockTimer = setInterval(() => {
      this.getActiveOutput()?.send(new Uint8Array([MIDI_CLOCK]));
    }, intervalMs);
  }

  private stopClockTimer(): void {
    if (this.clockTimer !== null) {
      clearInterval(this.clockTimer);
      this.clockTimer = null;
    }
  }

  async refreshOscStatus(): Promise<OscBridgeStatus | null> {
    try {
      const response = await fetch("/api/studio/daw-sync/status");
      const data = await response.json();
      if (!response.ok) {
        this.emit({ oscError: data?.error?.message || `OSC status failed (${response.status})` });
        return null;
      }
      this.emit({ oscStatus: data as OscBridgeStatus, oscError: null });
      return data as OscBridgeStatus;
    } catch (err) {
      this.emit({ oscError: err instanceof Error ? err.message : "Could not reach OSC bridge." });
      return null;
    }
  }

  async enableOsc(listenPort?: number, targetPort?: number): Promise<OscBridgeStatus | null> {
    try {
      const response = await fetch("/api/studio/daw-sync/osc/enable", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          host: "127.0.0.1",
          target_host: "127.0.0.1",
          ...(listenPort != null ? { listen_port: listenPort } : {}),
          ...(targetPort != null ? { target_port: targetPort } : {}),
        }),
      });
      const data = await response.json();
      if (!response.ok) {
        this.emit({ oscError: data?.error?.message || `OSC enable failed (${response.status})` });
        return null;
      }
      this.emit({ oscStatus: data as OscBridgeStatus, oscError: null });
      return data as OscBridgeStatus;
    } catch (err) {
      this.emit({ oscError: err instanceof Error ? err.message : "Could not enable OSC bridge." });
      return null;
    }
  }

  async disableOsc(): Promise<OscBridgeStatus | null> {
    try {
      const response = await fetch("/api/studio/daw-sync/osc/disable", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({}),
      });
      const data = await response.json();
      if (!response.ok) {
        this.emit({ oscError: data?.error?.message || `OSC disable failed (${response.status})` });
        return null;
      }
      this.emit({ oscStatus: data as OscBridgeStatus, oscError: null });
      return data as OscBridgeStatus;
    } catch (err) {
      this.emit({ oscError: err instanceof Error ? err.message : "Could not disable OSC bridge." });
      return null;
    }
  }

  async sendOsc(address: string, args: unknown[] = []): Promise<boolean> {
    try {
      const response = await fetch("/api/studio/daw-sync/osc/send", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ address, args }),
      });
      const data = await response.json();
      if (!response.ok) {
        this.emit({ oscError: data?.error?.message || `OSC send failed (${response.status})` });
        return false;
      }
      if (data?.status) {
        this.emit({ oscStatus: data.status as OscBridgeStatus, oscError: null });
      }
      return true;
    } catch (err) {
      this.emit({ oscError: err instanceof Error ? err.message : "Could not send OSC message." });
      return false;
    }
  }
}

export const dawSyncController = new DawSyncController();
