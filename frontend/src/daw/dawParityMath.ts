/**
 * DAW dry parity math, WebMIDI parsing, and keyboard shortcut target guards.
 * Numerically matches `src/arrietty/daw_render.py` and `daw_parity_golden.json` (tol <= 1e-6).
 */

const MUTE_FLOOR_DB = -59.5;

function roundHalfToEven(x: number): number {
  const floorVal = Math.floor(x);
  const frac = x - floorVal;
  if (frac > 0.5) return floorVal + 1;
  if (frac < 0.5) return floorVal;
  // Exact 0.5 tie -> round to even (matches Python's round())
  return Math.abs(floorVal) % 2 === 0 ? floorVal : floorVal + 1;
}

export function secToFrames(sec: number, sr: number): number {
  if (!Number.isFinite(sec) || !Number.isFinite(sr) || sr <= 0) {
    throw new Error(`Invalid secToFrames(${sec}, ${sr})`);
  }
  const result = roundHalfToEven(sec * sr);
  return Object.is(result, -0) ? 0 : result;
}

export function dbToLinearMuted(db: number): number {
  if (!Number.isFinite(db) || db <= MUTE_FLOOR_DB) {
    return 0.0;
  }
  return Math.pow(10.0, db / 20.0);
}

export function hannFadeIn(n: number): number[] {
  const count = Math.trunc(n);
  if (count <= 0) return [];
  if (count === 1) return [0.0];
  const out: number[] = new Array(count);
  const denom = count - 1;
  for (let i = 0; i < count; i++) {
    out[i] = 0.5 * (1.0 - Math.cos((Math.PI * i) / denom));
  }
  return out;
}

export function hannFadeOut(n: number): number[] {
  const count = Math.trunc(n);
  if (count <= 0) return [];
  if (count === 1) return [0.0];
  const out: number[] = new Array(count);
  const denom = count - 1;
  for (let i = 0; i < count; i++) {
    out[i] = 0.5 * (1.0 + Math.cos((Math.PI * i) / denom));
  }
  return out;
}

export function evalAutomationCurve(
  points: ReadonlyArray<readonly [number, number]>,
  querySec: number,
): number {
  if (points.length === 0) {
    throw new Error("evalAutomationCurve requires at least one point");
  }
  const uniqT: number[] = [];
  const firstV: number[] = [];
  const lastV: number[] = [];
  for (const [tVal, vVal] of points) {
    if (uniqT.length > 0 && tVal === uniqT[uniqT.length - 1]) {
      lastV[lastV.length - 1] = vVal;
    } else {
      if (uniqT.length > 0 && tVal < uniqT[uniqT.length - 1]) {
        throw new Error("Automation timestamps must be non-decreasing");
      }
      uniqT.push(tVal);
      firstV.push(vVal);
      lastV.push(vVal);
    }
  }

  const n = uniqT.length;
  if (n === 1) {
    return querySec < uniqT[0] ? firstV[0] : lastV[0];
  }
  if (querySec < uniqT[0]) return firstV[0];
  if (querySec >= uniqT[n - 1]) return lastV[n - 1];

  // Right-insertion binary search: count of timestamps <= querySec
  let lo = 0;
  let hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (uniqT[mid] <= querySec) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  const iLeft = lo - 1;
  const iRight = lo;
  const t0 = uniqT[iLeft];
  const t1 = uniqT[iRight];
  const v0 = lastV[iLeft];
  const v1 = firstV[iRight];
  const alpha = (querySec - t0) / (t1 - t0);
  return v0 + alpha * (v1 - v0);
}

export interface ParsedWebMidiMessage {
  kind: "note_on" | "note_off" | "other";
  channel: number;
  pitch: number;
  velocity: number;
}

export function parseWebMidiMessage(data: Uint8Array): ParsedWebMidiMessage {
  if (!data || data.length === 0) {
    return { kind: "other", channel: 0, pitch: 0, velocity: 0 };
  }
  const status = data[0];
  const cmd = status & 0xf0;
  const channel = status & 0x0f;
  const pitch = data.length > 1 ? data[1] & 0x7f : 0;
  const velocity = data.length > 2 ? data[2] & 0x7f : 0;

  if (cmd === 0x90) {
    return {
      kind: velocity === 0 ? "note_off" : "note_on",
      channel,
      pitch,
      velocity,
    };
  }
  if (cmd === 0x80) {
    return {
      kind: "note_off",
      channel,
      pitch,
      velocity,
    };
  }
  return { kind: "other", channel, pitch, velocity };
}

export function isEditableEventTarget(target: EventTarget | null): boolean {
  if (!target || typeof target !== "object") return false;
  const el = target as HTMLElement;
  const tag = typeof el.tagName === "string" ? el.tagName.toUpperCase() : "";
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
    return true;
  }
  if (el.isContentEditable) return true;
  if (typeof el.getAttribute === "function") {
    const attr = el.getAttribute("contenteditable");
    if (attr !== null && attr.toLowerCase() !== "false") return true;
  }
  return false;
}
