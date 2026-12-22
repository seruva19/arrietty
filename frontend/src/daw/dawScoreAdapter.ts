/**
 * Pure bidirectional adapter between Arrange MIDI clip notes (seconds) and
 * Arrietty ScoreEditor documents (integer ticks at DEFAULT_PPQ = 480).
 */
import type { DawMidiNote } from "./dawProjectState";
import {
  DEFAULT_PPQ,
  MAX_BARS,
  METER_DENOMINATORS,
  compareNotes,
  secondsToTicks,
  ticksToSeconds,
  type Score,
  type ScoreNote,
} from "../score/score-model";

export interface DawScoreOptions {
  bpm: number;
  timeSigNum: number;
  timeSigDen: number;
  title?: string;
  durationSec?: number;
  offsetSec?: number;
}

function clampNumber(value: number, lo: number, hi: number): number {
  if (!Number.isFinite(value)) return lo;
  return Math.max(lo, Math.min(hi, value));
}

function round6(value: number): number {
  return Math.round(value * 1_000_000) / 1_000_000;
}

function normalizeMeter(num: number, den: number): [number, number] {
  const safeNum = Math.round(clampNumber(num, 1, 32));
  const safeDen = (METER_DENOMINATORS as readonly number[]).includes(den) ? den : 4;
  return [safeNum, safeDen];
}

export function dawNotesToScore(notes: readonly DawMidiNote[], options: DawScoreOptions): Score {
  const tempo = clampNumber(options.bpm, 20, 400);
  const meter = normalizeMeter(options.timeSigNum, options.timeSigDen);
  const offsetSec = Math.max(0, Number.isFinite(options.offsetSec) ? (options.offsetSec ?? 0) : 0);
  const ppq = DEFAULT_PPQ;

  const timingRef = { ppq, tempo } as Score;
  let maxEndSec = Math.max(0, Number.isFinite(options.durationSec) ? (options.durationSec ?? 0) : 0);

  const scoreNotes: ScoreNote[] = [];
  let nextId = 1;
  for (const note of notes) {
    const rawStartSec = Number.isFinite(note.start_sec) ? note.start_sec : 0;
    if (offsetSec > 0 && rawStartSec < offsetSec - 1e-6) {
      continue;
    }
    const pitch = Math.round(clampNumber(note.pitch, 0, 127));
    const velocity = Math.round(clampNumber(note.velocity, 1, 127));
    const relStartSec = Math.max(0, rawStartSec - offsetSec);
    const durSec = Math.max(0, Number.isFinite(note.duration_sec) ? note.duration_sec : 0);
    maxEndSec = Math.max(maxEndSec, relStartSec + durSec);

    const start = Math.max(0, Math.round(secondsToTicks(timingRef, relStartSec)));
    const duration = Math.max(1, Math.round(secondsToTicks(timingRef, durSec)));
    scoreNotes.push({
      id: nextId++,
      pitch,
      start,
      duration,
      velocity,
      lyric: "",
    });
  }

  scoreNotes.sort(compareNotes);

  const beatsPerBar = meter[0] * (4 / meter[1]);
  const barSec = (60 / tempo) * beatsPerBar;
  const computedBars = Math.ceil(Math.max(maxEndSec, barSec) / Math.max(0.05, barSec));
  const bars = Math.max(1, Math.min(MAX_BARS, computedBars));

  return {
    title: options.title ?? "",
    ppq,
    tempo,
    meter,
    key: "C",
    bars,
    tracks: [
      {
        name: options.title || "MIDI Clip",
        program: 0,
        drum: false,
        notes: scoreNotes,
      },
    ],
    chords: [],
  };
}

export function scoreToDawNotes(score: Score, options?: { offsetSec?: number }): DawMidiNote[] {
  const offsetSec = Math.max(0, Number.isFinite(options?.offsetSec) ? (options?.offsetSec ?? 0) : 0);
  const out: DawMidiNote[] = [];

  for (const track of score.tracks) {
    for (const note of track.notes) {
      const startSec = round6(Math.max(0, ticksToSeconds(score, Math.max(0, note.start)) + offsetSec));
      const durationSec = round6(Math.max(0.01, ticksToSeconds(score, Math.max(1, note.duration))));
      out.push({
        pitch: Math.round(clampNumber(note.pitch, 0, 127)),
        start_sec: startSec,
        duration_sec: durationSec,
        velocity: Math.round(clampNumber(note.velocity, 1, 127)),
      });
    }
  }

  out.sort(
    (a, b) =>
      a.start_sec - b.start_sec ||
      a.pitch - b.pitch ||
      a.duration_sec - b.duration_sec ||
      a.velocity - b.velocity,
  );
  return out;
}

export function mergeEditedMidiNotes(
  originalNotes: readonly DawMidiNote[],
  editedScore: Score,
  options?: { offsetSec?: number },
): DawMidiNote[] {
  const offsetSec = Math.max(0, Number.isFinite(options?.offsetSec) ? (options?.offsetSec ?? 0) : 0);
  const preserved = offsetSec > 0 ? originalNotes.filter((n) => n.start_sec < offsetSec - 1e-6) : [];
  const edited = scoreToDawNotes(editedScore, { offsetSec });
  const merged = [...preserved, ...edited];
  merged.sort(
    (a, b) =>
      a.start_sec - b.start_sec ||
      a.pitch - b.pitch ||
      a.duration_sec - b.duration_sec ||
      a.velocity - b.velocity,
  );
  return merged;
}

export function midiNotesEqual(a: readonly DawMidiNote[], b: readonly DawMidiNote[], eps = 1e-4): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    const na = a[i];
    const nb = b[i];
    if (na.pitch !== nb.pitch || na.velocity !== nb.velocity) return false;
    if (Math.abs(na.start_sec - nb.start_sec) > eps) return false;
    if (Math.abs(na.duration_sec - nb.duration_sec) > eps) return false;
  }
  return true;
}
