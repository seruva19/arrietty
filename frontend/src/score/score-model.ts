/**
 * The graph editor score: one versioned JSON document for symbolic music, shared by every backend that reads a score.
 *
 * Mirrors src/arrietty/score_model.py. Both sides serialise a score to byte-identical canonical text
 * (tests/fixtures/score_v1.json pins it), so a node parameter holds the same string whichever side wrote it.
 * Times are integer ticks at `ppq` per quarter note.
 */

export const SCORE_FORMAT = "arrietty.score";
export const SCORE_VERSION = 1;
export const DEFAULT_PPQ = 480;
export const MAX_TRACKS = 16;
export const MAX_NOTES = 20_000;
export const MAX_BARS = 512;
export const MAX_LYRIC = 32;
export const METER_DENOMINATORS = [1, 2, 4, 8, 16, 32] as const;
export const CHORD_PATTERN = /^[A-G](#|b)?[A-Za-z0-9()+#b-]{0,12}(\/[A-G](#|b)?)?$/;
const KEY_PATTERN = /^[A-G](#|b)?m?$/;

export type ScoreNote = {
  /** Editor identity; never serialised. */
  id: number;
  pitch: number;
  start: number;
  duration: number;
  velocity: number;
  lyric: string;
};

export type ScoreTrack = {
  name: string;
  program: number;
  drum: boolean;
  notes: ScoreNote[];
};

export type ScoreChord = { bar: number; beat: number; symbol: string };

export type Score = {
  title: string;
  ppq: number;
  tempo: number;
  meter: [number, number];
  key: string;
  bars: number;
  tracks: ScoreTrack[];
  chords: ScoreChord[];
};

export class ScoreError extends Error {}

let lastId = 0;
export function nextNoteId(): number {
  lastId += 1;
  return lastId;
}

export function createScore(bars = 4): Score {
  return { title: "", ppq: DEFAULT_PPQ, tempo: 120, meter: [4, 4], key: "C", bars, tracks: [{ name: "Melody", program: 0, drum: false, notes: [] }], chords: [] };
}

export const beatTicks = (score: Pick<Score, "ppq" | "meter">) => (score.ppq * 4) / score.meter[1];
export const barTicks = (score: Pick<Score, "ppq" | "meter">) => score.meter[0] * beatTicks(score);
export const totalTicks = (score: Score) => score.bars * barTicks(score);
export const noteEnd = (note: Pick<ScoreNote, "start" | "duration">) => note.start + note.duration;
export const noteCount = (score: Score) => score.tracks.reduce((sum, track) => sum + track.notes.length, 0);
export const ticksToSeconds = (score: Score, ticks: number) => (ticks * 60) / (score.tempo * score.ppq);
export const secondsToTicks = (score: Score, seconds: number) => (seconds * score.tempo * score.ppq) / 60;

function integer(value: unknown, name: string, low: number, high: number): number {
  if (typeof value !== "number" || !Number.isFinite(value) || !Number.isInteger(value)) throw new ScoreError(`${name} must be an integer`);
  if (value < low || value > high) throw new ScoreError(`${name} must be between ${low} and ${high}`);
  return value;
}

function text(value: unknown, name: string, limit: number): string {
  if (value === undefined || value === null) return "";
  if (typeof value !== "string") throw new ScoreError(`${name} must be text`);
  if (value.length > limit || /[\r\n]/.test(value)) throw new ScoreError(`${name} must be one line of at most ${limit} characters`);
  return value;
}

export function compareNotes(a: ScoreNote, b: ScoreNote): number {
  return a.start - b.start || a.pitch - b.pitch || a.duration - b.duration || a.velocity - b.velocity || (a.lyric < b.lyric ? -1 : a.lyric > b.lyric ? 1 : 0);
}

/** Read and validate a score document (object or JSON text). Throws ScoreError with the reason. */
export function parseScore(value: unknown): Score {
  let data: unknown = value;
  if (typeof value === "string") {
    if (!value.trim()) throw new ScoreError("The score is empty");
    try {
      data = JSON.parse(value);
    } catch (error) {
      throw new ScoreError(`The score is not valid JSON: ${(error as Error).message}`);
    }
  }
  if (!data || typeof data !== "object" || Array.isArray(data)) throw new ScoreError("A score must be a JSON object");
  const doc = data as Record<string, unknown>;
  if ((doc.format ?? SCORE_FORMAT) !== SCORE_FORMAT) throw new ScoreError(`Not a score document: format is ${JSON.stringify(doc.format)}`);
  const version = doc.version ?? SCORE_VERSION;
  if (version !== SCORE_VERSION) throw new ScoreError(`Unsupported score version ${JSON.stringify(version)}; Arrietty reads version ${SCORE_VERSION}`);
  const ppq = integer(doc.ppq ?? DEFAULT_PPQ, "ppq", 24, 3840);
  const tempo = doc.tempo ?? 120;
  if (typeof tempo !== "number" || !Number.isFinite(tempo) || tempo < 20 || tempo > 400) throw new ScoreError("tempo must be a number of beats per minute between 20 and 400");
  const meter = doc.meter ?? [4, 4];
  if (!Array.isArray(meter) || meter.length !== 2) throw new ScoreError("meter must be [beats, beat unit]");
  const numerator = integer(meter[0], "meter beats", 1, 32);
  const denominator = integer(meter[1], "meter beat unit", 1, 32);
  if (!(METER_DENOMINATORS as readonly number[]).includes(denominator)) throw new ScoreError(`meter beat unit must be one of ${METER_DENOMINATORS.join(", ")}`);
  const key = doc.key ?? "C";
  if (typeof key !== "string" || !KEY_PATTERN.test(key)) throw new ScoreError("key must be a tonic such as C, F#, Bb, optionally followed by m for minor");
  const rawTracks = doc.tracks ?? [];
  if (!Array.isArray(rawTracks) || rawTracks.length === 0) throw new ScoreError("a score needs at least one track");
  if (rawTracks.length > MAX_TRACKS) throw new ScoreError(`a score holds at most ${MAX_TRACKS} tracks`);
  const limit = MAX_BARS * 32 * ppq * 4;
  let total = 0;
  let lastEnd = 0;
  const tracks: ScoreTrack[] = rawTracks.map((raw, index) => {
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) throw new ScoreError(`track ${index + 1} must be an object`);
    const item = raw as Record<string, unknown>;
    const rawNotes = item.notes ?? [];
    if (!Array.isArray(rawNotes)) throw new ScoreError(`track ${index + 1} notes must be a list`);
    const notes = rawNotes.map((entry, noteIndex) => {
      const where = `track ${index + 1} note ${noteIndex + 1}`;
      if (!entry || typeof entry !== "object" || Array.isArray(entry)) throw new ScoreError(`${where} must be an object`);
      const n = entry as Record<string, unknown>;
      const note: ScoreNote = {
        id: nextNoteId(),
        pitch: integer(n.pitch, `${where} pitch`, 0, 127),
        start: integer(n.start, `${where} start`, 0, limit),
        duration: integer(n.duration, `${where} duration`, 1, limit),
        velocity: integer(n.velocity ?? 96, `${where} velocity`, 1, 127),
        lyric: text(n.lyric ?? "", `${where} lyric`, MAX_LYRIC),
      };
      lastEnd = Math.max(lastEnd, noteEnd(note));
      return note;
    });
    total += notes.length;
    if (total > MAX_NOTES) throw new ScoreError(`a score holds at most ${MAX_NOTES} notes`);
    const drum = item.drum ?? false;
    if (typeof drum !== "boolean") throw new ScoreError(`track ${index + 1} drum must be true or false`);
    return {
      name: text(item.name ?? "", `track ${index + 1} name`, 64) || `Track ${index + 1}`,
      program: integer(item.program ?? 0, `track ${index + 1} program`, 0, 127),
      drum,
      notes: notes.sort(compareNotes),
    };
  });
  const bar = numerator * ((ppq * 4) / denominator);
  const bars = integer(doc.bars ?? 4, "bars", 1, MAX_BARS);
  const needed = Math.max(1, Math.ceil(lastEnd / bar));
  if (needed > MAX_BARS) throw new ScoreError(`notes run past bar ${MAX_BARS}`);
  const rawChords = doc.chords ?? [];
  if (!Array.isArray(rawChords)) throw new ScoreError("chords must be a list");
  const unique = new Map<string, ScoreChord>();
  rawChords.forEach((entry, index) => {
    if (!entry || typeof entry !== "object") throw new ScoreError(`chord ${index + 1} must be an object`);
    const c = entry as Record<string, unknown>;
    const symbol = text(c.symbol, `chord ${index + 1} symbol`, 24).trim();
    if (!CHORD_PATTERN.test(symbol)) throw new ScoreError(`chord ${index + 1} symbol '${symbol}' is not a chord name such as C, F#m7 or G/B`);
    const chord = { bar: integer(c.bar, `chord ${index + 1} bar`, 0, MAX_BARS - 1), beat: integer(c.beat ?? 0, `chord ${index + 1} beat`, 0, numerator - 1), symbol };
    unique.set(`${chord.bar}:${chord.beat}`, chord);
  });
  const chords = [...unique.values()].sort((a, b) => a.bar - b.bar || a.beat - b.beat);
  const chordBars = chords.reduce((most, chord) => Math.max(most, chord.bar + 1), 1);
  return {
    title: text(doc.title ?? "", "title", 120),
    ppq,
    tempo,
    meter: [numerator, denominator],
    key,
    bars: Math.max(bars, needed, chordBars),
    tracks,
    chords,
  };
}

/** A node parameter as a score: empty text is a blank score, a broken one reports why. */
export function scoreFromValue(value: unknown): { score: Score; error: string | null } {
  if (value === undefined || value === null || (typeof value === "string" && !value.trim())) return { score: createScore(), error: null };
  try {
    return { score: parseScore(value), error: null };
  } catch (error) {
    return { score: createScore(), error: (error as Error).message };
  }
}

function roundNumber(value: number): number {
  return Math.round(value * 1000) / 1000;
}

/** Canonical JSON: fixed key order, sorted notes, no whitespace. Equal to Python's `serialize_score`. */
export function serializeScore(score: Score): string {
  const lastEnd = score.tracks.reduce((most, track) => track.notes.reduce((m, note) => Math.max(m, noteEnd(note)), most), 0);
  const bars = Math.max(score.bars, Math.ceil(lastEnd / barTicks(score)), 1);
  return JSON.stringify({
    format: SCORE_FORMAT,
    version: SCORE_VERSION,
    title: score.title,
    ppq: score.ppq,
    tempo: roundNumber(score.tempo),
    meter: [score.meter[0], score.meter[1]],
    key: score.key,
    bars,
    tracks: score.tracks.map((track) => ({
      name: track.name,
      program: track.program,
      drum: track.drum,
      notes: [...track.notes].sort(compareNotes).map((note) => {
        const item: Record<string, unknown> = { pitch: note.pitch, start: note.start, duration: note.duration, velocity: note.velocity };
        if (note.lyric) item.lyric = note.lyric;
        return item;
      }),
    })),
    chords: [...score.chords].sort((a, b) => a.bar - b.bar || a.beat - b.beat).map((chord) => ({ bar: chord.bar, beat: chord.beat, symbol: chord.symbol })),
  });
}

/** Pairs of notes of a track that sound together, for monophonic targets. */
export function overlappingNotes(track: ScoreTrack): Array<[ScoreNote, ScoreNote]> {
  const pairs: Array<[ScoreNote, ScoreNote]> = [];
  let longest: ScoreNote | null = null;
  for (const note of [...track.notes].sort(compareNotes)) {
    if (longest && noteEnd(longest) > note.start) pairs.push([longest, note]);
    if (!longest || noteEnd(note) > noteEnd(longest)) longest = note;
  }
  return pairs;
}

export const KEY_FIFTHS: Record<string, number> = {
  Cb: -7, Gb: -6, Db: -5, Ab: -4, Eb: -3, Bb: -2, F: -1, C: 0, G: 1, D: 2, A: 3, E: 4, B: 5, "F#": 6, "C#": 7,
  Abm: -7, Ebm: -6, Bbm: -5, Fm: -4, Cm: -3, Gm: -2, Dm: -1, Am: 0, Em: 1, Bm: 2, "F#m": 3, "C#m": 4, "G#m": 5, "D#m": 6, "A#m": 7,
};
const KEY_ALIASES: Record<string, string> = { "D#": "Eb", "G#": "Ab", "A#": "Bb", "E#": "F", "B#": "C", Fb: "E", Dbm: "C#m", Gbm: "F#m", Cbm: "Bm", "E#m": "Fm", "B#m": "Cm", Fbm: "Em" };
export const MAJOR_KEYS = ["C", "G", "D", "A", "E", "B", "F#", "C#", "F", "Bb", "Eb", "Ab", "Db", "Gb", "Cb"];
export const MINOR_KEYS = ["Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m", "A#m", "Dm", "Gm", "Cm", "Fm", "Bbm", "Ebm", "Abm"];

export function keyFifths(key: string): number {
  return KEY_FIFTHS[KEY_ALIASES[key] ?? key] ?? 0;
}

const SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
const FLAT_NAMES = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"];
const PITCH_CLASS: Record<string, number> = { C: 0, D: 2, E: 4, F: 5, G: 7, A: 9, B: 11 };

/** "C#4" style name of a MIDI pitch, spelt with flats in flat keys. */
export function pitchName(pitch: number, key = "C"): string {
  const names = keyFifths(key) < 0 ? FLAT_NAMES : SHARP_NAMES;
  return `${names[((pitch % 12) + 12) % 12]}${Math.floor(pitch / 12) - 1}`;
}

export const isBlackKey = (pitch: number) => [1, 3, 6, 8, 10].includes(((pitch % 12) + 12) % 12);

/** Tonic pitch class of a key or chord root ("F#m" -> 6). */
export function tonicClass(name: string): number {
  const match = /^([A-G])(#|b)?/.exec(name);
  if (!match) return 0;
  return (PITCH_CLASS[match[1]] + (match[2] === "#" ? 1 : match[2] === "b" ? -1 : 0) + 12) % 12;
}

/** A chord symbol moved by semitones, spelt for the given key. */
export function transposeChord(symbol: string, semitones: number, key: string): string {
  const names = keyFifths(key) < 0 ? FLAT_NAMES : SHARP_NAMES;
  return symbol.replace(/^([A-G](?:#|b)?)(.*?)(?:\/([A-G](?:#|b)?))?$/, (_all, root: string, quality: string, bass?: string) => {
    const move = (name: string) => names[(tonicClass(name) + semitones + 120) % 12];
    return `${move(root)}${quality}${bass ? `/${move(bass)}` : ""}`;
  });
}

/** Shortest move between the tonics of two keys, in semitones (-6..5). */
export function keyInterval(from: string, to: string): number {
  const up = (tonicClass(to) - tonicClass(from) + 12) % 12;
  return up > 6 ? up - 12 : up === 6 ? -6 : up;
}

export const GM_FAMILIES = [
  "Piano", "Chromatic percussion", "Organ", "Guitar", "Bass", "Strings", "Ensemble", "Brass",
  "Reed", "Pipe", "Synth lead", "Synth pad", "Synth effects", "Ethnic", "Percussive", "Sound effects",
];

export function programLabel(program: number): string {
  return `${program} · ${GM_FAMILIES[Math.floor(program / 8)] ?? "Other"}`;
}
