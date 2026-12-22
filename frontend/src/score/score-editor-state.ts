/**
 * Editing a score as a pure reducer with undo history. Every committed edit is one history step; the piano roll
 * previews drags locally and commits once on release.
 */
import {
  CHORD_PATTERN,
  MAX_BARS,
  MAX_LYRIC,
  MAX_NOTES,
  MAX_TRACKS,
  barTicks,
  beatTicks,
  compareNotes,
  keyInterval,
  nextNoteId,
  noteCount,
  noteEnd,
  transposeChord,
  type Score,
  type ScoreNote,
  type ScoreTrack,
} from "./score-model";

export const HISTORY_LIMIT = 200;

export type EditorState = {
  score: Score;
  track: number;
  selection: number[];
  past: Score[];
  future: Score[];
  notice: string | null;
};

export type TransposeScope = "selection" | "track" | "all";

export type EditorAction =
  | { type: "add"; pitch: number; start: number; duration: number; velocity?: number; lyric?: string }
  | { type: "move"; ids: number[]; ticks: number; semitones: number }
  | { type: "resize"; ids: number[]; ticks: number; minimum?: number }
  | { type: "delete"; ids: number[] }
  | { type: "duplicate"; ids: number[]; grid: number }
  | { type: "quantize"; ids: number[]; grid: number }
  | { type: "select"; ids: number[]; mode?: "replace" | "toggle" | "add" }
  | { type: "selectAll" }
  | { type: "setVelocity"; ids: number[]; velocity: number }
  | { type: "setLyric"; id: number; lyric: string }
  | { type: "fillLyrics"; fromId: number; syllables: string[] }
  | { type: "transpose"; semitones: number; scope: TransposeScope }
  | { type: "setTempo"; tempo: number }
  | { type: "setMeter"; meter: [number, number] }
  | { type: "setKey"; key: string; transpose: boolean }
  | { type: "setTitle"; title: string }
  | { type: "insertBar"; at: number }
  | { type: "deleteBar"; at: number }
  | { type: "addTrack"; name?: string; program?: number; drum?: boolean }
  | { type: "removeTrack"; index: number }
  | { type: "updateTrack"; index: number; patch: Partial<Pick<ScoreTrack, "name" | "program" | "drum">> }
  | { type: "selectTrack"; index: number }
  | { type: "setChord"; bar: number; beat: number; symbol: string }
  | { type: "replace"; score: Score; record: boolean }
  | { type: "undo" }
  | { type: "redo" }
  | { type: "dismissNotice" };

export function createEditorState(score: Score): EditorState {
  return { score, track: 0, selection: [], past: [], future: [], notice: null };
}

function commit(state: EditorState, score: Score, extra: Partial<EditorState> = {}): EditorState {
  return {
    ...state,
    ...extra,
    score,
    past: [...state.past.slice(-(HISTORY_LIMIT - 1)), state.score],
    future: [],
    notice: extra.notice ?? null,
  };
}

function refuse(state: EditorState, notice: string): EditorState {
  return { ...state, notice };
}

function withTrack(score: Score, index: number, update: (track: ScoreTrack) => ScoreTrack): Score {
  return { ...score, tracks: score.tracks.map((track, i) => (i === index ? update(track) : track)) };
}

function grow(score: Score): Score {
  const end = score.tracks.reduce((most, track) => track.notes.reduce((m, note) => Math.max(m, noteEnd(note)), most), 0);
  const bars = Math.max(score.bars, Math.ceil(end / barTicks(score)), 1);
  return bars === score.bars ? score : { ...score, bars };
}

function selected(track: ScoreTrack, ids: number[]): Set<number> {
  const wanted = new Set(ids);
  return new Set(track.notes.filter((note) => wanted.has(note.id)).map((note) => note.id));
}

export function selectedNotes(state: EditorState): ScoreNote[] {
  const ids = new Set(state.selection);
  return (state.score.tracks[state.track]?.notes || []).filter((note) => ids.has(note.id)).sort(compareNotes);
}

export function editorReducer(state: EditorState, action: EditorAction): EditorState {
  const { score } = state;
  const track = score.tracks[state.track];
  switch (action.type) {
    case "add": {
      if (noteCount(score) >= MAX_NOTES) return refuse(state, `A score holds at most ${MAX_NOTES} notes`);
      if (action.pitch < 0 || action.pitch > 127 || action.start < 0 || action.duration < 1) return state;
      if (Math.ceil((action.start + action.duration) / barTicks(score)) > MAX_BARS) return refuse(state, `A score holds at most ${MAX_BARS} bars`);
      const note: ScoreNote = {
        id: nextNoteId(),
        pitch: Math.round(action.pitch),
        start: Math.round(action.start),
        duration: Math.round(action.duration),
        velocity: action.velocity ?? 96,
        lyric: action.lyric ?? "",
      };
      return commit(state, grow(withTrack(score, state.track, (t) => ({ ...t, notes: [...t.notes, note] }))), { selection: [note.id] });
    }
    case "move": {
      const ids = selected(track, action.ids);
      if (!ids.size || (action.ticks === 0 && action.semitones === 0)) return state;
      const moving = track.notes.filter((note) => ids.has(note.id));
      const outOfRange = moving.some((note) => note.pitch + action.semitones < 0 || note.pitch + action.semitones > 127);
      if (outOfRange) return refuse(state, "That move leaves the MIDI pitch range");
      if (moving.some((note) => note.start + action.ticks < 0)) return refuse(state, "Notes cannot move before the first bar");
      const end = Math.max(...moving.map((note) => noteEnd(note) + action.ticks));
      if (Math.ceil(end / barTicks(score)) > MAX_BARS) return refuse(state, `A score holds at most ${MAX_BARS} bars`);
      return commit(state, grow(withTrack(score, state.track, (t) => ({
        ...t,
        notes: t.notes.map((note) => (ids.has(note.id) ? { ...note, start: note.start + action.ticks, pitch: note.pitch + action.semitones } : note)),
      }))));
    }
    case "resize": {
      const ids = selected(track, action.ids);
      if (!ids.size || action.ticks === 0) return state;
      const minimum = Math.max(1, action.minimum ?? 1);
      return commit(state, grow(withTrack(score, state.track, (t) => ({
        ...t,
        notes: t.notes.map((note) => (ids.has(note.id) ? { ...note, duration: Math.max(minimum, note.duration + action.ticks) } : note)),
      }))));
    }
    case "delete": {
      const ids = selected(track, action.ids);
      if (!ids.size) return state;
      return commit(state, withTrack(score, state.track, (t) => ({ ...t, notes: t.notes.filter((note) => !ids.has(note.id)) })), {
        selection: state.selection.filter((id) => !ids.has(id)),
      });
    }
    case "duplicate": {
      const ids = selected(track, action.ids);
      if (!ids.size) return state;
      const source = track.notes.filter((note) => ids.has(note.id));
      if (noteCount(score) + source.length > MAX_NOTES) return refuse(state, `A score holds at most ${MAX_NOTES} notes`);
      const first = Math.min(...source.map((note) => note.start));
      const last = Math.max(...source.map(noteEnd));
      const grid = Math.max(1, action.grid);
      const shift = Math.max(grid, Math.ceil((last - first) / grid) * grid);
      const copies = source.map((note) => ({ ...note, id: nextNoteId(), start: note.start + shift }));
      if (Math.ceil(Math.max(...copies.map(noteEnd)) / barTicks(score)) > MAX_BARS) return refuse(state, `A score holds at most ${MAX_BARS} bars`);
      return commit(state, grow(withTrack(score, state.track, (t) => ({ ...t, notes: [...t.notes, ...copies] }))), { selection: copies.map((note) => note.id) });
    }
    case "quantize": {
      const ids = action.ids.length ? selected(track, action.ids) : new Set(track.notes.map((note) => note.id));
      const grid = Math.max(1, action.grid);
      if (!ids.size) return state;
      return commit(state, grow(withTrack(score, state.track, (t) => ({
        ...t,
        notes: t.notes.map((note) => {
          if (!ids.has(note.id)) return note;
          const start = Math.round(note.start / grid) * grid;
          const end = Math.max(start + grid, Math.round(noteEnd(note) / grid) * grid);
          return { ...note, start, duration: end - start };
        }),
      }))));
    }
    case "select": {
      const valid = [...selected(track, action.ids)];
      if (action.mode === "toggle") {
        const current = new Set(state.selection);
        valid.forEach((id) => (current.has(id) ? current.delete(id) : current.add(id)));
        return { ...state, selection: [...current] };
      }
      if (action.mode === "add") return { ...state, selection: [...new Set([...state.selection, ...valid])] };
      return { ...state, selection: valid };
    }
    case "selectAll":
      return { ...state, selection: track.notes.map((note) => note.id) };
    case "setVelocity": {
      const ids = selected(track, action.ids);
      const velocity = Math.max(1, Math.min(127, Math.round(action.velocity)));
      if (!ids.size || track.notes.every((note) => !ids.has(note.id) || note.velocity === velocity)) return state;
      return commit(state, withTrack(score, state.track, (t) => ({ ...t, notes: t.notes.map((note) => (ids.has(note.id) ? { ...note, velocity } : note)) })));
    }
    case "setLyric": {
      const lyric = action.lyric.replace(/[\r\n]/g, " ").slice(0, MAX_LYRIC);
      const note = track.notes.find((item) => item.id === action.id);
      if (!note || note.lyric === lyric) return state;
      return commit(state, withTrack(score, state.track, (t) => ({ ...t, notes: t.notes.map((item) => (item.id === action.id ? { ...item, lyric } : item)) })));
    }
    case "fillLyrics": {
      const ordered = [...track.notes].sort(compareNotes);
      const from = ordered.findIndex((note) => note.id === action.fromId);
      if (from < 0) return state;
      const assigned = new Map<number, string>();
      action.syllables.forEach((syllable, offset) => {
        const target = ordered[from + offset];
        if (target) assigned.set(target.id, syllable.slice(0, MAX_LYRIC));
      });
      return commit(state, withTrack(score, state.track, (t) => ({ ...t, notes: t.notes.map((note) => (assigned.has(note.id) ? { ...note, lyric: assigned.get(note.id) || "" } : note)) })));
    }
    case "transpose": {
      if (!action.semitones) return state;
      const ids = new Set(state.selection);
      const touches = (trackIndex: number, t: ScoreTrack, note: ScoreNote) =>
        !t.drum && (action.scope === "all" || (trackIndex === state.track && (action.scope === "track" || ids.has(note.id))));
      const moved = score.tracks.map((t, trackIndex) => ({ ...t, notes: t.notes.map((note) => (touches(trackIndex, t, note) ? { ...note, pitch: note.pitch + action.semitones } : note)) }));
      if (moved.some((t) => t.notes.some((note) => note.pitch < 0 || note.pitch > 127))) return refuse(state, `Transposing by ${action.semitones} leaves the MIDI pitch range`);
      const chords = action.scope === "all" ? score.chords.map((chord) => ({ ...chord, symbol: transposeChord(chord.symbol, action.semitones, score.key) })) : score.chords;
      return commit(state, { ...score, tracks: moved, chords });
    }
    case "setTempo": {
      const tempo = Math.round(Math.max(20, Math.min(400, action.tempo)) * 1000) / 1000;
      if (!Number.isFinite(tempo) || tempo === score.tempo) return state;
      return commit(state, { ...score, tempo });
    }
    case "setMeter": {
      const [beats, unit] = action.meter;
      if (beats === score.meter[0] && unit === score.meter[1]) return state;
      if (beats < 1 || beats > 32 || ![1, 2, 4, 8, 16, 32].includes(unit)) return state;
      const next: Score = { ...score, meter: [beats, unit] };
      const bars = Math.max(1, Math.ceil((score.bars * barTicks(score)) / barTicks(next)));
      if (bars > MAX_BARS) return refuse(state, `A score holds at most ${MAX_BARS} bars`);
      return commit(state, grow({ ...next, bars, chords: score.chords.filter((chord) => chord.beat < beats) }));
    }
    case "setKey": {
      if (action.key === score.key) return state;
      if (!action.transpose) return commit(state, { ...score, key: action.key });
      const interval = keyInterval(score.key, action.key);
      const moved = score.tracks.map((t) => (t.drum ? t : { ...t, notes: t.notes.map((note) => ({ ...note, pitch: note.pitch + interval })) }));
      if (moved.some((t) => t.notes.some((note) => note.pitch < 0 || note.pitch > 127))) return refuse(state, "Changing key this way leaves the MIDI pitch range");
      return commit(state, { ...score, key: action.key, tracks: moved, chords: score.chords.map((chord) => ({ ...chord, symbol: transposeChord(chord.symbol, interval, action.key) })) });
    }
    case "setTitle": {
      const title = action.title.replace(/[\r\n]/g, " ").slice(0, 120);
      return title === score.title ? state : commit(state, { ...score, title });
    }
    case "insertBar": {
      if (score.bars >= MAX_BARS) return refuse(state, `A score holds at most ${MAX_BARS} bars`);
      const at = Math.max(0, Math.min(score.bars, action.at));
      const cut = at * barTicks(score);
      const shift = barTicks(score);
      const tracks = score.tracks.map((t) => ({ ...t, notes: t.notes.map((note) => (note.start >= cut ? { ...note, start: note.start + shift } : note)) }));
      const chords = score.chords.map((chord) => (chord.bar >= at ? { ...chord, bar: chord.bar + 1 } : chord));
      return commit(state, grow({ ...score, bars: score.bars + 1, tracks, chords }));
    }
    case "deleteBar": {
      if (score.bars <= 1) return refuse(state, "A score keeps at least one bar");
      const at = Math.max(0, Math.min(score.bars - 1, action.at));
      const from = at * barTicks(score);
      const to = from + barTicks(score);
      const tracks = score.tracks.map((t) => ({
        ...t,
        notes: t.notes.flatMap((note) => {
          const end = noteEnd(note);
          if (note.start >= from && end <= to) return [];
          if (note.start >= to) return [{ ...note, start: note.start - barTicks(score) }];
          if (end <= from) return [note];
          // The note crosses the removed bar: keep what lies outside it.
          const before = Math.max(0, from - note.start);
          const after = Math.max(0, end - to);
          const start = note.start < from ? note.start : from;
          return before + after > 0 ? [{ ...note, start, duration: before + after }] : [];
        }),
      }));
      const chords = score.chords.filter((chord) => chord.bar !== at).map((chord) => (chord.bar > at ? { ...chord, bar: chord.bar - 1 } : chord));
      const kept = new Set(tracks.flatMap((t) => t.notes.map((note) => note.id)));
      return commit(state, { ...score, bars: score.bars - 1, tracks, chords }, { selection: state.selection.filter((id) => kept.has(id)) });
    }
    case "addTrack": {
      if (score.tracks.length >= MAX_TRACKS) return refuse(state, `A score holds at most ${MAX_TRACKS} tracks`);
      const name = action.name || (action.drum ? "Drums" : `Track ${score.tracks.length + 1}`);
      return commit(state, { ...score, tracks: [...score.tracks, { name, program: action.program ?? 0, drum: Boolean(action.drum), notes: [] }] }, { track: score.tracks.length, selection: [] });
    }
    case "removeTrack": {
      if (score.tracks.length <= 1) return refuse(state, "A score keeps at least one track");
      const tracks = score.tracks.filter((_t, index) => index !== action.index);
      return commit(state, { ...score, tracks }, { track: Math.min(state.track, tracks.length - 1), selection: [] });
    }
    case "updateTrack": {
      const patch = { ...action.patch };
      if (patch.name !== undefined) patch.name = patch.name.replace(/[\r\n]/g, " ").slice(0, 64);
      if (patch.program !== undefined) patch.program = Math.max(0, Math.min(127, Math.round(patch.program)));
      const current = score.tracks[action.index];
      if (!current || Object.entries(patch).every(([key, value]) => current[key as keyof typeof patch] === value)) return state;
      return commit(state, withTrack(score, action.index, (t) => ({ ...t, ...patch })));
    }
    case "selectTrack":
      return action.index === state.track || !score.tracks[action.index] ? state : { ...state, track: action.index, selection: [] };
    case "setChord": {
      const symbol = action.symbol.trim();
      if (action.beat < 0 || action.beat >= score.meter[0] || action.bar < 0 || action.bar >= MAX_BARS) return state;
      const others = score.chords.filter((chord) => chord.bar !== action.bar || chord.beat !== action.beat);
      if (!symbol) return others.length === score.chords.length ? state : commit(state, { ...score, chords: others });
      if (!CHORD_PATTERN.test(symbol)) return refuse(state, `'${symbol}' is not a chord name such as C, F#m7 or G/B`);
      const chords = [...others, { bar: action.bar, beat: action.beat, symbol }].sort((a, b) => a.bar - b.bar || a.beat - b.beat);
      return commit(state, { ...score, bars: Math.max(score.bars, action.bar + 1), chords });
    }
    case "replace":
      return action.record
        ? commit(state, action.score, { track: 0, selection: [] })
        : { ...state, score: action.score, track: Math.min(state.track, action.score.tracks.length - 1), selection: [], notice: null };
    case "undo": {
      const previous = state.past[state.past.length - 1];
      if (!previous) return state;
      return { ...state, score: previous, past: state.past.slice(0, -1), future: [state.score, ...state.future], track: Math.min(state.track, previous.tracks.length - 1), notice: null };
    }
    case "redo": {
      const next = state.future[0];
      if (!next) return state;
      return { ...state, score: next, past: [...state.past, state.score], future: state.future.slice(1), track: Math.min(state.track, next.tracks.length - 1), notice: null };
    }
    case "dismissNotice":
      return state.notice ? { ...state, notice: null } : state;
    default:
      return state;
  }
}

/** Snap values offered in the toolbar, as ticks at the score's resolution. */
export function snapOptions(score: Score): Array<{ label: string; ticks: number }> {
  const quarter = score.ppq;
  return [
    { label: "Bar", ticks: barTicks(score) },
    { label: "Beat", ticks: beatTicks(score) },
    { label: "1/8", ticks: quarter / 2 },
    { label: "1/8 triplet", ticks: quarter / 3 },
    { label: "1/16", ticks: quarter / 4 },
    { label: "1/32", ticks: quarter / 8 },
    { label: "Off", ticks: 1 },
  ];
}
