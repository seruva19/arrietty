import { describe, expect, it } from "vitest";
import { HISTORY_LIMIT, createEditorState, editorReducer, type EditorAction, type EditorState } from "./score-editor-state";
import { createScore, parseScore, serializeScore } from "./score-model";

function run(state: EditorState, ...actions: EditorAction[]) {
  return actions.reduce(editorReducer, state);
}

const notes = (state: EditorState, track = 0) => state.score.tracks[track].notes.map((n) => [n.pitch, n.start, n.duration]).sort((a, b) => a[1] - b[1] || a[0] - b[0]);

describe("score editor state", () => {
  it("adds, moves, resizes and deletes with one undo step each", () => {
    let state = run(createEditorState(createScore()), { type: "add", pitch: 60, start: 0, duration: 480 });
    const id = state.selection[0];
    state = run(state, { type: "move", ids: [id], ticks: 480, semitones: 2 }, { type: "resize", ids: [id], ticks: 240 });
    expect(notes(state)).toEqual([[62, 480, 720]]);
    state = run(state, { type: "delete", ids: [id] });
    expect(notes(state)).toEqual([]);
    expect(state.past).toHaveLength(4);
    state = run(state, { type: "undo" }, { type: "undo" });
    expect(notes(state)).toEqual([[62, 480, 480]]);
    state = run(state, { type: "redo" });
    expect(notes(state)).toEqual([[62, 480, 720]]);
  });

  it("moves a group together and refuses a move that leaves the range, as one", () => {
    let state = run(createEditorState(createScore()), { type: "add", pitch: 60, start: 0, duration: 480 }, { type: "add", pitch: 120, start: 480, duration: 480 }, { type: "selectAll" });
    const before = state.score;
    state = run(state, { type: "move", ids: state.selection, ticks: 0, semitones: 12 });
    expect(state.score).toBe(before);
    expect(state.notice).toMatch(/pitch range/);
    state = run(state, { type: "move", ids: state.selection, ticks: 960, semitones: -12 });
    expect(notes(state)).toEqual([[48, 960, 480], [108, 1440, 480]]);
  });

  it("grows bars when notes move past the end and deletes a bar in the middle", () => {
    let state = run(createEditorState(createScore(2)), { type: "add", pitch: 60, start: 1920 * 3, duration: 480 });
    expect(state.score.bars).toBe(4);
    state = run(state, { type: "add", pitch: 62, start: 1440, duration: 960 }, { type: "deleteBar", at: 1 });
    expect(state.score.bars).toBe(3);
    // The note crossing into the removed bar keeps its part before it; the later note moves back a bar.
    expect(notes(state)).toEqual([[62, 1440, 480], [60, 3840, 480]]);
    state = run(state, { type: "insertBar", at: 0 });
    expect(notes(state)).toEqual([[62, 3360, 480], [60, 5760, 480]]);
  });

  it("duplicates after the selection and quantizes to the grid", () => {
    let state = run(createEditorState(createScore()), { type: "add", pitch: 60, start: 10, duration: 470 });
    state = run(state, { type: "quantize", ids: state.selection, grid: 120 });
    expect(notes(state)).toEqual([[60, 0, 480]]);
    state = run(state, { type: "duplicate", ids: state.selection, grid: 480 });
    expect(notes(state)).toEqual([[60, 0, 480], [60, 480, 480]]);
    expect(state.selection).toHaveLength(1);
  });

  it("transposes a track or everything, leaving drums, and moves chords with the key", () => {
    const score = parseScore({ key: "C", tracks: [{ name: "Lead", notes: [{ pitch: 60, start: 0, duration: 480 }] }, { name: "Kit", drum: true, notes: [{ pitch: 36, start: 0, duration: 120 }] }], chords: [{ bar: 0, beat: 0, symbol: "C/E" }] });
    let state = run(createEditorState(score), { type: "transpose", semitones: 2, scope: "all" });
    expect(notes(state, 0)).toEqual([[62, 0, 480]]);
    expect(notes(state, 1)).toEqual([[36, 0, 120]]);
    expect(state.score.chords[0].symbol).toBe("D/F#");
    state = run(state, { type: "setKey", key: "Bb", transpose: true });
    expect(state.score.key).toBe("Bb");
    // C to Bb is the shorter move down a tone: D4 becomes C4, D/F# becomes C/E.
    expect(notes(state, 0)).toEqual([[60, 0, 480]]);
    expect(state.score.chords[0].symbol).toBe("C/E");
  });

  it("edits lyrics one note at a time or from a run of syllables", () => {
    let state = createEditorState(createScore());
    for (let i = 0; i < 3; i += 1) state = run(state, { type: "add", pitch: 60 + i, start: i * 480, duration: 480 });
    const first = [...state.score.tracks[0].notes].sort((a, b) => a.start - b.start)[0];
    state = run(state, { type: "fillLyrics", fromId: first.id, syllables: ["さ", "く", "ら", "extra"] });
    expect(state.score.tracks[0].notes.map((n) => n.lyric)).toEqual(["さ", "く", "ら"]);
    state = run(state, { type: "setLyric", id: first.id, lyric: "は\nな" });
    expect(JSON.parse(serializeScore(state.score)).tracks[0].notes[0].lyric).toBe("は な");
  });

  it("manages tracks, chords and meter", () => {
    let state = run(createEditorState(createScore()), { type: "addTrack", drum: true });
    expect(state.track).toBe(1);
    expect(state.score.tracks[1]).toMatchObject({ name: "Drums", drum: true });
    state = run(state, { type: "updateTrack", index: 1, patch: { name: "Kit", program: 300 } }, { type: "removeTrack", index: 0 });
    expect(state.score.tracks.map((t) => [t.name, t.program])).toEqual([["Kit", 127]]);
    state = run(state, { type: "setChord", bar: 0, beat: 3, symbol: "Am7" }, { type: "setChord", bar: 1, beat: 0, symbol: "no chord" });
    expect(state.score.chords).toEqual([{ bar: 0, beat: 3, symbol: "Am7" }]);
    expect(state.notice).toMatch(/not a chord/);
    state = run(state, { type: "setMeter", meter: [3, 4] });
    expect(state.score.chords).toEqual([]);
    expect(state.score.bars).toBe(6); // four 4/4 bars last as long as five and a third 3/4 bars
  });

  it("caps history and ignores no-op edits", () => {
    let state = createEditorState(createScore());
    for (let i = 0; i < HISTORY_LIMIT + 20; i += 1) state = run(state, { type: "setTempo", tempo: 60 + (i % 2) });
    expect(state.past).toHaveLength(HISTORY_LIMIT);
    const same = run(state, { type: "setTempo", tempo: state.score.tempo });
    expect(same).toBe(state);
  });

  it("replaces the score from outside without a history step", () => {
    const state = run(createEditorState(createScore()), { type: "add", pitch: 60, start: 0, duration: 1 }, { type: "replace", score: createScore(8), record: false });
    expect(state.score.bars).toBe(8);
    expect(state.past).toHaveLength(1);
    expect(state.selection).toEqual([]);
  });
});
