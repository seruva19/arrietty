import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { FieldSpec } from "../studio-types";
import { ScoreField } from "./ScoreField";
import { serializeScore, parseScore } from "./score-model";

const scoreCss = readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), "../styles/score-editor.css"), "utf8");

const field: FieldSpec = {
  key: "score",
  label: "Score Editor",
  kind: "score",
  default: "",
  score: { target: "nnsvs", format: "musicxml", monophonic: true, lyrics: true },
};

// Compact layout: 20 px per beat, 8 px per row, pitches 48-84 when the score is empty; jsdom rectangles sit at 0,0.
const COMPACT_ROW = 8;
const pitchY = (pitch: number, high = 84) => (high - pitch) * COMPACT_ROW + 1;

function lastScore(onChange: ReturnType<typeof vi.fn>) {
  const calls = onChange.mock.calls;
  return parseScore(calls[calls.length - 1][0] as string);
}

function draw(grid: HTMLElement, x: number, y: number, toX = x) {
  fireEvent.pointerDown(grid, { button: 0, clientX: x, clientY: y, pointerId: 1 });
  if (toX !== x) fireEvent.pointerMove(grid, { clientX: toX, clientY: y, pointerId: 1 });
  fireEvent.pointerUp(grid, { clientX: toX, clientY: y, pointerId: 1 });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("ScoreField", () => {
  it("draws a note with snap and writes canonical score text", () => {
    const onChange = vi.fn();
    render(<ScoreField field={field} value="" variant="node" onChange={onChange} />);
    const grid = screen.getByTestId("score-grid");
    // x=45px is beat 2.25 -> 1080 ticks, floored to the 1/16 snap (120); dragging to x=60 makes it a beat long.
    draw(grid, 45, pitchY(60), 60);
    expect(onChange).toHaveBeenCalledTimes(1);
    const score = lastScore(onChange);
    expect(score.tracks[0].notes.map((n) => [n.pitch, n.start, n.duration])).toEqual([[60, 1080, 360]]);
    expect(onChange.mock.calls[0][0]).toBe(serializeScore(score));
  });

  it("selects, moves with the keyboard, deletes and undoes", () => {
    const onChange = vi.fn();
    const value = serializeScore(parseScore({ tracks: [{ name: "Vocal", notes: [{ pitch: 60, start: 0, duration: 480, lyric: "ら" }] }] }));
    render(<ScoreField field={field} value={value} variant="inspector" onChange={onChange} />);
    const note = screen.getByRole("button", { name: /C4, bar 1 beat 1/ });
    fireEvent.pointerDown(note, { button: 0, clientX: 2, clientY: 2, pointerId: 1 });
    fireEvent.pointerUp(screen.getByTestId("score-grid"), { clientX: 2, clientY: 2, pointerId: 1 });
    const roll = screen.getByRole("application");
    fireEvent.keyDown(roll, { key: "ArrowUp", shiftKey: true });
    expect(lastScore(onChange).tracks[0].notes[0].pitch).toBe(72);
    fireEvent.keyDown(roll, { key: "ArrowRight" });
    expect(lastScore(onChange).tracks[0].notes[0].start).toBe(120);
    fireEvent.keyDown(roll, { key: "Delete" });
    expect(lastScore(onChange).tracks[0].notes).toHaveLength(0);
    fireEvent.keyDown(roll, { key: "z", ctrlKey: true });
    expect(lastScore(onChange).tracks[0].notes[0]).toMatchObject({ pitch: 72, start: 120, lyric: "ら" });
  });

  it("warns about what the target cannot sing", () => {
    const value = serializeScore(parseScore({ tracks: [{ name: "Vocal", notes: [{ pitch: 60, start: 0, duration: 960, lyric: "あ" }, { pitch: 64, start: 480, duration: 480 }] }] }));
    render(<ScoreField field={field} value={value} variant="node" onChange={vi.fn()} />);
    expect(screen.getByText(/1 overlapping note in Vocal/)).toBeTruthy();
    expect(screen.getByText(/1 note in Vocal without a lyric/)).toBeTruthy();
  });

  it("opens the full editor, edits chords and lyrics there, and closes on Escape", async () => {
    const onChange = vi.fn();
    const value = serializeScore(parseScore({ tracks: [{ name: "Vocal", notes: [{ pitch: 62, start: 0, duration: 480 }, { pitch: 64, start: 480, duration: 480 }] }] }));
    render(<ScoreField field={field} value={value} variant="node" onChange={onChange} />);
    fireEvent.click(screen.getByRole("button", { name: "Open the full score editor" }));
    const dialog = screen.getByRole("dialog", { name: "Score Editor editor" });
    expect(screen.getByText("Editing in the full editor.")).toBeTruthy();

    fireEvent.click(within(dialog).getByRole("button", { name: "Add a chord at bar 1 beat 1" }));
    const chord = within(dialog).getByRole("textbox", { name: "Chord at bar 1 beat 1" });
    expect(dialog.querySelector(".score-chords")?.getAttribute("style")).toContain("top: 20px");
    expect(scoreCss).toMatch(/\.score-chords\s*\{[^}]*position: sticky/);
    expect(scoreCss).toMatch(/\.score-chord-input\s*\{[^}]*top: 1px;[^}]*height: calc\(100% - 2px\)/);
    expect(scoreCss).toMatch(/\.score-select\s*\{[^}]*padding-right:[^}]*white-space: nowrap/);
    expect(scoreCss).toMatch(/\.score-key:first-child\s*\{ padding-top: 1px/);
    fireEvent.change(chord, { target: { value: "Dm7" } });
    fireEvent.keyDown(chord, { key: "Enter" });
    fireEvent.blur(chord);
    expect(lastScore(onChange).chords).toEqual([{ bar: 0, beat: 0, symbol: "Dm7" }]);

    const first = within(dialog).getByRole("button", { name: /D4, bar 1 beat 1/ });
    fireEvent.doubleClick(first);
    fireEvent.pointerDown(first, { button: 0, clientX: 1, clientY: 1, pointerId: 2 });
    fireEvent.pointerUp(within(dialog).getByTestId("score-grid"), { pointerId: 2 });
    const lyric = within(dialog).getByPlaceholderText("syllable");
    fireEvent.change(lyric, { target: { value: "は" } });
    expect(lastScore(onChange).tracks[0].notes[0].lyric).toBe("は");
    fireEvent.keyDown(lyric, { key: "Enter" });
    expect(lastScore(onChange).tracks[0].notes[0].lyric).toBe("は");
    // Enter moved on to the next note, ready for its syllable.
    expect(within(dialog).getByText("E4")).toBeTruthy();

    const inspectorEscape = vi.fn();
    window.addEventListener("keydown", inspectorEscape);
    const add = within(dialog).getByRole("button", { name: "Add a chord at bar 1 beat 2" });
    expect(add.parentElement?.className).toBe("score-chords");
    expect(parseFloat(add.style.left)).toBe(parseFloat(add.style.width));
    fireEvent.click(add);
    expect(fireEvent.keyDown(document.activeElement!, { key: "Escape" })).toBe(false);
    expect(screen.getByRole("dialog")).toBe(dialog);
    expect(within(dialog).queryByLabelText("Chord at bar 1 beat 2")).toBeNull();
    expect(fireEvent.keyDown(document.activeElement!, { key: "Escape" })).toBe(false);
    window.removeEventListener("keydown", inspectorEscape);
    expect(inspectorEscape).not.toHaveBeenCalled();
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("checks the score with the backend and shows each check", async () => {
    const report = {
      target: "nnsvs", format: "musicxml", ok: false, summary: { notes: 1 },
      checks: [
        { id: "structure", label: "Score document", status: "passed", detail: "1 notes" },
        { id: "lyrics", label: "A syllable on every note", status: "failed", detail: "1 notes without a lyric, first at bar 1 beat 1" },
        { id: "reader", label: "Sinsy full-context labels", status: "skipped", detail: "not checked: this environment lacks pysinsy" },
      ],
    };
    const fetchMock = vi.fn(async () => ({ ok: true, status: 200, json: async () => report, text: async () => JSON.stringify(report) }));
    vi.stubGlobal("fetch", fetchMock);
    const value = serializeScore(parseScore({ tracks: [{ name: "Vocal", notes: [{ pitch: 60, start: 0, duration: 480 }] }] }));
    render(<ScoreField field={field} value={value} params={{ key_shift: 2, score: value, score_path: "" }} variant="inspector" onChange={vi.fn()} />);
    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Check for NNSVS" }));
    });
    await waitFor(() => expect(screen.getByText("1 check failed")).toBeTruthy());
    const [url, init] = fetchMock.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/scores/validate");
    expect(JSON.parse(String(init.body))).toMatchObject({ target: "nnsvs", context: { key_shift: 2, score_path: "" } });
    expect(JSON.parse(String(init.body)).context.score).toBeUndefined();
    expect(screen.getByText(/1 notes without a lyric/)).toBeTruthy();
  });

  it("shows a structured score request message and hint", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => ({
      ok: false, status: 422,
      json: async () => ({ code: "score.invalid", message: "Score cannot be checked.", hint: "Add a lyric.", issues: [{ field: "lyric" }] }),
    })));
    const value = serializeScore(parseScore({ tracks: [{ name: "Vocal", notes: [{ pitch: 60, start: 0, duration: 480 }] }] }));
    render(<ScoreField field={field} value={value} variant="inspector" onChange={vi.fn()} />);
    fireEvent.click(screen.getByRole("button", { name: "Check for NNSVS" }));
    expect((await screen.findByText(/Score cannot be checked/)).textContent).toContain("Hint: Add a lyric.");
  });

  it("imports a file through the server and replaces the score as one undoable step", async () => {
    const imported = serializeScore(parseScore({ title: "From file", tracks: [{ name: "Piano", notes: [{ pitch: 67, start: 0, duration: 960 }] }] }));
    const fetchMock = vi.fn(async () => ({ ok: true, status: 200, json: async () => ({ score: imported, warnings: ["tempo changes after the first were dropped"], format: "midi" }), text: async () => "" }));
    vi.stubGlobal("fetch", fetchMock);
    const onChange = vi.fn();
    render(<ScoreField field={field} value="" variant="node" onChange={onChange} />);
    fireEvent.click(screen.getByRole("button", { name: "Open the full score editor" }));
    const dialog = screen.getByRole("dialog");
    const input = dialog.querySelector("input[type='file']") as HTMLInputElement;
    const file = new File([new Uint8Array([77, 84, 104, 100])], "song.mid", { type: "audio/midi" });
    Object.defineProperty(file, "arrayBuffer", { value: async () => new Uint8Array([77, 84, 104, 100]).buffer });
    await act(async () => {
      fireEvent.change(input, { target: { files: [file] } });
    });
    await waitFor(() => expect(onChange).toHaveBeenCalled());
    expect(lastScore(onChange).title).toBe("From file");
    expect(within(dialog).getByText(/tempo changes after the first were dropped/)).toBeTruthy();
    const body = JSON.parse(String((fetchMock.mock.calls[0] as unknown as [string, RequestInit])[1].body));
    expect(body).toEqual({ filename: "song.mid", content: "TVRoZA==" });
    fireEvent.click(within(dialog).getByRole("button", { name: "Undo" }));
    expect(lastScore(onChange).tracks[0].notes).toHaveLength(0);
  });

  it("replaces its score when the parameter changes from outside, without echoing it back", () => {
    const onChange = vi.fn();
    const { rerender } = render(<ScoreField field={field} value="" variant="node" onChange={onChange} />);
    const next = serializeScore(parseScore({ tracks: [{ name: "Vocal", notes: [{ pitch: 70, start: 0, duration: 480 }] }] }));
    rerender(<ScoreField field={field} value={next} variant="node" onChange={onChange} />);
    expect(screen.getByRole("button", { name: /A#4|Bb4/ })).toBeTruthy();
    expect(onChange).not.toHaveBeenCalled();
    rerender(<ScoreField field={field} value="{broken" variant="node" onChange={onChange} />);
    expect(screen.getByRole("alert").textContent).toMatch(/could not be read/);
  });
});
