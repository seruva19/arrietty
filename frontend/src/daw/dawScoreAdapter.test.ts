import { describe, expect, it } from "vitest";
import { dawNotesToScore, mergeEditedMidiNotes, midiNotesEqual, scoreToDawNotes } from "./dawScoreAdapter";
import type { DawMidiNote } from "./dawProjectState";
import { DEFAULT_PPQ } from "../score/score-model";

describe("dawScoreAdapter", () => {
  it("round-trips DawMidiNote[] through Score ticks at DEFAULT_PPQ", () => {
    const notes: DawMidiNote[] = [
      { pitch: 60, start_sec: 0, duration_sec: 0.5, velocity: 100 },
      { pitch: 64, start_sec: 0.5, duration_sec: 0.25, velocity: 88 },
      { pitch: 67, start_sec: 1.0, duration_sec: 1.0, velocity: 112 },
    ];
    const score = dawNotesToScore(notes, { bpm: 120, timeSigNum: 4, timeSigDen: 4, title: "Lead MIDI", durationSec: 4 });
    expect(score.ppq).toBe(DEFAULT_PPQ);
    expect(score.tempo).toBe(120);
    expect(score.meter).toEqual([4, 4]);
    expect(score.tracks[0].notes).toHaveLength(3);
    expect(score.tracks[0].notes[0].start).toBe(0);
    expect(score.tracks[0].notes[0].duration).toBe(480);

    const roundTrip = scoreToDawNotes(score);
    expect(midiNotesEqual(notes, roundTrip)).toBe(true);
  });

  it("clamps pitch, velocity, and minimum 1-tick duration and respects offsetSec", () => {
    const raw: DawMidiNote[] = [
      { pitch: 200, start_sec: 2.5, duration_sec: 0, velocity: 0 },
      { pitch: -5, start_sec: 2.0, duration_sec: 0.5, velocity: 150 },
    ];
    const score = dawNotesToScore(raw, { bpm: 120, timeSigNum: 4, timeSigDen: 4, offsetSec: 2.0 });
    expect(score.tracks[0].notes[0].pitch).toBe(0);
    expect(score.tracks[0].notes[0].velocity).toBe(127);
    expect(score.tracks[0].notes[1].pitch).toBe(127);
    expect(score.tracks[0].notes[1].velocity).toBe(1);
    expect(score.tracks[0].notes[1].duration).toBeGreaterThanOrEqual(1);

    const restored = scoreToDawNotes(score, { offsetSec: 2.0 });
    expect(restored[0].start_sec).toBeCloseTo(2.0, 4);
    expect(restored[1].start_sec).toBeCloseTo(2.5, 4);
  });

  it("detects equality within tolerance and inequality on pitch/time changes", () => {
    const a: DawMidiNote[] = [{ pitch: 60, start_sec: 0.5, duration_sec: 0.25, velocity: 96 }];
    const b: DawMidiNote[] = [{ pitch: 60, start_sec: 0.50001, duration_sec: 0.25, velocity: 96 }];
    const c: DawMidiNote[] = [{ pitch: 62, start_sec: 0.5, duration_sec: 0.25, velocity: 96 }];
    expect(midiNotesEqual(a, b)).toBe(true);
    expect(midiNotesEqual(a, c)).toBe(false);
  });

  it("preserves pre-offset notes intact when editing trimmed MIDI clips (offset_sec > 0)", () => {
    const raw: DawMidiNote[] = [
      { pitch: 60, start_sec: 1.0, duration_sec: 0.5, velocity: 90 },
      { pitch: 64, start_sec: 3.0, duration_sec: 0.5, velocity: 95 },
    ];
    const score = dawNotesToScore(raw, { bpm: 120, timeSigNum: 4, timeSigDen: 4, offsetSec: 2.0 });
    expect(score.tracks[0].notes).toHaveLength(1);
    expect(score.tracks[0].notes[0].pitch).toBe(64);

    // Edit only the visible note's pitch (64 -> 67)
    const editedScore = {
      ...score,
      tracks: [{ ...score.tracks[0], notes: [{ ...score.tracks[0].notes[0], pitch: 67 }] }],
    };
    const merged = mergeEditedMidiNotes(raw, editedScore, { offsetSec: 2.0 });
    expect(merged).toHaveLength(2);
    expect(merged[0]).toEqual({ pitch: 60, start_sec: 1.0, duration_sec: 0.5, velocity: 90 });
    expect(merged[1].pitch).toBe(67);
    expect(merged[1].start_sec).toBeCloseTo(3.0, 4);
  });
});
