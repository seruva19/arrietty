import { describe, expect, it } from "vitest";
import fixture from "../../../tests/fixtures/score_v1.json";
import {
  createScore,
  keyInterval,
  overlappingNotes,
  parseScore,
  pitchName,
  scoreFromValue,
  serializeScore,
  transposeChord,
  ScoreError,
} from "./score-model";

describe("score model", () => {
  it("writes the shared fixture byte for byte as the Python model does", () => {
    const canonical = JSON.stringify(fixture);
    expect(serializeScore(parseScore(fixture))).toBe(canonical);
    expect(serializeScore(parseScore(canonical))).toBe(canonical);
  });

  it("serialises independently of input order and omitted defaults", () => {
    const a = parseScore({ tracks: [{ name: "A", notes: [{ pitch: 64, start: 480, duration: 480 }, { pitch: 60, start: 0, duration: 480, velocity: 96 }] }] });
    const b = parseScore(JSON.stringify({ version: 1, format: "arrietty.score", ppq: 480, meter: [4, 4], key: "C", tempo: 120, tracks: [{ notes: [{ duration: 480, start: 0, pitch: 60 }, { velocity: 96, pitch: 64, duration: 480, start: 480 }], name: "A", program: 0, drum: false }] }));
    expect(serializeScore(a)).toBe(serializeScore(b));
    expect(JSON.parse(serializeScore(a)).tracks[0].notes[0]).toEqual({ pitch: 60, start: 0, duration: 480, velocity: 96 });
  });

  it("keeps fractional tempo and grows bars to cover notes and chords", () => {
    const score = parseScore({ tempo: 92.5, bars: 1, tracks: [{ name: "A", notes: [{ pitch: 60, start: 3840, duration: 10 }] }], chords: [{ bar: 5, beat: 0, symbol: "C" }] });
    expect(score.bars).toBe(6);
    expect(serializeScore(score)).toContain('"tempo":92.5');
  });

  it.each([
    [{ version: 2, tracks: [{ name: "A" }] }, "Unsupported score version"],
    [{ tracks: [] }, "at least one track"],
    [{ tempo: 1000, tracks: [{ name: "A" }] }, "tempo"],
    [{ meter: [4, 3], tracks: [{ name: "A" }] }, "beat unit"],
    [{ key: "H", tracks: [{ name: "A" }] }, "key"],
    [{ tracks: [{ name: "A", notes: [{ pitch: 128, start: 0, duration: 1 }] }] }, "pitch"],
    [{ tracks: [{ name: "A", notes: [{ pitch: 60, start: 0.5, duration: 1 }] }] }, "integer"],
    [{ tracks: [{ name: "A" }], chords: [{ bar: 0, beat: 0, symbol: "not a chord" }] }, "chord"],
  ])("refuses %j", (document, message) => {
    expect(() => parseScore(document)).toThrow(ScoreError);
    expect(() => parseScore(document)).toThrow(message);
  });

  it("treats an empty parameter as a blank score and reports a broken one", () => {
    expect(scoreFromValue("")).toEqual({ score: expect.objectContaining({ bars: 4 }), error: null });
    expect(scoreFromValue("{nope").error).toMatch(/not valid JSON/);
    expect(serializeScore(createScore())).toBe(serializeScore(parseScore(serializeScore(createScore()))));
  });

  it("names Arrietty in version compatibility errors", () => {
    expect(() => parseScore({ version: 2, tracks: [{ name: "A" }] })).toThrow(
      "Unsupported score version 2; Arrietty reads version 1",
    );
  });

  it("finds overlaps, names pitches in the key and moves chords", () => {
    const track = parseScore({ tracks: [{ name: "A", notes: [{ pitch: 60, start: 0, duration: 2000 }, { pitch: 62, start: 480, duration: 100 }, { pitch: 65, start: 2000, duration: 10 }] }] }).tracks[0];
    expect(overlappingNotes(track).map(([a, b]) => [a.pitch, b.pitch])).toEqual([[60, 62]]);
    expect(pitchName(61, "Eb")).toBe("Db4");
    expect(pitchName(61, "D")).toBe("C#4");
    expect(keyInterval("C", "G")).toBe(-5);
    expect(keyInterval("C", "F")).toBe(5);
    expect(transposeChord("Bb7/D", 2, "C")).toBe("C7/E");
  });
});
