// @vitest-environment jsdom
import { describe, expect, it } from "vitest";
import golden from "./daw_parity_golden.json";
import { computePanGains } from "../webAudioStemMixer";
import {
  dbToLinearMuted,
  evalAutomationCurve,
  hannFadeIn,
  hannFadeOut,
  isEditableEventTarget,
  parseWebMidiMessage,
  secToFrames,
} from "./dawParityMath";

describe("DAW dry parity against shared analytical golden fixture", () => {
  it("matches sec_to_frames, db_to_linear_muted, pan_gains, Hann fades, and step automation", () => {
    for (const c of golden.sec_to_frames) {
      expect(secToFrames(c.sec, c.sr)).toBe(c.expected);
    }
    for (const c of golden.db_to_linear_muted) {
      expect(dbToLinearMuted(c.db)).toBeCloseTo(c.expected, 6);
    }
    for (const c of golden.pan_gains) {
      const g = computePanGains(c.pan);
      expect(g.left).toBeCloseTo(c.left, 6);
      expect(g.right).toBeCloseTo(c.right, 6);
    }
    for (const [nStr, expected] of Object.entries(golden.hann_fade_in)) {
      const actual = hannFadeIn(Number(nStr));
      expect(actual.length).toBe(expected.length);
      actual.forEach((v, i) => expect(v).toBeCloseTo(expected[i], 6));
    }
    for (const [nStr, expected] of Object.entries(golden.hann_fade_out)) {
      const actual = hannFadeOut(Number(nStr));
      expect(actual.length).toBe(expected.length);
      actual.forEach((v, i) => expect(v).toBeCloseTo(expected[i], 6));
    }
    const pts = golden.automation_step_interp.points.map(([t, v]) => [t, v] as const);
    for (const c of golden.automation_step_interp.cases) {
      const db = evalAutomationCurve(pts, c.query_sec);
      expect(db).toBeCloseTo(c.expected_db, 6);
      expect(dbToLinearMuted(db)).toBeCloseTo(c.expected_linear, 6);
    }
  });

  it("parses WebMIDI channel nibble and treats 0x9n velocity 0 as note_off", () => {
    expect(parseWebMidiMessage(new Uint8Array([0x92, 60, 100]))).toEqual({
      kind: "note_on",
      channel: 2,
      pitch: 60,
      velocity: 100,
    });
    expect(parseWebMidiMessage(new Uint8Array([0x92, 60, 0]))).toEqual({
      kind: "note_off",
      channel: 2,
      pitch: 60,
      velocity: 0,
    });
    expect(parseWebMidiMessage(new Uint8Array([0x85, 64, 40]))).toEqual({
      kind: "note_off",
      channel: 5,
      pitch: 64,
      velocity: 40,
    });
  });

  it("guards keyboard shortcuts inside editable targets", () => {
    const input = document.createElement("input");
    const textarea = document.createElement("textarea");
    const div = document.createElement("div");
    expect(isEditableEventTarget(input)).toBe(true);
    expect(isEditableEventTarget(textarea)).toBe(true);
    expect(isEditableEventTarget(div)).toBe(false);
  });
});
