import { expect, it } from "vitest";
import { matchesNodeQuery } from "./studio-utils";
import { buildContextResults } from "./studio-context-results";

it.each([
  ["Reverb", "model_ddsp_timbre"], ["Fade", "audio_edit_stitch"], ["Fade", "audio_postprocess"],
  ["Limiter", "audio_dynamics"], ["Compressor", "audio_dynamics"], ["EQ", "audio_eq"],
  ["Gate", "audio_slicer"], ["Normalize", "audio_postprocess"],
])("finds %s in %s from the catalog and command menu", (query, type) => {
  const node = { type, title: "Audio", category: "data" };
  expect(matchesNodeQuery(node, query)).toBe(true);
  expect(buildContextResults([node], query, true)).toHaveLength(1);
});
