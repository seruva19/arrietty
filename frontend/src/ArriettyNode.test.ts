import { describe, expect, it } from "vitest";
import { portColors, portFallbackColor } from "./ArriettyNode";

// Port kinds emitted by the backend node specs (src/arrietty/model_backends
// and src/arrietty/graph_catalog.py). Every kind must map to a palette colour,
// otherwise the handle silently renders in the neutral fallback grey.
const backendPortKinds = [
  "workspace",
  "dataset_source",
  "dataset_recipe",
  "dataset",
  "model",
  "model_assets",
  "conditioning",
  "adapter",
  "adapter_targeting",
  "optimizer",
  "scheduler",
  "loop",
  "memory",
  "runtime",
  "logging",
  "checkpointing",
  "output",
  "artifacts",
  "samples",
  "artifact_collection",
  "checkpoint_collection",
  "sample_collection",
  "metrics_stream",
  "cache",
  "guidance",
  "prompt",
  "lyrics",
  "sketch",
  "loss",
  "condition_dropout",
  "adapter_ref",
  "eval_prompt",
];

describe("portColors", () => {
  it("covers every backend port kind", () => {
    const missing = backendPortKinds.filter((kind) => !portColors[kind]);
    expect(missing).toEqual([]);
  });

  it("has no palette entry equal to the neutral fallback", () => {
    const fallbacks = Object.entries(portColors).filter(([, color]) => color === portFallbackColor);
    expect(fallbacks).toEqual([]);
  });

  it("uses well-formed hex colours", () => {
    for (const [kind, color] of Object.entries(portColors)) {
      expect(color, kind).toMatch(/^#[0-9a-f]{6}$/);
    }
  });

  it("gives model_assets its own colour, distinct from model", () => {
    expect(portColors.model_assets).toBeDefined();
    expect(portColors.model_assets).not.toBe(portColors.model);
    const sameColor = Object.entries(portColors).filter(
      ([kind, color]) => kind !== "model_assets" && color === portColors.model_assets,
    );
    expect(sameColor).toEqual([]);
  });
});
