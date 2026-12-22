import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const here = dirname(fileURLToPath(import.meta.url));
const read = (file: string) => readFileSync(resolve(here, file), "utf8");

describe("P0 UI regressions", () => {
  it("reserves space for drawer close buttons in both panels", () => {
    const panels = read("styles/panels.css");
    const rightPanel = read("styles/right-panel.css");
    expect(panels).toMatch(/\.sidebar-panel \.drawer-close--left\s*\{[^}]*position:\s*static;/);
    expect(rightPanel).toMatch(/(?:^|\n)\.drawer-pane-header\s*\{[^}]*padding-right:\s*52px;/);
  });

  it("keeps review text on defined tokens and marks every invalid field control", () => {
    const review = read("styles/review.css");
    expect(review).not.toContain("--text-primary");
    expect(review).toContain(".inspector-field--invalid input,");
    expect(review).toContain(".inspector-field--invalid textarea,");
    expect(review).toContain(".inspector-field--invalid select,");
    expect(review).toContain(".inspector-field--invalid .custom-select-trigger");
  });

  it("keeps inspector widget action buttons on shared drawer button styles", () => {
    const widgets: Array<[string, number]> = [
      ["DatasetFolderBuilder.tsx", 2],
      ["CrossRunComparison.tsx", 4],
      ["EvaluationCoverage.tsx", 3],
      ["SongRegionsEditorField.tsx", 12],
      ["PromptSuiteField.tsx", 7],
    ];
    for (const [file, minimumButtons] of widgets) {
      const source = read(file);
      const tags = source.match(/<button\b[^\n]*>/g) ?? [];
      expect(tags.length, `${file} button count`).toBeGreaterThanOrEqual(minimumButtons);
      for (const tag of tags) {
        expect(tag, `${file} leaves an action button unstyled`).toMatch(/className=(['"])drawer-btn(?:\s|\1)/);
      }
    }
    expect(read("styles/audio-review.css")).toContain(".prompt-suite button:not(.drawer-btn)");
    const review = read("styles/review.css");
    expect(review).toMatch(/\.path-field-row button\s*\{[^}]*background:\s*var\(--control-bg\)/);
    expect(review).toContain(".path-field-row button:hover:not(:disabled)");
  });
});

it("bounds advanced card controls and gives validation messages a tinted alert border", () => {
  expect(read("styles/nodes.css")).toMatch(/\.node-advanced-fields > \.nowheel\s*\{[^}]*max-height:[^}]*overflow-y: auto/);
  expect(read("styles/audio-review.css")).toMatch(/\.prompt-suite-error,\s*\.song-regions-error\s*\{[^}]*border-left:[^}]*background: color-mix/);
});
