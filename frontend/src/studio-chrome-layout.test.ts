import { readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { expect, it } from "vitest";

const css = (name: string) => readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), "styles", name + ".css"), "utf8");

it("bounds wide Runs between the header and the 44px footer", () => {
  const wide = css("panels").match(/\.right-drawer\.wide-review\s*\{([^}]*)\}/)![1];
  expect(wide).toContain("min(840px, 58vw");
  expect(wide).toContain("height: auto");
  expect(wide).toContain("bottom: 44px");
  expect(css("right-panel")).not.toContain(".wide-review");
});

it("reserves separate grid tracks for More and shrinkable event text", () => {
  expect(css("shell")).toMatch(/\.studio-footer\s*\{[^}]*grid-template-columns: minmax\(max-content, 1fr\) minmax\(0, 760px\) minmax\(260px, 1fr\)/);
  expect(css("canvas-navigation")).toMatch(/\.canvas-toolbar\s*\{[^}]*min-width: 0;[^}]*max-width: 100%/);
  expect(css("status")).toMatch(/\.status-log-trigger\s*\{[^}]*min-width: 0;[^}]*overflow: hidden/);
});

it("uses the native select arrow for output, GPU and library filters", () => {
  expect(css("tokens")).toMatch(/select\s*\{[^}]*appearance: auto;[^}]*background-image: none/);
  for (const file of ["tokens", "shell", "template-browser"]) {
    expect(css(file)).not.toMatch(/appearance:\s*none|background-image:\s*url\("data:image\/svg/);
  }
});

it("lifts Problems above the dock and offsets it past the open sidebar", () => {
  expect(css("problems")).toMatch(/\.problems-panel--open\s*\{[^}]*position: fixed;[^}]*left: calc\(var\(--active-left-rail\) \+ 12px\);[^}]*bottom: 60px/);
});
