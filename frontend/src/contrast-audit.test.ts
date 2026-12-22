import { themeOptions } from "./studio-model";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { AUDIT_CASES, colorMix, compositeOver, contrastRatio, parseColor, parseThemes, runAudit, type AuditRow } from "./contrast-audit";

const here = dirname(fileURLToPath(import.meta.url));
// CONTRAST_TOKENS_CSS / CONTRAST_READINESS_CSS let the coordinator re-audit a
// saved snapshot (e.g. the retained *.before.css files) against current cases.
const tokensCss = readFileSync(process.env.CONTRAST_TOKENS_CSS ?? resolve(here, "styles/tokens.css"), "utf8");
const readinessCss = readFileSync(process.env.CONTRAST_READINESS_CSS ?? resolve(here, "styles/readiness.css"), "utf8");

const nodesCss = readFileSync(resolve(here, "styles/nodes.css"), "utf8");
const nodeSmartCss = readFileSync(resolve(here, "styles/node-smart.css"), "utf8");
const reviewCss = readFileSync(resolve(here, "styles/review.css"), "utf8");
const canvasCss = readFileSync(resolve(here, "styles/canvas.css"), "utf8");
const navigationCss = readFileSync(resolve(here, "styles/canvas-navigation.css"), "utf8");
const shellCss = readFileSync(resolve(here, "styles/shell.css"), "utf8");
const panelsCss = readFileSync(resolve(here, "styles/panels.css"), "utf8");
const nodeSource = readFileSync(resolve(here, "ArriettyNode.tsx"), "utf8");
const modelSource = readFileSync(resolve(here, "studio-model.ts"), "utf8");
const workspaceSource = readFileSync(resolve(here, "StudioWorkspace.tsx"), "utf8");

const themes = parseThemes(tokensCss);
const rows = runAudit(themes);

function renderMarkdown(auditRows: AuditRow[]): string {
  const lines: string[] = [
    "# W2-22 WCAG AA contrast audit",
    "",
    "Computed from `frontend/src/styles/tokens.css` palettes and the real surfaces",
    "where `--text-muted` text and badge variants render (see `bg` descriptions).",
    "Foreground/background alpha and `color-mix` tinting are composited before the",
    "sRGB relative-luminance ratio. Gate: 4.5:1 small text, 3.0:1 icon glyphs.",
    "",
  ];
  for (const theme of Object.keys(themes)) {
    lines.push(`## ${theme}`, "", "| id | selector | fg | bg | fg source | fg effective | bg effective | ratio | gate | pass |", "|---|---|---|---|---|---|---|---|---|---|");
    for (const r of auditRows.filter((row) => row.theme === theme)) {
      lines.push(`| ${r.id} | ${r.usage} | ${r.fgDesc} | ${r.bgDesc} | ${r.fgResolved} | ${r.fgEffective} | ${r.bgResolved} | ${r.ratio.toFixed(3)} | ${r.threshold}:1${r.gate === "info" ? " (info)" : ""} | ${r.pass ? "PASS" : "FAIL"} |`);
    }
    lines.push("");
  }
  return lines.join("\n");
}

describe("WCAG color calculations", () => {
  it("matches known luminance contrast ratios", () => {
    const black = parseColor("#000000");
    const white = parseColor("#ffffff");
    expect(contrastRatio(black, white)).toBeCloseTo(21, 10);
    expect(contrastRatio(white, black)).toBeCloseTo(21, 10);
    expect(contrastRatio(black, black)).toBeCloseTo(1, 10);
    expect(contrastRatio({ ...black, a: 0.5 }, white)).toBeCloseTo(3.9766530249, 9);
  });

  it("composites alpha and premultiplied color mixes", () => {
    const red = parseColor("#ff0000");
    const blue = parseColor("#0000ff");
    const transparent = parseColor("transparent");
    const white = parseColor("#ffffff");
    const quarterRed = colorMix(red, 25, transparent, 75);
    expect(quarterRed).toEqual({ r: 255, g: 0, b: 0, a: 0.25 });
    expect(compositeOver(quarterRed, white)).toEqual({ r: 255, g: 191.25, b: 191.25, a: 1 });
    // Percentages summing to 50% preserve the mixed channels but halve alpha.
    expect(colorMix(red, 25, blue, 25)).toEqual({ r: 127.5, g: 0, b: 127.5, a: 0.5 });
  });
});

describe("W2-22 contrast gate", () => {
  it("audits all six effective palettes", () => {
    expect(Object.keys(themes).sort()).toEqual(["dusk", "ember", "midnight", "moss", "ocean", "paper"]);
    const fallback = themes["midnight"];
    for (const [name, palette] of Object.entries(themes)) {
      for (const token of ["--text-muted", "--text-secondary", "--bg", "--sidebar-bg", "--surface", "--surface-raised", "--control-bg", "--topbar-bg", "--statusbar-bg", "--accent", "--accent-dim", "--success", "--warning", "--danger"]) {
        expect(palette[token] ?? fallback[token], `${name} is missing ${token}`).toBeTruthy();
      }
    }
  });

  it("keeps primary and secondary text readable on chrome, controls and drawer surfaces", () => {
    expect(themeOptions.map(({ label }) => label.toLowerCase()).sort()).toEqual(["amber", "atelier", "dusk", "midnight", "ocean", "paper"]);
    const right = readFileSync(resolve(here, "styles/right-panel.css"), "utf8");
    expect(right).toMatch(/\.runtime-panel\s*\{[^}]*background: var\(--surface-inset\)/);
    expect(panelsCss).toMatch(/\.right-drawer-panel\s*\{[^}]*background: var\(--surface\)/);
    for (const { id } of themeOptions) {
      const color = (token: string) => parseColor(themes[id]["--" + token]);
      for (const surface of ["bg", "sidebar-bg", "surface", "surface-raised", "surface-hover", "surface-inset",
        "surface-glass", "control-bg", "topbar-bg", "statusbar-bg"]) {
        const bg = compositeOver(color(surface), color("bg"));
        if (id === "midnight") expect(Math.max(bg.r, bg.g, bg.b), surface).toBeLessThan(64);
        for (const ink of ["text", "text-secondary"]) {
          expect(contrastRatio(color(ink), bg), id + " " + ink + " on " + surface).toBeGreaterThanOrEqual(4.5);
        }
      }
    }
  });

  it("keeps Paper card edges and connected ports distinct from the canvas and card", () => {
    const paper = themes.paper;
    for (const surface of ["--bg", "--surface", "--surface-raised"]) {
      for (const ink of ["--node-outline", "--accent"]) {
        expect(contrastRatio(parseColor(paper[ink]), parseColor(paper[surface])), ink + " on " + surface).toBeGreaterThanOrEqual(3);
      }
    }
    expect(nodesCss).toContain("border: 1px solid var(--node-outline, var(--border))");
    expect(canvasCss).toMatch(/body\[data-theme="paper"\][^{]*\.handle-connected\s*\{[^}]*background-color: var\(--accent\)/);
  });

  it("uses muted theme colors for the minimap and readable transport and Hub controls", () => {
    expect(workspaceSource).toMatch(/nodeColor=\{[^}]*var\(--map-output\)[^}]*var\(--map-node\)/);
    expect(canvasCss).toContain("--map-output: color-mix(in srgb, var(--text-secondary) 60%, var(--accent))");
    expect(canvasCss).toContain("--map-node: color-mix(in srgb, var(--text-muted) 85%, var(--surface))");
    for (const [theme, palette] of Object.entries(themes)) {
      const color = (key: string) => parseColor(palette["--" + key]);
      for (const [ink, surface] of [["run-btn-text", "run-btn-bg"], ["run-btn-hover-text", "run-btn-hover-bg"],
        ["text-secondary", "control-bg"], ["text-muted", "control-bg"]]) {
        expect(contrastRatio(color(ink), color(surface)), theme + " " + ink).toBeGreaterThanOrEqual(4.5);
      }
      for (const control of [color("run-btn-bg"), color("text-muted"),
        colorMix(color("text-muted"), 85, color("surface"), 15),
        colorMix(color("text-secondary"), 60, color("accent"), 40)]) {
        expect(contrastRatio(control, color("surface")), theme).toBeGreaterThanOrEqual(3);
      }
    }
  });

  it("gives moss its own readable run and edge action colors", () => {
    if (process.env.CONTRAST_TOKENS_CSS) return;
    const moss = themes.moss;
    for (const token of [
      "--run-btn-text", "--run-btn-bg", "--run-btn-border", "--run-btn-hover-text", "--run-btn-hover-bg", "--run-btn-hover-border",
      "--edge-action-text", "--edge-action-bg", "--edge-action-border", "--edge-action-shadow",
      "--edge-action-hover-text", "--edge-action-hover-bg", "--edge-action-hover-border",
    ]) expect(moss[token], `moss is missing ${token}`).toBeTruthy();
    const background = (token: string, surface: string) => compositeOver(parseColor(moss[token]), parseColor(moss[surface]));
    expect(contrastRatio(parseColor(moss["--run-btn-text"]), background("--run-btn-bg", "--topbar-bg"))).toBeGreaterThanOrEqual(4.5);
    expect(contrastRatio(parseColor(moss["--run-btn-hover-text"]), background("--run-btn-hover-bg", "--topbar-bg"))).toBeGreaterThanOrEqual(4.5);
    expect(contrastRatio(parseColor(moss["--edge-action-text"]), background("--edge-action-bg", "--bg"))).toBeGreaterThanOrEqual(3);
    expect(contrastRatio(parseColor(moss["--edge-action-hover-text"]), background("--edge-action-hover-bg", "--bg"))).toBeGreaterThanOrEqual(3);
  });

  it("readiness badge styles still match the audited construction", () => {
    // Snapshot re-audits (CONTRAST_*_CSS) intentionally skip source anchoring.
    if (process.env.CONTRAST_READINESS_CSS) {
      return;
    }
    // If badge tint percentages or token bindings change, update the audit cases
    // in contrast-audit.ts — this keeps the test anchored to real source.
    expect(readinessCss).toMatch(/\.release-badge\.support-implemented\s*\{[^}]*color-mix\(in srgb, var\(--success\) 10%, transparent\)[^}]*color:\s*var\(--success\)/);
    expect(readinessCss).toMatch(/\.release-badge\.support-limited\s*\{[^}]*color-mix\(in srgb, var\(--warning\) 9%, transparent\)[^}]*color:\s*var\(--warning\)/);
    expect(readinessCss).toMatch(/\.release-badge\.support-experimental,\s*\.release-badge--terms\s*\{[^}]*var\(--control-bg\)[^}]*color:\s*var\(--text-muted\)/);
    expect(readinessCss).toMatch(/\.release-badge\s*\{[^}]*color-mix\(in srgb, var\(--accent\) 9%, transparent\)[^}]*color:\s*var\(--text-secondary\)/);
    // W2-22 scoped overrides that the audit cases model as effective styles.
    expect(readinessCss).toMatch(/\.score-key\s*\{[^}]*color:\s*var\(--text\)/);
    expect(readinessCss).toMatch(/\.sample-row\.active \.sample-ab-badge,\s*\.panel-eyebrow b\s*\{[^}]*color:\s*var\(--accent-hover\)/);
    expect(readinessCss).toMatch(/\.sidebar-category-arrow\s*\{[^}]*opacity:\s*0\.9/);
    expect(readinessCss).toMatch(/\.canvas-empty-icon\s*\{[^}]*opacity:\s*0\.9/);
    expect(readinessCss).toMatch(/\.crash-shell \.crash-card pre\s*\{[^}]*color:\s*var\(--text\)/);
    expect(readinessCss).toMatch(/\.error-toast-icon\s*\{[^}]*color-mix\(in srgb, var\(--danger\) 70%, #000000\)/);
  });

  it("covers every category, active surface, and the previously omitted text", () => {
    const categoryNames = ["core", "data", "model", "training", "execution", "evaluation", "neutral", "fallback"];
    const ids = new Set(AUDIT_CASES.filter((c) => c.gate === "text").map((c) => c.id));
    expect(ids.has("muted:collapsed-stage")).toBe(true);
    expect(ids.has("muted:collapsed-stage-hover")).toBe(true);
    expect(ids.has("badge:node-issue-count")).toBe(true);
    expect(ids.has("badge:node-issue-count-active")).toBe(true);
    for (const name of ["fallback-grid", "connection-compatible-grid"]) {
      for (const id of [`muted:node-card-${name}`, `muted:port-count-${name}`, `muted:port-count-${name}-compatible`, `muted:port-count-${name}-trainer-compatible`]) {
        expect(ids.has(id), `missing grid text gate ${id}`).toBe(true);
      }
    }
    for (const name of categoryNames) {
      for (const id of [
        `badge:node-cat-${name}`, `badge:node-cat-${name}-active`, `badge:node-initial-${name}`,
        `muted:node-card-${name}`, `muted:port-count-${name}`, `muted:port-count-${name}-compatible`,
        `muted:port-count-${name}-trainer-compatible`,
      ]) expect(ids.has(id), `missing text gate ${id}`).toBe(true);
    }
    expect(new Set(AUDIT_CASES.map((c) => c.id)).size).toBe(AUDIT_CASES.length);
    for (const theme of Object.keys(themes)) {
      expect(rows.filter((r) => r.theme === theme).length).toBe(AUDIT_CASES.length);
    }
  });

  it("anchors added cases to actual CSS, inline category colors, and focus/connection states", () => {
    const categoryMap = /export const catColors: Record<string, string> = \{([^}]*)\}/.exec(modelSource)?.[1];
    expect(categoryMap).toBeTruthy();
    const colors = Object.fromEntries([...categoryMap!.matchAll(/(\w+): "(#[0-9a-f]{6})"/g)].map((m) => [m[1], m[2]]));
    expect(colors).toMatchObject({
      core: "#64748b",
      data: "#d99b38",
      model: "#6aa9f8",
      training: "#b392f5",
      evaluation: "#dfb056",
    });
    expect(nodeSource).toContain('from "./studio-ui"');
    expect(nodeSource).toContain("catColors[data.category] || catFallbackColor");
    expect(nodeSource).toMatch(/className="node-header" style=\{\{ "--node-cat-color": color/);
    for (const [name, value] of Object.entries({
      core: colors.core,
      data: colors.data,
      model: colors.model,
      training: colors.training,
      execution: "#6b7280",
      evaluation: colors.evaluation,
      neutral: "#6b7280",
      fallback: "#6b7280",
    })) {
      expect(AUDIT_CASES.find((c) => c.id === `badge:node-cat-${name}`)?.fgDesc).toContain(value);
    }
    for (const name of ["core", "data", "model", "training", "execution", "neutral"]) {
      expect(nodesCss).toContain(`.cat-${name} {\n  --node-cat-color: var(--cat-${name});`);
    }
    expect(nodesCss).toMatch(/\.node-card\s*\{[^}]*background:\s*color-mix\(in srgb, var\(--surface\) 96%, var\(--node-cat-color, transparent\)\)/);
    expect(nodesCss).toMatch(/\.node-card\.run-active\s*\{[^}]*background:\s*color-mix\(in srgb, var\(--surface\) 88%, var\(--success\) 12%\)/);
    expect(nodesCss).toMatch(/\.node-card\.connection-compatible\s*\{[^}]*background:\s*color-mix\(in srgb, var\(--surface\) 92%, rgba\(94, 162, 142, 0\.12\)\)/);
    expect(nodesCss).toMatch(/\.node-card\.run-active \.node-header\s*\{[^}]*background:\s*color-mix\(in srgb, var\(--surface-raised\) 78%, var\(--success\) 22%\)/);
    expect(nodesCss).toMatch(/\.node-header-category\s*\{[^}]*color:\s*color-mix\(in srgb, var\(--node-cat-color\) 20%, var\(--text\)\)/);
    expect(nodesCss).toMatch(/\.node-header-icon\s*\{[^}]*background:\s*color-mix\(in srgb, var\(--node-cat-color\) 24%, var\(--surface\)\);[^}]*color:\s*var\(--text\)/);
    expect(nodeSmartCss).toMatch(/\.node-issue-count\s*\{[^}]*background:\s*color-mix\(in srgb, var\(--warning\) 18%, transparent\);[^}]*color:\s*var\(--text\)/);
    expect(nodesCss).toMatch(/\.node-port-count\s*\{[^}]*color:\s*var\(--text\)/);
    expect(nodesCss).toMatch(/\.node-port-row\.compatible\s*\{[^}]*var\(--success\) 12%/);
    expect(nodesCss).toMatch(/\.node-card\.tone-trainer \.node-port-row\.compatible\s*\{[^}]*var\(--success\) 18%/);
    expect(nodesCss).not.toMatch(/\.node-port-count\s*\{[^}]*opacity\s*:/);
    expect(nodesCss).not.toMatch(/\.node-port-(?:row|label)\.dimmed\s*\{[^}]*opacity\s*:/);
    expect(nodesCss).toMatch(/\.node-card\.connection-muted\s*\{[^}]*border-style:\s*dashed;[^}]*box-shadow:\s*none/);
    expect(nodesCss).not.toMatch(/\.node-card\.connection-muted\s*\{[^}]*(?:opacity|filter)\s*:/);
    expect(nodesCss).toMatch(/\.node-card\.control-bypassed\s*\{[^}]*border-style:\s*dashed;[^}]*box-shadow:\s*none/);
    expect(nodesCss).not.toMatch(/\.node-card\.control-bypassed(?:\s*>\s*:not\(\.node-header\)|\s+\.node-body)?\s*\{[^}]*opacity\s*:/);
    expect(navigationCss).toMatch(/\.canvas-area \.node-card\.focus-muted\s*\{[^}]*border-style:\s*dashed;[^}]*box-shadow:\s*none/);
    expect(navigationCss).not.toMatch(/\.node-card\.focus-muted\s*\{[^}]*(?:opacity|filter)\s*:/);
    expect(canvasCss).toMatch(/\.react-flow__handle\.handle-dimmed\s*\{[^}]*opacity:\s*0\.28/);
    expect(canvasCss).toMatch(/\.canvas-area\s*\{[^}]*background:\s*var\(--bg\)/);
    expect(workspaceSource).toMatch(/<Background variant=\{BackgroundVariant\.Dots\}[^>]*color="var\(--bg-grid\)"/);
    expect(nodeSmartCss).toMatch(/\.node-toggle-track\.active\s*\{[^}]*background:\s*var\(--accent\)/);
    expect(nodeSmartCss).toMatch(/\.node-toggle-thumb\s*\{[^}]*background:\s*#fff/);
    expect(reviewCss).toMatch(/\.sample-row\.active\s*\{[^}]*background:\s*var\(--accent-dim\)/);
    expect(reviewCss).toMatch(/\.sample-player\s*\{[^}]*background:\s*color-mix\(in srgb, var\(--surface-raised\) 88%, transparent\)/);
    expect(reviewCss).toMatch(/\.sample-play-button\s*\{[^}]*background:\s*var\(--accent-dim\);[^}]*color:\s*var\(--accent\)/);
    expect(reviewCss).toMatch(/\.sample-play-button:hover\s*\{[^}]*background:\s*color-mix\(in srgb, var\(--accent-dim\) 70%, var\(--accent\) 12%\)/);
    expect(navigationCss).toMatch(/\.canvas-stage-controls button\.collapsed\s*\{[^}]*color:\s*var\(--text-muted\);[^}]*text-decoration:\s*line-through/);
    expect(navigationCss).not.toMatch(/\.canvas-stage-controls button\.collapsed\s*\{[^}]*opacity\s*:/);
    expect(navigationCss).toMatch(/\.canvas-toolbar button:hover,\s*\.canvas-toolbar button\.active\s*\{[^}]*background:\s*var\(--surface-hover\)/);
    expect(shellCss).toMatch(/\.drawer-btn-primary\s*\{[^}]*background:\s*color-mix\(in srgb, var\(--accent\) 70%, #000000\);[^}]*color:\s*#fff/);
    expect(shellCss).toMatch(/\.drawer-btn-primary:hover\s*\{[^}]*background:\s*color-mix\(in srgb, var\(--accent-hover\) 70%, #000000\)/);
    expect(panelsCss).toMatch(/\.sidebar-node-add\s*\{[^}]*background:\s*color-mix\(in srgb, var\(--accent\) 70%, #000000\);[^}]*color:\s*#fff/);
    expect(panelsCss).toMatch(/\.sidebar-node-add:hover\s*\{[^}]*background:\s*color-mix\(in srgb, var\(--accent-hover\) 70%, #000000\)/);
  });

  it("every --text-muted and badge pair meets WCAG AA", () => {
    const failures = rows.filter((r) => r.gate !== "info" && !r.pass);
    const detail = failures
      .map((r) => `  ${r.theme} ${r.id}: ${r.ratio.toFixed(2)} < ${r.threshold} (${r.fgDesc} on ${r.bgDesc})`)
      .join("\n");
    expect(failures, `contrast failures (${failures.length}):\n${detail}`).toEqual([]);
  });

  it("writes the numeric evidence report when CONTRAST_REPORT_DIR is set", () => {
    const dir = process.env.CONTRAST_REPORT_DIR;
    if (!dir) {
      expect(rows.length).toBeGreaterThan(0);
      return;
    }
    mkdirSync(dir, { recursive: true });
    writeFileSync(
      resolve(dir, "contrast-report.json"),
      JSON.stringify(
        {
          generated: "contrast-audit.test.ts",
          palettes: Object.keys(themes),
          gate: { text: 4.5, icon: 3.0 },
          cases: AUDIT_CASES.length,
          rows,
        },
        null,
        2,
      ),
    );
    writeFileSync(resolve(dir, "contrast-report.md"), renderMarkdown(rows));
  });
});
