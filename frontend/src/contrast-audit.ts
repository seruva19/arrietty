/**
 * W2-22 contrast audit helper.
 *
 * Parses the theme custom properties in styles/tokens.css, resolves the real
 * surfaces where `--text-muted` text and badge variants render (as declared in
 * the stylesheets under styles/), and computes WCAG 2.x sRGB relative-luminance
 * contrast ratios with alpha compositing. No framework dependencies.
 *
 * WCAG formulas:
 *   channel:  c8 = c/255; lin = c8 <= 0.04045 ? c8/12.92 : ((c8+0.055)/1.055)^2.4
 *   L = 0.2126 R + 0.7152 G + 0.0722 B   (on linearized channels)
 *   ratio = (Llighter + 0.05) / (Ldarker + 0.05)
 *
 * color-mix(in srgb, A p%, B q%) is evaluated with premultiplied (alpha-weighted)
 * channel interpolation, matching browser behavior for `transparent` mixes.
 */

export interface Rgba {
  r: number;
  g: number;
  b: number;
  a: number;
}

const TRANSPARENT: Rgba = { r: 0, g: 0, b: 0, a: 0 };
const WHITE: Rgba = { r: 255, g: 255, b: 255, a: 1 };
const BLACK: Rgba = { r: 0, g: 0, b: 0, a: 1 };

export function parseColor(raw: string): Rgba {
  const value = raw.trim().toLowerCase();
  if (value === "transparent") return { ...TRANSPARENT };
  if (value === "white") return { ...WHITE };
  if (value === "black") return { ...BLACK };
  if (value.startsWith("#")) {
    const hex = value.slice(1);
    if (hex.length === 3 || hex.length === 4) {
      const [r, g, b, a] = hex.split("").map((ch) => parseInt(ch + ch, 16));
      return { r, g, b, a: hex.length === 4 ? a / 255 : 1 };
    }
    if (hex.length === 6 || hex.length === 8) {
      const r = parseInt(hex.slice(0, 2), 16);
      const g = parseInt(hex.slice(2, 4), 16);
      const b = parseInt(hex.slice(4, 6), 16);
      const a = hex.length === 8 ? parseInt(hex.slice(6, 8), 16) / 255 : 1;
      return { r, g, b, a };
    }
    throw new Error(`Unsupported hex color: ${raw}`);
  }
  const match = /^rgba?\(\s*([\d.]+)\s*[, ]\s*([\d.]+)\s*[, ]\s*([\d.]+)\s*(?:[,/]\s*([\d.%]+)\s*)?\)$/.exec(value);
  if (match) {
    const alpha = match[4] === undefined ? 1 : match[4].endsWith("%") ? parseFloat(match[4]) / 100 : parseFloat(match[4]);
    return { r: parseFloat(match[1]), g: parseFloat(match[2]), b: parseFloat(match[3]), a: alpha };
  }
  throw new Error(`Unsupported color: ${raw}`);
}

/** CSS source-over compositing of fg over bg. */
export function compositeOver(fg: Rgba, bg: Rgba): Rgba {
  const a = fg.a + bg.a * (1 - fg.a);
  if (a <= 0) return { ...TRANSPARENT };
  return {
    r: (fg.r * fg.a + bg.r * bg.a * (1 - fg.a)) / a,
    g: (fg.g * fg.a + bg.g * bg.a * (1 - fg.a)) / a,
    b: (fg.b * fg.a + bg.b * bg.a * (1 - fg.a)) / a,
    a,
  };
}

/**
 * color-mix(in srgb, c1 w1%, c2 w2%).
 * Weights are normalized; if they sum below 100 the result alpha is scaled by
 * the sum. Channels interpolate premultiplied, so `X 10%, transparent` yields
 * rgba(X, 0.1) exactly like a browser.
 */
export function colorMix(c1: Rgba, w1: number, c2: Rgba, w2: number): Rgba {
  const sum = w1 + w2;
  if (sum <= 0) throw new Error("color-mix weights sum to zero");
  const n1 = w1 / sum;
  const n2 = w2 / sum;
  const alphaScale = Math.min(1, sum / 100);
  const a = n1 * c1.a + n2 * c2.a;
  if (a <= 0) return { ...TRANSPARENT };
  const out: Rgba = {
    r: (n1 * c1.a * c1.r + n2 * c2.a * c2.r) / a,
    g: (n1 * c1.a * c1.g + n2 * c2.a * c2.g) / a,
    b: (n1 * c1.a * c1.b + n2 * c2.a * c2.b) / a,
    a: a * alphaScale,
  };
  return out;
}

function linearChannel(c8: number): number {
  const s = c8 / 255;
  return s <= 0.04045 ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
}

export function relativeLuminance(c: Rgba): number {
  return 0.2126 * linearChannel(c.r) + 0.7152 * linearChannel(c.g) + 0.0722 * linearChannel(c.b);
}

/** WCAG contrast ratio. fg may be translucent; bg must be fully composited. */
export function contrastRatio(fg: Rgba, bg: Rgba): number {
  const effFg = fg.a >= 1 ? fg : compositeOver(fg, bg);
  const l1 = relativeLuminance(effFg);
  const l2 = relativeLuminance(bg);
  const lighter = Math.max(l1, l2);
  const darker = Math.min(l1, l2);
  return (lighter + 0.05) / (darker + 0.05);
}

/** Extract `:root` inherited base and `body[data-theme="x"]` token maps. */
export function parseThemes(css: string): Record<string, Record<string, string>> {
  let rootTokens: Record<string, string> = {};
  const rawThemes: Record<string, Record<string, string>> = {};
  const blockRe = /(:root|body\[data-theme="([a-z-]+)"\])\s*\{([^}]*)\}/g;
  let match: RegExpExecArray | null;
  while ((match = blockRe.exec(css)) !== null) {
    const tokens: Record<string, string> = {};
    const declRe = /(--[a-z0-9-]+)\s*:\s*([^;]+);/gi;
    let decl: RegExpExecArray | null;
    while ((decl = declRe.exec(match[3])) !== null) {
      tokens[decl[1].toLowerCase()] = decl[2].trim();
    }
    if (match[1] === ":root") {
      rootTokens = { ...rootTokens, ...tokens };
    } else {
      rawThemes[match[2]] = { ...rawThemes[match[2]], ...tokens };
    }
  }
  const themes: Record<string, Record<string, string>> = {};
  if (Object.keys(rootTokens).length > 0 && !rawThemes["moss"]) {
    themes["moss"] = { ...rootTokens };
  }
  for (const [name, tokens] of Object.entries(rawThemes)) {
    themes[name] = { ...rootTokens, ...tokens };
  }
  return themes;
}

export type ColorExpr = (get: (token: string) => Rgba) => Rgba;

export interface AuditCase {
  id: string;
  usage: string;
  /** "text" rows gate at 4.5 (small text); "icon" rows gate at 3.0; "info" rows are reported only. */
  gate: "text" | "icon" | "info";
  kind: "muted" | "badge" | "semantic" | "info";
  fgDesc: string;
  bgDesc: string;
  thresholdOverride?: number;
  fg: ColorExpr;
  bg: ColorExpr;
}

export interface AuditRow extends AuditCase {
  theme: string;
  fgResolved: string;
  fgEffective: string;
  bgResolved: string;
  ratio: number;
  threshold: number;
  pass: boolean;
}

const t =
  (token: string): ColorExpr =>
  (get) =>
    get(token);
const over =
  (f: ColorExpr, b: ColorExpr): ColorExpr =>
  (get) =>
    compositeOver(f(get), b(get));
const mix =
  (a: ColorExpr, wa: number, b: ColorExpr, wb: number): ColorExpr =>
  (get) =>
    colorMix(a(get), wa, b(get), wb);
const alphaOf =
  (c: ColorExpr, k: number): ColorExpr =>
  (get) => {
    const col = c(get);
    return { ...col, a: col.a * k };
  };
const lit =
  (raw: string): ColorExpr =>
  () =>
    parseColor(raw);

const muted = t("--text-muted");
const secondary = t("--text-secondary");
const text = t("--text");
const accent = t("--accent");
const success = t("--success");
const warning = t("--warning");
const danger = t("--danger");

const bg = t("--bg");
const sidebar = t("--sidebar-bg");
const surface = t("--surface");
const raised = t("--surface-raised");
const control = t("--control-bg");
const topbar = t("--topbar-bg");
const accentDim = t("--accent-dim");
const catNeutral = t("--cat-neutral");

// The header sets an inline color from studio-model.ts (unified catColors),
// aligned with each card's CSS category token.
const categories: { name: string; header: string; card: ColorExpr }[] = [
  { name: "core", header: "#64748b", card: t("--cat-core") },
  { name: "data", header: "#d99b38", card: t("--cat-data") },
  { name: "model", header: "#6aa9f8", card: t("--cat-model") },
  { name: "training", header: "#b392f5", card: t("--cat-training") },
  { name: "execution", header: "#6b7280", card: t("--cat-execution") },
  { name: "evaluation", header: "#dfb056", card: t("--cat-evaluation") },
  { name: "neutral", header: "#6b7280", card: catNeutral },
  { name: "fallback", header: "#6b7280", card: lit("transparent") },
];
const cardFor = (category: ColorExpr): ColorExpr => over(mix(surface, 96, category, 4), bg);
const compatibleRow = (card: ColorExpr, percent: number): ColorExpr =>
  over(mix(success, percent, lit("transparent"), 100 - percent), card);
const activeCard = mix(surface, 88, success, 12);
// connection-compatible replaces the active/normal card background.
const connectionCard = over(mix(surface, 92, lit("rgba(94, 162, 142, 0.12)"), 8), bg);
// The fallback and connection-compatible card fills are translucent, so the
// canvas grid dot can also lie beneath their text.
const grid = over(t("--bg-grid"), bg);
const fallbackGridCard = over(mix(surface, 96, lit("transparent"), 4), grid);
const connectionGridCard = over(mix(surface, 92, lit("rgba(94, 162, 142, 0.12)"), 8), grid);
const activeHeader = mix(raised, 78, success, 22);

/** Effective surfaces behind text, resolved to opaque colors per theme. */
const S = {
  bg,
  sidebar,
  surface,
  raised,
  control,
  topbar,
  /** statusbar-bg is rgba(…,~0.95) over the page background. */
  statusbar: over(t("--statusbar-bg"), bg),
  /** .inspector-section: surface 70% over the drawer/sidebar panel. */
  section: over(mix(surface, 70, lit("transparent"), 30), sidebar),
  /** .drawer-card: surface 82% over sidebar panel. */
  drawerCard: over(mix(surface, 82, lit("transparent"), 18), sidebar),
  /** .node-card: surface 96% + 4% category color (neutral shown; ±4% tint). */
  nodeCard: mix(surface, 96, catNeutral, 4),
  /** .score-key: raised 88% + 12% white (white piano keys). */
  scoreKey: mix(raised, 88, lit("#ffffff"), 12),
  /** .score-key.is-black: raised 70% + 30% black. */
  scoreKeyBlack: mix(raised, 70, lit("#000000"), 30),
  /** .crash-card pre: rgba(0,0,0,0.2) over card surface. */
  crashPre: over(lit("rgba(0,0,0,0.2)"), surface),
  /** .checkpoint-row/.workflow-run-row: rgba(255,255,255,0.015) over sidebar. */
  rowSubtle: over(lit("rgba(255,255,255,0.015)"), sidebar),
  /** .telemetry-kpi (0.018)/.drawer-list-item (0.02): worst is 0.02 over sidebar. */
  rowSubtle2: over(lit("rgba(255,255,255,0.02)"), sidebar),
  /** .sidebar-node-item:hover: rgba(255,255,255,0.05) over sidebar. */
  hoverRow: over(lit("rgba(255,255,255,0.05)"), sidebar),
  accentDimSidebar: over(accentDim, sidebar),
  accentDimSurface: over(accentDim, surface),
  accentDimRaised: over(accentDim, raised),
  /** .canvas-empty-kbd: rgba(255,255,255,0.04) over canvas bg. */
  kbd: over(lit("rgba(255,255,255,0.04)"), bg),
  /** .topbar-btn--stop: rgba(255,255,255,0.02) over topbar. */
  stopBtn: over(lit("rgba(255,255,255,0.02)"), topbar),
  /** .workflow-tab/.workflow-tab-add: rgba(255,255,255,0.02) over tabbar (= sidebar-bg). */
  tabPill: over(lit("rgba(255,255,255,0.02)"), sidebar),
  /** .status-log-popover: raised 96% over page bg. */
  statusPopover: over(mix(raised, 96, lit("transparent"), 4), bg),
  /** .studio-loading-indicator: raised 94% over page bg. */
  loading: over(mix(raised, 94, lit("transparent"), 6), bg),
  /** .custom-select-menu: raised 96% + 4% bg. */
  selectMenu: mix(raised, 96, bg, 4),
  /** .custom-select-trigger gradient top: raised 88% over control-bg parent (canvas toolbar label). */
  selectTrigger: over(mix(raised, 88, lit("transparent"), 12), control),
  /** .drawer-close: raised 92% over sidebar. */
  drawerClose: over(mix(raised, 92, lit("transparent"), 8), sidebar),
  /** .sample-player pill: raised 88% over the inspector section it sits in. */
  samplePlayer: over(mix(raised, 88, lit("transparent"), 12), over(mix(surface, 70, lit("transparent"), 30), sidebar)),
  /** .node-port-row.compatible: success 12% over node card. */
  portCompatible: over(mix(success, 12, lit("transparent"), 88), mix(surface, 96, catNeutral, 4)),
  /** readiness badge tints over the sidebar/inspector panel they render on. */
  badgeSuccess: over(mix(success, 10, lit("transparent"), 90), sidebar),
  badgeWarning: over(mix(warning, 9, lit("transparent"), 91), sidebar),
  badgeAccent: over(mix(accent, 9, lit("transparent"), 91), sidebar),
  badgeAccent8: over(mix(accent, 8, lit("transparent"), 92), sidebar),
  /** .node-preflight-status.*: semantic 13% tint over the raised preflight card. */
  preflightOk: over(mix(success, 13, lit("transparent"), 87), raised),
  preflightErr: over(mix(danger, 13, lit("transparent"), 87), raised),
  /** .node-run-stage: success 24% + surface 76%. */
  runStage: mix(success, 24, surface, 76),
  /** .error-toast: raised 94% + danger 6% over page bg. */
  errorToast: over(mix(raised, 94, danger, 6), bg),
};

const row = (
  id: string,
  usage: string,
  gate: AuditCase["gate"],
  kind: AuditCase["kind"],
  fgDesc: string,
  bgDesc: string,
  fg: ColorExpr,
  bgExpr: ColorExpr,
  thresholdOverride?: number,
): AuditCase => ({ id, usage, gate, kind, fgDesc, bgDesc, fg, bg: bgExpr, thresholdOverride });

/**
 * Every distinct (foreground, effective background) pair where --text-muted text
 * or a badge/status pill renders, per styles/*.css inspection. Thresholds:
 * 4.5:1 small text (all badge text is ≤11px), 3.0:1 icon-only glyphs.
 */
export const AUDIT_CASES: AuditCase[] = [
  // ---- --text-muted on each real surface ---------------------------------
  row("muted:bg", ".canvas-empty-text, .canvas-empty-icon", "text", "muted", "--text-muted", "--bg", muted, S.bg),
  row("muted:sidebar", ".sidebar-node-meta, .sidebar-category-header/count, .rail-count, .sidebar-footer, .runtime-panel .monitor-event", "text", "muted", "--text-muted", "--sidebar-bg", muted, S.sidebar),
  row("muted:surface", ".template-training (template-model), .node-live-metric labels, .score-field text on .score-roll, .crash-card meta", "text", "muted", "--text-muted", "--surface", muted, S.surface),
  row("muted:raised", ".node-header port caps, .context-menu-item-info/-empty, .score-corner/.score-ruler-bar, .node-preflight-row span, .node-live-kpi span, .studio-start advisories", "text", "muted", "--text-muted", "--surface-raised", muted, S.raised),
  row("muted:control", ".release-badge.support-experimental, .release-badge--terms, .inspector-section-count, .sample-ab-badge, .canvas-toolbar label span, .panel-segmented button, .template-choice-meta, .review chip", "text", "muted", "--text-muted", "--control-bg", muted, S.control),
  row("muted:topbar", ".topbar-status", "text", "muted", "--text-muted", "--topbar-bg", muted, S.topbar),
  row("muted:statusbar", ".status-bar-empty, .status-chip-source/kind/time, .status-meta-label", "text", "muted", "--text-muted", "--statusbar-bg over --bg", muted, S.statusbar),
  row("muted:statusbar-popover", ".status-log-header (.status-log-popover)", "text", "muted", "--text-muted", "color-mix(raised 96%, transparent) over --bg", muted, S.statusPopover),
  row("muted:section", ".inspector-field small, .inspector-section meta text, .score-field-help/-summary, .score-muted, .abc-review-picker, .sample-picker span, .artifact-row small, .audio-waveform-status", "text", "muted", "--text-muted", "color-mix(surface 70%, transparent) over sidebar", muted, S.section),
  row("muted:drawer-card", ".drawer-card meta text", "text", "muted", "--text-muted", "color-mix(surface 82%, transparent) over sidebar", muted, S.drawerCard),
  row("muted:node-card", ".node-port-cap/-label/-empty, .node-summary, .node-delete (glyph)", "text", "muted", "--text-muted", "color-mix(surface 96%, cat 4%) node card", muted, S.nodeCard),
  row("muted:port-compatible", ".node-port-row.compatible .node-port-label", "text", "muted", "--text-muted", "color-mix(success 12%, transparent) over node card", muted, S.portCompatible),
  // .score-key color is overridden to --text by the W2-22 rule in readiness.css.
  row("muted:score-key", ".score-key (white piano keys; readiness.css sets --text)", "text", "muted", "--text (W2-22 override)", "color-mix(raised 88%, #fff 12%)", text, S.scoreKey),
  row("muted:score-key-black", ".score-key.is-black (readiness.css sets --text)", "text", "muted", "--text (W2-22 override)", "color-mix(raised 70%, #000 30%)", text, S.scoreKeyBlack),
  // .crash-card pre color is overridden to --text by the W2-22 rule in readiness.css.
  row("muted:crash-pre", ".crash-card pre (readiness.css sets --text)", "text", "muted", "--text (W2-22 override)", "rgba(0,0,0,0.2) over --surface", text, S.crashPre),
  row("muted:row-subtle", ".checkpoint-row small, .workflow-run-row small/code (rgba(255,255,255,0.015) rows)", "text", "muted", "--text-muted", "rgba(255,255,255,0.015) over sidebar", muted, S.rowSubtle),
  row("muted:telemetry-kpi", ".telemetry-kpi span, .drawer-list-item .drawer-list-meta", "text", "muted", "--text-muted", "rgba(255,255,255,0.02) over sidebar", muted, S.rowSubtle2),
  row("muted:hover-row", ".sidebar-node-item:hover .sidebar-node-meta", "text", "muted", "--text-muted", "rgba(255,255,255,0.05) hover over sidebar", muted, S.hoverRow),
  row("muted:accent-dim-sidebar", "selected .sidebar-node-meta, active .drawer-list-meta/.checkpoint-row smalls, .runtime-callout span, active context menu info", "text", "muted", "--text-muted", "--accent-dim over sidebar", muted, S.accentDimSidebar),
  row("muted:accent-dim-surface", ".template-choice:hover .template-choice-meta, .sample-row.active meta", "text", "muted", "--text-muted", "--accent-dim over surface", muted, S.accentDimSurface),
  row("muted:accent-dim-raised", ".context-menu-item.highlighted .context-menu-item-info", "text", "muted", "--text-muted", "--accent-dim over raised", muted, S.accentDimRaised),
  row("muted:kbd", ".canvas-empty-kbd", "text", "muted", "--text-muted", "rgba(255,255,255,0.04) over --bg", muted, S.kbd),
  row("muted:stop-btn", ".topbar-btn--stop", "text", "muted", "--text-muted", "rgba(255,255,255,0.02) over topbar", muted, S.stopBtn),
  row("muted:tab-pill", ".workflow-tab-close, .workflow-tab-add", "text", "muted", "--text-muted", "rgba(255,255,255,0.02) over sidebar", muted, S.tabPill),
  row("muted:select-trigger", ".custom-select-placeholder (canvas toolbar / inspector)", "text", "muted", "--text-muted", "gradient color-mix(raised 88%, transparent) over control", muted, S.selectTrigger),
  row("muted:sample-player", ".sample-player-time", "text", "muted", "--text-muted", "color-mix(raised 88%, transparent) over section", muted, S.samplePlayer),
  row("muted:collapsed-stage", ".canvas-stage-controls button.collapsed", "text", "muted", "--text-muted", "--control-bg", muted, S.control),
  row("muted:collapsed-stage-hover", ".canvas-stage-controls button.collapsed:hover", "text", "muted", "--text-muted", "--surface-hover", muted, t("--surface-hover")),
  ...categories.flatMap(({ name, card }) => [
    row(`muted:port-count-${name}`, `.node-port-count on ${name} card (normal/focus/connection-muted, including dimmed ports)`, "text", "muted", "--text (no opacity)", `surface 96% + ${name} 4% over canvas`, text, cardFor(card)),
    row(`muted:port-count-${name}-compatible`, `.node-port-count on ${name} card (normal/focus/connection-muted, including dimmed ports), compatible port`, "text", "muted", "--text (no opacity)", `success 12% over ${name} card`, text, compatibleRow(cardFor(card), 12)),
    row(`muted:port-count-${name}-trainer-compatible`, `.node-port-count on ${name} trainer card, compatible port`, "text", "muted", "--text (no opacity)", `success 18% over ${name} card`, text, compatibleRow(cardFor(card), 18)),
  ]),
  ...[["active", activeCard], ["connection-compatible", connectionCard]].flatMap(([name, card]) => [
    row(`muted:port-count-${name}`, `.node-port-count on ${name} card (normal/focus/connection-muted, including dimmed ports)`, "text", "muted", "--text (no opacity)", `${name} card`, text, card as ColorExpr),
    row(`muted:port-count-${name}-compatible`, `.node-port-count on ${name} card (normal/focus/connection-muted, including dimmed ports), compatible port`, "text", "muted", "--text (no opacity)", `success 12% over ${name} card`, text, compatibleRow(card as ColorExpr, 12)),
    row(`muted:port-count-${name}-trainer-compatible`, `.node-port-count on ${name} trainer card, compatible port`, "text", "muted", "--text (no opacity)", `success 18% over ${name} card`, text, compatibleRow(card as ColorExpr, 18)),
  ]),
  ...categories.map(({ name, card }) =>
    row(`muted:node-card-${name}`, `.node-port-cap, .node-summary, .node-port-empty, .node-port-label (${name}; normal/focus/connection-muted)`, "text", "muted", "--text-muted", `surface 96% + ${name} 4% over canvas`, muted, cardFor(card)),
  ),
  row("muted:node-card-active", ".node-port-cap, .node-summary, .node-port-empty, .node-port-label on active run card", "text", "muted", "--text-muted", "surface 88% + success 12%", muted, activeCard),
  row("muted:node-card-connection-compatible", ".node-port-cap, .node-summary, .node-port-empty, .node-port-label on connection-compatible card", "text", "muted", "--text-muted", "surface 92% + rgba(94,162,142,.12) 8% over canvas", muted, connectionCard),
  ...[["fallback-grid", fallbackGridCard], ["connection-compatible-grid", connectionGridCard]].flatMap(([name, card]) => [
    row(`muted:node-card-${name}`, `.node-port-cap, .node-summary, .node-port-empty, .node-port-label on ${name} card`, "text", "muted", "--text-muted", `${name} card over canvas grid`, muted, card as ColorExpr),
    row(`muted:port-count-${name}`, `.node-port-count on ${name} card`, "text", "muted", "--text", `${name} card over canvas grid`, text, card as ColorExpr),
    row(`muted:port-count-${name}-compatible`, `.node-port-count on ${name} card, compatible port`, "text", "muted", "--text", `success 12% over ${name} card`, text, compatibleRow(card as ColorExpr, 12)),
    row(`muted:port-count-${name}-trainer-compatible`, `.node-port-count on ${name} trainer card, compatible port`, "text", "muted", "--text", `success 18% over ${name} card`, text, compatibleRow(card as ColorExpr, 18)),
  ]),
  row("muted:score-check-skipped", ".score-check--skipped mark", "text", "muted", "--text-muted", "inspector section", muted, S.section),
  row("muted:select-menu", "(info) select menu muted-adjacent text", "info", "muted", "--text-muted", "color-mix(raised 96%, --bg 4%)", muted, S.selectMenu),
  row("icon:drawer-close", ".drawer-close × glyph", "icon", "muted", "--text-muted", "color-mix(raised 92%, transparent) over sidebar", muted, S.drawerClose),
  // readiness.css raises both glyphs' opacity to 0.9 (W2-22).
  row("icon:canvas-empty-icon", ".canvas-empty-icon (30px glyph, opacity .9 after W2-22)", "icon", "muted", "--text-muted @ 0.9", "--bg", alphaOf(muted, 0.9), S.bg),
  row("icon:chevron", ".sidebar-category-arrow (opacity .9 after W2-22)", "icon", "muted", "--text-muted @ 0.9", "--sidebar-bg", alphaOf(muted, 0.9), S.sidebar),
  row("icon:select-chevron", ".custom-select-chevron", "icon", "muted", "--text-muted", "select trigger gradient over control", muted, S.selectTrigger),
  row("icon:error-toast", ".error-toast-icon (white glyph; readiness.css darkens disc)", "icon", "semantic", "#ffffff", "color-mix(danger 70%, #000 30%)", lit("#ffffff"), mix(danger, 70, lit("#000000"), 30)),

  // ---- badge variants ----------------------------------------------------
  row("badge:implemented", ".release-badge.support-implemented", "text", "badge", "--success", "color-mix(success 10%, transparent) over sidebar", success, S.badgeSuccess),
  row("badge:limited", ".release-badge.support-limited", "text", "badge", "--warning", "color-mix(warning 9%, transparent) over sidebar", warning, S.badgeWarning),
  row("badge:experimental-terms", ".release-badge.support-experimental, .release-badge--terms", "text", "badge", "--text-muted", "--control-bg", muted, S.control),
  row("badge:base", ".release-badge (accent-tinted base)", "text", "badge", "--text-secondary", "color-mix(accent 9%, transparent) over sidebar", secondary, S.badgeAccent),
  row("badge:template", ".template-badge", "text", "badge", "--text-secondary", "--surface", secondary, S.surface),
  row("badge:capability", ".capability-list span", "text", "badge", "--text-secondary", "color-mix(accent 8%, transparent) over sidebar", secondary, S.badgeAccent8),
  row("badge:ab", ".sample-ab-badge", "text", "badge", "--text-muted", "--control-bg", muted, S.control),
  // Accent-on-dim badge text is overridden to --accent-hover by the W2-22 rule.
  row("badge:ab-active", ".sample-row.active .sample-ab-badge (readiness.css sets --accent-hover)", "text", "badge", "--accent-hover (W2-22 override)", "--accent-dim over surface", t("--accent-hover"), S.accentDimSurface),
  row("badge:eyebrow", ".panel-eyebrow b (readiness.css sets --accent-hover)", "text", "badge", "--accent-hover (W2-22 override)", "--accent-dim over sidebar", t("--accent-hover"), S.accentDimSidebar),
  row("badge:preflight-ready", ".node-preflight-status.ready", "text", "badge", "--success", "color-mix(success 13%, transparent) over raised", success, S.preflightOk),
  row("badge:preflight-error", ".node-preflight-status.error", "text", "badge", "--danger", "color-mix(danger 13%, transparent) over raised", danger, S.preflightErr),
  row("badge:run-stage", ".node-run-stage", "text", "badge", "--text", "color-mix(success 24%, surface 76%)", text, S.runStage),
  row("badge:section-count", ".inspector-section-count", "text", "badge", "--text-muted", "--control-bg", muted, S.control),
  row("badge:rail-issue", ".rail-issue-badge (left rail warning count)", "text", "badge", "--badge-warning-text", "--warning", t("--badge-warning-text"), warning),
  ...categories.flatMap(({ name, header }) => [
    row(`badge:node-cat-${name}`, `.node-header-category (${name}; normal/focus/connection-muted)`, "text", "badge", `${header} 20% + --text 80%`, "--surface-raised", mix(lit(header), 20, text, 80), raised),
    row(`badge:node-cat-${name}-active`, `.node-header-category (${name}; normal/focus/connection-muted), active run`, "text", "badge", `${header} 20% + --text 80%`, "raised 78% + success 22%", mix(lit(header), 20, text, 80), activeHeader),
  ]),

  // Initials duplicate the adjacent category label but are visible badge text.
  ...categories.map(({ name, header }) =>
    row(`badge:node-initial-${name}`, `.node-header-icon (${name})`, "text", "badge", "--text", `category 24% + surface 76%`, text, mix(lit(header), 24, surface, 76)),
  ),
  row("badge:node-issue-count", ".node-issue-count", "text", "badge", "--text", "warning 18% over raised header", text, over(mix(warning, 18, lit("transparent"), 82), raised)),
  row("badge:node-issue-count-active", ".node-issue-count, active run", "text", "badge", "--text", "warning 18% over active header", text, over(mix(warning, 18, lit("transparent"), 82), activeHeader)),

  // ---- semantic status text on the same chips/pills -----------------------
  row("semantic:chip-success", ".status-chip--success", "text", "semantic", "--success", "--statusbar-bg over --bg", success, S.statusbar),
  row("semantic:chip-warning", ".status-chip--warning", "text", "semantic", "--warning", "--statusbar-bg over --bg", warning, S.statusbar),
  row("semantic:chip-error", ".status-chip--error", "text", "semantic", "--danger", "--statusbar-bg over --bg", danger, S.statusbar),
  row("semantic:port-required", ".node-port-label.required .node-port-text", "text", "semantic", "--warning", "node card", warning, S.nodeCard),
  row("semantic:brief-error", ".node-brief-status--error", "text", "semantic", "--warning", "node card", warning, S.nodeCard),
  row("semantic:score-verdict", ".score-field-verdict.is-failed, .score-check--failed strong", "text", "semantic", "--danger", "inspector section", danger, S.section),
  row("semantic:score-check-warning", ".score-check--warning mark", "text", "semantic", "--warning", "inspector section", warning, S.section),
  row("semantic:score-check-passed", ".score-check--passed mark", "text", "semantic", "--success", "inspector section", success, S.section),

  // ---- informational (out of the W2-22 gate; reported for completeness) ---
  row("info:text-sidebar", ".release-readiness-note, .release-readiness-terms (unstyled → --text)", "info", "info", "--text", "--sidebar-bg", text, S.sidebar),
  row("info:secondary-surface", "--text-secondary on --surface (template descriptions, drawer text)", "info", "info", "--text-secondary", "--surface", secondary, S.surface),
  row("info:secondary-sidebar", "--text-secondary on --sidebar-bg (sidebar items, panel text)", "info", "info", "--text-secondary", "--sidebar-bg", secondary, S.sidebar),
  row("info:secondary-statusbar", ".status-chip base, .status-meta-pill", "info", "info", "--text-secondary", "--statusbar-bg over --bg", secondary, S.statusbar),
  row("info:run-btn", ".topbar-btn--run", "info", "info", "--run-btn-text", "--run-btn-bg over topbar", t("--run-btn-text"), over(t("--run-btn-bg"), topbar)),
  row("info:edge-action", ".edge-action-btn", "info", "info", "--edge-action-text", "--edge-action-bg over --bg", t("--edge-action-text"), over(t("--edge-action-bg"), bg)),
  row("info:loading", ".studio-loading-indicator", "info", "info", "--text-secondary", "color-mix(raised 94%, transparent) over --bg", secondary, S.loading),
  row("info:error-toast-title", ".error-toast-copy strong", "info", "info", "--danger", "color-mix(raised 94%, danger 6%) over --bg", danger, S.errorToast),
  row("text:btn-primary", ".drawer-btn-primary, .sidebar-node-add", "text", "semantic", "#ffffff", "accent 70% + black 30%", lit("#ffffff"), mix(accent, 70, lit("#000000"), 30)),
  row("text:btn-primary-hover", ".drawer-btn-primary:hover, .sidebar-node-add:hover", "text", "semantic", "#ffffff", "accent-hover 70% + black 30%", lit("#ffffff"), mix(t("--accent-hover"), 70, lit("#000000"), 30)),
  row("icon:toggle-thumb", ".node-toggle-thumb on .node-toggle-track.active", "icon", "semantic", "#ffffff", "--accent", lit("#ffffff"), accent),
  // The glyph is outside W2-22; report its actual player/row layers so that
  // pre-existing failures and any global-token regressions remain visible.
  ...[["runs", sidebar], ["inspector", raised]].flatMap(([context, base]) =>
    [["unselected", base], ["selected", over(accentDim, base as ColorExpr)]].flatMap(([state, rowBg]) => {
      const player = over(mix(raised, 88, lit("transparent"), 12), rowBg as ColorExpr);
      return [
        row(`info:play-${context}-${state}`, `.sample-play-button (${context}, ${state})`, "info", "info", "--accent", "accent-dim over player", accent, over(accentDim, player), 3),
        row(`info:play-${context}-${state}-hover`, `.sample-play-button:hover (${context}, ${state})`, "info", "info", "--accent", "mix(accent-dim 70%, accent 12%) over player", accent, over(mix(accentDim, 70, accent, 12), player), 3),
      ];
    }),
  ),
];

export function toHex(c: Rgba): string {
  const h = (v: number) => Math.round(Math.min(255, Math.max(0, v))).toString(16).padStart(2, "0");
  const base = `#${h(c.r)}${h(c.g)}${h(c.b)}`;
  return c.a >= 1 ? base : `${base}${h(c.a * 255)}`;
}

export function runAudit(themes: Record<string, Record<string, string>>): AuditRow[] {
  const rows: AuditRow[] = [];
  // Named themes only override a subset of tokens; the rest inherit :root.
  const fallback = themes["midnight"] ?? {};
  for (const [theme, tokens] of Object.entries(themes)) {
    const get = (token: string): Rgba => {
      const raw = tokens[token] ?? fallback[token];
      if (raw === undefined) throw new Error(`Theme "${theme}" is missing token ${token}`);
      return parseColor(raw);
    };
    for (const c of AUDIT_CASES) {
      const fg = c.fg(get);
      const bgc = c.bg(get);
      const ratio = contrastRatio(fg, bgc);
      const threshold = c.thresholdOverride ?? (c.gate === "icon" ? 3.0 : 4.5);
      rows.push({
        ...c,
        theme,
        fgResolved: toHex(fg),
        fgEffective: toHex(fg.a >= 1 ? fg : compositeOver(fg, bgc)),
        bgResolved: toHex(bgc),
        ratio: Math.round(ratio * 1000) / 1000,
        threshold,
        pass: ratio >= threshold,
      });
    }
  }
  return rows;
}
