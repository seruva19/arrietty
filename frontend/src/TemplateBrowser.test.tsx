import { useState } from "react";
import { cleanup, fireEvent, render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { FirstRunChooser } from "./FirstRunChooser";
import { TemplateBrowser } from "./TemplateBrowser";
import type { BackendSummary, GraphCatalog, GraphTemplateDescriptor } from "./studio-types";

function summary(overrides: Partial<BackendSummary>): BackendSummary {
  return {
    display_name: "Model", task: { group: "Text-to-music", label: "Generate audio from a caption." },
    upstream_search: [], training: [{ kind: "lora", status: "supported", label: "Train a LoRA adapter." }],
    license_status: "standard", license_note: "Review the selected assets.", non_commercial: false,
    gated: false, vram_label: "Not measured",
    platforms: {
      linux: { status: "release_target", note: "Linux is the release target." },
      windows: { status: "unverified", note: "Native Windows execution is unverified." },
    },
    ...overrides,
  };
}

const templates: GraphTemplateDescriptor[] = [
  { id: "alpha.inference", name: "Alpha Base Inference", backend: "alpha", mode: "inference", variant: "base" },
  { id: "alpha.training", name: "Alpha Deluxe Training", backend: "alpha", mode: "training", variant: "deluxe" },
  { id: "beta.inference", name: "Beta Inference", backend: "beta", mode: "inference", variant: "base" },
  { id: "beta.training", name: "Beta Training", backend: "beta", mode: "training", variant: "base" },
  { id: "gamma.inference", name: "Gamma Inference", backend: "gamma", mode: "inference", variant: null },
  { id: "gamma.training", name: "Gamma Training", backend: "gamma", mode: "training", variant: null },
];
const catalog: GraphCatalog = {
  version: 8, node_types: [], templates, saved_workflows: [],
  backend_summary: {
    alpha: summary({ display_name: "Alpha Model", license_status: "conditional", non_commercial: true, upstream_search: ["weights", "https://huggingface.co/acme/alpha-assets"], platforms: {
      linux: { status: "release_target", note: "Linux conversion requires bwrap." },
      windows: { status: "conditional", note: "Automatic conversion requires Linux; Windows is unverified." },
    } }),
    beta: summary({ display_name: "Beta Model", task: { group: "Text-to-music", label: "Generate a dense four-part MIDI." }, license_status: "conditional", non_commercial: true, gated: true, training: [{ kind: "lora", status: "experimental", label: "Experimental adapter." }] }),
    gamma: summary({ display_name: "Gamma Model", task: { group: "Symbolic editing", label: "Edit a MIDI score." }, gated: true, vram_label: "Measured on RTX 5090 (listed smoke cases only)" }),
  },
};

afterEach(cleanup);

it("cleans arrow separators in duplicate variant titles", () => {
  const variants = ["Studio", "Live"].map((name) => ({
    ...templates[0], id: name, name: `Alpha Model -> ${name} Inference`, variant: "xl_base",
  }));
  render(<FirstRunChooser catalog={{ ...catalog, templates: variants }} openingLabel={null} onOpen={vi.fn()} onBlank={vi.fn()} />);
  expect(screen.getByText("xl base · Studio")).toBeTruthy();
  expect(screen.getByText("xl base · Live")).toBeTruthy();
});

describe("shared template browser", () => {
  it("groups by model and shows explicit modes, variants, rights flags and VRAM", () => {
    const onOpen = vi.fn();
    render(<TemplateBrowser catalog={catalog} surface="library" onOpen={onOpen} />);
    const alpha = screen.getByRole("group", { name: "Alpha Model templates" });
    expect(within(alpha).getByText("Generate audio from a caption.")).toBeTruthy();
    expect(within(alpha).getByText("Conditional license")).toBeTruthy();
    expect(within(alpha).getByText("Non-commercial")).toBeTruthy();
    expect(within(alpha).getByText("VRAM: Not measured")).toBeTruthy();
    expect(within(alpha).getByText("Generate")).toBeTruthy();
    expect(within(alpha).getByText("Train")).toBeTruthy();
    expect(within(alpha).getByText("deluxe")).toBeTruthy();
    const beta = screen.getByRole("group", { name: "Beta Model templates" });
    expect(within(beta).getByText("Gated")).toBeTruthy();
    expect(within(beta).getByText(/lora \(experimental\)/)).toBeTruthy();
    const gamma = screen.getByRole("group", { name: "Gamma Model templates" });
    expect(within(gamma).getByText(/VRAM: Measured on RTX 5090/)).toBeTruthy();
    expect(onOpen).not.toHaveBeenCalled();
    fireEvent.click(within(alpha).getByRole("button", { name: /Alpha.*base · Generate/ }));
    expect(onOpen).toHaveBeenCalledWith(templates[0]);
  });

  it.each(["library", "chooser"] as const)("shows platform status and expandable conditions in %s", (surface) => {
    render(<TemplateBrowser catalog={catalog} surface={surface} onOpen={vi.fn()} />);
    const alpha = screen.getByRole("group", { name: "Alpha Model templates" });
    fireEvent.click(within(alpha).getByText("Technical details"));
    expect(within(alpha).getByText("Linux: release target")).toBeTruthy();
    expect(within(alpha).getByText("Windows: conditional")).toBeTruthy();
    const detail = within(alpha).getByLabelText("Platform details, Linux: release target, Windows: conditional");
    fireEvent.click(detail);
    expect(within(alpha).getByText(/Linux conversion requires bwrap/)).toBeTruthy();
    expect(within(alpha).getByText(/Automatic conversion requires Linux/)).toBeTruthy();
    const beta = screen.getByRole("group", { name: "Beta Model templates" });
    expect(within(beta).getByText("Windows: unverified")).toBeTruthy();
  });

  it("moves focus between search and template results with the keyboard", () => {
    const { container } = render(<TemplateBrowser catalog={catalog} surface="library" onOpen={vi.fn()} />);
    const search = screen.getByRole("searchbox", { name: "Search templates" });
    const choices = container.querySelectorAll<HTMLButtonElement>(".template-choice");
    search.focus();
    fireEvent.keyDown(search, { key: "ArrowDown" });
    expect(document.activeElement).toBe(choices[0]);
    fireEvent.keyDown(choices[0], { key: "ArrowDown" });
    expect(document.activeElement).toBe(choices[1]);
    fireEvent.keyDown(choices[1], { key: "Home" });
    expect(document.activeElement).toBe(choices[0]);
    fireEvent.keyDown(choices[0], { key: "Escape" });
    expect(document.activeElement).toBe(search);
  });

  it("intersects task, license and mode with exclusions for non-commercial and gated models", () => {
    render(<TemplateBrowser catalog={catalog} surface="library" onOpen={vi.fn()} />);
    fireEvent.change(screen.getByRole("combobox", { name: "Task" }), { target: { value: "Text-to-music" } });
    fireEvent.change(screen.getByRole("combobox", { name: "License status" }), { target: { value: "conditional" } });
    fireEvent.change(screen.getByRole("combobox", { name: "Mode" }), { target: { value: "training" } });
    expect(screen.getByRole("group", { name: "Alpha Model templates" })).toBeTruthy();
    expect(screen.getByRole("group", { name: "Beta Model templates" })).toBeTruthy();
    expect(screen.queryByRole("button", { name: /Beta.*base · Generate/ })).toBeNull();
    fireEvent.click(screen.getByRole("checkbox", { name: "Exclude gated" }));
    expect(screen.getByRole("group", { name: "Alpha Model templates" })).toBeTruthy();
    expect(screen.queryByRole("group", { name: "Beta Model templates" })).toBeNull();
    fireEvent.click(screen.getByRole("checkbox", { name: "Exclude non-commercial" }));
    expect(screen.queryByRole("group", { name: "Alpha Model templates" })).toBeNull();
    fireEvent.change(screen.getByRole("combobox", { name: "Task" }), { target: { value: "all" } });
    fireEvent.change(screen.getByRole("combobox", { name: "License status" }), { target: { value: "standard" } });
    expect(screen.queryByRole("group", { name: "Gamma Model templates" })).toBeNull();
    fireEvent.click(screen.getByRole("checkbox", { name: "Exclude gated" }));
    expect(screen.getByRole("group", { name: "Gamma Model templates" })).toBeTruthy();
    expect(screen.queryByRole("group", { name: "Beta Model templates" })).toBeNull();
  });

  it("uses license status as well as the non-commercial flag for exclusion", () => {
    const updated = { ...catalog, backend_summary: {
      ...catalog.backend_summary,
      gamma: summary({ display_name: "Gamma Model", license_status: "non_commercial", non_commercial: false }),
    } };
    render(<TemplateBrowser catalog={updated} surface="library" onOpen={vi.fn()} />);
    expect(screen.getByRole("group", { name: "Gamma Model templates" })).toBeTruthy();
    fireEvent.click(screen.getByRole("checkbox", { name: "Exclude non-commercial" }));
    expect(screen.queryByRole("group", { name: "Gamma Model templates" })).toBeNull();
  });

  it("searches upstream URLs and descriptions, and narrows individual variants", () => {
    render(<TemplateBrowser catalog={catalog} surface="library" onOpen={vi.fn()} />);
    const search = screen.getByRole("searchbox", { name: "Search templates" });
    fireEvent.change(search, { target: { value: "acme/alpha-assets" } });
    expect(screen.getByRole("group", { name: "Alpha Model templates" })).toBeTruthy();
    expect(screen.queryByRole("group", { name: "Beta Model templates" })).toBeNull();
    fireEvent.change(search, { target: { value: "dense four-part midi" } });
    expect(screen.getByRole("group", { name: "Beta Model templates" })).toBeTruthy();
    fireEvent.change(search, { target: { value: "alpha deluxe" } });
    expect(screen.getByRole("button", { name: /Alpha.*deluxe · Train/ })).toBeTruthy();
    expect(screen.queryByRole("button", { name: /Alpha.*base · Generate/ })).toBeNull();
  });

  it("keeps descriptors usable while the optional summary map is empty", () => {
    render(<TemplateBrowser catalog={{ ...catalog, backend_summary: {} }} surface="library" onOpen={vi.fn()} />);
    expect(screen.getByRole("group", { name: "alpha templates" })).toBeTruthy();
    fireEvent.change(screen.getByRole("combobox", { name: "License status" }), { target: { value: "unknown" } });
    fireEvent.change(screen.getByRole("combobox", { name: "Task" }), { target: { value: "__unknown__" } });
    expect(screen.getByRole("button", { name: /Alpha.*base · Generate/ })).toBeTruthy();
    expect(screen.queryByRole("alert")).toBeNull();
  });

  it("bounds initially rendered model groups and exposes the rest", () => {
    const manyTemplates: GraphTemplateDescriptor[] = Array.from({ length: 14 }, (_, index) => ({
      id: `id-${index}`, name: `Workflow ${index}`, backend: `backend-${index}`, mode: "inference", variant: null,
    }));
    const summaries = Object.fromEntries(manyTemplates.map((template, index) => [
      template.backend, summary({ display_name: `Model ${String(index).padStart(2, "0")}` }),
    ]));
    render(<TemplateBrowser catalog={{ ...catalog, templates: manyTemplates, backend_summary: summaries }} surface="library" onOpen={vi.fn()} />);
    expect(screen.queryByRole("group", { name: "Model 13 templates" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Show more models (2 remaining)" }));
    expect(screen.getByRole("group", { name: "Model 13 templates" })).toBeTruthy();
  });
});

describe("first-run chooser", () => {
  it("lists Generate first, defaults to it, supports Train switching, and opens the selected descriptor", () => {
    const onOpen = vi.fn();
    const onBlank = vi.fn();
    const { rerender } = render(<FirstRunChooser catalog={catalog} openingLabel={null} onOpen={onOpen} onBlank={onBlank} />);
    const dialog = screen.getByRole("complementary", { name: "Start a workflow" });
    expect(dialog.getAttribute("aria-modal")).toBeNull();
    expect(document.activeElement).toBe(dialog);
    const generate = screen.getByRole<HTMLInputElement>("radio", { name: "Generate" });
    expect(screen.getAllByRole("radio")[0]).toBe(generate);
    expect(generate.checked).toBe(true);
    expect(screen.getByRole("button", { name: /Alpha Model — base · Generate/ })).toBeTruthy();
    expect(screen.queryByRole("button", { name: /deluxe · Train/ })).toBeNull();
    fireEvent.change(screen.getByRole("searchbox", { name: "Search templates" }), { target: { value: "acme/alpha-assets" } });
    fireEvent.click(screen.getByRole("button", { name: /Alpha Model — base · Generate/ }));
    expect(onOpen).toHaveBeenCalledWith(templates[0]);
    expect(onBlank).not.toHaveBeenCalled();
    fireEvent.change(screen.getByRole("searchbox", { name: "Search templates" }), { target: { value: "" } });
    rerender(<FirstRunChooser catalog={catalog} openingLabel="Opening Alpha…" onOpen={onOpen} onBlank={onBlank} />);
    expect(screen.getByRole("status").textContent).toContain("Opening Alpha");
    fireEvent.click(screen.getByRole("radio", { name: "Train" }));
    expect(screen.getByRole("button", { name: /Alpha Model — deluxe · Train/ }).hasAttribute("disabled")).toBe(false);
    fireEvent.click(screen.getByRole("button", { name: "Start with blank canvas" }));
    expect(onBlank).toHaveBeenCalledOnce();
  });

  it("shows request errors and lets Escape deliberately keep the blank canvas", () => {
    const onBlank = vi.fn();
    render(<FirstRunChooser catalog={catalog} openingLabel={null} errorMessage="Unable to open: try again." onOpen={vi.fn()} onBlank={onBlank} />);
    expect(screen.getByRole("alert").textContent).toContain("Unable to open: try again.");
    fireEvent.keyDown(screen.getByRole("complementary", { name: "Start a workflow" }), { key: "Escape" });
    expect(onBlank).toHaveBeenCalledOnce();
  });

  it("dismisses from a template result and restores the opener's focus", () => {
    function Example() {
      const [open, setOpen] = useState(false);
      return <>
        <button type="button" onClick={() => setOpen(true)}>Open chooser</button>
        {open ? <FirstRunChooser catalog={catalog} openingLabel={null} onOpen={vi.fn()} onBlank={() => setOpen(false)} /> : null}
      </>;
    }
    render(<Example />);
    const opener = screen.getByRole("button", { name: "Open chooser" });
    opener.focus();
    fireEvent.click(opener);
    const dialog = screen.getByRole("complementary", { name: "Start a workflow" });
    expect(dialog.getAttribute("aria-modal")).toBeNull();
    expect(document.activeElement).toBe(dialog);
    const choice = screen.getByRole("button", { name: /Alpha Model — base · Generate/ });
    choice.focus();
    fireEvent.keyDown(choice, { key: "Escape" });
    expect(screen.queryByRole("complementary")).toBeNull();
    expect(document.activeElement).toBe(opener);
  });

  it("does not steal focus if the user has left the chooser", () => {
    const { rerender } = render(<>
      <button type="button">Outside</button>
      <FirstRunChooser catalog={catalog} openingLabel={null} onOpen={vi.fn()} onBlank={vi.fn()} />
    </>);
    const outside = screen.getByRole("button", { name: "Outside" });
    outside.focus();
    rerender(<button type="button">Outside</button>);
    expect(document.activeElement).toBe(outside);
  });

  it("focuses the active workflow when the chooser opened without a focused control", () => {
    const { rerender } = render(<>
      <div className="workflow-tablist"><button type="button" role="tab" aria-selected="true">Workflow</button></div>
      <FirstRunChooser catalog={catalog} openingLabel={null} onOpen={vi.fn()} onBlank={vi.fn()} />
    </>);
    rerender(<div className="workflow-tablist"><button type="button" role="tab" aria-selected="true">Workflow</button></div>);
    expect(document.activeElement).toBe(screen.getByRole("tab", { name: "Workflow" }));
  });

  it("closes via the visible cross even while opening a template", () => {
    const onBlank = vi.fn();
    render(<FirstRunChooser catalog={catalog} openingLabel="Opening Alpha…" onOpen={vi.fn()} onBlank={onBlank} />);
    const close = screen.getByRole("button", { name: "Close Model Hub" });
    expect(close.querySelector('svg[aria-hidden="true"]')?.getAttribute("viewBox")).toBe("0 0 16 16");
    expect(close.getAttribute("aria-keyshortcuts")).toBe("Escape");
    fireEvent.click(close);
    expect(onBlank).toHaveBeenCalledOnce();
  });

  it("uses a single variant selector and keeps technical data off the Generate face", () => {
    const onOpen = vi.fn();
    const multiVariantTemplates: GraphTemplateDescriptor[] = [
      { id: "alpha-base", name: "Alpha Base Inference", backend: "alpha", mode: "inference", variant: "base" },
      { id: "alpha-turbo", name: "Alpha Turbo Inference", backend: "alpha", mode: "inference", variant: "turbo" },
      { id: "alpha-xl", name: "Alpha XL Inference", backend: "alpha", mode: "inference", variant: "xl" },
    ];
    const { container } = render(
      <FirstRunChooser
        catalog={{ ...catalog, templates: multiVariantTemplates }}
        openingLabel={null}
        onOpen={onOpen}
        onBlank={vi.fn()}
      />,
    );
    expect(container.querySelector(".template-hub-layout")).toBeTruthy();
    expect(container.querySelector(".template-hub-rail")).toBeTruthy();
    const card = screen.getByRole("group", { name: "Alpha Model templates" });
    const workflows = within(card).getByRole("list", { name: "Workflows" });
    expect(within(workflows).getAllByRole("button")).toHaveLength(3);
    const disclosure = within(card).getByText("Technical details");
    const details = disclosure.closest("details")!;
    expect(details.open).toBe(false);
    expect(within(card).getByText(/Training: lora/).closest("details.template-details")).toBe(details);
    expect(within(card).getByText(/VRAM: Not measured/).closest("details.template-details")).toBe(details);
    expect(card.querySelector(".template-restrictions")?.textContent).toBe("Non-commercial · Windows conditional");
    fireEvent.click(disclosure);
    expect(details.open).toBe(true);
    expect(details.textContent).toContain("Train a LoRA adapter.");
    expect(details.textContent).toContain("smoke cases only");
    fireEvent.click(within(workflows).getByRole("button", { name: /turbo · Generate/ }));
    expect(onOpen).toHaveBeenCalledWith(multiVariantTemplates[1]);
  });

  it("disambiguates variant labels and separates paired workflows from Technical details", () => {
    const collidingTemplates: GraphTemplateDescriptor[] = [
      {
        id: "d29ya2Zsb3ctaw5mzxjlbmx1X2Jhc2U",
        name: "Alpha 1.5 Base — Preset Inference",
        backend: "alpha",
        mode: "inference",
        variant: "base",
      },
      {
        id: "d29ya2Zsb3ctaw5mzxjlbmx1X2Jhc2VfcmV2aWV3",
        name: "Alpha 1.5 Base — Preset Inference Review",
        backend: "alpha",
        mode: "inference",
        variant: "base",
      },
      {
        id: "d29ya2Zsb3ctaw5mzxjlbmx1X2R1cF8x",
        name: "Alpha Custom Inference",
        backend: "alpha",
        mode: "inference",
        variant: "custom",
      },
      {
        id: "d29ya2Zsb3ctaw5mzxjlbmx1X2R1cF8y",
        name: "Alpha Custom Inference",
        backend: "alpha",
        mode: "inference",
        variant: "custom",
      },
    ];
    const onOpen = vi.fn();
    render(<FirstRunChooser catalog={{ ...catalog, templates: collidingTemplates }}
      openingLabel={null} onOpen={onOpen} onBlank={vi.fn()} />);
    const card = screen.getByRole("group", { name: "Alpha Model templates" });
    // Paired A/B Compare (review) duplicate is hidden by default, showing only the 3 clean workflows
    const defaultWorkflows = within(card).getByRole("list", { name: "Workflows" });
    expect(within(defaultWorkflows).getAllByRole("button")).toHaveLength(3);
    expect(defaultWorkflows.textContent).not.toMatch(/Review|A\/B Compare/i);
    // Opting into A/B Compare reveals the paired comparison workflow cleanly labeled "A/B Compare"
    fireEvent.click(screen.getByLabelText("Include A/B Compare"));
    const workflows = within(card).getByRole("list", { name: "Workflows" });
    const choices = within(workflows).getAllByRole("button");
    expect(choices).toHaveLength(4);
    expect(workflows.textContent).not.toMatch(/d29ya2|Alpha|Inference|Review/i);
    expect(within(workflows).getByRole("button", { name: /base · Generate/ })).toBeTruthy();
    expect(within(workflows).getByText("custom")).toBeTruthy();
    expect(within(workflows).getByText("custom · #2")).toBeTruthy();
    fireEvent.click(within(workflows).getByRole("button", { name: /base · A\/B Compare/ }));
    expect(onOpen).toHaveBeenCalledWith(collidingTemplates[1]);
    const technical = within(card).getByText("Technical details");
    fireEvent.click(technical);
    expect(technical.closest("details")!.querySelector("button")).toBeNull();
    expect(technical.closest("details")!.textContent).toContain("Backend: alpha");
  });

  it.each(["library", "chooser"] as const)("opens combined workflows by variant in %s", (surface) => {
    const combined = ["glitch-440k", "honk-140k", ""].map((variant) => ({
      ...templates[0], id: variant || "default", variant: variant || null,
      name: ["Alpha Model", variant, "Inference + Review"].filter(Boolean).join(" "),
    }));
    const onOpen = vi.fn();
    render(<TemplateBrowser catalog={{ ...catalog, templates: combined }} surface={surface} onOpen={onOpen} />);
    const list = screen.getByRole("list", { name: "Workflows" });
    expect(list.closest("details")).toBeNull();
    expect(list.textContent).not.toMatch(/Alpha|Inference|Review/);
    expect(within(list).getByText("Default")).toBeTruthy();
    fireEvent.click(within(list).getByRole("button", { name: /honk-140k · Generate/ }));
    expect(onOpen.mock.calls[0][0]).toBe(combined[1]);
  });

  it("keeps all nine variants available without expanding the card", () => {
    const nineVariants: GraphTemplateDescriptor[] = Array.from({ length: 9 }, (_, index) => ({
      id: `alpha-v${index + 1}`,
      name: `Alpha V${index + 1} Inference`,
      backend: "alpha",
      mode: "inference",
      variant: `v${index + 1}`,
    }));
    render(
      <FirstRunChooser
        catalog={{ ...catalog, templates: nineVariants }}
        openingLabel={null}
        onOpen={vi.fn()}
        onBlank={vi.fn()}
      />,
    );
    const card = screen.getByRole("group", { name: "Alpha Model templates" });
    const workflows = within(card).getByRole("list", { name: "Workflows" });
    expect(within(workflows).getAllByRole("button")).toHaveLength(9);
    expect(within(workflows).getByRole("button", { name: /v9 · Generate/ })).toBeTruthy();
    expect(card.querySelector("details")?.open).toBe(false);
  });

  it("orders canonical categories consistently and filters by subtask chips inside the active category", () => {
    const taxonomyCatalog: GraphCatalog = {
      version: 1,
      node_types: [],
      saved_workflows: [],
      templates: [
        { id: "acestep-inf", name: "ACE-Step Inference", backend: "acestep", mode: "inference", variant: null },
        { id: "musicgen-inf", name: "MusicGen Inference", backend: "musicgen", mode: "inference", variant: null },
        { id: "anyaccomp-inf", name: "AnyAccomp Inference", backend: "anyaccomp", mode: "inference", variant: null },
        { id: "mmaudio-inf", name: "MMAudio Inference", backend: "mmaudio", mode: "inference", variant: null },
        { id: "mt3-inf", name: "MT3 Inference", backend: "mt3", mode: "inference", variant: null },
      ],
      backend_summary: {
        acestep: summary({
          display_name: "ACE-Step",
          task: { group: "Music & Song Generation", subtask: "Songs & Lyrics", label: "Generate songs from lyrics and style." },
        }),
        musicgen: summary({
          display_name: "MusicGen",
          task: { group: "Music & Song Generation", subtask: "Instrumental & Text-to-Music", label: "Generate music from text." },
        }),
        anyaccomp: summary({
          display_name: "AnyAccomp",
          task: { group: "Music & Song Generation", subtask: "Accompaniment & Stems", label: "Generate accompaniment for a stem." },
        }),
        mmaudio: summary({
          display_name: "MMAudio",
          task: { group: "Sound Effects & Foley", subtask: "Video-to-Audio & Foley", label: "Generate Foley audio from video." },
        }),
        mt3: summary({
          display_name: "MT3",
          task: { group: "Analysis & Transcription", subtask: "Audio-to-MIDI Transcription", label: "Audio to MIDI." },
        }),
      },
    };

    render(<TemplateBrowser catalog={taxonomyCatalog} surface="chooser" onOpen={vi.fn()} />);

    const catGroup = screen.getByRole("group", { name: "Task categories" });
    const catButtons = within(catGroup).getAllByRole("button").map((btn) => btn.textContent?.replace(/\d+$/, "").trim());
    expect(catButtons).toEqual([
      "All models",
      "Music & Song Generation",
      "Sound Effects & Foley",
      "Analysis & Transcription",
    ]);

    // Subcategories bar is hidden while "All models" is active
    expect(screen.queryByRole("group", { name: "Subcategories" })).toBeNull();

    // Selecting Music & Song Generation shows canonical subtask chips
    fireEvent.click(within(catGroup).getByRole("button", { name: /Music & Song Generation/ }));
    const subGroup = screen.getByRole("group", { name: "Subcategories" });
    const subButtons = within(subGroup).getAllByRole("button").map((btn) => btn.textContent?.replace(/\d+$/, "").trim());
    expect(subButtons).toEqual([
      "All",
      "Songs & Lyrics",
      "Instrumental & Text-to-Music",
      "Accompaniment & Stems",
    ]);
    expect(screen.getByRole("group", { name: "ACE-Step templates" })).toBeTruthy();
    expect(screen.getByRole("group", { name: "MusicGen templates" })).toBeTruthy();
    expect(screen.queryByRole("group", { name: "MMAudio templates" })).toBeNull();

    // Clicking Songs & Lyrics narrows to ACE-Step while preserving primary category counts
    fireEvent.click(within(subGroup).getByRole("button", { name: /Songs & Lyrics/ }));
    expect(screen.getByRole("group", { name: "ACE-Step templates" })).toBeTruthy();
    expect(screen.queryByRole("group", { name: "MusicGen templates" })).toBeNull();
    expect(within(catGroup).getByRole("button", { name: /Music & Song Generation/ }).textContent).toContain("3");

    // Switching primary category resets subtask filter cleanly
    fireEvent.click(within(catGroup).getByRole("button", { name: /Sound Effects & Foley/ }));
    expect(screen.getByRole("group", { name: "MMAudio templates" })).toBeTruthy();
    expect(screen.queryByRole("group", { name: "ACE-Step templates" })).toBeNull();

    // Searching by subtask matches directly even on All models
    fireEvent.click(within(catGroup).getByRole("button", { name: /All models/ }));
    fireEvent.change(screen.getByRole("searchbox", { name: "Search templates" }), { target: { value: "Accompaniment & Stems" } });
    expect(screen.getByRole("group", { name: "AnyAccomp templates" })).toBeTruthy();
    expect(screen.queryByRole("group", { name: "ACE-Step templates" })).toBeNull();
  });
});
