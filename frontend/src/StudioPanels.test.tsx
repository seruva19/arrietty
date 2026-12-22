import { useState, type ComponentProps } from "react";
import { act, fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { StudioChrome } from "./StudioChrome";
import { ProblemsPanel } from "./ProblemsPanel";
import { StudioRightDrawer } from "./StudioRightDrawer";
import { StudioLoadingIndicator, studioLayoutClassName } from "./StudioShell";
import { GRAPH_VERSION } from "./studio-version";
import { matchesNodeQuery } from "./studio-utils";
import { exportWorkflowBundle } from "./workflow-export";
import type { CatalogNodeType, GraphCatalog, GraphSpec } from "./studio-types";

const modelType: CatalogNodeType = {
  type: "model_demo",
  title: "Demo model",
  category: "model",
  role: "model_source",
  backend: "demo",
  description: "Detailed model setup belongs in the inspector.",
  release_readiness: {
    support: "implemented",
    gated: false,
    non_commercial: false,
    license_status: "conditional",
    license_note: "The selected checkpoint terms have not been established.",
    note: "Generation requires a locally provisioned model checkpoint.",
    terms: "MIT code; model terms apply separately.",
  },
};
const graph: GraphSpec = {
  version: GRAPH_VERSION,
  name: "Demo",
  nodes: [{ id: "raw-model-node-937", type: modelType.type, params: {}, position: { x: 0, y: 0 } }],
  edges: [],
};
const catalog: GraphCatalog = { version: 8, node_types: [modelType], templates: [], saved_workflows: [] };

function chromeProps(overrides: Partial<ComponentProps<typeof StudioChrome>> = {}): ComponentProps<typeof StudioChrome> {
  const noop = vi.fn();
  return {
    graph,
    tabs: [{ id: "tab", graph, selectedNodeId: null }],
    activeTabId: "tab",
    sidebarPinned: false,
    sidebarOpen: false,
    canvasToolbarOpen: false,
    rightPanelVisible: false,
    sidebarQuery: "",
    sidebarGroups: new Map([["model", [modelType]]]),
    sidebarGroupColors: {},
    collapsedCats: new Set(),
    sidebarGrouping: "type",
    theme: "midnight",
    selectedRun: null,
    statusMessage: "Ready",
    runStatus: "idle",
    runProgress: "0%",
    progressNum: 0,
    isLaunching: false,
    isValidating: false,
    validateGraph: noop,
    runActivity: { stageLabel: "Idle", activeNodeId: null, activeNodeTitle: null },
    setSidebarPinned: noop,
    setSidebarOpen: noop,
    setCanvasToolbarOpen: noop,
    onToggleRightPanel: noop,
    setSidebarQuery: noop,
    toggleCategory: noop,
    collapseAllGroups: noop,
    expandAllGroups: noop,
    setSidebarGrouping: noop,
    onThemeChange: noop,
    launchGraph: noop,
    stopRun: noop,
    createTab: noop,
    setActiveTabId: noop,
    closeTab: noop,
    onSidebarNodeAdd: noop,
    onSidebarNodeDragStart: noop,
    onSidebarNodeDragEnd: noop,
    onActiveNodeClick: noop,
    ...overrides,
  };
}

it("offers to restore the most recently closed workflow from the tab strip", () => {
  const restoreClosedTab = vi.fn();
  const lastClosedTab = { id: "closed", graph: { ...graph, name: "My draft" }, selectedNodeId: null };
  const { rerender } = render(<StudioChrome {...chromeProps({ lastClosedTab, restoreClosedTab })} />);
  const restore = screen.getByRole("button", { name: "Restore closed workflow" });
  expect(restore.closest(".tabbar")).not.toBeNull();
  expect(restore.getAttribute("title")).toBe("Restore My draft");
  fireEvent.click(restore);
  expect(restoreClosedTab).toHaveBeenCalledOnce();
  rerender(<StudioChrome {...chromeProps()} />);
  expect(screen.queryByRole("button", { name: "Restore closed workflow" })).toBeNull();
});

function drawerProps(overrides: Partial<ComponentProps<typeof StudioRightDrawer>> = {}): ComponentProps<typeof StudioRightDrawer> {
  const noop = vi.fn();
  return {
    mode: "workflow",
    open: false,
    pinned: false,
    graph,
    catalog,
    runs: [],
    selectedRunId: null,
    selectedNode: graph.nodes[0],
    selectedNodeType: modelType,
    setMode: noop,
    setOpen: noop,
    setPinned: noop,
    setSelectedRunId: noop,
    onParamChange: noop,
    saveWorkflow: noop,
    validateGraph: noop,
    autoAlignGraph: noop,
    autoAlignAndFitGraph: noop,
    onGraphNameChange: noop,
    openTemplate: async () => undefined,
    loadSavedWorkflow: async () => undefined,
    launchGraph: noop,
    isLaunching: false,
    isWorkflowLoading: false,
    onReplaceGraph: noop,
    onMergeSubgraph: noop,
    ...overrides,
  };
}

describe("studio panel accessibility", () => {
  it("places the busy-aware Validate action immediately beside Run", () => {
    const validateGraph = vi.fn();
    const { rerender } = render(<StudioChrome {...chromeProps({ validateGraph })} />);
    const validate = screen.getByRole("button", { name: "Validate" });
    expect(validate.nextElementSibling).toBe(screen.getByRole("button", { name: "Run" }));
    fireEvent.click(validate);
    expect(validateGraph).toHaveBeenCalledOnce();
    rerender(<StudioChrome {...chromeProps({ validateGraph, isValidating: true })} />);
    const busy = screen.getByRole("button", { name: "Validating…" });
    expect(busy.hasAttribute("disabled")).toBe(true);
    expect(busy.getAttribute("aria-busy")).toBe("true");
  });

  it("reserves workspace layout for an open unpinned right panel", () => {
    expect(studioLayoutClassName({
      sidebarOpen: false,
      sidebarPinned: false,
      rightPanelVisible: true,
      rightPanelPinned: false,
      canvasToolbarOpen: false,
    }).split(" ")).toContain("right-panel-visible");
  });

  it("shows the accessible brand mark, keeps the workflow title in the tab strip, and cycles themes from one icon", () => {
    const onThemeChange = vi.fn();
    const { container } = render(<StudioChrome {...chromeProps({ onThemeChange })} />);

    expect(container.querySelector(".app-brand")).toBeTruthy();
    expect(screen.getByText("Arrietty")).toBeTruthy();
    expect(screen.getAllByText("Demo")).toHaveLength(1);
    const themeButton = screen.getByRole("button", {
      name: "Color theme: Midnight. Switch to Dusk",
    });
    expect(screen.queryByRole("combobox")).toBeNull();
    fireEvent.click(themeButton);
    expect(onThemeChange).toHaveBeenCalledWith("dusk");
  });

  it("keeps idle events out of transport and labels the workflow node count", () => {
    const { container } = render(
      <StudioChrome
        {...chromeProps({ statusMessage: "Opened ACE-Step 1.5 Base — Preset Inference" })}
      />,
    );
    const statusBtn = container.querySelector<HTMLButtonElement>(".topbar-active-node");
    expect(statusBtn).toBeNull();
    const count = container.querySelector(".rail-count")!;
    expect(count.textContent).toMatch(/^\d+ nodes?$/);
    expect(count.getAttribute("aria-label")).toBe(`${count.textContent} in workflow`);
  });

  it("renders flat L1/H2 controls: topbar Hub, collapsed Nodes tab, and right Inspect + Runs anchors", () => {
    const setSidebarOpen = vi.fn();
    const onOpenModelHub = vi.fn();
    const setMode = vi.fn();
    const setOpen = vi.fn();
    const { container } = render(
      <>
        <StudioChrome {...chromeProps({ leftRailPinned: true, sidebarOpen: false, setSidebarOpen, onOpenModelHub })} />
        <StudioRightDrawer {...drawerProps({ open: false, pinned: false, setMode, setOpen })} />
      </>,
    );
    expect(container.querySelector(".floating-edge-dock")).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: "Open Model Hub" }));
    expect(onOpenModelHub).toHaveBeenCalledOnce();

    fireEvent.click(screen.getByRole("button", { name: "Open node library" }));
    expect(setSidebarOpen).toHaveBeenCalledWith(true);

    fireEvent.click(screen.getByRole("button", { name: "Open Node inspector" }));
    expect(setMode).toHaveBeenCalledWith("inspector");
    expect(setOpen).toHaveBeenCalledWith(true);

    fireEvent.click(screen.getByRole("button", { name: "Open Runs and artifacts" }));
    expect(setMode).toHaveBeenCalledWith("runs");
  });

  it("keeps closed node-library content out of focus while exposing labeled mobile controls", () => {
    const onToggleRightPanel = vi.fn();
    const { container, rerender } = render(<StudioChrome {...chromeProps({ onToggleRightPanel })} />);
    const panel = container.querySelector("#node-library-panel") as HTMLElement;
    expect(panel.getAttribute("aria-hidden")).toBe("true");
    expect(panel.hasAttribute("inert")).toBe(true);
    expect(panel.querySelector('[aria-label="Search node library"]')).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: "Tools" }));
    expect(onToggleRightPanel).toHaveBeenCalledOnce();

    rerender(<StudioChrome {...chromeProps({ sidebarOpen: true })} />);
    const openPanel = container.querySelector("#node-library-panel") as HTMLElement;
    expect(openPanel.getAttribute("aria-hidden")).toBe("false");
    expect(openPanel.hasAttribute("inert")).toBe(false);
  });

  it("previews a catalog node on click and requires the explicit Add button", () => {
    const onSidebarNodeAdd = vi.fn();
    render(<StudioChrome {...chromeProps({ sidebarOpen: true, onSidebarNodeAdd })} />);

    expect(screen.queryByText(modelType.description!)).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /Demo model/ }));

    expect(screen.getByText(modelType.description!)).toBeTruthy();
    expect(onSidebarNodeAdd).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole("button", { name: "Add Demo model to canvas" }));
    expect(onSidebarNodeAdd).toHaveBeenCalledOnce();
    expect(onSidebarNodeAdd).toHaveBeenCalledWith(modelType);
  });

  it("keeps the animated right drawer mounted but inert until it is opened", () => {
    const { container, rerender } = render(<StudioRightDrawer {...drawerProps()} />);
    const panel = container.querySelector("#workflow-tools-panel") as HTMLElement;
    expect(panel.getAttribute("aria-hidden")).toBe("true");
    expect(panel.hasAttribute("inert")).toBe(true);

    rerender(<StudioRightDrawer {...drawerProps({ open: true, mode: "inspector" })} />);
    const openPanel = container.querySelector("#workflow-tools-panel") as HTMLElement;
    expect(openPanel.getAttribute("aria-hidden")).toBe("false");
    expect(openPanel.hasAttribute("inert")).toBe(false);
    const badge = screen.getByRole("group", { name: /selected checkpoint terms have not been established/i });
    expect(badge.classList.contains("release-badges--compact")).toBe(true);
    expect(badge.title).toContain(modelType.release_readiness!.note);
    expect(badge.title).toContain(modelType.release_readiness!.terms);
    expect(badge.textContent).toContain("Conditional");
    expect(screen.queryByText(modelType.release_readiness!.license_note)).toBeNull();
  });

  it("unpins and closes the active inspector on a second click", () => {
    const setOpen = vi.fn();
    const setPinned = vi.fn();
    render(<StudioRightDrawer {...drawerProps({ open: true, pinned: true, mode: "inspector", setOpen, setPinned })} />);
    fireEvent.click(screen.getByRole("button", { name: "Node inspector" }));
    expect(setPinned).toHaveBeenCalledWith(false);
    expect(setOpen).toHaveBeenCalledWith(false);
  });

  it("isolates file browser Escape and toggles the active inspector tab", async () => {
    const setOpen = vi.fn();
    const selectedNodeType: CatalogNodeType = { ...modelType, fields: [
      { key: "asset", label: "Asset", kind: "path", default: "" },
    ] };
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(Response.json({
      root: "", directory: "", entries: [
        { name: "Music", path: "/Music", is_dir: true },
        { name: "Notes", path: "/Notes", is_dir: true },
      ],
    }));
    render(<StudioRightDrawer {...drawerProps({ open: true, mode: "inspector", selectedNodeType, setOpen })} />);
    fireEvent.click(screen.getByText("Browse"));
    await screen.findByText("Notes");
    fireEvent.change(screen.getByLabelText("Search this folder"), { target: { value: "mus" } });
    expect(screen.queryByText("Notes")).toBeNull();
    expect(screen.getByText("Music")).toBeTruthy();
    expect(screen.getByLabelText("Close file browser").textContent).toBe("×");
    expect(fireEvent.keyDown(document.body, { key: "Escape" })).toBe(false);
    expect(screen.queryByLabelText("Close file browser")).toBeNull();
    expect(setOpen).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole("button", { name: "Node inspector" }));
    expect(setOpen).toHaveBeenCalledWith(false);
    vi.mocked(globalThis.fetch).mockRestore();
  });

  it("separates inspector, workflow settings, and library content", () => {
    const { container, rerender } = render(<StudioRightDrawer {...drawerProps({ open: true, mode: "inspector" })} />);
    expect(screen.getAllByText("Demo model")).toHaveLength(1);
    expect(screen.getByRole("heading", { name: modelType.title })).toBeTruthy();
    const inspector = container.querySelector<HTMLElement>("#workflow-tools-panel .node-inspector");
    expect(inspector).toBeTruthy();
    expect(inspector?.dataset.nodeId).toBe(graph.nodes[0].id);
    expect(inspector?.textContent).not.toContain(graph.nodes[0].id);
    expect(screen.queryByText(graph.nodes[0].id)).toBeNull();
    expect(screen.queryByText("Workflow tools")).toBeNull();

    rerender(<StudioRightDrawer {...drawerProps({ open: true, mode: "workflow" })} />);
    expect(screen.getByRole("heading", { name: "Workflow settings" })).toBeTruthy();
    expect(screen.getByText("Workflow tools")).toBeTruthy();
    expect(screen.queryByText("Versions & subgraphs")).toBeNull();

    rerender(<StudioRightDrawer {...drawerProps({ open: true, mode: "library" })} />);
    expect(screen.getByRole("heading", { name: "Workflow library" })).toBeTruthy();
    expect(screen.getByText("Templates")).toBeTruthy();
    expect(screen.getByText("Saved")).toBeTruthy();
    expect(screen.queryByText("Versions & subgraphs")).toBeNull();
    expect(screen.queryByText("Workflow tools")).toBeNull();
    expect(document.querySelector(".library-pane")).toBeTruthy();
    expect(document.querySelectorAll(".library-pane .drawer-list-card")).toHaveLength(2);

    rerender(<StudioRightDrawer {...drawerProps({ open: true, mode: "versions" })} />);
    expect(screen.getByRole("heading", { name: "Versions & branches" })).toBeTruthy();
    expect(screen.getByText("Versions & subgraphs")).toBeTruthy();
    expect(screen.queryByText("Templates")).toBeNull();
    expect(screen.queryByText("Saved")).toBeNull();
  });

  it("exposes a distinct rail control for every right-panel mode", () => {
    const setMode = vi.fn();
    const setOpen = vi.fn();
    render(<StudioRightDrawer {...drawerProps({ open: true, mode: "workflow", setMode, setOpen })} />);

    for (const name of ["Node inspector", "Workflow library", "Versions and branches", "Runs and artifacts"]) {
      fireEvent.click(screen.getByRole("button", { name }));
    }
    expect(setMode.mock.calls.map(([mode]) => mode)).toEqual(["inspector", "library", "versions", "runs"]);

    fireEvent.click(screen.getByRole("button", { name: "Workflow settings" }));
    expect(setOpen).toHaveBeenCalledWith(false);
  });

  it("marks the selected right-panel mode for assistive technology", () => {
    const { rerender } = render(<StudioRightDrawer {...drawerProps({ open: true, mode: "library" })} />);

    expect(screen.getByRole("navigation", { name: "Right panel modes" })).toBeTruthy();
    const library = screen.getByRole("button", { name: "Workflow library" });
    expect(library.getAttribute("aria-current")).toBe("page");
    expect(library.classList.contains("active")).toBe(true);
    expect(screen.getByRole("button", { name: "Node inspector" }).hasAttribute("aria-current")).toBe(false);

    rerender(<StudioRightDrawer {...drawerProps({ open: false, pinned: false, mode: "library" })} />);
    expect(library.classList.contains("active")).toBe(false);
    expect(library.getAttribute("aria-pressed")).toBe("false");
    expect(library.hasAttribute("aria-current")).toBe(false);
    rerender(<StudioRightDrawer {...drawerProps({ pinned: true, mode: "library" })} />);
    expect(library.classList.contains("active")).toBe(true);
  });

  it("keeps the left rail interactive, distinguishes the rail icons, and labels the workflow node count", () => {
    const { container } = render(
      <>
        <StudioChrome {...chromeProps({ sidebarOpen: false })} />
        <StudioRightDrawer {...drawerProps({ open: true })} />
      </>,
    );
    expect(container.querySelector(".sidebar-rail")?.hasAttribute("inert")).toBe(false);
    const icon = (name: string) => screen.getByRole("button", { name }).querySelector("svg")?.innerHTML;
    expect(icon("Open node library")).not.toBe(icon("Workflow library"));
    expect(icon("Show canvas tools")).not.toBe(icon("Node inspector"));
    expect(icon("Open Model Hub")).not.toBe(icon("Open workflows panel"));
    expect(screen.getByLabelText("1 node in workflow").getAttribute("title")).toBe("1 node in workflow");
  });

  it("links the brand mark to GitHub docs and opens the searchable tab switcher", () => {
    const setActiveTabId = vi.fn();
    const secondGraph: GraphSpec = { ...graph, name: "Second mix" };
    render(
      <StudioChrome
        {...chromeProps({
          tabs: [
            { id: "tab", graph, selectedNodeId: null },
            { id: "tab-2", graph: secondGraph, selectedNodeId: null },
          ],
          activeTabId: "tab",
          setActiveTabId,
        })}
      />,
    );

    const docsLink = screen.getByRole("link", { name: /Arrietty/i });
    expect(docsLink.getAttribute("href")).toBe("https://github.com/seruva19/arrietty#readme");

    fireEvent.click(screen.getByRole("button", { name: /All open workflows/i }));
    fireEvent.change(screen.getByRole("searchbox", { name: "Search open workflows" }), {
      target: { value: "second" },
    });
    fireEvent.click(screen.getByRole("button", { name: /^Second mix/i }));
    expect(setActiveTabId).toHaveBeenCalledWith("tab-2");
  });

  it("filters templates and opens the selected Ultimate Drums workflow", () => {
    const openTemplate = vi.fn();
    const drums = { id: "generated.ZHJ1bXM.training", name: "Ultimate Drums training", backend: "drums", mode: "training" as const, variant: null };
    const other = { id: "generated.YWNl.training", name: "ACE-Step training", backend: "ace", mode: "training" as const, variant: null };
    render(<StudioRightDrawer {...drawerProps({
      open: true,
      mode: "library",
      catalog: { ...catalog, templates: [other, drums] },
      openTemplate,
    })} />);

    fireEvent.change(screen.getByRole("searchbox", { name: "Search templates" }), { target: { value: "ultimate drums" } });
    expect(screen.getByRole("button", { name: /Ultimate Drums training/ })).toBeTruthy();
    expect(screen.queryByRole("button", { name: /ACE-Step training/ })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /Ultimate Drums training/ }));
    expect(openTemplate).toHaveBeenCalledWith(drums);
  });

  it("announces loading while allowing a newer workflow selection", () => {
    const template = { id: "generated.ZGVtbw.training", name: "Demo training", backend: "demo", mode: "training" as const, variant: null };
    const openTemplate = vi.fn(async () => undefined);
    const loadSavedWorkflow = vi.fn(async () => undefined);
    render(<>
      <StudioLoadingIndicator message="Opening Demo training…" />
      <StudioRightDrawer {...drawerProps({
        open: true,
        mode: "library",
        catalog: {
          ...catalog,
          templates: [template],
          saved_workflows: [{ name: "Saved demo", slug: "saved-demo" }],
        },
        openTemplate,
        loadSavedWorkflow,
        isWorkflowLoading: true,
      })} />
    </>);

    expect(screen.getByRole("status").textContent).toContain("Opening Demo training");
    const templateButton = screen.getByRole("button", { name: /Demo training/ });
    const savedButton = screen.getByRole("button", { name: /Saved demo/ });
    expect(templateButton.hasAttribute("disabled")).toBe(false);
    expect(savedButton.hasAttribute("disabled")).toBe(false);
    fireEvent.click(templateButton);
    fireEvent.click(savedButton);
    expect(openTemplate).toHaveBeenCalledWith(template);
    expect(loadSavedWorkflow).toHaveBeenCalledWith("saved-demo");
    expect(document.querySelector(".library-pane")?.getAttribute("aria-busy")).toBe("true");
  });

  it("exports the current graph with a metadata-only catalog", () => {
    const createDescriptor = Object.getOwnPropertyDescriptor(URL, "createObjectURL");
    const revokeDescriptor = Object.getOwnPropertyDescriptor(URL, "revokeObjectURL");
    const createUrl = vi.fn(() => "blob:workflow");
    const click = vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined);
    vi.useFakeTimers();
    try {
      Object.defineProperty(URL, "createObjectURL", { configurable: true, value: createUrl });
      Object.defineProperty(URL, "revokeObjectURL", { configurable: true, value: vi.fn() });
      const metadata: GraphCatalog = {
        ...catalog,
        templates: [{ id: "generated.ZGVtbw.training", name: "Demo", backend: "demo", mode: "training", variant: null }],
        saved_workflows: [{ name: "Saved", slug: "saved" }],
      };
      const before = JSON.stringify(graph);
      expect(() => exportWorkflowBundle(graph, metadata)).not.toThrow();
      expect(createUrl).toHaveBeenCalled();
      expect(click).toHaveBeenCalled();
      expect(JSON.stringify(graph)).toBe(before);
      vi.runAllTimers();
    } finally {
      vi.useRealTimers();
      click.mockRestore();
      if (createDescriptor) Object.defineProperty(URL, "createObjectURL", createDescriptor);
      else Reflect.deleteProperty(URL, "createObjectURL");
      if (revokeDescriptor) Object.defineProperty(URL, "revokeObjectURL", revokeDescriptor);
      else Reflect.deleteProperty(URL, "revokeObjectURL");
    }
  });

  it("keeps Runs refresh separate from the drawer close control", () => {
    const { container } = render(<StudioRightDrawer {...drawerProps({ open: true, mode: "runs" })} />);

    const close = screen.getByRole("button", { name: "Close panel" });
    const refresh = screen.getByRole("button", { name: "Refresh" });
    expect(close.closest(".right-drawer-panel")).toBeTruthy();
    expect(refresh.closest(".runtime-panel-header")).toBeTruthy();
    expect(container.querySelector(".right-drawer.mode-runs")).toBeTruthy();
    const wide = screen.getByRole("button", { name: "Wide view" });
    fireEvent.click(wide);
    expect(container.querySelector(".right-drawer.wide-review")).toBeTruthy();
    expect(wide.getAttribute("aria-pressed")).toBe("true");
    expect(screen.getByRole("button", { name: "Refresh" })).toBe(refresh);
    fireEvent.click(wide);
    expect(container.querySelector(".right-drawer.wide-review")).toBeNull();
  });

  it("closes an unpinned drawer before fitting the newly aligned graph", () => {
    const autoAlignAndFitGraph = vi.fn();
    const setOpen = vi.fn();
    render(<StudioRightDrawer {...drawerProps({ open: true, autoAlignAndFitGraph, setOpen })} />);

    fireEvent.click(screen.getByRole("button", { name: "Align + Fit" }));

    expect(autoAlignAndFitGraph).toHaveBeenCalledOnce();
    expect(setOpen).toHaveBeenCalledWith(false);
  });

  it("keeps the right vertical rail mounted across collapsed and open states and toggles any active mode closed", () => {
    const setMode = vi.fn();
    const setOpen = vi.fn();
    const { container, rerender } = render(
      <StudioRightDrawer {...drawerProps({ open: false, mode: "runs", setMode, setOpen })} />,
    );

    const railWhenCollapsed = container.querySelector(".right-drawer-rail");
    expect(railWhenCollapsed).toBeTruthy();
    expect(container.querySelector(".right-drawer-mode-bar")).toBeNull();

    rerender(<StudioRightDrawer {...drawerProps({ open: true, mode: "runs", setMode, setOpen })} />);
    expect(container.querySelector(".right-drawer-rail")).toBe(railWhenCollapsed);
    expect(container.querySelector(".right-drawer-mode-bar")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Runs and artifacts" }));
    expect(setOpen).toHaveBeenCalledWith(false);
  });
});

function largeNodeTypes(): CatalogNodeType[] {
  return Array.from({ length: 600 }, (_, index) => ({
    type: `demo_${index}`,
    title: `Node ${String(index).padStart(3, "0")}`,
    category: "model",
    backend: "demo",
  }));
}

function LargeLibraryHarness({ types, onAdd, onDragStart, onDragEnd }: {
  types: CatalogNodeType[];
  onAdd?: (node: CatalogNodeType) => void;
  onDragStart?: ComponentProps<typeof StudioChrome>["onSidebarNodeDragStart"];
  onDragEnd?: ComponentProps<typeof StudioChrome>["onSidebarNodeDragEnd"];
}) {
  const [query, setQuery] = useState("");
  const [collapsed, setCollapsed] = useState<Set<string>>(() => new Set());
  const filtered = types.filter((node) => matchesNodeQuery(node, query));
  return <StudioChrome {...chromeProps({
    sidebarOpen: true,
    sidebarQuery: query,
    sidebarGroups: new Map([["model", filtered]]),
    collapsedCats: collapsed,
    setSidebarQuery: setQuery,
    toggleCategory: (category) => setCollapsed((current) => {
      const next = new Set(current);
      if (next.has(category)) next.delete(category);
      else next.add(category);
      return next;
    }),
    collapseAllGroups: () => setCollapsed(new Set(["model"])),
    expandAllGroups: () => setCollapsed(new Set()),
    onSidebarNodeAdd: onAdd || vi.fn(),
    onSidebarNodeDragStart: onDragStart || vi.fn(),
    onSidebarNodeDragEnd: onDragEnd || vi.fn(),
  })} />;
}

describe("virtual node sidebar", () => {
  it("bounds rows, reaches the end, preserves focused rows, and filters and selects", () => {
    const types = largeNodeTypes();
    const onAdd = vi.fn();
    const onDragStart = vi.fn();
    const { container } = render(<LargeLibraryHarness types={types} onAdd={onAdd} onDragStart={onDragStart} />);
    const scroller = container.querySelector(".sidebar-nodes") as HTMLDivElement;
    Object.defineProperty(scroller, "clientHeight", { configurable: true, value: 180 });
    fireEvent(window, new Event("resize"));
    expect(scroller.querySelectorAll(".sidebar-node-item").length).toBeLessThan(40);

    const first = screen.getByRole("button", { name: /Node 000/ });
    act(() => first.focus());
    scroller.scrollTop = 1000000;
    fireEvent.scroll(scroller);
    const last = screen.getByRole("button", { name: /Node 599/ });
    expect(document.activeElement).toBe(first);
    expect(scroller.querySelectorAll(".sidebar-node-item").length).toBeLessThan(40);
    fireEvent.keyDown(first, { key: "End" });
    expect(document.activeElement).toBe(last);
    fireEvent.click(last);
    fireEvent.click(screen.getByRole("button", { name: "Add Node 599 to canvas" }));
    expect(onAdd).toHaveBeenLastCalledWith(types[599]);

    const search = screen.getByRole("searchbox", { name: "Search node library" });
    act(() => search.focus());
    fireEvent.change(search, { target: { value: "Node 017" } });
    expect(scroller.scrollTop).toBe(0);
    expect(scroller.querySelector(".sidebar-category-count")?.textContent).toBe("1");
    const category = scroller.querySelector(".sidebar-category-header") as HTMLButtonElement;
    fireEvent.click(category);
    expect(scroller.querySelectorAll(".sidebar-node-item")).toHaveLength(0);
    fireEvent.click(category);
    expect(screen.getByRole("button", { name: "Add Node 017 to canvas" })).toBeTruthy();
    const filtered = within(scroller).getByRole("button", { name: /Node 017/ });
    const transfer = { setData: vi.fn(), effectAllowed: "all" };
    fireEvent.dragStart(filtered, { dataTransfer: transfer });
    expect(onDragStart).toHaveBeenCalledOnce();
    expect(onDragStart.mock.calls[0][0].dataTransfer).toBe(transfer);
    expect(onDragStart.mock.calls[0][1]).toBe(types[17]);
    expect(transfer.setData).not.toHaveBeenCalled();
    fireEvent.click(filtered);
    fireEvent.click(screen.getByRole("button", { name: "Add Node 017 to canvas" }));
    expect(onAdd).toHaveBeenLastCalledWith(types[17]);
  });

  it("moves Tab across an unmounted row and updates the window after resize", () => {
    const { container } = render(<LargeLibraryHarness types={largeNodeTypes()} />);
    const scroller = container.querySelector(".sidebar-nodes") as HTMLDivElement;
    Object.defineProperty(scroller, "clientHeight", { configurable: true, value: 120 });
    fireEvent(window, new Event("resize"));
    const mounted = Array.from(scroller.querySelectorAll<HTMLButtonElement>(".sidebar-node-item"));
    const smallCount = mounted.length;
    const boundary = mounted[mounted.length - 1];
    const title = boundary.querySelector(".sidebar-node-title")!.textContent!;
    const nextIndex = Number(title.slice(-3)) + 1;
    act(() => boundary.focus());
    fireEvent.keyDown(boundary, { key: "Tab" });
    expect((document.activeElement as HTMLElement).textContent).toContain(`Node ${String(nextIndex).padStart(3, "0")}`);
    expect(scroller.querySelectorAll(".sidebar-node-item").length).toBeLessThan(40);

    Object.defineProperty(scroller, "clientHeight", { configurable: true, value: 480 });
    fireEvent(window, new Event("resize"));
    expect(scroller.querySelectorAll(".sidebar-node-item").length).toBeGreaterThan(smallCount);
  });

  it("keeps a dragged row mounted across scrolling and releases it on drag end", () => {
    const onDragStart = vi.fn();
    const onDragEnd = vi.fn();
    const { container } = render(<LargeLibraryHarness types={largeNodeTypes()} onDragStart={onDragStart} onDragEnd={onDragEnd} />);
    const scroller = container.querySelector(".sidebar-nodes") as HTMLDivElement;
    Object.defineProperty(scroller, "clientHeight", { configurable: true, value: 180 });
    fireEvent(window, new Event("resize"));
    const first = screen.getByRole("button", { name: /Node 000/ });
    fireEvent.dragStart(first, { dataTransfer: { setData: vi.fn(), effectAllowed: "all" } });
    scroller.scrollTop = 1000000;
    fireEvent.scroll(scroller);
    expect(first.isConnected).toBe(true);
    expect(scroller.querySelectorAll(".sidebar-node-item").length).toBeLessThan(40);
    expect(screen.getByRole("button", { name: /Node 599/ })).toBeTruthy();
    fireEvent.dragEnd(first);
    expect(onDragStart).toHaveBeenCalledOnce();
    expect(onDragEnd).toHaveBeenCalledOnce();
    expect(first.isConnected).toBe(false);
  });

  it("uses measured row heights instead of assuming all cards have the same height", () => {
    const original = HTMLElement.prototype.getBoundingClientRect;
    const measurement = vi.spyOn(HTMLElement.prototype, "getBoundingClientRect").mockImplementation(function (this: HTMLElement) {
      if (!this.classList.contains("sidebar-virtual-row")) return original.call(this);
      const button = this.querySelector(".sidebar-node-item");
      const height = button ? (button.textContent?.includes("Node 000") ? 97 : 41) : 29;
      return { x: 0, y: 0, top: 0, left: 0, right: 220, bottom: height, width: 220, height, toJSON: () => ({}) } as DOMRect;
    });
    try {
      render(<LargeLibraryHarness types={largeNodeTypes()} />);
      const first = screen.getByRole("button", { name: /Node 000/ }).closest(".sidebar-virtual-row") as HTMLElement;
      const second = screen.getByRole("button", { name: /Node 001/ }).closest(".sidebar-virtual-row") as HTMLElement;
      expect(Number.parseFloat(second.style.top) - Number.parseFloat(first.style.top)).toBeCloseTo(97);
    } finally {
      measurement.mockRestore();
    }
  });

  it("toggles Floating Spatial vs Labeled Slim Rail and opens the floating Problems sheet", () => {
    expect(studioLayoutClassName({
      sidebarOpen: false,
      sidebarPinned: false,
      leftRailPinned: false,
      rightPanelVisible: false,
      rightPanelPinned: false,
      canvasToolbarOpen: false,
      problemsOpen: false,
    }).split(" ")).not.toContain("left-rail-pinned");

    const pinnedClasses = studioLayoutClassName({
      sidebarOpen: false,
      sidebarPinned: false,
      leftRailPinned: true,
      rightPanelVisible: false,
      rightPanelPinned: false,
      canvasToolbarOpen: false,
      problemsOpen: true,
    }).split(" ");
    expect(pinnedClasses).toContain("left-rail-pinned");
    expect(pinnedClasses).toContain("problems-open");

    const onToggle = vi.fn();
    const { container, rerender } = render(
      <ProblemsPanel problems={[]} phase="complete" open={false} onToggle={onToggle} />,
    );
    expect(container.querySelector(".problems-panel--collapsed")).toBeTruthy();
    expect(screen.getByText("0 issues")).toBeTruthy();
    fireEvent.click(screen.getByRole("button", { name: /Problems:/ }));
    expect(onToggle).toHaveBeenCalledOnce();

    rerender(<ProblemsPanel problems={[]} phase="complete" open={true} onToggle={onToggle} />);
    expect(container.querySelector(".problems-panel--open")).toBeTruthy();

    rerender(<ProblemsPanel problems={[]} phase="idle" open={false} onToggle={onToggle} />);
    expect(container.querySelector(".problems-panel--neutral")).toBeTruthy();
    expect(screen.getByText("Not checked")).toBeTruthy();

    rerender(<ProblemsPanel problems={[]} phase="validating" open={false} onToggle={onToggle} />);
    expect(screen.getByText("Checking…")).toBeTruthy();

    rerender(<ProblemsPanel problems={[]} phase="failed" open={false} onToggle={onToggle} />);
    expect(container.querySelector(".problems-panel--error")).toBeTruthy();
    expect(screen.getByText("Check failed")).toBeTruthy();
  });
});
