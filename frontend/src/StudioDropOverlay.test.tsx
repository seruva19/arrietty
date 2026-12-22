import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import fixtures from "./audio-workflow-fixtures.json";
import { ArrangeWorkspace } from "./daw/ArrangeWorkspace";
import { createDefaultDawProject } from "./daw/dawProjectState";
import { OutputStageMonitor } from "./InspectorNodeWidgets";
import { ServerPathField } from "./ServerPathField";
import { StudioDropOverlay } from "./StudioDropOverlay";
import { useStudioFileDrop } from "./useStudioFileDrop";
import { WorkflowReviewPanel } from "./WorkflowReviewPanel";
import * as studioUtils from "./studio-utils";
import type { ArrangeImportBundle } from "./daw/ArrangeWorkspace";
import type { BoundRunArtifact, FieldSpec, GraphCatalog, GraphSpec, RunRecord, StatusLevel } from "./studio-types";

vi.mock("./studio-review-requests", () => ({
  queryReviews: vi.fn(async () => ({ scope: "project-local", ratings: [], bests: [] })),
  saveRating: vi.fn(),
  saveBest: vi.fn(),
}));

function fromBase64(b64: string): Uint8Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

function makeFile(name: string, b64: string): File {
  const bytes = fromBase64(b64);
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return new File([copy.buffer], name, { type: "application/octet-stream" });
}

function makeDropEventInit(files: File[], types: string[] = ["Files"]) {
  return {
    dataTransfer: {
      types,
      files,
      dropEffect: "none",
    },
  };
}

const CATALOG: GraphCatalog = {
  version: 8,
  node_types: [
    {
      type: "audio_source",
      title: "Audio Source",
      category: "data",
      fields: [{ key: "path", label: "Audio File", kind: "path", default: "" }],
    },
    {
      type: "midi_dataset",
      title: "MIDI Dataset",
      category: "data",
      fields: [{ key: "midi_paths", label: "MIDI Paths", kind: "multiline", default: "" }],
    },
  ],
  templates: [],
  saved_workflows: [],
};

const BASE_GRAPH: GraphSpec = {
  version: 8,
  name: "Current Tab",
  nodes: [
    { id: "midi-1", type: "midi_dataset", params: { midi_paths: "studio_uploads/first.mid" }, position: { x: 0, y: 0 } },
  ],
  edges: [],
};

function DropHarness(props: {
  graph?: GraphSpec;
  onImportWorkflow?: (graph: GraphSpec) => void;
  onAddAudioInputNode?: (uploadedPath: string, fileName: string) => void;
  onParamChange?: (nodeId: string, field: FieldSpec, value: unknown) => void;
  onOpenInArrange?: (bundle: ArrangeImportBundle) => void;
  onDropStatus?: (message: string, level: StatusLevel) => void;
  onJumpToNode?: (nodeId: string) => void;
  onInnerDrop?: () => void;
}) {
  const drop = useStudioFileDrop({
    graph: props.graph ?? BASE_GRAPH,
    catalog: CATALOG,
    onImportWorkflow: props.onImportWorkflow,
    onAddAudioInputNode: props.onAddAudioInputNode,
    onParamChange: props.onParamChange ?? vi.fn(),
    onOpenInArrange: props.onOpenInArrange ?? vi.fn(),
    onDropStatus: props.onDropStatus,
  });
  return (
    <div data-testid="studio-root" {...drop.captureHandlers}>
      <div data-testid="inner-drop-zone" onDrop={props.onInnerDrop}>
        <ServerPathField
          label="Audio Input"
          value=""
          selection="file"
          invalid={false}
          onChange={vi.fn()}
        />
      </div>
      <StudioDropOverlay
        dragActive={drop.dragActive}
        plainMedia={drop.plainMedia}
        importNotice={drop.importNotice}
        midiTargets={drop.midiTargets}
        uploading={drop.uploading}
        uploadError={drop.uploadError}
        onCancel={drop.handleCancel}
        onDismissNotice={drop.dismissImportNotice}
        onJumpToNode={props.onJumpToNode}
        onAddAudioInput={drop.handleAddAudioInput}
        onOpenInArrange={drop.handleOpenInArrange}
        onAttachMidi={drop.handleAttachMidi}
        onUploadWorkspace={drop.handleUploadWorkspace}
      />
    </div>
  );
}

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("StudioDropOverlay capture-phase interception & zero-silent-upload", () => {
  it("intercepts drops directly over ServerPathField with 0 uploads before confirmation and 0 on Cancel", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    render(<DropHarness />);

    const pathInput = screen.getByLabelText("Audio Input");
    const wavFile = makeFile("plain.wav", fixtures.plain_wav);
    fireEvent.drop(pathInput, makeDropEventInit([wavFile]));

    const dialog = await screen.findByRole("dialog");
    expect(dialog.getAttribute("aria-modal")).toBe("true");
    expect(fetchMock).not.toHaveBeenCalled();

    const arrangeBtn = screen.getByRole("button", { name: "Open in Arrange" }) as HTMLButtonElement;
    expect(arrangeBtn.disabled).toBe(false);

    fireEvent.click(screen.getByRole("button", { name: "Cancel" }));
    expect(screen.queryByRole("dialog")).toBeNull();
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("extracts embedded workflow client-side with 0 network calls and opens in new tab without launching", async () => {
    const fetchMock = vi.fn();
    vi.stubGlobal("fetch", fetchMock);
    const onImportWorkflow = vi.fn();
    const onDropStatus = vi.fn();
    render(<DropHarness onImportWorkflow={onImportWorkflow} onDropStatus={onDropStatus} />);

    const wfWav = makeFile("embedded.wav", fixtures.wav);
    fireEvent.drop(screen.getByTestId("studio-root"), makeDropEventInit([wfWav]));

    await waitFor(() => expect(onImportWorkflow).toHaveBeenCalledTimes(1));
    expect(onImportWorkflow.mock.calls[0][0]).toMatchObject({ version: 8, name: "CrossLang Small" });
    expect(onDropStatus).toHaveBeenCalledWith(
      expect.stringContaining("backend=acestep"),
      "warning",
    );
    expect(onDropStatus).toHaveBeenCalledWith(
      expect.stringContaining("custom_unknown_node"),
      "warning",
    );
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("disables Open in Arrange for plain MP3 and handles upload success and failure honestly", async () => {
    const fetchMock = vi.fn(async () => new Response(JSON.stringify({ detail: "Disk full" }), { status: 500 }));
    vi.stubGlobal("fetch", fetchMock);
    const onAddAudioInputNode = vi.fn();
    render(<DropHarness onAddAudioInputNode={onAddAudioInputNode} />);

    const mp3File = makeFile("beat.mp3", fixtures.plain_mp3);
    fireEvent.drop(screen.getByTestId("studio-root"), makeDropEventInit([mp3File]));

    await screen.findByRole("dialog");
    expect((screen.getByRole("button", { name: "Open in Arrange" }) as HTMLButtonElement).disabled).toBe(true);
    expect(screen.getByText(/Arrange supports WAV, FLAC, and MIDI/i)).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Add as Audio Input node" }));
    await screen.findByRole("alert");
    expect(onAddAudioInputNode).not.toHaveBeenCalled();

    fetchMock.mockResolvedValueOnce(
      new Response(JSON.stringify({ path: "studio_uploads/beat.mp3" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    fireEvent.click(screen.getByRole("button", { name: "Add as Audio Input node" }));
    await waitFor(() => expect(onAddAudioInputNode).toHaveBeenCalledWith("studio_uploads/beat.mp3", "beat.mp3"));
    expect(screen.queryByRole("dialog")).toBeNull();
  });

  it("appends uploaded MIDI path to multiline midi_paths target rather than overwriting", async () => {
    const fetchMock = vi.fn(async () =>
      new Response(JSON.stringify({ path: "studio_uploads/second.mid" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    vi.stubGlobal("fetch", fetchMock);
    const onParamChange = vi.fn();
    render(<DropHarness onParamChange={onParamChange} />);

    const midiFile = makeFile("second.mid", fixtures.plain_midi);
    fireEvent.drop(screen.getByTestId("studio-root"), makeDropEventInit([midiFile]));

    const attachBtn = await screen.findByRole("button", { name: "Attach to MIDI Input (MIDI Dataset)" });
    fireEvent.click(attachBtn);
    await waitFor(() => expect(onParamChange).toHaveBeenCalledTimes(1));
    expect(onParamChange.mock.calls[0][0]).toBe("midi-1");
    expect(onParamChange.mock.calls[0][2]).toBe("studio_uploads/first.mid\nstudio_uploads/second.mid");
  });

  it("does not intercept internal sidebar node drags", () => {
    const onInnerDrop = vi.fn();
    render(<DropHarness onInnerDrop={onInnerDrop} />);
    fireEvent.drop(
      screen.getByTestId("inner-drop-zone"),
      makeDropEventInit([], ["application/x-arrietty-node-type", "text/plain"]),
    );
    expect(onInnerDrop).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole("dialog")).toBeNull();
  });
});

describe("Share Portable links and Arrange import honesty", () => {
  it("renders Share Portable links (?metadata=portable) in WorkflowReviewPanel and OutputStageMonitor", async () => {
    const run: RunRecord = {
      run_id: "run-1",
      project_name: "Current Tab",
      workflow_name: "Current Tab",
      output_dir: "out",
      status: "completed",
      stage: "Completed",
      current_step: 1,
      total_steps: 1,
      latest_metrics: {},
    };
    const artifacts: BoundRunArtifact[] = [
      {
        run_id: "run-1",
        run_label: "Run 1",
        workflow_name: "Demo",
        artifact_id: "art-wav",
        kind: "sample",
        name: "take.wav",
        relative_path: "samples/take.wav",
        size_bytes: 1234,
        modified_at: 1,
      },
      {
        run_id: "run-1",
        run_label: "Run 1",
        workflow_name: "Demo",
        artifact_id: "art-json",
        kind: "report",
        name: "report.json",
        relative_path: "report.json",
        size_bytes: 50,
        modified_at: 1,
      },
    ];
    vi.spyOn(studioUtils, "fetchJson").mockImplementation(async <T,>(path: string) => {
      if (path.includes("/artifacts")) return { artifacts } as T;
      return [] as T;
    });

    render(
      <>
        <WorkflowReviewPanel
          graph={BASE_GRAPH}
          runs={[run]}
          selectedRunId="run-1"
          selectedNode={null}
          selectedNodeType={null}
          onSelectRun={vi.fn()}
          onParamChange={vi.fn()}
          launchGraph={vi.fn()}
          isLaunching={false}
        />
        <OutputStageMonitor samples={[artifacts[0]]} running={false} />
      </>,
    );

    await waitFor(() => {
      expect(screen.getByRole("link", { name: "Share portable samples/take.wav" })).toBeTruthy();
      expect(screen.getAllByRole("link", { name: "Share portable take.wav" }).length).toBeGreaterThanOrEqual(1);
    });
    const portableLinks = screen.getAllByRole("link", { name: /Share portable/i });
    expect(portableLinks.length).toBeGreaterThanOrEqual(2);
    for (const link of portableLinks) {
      expect(link.getAttribute("href")).toBe("/api/runs/run-1/artifacts/art-wav/content?metadata=portable");
      expect(link.getAttribute("download")).toBe("take.portable.wav");
    }
    expect(screen.queryByRole("link", { name: /Share portable report\.json/i })).toBeNull();
  });

  it("surfaces Arrange import failure honestly without fabricating nonexistent clips", async () => {
    const emptyDoc = { ...createDefaultDawProject("demo", "Demo"), tracks: [] };
    const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
      if (url === "/api/daw/projects" && (!init?.method || init.method === "GET")) {
        return new Response(JSON.stringify({ projects: [] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/import-media")) {
        return new Response(JSON.stringify({ detail: "Unsupported media format" }), {
          status: 400,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.startsWith("/api/daw/projects")) {
        return new Response(JSON.stringify(emptyDoc), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response("{}", { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);
    const onConsumed = vi.fn();

    render(
      <ArrangeWorkspace
        pendingImport={{
          title: "Demo",
          items: [{ name: "broken.mp3", sourcePath: "studio_uploads/broken.mp3", kind: "audio" }],
        }}
        onImportConsumed={onConsumed}
      />,
    );

    await screen.findByText(/Arrange import failed: broken\.mp3: Unsupported media format/i);
    expect(onConsumed).toHaveBeenCalledTimes(1);
    expect(screen.queryByText("broken.mp3")).toBeNull();
  });

  it("ignores stale out-of-order drop results and rejects drops while an upload is in flight", async () => {
    const onStatus = vi.fn();
    let resolveFirstUpload: ((resp: Response) => void) | null = null;
    const fetchMock = vi.fn(
      () =>
        new Promise<Response>((resolve) => {
          resolveFirstUpload = resolve;
        }),
    );
    vi.stubGlobal("fetch", fetchMock);

    render(<DropHarness onDropStatus={onStatus} />);
    const root = screen.getByTestId("studio-root");
    const wavA = makeFile("first.wav", fixtures.plain_wav);
    const wavB = makeFile("second.wav", fixtures.plain_wav);

    fireEvent.drop(root, makeDropEventInit([wavA]));
    fireEvent.drop(root, makeDropEventInit([wavB]));
    await screen.findByText(/second\.wav/i);
    expect(screen.queryByText(/first\.wav/i)).toBeNull();

    // Start upload for second.wav, then drop another file while upload is in flight
    fireEvent.click(screen.getByRole("button", { name: "Add as Audio Input node" }));
    await waitFor(() => expect(fetchMock).toHaveBeenCalledTimes(1));
    fireEvent.drop(root, makeDropEventInit([wavA]));
    expect(onStatus).toHaveBeenCalledWith(expect.stringMatching(/Wait for the current upload/i), "warning");

    resolveFirstUpload!(
      new Response(JSON.stringify({ path: "studio_uploads/second.wav" }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      }),
    );
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull());
  });

  it("shows a visible import notice on workflow drop and clickable jump-to-node fields for portable paths", async () => {
    const onImport = vi.fn();
    render(<DropHarness onImportWorkflow={onImport} />);

    const wfWav = makeFile("embedded_demo.wav", fixtures.wav);
    fireEvent.drop(screen.getByTestId("studio-root"), makeDropEventInit([wfWav]));

    const notice = await screen.findByTestId("studio-drop-notice");
    expect(notice.getAttribute("role")).toBe("alert");
    expect(notice.textContent).toMatch(/embedded_demo\.wav/i);
    expect(notice.textContent).toMatch(/custom_unknown_node/i);

    fireEvent.click(screen.getByRole("button", { name: "Dismiss import notice" }));
    await waitFor(() => expect(screen.queryByTestId("studio-drop-notice")).toBeNull());

    const onJump = vi.fn();
    const onDismiss = vi.fn();
    render(
      <StudioDropOverlay
        dragActive={false}
        plainMedia={null}
        importNotice={{
          id: 99,
          fileName: "demo_portable_workflow.flac",
          workflowName: "Portable Demo",
          backend: "acestep",
          effectiveSeed: 777,
          embedMode: "portable",
          redactedPathFields: ["dataset-source.audio_dir"],
          unknownNodeTypes: [],
        }}
        midiTargets={[]}
        uploading={false}
        uploadError={null}
        onCancel={vi.fn()}
        onDismissNotice={onDismiss}
        onJumpToNode={onJump}
        onAddAudioInput={vi.fn()}
        onOpenInArrange={vi.fn()}
        onAttachMidi={vi.fn()}
        onUploadWorkspace={vi.fn()}
      />,
    );

    const portableNotice = screen.getByTestId("studio-drop-notice");
    expect(portableNotice.textContent).toMatch(/Portable workflow imported/i);
    expect(portableNotice.textContent).toMatch(/seed 777/i);
    fireEvent.click(screen.getByRole("button", { name: "dataset-source.audio_dir" }));
    expect(onJump).toHaveBeenCalledWith("dataset-source");
    fireEvent.click(screen.getByRole("button", { name: "Dismiss import notice" }));
    expect(onDismiss).toHaveBeenCalledTimes(1);
  });
});
