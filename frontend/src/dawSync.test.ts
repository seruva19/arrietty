// @vitest-environment jsdom
import { createElement } from "react";
import { describe, expect, it, vi, beforeEach, afterEach } from "vitest";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import {
  BpmClockTracker,
  DawSyncController,
  MIDI_CLOCK,
  MIDI_CONTINUE,
  MIDI_START,
  MIDI_STOP,
  ccToSteeringScale,
  decodeMidiSpp,
  encodeMidiSpp,
  parseMidiMessage,
} from "./dawSync";
import { DawSyncPopover } from "./DawSyncPopover";
import { DawExportAction } from "./DawExportAction";
import { NodeInspector } from "./NodeInspector";
import { dawSyncController } from "./dawSync";
import type { BoundRunArtifact, CatalogNodeType, GraphNode } from "./studio-types";

describe("dawSync WebMIDI & OSC protocol", () => {
  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("encodes and decodes MIDI SPP and parses transport + CC messages", () => {
    const spp = encodeMidiSpp(321);
    expect(decodeMidiSpp(spp)).toBe(321);
    expect(parseMidiMessage(spp)).toEqual({ kind: "spp", sixteenthBeats: 321 });
    expect(parseMidiMessage([MIDI_CLOCK])).toEqual({ kind: "clock" });
    expect(parseMidiMessage([MIDI_START])).toEqual({ kind: "start" });
    expect(parseMidiMessage([MIDI_CONTINUE])).toEqual({ kind: "continue" });
    expect(parseMidiMessage([MIDI_STOP])).toEqual({ kind: "stop" });

    const cc = parseMidiMessage([0xb2, 74, 127]);
    expect(cc).toEqual({
      kind: "cc",
      channel: 3,
      cc: 74,
      value: 127,
      normalized: 1,
      steeringScale: 2,
    });
    expect(ccToSteeringScale(0)).toBe(-2);
    expect(ccToSteeringScale(64)).toBeCloseTo(0.02, 2);
  });

  it("estimates BPM accurately from 24 PPQN MIDI Clock ticks", () => {
    const tracker = new BpmClockTracker();
    const targetBpm = 125;
    const tickMs = 60_000 / (targetBpm * 24);
    let bpm: number | null = null;
    for (let i = 0; i < 12; i += 1) {
      bpm = tracker.pushTick(1000 + i * tickMs);
    }
    expect(bpm).toBe(125);
  });

  it("arms MIDI Learn, binds CC, and dispatches steering scale updates", () => {
    const ctrl = new DawSyncController();
    const bound = vi.fn();
    const received = vi.fn();

    ctrl.armMidiLearn({ targetId: "steering:n1:slot_1", label: "Warmth", onBound: bound });
    expect(ctrl.getState().midiLearnTarget?.label).toBe("Warmth");

    const unsub = ctrl.subscribeCc(21, received);
    ctrl.handleMidiBytes([0xb0, 21, 127], 100);
    expect(bound).toHaveBeenCalledWith(21, 1);
    expect(ctrl.getState().midiLearnTarget).toBeNull();
    expect(received).toHaveBeenCalledWith(127, 2, 1);

    ctrl.handleMidiBytes([0xb0, 21, 0], 110);
    expect(received).toHaveBeenLastCalledWith(0, -2, 1);
    unsub();
  });

  it("handles missing WebMIDI gracefully without throwing", async () => {
    const ctrl = new DawSyncController();
    const ok = await ctrl.connectWebMidi();
    expect(ok).toBe(false);
    expect(ctrl.getState().midiSupported).toBe(false);
    expect(ctrl.getState().midiError).toContain("WebMIDI is unavailable");
  });
});

describe("DawSyncPopover and DawExportAction UI", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
  });

  it("opens DAW Sync popover, fetches OSC status, enables OSC, and sends /play", async () => {
    const fetchMock = vi.fn(async (url: string) => {
      if (url === "/api/studio/daw-sync/status") {
        return new Response(
          JSON.stringify({
            enabled: false,
            host: "127.0.0.1",
            listen_port: 9000,
            target_host: "127.0.0.1",
            target_port: 9001,
            running: false,
            received_count: 0,
            sent_count: 0,
            last_message: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/studio/daw-sync/osc/enable") {
        return new Response(
          JSON.stringify({
            enabled: true,
            host: "127.0.0.1",
            listen_port: 9000,
            target_host: "127.0.0.1",
            target_port: 9001,
            running: true,
            received_count: 0,
            sent_count: 0,
            last_message: null,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url === "/api/studio/daw-sync/osc/send") {
        return new Response(
          JSON.stringify({
            ok: true,
            status: {
              enabled: true,
              host: "127.0.0.1",
              listen_port: 9000,
              target_host: "127.0.0.1",
              target_port: 9001,
              running: true,
              received_count: 0,
              sent_count: 1,
              last_message: null,
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response("{}", { status: 404 });
    });
    vi.stubGlobal("fetch", fetchMock);

    render(createElement(DawSyncPopover));
    fireEvent.click(screen.getByRole("button", { name: "DAW Sync (OSC and WebMIDI)" }));
    await screen.findByText(/Disabled by default/i);

    fireEvent.click(screen.getByRole("button", { name: "Enable OSC Sync" }));
    await screen.findByRole("button", { name: "Disable OSC Sync" });

    fireEvent.click(screen.getByRole("button", { name: "Play" }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(
        "/api/studio/daw-sync/osc/send",
        expect.objectContaining({ method: "POST" }),
      );
    });
  });

  it("exports .dawproject via DawExportAction 1-click button", async () => {
    const fetchMock = vi.fn(async () =>
      new Response(
        JSON.stringify({
          ok: true,
          format: "dawproject",
          output_path: "/workspace/exports/session.dawproject",
          validation: { valid: true },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      ),
    );
    vi.stubGlobal("fetch", fetchMock);

    const artifacts: BoundRunArtifact[] = [
      {
        run_id: "run-1",
        run_label: "run-1",
        workflow_name: "demo",
        artifact_id: "a1",
        kind: "sample",
        name: "drums.wav",
        relative_path: "runs/run-1/drums.wav",
        path: "runs/run-1/drums.wav",
        size_bytes: 1024,
        modified_at: 1766188800,
        is_directory: false,
      },
    ];

    render(createElement(DawExportAction, { artifacts, title: "Session", compact: true }));
    fireEvent.click(screen.getByRole("button", { name: "Export .dawproject" }));
    await screen.findByText(/Exported session\.dawproject/i);
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/studio/export-daw",
      expect.objectContaining({ method: "POST" }),
    );
  });

  it("assigns unique steering slot IDs after deletion and cancels MIDI Learn on node switch", () => {
    const nodeType: CatalogNodeType = {
      type: "inference_acestep",
      title: "ACE-Step 1.5 Inference",
      category: "Generate",
      inputs: [],
      outputs: [],
      fields: [],
    };
    const makeNode = (id: string, slots: Array<Record<string, unknown>>): GraphNode => ({
      id,
      type: "inference_acestep",
      position: { x: 0, y: 0 },
      params: { steering_slots: slots },
    });
    const onParamsChange = vi.fn();

    // Node A starts with slot_2 only (as if slot_1 was deleted) -> adding a slot must pick slot_1, not duplicate slot_2
    const nodeA = makeNode("node-a", [
      { slot_id: "slot_2", label: "Concept 2", vector_path: "", scale: 1.0, midi_cc: null },
    ]);
    const { rerender } = render(
      createElement(NodeInspector, {
        node: nodeA,
        nodeType,
        onParamChange: vi.fn(),
        onParamsChange,
      }),
    );

    fireEvent.click(screen.getByRole("button", { name: "+ Add Steering Slot" }));
    expect(onParamsChange).toHaveBeenCalledTimes(1);
    const addedSlots = onParamsChange.mock.calls[0][1].steering_slots as Array<{ slot_id: string }>;
    expect(addedSlots.map((s) => s.slot_id)).toEqual(["slot_2", "slot_1"]);

    // Arm MIDI Learn on node A, then switch inspector to node B -> MIDI Learn must cancel and NOT write to node A
    fireEvent.click(screen.getByRole("button", { name: "MIDI Learn" }));
    expect(dawSyncController.getState().midiLearnTarget?.targetId).toBe("steering:node-a:slot_2");

    const nodeB = makeNode("node-b", [
      { slot_id: "slot_2", label: "Node B Slot", vector_path: "", scale: 0.5, midi_cc: null },
    ]);
    rerender(
      createElement(NodeInspector, {
        node: nodeB,
        nodeType,
        onParamChange: vi.fn(),
        onParamsChange,
      }),
    );
    expect(dawSyncController.getState().midiLearnTarget).toBeNull();
    dawSyncController.handleMidiBytes([0xb0, 74, 127], 1000);
    // onParamsChange must still only have the 1 earlier call (not a stale write into node-a)
    expect(onParamsChange).toHaveBeenCalledTimes(1);
  });
});
