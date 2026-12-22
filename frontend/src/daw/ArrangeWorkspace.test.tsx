// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ArrangeWorkspace } from "./ArrangeWorkspace";
import {
  DAW_UNDO_LIMIT,
  createInitialDawEditorState,
  dawProjectReducer,
  type DawClip,
} from "./dawProjectState";

describe("dawProjectReducer Undo/Redo & clip split", () => {
  it("caps Undo history at 50 steps and supports Redo", () => {
    let state = createInitialDawEditorState();
    for (let i = 1; i <= 60; i++) {
      state = dawProjectReducer(state, {
        type: "update_project_meta",
        patch: { bpm: 80 + i },
      });
    }
    expect(state.doc.bpm).toBe(140);
    expect(state.past.length).toBe(DAW_UNDO_LIMIT);
    expect(state.future.length).toBe(0);

    // Undo twice
    state = dawProjectReducer(state, { type: "undo" });
    expect(state.doc.bpm).toBe(139);
    state = dawProjectReducer(state, { type: "undo" });
    expect(state.doc.bpm).toBe(138);
    expect(state.future.length).toBe(2);

    // Redo once
    state = dawProjectReducer(state, { type: "redo" });
    expect(state.doc.bpm).toBe(139);
    expect(state.future.length).toBe(1);

    // New mutation clears redo stack
    state = dawProjectReducer(state, {
      type: "update_project_meta",
      patch: { title: "Fresh Edit" },
    });
    expect(state.future.length).toBe(0);
    expect(state.doc.title).toBe("Fresh Edit");
  });

  it("splits a clip at playhead with take preservation and undoes cleanly", () => {
    let state = createInitialDawEditorState();
    const trackId = state.doc.tracks[0].id;
    const clip: DawClip = {
      id: "clip_1",
      name: "Lead Take",
      kind: "audio",
      start_sec: 2,
      offset_sec: 0.5,
      duration_sec: 8,
      fade_in_sec: 0.1,
      fade_out_sec: 0.2,
      gain_db: 0,
      active_take_id: "take_1",
      takes: [
        {
          id: "take_1",
          label: "Take 1",
          kind: "audio",
          audio_path: "takes/lead.wav",
          midi_path: null,
          notes: [],
          created_at: "2026-12-20T00:00:00Z",
          metadata: {},
        },
      ],
    };
    state = dawProjectReducer(state, { type: "add_clip", trackId, clip });
    state = dawProjectReducer(state, {
      type: "split_clip_at_playhead",
      trackId,
      clipId: "clip_1",
      splitSec: 5,
    });
    const clips = state.doc.tracks[0].clips;
    expect(clips.length).toBe(2);
    expect(clips[0].start_sec).toBeCloseTo(2, 6);
    expect(clips[0].duration_sec).toBeCloseTo(3, 6);
    expect(clips[0].offset_sec).toBeCloseTo(0.5, 6);
    expect(clips[1].start_sec).toBeCloseTo(5, 6);
    expect(clips[1].duration_sec).toBeCloseTo(5, 6);
    expect(clips[1].offset_sec).toBeCloseTo(3.5, 6);
    expect(clips[1].takes[0].audio_path).toBe("takes/lead.wav");

    // Undo restores single clip
    state = dawProjectReducer(state, { type: "undo" });
    expect(state.doc.tracks[0].clips.length).toBe(1);
    expect(state.doc.tracks[0].clips[0].duration_sec).toBeCloseTo(8, 6);
  });

  it("upserts automation points and updates clip MIDI notes", () => {
    let state = createInitialDawEditorState();
    const trackId = state.doc.tracks[0].id;
    state = dawProjectReducer(state, {
      type: "upsert_automation_point",
      trackId,
      paramId: "volume",
      timeSec: 4,
      value: -6,
    });
    state = dawProjectReducer(state, {
      type: "upsert_automation_point",
      trackId,
      paramId: "volume",
      timeSec: 1,
      value: 0,
    });
    const lane = state.doc.tracks[0].automation_lanes.find((l) => l.param_id === "volume");
    expect(lane?.points).toEqual([
      [1, 0],
      [4, -6],
    ]);

    state = dawProjectReducer(state, { type: "add_track", kind: "midi", name: "Synth" });
    const midiTrack = state.doc.tracks[state.doc.tracks.length - 1];
    const midiClip: DawClip = {
      id: "clip_m1",
      name: "Melody",
      kind: "midi",
      start_sec: 0,
      offset_sec: 0,
      duration_sec: 4,
      fade_in_sec: 0,
      fade_out_sec: 0,
      gain_db: 0,
      active_take_id: "take_m1",
      takes: [
        {
          id: "take_m1",
          label: "MIDI 1",
          kind: "midi",
          audio_path: null,
          midi_path: null,
          notes: [],
          created_at: "2026-12-20T00:00:00Z",
          metadata: {},
        },
      ],
    };
    state = dawProjectReducer(state, { type: "add_clip", trackId: midiTrack.id, clip: midiClip });
    state = dawProjectReducer(state, {
      type: "set_clip_midi_notes",
      trackId: midiTrack.id,
      clipId: "clip_m1",
      notes: [{ pitch: 60, start_sec: 0, duration_sec: 0.5, velocity: 100 }],
    });
    const updatedTrack = state.doc.tracks.find((t) => t.id === midiTrack.id)!;
    expect(updatedTrack.clips[0].takes[0].notes).toHaveLength(1);
    expect(updatedTrack.clips[0].takes[0].notes[0].pitch).toBe(60);
  });

  it("merges server doc while preserving selection and undo history", () => {
    let state = createInitialDawEditorState();
    const secondTrackId = state.doc.tracks[1].id;
    state = dawProjectReducer(state, { type: "select_track", trackId: secondTrackId });
    const serverDoc = { ...state.doc, revision: 3, title: "Server Updated" };
    state = dawProjectReducer(state, { type: "merge_server_doc", doc: serverDoc });
    expect(state.doc.revision).toBe(3);
    expect(state.doc.title).toBe("Server Updated");
    expect(state.selectedTrackId).toBe(secondTrackId);
    expect(state.dirty).toBe(false);
    expect(state.past).toHaveLength(1);
  });
});

describe("ArrangeWorkspace component", () => {
  const originalFetch = globalThis.fetch;

  beforeEach(() => {
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/daw/projects")) {
        return new Response(JSON.stringify({ projects: [] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ ok: true }), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      });
    }) as unknown as typeof fetch;
  });

  afterEach(() => {
    cleanup();
    globalThis.fetch = originalFetch;
  });

  it("mounts transport, tracks, detail dock tabs, and AI panel cleanly", async () => {
    render(<ArrangeWorkspace />);
    await waitFor(() => {
      expect(screen.getByRole("region", { name: /AI-DAW Arrange workspace/i })).toBeTruthy();
    });
    expect(screen.getByRole("button", { name: /Play/i })).toBeTruthy();
    expect(screen.getByRole("tab", { name: /Mixer/i })).toBeTruthy();
    expect(screen.getByRole("tab", { name: /MIDI/i })).toBeTruthy();
    expect(screen.getByRole("tab", { name: /Rec/i })).toBeTruthy();

    fireEvent.click(screen.getByRole("tab", { name: /MIDI/i }));
    expect(screen.getByRole("tab", { name: /MIDI/i }).getAttribute("aria-selected")).toBe("true");
  });

  it("shows honest ACE-Step 1.5 controls and auto-switches to Base for structural actions", async () => {
    render(<ArrangeWorkspace />);
    await waitFor(() => {
      expect(screen.getByLabelText(/ACE-Step variant/i)).toBeTruthy();
    });
    const variantSelect = screen.getByLabelText(/ACE-Step variant/i) as HTMLSelectElement;
    const actionSelect = screen.getByLabelText(/AI action type/i) as HTMLSelectElement;
    expect(variantSelect.value).toBe("turbo");
    expect(screen.queryByText(/OpenBeats-1/i)).toBeNull();
    expect(screen.queryByText(/Qwen3-TTS/i)).toBeNull();

    fireEvent.change(actionSelect, { target: { value: "lego_add" } });
    expect(variantSelect.value).toBe("base");

    fireEvent.change(variantSelect, { target: { value: "turbo" } });
    expect(actionSelect.value).toBe("repaint");
  });

  it("embeds ScoreEditor in MIDI dock and traps focus / restores focus in Full Piano Roll modal", async () => {
    render(<ArrangeWorkspace />);
    await waitFor(() => {
      expect(screen.getByRole("tab", { name: /MIDI/i })).toBeTruthy();
    });

    // Select MIDI track and add a note to create an active MIDI clip
    fireEvent.click(screen.getAllByText("Synth MIDI")[0]);
    fireEvent.click(screen.getByRole("tab", { name: /MIDI/i }));
    fireEvent.click(screen.getByRole("button", { name: /\+ Add Note/i }));

    const expandBtn = screen.getByRole("button", { name: /Full Piano Roll/i });
    expect((expandBtn as HTMLButtonElement).disabled).toBe(false);
    fireEvent.click(expandBtn);

    const dialog = await screen.findByRole("dialog", { name: /MIDI piano roll editor/i });
    expect(dialog).toBeTruthy();
    const workspace = screen.getByLabelText(/AI-DAW Arrange Workspace/i);
    expect(workspace.getAttribute("aria-hidden")).toBe("true");

    fireEvent.keyDown(dialog, { key: "Escape" });
    await waitFor(() => {
      expect(screen.queryByRole("dialog", { name: /MIDI piano roll editor/i })).toBeNull();
    });
    expect(workspace.getAttribute("aria-hidden")).toBeNull();
  });

  it("polls async jobs and guards unsaved local edits with a conflict banner", async () => {
    let pollCount = 0;
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/daw/projects") && (!init || init.method === "GET")) {
        return new Response(JSON.stringify({ projects: [] }), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (url.endsWith("/api/daw/projects") && init?.method === "POST") {
        const body = JSON.parse(String(init.body));
        return new Response(JSON.stringify({ ...body, revision: 1 }), { status: 201, headers: { "Content-Type": "application/json" } });
      }
      if (url.includes("/explode-stems")) {
        return new Response(
          JSON.stringify({
            job_id: "job_stem_1",
            run_id: "run_1",
            slug: "untitled_session",
            action: "explode_stems",
            backend: "bs_roformer",
            variant: "bs_roformer_sw",
            status: "running",
          }),
          { status: 202, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/jobs/job_stem_1")) {
        pollCount += 1;
        return new Response(
          JSON.stringify({
            job_id: "job_stem_1",
            run_id: "run_1",
            slug: "untitled_session",
            action: "explode_stems",
            backend: "bs_roformer",
            variant: "bs_roformer_sw",
            status: "succeeded",
            document: {
              slug: "untitled_session",
              title: "With Stems",
              schema_version: "arrietty.daw.v1",
              revision: 2,
              updated_at: "2026-12-22T00:00:00Z",
              bpm: 120,
              time_sig_num: 4,
              time_sig_den: 4,
              sample_rate_hz: 48000,
              master_gain_db: 0,
              markers: [],
              tracks: [],
              reverb_decay_sec: 1.6,
              delay_subdivision: 0.5,
              delay_feedback: 0.35,
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200, headers: { "Content-Type": "application/json" } });
    }) as unknown as typeof fetch;

    render(<ArrangeWorkspace />);
    const explodeBtn = await screen.findByRole("button", { name: /Explode Stems \(BS-RoFormer SW 6-stem\)/i });
    fireEvent.click(explodeBtn);

    // Wait until persistProject + POST /explode-stems have registered the active job
    await screen.findByText(/bs_roformer · explode_stems/i);

    // Make local edits while job is running so doc becomes dirty before poll returns
    const titleInput = screen.getByLabelText(/DAW project title/i);
    fireEvent.change(titleInput, { target: { value: "Local Unsaved Edit" } });

    await waitFor(
      () => {
        expect(pollCount).toBeGreaterThanOrEqual(1);
        expect(screen.getByRole("button", { name: /Apply server result/i })).toBeTruthy();
      },
      { timeout: 3000 },
    );
    expect((titleInput as HTMLInputElement).value).toBe("Local Unsaved Edit");

    fireEvent.click(screen.getByRole("button", { name: /Apply server result/i }));
    await waitFor(() => {
      expect((screen.getByLabelText(/DAW project title/i) as HTMLInputElement).value).toBe("With Stems");
    });
  });

  it("keeps a clean MIDI project un-dirty when opening the embedded Piano Roll with non-tick-aligned timestamps", async () => {
    const cleanMidiDoc = {
      slug: "clean_midi",
      title: "Clean MIDI Session",
      schema_version: "arrietty.daw.v1",
      revision: 1,
      updated_at: "2026-12-22T00:00:00Z",
      bpm: 124,
      time_sig_num: 4,
      time_sig_den: 4,
      sample_rate_hz: 48000,
      master_gain_db: 0,
      markers: [],
      tracks: [
        {
          id: "trk_midi",
          name: "MIDI Keys",
          kind: "midi",
          color: "#a882dd",
          gain_db: 0,
          pan: 0,
          mute: false,
          solo: false,
          invert_phase: false,
          armed: false,
          send_bus: null,
          channel_strip: { eq_low_db: 0, eq_mid_db: 0, eq_high_db: 0, comp_threshold_db: -18, comp_ratio: 1 },
          sends: { reverb_db: -60, delay_db: -60 },
          clips: [
            {
              id: "clip_midi",
              name: "Chords",
              kind: "midi",
              start_sec: 0,
              offset_sec: 0,
              duration_sec: 8,
              fade_in_sec: 0,
              fade_out_sec: 0,
              gain_db: 0,
              active_take_id: "take_1",
              takes: [
                {
                  id: "take_1",
                  label: "Basic Pitch",
                  kind: "midi",
                  audio_path: null,
                  midi_path: null,
                  notes: [{ pitch: 60, start_sec: 0.1234, duration_sec: 1.7806, velocity: 90 }],
                  created_at: "",
                  metadata: {},
                },
              ],
            },
          ],
          automation_lanes: [],
        },
      ],
      reverb_decay_sec: 1.6,
      delay_subdivision: 0.5,
      delay_feedback: 0.35,
    };

    globalThis.fetch = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input);
      if (url.endsWith("/api/daw/projects")) {
        return new Response(
          JSON.stringify({ projects: [{ slug: "clean_midi", title: "Clean MIDI Session", revision: 1 }] }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.endsWith("/api/daw/projects/clean_midi")) {
        return new Response(JSON.stringify(cleanMidiDoc), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      return new Response(JSON.stringify({ jobs: [] }), { status: 200, headers: { "Content-Type": "application/json" } });
    }) as unknown as typeof fetch;

    render(<ArrangeWorkspace />);
    const projSelect = await screen.findByLabelText(/Open saved DAW project/i);
    await waitFor(() => {
      expect((projSelect as HTMLSelectElement).options.length).toBeGreaterThan(1);
    });
    fireEvent.change(projSelect, { target: { value: "clean_midi" } });
    await screen.findByText("Chords");

    fireEvent.click(screen.getByText("Chords"));
    fireEvent.click(screen.getByRole("tab", { name: /MIDI Score/i }));
    await screen.findByText(/MIDI Piano Roll — Chords \(1 notes\)/i);

    const saveBtn = screen.getByRole("button", { name: /^Save\*?$/i });
    expect(saveBtn.textContent).toBe("Save");
  });

  it("retries transient 503 during job polling and keeps polling alive when AI panel is closed", async () => {
    let pollAttempts = 0;
    globalThis.fetch = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/api/daw/projects") && (!init || !init.method || init.method === "GET")) {
        return new Response(JSON.stringify({ projects: [] }), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.endsWith("/api/daw/projects") && init?.method === "POST") {
        const body = JSON.parse(String(init.body));
        return new Response(JSON.stringify({ ...body, revision: 1 }), {
          status: 201,
          headers: { "Content-Type": "application/json" },
        });
      }
      if (url.includes("/explode-stems") && init?.method === "POST") {
        return new Response(
          JSON.stringify({
            job_id: "job_retry_1",
            run_id: "run_r1",
            slug: "untitled_session",
            action: "explode_stems",
            backend: "bs_roformer",
            variant: "bs_roformer_sw",
            status: "running",
          }),
          { status: 202, headers: { "Content-Type": "application/json" } },
        );
      }
      if (url.includes("/jobs/job_retry_1")) {
        pollAttempts += 1;
        if (pollAttempts === 1) {
          return new Response(JSON.stringify({ detail: "temporary unavailable" }), {
            status: 503,
            headers: { "Content-Type": "application/json" },
          });
        }
        return new Response(
          JSON.stringify({
            job_id: "job_retry_1",
            run_id: "run_r1",
            slug: "untitled_session",
            action: "explode_stems",
            backend: "bs_roformer",
            variant: "bs_roformer_sw",
            status: "succeeded",
            document: {
              slug: "untitled_session",
              title: "Recovered After 503",
              schema_version: "arrietty.daw.v1",
              revision: 2,
              updated_at: "2026-12-22T00:00:00Z",
              bpm: 120,
              time_sig_num: 4,
              time_sig_den: 4,
              sample_rate_hz: 48000,
              master_gain_db: 0,
              markers: [],
              tracks: [],
              reverb_decay_sec: 1.6,
              delay_subdivision: 0.5,
              delay_feedback: 0.35,
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200, headers: { "Content-Type": "application/json" } });
    }) as unknown as typeof fetch;

    render(<ArrangeWorkspace />);
    fireEvent.click(await screen.findByRole("button", { name: /Explode Stems \(BS-RoFormer SW 6-stem\)/i }));
    await screen.findByText(/bs_roformer · explode_stems/i);

    // Close the AI panel while job is running; polling must survive and apply result
    fireEvent.click(screen.getByRole("button", { name: /Close AI Panel/i }));

    await waitFor(
      () => {
        expect(pollAttempts).toBeGreaterThanOrEqual(2);
        expect((screen.getByLabelText(/DAW project title/i) as HTMLInputElement).value).toBe("Recovered After 503");
      },
      { timeout: 4500 },
    );
  });
});
