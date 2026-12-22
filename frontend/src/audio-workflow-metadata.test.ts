import { describe, expect, it } from "vitest";
import fixtures from "./audio-workflow-fixtures.json";
import {
  MAX_BROWSER_INSPECT_BYTES,
  WorkflowMetadataError,
  appendMidiPathValue,
  decodeWorkflowPayload,
  findMidiDropTargets,
  inspectDroppedFile,
  portableArtifactDownloadName,
  readEmbeddedPayloadBytes,
} from "./audio-workflow-metadata";
import type { GraphCatalog, GraphSpec } from "./studio-types";

function fromBase64(b64: string): Uint8Array {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

function makeFile(name: string, bytes: Uint8Array, type = "application/octet-stream"): File {
  const copy = new Uint8Array(bytes.byteLength);
  copy.set(bytes);
  return new File([copy.buffer], name, { type });
}

const CATALOG: GraphCatalog = {
  version: 8,
  node_types: [
    {
      type: "audio_source",
      title: "Audio Source",
      category: "data",
      fields: [{ key: "path", label: "Path", kind: "path", default: "" }],
    },
    {
      type: "midi_dataset",
      title: "MIDI Dataset",
      category: "data",
      fields: [{ key: "midi_paths", label: "MIDI Paths", kind: "multiline", default: "" }],
    },
    {
      type: "midi_prompt",
      title: "MIDI Prompt",
      category: "prompt",
      fields: [{ key: "prompt_midi", label: "Prompt MIDI", kind: "path", default: "" }],
    },
  ],
  templates: [],
  saved_workflows: [],
};

describe("cross-language Python -> TypeScript audio workflow codecs", () => {
  const cases: Array<[string, keyof typeof fixtures, string, string]> = [
    ["WAV RIFF", "wav", "take.wav", "CrossLang Small"],
    ["WAV RF64", "rf64", "take_rf64.wav", "CrossLang Small"],
    ["FLAC", "flac", "take.flac", "CrossLang Small"],
    ["MP3 ID3v2.3 UTF-16", "mp3_v23", "take_v23.mp3", "CrossLang Small"],
    ["MP3 ID3v2.4 UTF-8", "mp3_v24", "take_v24.mp3", "CrossLang Small"],
    ["OGG Vorbis (uncompressed)", "ogg_small", "take.ogg", "CrossLang Small"],
    ["OGG Vorbis (compressed arrW:z1: >64 KiB)", "ogg_big", "take_big.ogg", "CrossLang Big"],
    ["OPUS (with trailing vendor bytes)", "opus", "take.opus", "CrossLang Small"],
    ["MIDI SMF 1 (running status + EOT delta)", "midi", "take.mid", "CrossLang Small"],
  ];

  for (const [label, key, fileName, expectedGraphName] of cases) {
    it(`extracts embedded workflow from ${label}`, async () => {
      const file = makeFile(fileName, fromBase64(fixtures[key]));
      const result = await inspectDroppedFile(file, CATALOG);
      expect(result.kind).toBe("workflow");
      if (result.kind !== "workflow") return;
      expect(result.source).toBe("audio");
      expect(result.graph.version).toBe(8);
      expect(result.graph.name).toBe(expectedGraphName);
      if (expectedGraphName === "CrossLang Small") {
        expect(result.backend).toBe("acestep");
        expect(result.effectiveSeed).toBe(42);
        expect(result.embedMode).toBe("portable");
        expect(result.unknownNodeTypes).toEqual(["custom_unknown_node"]);
      } else {
        expect(result.backend).toBe("yue2");
        expect(result.effectiveSeed).toBe(7);
        expect(result.embedMode).toBe("full");
        expect(result.unknownNodeTypes).toEqual([]);
      }
    });
  }

  it("classifies plain media files and computes Arrange eligibility accurately", async () => {
    const wav = await inspectDroppedFile(makeFile("plain.wav", fromBase64(fixtures.plain_wav)), CATALOG);
    expect(wav.kind).toBe("plain_media");
    if (wav.kind === "plain_media") {
      expect(wav.mediaKind).toBe("audio");
      expect(wav.arrangeSupported).toBe(true);
    }

    const mp3 = await inspectDroppedFile(makeFile("plain.mp3", fromBase64(fixtures.plain_mp3)), CATALOG);
    expect(mp3.kind).toBe("plain_media");
    if (mp3.kind === "plain_media") {
      expect(mp3.mediaKind).toBe("audio");
      expect(mp3.arrangeSupported).toBe(false);
    }

    const midi = await inspectDroppedFile(makeFile("plain.mid", fromBase64(fixtures.plain_midi)), CATALOG);
    expect(midi.kind).toBe("plain_media");
    if (midi.kind === "plain_media") {
      expect(midi.mediaKind).toBe("midi");
      expect(midi.arrangeSupported).toBe(true);
    }
  });
});

describe("security, bounds, and file-type strictness", () => {
  it("rejects zip-bomb compressed payloads exceeding 2 MiB", async () => {
    await expect(decodeWorkflowPayload(fixtures.bomb_payload)).rejects.toThrow(WorkflowMetadataError);
  });

  it("rejects corrupt base64 and trailing compressed garbage", async () => {
    await expect(decodeWorkflowPayload("arrW:z1:not-valid-base64!")).rejects.toThrow(WorkflowMetadataError);
    await expect(decodeWorkflowPayload(fixtures.trailing_payload)).rejects.toThrow(WorkflowMetadataError);
  });

  it("accepts .workflow.json and rejects arbitrary .json files", async () => {
    const graph: GraphSpec = { version: 8, name: "JSON Drop", nodes: [], edges: [] };
    const wfFile = makeFile("demo.workflow.json", new TextEncoder().encode(JSON.stringify(graph)));
    const ok = await inspectDroppedFile(wfFile, CATALOG);
    expect(ok.kind).toBe("workflow");
    if (ok.kind === "workflow") {
      expect(ok.source).toBe("json");
      expect(ok.graph.name).toBe("JSON Drop");
    }

    const plainJson = makeFile("package.json", new TextEncoder().encode('{"name":"x"}'));
    const rejected = await inspectDroppedFile(plainJson, CATALOG);
    expect(rejected.kind).toBe("unsupported");
  });

  it("rejects oversized files (> 256 MiB) before reading", async () => {
    const fakeHuge = {
      name: "huge.wav",
      size: MAX_BROWSER_INSPECT_BYTES + 1,
      arrayBuffer: () => {
        throw new Error("Should not read oversized file");
      },
    } as unknown as File;
    const res = await inspectDroppedFile(fakeHuge, CATALOG);
    expect(res.kind).toBe("error");
    if (res.kind === "error") expect(res.message).toMatch(/256 MiB/);
  });

  it("rejects duplicate WAV arrW chunks", () => {
    const base = fromBase64(fixtures.wav);
    // Append a second arrW chunk by splicing before end and updating RIFF size
    const extraChunk = new Uint8Array([0x61, 0x72, 0x72, 0x57, 2, 0, 0, 0, 0x7b, 0x7d]);
    const merged = new Uint8Array(base.length + extraChunk.length);
    merged.set(base, 0);
    merged.set(extraChunk, base.length);
    const dv = new DataView(merged.buffer);
    dv.setUint32(4, merged.length - 8, true);
    expect(() => readEmbeddedPayloadBytes(merged, ".wav")).toThrow(/Duplicate/);
  });
});

describe("MIDI drop targets & portable download names", () => {
  it("detects canvas MIDI targets and appends multiline midi_paths safely", () => {
    const graph: GraphSpec = {
      version: 8,
      name: "MIDI Graph",
      nodes: [
        { id: "n1", type: "midi_dataset", params: { midi_paths: "studio_uploads/a.mid" }, position: { x: 0, y: 0 } },
        { id: "n2", type: "midi_prompt", params: { prompt_midi: "old.mid" }, position: { x: 200, y: 0 } },
        { id: "n3", type: "audio_source", params: { path: "a.wav" }, position: { x: 400, y: 0 } },
      ],
      edges: [],
    };
    const targets = findMidiDropTargets(graph, CATALOG);
    expect(targets.map((t) => `${t.node.id}:${t.field.key}:${t.isMultiline}`)).toEqual([
      "n1:midi_paths:true",
      "n2:prompt_midi:false",
    ]);
    expect(appendMidiPathValue("studio_uploads/a.mid", "studio_uploads/b.mid", true)).toBe(
      "studio_uploads/a.mid\nstudio_uploads/b.mid",
    );
    expect(appendMidiPathValue("old.mid", "studio_uploads/b.mid", false)).toBe("studio_uploads/b.mid");
    expect(portableArtifactDownloadName("samples/take_01.wav")).toBe("take_01.portable.wav");
  });

  it("rejects Ogg with corrupt CRC on audio page after header packets and MIDI with trailing bytes after EOT", () => {
    const ogg = new Uint8Array(fromBase64(fixtures.ogg_small));
    // Flip a byte in the last Ogg page (audio page after the two header packets)
    ogg[ogg.length - 1] ^= 0xff;
    expect(() => readEmbeddedPayloadBytes(ogg, ".ogg")).toThrow(WorkflowMetadataError);

    const midi = fromBase64(fixtures.midi);
    const trkLen = new DataView(midi.buffer, midi.byteOffset, midi.byteLength).getUint32(18, false);
    const badMidi = new Uint8Array(midi.length + 4);
    badMidi.set(midi);
    new DataView(badMidi.buffer).setUint32(18, trkLen + 4, false);
    badMidi.set([0x00, 0xff, 0x01, 0x00], midi.length);
    expect(() => readEmbeddedPayloadBytes(badMidi, ".mid")).toThrow(WorkflowMetadataError);
  });
});
