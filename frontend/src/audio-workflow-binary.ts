import {
  ARRANGE_IMPORTABLE_EXTENSIONS,
  COMPRESSED_PREFIX,
  MAX_BROWSER_INSPECT_BYTES,
  MAX_EMBEDDED_WORKFLOW_BYTES,
  SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS,
  WORKFLOW_TAG_KEY,
  WorkflowMetadataError,
  asciiAt,
  concatChunks,
  decodeUtf8Strict,
  readFlacPayload,
  readOggPayload,
  readWavPayload,
  utf8Encoder,
} from "./audio-workflow-binary-containers";

export {
  ARRANGE_IMPORTABLE_EXTENSIONS,
  COMPRESSED_PREFIX,
  MAX_BROWSER_INSPECT_BYTES,
  MAX_EMBEDDED_WORKFLOW_BYTES,
  SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS,
  WORKFLOW_TAG_KEY,
  WorkflowMetadataError,
};

const latin1Decoder = new TextDecoder("iso-8859-1");
const utf16leDecoder = new TextDecoder("utf-16le", { fatal: true });
const utf16beDecoder = new TextDecoder("utf-16be", { fatal: true });
const BASE64_RE = /^[A-Za-z0-9+/]+={0,2}$/;

function decodeSynchsafe(data: Uint8Array, off: number): number {
  const b0 = data[off], b1 = data[off + 1], b2 = data[off + 2], b3 = data[off + 3];
  if ((b0 | b1 | b2 | b3) & 0x80) throw new WorkflowMetadataError("Invalid ID3v2 synchsafe integer.");
  return (b0 << 21) | (b1 << 14) | (b2 << 7) | b3;
}

function deunsync(raw: Uint8Array): Uint8Array {
  const out: number[] = [];
  for (let i = 0; i < raw.length; i++) {
    out.push(raw[i]);
    if (raw[i] === 0xff && i + 1 < raw.length && raw[i + 1] === 0x00) i++;
  }
  return new Uint8Array(out);
}

function decodeUtf16Part(raw: Uint8Array, enc: number): string {
  if (raw.length === 0) return "";
  try {
    if (enc === 2) return utf16beDecoder.decode(raw);
    if (raw.length >= 2 && raw[0] === 0xff && raw[1] === 0xfe) return utf16leDecoder.decode(raw.subarray(2));
    if (raw.length >= 2 && raw[0] === 0xfe && raw[1] === 0xff) return utf16beDecoder.decode(raw.subarray(2));
    return utf16leDecoder.decode(raw);
  } catch {
    throw new WorkflowMetadataError("Invalid UTF-16 in ID3v2 TXXX frame.");
  }
}

function parseTxxxFrame(body: Uint8Array): [string, string] {
  if (body.length === 0) throw new WorkflowMetadataError("Empty ID3v2 TXXX frame.");
  const enc = body[0];
  const rest = body.subarray(1);
  if (enc === 0 || enc === 3) {
    const sep = rest.indexOf(0x00);
    if (sep < 0) throw new WorkflowMetadataError("Unterminated ID3v2 TXXX description.");
    const descB = rest.subarray(0, sep);
    let valB = rest.subarray(sep + 1);
    if (valB.length > 0 && valB[valB.length - 1] === 0x00) valB = valB.subarray(0, valB.length - 1);
    return enc === 0
      ? [latin1Decoder.decode(descB), latin1Decoder.decode(valB)]
      : [decodeUtf8Strict(descB, "ID3v2 TXXX"), decodeUtf8Strict(valB, "ID3v2 TXXX")];
  }
  if (enc === 1 || enc === 2) {
    let sep = -1;
    for (let i = 0; i + 1 < rest.length; i += 2) {
      if (rest[i] === 0x00 && rest[i + 1] === 0x00) {
        sep = i;
        break;
      }
    }
    if (sep < 0) throw new WorkflowMetadataError("Unterminated UTF-16 ID3v2 TXXX description.");
    const descB = rest.subarray(0, sep);
    let valB = rest.subarray(sep + 2);
    if (valB.length >= 2 && valB[valB.length - 2] === 0x00 && valB[valB.length - 1] === 0x00) {
      valB = valB.subarray(0, valB.length - 2);
    }
    return [decodeUtf16Part(descB, enc), decodeUtf16Part(valB, enc)];
  }
  throw new WorkflowMetadataError(`Unsupported ID3v2 TXXX text encoding: ${enc}`);
}

function readMp3Payload(data: Uint8Array): string | null {
  if (data.length < 10 || asciiAt(data, 0, 3) !== "ID3") {
    if (data.length >= 4 && data[0] === 0xff && (data[1] & 0xe0) === 0xe0) return null;
    throw new WorkflowMetadataError("Not a valid MP3/ID3v2 container.");
  }
  const ver = data[3];
  const flags = data[5];
  if (ver !== 3 && ver !== 4) throw new WorkflowMetadataError(`Unsupported ID3v2.${ver} version.`);
  const tagSize = decodeSynchsafe(data, 6);
  const footer = ver === 4 && (flags & 0x10) ? 10 : 0;
  if (10 + tagSize + footer > data.length) throw new WorkflowMetadataError("Truncated ID3v2 tag.");
  const rawBody = data.subarray(10, 10 + tagSize);
  const body = ver === 3 && (flags & 0x80) ? deunsync(rawBody) : rawBody;
  const dv = new DataView(body.buffer, body.byteOffset, body.byteLength);
  let pos = 0;
  if (flags & 0x40) {
    if (pos + 4 > body.length) throw new WorkflowMetadataError("Truncated ID3v2 extended header.");
    const extSize = ver === 4 ? decodeSynchsafe(body, pos) : dv.getUint32(pos, false);
    if (ver === 4 && extSize < 6) throw new WorkflowMetadataError("Invalid ID3v2.4 extended header.");
    pos += ver === 4 ? extSize : 4 + extSize;
    if (pos > body.length) throw new WorkflowMetadataError("ID3v2 extended header exceeds tag bounds.");
  }
  const found: string[] = [];
  while (pos < body.length) {
    if (body[pos] === 0x00) break;
    if (pos + 10 > body.length) throw new WorkflowMetadataError("Truncated ID3v2 frame header.");
    const fid = asciiAt(body, pos, pos + 4);
    if (!/^[A-Z0-9]{4}$/.test(fid)) throw new WorkflowMetadataError(`Invalid ID3v2 frame ID: ${fid}`);
    const fsize = ver === 4 ? decodeSynchsafe(body, pos + 4) : dv.getUint32(pos + 4, false);
    const fflags = dv.getUint16(pos + 8, false);
    const fend = pos + 10 + fsize;
    if (fend > body.length) throw new WorkflowMetadataError(`Truncated ID3v2 frame ${fid}.`);
    const fbody = body.subarray(pos + 10, fend);
    pos = fend;
    if (fid !== "TXXX") continue;
    let work = fbody;
    if (ver === 3) {
      if (fflags & 0x00c0) throw new WorkflowMetadataError("Compressed/encrypted ID3v2.3 TXXX is unsupported.");
    } else {
      if (fflags & 0x000c) throw new WorkflowMetadataError("Compressed/encrypted ID3v2.4 TXXX is unsupported.");
      if ((fflags & 0x0002) || (flags & 0x80)) work = deunsync(work);
      if (fflags & 0x0001) {
        if (work.length < 4) throw new WorkflowMetadataError("Truncated ID3v2.4 data length indicator.");
        decodeSynchsafe(work, 0);
        work = work.subarray(4);
      }
    }
    const [desc, val] = parseTxxxFrame(work);
    if (desc.toUpperCase() === WORKFLOW_TAG_KEY) {
      if (utf8Encoder.encode(val).length > MAX_EMBEDDED_WORKFLOW_BYTES) {
        throw new WorkflowMetadataError("Embedded MP3 workflow payload exceeds 2 MiB.");
      }
      found.push(val);
    }
  }
  if (found.length > 1) throw new WorkflowMetadataError("Duplicate embedded workflow metadata in MP3.");
  return found[0] ?? null;
}

function readMidiVlq(data: Uint8Array, pos: number, end: number): [number, number] {
  let value = 0;
  for (let i = 0; i < 4; i++) {
    if (pos >= end) throw new WorkflowMetadataError("Truncated MIDI VLQ.");
    const b = data[pos++];
    value = (value << 7) | (b & 0x7f);
    if ((b & 0x80) === 0) return [value, pos];
  }
  throw new WorkflowMetadataError("MIDI VLQ exceeds 4 bytes.");
}

function readMidiPayload(data: Uint8Array): string | null {
  if (data.length < 14 || asciiAt(data, 0, 4) !== "MThd") {
    throw new WorkflowMetadataError("Not a valid MIDI SMF container.");
  }
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
  const hdrLen = dv.getUint32(4, false);
  if (hdrLen < 6 || 8 + hdrLen > data.length) throw new WorkflowMetadataError("Truncated MIDI header.");
  const fmt = dv.getUint16(8, false);
  const ntrks = dv.getUint16(10, false);
  if ((fmt !== 0 && fmt !== 1) || ntrks < 1) throw new WorkflowMetadataError(`Unsupported MIDI format ${fmt}.`);
  const trkStart = 8 + hdrLen;
  if (trkStart + 8 > data.length || asciiAt(data, trkStart, trkStart + 4) !== "MTrk") {
    throw new WorkflowMetadataError("Missing MIDI Track 0.");
  }
  const trkLen = dv.getUint32(trkStart + 4, false);
  const trkEnd = trkStart + 8 + trkLen;
  if (trkEnd > data.length) throw new WorkflowMetadataError("Truncated MIDI Track 0.");
  let pos = trkStart + 8;
  let runningStatus = 0;
  let sawEot = false;
  const prefix = `${WORKFLOW_TAG_KEY}:`;
  const found: string[] = [];
  while (pos < trkEnd) {
    [, pos] = readMidiVlq(data, pos, trkEnd);
    if (pos >= trkEnd) throw new WorkflowMetadataError("Truncated MIDI event.");
    const first = data[pos];
    if (first === 0xff) {
      runningStatus = 0;
      if (pos + 2 > trkEnd) throw new WorkflowMetadataError("Truncated MIDI meta event.");
      const mtype = data[pos + 1];
      let mlen = 0;
      [mlen, pos] = readMidiVlq(data, pos + 2, trkEnd);
      if (pos + mlen > trkEnd) throw new WorkflowMetadataError("Truncated MIDI meta payload.");
      const payload = data.subarray(pos, pos + mlen);
      pos += mlen;
      if (mtype === 0x2f) {
        if (mlen !== 0 || pos !== trkEnd) throw new WorkflowMetadataError("Malformed MIDI End-of-Track event.");
        sawEot = true;
        break;
      }
      if (mtype === 0x01 && payload.length >= prefix.length && asciiAt(payload, 0, prefix.length) === prefix) {
        const suffix = payload.subarray(prefix.length);
        if (suffix.length > MAX_EMBEDDED_WORKFLOW_BYTES) throw new WorkflowMetadataError("Embedded MIDI payload exceeds 2 MiB.");
        found.push(decodeUtf8Strict(suffix, "MIDI workflow meta event"));
      }
    } else if (first === 0xf0 || first === 0xf7) {
      runningStatus = 0;
      let slen = 0;
      [slen, pos] = readMidiVlq(data, pos + 1, trkEnd);
      if (pos + slen > trkEnd) throw new WorkflowMetadataError("Truncated MIDI SysEx event.");
      pos += slen;
    } else {
      let status = first;
      if (first >= 0x80) {
        if (first >= 0xf0) throw new WorkflowMetadataError(`Unsupported MIDI status byte 0x${first.toString(16)}.`);
        runningStatus = first;
        pos += 1;
      } else {
        if (runningStatus === 0) throw new WorkflowMetadataError("MIDI running status without prior status.");
        status = runningStatus;
      }
      const hi = status & 0xf0;
      const dataLen = hi === 0xc0 || hi === 0xd0 ? 1 : 2;
      if (pos + dataLen > trkEnd) throw new WorkflowMetadataError("Truncated MIDI channel event.");
      pos += dataLen;
    }
  }
  if (!sawEot) throw new WorkflowMetadataError("MIDI Track 0 missing End-of-Track event.");
  if (found.length > 1) throw new WorkflowMetadataError("Duplicate embedded workflow metadata in MIDI.");
  return found[0] ?? null;
}

export function readEmbeddedPayloadBytes(data: Uint8Array, suffix: string): string | null {
  const ext = suffix.toLowerCase();
  if (ext === ".wav") return readWavPayload(data);
  if (ext === ".flac") return readFlacPayload(data);
  if (ext === ".mp3") return readMp3Payload(data);
  if (ext === ".ogg" || ext === ".opus") return readOggPayload(data);
  if (ext === ".mid" || ext === ".midi") return readMidiPayload(data);
  throw new WorkflowMetadataError(`Unsupported workflow media extension: ${suffix}`);
}

export async function decodeWorkflowPayload(payload: string): Promise<Uint8Array> {
  const encodedBytes = utf8Encoder.encode(payload);
  if (encodedBytes.length > MAX_EMBEDDED_WORKFLOW_BYTES) {
    throw new WorkflowMetadataError("Embedded workflow payload exceeds 2 MiB limit.");
  }
  if (!payload.startsWith(COMPRESSED_PREFIX)) return encodedBytes;
  const b64 = payload.slice(COMPRESSED_PREFIX.length);
  if (!b64.length || b64.length % 4 !== 0 || !BASE64_RE.test(b64)) {
    throw new WorkflowMetadataError("Invalid base64 in compressed workflow payload.");
  }
  let compressed: Uint8Array;
  try {
    const bin = atob(b64);
    compressed = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) compressed[i] = bin.charCodeAt(i);
  } catch {
    throw new WorkflowMetadataError("Failed to decode base64 workflow payload.");
  }
  if (typeof DecompressionStream === "undefined") {
    throw new WorkflowMetadataError("Browser DecompressionStream API is unavailable.");
  }
  const ds = new DecompressionStream("deflate");
  const writer = ds.writable.getWriter();
  const reader = ds.readable.getReader();
  let writeErr: unknown = null;
  const writePromise = writer
    .write(compressed as BufferSource)
    .then(() => writer.close())
    .catch((err: unknown) => {
      writeErr = err;
    });
  const chunks: Uint8Array[] = [];
  let total = 0;
  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      if (value) {
        total += value.byteLength;
        if (total > MAX_EMBEDDED_WORKFLOW_BYTES) {
          await reader.cancel();
          await writePromise;
          throw new WorkflowMetadataError("Decompressed workflow payload exceeds 2 MiB limit.");
        }
        chunks.push(value);
      }
    }
    await writePromise;
    if (writeErr) throw writeErr;
  } catch (err) {
    if (err instanceof WorkflowMetadataError) throw err;
    throw new WorkflowMetadataError("Corrupt or truncated compressed workflow payload.");
  }
  return concatChunks(chunks);
}
