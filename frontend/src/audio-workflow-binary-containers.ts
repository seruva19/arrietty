export const WORKFLOW_TAG_KEY = "ARRIETTY_WORKFLOW";
export const COMPRESSED_PREFIX = "arrW:z1:";
export const MAX_EMBEDDED_WORKFLOW_BYTES = 2 * 1024 * 1024;
export const MAX_BROWSER_INSPECT_BYTES = 256 * 1024 * 1024;
export const SUPPORTED_WORKFLOW_MEDIA_EXTENSIONS = new Set([
  ".wav",
  ".flac",
  ".mp3",
  ".ogg",
  ".opus",
  ".mid",
  ".midi",
]);
export const ARRANGE_IMPORTABLE_EXTENSIONS = new Set([".wav", ".flac", ".mid", ".midi"]);

export class WorkflowMetadataError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "WorkflowMetadataError";
  }
}

export const utf8Decoder = new TextDecoder("utf-8", { fatal: true });
export const utf8Encoder = new TextEncoder();

export function decodeUtf8Strict(bytes: Uint8Array, label: string): string {
  try {
    return utf8Decoder.decode(bytes);
  } catch {
    throw new WorkflowMetadataError(`Invalid UTF-8 in ${label}.`);
  }
}

export function asciiAt(data: Uint8Array, start: number, end: number): string {
  let out = "";
  for (let i = start; i < end; i++) out += String.fromCharCode(data[i]);
  return out;
}

export function concatChunks(chunks: Uint8Array[]): Uint8Array {
  let len = 0;
  for (const c of chunks) len += c.length;
  const out = new Uint8Array(len);
  let off = 0;
  for (const c of chunks) {
    out.set(c, off);
    off += c.length;
  }
  return out;
}

function parseVorbisComment(block: Uint8Array): { payload: string | null; endOffset: number } {
  if (block.length < 4) throw new WorkflowMetadataError("Truncated VorbisComment vendor length.");
  const dv = new DataView(block.buffer, block.byteOffset, block.byteLength);
  const vendorLen = dv.getUint32(0, true);
  if (4 + vendorLen + 4 > block.length) throw new WorkflowMetadataError("Truncated VorbisComment header.");
  const count = dv.getUint32(4 + vendorLen, true);
  let pos = 8 + vendorLen;
  const found: string[] = [];
  for (let i = 0; i < count; i++) {
    if (pos + 4 > block.length) throw new WorkflowMetadataError("Truncated VorbisComment entry length.");
    const entryLen = dv.getUint32(pos, true);
    const end = pos + 4 + entryLen;
    if (end > block.length) throw new WorkflowMetadataError("Truncated VorbisComment entry payload.");
    const entry = block.subarray(pos + 4, end);
    pos = end;
    const eq = entry.indexOf(0x3d);
    if (eq <= 0 || asciiAt(entry, 0, eq).toUpperCase() !== WORKFLOW_TAG_KEY) continue;
    const valueBytes = entry.subarray(eq + 1);
    if (valueBytes.length > MAX_EMBEDDED_WORKFLOW_BYTES) {
      throw new WorkflowMetadataError("Embedded workflow payload exceeds maximum allowed size.");
    }
    found.push(decodeUtf8Strict(valueBytes, "VorbisComment workflow tag"));
  }
  if (found.length > 1) throw new WorkflowMetadataError("Duplicate embedded workflow metadata.");
  return { payload: found[0] ?? null, endOffset: pos };
}

export function readWavPayload(data: Uint8Array): string | null {
  if (data.length < 12 || asciiAt(data, 8, 12) !== "WAVE") {
    throw new WorkflowMetadataError("Not a valid WAV RIFF/RF64 container.");
  }
  const magic = asciiAt(data, 0, 4);
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
  let end = 0;
  let ds64DataSize: number | null = null;
  const ds64Table = new Map<string, number>();

  if (magic === "RIFF") {
    const riffSize = dv.getUint32(4, true);
    if (riffSize < 4 || 8 + riffSize > data.length) {
      throw new WorkflowMetadataError("Truncated or malformed WAV RIFF container.");
    }
    end = 8 + riffSize;
  } else if (magic === "RF64") {
    if (dv.getUint32(4, true) !== 0xffffffff || data.length < 20 || asciiAt(data, 12, 16) !== "ds64") {
      throw new WorkflowMetadataError("Malformed RF64 WAV container (missing ds64).");
    }
    const ds64Len = dv.getUint32(16, true);
    if (ds64Len < 28 || 20 + ds64Len > data.length) {
      throw new WorkflowMetadataError("Truncated RF64 ds64 chunk.");
    }
    const riffSize64 = dv.getBigUint64(20, true);
    const dataSize64 = dv.getBigUint64(28, true);
    const tableLen = dv.getUint32(44, true);
    const maxSafe = BigInt(Number.MAX_SAFE_INTEGER);
    if (riffSize64 < 36n || riffSize64 > maxSafe || dataSize64 > maxSafe || 8n + riffSize64 > BigInt(data.length)) {
      throw new WorkflowMetadataError("Invalid RF64 ds64 size.");
    }
    if (28 + tableLen * 12 > ds64Len) throw new WorkflowMetadataError("Truncated RF64 ds64 size table.");
    end = 8 + Number(riffSize64);
    ds64DataSize = Number(dataSize64);
    for (let i = 0; i < tableLen; i++) {
      const off = 48 + i * 12;
      const entrySize = dv.getBigUint64(off + 4, true);
      if (entrySize > maxSafe) throw new WorkflowMetadataError("RF64 ds64 entry exceeds safe integer range.");
      ds64Table.set(asciiAt(data, off, off + 4), Number(entrySize));
    }
  } else {
    throw new WorkflowMetadataError("Not a valid WAV RIFF/RF64 container.");
  }

  let pos = 12;
  const found: string[] = [];
  while (pos < end) {
    if (pos + 8 > end) throw new WorkflowMetadataError("Truncated WAV subchunk header.");
    const cid = asciiAt(data, pos, pos + 4);
    const rawSz = dv.getUint32(pos + 4, true);
    let sz = rawSz;
    if (rawSz === 0xffffffff) {
      const resolved = magic === "RF64" ? (cid === "data" ? ds64DataSize : ds64Table.get(cid)) : undefined;
      if (resolved === undefined || resolved === null) {
        throw new WorkflowMetadataError(`Unresolved 64-bit size for WAV chunk ${cid}.`);
      }
      sz = resolved;
    }
    const pStart = pos + 8;
    const pEnd = pStart + sz;
    if (pEnd > end) throw new WorkflowMetadataError(`Truncated WAV subchunk ${cid}.`);
    if (cid === "arrW") {
      if (sz > MAX_EMBEDDED_WORKFLOW_BYTES) throw new WorkflowMetadataError("Embedded WAV payload exceeds 2 MiB.");
      found.push(decodeUtf8Strict(data.subarray(pStart, pEnd), "WAV arrW chunk"));
    }
    pos = pEnd + (sz % 2 === 1 ? 1 : 0);
  }
  if (found.length > 1) throw new WorkflowMetadataError("Duplicate embedded workflow metadata in WAV.");
  return found[0] ?? null;
}

export function readFlacPayload(data: Uint8Array): string | null {
  if (data.length < 42 || asciiAt(data, 0, 4) !== "fLaC") {
    throw new WorkflowMetadataError("Not a valid FLAC container.");
  }
  let pos = 4;
  let first = true;
  let seenVc = false;
  let result: string | null = null;
  while (pos < data.length) {
    if (pos + 4 > data.length) throw new WorkflowMetadataError("Truncated FLAC metadata header.");
    const hdr = data[pos];
    const isLast = (hdr & 0x80) !== 0;
    const btype = hdr & 0x7f;
    const blen = (data[pos + 1] << 16) | (data[pos + 2] << 8) | data[pos + 3];
    if (btype === 127) throw new WorkflowMetadataError("Invalid FLAC metadata block type 127.");
    if (first && (btype !== 0 || blen !== 34)) {
      throw new WorkflowMetadataError("FLAC container must begin with STREAMINFO.");
    }
    first = false;
    const bend = pos + 4 + blen;
    if (bend > data.length) throw new WorkflowMetadataError("Truncated FLAC metadata block.");
    if (btype === 4) {
      if (seenVc) throw new WorkflowMetadataError("Duplicate FLAC VORBIS_COMMENT block.");
      seenVc = true;
      result = parseVorbisComment(data.subarray(pos + 4, bend)).payload;
    }
    pos = bend;
    if (isLast) return result;
  }
  throw new WorkflowMetadataError("FLAC metadata missing is-last flag.");
}

const OGG_CRC_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let r = i << 24;
    for (let j = 0; j < 8; j++) r = r & 0x80000000 ? ((r << 1) ^ 0x04c11db7) >>> 0 : (r << 1) >>> 0;
    t[i] = r >>> 0;
  }
  return t;
})();

function oggPageCrc(page: Uint8Array): number {
  let crc = 0;
  for (let i = 0; i < page.length; i++) {
    const b = i >= 22 && i < 26 ? 0 : page[i];
    crc = ((crc << 8) ^ OGG_CRC_TABLE[((crc >>> 24) ^ b) & 0xff]) >>> 0;
  }
  return crc >>> 0;
}

export function readOggPayload(data: Uint8Array): string | null {
  const dv = new DataView(data.buffer, data.byteOffset, data.byteLength);
  let pos = 0;
  let primarySerial: number | null = null;
  const packets: Uint8Array[] = [];
  let current: Uint8Array[] = [];
  while (pos < data.length) {
    if (pos + 27 > data.length || asciiAt(data, pos, pos + 4) !== "OggS") {
      throw new WorkflowMetadataError("Not a valid Ogg container.");
    }
    if (data[pos + 4] !== 0) throw new WorkflowMetadataError("Unsupported Ogg version.");
    const headerType = data[pos + 5];
    const serial = dv.getUint32(pos + 14, true);
    const expectedCrc = dv.getUint32(pos + 22, true);
    const segCount = data[pos + 26];
    const hdrEnd = pos + 27 + segCount;
    if (hdrEnd > data.length) throw new WorkflowMetadataError("Truncated Ogg segment table.");
    let bodyLen = 0;
    for (let i = 0; i < segCount; i++) bodyLen += data[pos + 27 + i];
    const pageEnd = hdrEnd + bodyLen;
    if (pageEnd > data.length) throw new WorkflowMetadataError("Truncated Ogg page body.");
    if (oggPageCrc(data.subarray(pos, pageEnd)) !== expectedCrc) {
      throw new WorkflowMetadataError("Corrupt Ogg page CRC-32.");
    }
    if (packets.length < 2) {
      if (primarySerial === null) {
        if ((headerType & 0x02) === 0) throw new WorkflowMetadataError("Ogg stream missing BOS flag.");
        primarySerial = serial;
      } else if (serial !== primarySerial) {
        throw new WorkflowMetadataError("Multiplexed Ogg header streams are unsupported.");
      }
      let bodyPos = hdrEnd;
      for (let i = 0; i < segCount; i++) {
        const segLen = data[pos + 27 + i];
        if (segLen > 0) current.push(data.subarray(bodyPos, bodyPos + segLen));
        bodyPos += segLen;
        if (segLen < 255) {
          packets.push(concatChunks(current));
          current = [];
          if (packets.length >= 2) break;
        }
      }
    }
    pos = pageEnd;
  }
  if (packets.length < 2) throw new WorkflowMetadataError("Ogg container missing comment header packet.");
  const [p0, p1] = packets;
  if (p0.length >= 7 && p0[0] === 0x01 && asciiAt(p0, 1, 7) === "vorbis") {
    if (p1.length < 7 || p1[0] !== 0x03 || asciiAt(p1, 1, 7) !== "vorbis") {
      throw new WorkflowMetadataError("Invalid Ogg Vorbis comment header.");
    }
    const { payload, endOffset } = parseVorbisComment(p1.subarray(7));
    if (7 + endOffset >= p1.length || (p1[7 + endOffset] & 0x01) === 0) {
      throw new WorkflowMetadataError("Invalid Ogg Vorbis comment framing bit.");
    }
    return payload;
  }
  if (p0.length >= 8 && asciiAt(p0, 0, 8) === "OpusHead") {
    if (p1.length < 8 || asciiAt(p1, 0, 8) !== "OpusTags") {
      throw new WorkflowMetadataError("Invalid Ogg OpusTags comment header.");
    }
    return parseVorbisComment(p1.subarray(8)).payload;
  }
  throw new WorkflowMetadataError("Unsupported Ogg codec (expected Vorbis or Opus).");
}
