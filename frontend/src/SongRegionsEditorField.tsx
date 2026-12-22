import { useEffect, useRef, useState } from 'react';
import type { AudioRefValue, FieldSpec } from './studio-types';
import { fieldIssue, isPromptSuiteObject, regionNsToSeconds, regionSecondsToNs, validateSongRegions } from './studio-field-validation';
import { AudioWaveform, audioWaveformPeaks } from './SampleReviewControls';
import { ServerPathField } from './ServerPathField';
import { readApiError } from './studio-api-errors';
import './SongRegionsEditorField.css';

type Props = { field: FieldSpec; value: unknown; variant: 'node' | 'inspector'; onChange: (value: unknown) => void };
type RegionEditMode = 'repaint' | 'extend' | 'lego_add' | 'lego_remove';
type RegionEditState = {
  mode: RegionEditMode;
  backendId: string;
  targetStem: string;
  prompt: string;
  editedUrl?: string;
  editedFingerprint?: string;
  lastSummary?: string;
};

function regionEditFingerprint(source: string, startNs: number, endNs: number): string {
  return `${source}|${startNs}|${endNs}`;
}

function hasOwnEdit(map: Record<string, RegionEditState>, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(map, key);
}
const MODE_BACKENDS: Record<RegionEditMode, ReadonlyArray<{ id: string; label: string }>> = {
  repaint: [
    { id: 'acestep', label: 'ACE-Step 1.5' },
    { id: 'acemusic_flash', label: 'ACE-Music Flash' },
    { id: 'diffrhythm2', label: 'DiffRhythm 2' },
    { id: 'stable_audio3', label: 'Stable Audio 3' },
  ],
  extend: [
    { id: 'acestep', label: 'ACE-Step 1.5' },
    { id: 'acemusic_flash', label: 'ACE-Music Flash' },
    { id: 'diffrhythm2', label: 'DiffRhythm 2' },
    { id: 'stable_audio3', label: 'Stable Audio 3' },
  ],
  lego_add: [
    { id: 'audio_omni', label: 'Audio-Omni' },
    { id: 'musicgen_stem', label: 'MusicGen-Stem' },
    { id: 'anyaccomp', label: 'AnyAccomp' },
    { id: 'stage', label: 'STAGE' },
  ],
  lego_remove: [
    { id: 'stage', label: 'STAGE' },
    { id: 'audio_omni', label: 'Audio-Omni' },
    { id: 'demucs', label: 'Demucs' },
    { id: 'bs_roformer', label: 'BS-RoFormer' },
    { id: 'deformer', label: 'DeFormer' },
  ],
};

function snapNsToBars(
  startNs: number,
  endNs: number,
  bpm: number,
  snapBars: number,
  durationNs: number,
  beatsPerBar = 4,
): { start: number; end: number } {
  if (snapBars <= 0 || !Number.isFinite(bpm) || bpm <= 0 || durationNs <= 0) {
    return { start: startNs, end: endNs };
  }
  const gridNs = (60 / bpm) * beatsPerBar * 1e9 * snapBars;
  let start = Math.max(0, Math.min(Math.round(startNs / gridNs) * gridNs, durationNs));
  let end = Math.max(0, Math.min(Math.round(endNs / gridNs) * gridNs, durationNs));
  if (end <= start) {
    end = Math.min(durationNs, start + Math.round(gridNs));
  }
  if (end <= start) {
    start = Math.max(0, end - Math.round(gridNs));
  }
  return { start: Math.round(start), end: Math.round(end) };
}
type SourceInfo = {
  audio_ref: AudioRefValue; frames: number; sample_rate_hz: number; channels: number;
  duration_ns: number; duration_sec: string; duration_is_exact: boolean; size_bytes: number;
};
type Wave = { key: string; peaks: number[] | null; message: string };
const MAX_WAVE_BYTES = 32 * 1024 * 1024;
const MAX_WAVE_SAMPLES = 12_000_000;
let sequence = 0;

function newId(prefix: string): string {
  sequence += 1;
  let nonce: string;
  try { nonce = globalThis.crypto?.randomUUID?.() || `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`; }
  catch { nonce = `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`; }
  return `${prefix}-${nonce}-${sequence.toString(36)}`;
}

function display(value: unknown): string {
  if (typeof value === 'string') return value;
  if (value === undefined || value === null) return '';
  try { return JSON.stringify(value); } catch { return String(value); }
}

function sourceUrl(kind: 'source-info' | 'source-audio', refJson: string): string {
  return `/api/song-regions/${kind}?audio_ref=${encodeURIComponent(refJson)}`;
}

async function jsonRequest(url: string, init?: RequestInit): Promise<unknown> {
  const response = await fetch(url, init);
  if (!response.ok) throw await readApiError(response);
  let body: unknown;
  try { body = await response.json(); } catch { throw new Error('The server returned an unreadable response.'); }
  return body;
}

function checkedInfo(value: unknown): SourceInfo {
  if (!isPromptSuiteObject(value) || !isPromptSuiteObject(value.audio_ref) || typeof value.duration_sec !== 'string' || typeof value.duration_is_exact !== 'boolean') throw new Error('Invalid source information.');
  for (const key of ['frames', 'sample_rate_hz', 'channels', 'duration_ns', 'size_bytes']) {
    const item = value[key];
    if (typeof item !== 'number' || !Number.isSafeInteger(item) || item <= 0) throw new Error('Invalid source information.');
  }
  return value as unknown as SourceInfo;
}

async function boundedBytes(response: Response): Promise<ArrayBuffer> {
  const length = response.headers.get('content-length');
  if (length && Number(length) > MAX_WAVE_BYTES) throw new Error('Waveform is too large to decode here.');
  const reader = response.body?.getReader();
  if (!reader) throw new Error('Waveform streaming is unavailable.');
  const parts: Uint8Array[] = [];
  let total = 0;
  try {
    while (true) {
      const part = await reader.read();
      if (part.done) break;
      total += part.value.byteLength;
      if (total > MAX_WAVE_BYTES) {
        await reader.cancel().catch(() => undefined);
        throw new Error('Waveform is too large to decode here.');
      }
      parts.push(part.value);
    }
  } finally { reader.releaseLock(); }
  const bytes = new Uint8Array(total);
  let offset = 0;
  for (const part of parts) { bytes.set(part, offset); offset += part.byteLength; }
  return bytes.buffer;
}

function validBounds(raw: unknown): { start: number; end: number } | null {
  if (!isPromptSuiteObject(raw)) return null;
  const start = raw.start_ns, end = raw.end_ns;
  if (typeof start !== 'number' || !Number.isSafeInteger(start) || start < 0 || regionSecondsToNs(raw.start_sec) !== start ||
      typeof end !== 'number' || !Number.isSafeInteger(end) || end <= start || regionSecondsToNs(raw.end_sec) !== end) return null;
  return { start, end };
}

export function SongRegionsEditorField({ field, value, variant, onChange }: Props) {
  const manifest = isPromptSuiteObject(value) ? value : null;
  const rows = manifest && Array.isArray(manifest.regions) ? manifest.regions : null;
  const ref = manifest && isPromptSuiteObject(manifest.audio_ref) ? manifest.audio_ref : null;
  const refKey = ref ? JSON.stringify(ref) : '';
  const sourcePath = ref && typeof ref.path === 'string' ? ref.path : '';
  const issues = manifest ? validateSongRegions(manifest) : [];
  const issue = fieldIssue(field, value);
  const [pathDraft, setPathDraft] = useState(sourcePath);
  const [replacement, setReplacement] = useState<string | null>(null);
  const [selectedRegion, setSelectedRegion] = useState<string | null>(null);
  const regionRows = useRef(new Map<string, HTMLFieldSetElement>());
  const [source, setSource] = useState<{ key: string; info: SourceInfo } | null>(null);
  const [sourceError, setSourceError] = useState('');
  const [wave, setWave] = useState<Wave | null>(null);
  const [position, setPosition] = useState(0);
  const [mediaReady, setMediaReady] = useState(false);
  const [mediaError, setMediaError] = useState('');
  const [playing, setPlaying] = useState(false);
  const [auditionId, setAuditionId] = useState<string | null>(null);
  const [jsonText, setJsonText] = useState('');
  const [actionError, setActionError] = useState('');
  const [repaintNotice, setRepaintNotice] = useState('');
  const [bpm, setBpm] = useState(120);
  const [snapBars, setSnapBars] = useState(1);
  const [loopRegion, setLoopRegion] = useState(false);
  const [abTrack, setAbTrack] = useState<'orig' | 'edited'>('orig');
  const [regionEdits, setRegionEdits] = useState<Record<string, RegionEditState>>({});
  const [editingRegions, setEditingRegions] = useState<Record<string, boolean>>({});
  const editRequestSeq = useRef(0);
  const activeEditRequests = useRef(new Map<string, number>());
  const media = useRef<HTMLAudioElement | null>(null);
  const editedMedia = useRef<HTMLAudioElement | null>(null);
  const startTime = useRef<number>(0);
  const endTime = useRef<number | null>(null);
  const loopRef = useRef<boolean>(false);
  loopRef.current = loopRegion;
  const abTrackRef = useRef<'orig' | 'edited'>('orig');
  abTrackRef.current = abTrack;
  const timer = useRef<number | null>(null);
  const generation = useRef(0);
  const action = useRef<AbortController | null>(null);
  const current = useRef(value);
  current.current = value;
  const info = source?.key === refKey ? source.info : null;
  const mediaUrl = info && refKey ? sourceUrl('source-audio', refKey) : '';
  const duration = info ? info.duration_ns / 1e9 : 0;
  const parent = manifest?.parent_bounds == null ? null : validBounds(manifest.parent_bounds);
  const parentMalformed = Boolean(manifest && manifest.parent_bounds != null && !parent);

  useEffect(() => setPathDraft(sourcePath), [sourcePath]);
  useEffect(() => () => { action.current?.abort(); }, [refKey]);

  useEffect(() => {
    setSource(null); setSourceError(''); setMediaReady(false); setMediaError(''); setPosition(0);
    if (!refKey) return undefined;
    const controller = new AbortController();
    let active = true;
    void jsonRequest(sourceUrl('source-info', refKey), { signal: controller.signal }).then((result) => {
      if (active) setSource({ key: refKey, info: checkedInfo(result) });
    }).catch((error: unknown) => {
      if (active && !controller.signal.aborted) setSourceError(error instanceof Error ? error.message : String(error));
    });
    return () => { active = false; controller.abort(); };
  }, [refKey]);

  useEffect(() => {
    if (!info || !mediaUrl) return undefined;
    const key = refKey;
    const controller = new AbortController();
    let active = true;
    let context: AudioContext | null = null;
    const close = () => { const old = context; context = null; if (old) void old.close().catch(() => undefined); };
    setWave({ key, peaks: null, message: 'Loading waveform…' });
    const load = async () => {
      try {
        if (info.size_bytes > MAX_WAVE_BYTES || info.frames * info.channels > MAX_WAVE_SAMPLES) throw new Error('Waveform is too large to decode here.');
        if (typeof window.AudioContext !== 'function') throw new Error('Browser waveform decoding is unavailable.');
        context = new window.AudioContext();
        if (Math.ceil(info.frames / info.sample_rate_hz * context.sampleRate) * info.channels > MAX_WAVE_SAMPLES) throw new Error('Waveform is too large to decode here.');
        const response = await fetch(mediaUrl, { signal: controller.signal });
        if (!response.ok) throw await readApiError(response);
        const bytes = await boundedBytes(response);
        if (!active || !context) return;
        const decoded = await context.decodeAudioData(bytes);
        if (decoded.length * decoded.numberOfChannels > MAX_WAVE_SAMPLES) throw new Error('Decoded waveform is too large.');
        if (active) setWave({ key, peaks: audioWaveformPeaks(decoded), message: '' });
      } catch (error) {
        if (active && !controller.signal.aborted) setWave({ key, peaks: null, message: error instanceof Error ? error.message : 'Browser could not decode the waveform.' });
      } finally { close(); }
    };
    void load();
    return () => { active = false; controller.abort(); close(); };
  }, [info, mediaUrl, refKey]);

  useEffect(() => {
    const element = media.current;
    if (!element) return undefined;
    return () => {
      generation.current += 1; endTime.current = null;
      if (timer.current !== null) window.clearTimeout(timer.current);
      timer.current = null;
      element.pause(); element.removeAttribute('src'); element.load();
    };
  }, [mediaUrl]);

  function stop() {
    generation.current += 1; endTime.current = null;
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = null;
    media.current?.pause();
    editedMedia.current?.pause();
    setPlaying(false); setAuditionId(null);
  }

  const rowKey = JSON.stringify(rows);
  useEffect(() => { stop(); }, [rowKey]);

  function getCurrentRegionFingerprint(regionId: string | null): string | null {
    if (!regionId || !rows) return null;
    for (let i = 0; i < rows.length; i += 1) {
      const row = isPromptSuiteObject(rows[i]) ? rows[i] : null;
      if (!row) continue;
      const key = typeof row.region_id === 'string' && row.region_id ? row.region_id : `row-${i}`;
      if (key !== regionId) continue;
      const bounds = validBounds(row);
      if (!bounds) return null;
      const src = typeof row.audio_path === 'string' && row.audio_path ? row.audio_path : sourcePath;
      return regionEditFingerprint(src, bounds.start, bounds.end);
    }
    return null;
  }

  const selectedEditState = selectedRegion && hasOwnEdit(regionEdits, selectedRegion) ? regionEdits[selectedRegion] : null;
  const selectedRegionFingerprint = getCurrentRegionFingerprint(selectedRegion);
  const selectedEditedUrl =
    selectedEditState?.editedUrl &&
    selectedRegionFingerprint &&
    selectedEditState.editedFingerprint === selectedRegionFingerprint
      ? selectedEditState.editedUrl
      : '';

  useEffect(() => {
    if (abTrack === 'edited' && !selectedEditedUrl) {
      stop();
      abTrackRef.current = 'orig';
      setAbTrack('orig');
    }
  }, [abTrack, selectedEditedUrl]);

  useEffect(() => {
    activeEditRequests.current.clear();
    setEditingRegions({});
    setRegionEdits({});
    abTrackRef.current = 'orig';
    setAbTrack('orig');
  }, [refKey]);

  function getActiveAudioElement(): HTMLAudioElement | null {
    if (abTrackRef.current === 'edited' && selectedEditedUrl && editedMedia.current && editedMedia.current.src) {
      return editedMedia.current;
    }
    return media.current;
  }

  function enforceEnd(): boolean {
    const element = getActiveAudioElement(), end = endTime.current;
    if (!element || end === null || (!element.ended && element.currentTime < end)) return false;
    if (loopRef.current && end > startTime.current) {
      try {
        element.currentTime = startTime.current;
        setPosition(startTime.current);
        if (element.paused) void element.play().catch(() => undefined);
      } catch { /* browser may have released the source */ }
      return false;
    }
    element.pause();
    try { element.currentTime = end; } catch { /* browser may have released the source */ }
    endTime.current = null;
    if (timer.current !== null) window.clearTimeout(timer.current);
    timer.current = null;
    setPosition(end); setPlaying(false); setAuditionId(null);
    return true;
  }

  function watchEnd() {
    if (enforceEnd() || endTime.current === null) return;
    timer.current = window.setTimeout(watchEnd, 15);
  }

  async function playAt(start: number, end: number | null, id: string | null) {
    const element = getActiveAudioElement();
    if (!element || !mediaReady) return;
    stop();
    const token = generation.current;
    try {
      startTime.current = start;
      element.currentTime = start; setPosition(start); endTime.current = end; setMediaError('');
      await element.play();
      if (token !== generation.current) return;
      setPlaying(true); setAuditionId(id);
      if (end !== null) watchEnd();
    } catch {
      if (token === generation.current) { stop(); setMediaError('The browser could not play this audio.'); }
    }
  }

  function switchAbTrack(nextTrack: 'orig' | 'edited') {
    if (nextTrack === abTrack) return;
    if (nextTrack === 'edited' && !selectedEditedUrl) return;
    const prevEl = getActiveAudioElement();
    const currentPos = prevEl ? prevEl.currentTime : position;
    const wasPlaying = playing;
    abTrackRef.current = nextTrack;
    setAbTrack(nextTrack);
    const nextEl = nextTrack === 'edited' && selectedEditedUrl && editedMedia.current?.src ? editedMedia.current : media.current;
    if (prevEl && nextEl && prevEl !== nextEl) {
      prevEl.pause();
      try { nextEl.currentTime = currentPos; } catch { /* ignore */ }
      setPosition(currentPos);
      if (wasPlaying) {
        void nextEl.play().catch(() => undefined);
      }
    }
  }

  function getEditState(id: string): RegionEditState {
    if (hasOwnEdit(regionEdits, id)) return regionEdits[id];
    return {
      mode: 'repaint',
      backendId: MODE_BACKENDS.repaint[0].id,
      targetStem: 'drums',
      prompt: '',
    };
  }

  function patchEditState(id: string, patch: Partial<RegionEditState>) {
    setRegionEdits((prev) => {
      const base: RegionEditState = hasOwnEdit(prev, id)
        ? prev[id]
        : {
            mode: 'repaint',
            backendId: MODE_BACKENDS.repaint[0].id,
            targetStem: 'drums',
            prompt: '',
          };
      const merged = { ...base, ...patch };
      if (patch.mode && !MODE_BACKENDS[patch.mode].some((b) => b.id === merged.backendId)) {
        merged.backendId = MODE_BACKENDS[patch.mode][0].id;
      }
      return { ...prev, [id]: merged };
    });
  }

  function clearRegionEditedResult(id: string) {
    if (!id) return;
    activeEditRequests.current.delete(id);
    setEditingRegions((prev) => {
      if (!Object.prototype.hasOwnProperty.call(prev, id)) return prev;
      const next = { ...prev };
      delete next[id];
      return next;
    });
    setRegionEdits((prev) => {
      if (!hasOwnEdit(prev, id) || !prev[id].editedUrl) return prev;
      return {
        ...prev,
        [id]: { ...prev[id], editedUrl: undefined, editedFingerprint: undefined, lastSummary: undefined },
      };
    });
  }

  function snapRegion(index: number) {
    if (!manifest || !rows || !info || !isPromptSuiteObject(rows[index])) return;
    const bounds = validBounds(rows[index]);
    if (!bounds) return;
    const snapped = snapNsToBars(bounds.start, bounds.end, bpm, snapBars, info.duration_ns);
    if (parent && (snapped.start < parent.start || snapped.end > parent.end)) {
      setActionError('Snapped region bounds exceed parent bounds.');
      return;
    }
    const row = rows[index];
    const rowId = isPromptSuiteObject(row) && typeof row.region_id === 'string' && row.region_id ? row.region_id : `row-${index}`;
    setActionError('');
    if (snapped.start !== bounds.start || snapped.end !== bounds.end) {
      clearRegionEditedResult(rowId);
    }
    stop();
    onChange({
      ...manifest,
      regions: rows.map((r, i) =>
        i === index && isPromptSuiteObject(r)
          ? {
              ...r,
              start_ns: snapped.start,
              start_sec: regionNsToSeconds(snapped.start),
              end_ns: snapped.end,
              end_sec: regionNsToSeconds(snapped.end),
            }
          : r,
      ),
    });
    setRepaintNotice(
      `Snapped Region ${index + 1} to ${bpm} BPM (${snapBars} bar): ${(snapped.start / 1e9).toFixed(3)}s–${(snapped.end / 1e9).toFixed(3)}s.`,
    );
  }

  async function applyRegionEdit(index: number) {
    const row = rows && isPromptSuiteObject(rows[index]) ? rows[index] : null;
    const bounds = validBounds(row);
    if (!row || !bounds) return;
    const id = typeof row.region_id === 'string' && row.region_id ? row.region_id : `row-${index}`;
    const edit = getEditState(id);
    const src = typeof row.audio_path === 'string' && row.audio_path ? row.audio_path : sourcePath;
    const expectedFingerprint = regionEditFingerprint(src, bounds.start, bounds.end);
    const reqId = ++editRequestSeq.current;
    activeEditRequests.current.set(id, reqId);
    setEditingRegions((prev) => ({ ...prev, [id]: true }));
    setActionError('');
    try {
      const result = await jsonRequest('/api/song-regions/edit', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          source_path: src,
          mode: edit.mode,
          backend_id: edit.backendId,
          start_ns: bounds.start,
          end_ns: bounds.end,
          bpm,
          snap_bars: snapBars,
          crossfade_ms: 40,
          prompt: edit.prompt,
          target_stem: edit.mode === 'lego_add' || edit.mode === 'lego_remove' ? edit.targetStem : '',
          dry_run: false,
        }),
      });
      if (activeEditRequests.current.get(id) !== reqId) return;
      const latestManifest = isPromptSuiteObject(current.current) ? current.current : null;
      const latestRows = latestManifest && Array.isArray(latestManifest.regions) ? latestManifest.regions : null;
      const latestRef = latestManifest && isPromptSuiteObject(latestManifest.audio_ref) ? latestManifest.audio_ref : null;
      const latestSourcePath = latestRef && typeof latestRef.path === 'string' ? latestRef.path : '';
      let latestFingerprint: string | null = null;
      if (latestRows) {
        for (let i = 0; i < latestRows.length; i += 1) {
          const candidate = isPromptSuiteObject(latestRows[i]) ? latestRows[i] : null;
          if (!candidate) continue;
          const candidateId = typeof candidate.region_id === 'string' && candidate.region_id ? candidate.region_id : `row-${i}`;
          if (candidateId !== id) continue;
          const latestBounds = validBounds(candidate);
          if (latestBounds) {
            const candidateSrc = typeof candidate.audio_path === 'string' && candidate.audio_path ? candidate.audio_path : latestSourcePath;
            latestFingerprint = regionEditFingerprint(candidateSrc, latestBounds.start, latestBounds.end);
          }
          break;
        }
      }
      if (latestFingerprint !== expectedFingerprint) return;
      if (isPromptSuiteObject(result)) {
        const startNs = typeof result.start_ns === 'number' ? result.start_ns : bounds.start;
        const endNs = typeof result.end_ns === 'number' ? result.end_ns : bounds.end;
        const editedUrl = typeof result.edited_audio_url === 'string' ? result.edited_audio_url : mediaUrl;
        const summary = `${edit.mode.replace('_', ' ')} via ${String(result.backend_id || edit.backendId)} (${(startNs / 1e9).toFixed(3)}s–${(endNs / 1e9).toFixed(3)}s, ${bpm} BPM)`;
        patchEditState(id, { editedUrl, editedFingerprint: expectedFingerprint, lastSummary: summary });
        setRepaintNotice(`Region ${index + 1} edit ready: ${summary}.`);
      }
    } catch (error) {
      if (activeEditRequests.current.get(id) === reqId) {
        setActionError(error instanceof Error ? error.message : String(error));
      }
    } finally {
      if (activeEditRequests.current.get(id) === reqId) {
        activeEditRequests.current.delete(id);
        setEditingRegions((prev) => {
          const next = { ...prev };
          delete next[id];
          return next;
        });
      }
    }
  }

  function seek(next: number) {
    const activeEl = getActiveAudioElement();
    if (!activeEl || !mediaReady || !Number.isFinite(next)) return;
    stop();
    const bounded = Math.max(0, Math.min(next, duration));
    try {
      activeEl.currentTime = bounded;
      if (media.current && media.current !== activeEl) {
        try { media.current.currentTime = bounded; } catch { /* ignore */ }
      }
      setPosition(bounded);
    } catch {
      setMediaError('The browser could not seek this audio.');
    }
  }

  function updateRoot(key: string, next: unknown) {
    if (manifest) onChange({ ...manifest, [key]: next });
  }

  function updateBounds(index: number | null, side: 'start' | 'end', raw: string) {
    if (!manifest) return;
    const ns = regionSecondsToNs(raw);
    stop();
    if (index === null) {
      if (!isPromptSuiteObject(manifest.parent_bounds)) return;
      onChange({ ...manifest, parent_bounds: { ...manifest.parent_bounds, [`${side}_sec`]: raw, [`${side}_ns`]: ns } });
    } else if (rows && isPromptSuiteObject(rows[index])) {
      const row = rows[index];
      const rowId = isPromptSuiteObject(row) && typeof row.region_id === 'string' && row.region_id ? row.region_id : `row-${index}`;
      clearRegionEditedResult(rowId);
      onChange({ ...manifest, regions: rows.map((r, i) => i === index && isPromptSuiteObject(r) ? { ...r, [`${side}_sec`]: raw, [`${side}_ns`]: ns } : r) });
    }
  }

  function addRegion() {
    if (!manifest || !rows || !ref || !info || typeof manifest.source_id !== 'string' || typeof manifest.parent_id !== 'string' || parentMalformed) return;
    const id = newId('region');
    const start = parent?.start ?? 0;
    const end = Math.min(start + 15e9, parent?.end ?? info.duration_ns, info.duration_ns);
    if (end <= start) return;
    const lineage: Record<string, unknown> = {};
    for (const key of ['source_parent_id', 'source_parent', 'region_ancestor_id']) if (Object.prototype.hasOwnProperty.call(manifest, key)) lineage[key] = manifest[key];
    onChange({ ...manifest, regions: [...rows, {
      id, region_id: id, source_id: manifest.source_id, parent_id: manifest.parent_id,
      audio_path: ref.path, start_ns: start, start_sec: regionNsToSeconds(start), end_ns: end, end_sec: regionNsToSeconds(end), ...lineage,
    }] });
  }

  function removeRegion(index: number) {
    if (manifest && rows) { stop(); onChange({ ...manifest, regions: rows.filter((_, i) => i !== index) }); }
  }

  function mark(index: number, side: 'start' | 'end') {
    const time = getActiveAudioElement()?.currentTime ?? position;
    if (Number.isFinite(time) && time >= 0) updateBounds(index, side, (Math.round(time * 1000) / 1000).toFixed(3));
  }

  async function runAction(work: (signal: AbortSignal) => Promise<unknown>, accept: (result: unknown) => void) {
    action.current?.abort();
    const controller = new AbortController();
    action.current = controller;
    const snapshot = JSON.stringify(current.current);
    setActionError('');
    try {
      const result = await work(controller.signal);
      if (controller.signal.aborted) return;
      if (snapshot !== JSON.stringify(current.current)) throw new Error('Regions changed during the request. Please retry.');
      accept(result);
    } catch (error) {
      if (!controller.signal.aborted) setActionError(error instanceof Error ? error.message : String(error));
    } finally { if (action.current === controller) action.current = null; }
  }

  function loadSource(path: string) {
    setReplacement(null);
    const next = { kind: 'audio', version: 1, path };
    void runAction((signal) => jsonRequest(sourceUrl('source-info', JSON.stringify(next)), { signal }), (result) => {
      const loaded = checkedInfo(result);
      stop();
      onChange({ kind: 'region_manifest', version: 1, producer: 'song_regions_editor', coordinate_system: 'source_relative',
        audio_ref: loaded.audio_ref, source_id: newId('source'), parent_id: newId('parent'), parent_bounds: null, regions: [] });
    });
  }

  function importJson() {
    void runAction((signal) => jsonRequest('/api/song-regions/import', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, signal,
      body: JSON.stringify({ text: jsonText, base: manifest }),
    }), (result) => { stop(); onChange(result); setJsonText(JSON.stringify(result, null, 2)); });
  }

  function copyRepaintPayload(index: number) {
    const row = rows && isPromptSuiteObject(rows[index]) ? rows[index] : null;
    const bounds = validBounds(row);
    if (!row || !bounds) return;
    const payload = {
      edit_mode: 'repaint',
      source_audio_path: typeof row.audio_path === 'string' && row.audio_path ? row.audio_path : sourcePath,
      repaint_start_seconds: bounds.start / 1e9,
      repaint_end_seconds: bounds.end / 1e9,
      region_id: typeof row.region_id === 'string' ? row.region_id : '',
      section_label: typeof row.label === 'string' ? row.label : `Region ${index + 1}`,
      prompt: typeof row.prompt === 'string' ? row.prompt : '',
    };
    const serialized = JSON.stringify(payload, null, 2);
    if (typeof navigator !== 'undefined' && navigator.clipboard?.writeText) {
      void navigator.clipboard.writeText(serialized).then(
        () => setRepaintNotice(`Copied repaint payload for Region ${index + 1} (${payload.repaint_start_seconds.toFixed(3)}s–${payload.repaint_end_seconds.toFixed(3)}s).`),
        () => setRepaintNotice(`Clipboard unavailable; repaint payload: ${payload.repaint_start_seconds.toFixed(3)}s–${payload.repaint_end_seconds.toFixed(3)}s.`),
      );
    } else {
      setRepaintNotice(`Repaint payload ready: ${payload.repaint_start_seconds.toFixed(3)}s–${payload.repaint_end_seconds.toFixed(3)}s (${payload.section_label}).`);
    }
  }

  function exportJson(download: boolean) {
    void runAction((signal) => jsonRequest('/api/song-regions/validate', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, signal,
      body: JSON.stringify({ manifest: value }),
    }), (result) => {
      const text = JSON.stringify(result, null, 2);
      setJsonText(text);
      if (download) {
        const url = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
        const link = document.createElement('a'); link.href = url; link.download = 'regions.json';
        document.body.appendChild(link); link.click(); link.remove();
        window.setTimeout(() => URL.revokeObjectURL(url), 0);
      }
    });
  }

  const selectedWave = wave?.key === refKey ? wave : null;
  const sourceBoundsProblem = Boolean(info && ((parent && parent.end > info.duration_ns) || (rows || []).some((row) => {
    const bounds = validBounds(row); return bounds && bounds.end > info.duration_ns;
  })));
  const issueAt = (path: string) => issues.find((item) => item.path === path)?.message;

  return (
    <section className={`song-regions song-regions--${variant} nodrag nopan nowheel`} data-field-key={field.key} aria-label={field.label}>
      <strong>{field.label}</strong>
      <p>Intervals are absolute source seconds. Playhead marks round to milliseconds; typed boundaries keep up to nine decimals.</p>
      {issue ? <p className='song-regions-error is-warning' role='alert'>{issue}</p> : null}
      {sourceError ? <p className='song-regions-error' role='alert'>{sourceError}</p> : null}
      {sourceBoundsProblem ? <p className='song-regions-error' role='alert'>A boundary exceeds the source duration.</p> : null}
      {actionError ? <p className='song-regions-error' role='alert'>{actionError}</p> : null}
      {repaintNotice ? <p className='song-regions-notice' role='status'>{repaintNotice}</p> : null}
      <div className='song-regions-control'><span>Source audio</span><ServerPathField label="Source audio" selection="file" value={pathDraft} invalid={false}
        onChange={(next) => { setReplacement(null); setPathDraft(next); }} /></div>
      <button type='button' className='drawer-btn drawer-btn-primary' onClick={() => manifest ? setReplacement(pathDraft.trim()) : loadSource(pathDraft.trim())} disabled={!pathDraft.trim()}>
        {manifest ? 'Replace source and clear regions' : 'Load source'}
      </button>
      {replacement && manifest ? (
        <div role='group' aria-label='Replace source confirmation'>
          <p>Resetting the source clears the current regions and creates new identities.</p>
          <button type='button' className='drawer-btn' onClick={() => setReplacement(null)}>Keep current draft</button>
          <button type='button' className='drawer-btn' onClick={() => loadSource(replacement)}>Reset regions and load source</button>
        </div>
      ) : null}
      {manifest ? <>
        <div className='song-regions-identities'>
          <label className='song-regions-control'>Source ID<input type='text' value={display(manifest.source_id)} disabled={!rows || rows.length > 0} onChange={(event) => updateRoot('source_id', event.target.value)} /></label>
          <label className='song-regions-control'>Parent ID<input type='text' value={display(manifest.parent_id)} disabled={!rows || rows.length > 0} onChange={(event) => updateRoot('parent_id', event.target.value)} /></label>
        </div>
        {info ? <p>Source end: {info.duration_sec} s{info.duration_is_exact ? '' : ' (rounded down to a nanosecond)'}. Source identity is declared, not a file hash.</p> : <p>Checking source audio…</p>}
        <div className='song-regions-wave'>
          <AudioWaveform position={position} duration={duration} peaks={selectedWave?.peaks || null} placeholder={selectedWave?.message || (!selectedWave && refKey && !sourceError ? 'Loading waveform...' : 'Waveform unavailable')} label='Source' onSeek={seek} />
          {info && parent ? <span className='song-regions-parent-overlay' style={{ left: `${100 * parent.start / info.duration_ns}%`, width: `${100 * (parent.end - parent.start) / info.duration_ns}%` }} /> : null}
          {info && rows ? rows.map((raw, index) => {
            const bounds = validBounds(raw);
            if (!bounds || bounds.end > info.duration_ns) return null;
            const id = isPromptSuiteObject(raw) && typeof raw.region_id === 'string' ? raw.region_id : '';
            return <button key={index} type='button' className='song-regions-overlay' data-region-index={index} disabled={!id}
              aria-label={`Select region ${index + 1} on timeline`} aria-pressed={Boolean(id && selectedRegion === id)}
              style={{ left: `${100 * bounds.start / info.duration_ns}%`, width: `${100 * (bounds.end - bounds.start) / info.duration_ns}%` }}
              onClick={() => {
                setSelectedRegion(id);
                regionRows.current.get(id)?.focus();
              }} />;
          }) : null}
        </div>
        {selectedWave?.message ? <p>{selectedWave.message} Playback may still be available.</p> : null}
        <div className='song-regions-actions'>
          <button type='button' className='drawer-btn' disabled={!mediaReady} onClick={() => playing ? stop() : void playAt(position, null, null)}>{playing ? 'Pause' : 'Play source'}</button>
          <label className='song-regions-control'>Playhead (seconds)<input type='range' min={0} max={duration || 1} step='0.001' value={Math.min(position, duration || 1)} disabled={!mediaReady} onChange={(event) => seek(Number(event.target.value))} /></label>
          <span>{position.toFixed(3)} s</span>
        </div>
        <div className='song-regions-bpm-bar' role='group' aria-label='BPM snap and Orig/Edited loop controls'>
          <label className='song-regions-inline-field'>
            <span>BPM</span>
            <input
              type='number'
              min={20}
              max={300}
              step={0.5}
              aria-label='Region grid BPM'
              value={bpm}
              onChange={(event) => setBpm(Math.max(20, Math.min(300, Number(event.target.value) || 120)))}
            />
          </label>
          <label className='song-regions-inline-field'>
            <span>Snap</span>
            <select aria-label='BPM snap bars' value={snapBars} onChange={(event) => setSnapBars(Number(event.target.value))}>
              <option value={0}>Off</option>
              <option value={1}>1 bar</option>
              <option value={2}>2 bars</option>
              <option value={4}>4 bars</option>
            </select>
          </label>
          <label className='song-regions-inline-check'>
            <input type='checkbox' checked={loopRegion} onChange={(event) => setLoopRegion(event.target.checked)} />
            <span>Loop region</span>
          </label>
          <div className='song-regions-ab-toggle' role='group' aria-label='Loop audition source'>
            <button
              type='button'
              className={`drawer-btn ${abTrack === 'orig' ? 'drawer-btn-primary' : ''}`}
              aria-pressed={abTrack === 'orig'}
              onClick={() => switchAbTrack('orig')}
            >
              Orig
            </button>
            <button
              type='button'
              className={`drawer-btn ${abTrack === 'edited' ? 'drawer-btn-primary' : ''}`}
              aria-pressed={abTrack === 'edited'}
              disabled={!selectedEditedUrl}
              title={selectedEditedUrl ? 'Audition edited region' : 'Apply an edit to the selected region first'}
              onClick={() => switchAbTrack('edited')}
            >
              Edited
            </button>
          </div>
        </div>
        {mediaError ? <p className='song-regions-error' role='alert'>{mediaError}</p> : null}
        {mediaUrl ? <audio key={mediaUrl} ref={media} data-testid='song-regions-audio' src={mediaUrl} preload='metadata'
          onLoadedMetadata={() => { setMediaReady(true); setMediaError(''); }}
          onTimeUpdate={(event) => { if (abTrackRef.current === 'orig') { setPosition(event.currentTarget.currentTime); enforceEnd(); } }}
          onEnded={() => { if (abTrackRef.current === 'orig') { if (endTime.current === null) stop(); else enforceEnd(); } }}
          onError={() => { setMediaReady(false); stop(); setMediaError('The browser cannot play this source.'); }} /> : null}
        <audio
          ref={editedMedia}
          data-testid='song-regions-edited-audio'
          src={selectedEditedUrl || undefined}
          preload='metadata'
          onTimeUpdate={(event) => { if (abTrackRef.current === 'edited') { setPosition(event.currentTarget.currentTime); enforceEnd(); } }}
          onEnded={() => { if (abTrackRef.current === 'edited') { if (endTime.current === null) stop(); else enforceEnd(); } }}
        />
        {manifest.parent_bounds == null ? <button type='button' className='drawer-btn' onClick={() => updateRoot('parent_bounds', { start_ns: null, start_sec: '', end_ns: null, end_sec: '' })}>Set parent bounds</button> : <fieldset>
          <legend>Parent bounds</legend>
          {isPromptSuiteObject(manifest.parent_bounds) ? <div className='song-regions-boundaries'>
            <label>Start (seconds)<input type='text' inputMode='decimal' value={display(manifest.parent_bounds.start_sec)} aria-invalid={Boolean(issueAt('parent_bounds.start'))} onChange={(event) => updateBounds(null, 'start', event.target.value)} /></label>
            <label>End (seconds)<input type='text' inputMode='decimal' value={display(manifest.parent_bounds.end_sec)} aria-invalid={Boolean(issueAt('parent_bounds.end'))} onChange={(event) => updateBounds(null, 'end', event.target.value)} /></label>
          </div> : <p>Invalid parent bounds. Clear or import corrected bounds.</p>}
          <button type='button' className='drawer-btn drawer-btn-subtle' onClick={() => updateRoot('parent_bounds', null)}>Clear parent bounds</button>
        </fieldset>}
        {rows === null ? <p className='song-regions-error'>Invalid region list. Import corrected JSON to repair it.</p> : rows.map((raw, index) => {
          const row = isPromptSuiteObject(raw) ? raw : null;
          const bounds = validBounds(row);
          const playable = Boolean(info && bounds && bounds.end <= info.duration_ns && !parentMalformed && (!parent || (bounds.start >= parent.start && bounds.end <= parent.end)));
          const id = row && typeof row.region_id === 'string' ? row.region_id : '';
          const selected = Boolean(id && selectedRegion === id);
          return <fieldset key={id || index} className='song-regions-row' data-selected={selected}
            tabIndex={-1} ref={(element) => {
              if (!id) return;
              if (element) regionRows.current.set(id, element);
              else regionRows.current.delete(id);
            }} onFocus={() => { if (id) setSelectedRegion(id); }}>
            <legend>Region {index + 1}</legend>
            {row ? <>
              <div className='song-regions-boundaries'>
                <label>Start (seconds)<input type='text' inputMode='decimal' value={display(row.start_sec)} aria-invalid={Boolean(issueAt(`regions.${index}.start`))} onChange={(event) => updateBounds(index, 'start', event.target.value)} /></label>
                <label>End (seconds)<input type='text' inputMode='decimal' value={display(row.end_sec)} aria-invalid={Boolean(issueAt(`regions.${index}.end`))} onChange={(event) => updateBounds(index, 'end', event.target.value)} /></label>
              </div>
              <small title={`ID: ${id} · Source: ${display(row.source_id)} · Parent: ${display(row.parent_id)}`}>
                ID: {id.replace(/^region-/, '').slice(0, 8)}
              </small>
              <div className='song-regions-actions'>
                {id ? <button type='button' className='drawer-btn' aria-pressed={selected} onClick={() => setSelectedRegion(id)}>Select region</button> : null}
                <button type='button' className='drawer-btn' disabled={!mediaReady} onClick={() => mark(index, 'start')}>Mark start</button>
                <button type='button' className='drawer-btn' disabled={!mediaReady} onClick={() => mark(index, 'end')}>Mark end</button>
                <button type='button' className='drawer-btn' disabled={!mediaReady || !playable} onClick={() => auditionId === id && playing ? stop() : bounds && void playAt(bounds.start / 1e9, bounds.end / 1e9, id)}>{auditionId === id && playing ? 'Pause region' : 'Audition region'}</button>
                <button type='button' className='drawer-btn' disabled={!bounds || !playable || snapBars <= 0} onClick={() => snapRegion(index)}>Snap to BPM</button>
                <button type='button' className='drawer-btn' disabled={!bounds || !playable} onClick={() => copyRepaintPayload(index)}>Copy Repaint JSON</button>
              </div>
              {(() => {
                const editKey = id || `row-${index}`;
                const edit = getEditState(editKey);
                const isLego = edit.mode === 'lego_add' || edit.mode === 'lego_remove';
                const backends = MODE_BACKENDS[edit.mode];
                return (
                  <div className='song-regions-edit-strip' aria-label={`Region ${index + 1} Repaint and LEGO controls`}>
                    <label className='song-regions-inline-field'>
                      <span>Edit mode</span>
                      <select
                        aria-label={`Region ${index + 1} edit mode`}
                        value={edit.mode}
                        onChange={(event) => patchEditState(editKey, { mode: event.target.value as RegionEditMode })}
                      >
                        <option value='repaint'>Repaint</option>
                        <option value='extend'>Extend</option>
                        <option value='lego_add'>LEGO Add Stem</option>
                        <option value='lego_remove'>LEGO Remove Stem</option>
                      </select>
                    </label>
                    <label className='song-regions-inline-field'>
                      <span>Backend</span>
                      <select
                        aria-label={`Region ${index + 1} edit backend`}
                        value={edit.backendId}
                        onChange={(event) => patchEditState(editKey, { backendId: event.target.value })}
                      >
                        {backends.map((backend) => (
                          <option key={backend.id} value={backend.id}>{backend.label}</option>
                        ))}
                      </select>
                    </label>
                    {isLego ? (
                      <label className='song-regions-inline-field'>
                        <span>Target stem</span>
                        <input
                          type='text'
                          aria-label={`Region ${index + 1} target stem`}
                          placeholder='drums, bass, guitar…'
                          value={edit.targetStem}
                          onChange={(event) => patchEditState(editKey, { targetStem: event.target.value })}
                        />
                      </label>
                    ) : null}
                    <label className='song-regions-inline-field song-regions-edit-prompt'>
                      <span>Edit prompt</span>
                      <input
                        type='text'
                        aria-label={`Region ${index + 1} edit prompt`}
                        placeholder='Describe repaint / stem change…'
                        value={edit.prompt}
                        onChange={(event) => patchEditState(editKey, { prompt: event.target.value })}
                      />
                    </label>
                    <button
                      type='button'
                      className='drawer-btn drawer-btn-primary'
                      disabled={!bounds || !playable || Boolean(Object.prototype.hasOwnProperty.call(editingRegions, editKey) && editingRegions[editKey])}
                      onClick={() => void applyRegionEdit(index)}
                    >
                      {Object.prototype.hasOwnProperty.call(editingRegions, editKey) && editingRegions[editKey] ? 'Applying…' : 'Apply Edit'}
                    </button>
                  </div>
                );
              })()}
            </> : <p>Invalid region value.</p>}
            <button type='button' className='drawer-btn drawer-btn-subtle' aria-label={`Remove region ${index + 1}`} onClick={() => removeRegion(index)}>Remove</button>
          </fieldset>;
        })}
        <button type='button' className='drawer-btn' disabled={!rows || !info || parentMalformed || (parent?.start ?? 0) >= info.duration_ns} onClick={addRegion}>Add region</button>
      </> : null}
      <details>
        <summary>JSON import / export</summary>
        <p>Import a manual manifest or boundary rows. Existing IDs are retained. Parent-relative imports must declare their coordinate system and absolute parent bounds.</p>
        <label className='song-regions-control'>Region JSON<textarea aria-label='Region JSON' rows={5} value={jsonText} onChange={(event) => setJsonText(event.target.value)} /></label>
        <div className='song-regions-actions'>
          <button type='button' className='drawer-btn' onClick={importJson}>Import JSON</button>
          <button type='button' className='drawer-btn' disabled={!manifest} onClick={() => exportJson(false)}>Export JSON</button>
          <button type='button' className='drawer-btn' disabled={!manifest} onClick={() => exportJson(true)}>Download JSON</button>
        </div>
      </details>
    </section>
  );
}
