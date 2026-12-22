import { useEffect, useMemo, useRef, useState, type CSSProperties } from "react";
import { stemPortColors } from "./ArriettyNode";
import type { CatalogNodeType, FieldSpec, GraphNode, PortState } from "./studio-types";
import { fetchJson } from "./studio-utils";
import {
  computeMixRouting,
  WebAudioStemMixerEngine,
  type AbMode,
  type LiveStemSource,
  type MeterSnapshot,
  type StemBusConfig,
} from "./webAudioStemMixer";

export type StemBusDescriptor = {
  key: string;
  label: string;
  short: string;
};

export const STEM_MIXER_BUSES: readonly StemBusDescriptor[] = [
  { key: "vocals", label: "Vocals", short: "VOC" },
  { key: "drums", label: "Drums", short: "DRM" },
  { key: "bass", label: "Bass", short: "BAS" },
  { key: "other", label: "Other", short: "OTH" },
  { key: "instrumental", label: "Instrumental", short: "INS" },
  { key: "guitar", label: "Guitar", short: "GTR" },
  { key: "piano", label: "Piano", short: "PNO" },
  { key: "ac_guitar", label: "Acoustic Guitar", short: "ACG" },
  { key: "e_guitar", label: "Electric Guitar", short: "EGT" },
  { key: "wind", label: "Wind", short: "WND" },
  { key: "pitched_perc", label: "Pitched Perc", short: "PRC" },
  { key: "keys", label: "Keys", short: "KEY" },
  { key: "sitar", label: "Sitar", short: "SIT" },
  { key: "sfx", label: "SFX", short: "SFX" },
  { key: "strings", label: "Strings", short: "STR" },
  { key: "audio", label: "Extra Audio", short: "AUX" },
] as const;

const CLASSIC_BUS_KEYS = new Set(["vocals", "drums", "bass", "other", "instrumental", "audio"]);

export type RunStemPreviewItem = {
  name: string;
  bus: string;
  preview_url: string | null;
  integrated_lufs?: number | null;
  rms_dbfs?: number | null;
  peak_dbfs?: number | null;
  duration_sec?: number | null;
  gain_db?: number;
  pan?: number;
  mute?: boolean;
  solo?: boolean;
  invert_phase?: boolean;
};

export type RunStemPreviewResponse = {
  run_id: string;
  mix_url: string | null;
  duration_sec?: number | null;
  integrated_lufs?: number | null;
  true_peak_dbtp?: number | null;
  limiter_engaged?: boolean;
  null_test_residual_db?: number | null;
  bus_count: number;
  stems: RunStemPreviewItem[];
};

function numParam(params: Record<string, unknown>, key: string, fallback: number): number {
  const value = params[key];
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function boolParam(params: Record<string, unknown>, key: string): boolean {
  return params[key] === true;
}

function formatPan(pan: number): string {
  if (Math.abs(pan) < 0.02) return "C";
  const pct = Math.round(Math.abs(pan) * 100);
  return pan < 0 ? `L${pct}` : `R${pct}`;
}

function formatClock(sec: number): string {
  if (!Number.isFinite(sec) || sec < 0) return "0:00";
  const total = Math.floor(sec);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function formatBusLabel(key: string): StemBusDescriptor {
  const known = STEM_MIXER_BUSES.find((item) => item.key === key);
  if (known) return known;
  const label = key
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
  const short = key.replace(/[^a-z0-9]/gi, "").slice(0, 4).toUpperCase() || "BUS";
  return { key, label, short };
}

function isBusModified(params: Record<string, unknown>, key: string): boolean {
  return (
    numParam(params, `${key}_gain_db`, 0) !== 0
    || numParam(params, `${key}_pan`, 0) !== 0
    || boolParam(params, `${key}_mute`)
    || boolParam(params, `${key}_solo`)
    || boolParam(params, `${key}_invert_phase`)
  );
}

export function StemMixerPanel({
  node,
  nodeType,
  inputPorts,
  runId,
  previewStems,
  onParamChange,
  onParamsChange,
}: {
  node: GraphNode;
  nodeType: CatalogNodeType;
  inputPorts?: PortState[];
  runId?: string | null;
  previewStems?: LiveStemSource[];
  onParamsChange?: (nodeId: string, values: Record<string, unknown>) => void;
  onParamChange: (nodeId: string, field: FieldSpec, value: unknown) => void;
}) {
  const fieldMap = useMemo(
    () => new Map((nodeType.fields || []).map((field) => [field.key, field])),
    [nodeType.fields],
  );
  const connectedKeys = useMemo(
    () => new Set((inputPorts || []).filter((port) => port.connected).map((port) => port.key)),
    [inputPorts],
  );

  const [fetchedPreview, setFetchedPreview] = useState<RunStemPreviewResponse | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [showAllBuses, setShowAllBuses] = useState(false);

  const [abMode, setAbMode] = useState<AbMode>("mix");
  const [loudnessMatch, setLoudnessMatch] = useState(true);
  const [engineReady, setEngineReady] = useState(false);
  const [engineLoading, setEngineLoading] = useState(false);
  const [playing, setPlaying] = useState(false);
  const [meters, setMeters] = useState<MeterSnapshot>({
    masterPeak: 0,
    masterPeakDbfs: -120,
    busPeaks: {},
    positionSec: 0,
    durationSec: 0,
    playing: false,
  });

  const engineRef = useRef<WebAudioStemMixerEngine | null>(null);

  // Fetch per-stem URLs and loudness metadata when bound to a run.
  useEffect(() => {
    if (previewStems || !runId) {
      setFetchedPreview(null);
      setPreviewError(null);
      return;
    }
    let cancelled = false;
    setFetchedPreview(null);
    setPreviewError(null);
    const query = node.id ? `?node_id=${encodeURIComponent(node.id)}` : "";
    void fetchJson<RunStemPreviewResponse>(`/api/runs/${encodeURIComponent(runId)}/stem-mixer${query}`)
      .then((payload) => {
        if (!cancelled) setFetchedPreview(payload);
      })
      .catch(() => {
        if (!cancelled) setFetchedPreview(null);
      });
    return () => {
      cancelled = true;
    };
  }, [runId, node.id, previewStems]);

  // Resolve live playable stems (prop override or fetched run stems).
  const liveSources = useMemo<LiveStemSource[]>(() => {
    if (previewStems && previewStems.length > 0) return previewStems;
    if (!fetchedPreview?.stems?.length) return [];
    return fetchedPreview.stems
      .filter(
        (item): item is RunStemPreviewItem & { preview_url: string } =>
          Boolean(item && typeof item.preview_url === "string" && item.preview_url) &&
          (typeof item.name === "string" || typeof item.bus === "string"),
      )
      .map((item) => {
        const uniqueKey = (typeof item.name === "string" && item.name.trim())
          ? item.name.trim()
          : String(item.bus || "").trim();
        return {
          key: uniqueKey,
          label: formatBusLabel(uniqueKey).label,
          previewUrl: item.preview_url,
          integratedLufs: item.integrated_lufs ?? null,
          rmsDbfs: item.rms_dbfs ?? null,
          peakDbfs: item.peak_dbfs ?? null,
          durationSec: item.duration_sec ?? null,
        };
      });
  }, [previewStems, fetchedPreview]);

  const liveSourceByKey = useMemo(
    () => new Map(liveSources.map((src) => [src.key, src])),
    [liveSources],
  );

  // Discover all dynamic N buses: connected ports + live preview stems + modified params + known catalog buses.
  const allBuses = useMemo<StemBusDescriptor[]>(() => {
    const seen = new Set<string>();
    const list: StemBusDescriptor[] = [];
    const add = (key: string) => {
      if (!key || seen.has(key)) return;
      seen.add(key);
      list.push(formatBusLabel(key));
    };
    for (const src of liveSources) add(src.key);
    for (const port of inputPorts || []) {
      if (port.connected) add(port.key);
    }
    for (const bus of STEM_MIXER_BUSES) add(bus.key);
    for (const paramKey of Object.keys(node.params)) {
      const match = paramKey.match(/^([a-z0-9_]+)_(?:gain_db|pan|mute|solo|invert_phase)$/);
      if (match && /^aux_[1-9]\d*$|^audio_(?:[2-9]|[1-9]\d+)$/.test(match[1])) {
        add(match[1]);
      }
    }
    return list;
  }, [liveSources, inputPorts, node.params]);

  const activeLinkedCount = useMemo(
    () => allBuses.filter((b) => connectedKeys.has(b.key) || liveSourceByKey.has(b.key)).length,
    [allBuses, connectedKeys, liveSourceByKey],
  );

  const visibleBuses = useMemo(() => {
    if (showAllBuses) return allBuses;
    if (activeLinkedCount > 0) {
      return allBuses.filter(
        (b) => connectedKeys.has(b.key) || liveSourceByKey.has(b.key) || isBusModified(node.params, b.key),
      );
    }
    return allBuses.filter((b) => CLASSIC_BUS_KEYS.has(b.key) || isBusModified(node.params, b.key));
  }, [allBuses, showAllBuses, activeLinkedCount, connectedKeys, liveSourceByKey, node.params]);

  const busConfigs = useMemo<StemBusConfig[]>(
    () =>
      allBuses.map((bus) => {
        const meta = liveSourceByKey.get(bus.key);
        return {
          key: bus.key,
          gainDb: numParam(node.params, `${bus.key}_gain_db`, 0),
          pan: numParam(node.params, `${bus.key}_pan`, 0),
          mute: boolParam(node.params, `${bus.key}_mute`),
          solo: boolParam(node.params, `${bus.key}_solo`),
          invertPhase: boolParam(node.params, `${bus.key}_invert_phase`),
          integratedLufs: meta?.integratedLufs ?? null,
          rmsDbfs: meta?.rmsDbfs ?? null,
        };
      }),
    [allBuses, liveSourceByKey, node.params],
  );

  const activeBusConfigs = useMemo(
    () => (liveSources.length ? busConfigs.filter((cfg) => liveSourceByKey.has(cfg.key)) : busConfigs),
    [busConfigs, liveSources.length, liveSourceByKey],
  );

  const liveRouting = useMemo(
    () => computeMixRouting(activeBusConfigs, abMode, loudnessMatch),
    [activeBusConfigs, abMode, loudnessMatch],
  );

  const anySolo = activeBusConfigs.some((cfg) => cfg.solo);
  const alignMode = node.params.align_mode === "trim_shortest" ? "trim_shortest" : "pad_longest";

  // Manage WebAudio engine lifecycle & strict unmount cleanup.
  useEffect(() => {
    return () => {
      if (engineRef.current) {
        engineRef.current.dispose();
        engineRef.current = null;
      }
    };
  }, []);

  // Load/update decoded stem buffers whenever liveSources change.
  const liveSignature = useMemo(
    () => liveSources.map((s) => `${s.key}:${s.previewUrl}`).join("|"),
    [liveSources],
  );

  useEffect(() => {
    if (!liveSources.length || !WebAudioStemMixerEngine.isSupported()) {
      engineRef.current?.clearStems();
      setEngineReady(false);
      setEngineLoading(false);
      setPlaying(false);
      setMeters((prev) => ({ ...prev, playing: false, positionSec: 0, durationSec: 0, masterPeak: 0, busPeaks: {} }));
      return;
    }
    let cancelled = false;
    if (!engineRef.current) {
      engineRef.current = new WebAudioStemMixerEngine();
    }
    const engine = engineRef.current;
    setEngineLoading(true);
    setPreviewError(null);
    void engine
      .loadStems(liveSources, alignMode)
      .then(({ loadedKeys, durationSec }) => {
        if (cancelled) return;
        setEngineLoading(false);
        setEngineReady(loadedKeys.length > 0);
        setPlaying(false);
        setMeters((prev) => ({ ...prev, playing: false, durationSec }));
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setEngineLoading(false);
        setEngineReady(false);
        setPlaying(false);
        setPreviewError(err instanceof Error ? err.message : "Failed to load stems for live preview.");
      });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [liveSignature]);

  useEffect(() => {
    const engine = engineRef.current;
    if (!engine || !engineReady) return;
    const nextDuration = engine.setAlignMode(alignMode);
    setMeters((prev) => ({ ...prev, durationSec: nextDuration }));
  }, [alignMode, engineReady]);

  // Push parameter + A/B changes directly to WebAudio nodes (< 5 ms, zero server requests).
  useEffect(() => {
    engineRef.current?.applyParams(activeBusConfigs, abMode, loudnessMatch);
  }, [activeBusConfigs, abMode, loudnessMatch]);

  // Animate peak meters & playback clock while playing.
  useEffect(() => {
    if (!playing) return;
    let rafId = 0;
    const tick = () => {
      const snap = engineRef.current?.readMeters();
      if (snap) {
        setMeters(snap);
        if (!snap.playing) {
          setPlaying(false);
          return;
        }
      }
      rafId = window.requestAnimationFrame(tick);
    };
    rafId = window.requestAnimationFrame(tick);
    return () => {
      window.cancelAnimationFrame(rafId);
    };
  }, [playing]);

  const setKey = (key: string, value: unknown) => {
    const field = fieldMap.get(key) || {
      key,
      label: key,
      kind: typeof value === "boolean" ? "boolean" : "number",
      default: value,
    };
    onParamChange(node.id, field, value);
  };

  const toggleBus = (key: string, mode: "mute" | "solo") => {
    const next = !boolParam(node.params, `${key}_${mode}`);
    const opposite = `${key}_${mode === "mute" ? "solo" : "mute"}`;
    if (next && boolParam(node.params, opposite)) {
      if (onParamsChange) return onParamsChange(node.id, { [opposite]: false, [`${key}_${mode}`]: true });
      setKey(opposite, false);
    }
    setKey(`${key}_${mode}`, next);
  };

  const resetMix = () => {
    for (const bus of visibleBuses) {
      setKey(`${bus.key}_gain_db`, 0);
      setKey(`${bus.key}_pan`, 0);
      setKey(`${bus.key}_mute`, false);
      setKey(`${bus.key}_solo`, false);
      setKey(`${bus.key}_invert_phase`, false);
    }
  };

  const togglePlay = async () => {
    const engine = engineRef.current;
    if (!engine || !engineReady) return;
    if (playing) {
      const pos = engine.pause();
      setPlaying(false);
      setMeters((prev) => ({ ...prev, playing: false, positionSec: pos, masterPeak: 0, busPeaks: {} }));
    } else {
      await engine.play(undefined, () => {
        setPlaying(false);
        setMeters((prev) => ({ ...prev, playing: false, positionSec: 0, masterPeak: 0, busPeaks: {} }));
      });
      setPlaying(true);
    }
  };

  const handleStop = () => {
    engineRef.current?.stop();
    setPlaying(false);
    setMeters((prev) => ({ ...prev, playing: false, positionSec: 0, masterPeak: 0, busPeaks: {} }));
  };

  const handleSeek = (nextSec: number) => {
    void engineRef.current?.seek(nextSec);
    setMeters((prev) => ({ ...prev, positionSec: nextSec }));
  };

  const hiddenBusCount = Math.max(0, allBuses.length - visibleBuses.length);

  return (
    <section className="inspector-widget stem-mixer-console" aria-label="Stem mixer console">
      <div className="stem-mixer-head">
        <h4>
          Stem Mixer Console
          <span className="stem-bus-tag">{visibleBuses.length} ch</span>
        </h4>
        <div className="stem-mixer-head-actions">
          {hiddenBusCount > 0 || showAllBuses ? (
            <button
              type="button"
              className="stem-mixer-reset"
              aria-pressed={showAllBuses}
              onClick={() => setShowAllBuses((v) => !v)}
            >
              {showAllBuses ? "Active only" : `All ${allBuses.length}`}
            </button>
          ) : null}
          <button type="button" className="stem-mixer-reset" onClick={resetMix}>
            Reset buses
          </button>
        </div>
      </div>

      {liveSources.length > 0 ? (
        <div className="stem-mixer-transport" aria-label="Live WebAudio stem preview">
          <div className="stem-mixer-transport-row">
            <button
              type="button"
              className="stem-mixer-play-btn"
              disabled={!engineReady || engineLoading}
              aria-label={playing ? "Pause live stem mix" : "Play live stem mix"}
              onClick={() => void togglePlay()}
            >
              {engineLoading ? "Loading…" : playing ? "Pause" : "Play Live"}
            </button>
            <button
              type="button"
              className="stem-mixer-reset"
              disabled={!engineReady}
              aria-label="Stop live stem mix"
              onClick={handleStop}
            >
              Stop
            </button>
            <div className="stem-mixer-ab" role="group" aria-label="A/B mix comparison">
              <button
                type="button"
                className={`stem-bus-toggle ${abMode === "mix" ? "stem-bus-toggle--solo active" : ""}`}
                aria-pressed={abMode === "mix"}
                onClick={() => setAbMode("mix")}
              >
                Mix
              </button>
              <button
                type="button"
                className={`stem-bus-toggle ${abMode === "original" ? "stem-bus-toggle--solo active" : ""}`}
                aria-pressed={abMode === "original"}
                onClick={() => setAbMode("original")}
              >
                Original
              </button>
            </div>
            <label className="stem-mixer-match-toggle" title="Match perceived loudness when comparing Original vs Mix">
              <input
                type="checkbox"
                checked={loudnessMatch}
                onChange={(e) => setLoudnessMatch(e.currentTarget.checked)}
              />
              <span>
                Match
                {loudnessMatch && abMode === "original" && Math.abs(liveRouting.abCompensationDb) >= 0.05
                  ? ` ${liveRouting.abCompensationDb > 0 ? "+" : ""}${liveRouting.abCompensationDb.toFixed(1)} dB`
                  : ""}
              </span>
            </label>
          </div>
          <div className="stem-mixer-timeline-row">
            <span className="stem-mixer-clock">{formatClock(meters.positionSec)}</span>
            <input
              type="range"
              className="stem-mixer-seek"
              min={0}
              max={Math.max(meters.durationSec, 0.1)}
              step={0.05}
              value={Math.min(meters.positionSec, Math.max(meters.durationSec, 0.1))}
              disabled={!engineReady}
              aria-label="Live preview position"
              onChange={(e) => handleSeek(Number(e.currentTarget.value))}
            />
            <span className="stem-mixer-clock">{formatClock(meters.durationSec)}</span>
          </div>
          <div className="stem-meter-row" aria-label="Master output peak">
            <span className="stem-meter-label">Master</span>
            <div className="stem-meter-track">
              <div
                className={`stem-meter-fill ${meters.masterPeak > 0.92 ? "stem-meter-fill--hot" : ""}`}
                style={{ width: `${Math.round(meters.masterPeak * 100)}%` }}
              />
            </div>
            <span className="stem-meter-db">
              {playing ? `${meters.masterPeakDbfs.toFixed(1)} dB` : (
                typeof fetchedPreview?.integrated_lufs === "number"
                  ? `${fetchedPreview.integrated_lufs.toFixed(1)} LUFS`
                  : "—"
              )}
            </span>
          </div>
          {previewError ? <small role="alert" className="stem-mixer-error">{previewError}</small> : null}
        </div>
      ) : null}

      <div className="stem-mixer-buses">
        {visibleBuses.map((bus) => {
          const gain = numParam(node.params, `${bus.key}_gain_db`, 0);
          const pan = numParam(node.params, `${bus.key}_pan`, 0);
          const mute = boolParam(node.params, `${bus.key}_mute`);
          const solo = boolParam(node.params, `${bus.key}_solo`);
          const invertPhase = boolParam(node.params, `${bus.key}_invert_phase`);
          const active = abMode === "original" ? true : (anySolo ? solo : !mute);
          const connected = connectedKeys.has(bus.key) || liveSourceByKey.has(bus.key);
          const busColor = stemPortColors[bus.key] || "#a8b890";
          const stemMeta = liveSourceByKey.get(bus.key);
          const busPeak = meters.busPeaks[bus.key] ?? 0;

          return (
            <div
              key={bus.key}
              className={[
                "stem-bus-row",
                connected ? "stem-bus-row--connected" : "",
                !active ? "stem-bus-row--inactive" : "",
              ].filter(Boolean).join(" ")}
              style={{ "--bus-color": busColor } as CSSProperties}
            >
              <div className="stem-bus-top">
                <span className="stem-bus-title">
                  <span className="stem-bus-dot" aria-hidden="true" />
                  {bus.label}
                  {connected ? <span className="stem-bus-tag">linked</span> : null}
                  {typeof stemMeta?.integratedLufs === "number" ? (
                    <span className="stem-bus-tag">{stemMeta.integratedLufs.toFixed(1)} LUFS</span>
                  ) : null}
                </span>
                <div className="stem-bus-actions">
                  <button
                    type="button"
                    className={`stem-bus-toggle stem-bus-toggle--phase ${invertPhase ? "active" : ""}`}
                    aria-pressed={invertPhase}
                    aria-label={`Invert phase ${bus.label}`}
                    title="Invert polarity (180°)"
                    onClick={() => setKey(`${bus.key}_invert_phase`, !invertPhase)}
                  >
                    Ø
                  </button>
                  <button
                    type="button"
                    className={`stem-bus-toggle stem-bus-toggle--mute ${mute ? "active" : ""}`}
                    aria-pressed={mute}
                    aria-label={`Mute ${bus.label}`}
                    onClick={() => toggleBus(bus.key, "mute")}
                  >
                    M
                  </button>
                  <button
                    type="button"
                    className={`stem-bus-toggle stem-bus-toggle--solo ${solo ? "active" : ""}`}
                    aria-pressed={solo}
                    aria-label={`Solo ${bus.label}`}
                    onClick={() => toggleBus(bus.key, "solo")}
                  >
                    S
                  </button>
                </div>
              </div>
              {liveSourceByKey.has(bus.key) ? (
                <div className="stem-meter-track stem-meter-track--slim" aria-label={`${bus.label} peak level`}>
                  <div
                    className={`stem-meter-fill ${busPeak > 0.92 ? "stem-meter-fill--hot" : ""}`}
                    style={{ width: `${Math.round(busPeak * 100)}%` }}
                  />
                </div>
              ) : null}
              <div className="stem-bus-sliders">
                <label className="stem-bus-slider">
                  <span className="stem-bus-slider-head">
                    <span>Gain</span>
                    <span>{gain > 0 ? `+${gain.toFixed(1)}` : gain.toFixed(1)} dB</span>
                  </span>
                  <input
                    type="range"
                    min={-48}
                    max={12}
                    step={0.5}
                    value={gain}
                    aria-label={`${bus.label} gain dB`}
                    onChange={(event) => setKey(`${bus.key}_gain_db`, Number(event.currentTarget.value))}
                  />
                </label>
                <label className="stem-bus-slider">
                  <span className="stem-bus-slider-head">
                    <span>Pan</span>
                    <span>{formatPan(pan)}</span>
                  </span>
                  <input
                    type="range"
                    min={-1}
                    max={1}
                    step={0.05}
                    value={pan}
                    aria-label={`${bus.label} pan`}
                    onChange={(event) => setKey(`${bus.key}_pan`, Number(event.currentTarget.value))}
                  />
                </label>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
