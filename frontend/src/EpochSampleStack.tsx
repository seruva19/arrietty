import { useEffect, useMemo, useRef, useState } from "react";
import { CustomSelect } from "./CustomSelect";
import { PairedAudioPlayers } from "./PairedAudioPlayers";
import type { BoundRunArtifact } from "./studio-types";
import { AudioWaveform, SampleRating } from "./SampleReviewControls";
import { artifactUrl, formatTime, useSampleWaveform } from "./useSampleWaveform";
import { useSampleReviews } from "./useSampleReviews";

type EpochSampleStackProps = { samples: BoundRunArtifact[]; compact?: boolean };

const AUDIO_EXTENSIONS = [".wav", ".flac", ".mp3", ".ogg", ".m4a"];

function isAudioSample(sample: BoundRunArtifact) {
  return AUDIO_EXTENSIONS.some((extension) => sample.name.toLowerCase().endsWith(extension));
}

function artifactKey(sample: BoundRunArtifact) {
  return JSON.stringify([sample.run_id, sample.artifact_id]);
}

function comparisonIdentity(sample: BoundRunArtifact) {
  const segments = sample.relative_path.replaceAll("\\", "/").split("/");
  const index = segments.findIndex((part, i) =>
    part.toLowerCase() === "comparison" && ["base", "lora"].includes(segments[i + 1]?.toLowerCase()));
  if (index < 0 || !segments[index + 2]) return null;
  const role = segments[index + 1].toLowerCase() as "base" | "lora";
  segments.splice(index + 1, 1);
  return { role, key: JSON.stringify([sample.run_id, segments, sample.epoch ?? null, sample.step ?? null]) };
}

function sampleLabel(sample: BoundRunArtifact) {
  const role = comparisonIdentity(sample)?.role;
  const comparison = role === "base" ? "Base model" : role === "lora" ? "Trained" : null;
  if (sample.sweep_label) return [sample.sweep_label, comparison, sample.name].filter(Boolean).join(" · ");
  const marker = sample.epoch !== null && sample.epoch !== undefined
    ? `Epoch ${sample.epoch}`
    : sample.step !== null && sample.step !== undefined
      ? `Step ${sample.step}`
      : "Final sample";
  return comparison || `${sample.run_label} · ${marker} · ${sample.name}`;
}

function sweepTrack(sample: BoundRunArtifact) {
  return {
    label: artifactKey(sample), displayName: sampleLabel(sample),
    content_url: artifactUrl(sample.run_id, sample.artifact_id),
  };
}

function sweepMediaPath(sample: BoundRunArtifact) {
  const parts = sample.relative_path.replaceAll("\\", "/").split("/");
  const point = parts.indexOf(sample.sweep_id || "");
  return parts.slice(point + 1).join("/");
}

function alignedSweepTargets(selected: BoundRunArtifact, samples: BoundRunArtifact[]) {
  const role = comparisonIdentity(selected)?.role;
  const byPoint = new Map<string, BoundRunArtifact[]>();
  for (const sample of samples) {
    if (sample.run_id !== selected.run_id || !sample.sweep_id || !isAudioSample(sample)
        || comparisonIdentity(sample)?.role !== role) continue;
    const point = byPoint.get(sample.sweep_id) || [];
    point.push(sample);
    byPoint.set(sample.sweep_id, point);
  }
  const selectedPoint = byPoint.get(selected.sweep_id || "") || [];
  const mediaPath = sweepMediaPath(selected);
  return Array.from(byPoint).flatMap(([point, candidates]) => {
    if (point === selected.sweep_id) return [];
    if (candidates.length === 1 && selectedPoint.length === 1) return candidates;
    const matches = candidates.filter((sample) => sweepMediaPath(sample) === mediaPath);
    return matches.length === 1 ? matches : [];
  });
}

function isReviewableSample(sample: BoundRunArtifact) {
  const path = sample.relative_path.toLowerCase().replaceAll("\\", "/");
  const segments = path.split("/");
  const name = segments.at(-1) || "";
  return !segments.some((segment) => ["recons", "vocoder", "stems", "stage1", "stage2"].includes(segment))
    && !["itrack.mp3", "vtrack.mp3"].includes(name);
}

export function EpochSampleStack({ samples, compact = false }: EpochSampleStackProps) {
  const ordered = useMemo(
    () => samples.filter(isReviewableSample).sort((left, right) =>
      (left.epoch ?? Number.MAX_SAFE_INTEGER) - (right.epoch ?? Number.MAX_SAFE_INTEGER) ||
      (left.step ?? Number.MAX_SAFE_INTEGER) - (right.step ?? Number.MAX_SAFE_INTEGER) ||
      (left.sweep_id || "").localeCompare(right.sweep_id || "") ||
      left.name.localeCompare(right.name)),
    [samples],
  );
  const reviews = useSampleReviews(ordered);
  const [selectedKey, setSelectedKey] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<"list" | "gallery">("list");
  const [sweepTargetKey, setSweepTargetKey] = useState("");
  const [playbackError, setPlaybackError] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);
  const [soloKey, setSoloKey] = useState<string | null>(null);
  const [sampleDurations, setSampleDurations] = useState<Record<string, number>>({});
  const [samplePositions, setSamplePositions] = useState<Record<string, number>>({});
  const [position, setPosition] = useState(0);
  const [syncEnabled, setSyncEnabled] = useState(true);
  const audioRefs = useRef(new Map<string, HTMLAudioElement>());
  const playbackGeneration = useRef(0);
  const audioRefCallbacks = useRef(new Map<string, (element: HTMLAudioElement | null) => void>());
  const audioRef = (key: string) => {
    let callback = audioRefCallbacks.current.get(key);
    if (!callback) {
      callback = (element) => {
        if (element) audioRefs.current.set(key, element);
        else {
          audioRefs.current.get(key)?.pause();
          audioRefs.current.delete(key);
        }
      };
      audioRefCallbacks.current.set(key, callback);
    }
    return callback;
  };
  const selectedSample = ordered.find((sample) => artifactKey(sample) === selectedKey) || null;
  const sweepTargets = selectedSample?.sweep_id && isAudioSample(selectedSample)
    ? alignedSweepTargets(selectedSample, ordered)
    : [];
  const sweepTarget = sweepTargets.find((sample) => artifactKey(sample) === sweepTargetKey);
  const selectedHasAudio = Boolean(selectedSample && isAudioSample(selectedSample));
  const selectedDuration = selectedKey ? sampleDurations[selectedKey] || 0 : 0;
  const selectedWaveform = useSampleWaveform(selectedHasAudio ? selectedSample : null);

  useEffect(() => {
    playbackGeneration.current += 1;
    audioRefs.current.forEach((audio) => audio.pause());
    const keys = new Set(ordered.map(artifactKey));
    audioRefCallbacks.current.forEach((_callback, key) => {
      if (!keys.has(key)) audioRefCallbacks.current.delete(key);
    });
    setSelectedKey((previous) => previous && keys.has(previous) ? previous : ordered[0] ? artifactKey(ordered[0]) : null);
    setPlaying(false);
    setPlaybackError(null);
    setSoloKey(null);
    setPosition(0);
    setSampleDurations({});
    setSamplePositions({});
  }, [JSON.stringify(ordered.map((sample) => [sample.run_id, sample.artifact_id]))]);

  const waveformPlaceholder = selectedWaveform?.status === "loading" ? "Loading waveform…" : "Waveform unavailable";

  const activeAudio = () => {
    const audio = selectedKey ? audioRefs.current.get(selectedKey) : null;
    return audio ? [audio] : [];
  };

  const playAudio = async (audio: HTMLAudioElement, solo: string | null) => {
    const generation = ++playbackGeneration.current;
    setPlaybackError(null);
    try {
      await audio.play();
      if (generation !== playbackGeneration.current) return;
      setPlaying(true);
      setSoloKey(solo);
    } catch {
      if (generation !== playbackGeneration.current) return;
      setPlaying(false);
      setSoloKey(null);
      setPlaybackError("Could not play this sample. Press Play to retry.");
    }
  };

  const togglePlayback = async () => {
    const [audio] = activeAudio();
    if (!audio) return;
    if (playing) {
      playbackGeneration.current += 1;
      audio.pause();
      setPlaying(false);
      setSoloKey(null);
      return;
    }
    audio.currentTime = position;
    await playAudio(audio, null);
  };

  const toggleSample = async (key: string) => {
    const audio = audioRefs.current.get(key);
    if (!audio) return;
    if (playing && soloKey === key) {
      audio.pause();
      setPlaying(false);
      setSoloKey(null);
      return;
    }
    audioRefs.current.forEach((candidate) => candidate.pause());
    setSelectedKey(key);
    const savedPosition = samplePositions[key] || 0;
    audio.currentTime = Math.min(savedPosition, audio.duration || savedPosition);
    await playAudio(audio, key);
  };

  const selectSample = async (key: string, seekTo?: number) => {
    if (selectedKey === key) return;
    playbackGeneration.current += 1;
    audioRefs.current.forEach((audio) => audio.pause());
    setPlaybackError(null);
    setSelectedKey(key);
    const requestedPosition = seekTo ?? (syncEnabled ? position : samplePositions[key] || 0);
    const nextDuration = sampleDurations[key] || 0;
    const nextPosition = Number.isFinite(requestedPosition) && nextDuration > 0
      ? Math.max(0, Math.min(requestedPosition, nextDuration)) : 0;
    setPosition(nextPosition);
    const audio = audioRefs.current.get(key);
    if (audio) audio.currentTime = nextPosition;
    if (playing && audio) await playAudio(audio, key);
    else {
      setPlaying(false);
      setSoloKey(null);
    }
  };

  const currentComparison = selectedSample ? comparisonIdentity(selectedSample) : null;
  const findSide = (role: "base" | "lora") => {
    if (!currentComparison) return null;
    const matches = ordered.filter((sample) => {
      const identity = comparisonIdentity(sample);
      return isAudioSample(sample) && identity?.key === currentComparison.key && identity.role === role;
    });
    return matches.length === 1 ? matches[0] : null;
  };
  const baseSide = findSide("base");
  const trainedSide = findSide("lora");
  const selectSide = (side: BoundRunArtifact | null) => {
    if (side) void selectSample(artifactKey(side), position);
  };

  const seek = (next: number) => {
    const bounded = Number.isFinite(next) && selectedDuration > 0 ? Math.max(0, Math.min(next, selectedDuration)) : 0;
    setPosition(bounded);
    activeAudio().forEach((audio) => { audio.currentTime = bounded; });
  };

  if (!ordered.length) {
    return <div className="review-empty">No audio samples are indexed for this run.</div>;
  }

  const visibleSamples = compact && selectedKey
    ? ordered.filter((sample) => artifactKey(sample) === selectedKey)
    : ordered;

  return (
    <div className="sample-stack">
      <div className="sample-master-controls">
        <button type="button" onClick={() => void togglePlayback()} disabled={!selectedHasAudio || Boolean(sweepTarget)}>
          {playing ? "Pause selected" : "Play selected"}
        </button>
        <AudioWaveform
          position={position}
          duration={selectedDuration}
          peaks={selectedWaveform?.peaks || null}
          placeholder={waveformPlaceholder}
          label="Selected sample"
          onSeek={seek}
        />
        <span>{formatTime(position)}</span>
      </div>
      {playbackError ? <p role="alert" className="review-error">{playbackError}</p> : null}
      {selectedSample && sweepTargets.length ? (
        <label className="sample-picker">
          <span>Compare sweep point</span>
          <CustomSelect label="Compare sweep point" value={sweepTarget ? sweepTargetKey : ""} onChange={(value) => {
            playbackGeneration.current += 1;
            audioRefs.current.forEach((audio) => audio.pause());
            setPlaying(false);
            setSoloKey(null);
            setSweepTargetKey(value);
          }} options={[{ value: "", label: "Choose sweep point" }, ...sweepTargets.map((sample) => ({
            value: artifactKey(sample), label: sampleLabel(sample),
          }))]} />
        </label>
      ) : null}
      {selectedSample && sweepTarget ? <PairedAudioPlayers sweepTracks={[sweepTrack(selectedSample), sweepTrack(sweepTarget)]} /> : null}
      <div className="sample-ab-controls" role="group" aria-label="A/B listening controls">
        <button type="button" onClick={() => selectSide(baseSide)} disabled={!baseSide}>A · Base</button>
        <button type="button" onClick={() => selectSide(trainedSide)} disabled={!trainedSide}>B · Trained</button>
        <button type="button" className="primary" onClick={() => selectSide(currentComparison?.role === "base" ? trainedSide : baseSide)} disabled={!baseSide || !trainedSide}>A/B</button>
        <button type="button" className={syncEnabled ? "active" : ""} onClick={() => setSyncEnabled((enabled) => !enabled)}>Sync {syncEnabled ? "on" : "off"}</button>
      </div>
      <p className="review-hint">Choose Base or Trained. A/B uses matching files from this run and keeps the current playhead. Reviews are shared in this project on this machine.</p>
      {currentComparison && (!baseSide || !trainedSide) ? <p className="review-hint">No unambiguous counterpart for this sample.</p> : null}
      {compact && ordered.length > 1 ? (
        <label className="sample-picker">
          <span>Audio checkpoint</span>
          <CustomSelect label="Audio checkpoint" value={selectedKey || ""} onChange={(value) => void selectSample(value)} options={ordered.map((sample) => ({
            value: artifactKey(sample), label: sampleLabel(sample),
          }))} />
        </label>
      ) : null}
      <div className="sample-gallery-toggle" role="group" aria-label="Sample view mode">
        <button type="button" aria-pressed={viewMode === "list"} className={`drawer-btn nodrag ${viewMode === "list" ? "active" : ""}`} onClick={() => setViewMode("list")}>List</button>
        <button type="button" aria-pressed={viewMode === "gallery"} className={`drawer-btn nodrag ${viewMode === "gallery" ? "active" : ""}`} onClick={() => setViewMode("gallery")}>Gallery</button>
      </div>
      <div className={viewMode === "gallery" ? "sample-stack-gallery" : "sample-stack-list"}>
        {visibleSamples.map((sample) => {
          const key = artifactKey(sample);
          const checked = selectedKey === key;
          const audioSample = isAudioSample(sample);
          return (
            <div
              key={key}
              className={`sample-row ${checked ? "active" : ""}`}
              onClick={() => void selectSample(key)}
            >
              <span className="sample-ab-badge" aria-hidden="true">
                {sample.relative_path.toLowerCase().includes("comparison/base/") ? "A" : "B"}
              </span>
              <span className="sample-row-label" title={sample.relative_path}>
                {sampleLabel(sample)}
                {comparisonIdentity(sample) ? <small>{sample.run_label} / {sample.name}</small> : null}
              </span>
              <SampleRating state={reviews.view(sample)} onRate={(value) => void reviews.rate(sample, value)}
                onBest={() => void reviews.markBest(sample)} onRetry={reviews.reload} />
              {audioSample ? <>
                <div className="sample-player nodrag nowheel">
                  <button
                    type="button"
                    className="sample-play-button"
                    disabled={Boolean(sweepTarget)}
                    onClick={(event) => {
                      event.preventDefault();
                      event.stopPropagation();
                      void toggleSample(key);
                    }}
                    aria-label={`${playing && soloKey === key ? "Pause" : "Play"} ${sampleLabel(sample)}`}
                  >
                    <span className={playing && soloKey === key ? "pause-icon" : "play-icon"} />
                  </button>
                  <AudioWaveform
                    position={samplePositions[key] || 0}
                    duration={sampleDurations[key] || 0}
                    peaks={checked ? selectedWaveform?.peaks || null : null}
                    placeholder={checked ? waveformPlaceholder : "Select to view waveform"}
                    label={sampleLabel(sample)}
                    onSeek={(next) => {
                      const audio = audioRefs.current.get(key);
                      if (audio) audio.currentTime = next;
                      setSamplePositions((current) => ({ ...current, [key]: next }));
                      if (selectedKey === key) setPosition(next);
                      else void selectSample(key, next);
                    }}
                  />
                  <span className="sample-player-time">
                    {formatTime(samplePositions[key] || 0)} <i>/</i> {formatTime(sampleDurations[key] || 0)}
                  </span>
                </div>
                <audio
                  ref={audioRef(key)}
                  src={artifactUrl(sample.run_id, sample.artifact_id)}
                  preload="metadata"
                  onLoadedMetadata={(event) => {
                    const duration = event.currentTarget.duration;
                    const loadedDuration = Number.isFinite(duration) && duration > 0 ? duration : 0;
                    setSampleDurations((current) => ({ ...current, [key]: loadedDuration }));
                    if (selectedKey === key) setPosition((current) => Number.isFinite(current) ? Math.max(0, Math.min(current, loadedDuration)) : 0);
                  }}
                  onTimeUpdate={(event) => {
                    const next = event.currentTarget.currentTime;
                    setSamplePositions((current) => ({ ...current, [key]: next }));
                    if (selectedKey === key) setPosition(next);
                  }}
                  onEnded={() => {
                    setPlaying(false);
                    setSoloKey(null);
                  }}
                />
              </> : (
                <a
                  className="drawer-btn nodrag"
                  href={artifactUrl(sample.run_id, sample.artifact_id)}
                  download={sample.name}
                  onClick={(event) => event.stopPropagation()}
                >Download {sample.name}</a>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
