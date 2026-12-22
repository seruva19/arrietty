import { useEffect, useRef, useState } from "react";
import type { ArriettyNodeData } from "./ArriettyNode";
import { AudioVisualMonitor } from "./AudioVisualMonitor";
import { AudioWaveform } from "./SampleReviewControls";
import type { BoundRunArtifact } from "./studio-types";
import { artifactUrl, formatTime, useSampleWaveform } from "./useSampleWaveform";

function TakePlayer({ sample }: { sample: BoundRunArtifact }) {
  const ref = useRef<HTMLAudioElement>(null);
  const wave = useSampleWaveform(sample);
  const [mediaDuration, setMediaDuration] = useState(0);
  const [position, setPosition] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [error, setError] = useState(false);
  const [showVisual, setShowVisual] = useState(false);
  const duration = mediaDuration || wave?.duration || 0;
  useEffect(() => {
    const audio = ref.current;
    return () => audio?.pause();
  }, []);

  const seek = (seconds: number) => {
    if (ref.current) ref.current.currentTime = seconds;
    setPosition(seconds);
  };

  return (
    <>
      <audio ref={ref} preload="metadata" src={artifactUrl(sample.run_id, sample.artifact_id)}
        onDurationChange={({ currentTarget }) => {
          if (Number.isFinite(currentTarget.duration)) setMediaDuration(currentTarget.duration);
        }}
        onTimeUpdate={({ currentTarget }) => setPosition(currentTarget.currentTime)}
        onPlaying={() => setPlaying(true)} onPause={() => setPlaying(false)}
        onEnded={() => setPlaying(false)} onError={() => setError(true)} />
      <div className="node-audio-row">
        <button type="button" onClick={async () => {
          const audio = ref.current;
          if (!audio) return;
          if (playing) return audio.pause();
          setError(false);
          try { await audio.play(); } catch (err) {
            if (!(err instanceof DOMException && err.name === "AbortError")) setError(true);
          }
        }}>{playing ? "Pause" : "Play"}</button>
        <span role="status" title={sample.name}>{error ? "Playback failed" : "Ready"}</span>
        <time>{formatTime(position)} / {duration ? formatTime(duration) : "–:––"}</time>
        <button
          type="button"
          className="node-audio-spec-toggle"
          aria-pressed={showVisual}
          title="Toggle mel-spectrogram & LUFS monitor"
          onClick={() => setShowVisual((v) => !v)}
        >
          {showVisual ? "Wave" : "Mel"}
        </button>
      </div>
      {showVisual ? (
        <AudioVisualMonitor
          sample={sample}
          position={position}
          duration={duration}
          defaultMode="both"
          compact
          onSeek={seek}
          label="Canvas audio monitor"
        />
      ) : (
        <AudioWaveform label="Output" position={position} duration={duration} peaks={wave?.peaks ?? null}
          placeholder={wave?.status === "unavailable" ? "Waveform unavailable" : "Loading waveform…"}
          onSeek={seek} />
      )}
    </>
  );
}

export function OutputAudio({ data }: { data: ArriettyNodeData }) {
  const running = Boolean(data.comparisonRunning || data.runActive);
  const sample = data.comparisonSamples?.find((item) => /[/\\]lora[/\\]/i.test(item.relative_path))
    ?? data.comparisonSamples?.[0];
  const progress = data.outputProgress;
  const status = running ? data.runStageLabel || "Running" : data.outputMessage || "Idle · awaiting run";
  return (
    <div className="node-audio nodrag nopan" onClick={(event) => event.stopPropagation()}>
      {sample && !running ? (
        <TakePlayer key={JSON.stringify([sample.run_id, sample.artifact_id, sample.modified_at, sample.size_bytes])} sample={sample} />
      ) : (
        <>
          <div className="node-audio-row">
            <button type="button" disabled>Play</button>
            <span role="status" title={status}>{status}</span>
            {running ? progress !== undefined && <span>{progress}%</span>
              : data.targetDuration ? <time>Target {formatTime(data.targetDuration)}</time> : null}
          </div>
          {running ? <progress aria-label="Generation progress" value={progress} max={100} />
            : <div className="node-audio-ruler" aria-hidden="true" />}
        </>
      )}
    </div>
  );
}
