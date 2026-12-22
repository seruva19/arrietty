import type { ReviewValue, SampleReviewView } from "./studio-types";

/** Absolute peak envelope, shared by both controls for the selected decoded audio. */
export function audioWaveformPeaks(audio: Pick<AudioBuffer, "length" | "numberOfChannels" | "getChannelData">, count = 42): number[] {
  const channels = Array.from({ length: audio.numberOfChannels }, (_, index) => audio.getChannelData(index));
  return Array.from({ length: count }, (_, index) => {
    const start = Math.floor(index * audio.length / count);
    const end = Math.min(audio.length, Math.max(start + 1, Math.floor((index + 1) * audio.length / count)));
    let peak = 0;
    for (const channel of channels) {
      for (let i = start; i < end; i += 1) {
        const value = Math.abs(channel[i]);
        if (Number.isFinite(value)) peak = Math.max(peak, Math.min(value, 1));
      }
    }
    return peak;
  });
}

export function AudioWaveform({ position, duration, peaks, placeholder, onSeek, label }: {
  position: number;
  duration: number;
  peaks: number[] | null;
  placeholder: string;
  onSeek: (position: number) => void;
  label: string;
}) {
  const seekable = Number.isFinite(duration) && duration > 0;
  const progress = seekable && Number.isFinite(position) ? Math.max(0, Math.min(position / duration, 1)) : 0;
  return (
    <button
      type="button"
      className="audio-waveform"
      aria-label={`${label} playhead`}
      disabled={!seekable}
      aria-description="Use the arrow keys to seek by five seconds, Home for start, or End for finish."
      onKeyDown={(event) => {
        const offsets: Record<string, number> = {
          ArrowLeft: position - 5, ArrowDown: position - 5,
          ArrowRight: position + 5, ArrowUp: position + 5, Home: 0, End: duration,
        };
        const target = offsets[event.key];
        if (!seekable || target === undefined) return;
        event.preventDefault();
        event.stopPropagation();
        onSeek(Math.max(0, Math.min(target, duration)));
      }}
      onClick={(event) => {
        event.stopPropagation();
        const bounds = event.currentTarget.getBoundingClientRect();
        if (event.detail === 0 && event.clientX === 0) return;
        if (!seekable || bounds.width <= 0) return;
        const fraction = Math.max(0, Math.min((event.clientX - bounds.left) / bounds.width, 1));
        onSeek(fraction * duration);
      }}
    >
      {peaks ? peaks.map((peak, index) => (
        <i key={index} className={index / peaks.length <= progress ? "played" : ""} style={{ height: `${peak * 100}%` }} />
      )) : <span className="audio-waveform-status">{placeholder}</span>}
    </button>
  );
}

/** A legacy storageKey alone cannot safely identify a run artifact. */
export function SampleRating({ state, onRate, onBest, onRetry }: {
  state?: SampleReviewView;
  onRate?: (value: ReviewValue) => void;
  onBest?: () => void;
  onRetry?: () => void;
  storageKey?: string;
}) {
  const rating = state?.rating ?? 0;
  const best = state?.best ?? false;
  const problem = state?.error || (!state ? "Review identity unavailable." : null);
  const disabled = !state || !state.available || state.loading || state.saving;
  const message = problem || (state?.loading ? "Loading review…" : state?.saving ? "Saving review…" : "Review ready");
  return (
    <div className="sample-rating nodrag" onClick={(event) => event.stopPropagation()}>
      <div className="sample-rating-stars">
        {([1, 2, 3, 4, 5] as const).map((value) => (
          <button key={value} type="button" className={value <= rating ? "active" : ""}
            disabled={disabled || !onRate} aria-pressed={value <= rating}
            onClick={() => onRate?.(value)} aria-label={`Rate ${value} of 5`}>★</button>
        ))}
      </div>
      <button type="button" className="sample-rating-action" disabled={disabled || !onRate || rating === 0} onClick={() => onRate?.(null)}>Clear rating</button>
      <button type="button" className={`sample-rating-action sample-best ${best ? "active" : ""}`}
        disabled={disabled || !onBest} aria-pressed={best} onClick={() => onBest?.()}>
        {best ? "Best ✓" : "Mark best"}
      </button>
      <span className="sample-rating-status" role={problem ? "alert" : "status"} aria-live="polite">{message}</span>
      {problem && onRetry ? <button type="button" className="sample-rating-action" onClick={onRetry}>Reload review</button> : null}
    </div>
  );
}
