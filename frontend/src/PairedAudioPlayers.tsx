import { useEffect, useRef, useState } from 'react';
import type { AudibleDeltaReport, PairedAssignment } from './studio-paired-review-requests';

type BlindAudioPlayersProps = {
  assignment: PairedAssignment;
  orderedLabels: readonly [string, string];
  onChoose: (label: string) => void;
  disabled?: boolean;
  lufsMatch?: boolean;
  onToggleLufsMatch?: (next: boolean) => void;
  audibleDelta?: AudibleDeltaReport | null;
};

type AudioTrack = { label: string; content_url: string; displayName?: string };
type SweepAudioPlayersProps = { sweepTracks: readonly [AudioTrack, AudioTrack] };

export function PairedAudioPlayers(props: BlindAudioPlayersProps | SweepAudioPlayersProps) {
  if ('sweepTracks' in props) {
    return <PairedPlayback key={JSON.stringify(props.sweepTracks)} tracks={props.sweepTracks} />;
  }
  const { assignment, orderedLabels, onChoose, disabled, lufsMatch, onToggleLufsMatch, audibleDelta } = props;

  const first = assignment.labels.find((item) => item.label === orderedLabels[0]);
  const second = assignment.labels.find((item) => item.label === orderedLabels[1]);
  const validId = /^b-[0-9a-f]{32}$/.test(assignment.assignment_id);
  const validAxes = typeof assignment.common_axes?.prompt_id === 'string' && Boolean(assignment.common_axes.prompt_id) &&
    typeof assignment.common_axes?.seed === 'string' && /^(?:0|-?[1-9][0-9]*)$/.test(assignment.common_axes.seed);
  const validTracks = assignment.labels.length === 2 && orderedLabels[0] !== orderedLabels[1] && first && second &&
    [first, second].every((item) => /^l-[0-9a-f]{32}$/.test(item.label) &&
      item.content_url === `/api/reviews/blind/${assignment.assignment_id}/content/${item.label}`);

  if (!validId || !validAxes || !validTracks || !first || !second) {
    return <div className='review-error' role='alert'>Blind audio or paired prompt and seed are unavailable.</div>;
  }

  const withLufs = (track: AudioTrack): AudioTrack => (
    lufsMatch ? { ...track, content_url: `${track.content_url}?lufs=1` } : track
  );

  return <PairedPlayback
    key={JSON.stringify([assignment.assignment_id, assignment.mapping_version, orderedLabels[0]])}
    tracks={[withLufs(first), withLufs(second)]}
    blind={{ assignment, onChoose, disabled, lufsMatch, onToggleLufsMatch, audibleDelta }}
  />;
}

function PairedPlayback({ tracks, blind }: {
  tracks: readonly [AudioTrack, AudioTrack];
  blind?: Omit<BlindAudioPlayersProps, 'orderedLabels'>;
}) {
  const [failed, setFailed] = useState<string[]>([]);
  const [active, setActive] = useState(tracks[0].label);
  const [position, setPosition] = useState(0);
  const [durations, setDurations] = useState<Record<string, number>>({});
  const [playing, setPlaying] = useState(false);
  const players = useRef(new Map<string, HTMLAudioElement>());
  useEffect(() => {
    const mountedPlayers = players.current;
    return () => mountedPlayers.forEach((audio) => audio.pause());
  }, []);

  const fail = (label: string) => {
    setFailed((current) => current.includes(label) ? current : [...current, label]);
    if (active === label) setPlaying(false);
  };
  const play = (label: string, audio: HTMLAudioElement) => {
    void audio.play().catch((error: unknown) => {
      if (audio.isConnected && !(error instanceof DOMException && error.name === 'AbortError')) fail(label);
    });
  };
  const switchSide = (label: string) => {
    const from = players.current.get(active);
    const to = players.current.get(label);
    if (active === label || !to || failed.includes(label) || !durations[label]) return;
    const resume = Boolean(from && !from.paused);
    if (resume) from?.pause();
    to.currentTime = Math.min(from?.currentTime ?? position, durations[label]);
    setPlaying(false);
    setActive(label);
    setPosition(to.currentTime);
    if (resume && to.currentTime < durations[label]) play(label, to);
  };
  const duration = durations[active] ?? 0;

  return (
    <div className='sample-stack paired-audio-players' role='group' aria-label={blind ? 'Blind A/B review' : 'Parameter Sweep A/B'}>
      {blind ? <p className='review-hint'>Prompt ID: <code>{blind.assignment.common_axes.prompt_id}</code> · Seed: <code>{blind.assignment.common_axes.seed}</code></p> : null}
      {blind?.audibleDelta ? (
        <div className='stack-toolbar audible-delta-bar' data-testid='audible-delta-badge' role='status'>
          <strong>
            {blind.audibleDelta.audible_pass ? 'Audible Delta PASS' : 'Audible Delta BELOW THRESHOLD'}
          </strong>
          <span>
            max |Δband| {blind.audibleDelta.max_abs_band_delta_db.toFixed(2)} dB
            {' · '}Low {blind.audibleDelta.band_delta_db.low.toFixed(1)}
            {' / '}Mid {blind.audibleDelta.band_delta_db.mid.toFixed(1)}
            {' / '}High {blind.audibleDelta.band_delta_db.high.toFixed(1)} dB
          </span>
        </div>
      ) : null}
      <div className='stack-toolbar' role='group' aria-label='Playback controls'>
        <button type='button' className='drawer-btn' disabled={!duration || failed.includes(active)} onClick={() => {
          const audio = players.current.get(active);
          if (!audio) return;
          if (audio.paused) play(active, audio);
          else audio.pause();
        }}>{playing ? 'Pause' : 'Play'}</button>
        {blind?.onToggleLufsMatch ? (
          <button
            type='button'
            className='drawer-btn'
            aria-pressed={Boolean(blind.lufsMatch)}
            onClick={() => blind.onToggleLufsMatch?.(!blind.lufsMatch)}
          >
            {blind.lufsMatch ? 'LUFS -18 ON' : 'LUFS -18 OFF'}
          </button>
        ) : null}
        <input aria-label='Playback position' type='range' min={0} max={duration || 1} step={0.1}
          aria-valuetext={`${Math.round(Math.min(position, duration) * 10) / 10} seconds`}
          value={Math.min(position, duration)} disabled={!duration || failed.includes(active)} onChange={(event) => {
            const audio = players.current.get(active);
            if (!audio) return;
            audio.currentTime = Number(event.currentTarget.value);
            setPosition(audio.currentTime);
          }} />
      </div>
      <div className='sample-stack-list'>
        {tracks.map((item, index) => {
          const side = index === 0 ? 'A' : 'B';
          const name = item.displayName ? `${side} · ${item.displayName}` : side;
          const selected = blind?.assignment.choice_label === item.label;
          return (
            <div className='sample-row' key={item.label}>
              <strong>{name}</strong>
              <button type='button' className='drawer-btn' aria-pressed={active === item.label}
                disabled={!durations[item.label] || failed.includes(item.label)} onClick={() => switchSide(item.label)}>Listen to {name}</button>
              <audio
                ref={(element) => { if (element) players.current.set(item.label, element); else players.current.delete(item.label); }}
                className='nodrag nowheel'
                aria-label={`Audio ${name}`}
                preload='metadata'
                src={item.content_url}
                onLoadedMetadata={(event) => {
                  const seconds = event.currentTarget.duration;
                  if (Number.isFinite(seconds)) setDurations((current) => ({ ...current, [item.label]: seconds }));
                }}
                onPlay={() => {
                  setPlaying(true);
                  players.current.forEach((audio, label) => { if (label !== item.label && !audio.paused) audio.pause(); });
                }}
                onTimeUpdate={(event) => { if (active === item.label) setPosition(event.currentTarget.currentTime); }}
                onPause={() => { if (active === item.label) setPlaying(false); }}
                onEnded={() => { if (active === item.label) setPlaying(false); }}
                onError={() => fail(item.label)}
              />
              {blind ? <button type='button' className='sample-rating-action' disabled={blind.disabled || selected || failed.includes(item.label)}
                aria-pressed={selected} onClick={() => blind.onChoose(item.label)}>
                {selected ? `Selected ${name}` : `Choose ${name}`}
              </button> : null}
              {failed.includes(item.label) ? <span className='review-error' role='alert'>Audio {name} unavailable.</span> : null}
            </div>
          );
        })}
      </div>
    </div>
  );
}
