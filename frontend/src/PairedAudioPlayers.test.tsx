import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { PairedAudioPlayers } from './PairedAudioPlayers';
import type { PairedAssignment, PairedCandidate, PairedDecision } from './studio-paired-review-requests';

const id = `b-${'1'.repeat(32)}`;
const a = `l-${'a'.repeat(32)}`;
const b = `l-${'b'.repeat(32)}`;
const axes = { prompt_id: 'same', seed: '9007199254740993', suite_id: 'suite', suite_revision: 'revision',
  source_case_id: 'same', source_case_revision: 'case-revision', prompt_revision: null };
const blind: PairedAssignment = { scope: 'project-local', mode: 'paired', assignment_id: id, mapping_version: 1, version: 1,
  revealed: false, choice_label: null, choice_version: null, common_axes: axes, decision_record: null,
  labels: [a, b].map((label) => ({ label, content_url: `/api/reviews/blind/${id}/content/${label}` })) };
const candidate: PairedCandidate = { label: a, sample_ref: { run_id: 'private-run', artifact_id: 'private-sample' }, workflow: 'private-workflow',
  checkpoint: { kind: 'adapter', identity: 'private-identity', path: '/private/checkpoint', step: '4', label: 'private-label' },
  recorded_conditions: {}, generation_status: 'generated' };
const decision: PairedDecision = { kind: 'paired_review_decision', version: 1, decision_id: `d-${'3'.repeat(32)}`, assignment_id: id,
  mapping_version: 1, assignment_version: 2, choice_label: a, common_axes: axes, candidates: [candidate],
  chosen_ref: candidate.sample_ref, chosen_checkpoint: candidate.checkpoint, scope: {}, status: 'selected', created_at: 'now', visibility: 'revealed' };

describe('PairedAudioPlayers', () => {
  it('switches labeled sweep tracks at the shared playhead', () => {
    render(<PairedAudioPlayers sweepTracks={[
      { label: 'sweep-01', displayName: 'cfg_scale=1.0', content_url: '/api/runs/r/artifacts/one/content' },
      { label: 'sweep-02', displayName: 'cfg_scale=2.0', content_url: '/api/runs/r/artifacts/two/content' },
    ]} />);
    const audioA = screen.getByLabelText('Audio A · cfg_scale=1.0') as HTMLAudioElement;
    const audioB = screen.getByLabelText('Audio B · cfg_scale=2.0') as HTMLAudioElement;
    for (const audio of [audioA, audioB]) {
      Object.defineProperty(audio, 'duration', { value: 30 });
      fireEvent.loadedMetadata(audio);
    }
    fireEvent.change(screen.getByRole('slider', { name: 'Playback position' }), { target: { value: '12' } });
    fireEvent.click(screen.getByRole('button', { name: 'Listen to B · cfg_scale=2.0' }));
    expect(audioB.currentTime).toBe(12);
    expect(screen.queryByRole('button', { name: /Choose/ })).toBeNull();
  });

  it('plays opaque aliases, displays the exact seed, and never renders provenance', () => {
    const onChoose = vi.fn();
    const { container, rerender } = render(<PairedAudioPlayers assignment={blind} orderedLabels={[a, b]} onChoose={onChoose} />);
    const players = container.querySelectorAll('audio');
    expect(players).toHaveLength(2);
    expect(players[0].getAttribute('src')).toBe(`/api/reviews/blind/${id}/content/${a}`);
    expect(players[1].getAttribute('src')).toBe(`/api/reviews/blind/${id}/content/${b}`);
    expect(screen.getByRole('group', { name: 'Playback controls' })).toBeTruthy();
    expect(screen.getByLabelText('Audio A')).toBe(players[0]);
    expect(screen.getByLabelText('Audio B')).toBe(players[1]);
    expect(screen.getByRole('group', { name: 'Blind A/B review' }).classList.contains('paired-audio-players')).toBe(true);
    expect(screen.getByText('9007199254740993')).toBeTruthy();
    fireEvent.click(screen.getByRole('button', { name: 'Choose A' }));
    expect(onChoose).toHaveBeenCalledWith(a);
    rerender(<PairedAudioPlayers assignment={{ ...blind, revealed: true, choice_label: a, choice_version: 2, decision_record: decision }} orderedLabels={[a, b]} onChoose={onChoose} />);
    expect(screen.getByRole('button', { name: 'Selected A' }).hasAttribute('disabled')).toBe(true);
    const markup = container.innerHTML;
    for (const value of ['private-run', 'private-sample', 'private-workflow', 'private-identity', '/private/checkpoint', 'private-label']) {
      expect(markup).not.toContain(value);
    }
    fireEvent.error(container.querySelectorAll('audio')[0]);
    expect(screen.getByText('Audio A unavailable.')).toBeTruthy();
    fireEvent.error(container.querySelectorAll('audio')[1]);
    expect(screen.getByText('Audio B unavailable.')).toBeTruthy();
    expect(screen.getByRole('button', { name: 'Choose B' })).toHaveProperty('disabled', true);
    rerender(<PairedAudioPlayers assignment={{ ...blind, mapping_version: 2 }} orderedLabels={[a, b]} onChoose={onChoose} />);
    expect(screen.queryByText('Audio A unavailable.')).toBeNull();
    expect(screen.queryByText('Audio B unavailable.')).toBeNull();
  });
  it('switches tracks at the shared seek position and resumes playback', () => {
    render(<PairedAudioPlayers assignment={blind} orderedLabels={[a, b]} onChoose={vi.fn()} />);
    const audioA = screen.getByLabelText('Audio A') as HTMLAudioElement;
    const audioB = screen.getByLabelText('Audio B') as HTMLAudioElement;
    for (const audio of [audioA, audioB]) {
      Object.defineProperty(audio, 'duration', { value: 30 });
      fireEvent.loadedMetadata(audio);
    }
    fireEvent.change(screen.getByRole('slider', { name: 'Playback position' }), { target: { value: '12' } });
    expect(screen.getByRole('slider', { name: 'Playback position' }).getAttribute('aria-valuetext')).toBe('12 seconds');
    expect(audioA.currentTime).toBe(12);
    Object.defineProperty(audioA, 'paused', { value: false });
    const pause = vi.spyOn(audioA, 'pause').mockImplementation(() => {});
    const play = vi.spyOn(audioB, 'play').mockResolvedValue(undefined);
    fireEvent.click(screen.getByRole('button', { name: 'Listen to B' }));
    expect(audioB.currentTime).toBe(12);
    expect(pause).toHaveBeenCalledOnce();
    expect(play).toHaveBeenCalledOnce();
    fireEvent.error(audioB);
    expect(screen.getByRole('alert').textContent).toBe('Audio B unavailable.');
    expect(screen.getByRole('button', { name: 'Choose B' }).hasAttribute('disabled')).toBe(true);
  });
  it('pauses the other player on play events', () => {
    render(<PairedAudioPlayers assignment={blind} orderedLabels={[a, b]} onChoose={vi.fn()} />);
    const audioA = screen.getByLabelText('Audio A') as HTMLAudioElement;
    const audioB = screen.getByLabelText('Audio B') as HTMLAudioElement;
    let pausedA = true;
    let pausedB = true;
    Object.defineProperty(audioA, 'paused', { configurable: true, get: () => pausedA });
    Object.defineProperty(audioB, 'paused', { configurable: true, get: () => pausedB });
    const pauseA = vi.fn(() => { pausedA = true; });
    const pauseB = vi.fn(() => { pausedB = true; });
    Object.defineProperty(audioA, 'pause', { configurable: true, writable: true, value: pauseA });
    Object.defineProperty(audioB, 'pause', { configurable: true, writable: true, value: pauseB });

    pausedA = false;
    fireEvent.play(audioA);
    expect(pauseA).not.toHaveBeenCalled();
    expect(pauseB).not.toHaveBeenCalled();
    pausedB = false;
    fireEvent.play(audioB);
    expect(pauseA).toHaveBeenCalledTimes(1);
    expect(pausedA).toBe(true);
    expect(pauseB).not.toHaveBeenCalled();
    pausedA = false;
    fireEvent.play(audioA);
    expect(pauseA).toHaveBeenCalledTimes(1);
    expect(pauseB).toHaveBeenCalledTimes(1);
    expect(pausedB).toBe(true);
  });
  it('respects disabled choices and reversed presentation order', () => {
    const onChoose = vi.fn();
    const { rerender } = render(<PairedAudioPlayers assignment={blind} orderedLabels={[b, a]} onChoose={onChoose} disabled />);
    expect(screen.getByLabelText('Audio A').getAttribute('src')).toBe(`/api/reviews/blind/${id}/content/${b}`);
    expect(screen.getByLabelText('Audio B').getAttribute('src')).toBe(`/api/reviews/blind/${id}/content/${a}`);
    const chooseA = screen.getByRole('button', { name: 'Choose A' });
    const chooseB = screen.getByRole('button', { name: 'Choose B' });
    expect(chooseA.hasAttribute('disabled')).toBe(true);
    expect(chooseB.hasAttribute('disabled')).toBe(true);
    fireEvent.click(chooseA);
    fireEvent.click(chooseB);
    expect(onChoose).not.toHaveBeenCalled();

    rerender(<PairedAudioPlayers assignment={blind} orderedLabels={[b, a]} onChoose={onChoose} />);
    fireEvent.click(screen.getByRole('button', { name: 'Choose A' }));
    expect(onChoose).toHaveBeenCalledTimes(1);
    expect(onChoose).toHaveBeenCalledWith(b);
    rerender(<PairedAudioPlayers assignment={{ ...blind, version: 2, choice_label: b, choice_version: 2 }} orderedLabels={[b, a]} onChoose={onChoose} />);
    const selectedA = screen.getByRole('button', { name: 'Selected A' });
    expect(selectedA.hasAttribute('disabled')).toBe(true);
    expect(selectedA.getAttribute('aria-pressed')).toBe('true');
    const availableB = screen.getByRole('button', { name: 'Choose B' });
    expect(availableB.hasAttribute('disabled')).toBe(false);
    expect(availableB.getAttribute('aria-pressed')).toBe('false');
  });
  it('refuses missing axes and ambiguous presentation labels', () => {
    const onChoose = vi.fn();
    const { container, rerender } = render(<PairedAudioPlayers assignment={blind} orderedLabels={[a, a]} onChoose={onChoose} />);
    expect(screen.getByRole('alert').textContent).toContain('unavailable');
    expect(container.querySelectorAll('audio')).toHaveLength(0);
    rerender(<PairedAudioPlayers assignment={{ ...blind, common_axes: { ...axes, seed: '' } }} orderedLabels={[a, b]} onChoose={onChoose} />);
    expect(screen.getByRole('alert').textContent).toContain('unavailable');
    expect(container.querySelectorAll('audio')).toHaveLength(0);
    expect(onChoose).not.toHaveBeenCalled();
  });
});
