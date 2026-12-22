import { useEffect } from "react";
import { ChevronIcon, CloseIcon } from "./studio-icons";
import type { GraphErrorTarget } from './studio-error-focus';
import type { GraphProblem, ValidationPhase } from './studio-graph-problems';

function countLabel(count: number, singular: string): string {
  return `${count} ${singular}${count === 1 ? '' : 's'}`;
}

export function ProblemsPanel({ problems, phase, open, onToggle, onSelectTarget, onValidate, isValidating = false }: {
  problems: GraphProblem[];
  phase: ValidationPhase;
  open: boolean;
  onToggle: () => void;
  onSelectTarget?: (target: GraphErrorTarget) => void;
  onValidate?: () => void;
  isValidating?: boolean;
}) {
  const errors = problems.filter((problem) => problem.severity === 'error').length;
  const warnings = problems.filter((problem) => problem.severity === 'warning').length;
  const other = problems.length - errors - warnings;
  const counts = `${countLabel(errors, 'error')}, ${countLabel(warnings, 'warning')}, ${countLabel(other, 'other notice')}`;
  const compactIssues = phase === 'validating'
    ? 'Checking…'
    : phase === 'failed'
      ? (problems.length > 0 ? `${problems.length} issue${problems.length === 1 ? '' : 's'}` : 'Check failed')
      : phase !== 'complete'
        ? (problems.length > 0 ? `${problems.length} issue${problems.length === 1 ? '' : 's'}` : 'Not checked')
        : problems.length === 0
          ? '0 issues'
          : errors + warnings === 0 ? countLabel(other, 'notice')
            : `${problems.length} issue${problems.length === 1 ? '' : 's'}`;
  const pillTone = errors > 0 || (phase === 'failed' && problems.length === 0)
    ? 'error'
    : warnings > 0
      ? 'warning'
      : phase === 'complete'
        ? 'clean'
        : 'neutral';
  const pillGlyph = pillTone === 'error'
    ? '!'
    : pillTone === 'warning'
      ? '▲'
      : phase === 'validating'
        ? '…'
        : phase === 'complete'
          ? '✓'
          : '•';
  const status = phase === 'validating' ? 'Validating…'
    : phase === 'failed' ? 'Validation request or compilation failed.'
      : phase === 'complete' ? (errors + warnings ? 'Validation completed with issues.' : 'Validation completed.')
        : 'Not validated.';
  const empty = phase === 'validating' ? 'Waiting for compiler diagnostics…'
    : phase === 'complete' ? 'No issues were returned by these checks.'
      : phase === 'failed' ? 'No additional details were returned.'
        : 'Validate to check the current workflow.';

  useEffect(() => {
    if (!open) return;
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key !== "Escape" || event.defaultPrevented) return;
      event.preventDefault();
      onToggle();
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, onToggle]);
  return (
    <section
      className={`problems-panel ${open ? 'problems-panel--open' : 'problems-panel--collapsed'} problems-panel--${pillTone}`}
      aria-label='Validation problems'
      aria-busy={phase === 'validating'}
    >
      <div className='problems-header'>
        <button
          type='button'
          className='problems-toggle'
          aria-label={`Problems: ${counts}`}
          aria-expanded={open}
          aria-controls='studio-problems-body'
          onClick={onToggle}
        >
          <span className={`problems-pill-dot problems-pill-dot--${pillTone}`} aria-hidden='true'>
            {pillGlyph}
          </span>
          <strong className='problems-title'>Problems</strong>
          <span className='problems-compact-count' aria-hidden='true'>{compactIssues}</span>
          <span className='problems-full-counts' aria-hidden='true'>{counts}</span>
          <ChevronIcon className="problems-chevron" />
        </button>
        <span className='problems-state' title={status}>{status}</span>
        {open ? (
          <button
            type='button'
            className='problems-close'
            aria-label='Close problems panel'
            title='Close problems panel'
            onClick={onToggle}
          >
            <CloseIcon />
          </button>
        ) : null}
        <span className='problems-live' role='status' aria-live='polite'>{status} {counts}.</span>
      </div>
      <div id='studio-problems-body' className='problems-body' hidden={!open}>
        {problems.length ? (
          <ul className='problems-list'>
            {problems.map((problem) => {
              const tone = problem.severity === 'error' || problem.severity === 'warning' ? problem.severity : 'other';
              const content = (
                <>
                  <span className={`problem-severity problem-severity--${tone}`}>{problem.severity}</span>
                  <span className='problem-message'>{problem.message}</span>
                </>
              );
              return (
                <li key={problem.id}>
                  {problem.target && onSelectTarget
                    ? <button type='button' className='problem-row problem-row--action' onClick={() => onSelectTarget(problem.target!)}>{content}</button>
                    : <div className='problem-row'>{content}</div>}
                </li>
              );
            })}
          </ul>
        ) : (
          <div className='problems-empty-block'>
            <p className='problems-empty'>{empty}</p>
            {phase === 'idle' && onValidate ? (
              <button
                type='button'
                className='problems-validate-btn'
                disabled={isValidating}
                onClick={onValidate}
              >
                {isValidating ? 'Validating…' : 'Validate workflow now'}
              </button>
            ) : null}
          </div>
        )}
        <p className='problems-note'>Checks missing connections, required parameters, and compiler rules before running. The compiler can stop at its first error.</p>
      </div>
    </section>
  );
}
