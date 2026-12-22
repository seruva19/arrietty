import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { BoundRunArtifact, ReviewBestRecord, ReviewRatingRecord, ReviewRef, ReviewValue, SampleReviewView } from "./studio-types";
import { queryReviews, saveBest, saveRating } from "./studio-review-requests";

type Spec = ReviewRef & { workflow: string };
type State = {
  scope: string; loading: boolean; problem: string | null;
  ratings: Map<string, ReviewRatingRecord>; bests: Map<string, ReviewBestRecord>;
  ratingPending: Set<string>; bestPending: Set<string>;
  ratingErrors: Map<string, string>; bestErrors: Map<string, string>;
};
const keyOf = (ref: ReviewRef) => JSON.stringify([ref.run_id, ref.artifact_id]);
const refOf = (spec: Spec): ReviewRef => ({ run_id: spec.run_id, artifact_id: spec.artifact_id });
const empty = (scope: string, loading: boolean): State => ({ scope, loading, problem: null, ratings: new Map(), bests: new Map(),
  ratingPending: new Set(), bestPending: new Set(), ratingErrors: new Map(), bestErrors: new Map() });
const detail = (reason: unknown) => reason instanceof Error ? reason.message : String(reason);
function saveProblem(reason: unknown): string {
  const status = reason && typeof reason === "object" && "status" in reason ? (reason as { status?: unknown }).status : null;
  return status === 409 ? `Review conflict: another client changed this. Reload review. ${detail(reason)}` : `Save could not be confirmed; reload review. ${detail(reason)}`;
}
function checkRating(record: ReviewRatingRecord, spec: Spec, expected: number, value: ReviewValue) {
  if (record.run_id !== spec.run_id || record.artifact_id !== spec.artifact_id || record.workflow !== spec.workflow ||
      record.version !== expected + 1 || record.value !== value) throw new Error("Rating response did not confirm the requested save.");
}
function checkBest(record: ReviewBestRecord, spec: Spec, expected: number, selected: boolean) {
  if (record.workflow !== spec.workflow || record.version !== expected + 1 ||
      record.run_id !== (selected ? spec.run_id : null) || record.artifact_id !== (selected ? spec.artifact_id : null)) {
    throw new Error("Best response did not confirm the requested save.");
  }
}

function legacyPlans(specs: Spec[], ratings: Map<string, ReviewRatingRecord>, bests: Map<string, ReviewBestRecord>) {
  // Old keys had no project id. Only exact, currently resolved triples with
  // colon-free run/artifact ids can be parsed unambiguously from the right.
  const eligible = specs.filter((spec) => !spec.run_id.includes(":") && !spec.artifact_id.includes(":"));
  const oldValue = (spec: Spec) => `${spec.workflow}:${spec.run_id}:${spec.artifact_id}`;
  const counts = new Map<string, number>();
  for (const spec of eligible) counts.set(oldValue(spec), (counts.get(oldValue(spec)) || 0) + 1);
  const ratingPlans: Array<{ spec: Spec; value: ReviewValue }> = [];
  const bestPlans: Spec[] = [];
  try {
    for (const spec of eligible) {
      if (counts.get(oldValue(spec)) !== 1 || ratings.get(keyOf(spec))?.version !== 0) continue;
      const value = localStorage.getItem(`arrietty:sample-rating:${oldValue(spec)}`);
      if (value !== null && /^[1-5]$/.test(value)) ratingPlans.push({ spec, value: Number(value) as ReviewValue });
    }
    for (const [workflow, best] of bests) {
      if (best.version !== 0) continue;
      // The prefix is used only to locate the historical buggy key; the saved
      // value must still match the entire workflow and both real identities.
      const oldPrefix = workflow.split(":")[0];
      const value = localStorage.getItem(`arrietty:best-sample:${oldPrefix}`);
      const matching = eligible.filter((spec) => spec.workflow === workflow && oldValue(spec) === value && counts.get(oldValue(spec)) === 1);
      if (matching.length === 1) bestPlans.push(matching[0]);
    }
  } catch {
    throw new Error("Legacy local review storage is unavailable; originals were not changed.");
  }
  return { ratingPlans, bestPlans };
}

export function useSampleReviews(samples: BoundRunArtifact[]) {
  const scope = JSON.stringify(samples.map((sample) => [sample.run_id, sample.artifact_id, sample.workflow_name]));
  const latestScope = useRef(scope);
  latestScope.current = scope;
  const specs = useMemo<{ items: Spec[]; problem: string | null }>(() => {
    const items = new Map<string, Spec>();
    for (const sample of samples) {
      if (typeof sample.run_id !== "string" || !sample.run_id || typeof sample.artifact_id !== "string" || !sample.artifact_id ||
          typeof sample.workflow_name !== "string" || !sample.workflow_name || sample.workflow_name !== sample.workflow_name.trim()) {
        return { items: [], problem: "Review requires a run, artifact, and full workflow identity." };
      }
      const spec = { run_id: sample.run_id, artifact_id: sample.artifact_id, workflow: sample.workflow_name };
      const previous = items.get(keyOf(spec));
      if (previous && previous.workflow !== spec.workflow) return { items: [], problem: "Ambiguous workflow for this artifact." };
      items.set(keyOf(spec), spec);
    }
    return { items: [...items.values()], problem: null };
  }, [scope]);
  const [state, setState] = useState<State>(() => empty(scope, true));
  const [revision, setRevision] = useState(0);
  const generation = useRef(0);
  const mounted = useRef(false);
  const locks = useRef(new Set<string>());
  const queued = useRef(false);
  const eventSource = useRef({});
  const reload = useCallback(() => setRevision((value) => value + 1), []);
  const notify = () => window.dispatchEvent(new CustomEvent("sample-review-change", { detail: { source: eventSource.current } }));
  const flush = () => {
    if (mounted.current && !locks.current.size && queued.current) {
      queued.current = false;
      setRevision((value) => value + 1);
    }
  };

  useEffect(() => {
    mounted.current = true;
    const changed = (event: Event) => {
      if ((event as CustomEvent<{ source?: object }>).detail?.source === eventSource.current) return;
      if (locks.current.size) queued.current = true;
      else setRevision((value) => value + 1);
    };
    window.addEventListener("sample-review-change", changed);
    return () => { mounted.current = false; window.removeEventListener("sample-review-change", changed); };
  }, []);

  useEffect(() => {
    const token = ++generation.current;
    const controller = new AbortController();
    const current = () => !controller.signal.aborted && generation.current === token && latestScope.current === scope;
    setState(empty(scope, true));
    const load = async () => {
      if (specs.problem) { if (current()) setState({ ...empty(scope, false), problem: specs.problem }); return; }
      if (!specs.items.length) { if (current()) setState(empty(scope, false)); return; }
      try {
        const chunks: Spec[][] = [];
        for (let index = 0; index < specs.items.length; index += 128) chunks.push(specs.items.slice(index, index + 128));
        const batches = await Promise.all(chunks.map((chunk) => queryReviews(chunk.map(refOf), controller.signal)));
        if (!current()) return;
        const expected = new Map(specs.items.map((spec) => [keyOf(spec), spec]));
        const workflows = new Set(specs.items.map((spec) => spec.workflow));
        const ratings = new Map<string, ReviewRatingRecord>();
        const bests = new Map<string, ReviewBestRecord>();
        for (const batch of batches) {
          for (const record of batch.ratings) {
            const key = keyOf(record);
            const spec = expected.get(key);
            if (!spec || spec.workflow !== record.workflow || ratings.has(key)) throw new Error("Review identity or workflow changed; reload the samples.");
            ratings.set(key, record);
          }
          for (const record of batch.bests) {
            if (!workflows.has(record.workflow)) throw new Error("Unexpected workflow review.");
            const previous = bests.get(record.workflow);
            if (!previous || record.version > previous.version) bests.set(record.workflow, record);
            else if (record.version === previous.version && JSON.stringify(record) !== JSON.stringify(previous)) throw new Error("Inconsistent workflow review.");
          }
        }
        if (ratings.size !== specs.items.length || bests.size !== workflows.size) throw new Error("Incomplete review batch.");
        const plans = legacyPlans(specs.items, ratings, bests);
        let problem: string | null = null;
        if (plans.ratingPlans.length || plans.bestPlans.length) {
          const lock = `migration:${token}`;
          locks.current.add(lock);
          let changed = false;
          const tasks = [
            ...plans.ratingPlans.map(async ({ spec, value }) => {
              const saved = await saveRating(refOf(spec), value, 0, "legacy");
              checkRating(saved, spec, 0, value);
              ratings.set(keyOf(spec), saved);
              changed = true;
            }),
            ...plans.bestPlans.map(async (spec) => {
              const saved = await saveBest(refOf(spec), true, 0, "legacy");
              checkBest(saved, spec, 0, true);
              bests.set(spec.workflow, saved);
              changed = true;
            }),
          ];
          const results = await Promise.allSettled(tasks);
          locks.current.delete(lock);
          if (changed) notify();
          const failed = results.find((result): result is PromiseRejectedResult => result.status === "rejected");
          if (failed) problem = `${saveProblem(failed.reason)} Legacy originals remain in local storage.`;
          if (!current()) queued.current = true;
          if (problem && current()) queued.current = false;
          else flush();
        }
        if (current()) setState({ ...empty(scope, false), ratings, bests, problem });
      } catch (reason) {
        if (current()) setState({ ...empty(scope, false), problem: `Review loading failed. ${detail(reason)}` });
      }
    };
    void load();
    return () => { controller.abort(); generation.current += 1; };
  }, [scope, specs, revision]);

  const rate = useCallback(async (sample: BoundRunArtifact, value: ReviewValue) => {
    const spec: Spec = { run_id: sample.run_id, artifact_id: sample.artifact_id, workflow: sample.workflow_name };
    const key = keyOf(spec);
    const record = state.ratings.get(key);
    if (state.scope !== scope || state.loading || state.problem || !record || record.workflow !== spec.workflow ||
        state.ratingErrors.has(key) || state.bestErrors.has(spec.workflow) || state.ratingPending.has(key) || state.bestPending.has(spec.workflow)) return;
    const lock = `rating:${key}`;
    if (locks.current.has(lock)) {
      setState((previous) => previous.scope === scope ? { ...previous, ratingErrors: new Map(previous.ratingErrors).set(key, "A previous save is still pending. Reload review.") } : previous);
      return;
    }
    locks.current.add(lock);
    const token = generation.current;
    const current = () => mounted.current && latestScope.current === scope && generation.current === token;
    setState((previous) => previous.scope === scope ? { ...previous, ratingPending: new Set(previous.ratingPending).add(key) } : previous);
    let failed = false;
    try {
      const saved = await saveRating(refOf(spec), value, record.version, "user");
      checkRating(saved, spec, record.version, value);
      if (current()) setState((previous) => {
        if (previous.scope !== scope) return previous;
        const pending = new Set(previous.ratingPending); pending.delete(key);
        return { ...previous, ratings: new Map(previous.ratings).set(key, saved), ratingPending: pending };
      });
      else if (mounted.current) queued.current = true;
      notify();
    } catch (reason) {
      failed = true;
      if (current()) setState((previous) => {
        if (previous.scope !== scope) return previous;
        const pending = new Set(previous.ratingPending); pending.delete(key);
        return { ...previous, ratingPending: pending, ratingErrors: new Map(previous.ratingErrors).set(key, saveProblem(reason)) };
      });
    } finally {
      locks.current.delete(lock);
      if (failed && current()) queued.current = false; else flush();
    }
  }, [scope, state]);

  const markBest = useCallback(async (sample: BoundRunArtifact) => {
    const spec: Spec = { run_id: sample.run_id, artifact_id: sample.artifact_id, workflow: sample.workflow_name };
    const key = keyOf(spec);
    const rating = state.ratings.get(key);
    const record = state.bests.get(spec.workflow);
    if (state.scope !== scope || state.loading || state.problem || !rating || rating.workflow !== spec.workflow || !record ||
        state.ratingErrors.has(key) || state.bestErrors.has(spec.workflow) || state.ratingPending.has(key) || state.bestPending.has(spec.workflow)) return;
    const lock = `best:${spec.workflow}`;
    if (locks.current.has(lock)) {
      setState((previous) => previous.scope === scope ? { ...previous, bestErrors: new Map(previous.bestErrors).set(spec.workflow, "A previous save is still pending. Reload review.") } : previous);
      return;
    }
    const selected = !(record.run_id === spec.run_id && record.artifact_id === spec.artifact_id);
    locks.current.add(lock);
    const token = generation.current;
    const current = () => mounted.current && latestScope.current === scope && generation.current === token;
    setState((previous) => previous.scope === scope ? { ...previous, bestPending: new Set(previous.bestPending).add(spec.workflow) } : previous);
    let failed = false;
    try {
      const saved = await saveBest(refOf(spec), selected, record.version, "user");
      checkBest(saved, spec, record.version, selected);
      if (current()) setState((previous) => {
        if (previous.scope !== scope) return previous;
        const pending = new Set(previous.bestPending); pending.delete(spec.workflow);
        return { ...previous, bests: new Map(previous.bests).set(spec.workflow, saved), bestPending: pending };
      });
      else if (mounted.current) queued.current = true;
      notify();
    } catch (reason) {
      failed = true;
      if (current()) setState((previous) => {
        if (previous.scope !== scope) return previous;
        const pending = new Set(previous.bestPending); pending.delete(spec.workflow);
        return { ...previous, bestPending: pending, bestErrors: new Map(previous.bestErrors).set(spec.workflow, saveProblem(reason)) };
      });
    } finally {
      locks.current.delete(lock);
      if (failed && current()) queued.current = false; else flush();
    }
  }, [scope, state]);

  const view = (sample: BoundRunArtifact): SampleReviewView => {
    if (state.scope !== scope || state.loading) return { rating: null, best: false, available: false, loading: true, saving: false, error: null };
    const key = keyOf(sample);
    const rating = state.ratings.get(key);
    const best = state.bests.get(sample.workflow_name);
    const error = state.problem || state.ratingErrors.get(key) || state.bestErrors.get(sample.workflow_name) ||
      (!rating || rating.workflow !== sample.workflow_name || !best ? "Review data is unavailable." : null);
    return { rating: rating?.value ?? null, best: !!best && best.run_id === sample.run_id && best.artifact_id === sample.artifact_id,
      available: !error, loading: false, saving: state.ratingPending.has(key) || state.bestPending.has(sample.workflow_name), error };
  };
  return { view, rate, markBest, reload };
}
