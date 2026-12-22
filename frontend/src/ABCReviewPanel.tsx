import { useEffect, useMemo, useState } from "react";
import { ScoreField } from "./score/ScoreField";
import { importScoreRequest } from "./score/score-requests";
import type { BoundRunArtifact, FieldSpec } from "./studio-types";

type Props = { artifacts: BoundRunArtifact[]; loading: boolean };

function artifactUrl(artifact: BoundRunArtifact) {
  return `/api/runs/${encodeURIComponent(artifact.run_id)}/artifacts/${encodeURIComponent(artifact.artifact_id)}/content`;
}

const reviewScoreField: FieldSpec = { key: "score", label: "Score draft", kind: "score", default: "", score: { target: "abc", format: "abc" } };

function ABCScoreDraft({ source, filename }: { source: string; filename: string }) {
  const [draft, setDraft] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState("");
  const open = async () => {
    setBusy(true);
    setMessage("");
    try {
      const { score, warnings } = await importScoreRequest(new File([source], filename, { type: "text/plain" }));
      setDraft(score);
      setMessage(warnings.join(" · "));
    } catch (reason) {
      setMessage(reason instanceof Error ? reason.message : "Could not import ABC score.");
    } finally {
      setBusy(false);
    }
  };
  return (
    <>
      {draft !== null ? <ScoreField field={reviewScoreField} value={draft} variant="inspector" onChange={setDraft} startExpanded />
        : <button type="button" className="drawer-btn" disabled={busy} onClick={() => void open()}>{busy ? "Importing score…" : "Open ABC in editor"}</button>}
      {message ? <div role="status">{message}</div> : null}
    </>
  );
}

export function ABCReviewPanel({ artifacts, loading }: Props) {
  const scores = useMemo(() => artifacts.filter((artifact) => artifact.relative_path.toLowerCase().endsWith(".abc"))
    .sort((a, b) => b.modified_at - a.modified_at), [artifacts]);
  const [selected, setSelected] = useState("");
  const [source, setSource] = useState<{ url: string; text: string } | null>(null);
  const [error, setError] = useState("");
  const [fetching, setFetching] = useState(false);
  const active = scores.find((artifact) => `${artifact.run_id}:${artifact.artifact_id}` === selected) || scores[0];
  const url = active ? artifactUrl(active) : "";
  const text = source?.url === url ? source.text : "";

  useEffect(() => {
    if (!url) { setSource(null); setError(""); setFetching(false); return; }
    const controller = new AbortController();
    setSource(null);
    setError("");
    setFetching(true);
    fetch(url, { signal: controller.signal })
      .then(async (response) => {
        if (!response.ok) throw new Error(`Could not load ABC score (${response.status}).`);
        return response.text();
      })
      .then((text) => { if (!controller.signal.aborted) setSource({ url, text }); })
      .catch((reason: unknown) => {
        if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : "Could not load ABC score.");
      })
      .finally(() => { if (!controller.signal.aborted) setFetching(false); });
    return () => controller.abort();
  }, [url]);

  if (!scores.length) return <div className="review-empty">{loading ? "Loading ABC scores…" : "No ABC scores are indexed for this workflow yet."}</div>;

  return (
    <section className="abc-review">
      <div className="stack-toolbar"><span>ABC scores</span><span>{scores.length}</span></div>
      <label className="abc-review-picker">
        <span>Score</span>
        <select value={`${active.run_id}:${active.artifact_id}`} onChange={(event) => setSelected(event.target.value)}>
          {scores.map((artifact) => <option key={`${artifact.run_id}:${artifact.artifact_id}`} value={`${artifact.run_id}:${artifact.artifact_id}`}>{artifact.run_label} · {artifact.name}</option>)}
        </select>
      </label>
      <a href={url} download={active.name} className="abc-review-download">Download {active.name}</a>
      {fetching ? <div className="review-empty">Loading score…</div> : error ? <div role="alert" className="review-error">{error}</div> : <pre className="abc-review-source">{text || "This ABC score is empty."}</pre>}
      {text.trim() ? <ABCScoreDraft key={url} source={text} filename={active.name} /> : null}
    </section>
  );
}
