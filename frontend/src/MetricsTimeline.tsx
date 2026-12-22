import { useMemo, useState } from "react";
import type { MetricPoint } from "./studio-types";
import { CustomSelect } from "./CustomSelect";

function percentile(sorted: number[], p: number): number {
  if (!sorted.length) return 0;
  const idx = (sorted.length - 1) * p;
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

export function MetricsTimeline({ points }: { points: MetricPoint[] }) {
  const keys = useMemo(
    () => [...new Set(points.flatMap((point) => Object.keys(point.metrics)))].sort(),
    [points],
  );
  const [requestedKey, setRequestedKey] = useState("");
  const [clipPercentiles, setClipPercentiles] = useState(true);
  const metricKey = keys.includes(requestedKey)
    ? requestedKey
    : keys.find((key) => key.toLowerCase() === "loss")
      || keys.find((key) => key.toLowerCase().includes("loss"))
      || keys[0]
      || "";
  const samples = points.flatMap((point) => {
    const value = point.metrics[metricKey];
    return typeof value === "number" && Number.isFinite(value)
      ? [{ value, point, timestamp: Date.parse(point.timestamp) }]
      : [];
  });
  const timed = samples.every((sample) => Number.isFinite(sample.timestamp));
  const series = [...samples].sort((a, b) => timed
    ? a.timestamp - b.timestamp || a.point.index - b.point.index
    : a.point.index - b.point.index);
  if (!metricKey || !series.length) {
    return <div className="review-empty">No numeric metrics have been recorded yet.</div>;
  }
  const first = series[0];
  const last = series[series.length - 1];
  const domainStart = timed ? first.timestamp : first.point.index;
  const domainEnd = timed ? last.timestamp : last.point.index;
  const values = series.map((entry) => entry.value);
  const sortedValues = [...values].sort((a, b) => a - b);
  const rawLow = sortedValues[0];
  const rawHigh = sortedValues[sortedValues.length - 1];
  const p05 = percentile(sortedValues, 0.05);
  const p95 = percentile(sortedValues, 0.95);
  const useBand = clipPercentiles && series.length >= 6 && p95 > p05;
  const low = useBand ? p05 : rawLow;
  const high = useBand ? p95 : rawHigh;
  const toCoord = (value: number, coordinate: number) => {
    const x = domainEnd > domainStart ? ((coordinate - domainStart) / (domainEnd - domainStart)) * 100 : 50;
    const clamped = Math.max(low, Math.min(high, value));
    const y = high > low ? 92 - ((clamped - low) / (high - low)) * 84 : 50;
    return `${x},${y}`;
  };
  const polyline = series.map((entry) => toCoord(entry.value, timed ? entry.timestamp : entry.point.index)).join(" ");
  const hasMa5 = metricKey === "loss" && series.some((entry) => typeof entry.point.metrics.ma5_loss === "number");
  const ma5Polyline = hasMa5
    ? series
        .filter((entry) => typeof entry.point.metrics.ma5_loss === "number")
        .map((entry) => toCoord(Number(entry.point.metrics.ma5_loss), timed ? entry.timestamp : entry.point.index))
        .join(" ")
    : "";
  const vramAlert = points.some((point) => {
    const flag: unknown = point.metrics.vram_alert;
    return flag === true || flag === 1;
  });

  return (
    <div className="metrics-timeline">
      <div className="review-toolbar">
        <CustomSelect label="Metric" value={metricKey} onChange={setRequestedKey} options={keys.map((key) => ({ value: key, label: key }))} />
        {series.length >= 6 ? (
          <button
            type="button"
            className="drawer-btn nodrag"
            aria-pressed={useBand}
            onClick={() => setClipPercentiles((prev) => !prev)}
          >
            {useBand ? "P5–P95" : "Full"}
          </button>
        ) : null}
        <span>{last.value.toPrecision(5)}</span>
      </div>
      {vramAlert ? <div className="metrics-vram-alert" role="status">High VRAM pressure detected</div> : null}
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" role="img" aria-label={`${metricKey} timeline`}>
        <rect x="0" y="8" width="100" height="84" className="metrics-band" fill="currentColor" opacity="0.04" />
        <line x1="0" y1="92" x2="100" y2="92" />
        <polyline points={polyline} />
        {ma5Polyline ? <polyline points={ma5Polyline} strokeDasharray="3 2" opacity="0.7" /> : null}
      </svg>
      <div className="metrics-range">
        <span>{timed ? "Elapsed time" : "Observation index"}</span>
        <span>{timed ? `${(domainEnd - domainStart) / 1000} s` : `${domainStart} to ${domainEnd}`}</span>
      </div>
      <div className="metrics-range">
        <span>min {rawLow.toPrecision(4)}{useBand ? ` (P5 ${p05.toPrecision(4)})` : ""}</span>
        <span>{series.length} points{points.length > series.length ? `, ${points.length - series.length} missing` : ""}</span>
        <span>max {rawHigh.toPrecision(4)}{useBand ? ` (P95 ${p95.toPrecision(4)})` : ""}</span>
      </div>
      <details className="metric-observations">
        <summary>Exact values</summary>
        <table>
          <caption>{metricKey} observations</caption>
          <thead><tr><th scope="col">Index</th><th scope="col">{timed ? "Elapsed (s)" : "Timestamp"}</th><th scope="col">Value</th></tr></thead>
          <tbody>{series.map(({ value, point, timestamp }, index) => (
            <tr key={`${point.index}-${index}`}>
              <td>{point.index}</td>
              <td>{timed ? (timestamp - domainStart) / 1000 : point.timestamp || "Unavailable"}</td>
              <td>{value}</td>
            </tr>
          ))}</tbody>
        </table>
      </details>
    </div>
  );
}
