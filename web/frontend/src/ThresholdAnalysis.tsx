import React, { useEffect, useRef, useState } from 'react';

type Metrics = Record<string, number | null>;
type CurveRow = { threshold: number; metrics: Metrics; confusion: { tp: number; fp: number; tn: number; fn: number } };
type ThresholdReport = {
  coverage: { total: number; with_scores: number; evaluated: number; missing_scores: number; unlabeled_scored: number };
  curve: CurveRow[];
  interpretation: string;
};
const series = [
  { key: 'precision', color: '#168e78' }, { key: 'recall', color: '#547bc5' },
  { key: 'f1', color: '#9560b7' }, { key: 'accuracy', color: '#bd782f' },
];
const percent = (value: number | null) => value == null ? 'N/A' : `${(value * 100).toFixed(1)}%`;

export function ThresholdResults({ report }: { report: ThresholdReport }) {
  const [index, setIndex] = useState(0);
  const row = report.curve[Math.min(index, report.curve.length - 1)];
  if (!row) return <p>No threshold results are available.</p>;
  function path(key: string) {
    let started = false;
    return report.curve.map(point => {
      const metric = point.metrics[key];
      if (metric == null) { started = false; return ''; }
      const command = started ? 'L' : 'M'; started = true;
      return `${command}${35 + point.threshold * 340},${155 - metric * 130}`;
    }).join(' ');
  }
  return <div aria-label="Score threshold results">
    <p>{report.coverage.evaluated} labeled, scored sequences evaluated · {report.coverage.missing_scores} missing scores · {report.coverage.unlabeled_scored} scored rows missing labels</p>
    <p className="note">{report.interpretation}</p>
    <svg viewBox="0 0 410 195" role="img" aria-label="Precision recall F1 and accuracy across supplied score thresholds">
      <title>Threshold tradeoffs</title>
      {[0, 0.5, 1].map(value => <g key={value}>
        <line x1={35} x2={375} y1={155 - value * 130} y2={155 - value * 130} stroke="#dce5df" />
        <text x={30} y={159 - value * 130} textAnchor="end" fontSize={10}>{value * 100}%</text>
      </g>)}
      {series.map(item => <path key={item.key} d={path(item.key)} stroke={item.color} fill="none" strokeWidth={2}><title>{item.key}</title></path>)}
      {[0, 0.5, 1].map(value => <text key={value} x={35 + value * 340} y={173} textAnchor="middle" fontSize={10}>{value.toFixed(1)}</text>)}
      <text x={205} y={190} textAnchor="middle" fontSize={11}>Supplied anomaly-score threshold</text>
    </svg>
    <div className="performance-legend">{series.map(item => <span key={item.key}><i style={{ background: item.color }} />{item.key}</span>)}</div>
    <label>Inspect threshold: {row.threshold.toFixed(2)}
      <input type="range" min={0} max={report.curve.length - 1} step={1} value={Math.min(index, report.curve.length - 1)} onChange={event => setIndex(Number(event.target.value))} />
    </label>
    <p>Scores greater than or equal to {row.threshold.toFixed(2)} are classified as anomalous.</p>
    <div className="metrics-grid">{series.map(item => <div key={item.key}><small>{item.key.toUpperCase()}</small><strong>{percent(row.metrics[item.key])}</strong></div>)}</div>
    <p>TP {row.confusion.tp} · FP {row.confusion.fp} · TN {row.confusion.tn} · FN {row.confusion.fn}</p>
    <details><summary>All threshold values</summary><div className="table-wrap"><table aria-label="Threshold metric values">
      <thead><tr><th>Threshold</th>{series.map(item => <th key={item.key}>{item.key}</th>)}</tr></thead>
      <tbody>{report.curve.map(point => <tr key={point.threshold}><th>{point.threshold.toFixed(2)}</th>{series.map(item => <td key={item.key}>{percent(point.metrics[item.key])}</td>)}</tr>)}</tbody>
    </table></div></details>
  </div>;
}

export default function ThresholdAnalysis({ csvText, columns, name }: { csvText: string; columns: Record<string, string>; name: string }) {
  const [report, setReport] = useState<ThresholdReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const controller = useRef<AbortController | null>(null);
  useEffect(() => {
    controller.current?.abort(); setBusy(false); setReport(null); setError('');
    return () => controller.current?.abort();
  }, [csvText, columns]);
  async function analyze() {
    controller.current?.abort();
    const request = new AbortController(); controller.current = request;
    setBusy(true); setError(''); setReport(null);
    try {
      const response = await fetch('/api/evaluation/thresholds', {
        method: 'POST', signal: request.signal, headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ csv_text: csvText, columns, name }),
      });
      const value = await response.json();
      if (!response.ok) throw new Error(typeof value.detail === 'string' ? value.detail : 'Threshold analysis failed.');
      if (!request.signal.aborted) setReport(value);
    } catch (reason) {
      if (!request.signal.aborted) setError(reason instanceof Error ? reason.message : 'Threshold analysis failed.');
    } finally { if (!request.signal.aborted) setBusy(false); }
  }
  return <section className="panel form-body" aria-label="Supplied score threshold analysis">
    <h2>Analyze supplied scores</h2>
    <p>Use the prediction CSV and column mapping above. A numeric score column and reference labels are required; scores are not generated from labels or responses.</p>
    <button className="button primary" disabled={busy || !csvText || !columns.score || !columns.label} onClick={() => void analyze()}>
      {busy ? 'Calculating thresholds…' : 'Analyze score thresholds'}
    </button>
    {error && <p className="inline-error" role="alert">{error}</p>}
    {report && <ThresholdResults report={report} />}
  </section>;
}
