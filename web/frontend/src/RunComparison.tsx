import React, { useEffect, useRef, useState } from 'react';

type Job = { id: string; dataset: string; created: number; status: string };
type Comparison = {
  left_job: string; right_job: string; dataset: string;
  coverage: { evaluated_pairs: number; shared_ids: number; left_only: number; right_only: number; conflicting_labels: number; missing_labels: number; missing_predictions: number };
  left: { metrics: Record<string, number | null> };
  right: { metrics: Record<string, number | null> };
  metric_deltas_right_minus_left: Record<string, number | null>;
  paired_outcomes: { both_correct: number; both_wrong: number; left_only_correct: number; right_only_correct: number; disagreements: number };
  examples: { disagreements: { sequence_id: string; label: number; left_prediction: number; right_prediction: number }[] };
  interpretation: string;
};
const value = (key: string, metric: number | null) => metric == null ? 'N/A' : key === 'matthews_correlation' ? metric.toFixed(3) : `${(metric * 100).toFixed(1)}%`;
const label = (prediction: number) => prediction === 1 ? 'Anomalous' : 'Normal';

export function ComparisonReport({ report }: { report: Comparison }) {
  return <div aria-label="Paired evaluation report">
    <p className="note">{report.interpretation}</p>
    <div className="metrics-grid">
      <div><small>EVALUATED PAIRS</small><strong>{report.coverage.evaluated_pairs}</strong></div>
      <div><small>DISAGREEMENTS</small><strong>{report.paired_outcomes.disagreements}</strong></div>
      <div><small>CONFLICTING LABELS</small><strong>{report.coverage.conflicting_labels}</strong></div>
    </div>
    <p>Shared identifiers: {report.coverage.shared_ids} · Left only: {report.coverage.left_only} · Right only: {report.coverage.right_only}</p>
    <p>Missing labels: {report.coverage.missing_labels} · Missing predictions: {report.coverage.missing_predictions}</p>
    <div className="table-wrap"><table aria-label="Paired metric differences">
      <thead><tr><th>Metric</th><th>Left</th><th>Right</th><th>Right minus left</th></tr></thead>
      <tbody>{Object.entries(report.metric_deltas_right_minus_left).map(([key, delta]) => <tr key={key}>
        <th>{key.replaceAll('_', ' ')}</th><td>{value(key, report.left.metrics[key])}</td><td>{value(key, report.right.metrics[key])}</td>
        <td>{delta == null ? 'N/A' : key === 'matthews_correlation' ? delta.toFixed(3) : `${delta >= 0 ? '+' : ''}${(delta * 100).toFixed(1)} pp`}</td>
      </tr>)}</tbody>
    </table></div>
    <p>Only left correct: {report.paired_outcomes.left_only_correct} · Only right correct: {report.paired_outcomes.right_only_correct} · Both correct: {report.paired_outcomes.both_correct} · Both wrong: {report.paired_outcomes.both_wrong}</p>
    <h4>Disagreement examples</h4>
    <div className="table-wrap"><table aria-label="Paired disagreement examples">
      <thead><tr><th>Sequence</th><th>Reference</th><th>Left</th><th>Right</th></tr></thead>
      <tbody>{report.examples.disagreements.map(row => <tr key={row.sequence_id}>
        <th>{row.sequence_id}</th><td>{label(row.label)}</td><td>{label(row.left_prediction)}</td><td>{label(row.right_prediction)}</td>
      </tr>)}</tbody>
    </table></div>
    {!report.examples.disagreements.length && <p>No disagreements in the evaluated pairs.</p>}
    <p className="small muted">Examples are capped; the counts and metrics use the complete shared evaluation cohort.</p>
  </div>;
}

export default function RunComparison() {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [left, setLeft] = useState('');
  const [right, setRight] = useState('');
  const [confirmed, setConfirmed] = useState(false);
  const [report, setReport] = useState<Comparison | null>(null);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [refresh, setRefresh] = useState(0);
  const pending = useRef<AbortController | null>(null);
  useEffect(() => () => pending.current?.abort(), []);
  useEffect(() => { pending.current?.abort(); setBusy(false); setReport(null); setConfirmed(false); }, [left, right]);
  useEffect(() => {
    const controller = new AbortController();
    setLoading(true); setError('');
    fetch('/api/evaluation/jobs', { signal: controller.signal }).then(async response => {
      if (!response.ok) throw new Error('Could not load evaluation jobs.');
      return response.json();
    }).then(data => { if (!controller.signal.aborted) setJobs(data.items.filter((job: Job) => job.status === 'completed')); })
      .catch(reason => { if (!controller.signal.aborted) setError(reason.message); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [refresh]);
  const selected = jobs.find(job => job.id === left);
  const candidates = jobs.filter(job => job.id !== left && job.dataset === selected?.dataset);

  async function compare(event: React.FormEvent) {
    event.preventDefault(); pending.current?.abort();
    const controller = new AbortController(); pending.current = controller;
    setBusy(true); setError(''); setReport(null);
    try {
      const response = await fetch('/api/evaluation/compare', {
        method: 'POST', signal: controller.signal, headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ left_job: left, right_job: right, example_limit: 25 }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Comparison failed.');
      if (!controller.signal.aborted) setReport(data);
    } catch (reason) {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : 'Comparison failed.');
    } finally { if (!controller.signal.aborted) setBusy(false); }
  }
  return <section className="panel form-body" aria-label="Compare completed evaluations">
    <div className="row spread"><h2>Compare evaluation runs</h2><button className="button compact" disabled={loading} onClick={() => setRefresh(n => n + 1)}>Refresh completed runs</button></div>
    {loading && <p role="status">Loading completed evaluations…</p>}
    {!loading && jobs.length < 2 && <p>Complete two evaluations of the same input sequences to compare their predictions.</p>}
    <form onSubmit={compare}><div className="mapping-grid">
      <label>Left run<select required value={left} onChange={event => { setLeft(event.target.value); setRight(''); setConfirmed(false); setReport(null); }}>
        <option value="">Choose a completed run</option>{jobs.map(job => <option key={job.id} value={job.id}>{job.dataset} · {job.id.slice(0, 8)} · {new Date(job.created * 1000).toLocaleString()}</option>)}
      </select></label>
      <label>Right run<select required value={right} onChange={event => { setRight(event.target.value); setConfirmed(false); setReport(null); }}>
        <option value="">Choose the same dataset</option>{candidates.map(job => <option key={job.id} value={job.id}>{job.dataset} · {job.id.slice(0, 8)} · {new Date(job.created * 1000).toLocaleString()}</option>)}
      </select></label>
    </div><label><input type="checkbox" checked={confirmed} onChange={event => setConfirmed(event.target.checked)} /> These runs use the same input sequences and identifier mapping.</label>
      <button className="button primary" disabled={busy || !left || !right || !confirmed}>{busy ? 'Comparing…' : 'Compare saved predictions'}</button>
    </form>
    {error && <p className="inline-error" role="alert">{error}</p>}
    {report && <ComparisonReport report={report} />}
  </section>;
}
