import React, { useEffect, useRef, useState } from 'react';

type Run = { id: string; dataset: string; seed: number; status: string; expected_epochs: number;
  recorded_epochs: number; optimizer_updates: number; target_tokens: number; issues: string[] };
type Report = { name: string; runs: Run[]; run_count: number; states: Record<string, number>;
  expected_epochs: number; recorded_epochs: number; interpretation: string };

export function SweepProgressResults({ report }: { report: Report }) {
  const [status, setStatus] = useState('all');
  const rows = report.runs.filter(row => status === 'all' || row.status === status);
  return <div aria-label="Saved sweep progress">
    <p className="note">{report.interpretation}</p>
    <p>{report.run_count} planned runs · {report.recorded_epochs} recorded / {report.expected_epochs} planned epochs</p>
    <label>Run state<select value={status} onChange={event => setStatus(event.target.value)}>
      <option value="all">All states</option>{Object.entries(report.states).map(([name, count]) =>
        <option value={name} key={name}>{name.replaceAll('_', ' ')} ({count})</option>)}
    </select></label>
    <div className="table-wrap"><table aria-label="Saved experiment run states">
      <thead><tr><th>Run</th><th>Dataset</th><th>Seed</th><th>State</th><th>Epochs</th><th>Updates</th><th>Target tokens</th><th>Issues</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.id}><th>{row.id}</th><td>{row.dataset}</td><td>{row.seed}</td>
        <td>{row.status.replaceAll('_', ' ')}</td><td>{row.recorded_epochs} / {row.expected_epochs}</td>
        <td>{row.optimizer_updates}</td><td>{row.target_tokens}</td><td>{row.issues.join('; ') || 'None recorded'}</td></tr>)}</tbody>
    </table>{!rows.length && <p>No runs match this state.</p>}</div>
  </div>;
}

export default function SweepProgress() {
  const [plans, setPlans] = useState<string[]>([]);
  const [selected, setSelected] = useState('');
  const [report, setReport] = useState<Report | null>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const request = useRef<AbortController | null>(null);
  useEffect(() => {
    const controller = new AbortController();
    fetch('/api/experiments/plans', { signal: controller.signal }).then(async response => {
      const value = await response.json();
      if (!response.ok) throw new Error(typeof value.detail === 'string' ? value.detail : 'Plans could not be listed.');
      if (!controller.signal.aborted) setPlans(value.items.map((item: { id: string }) => item.id));
    }).catch(reason => { if (!controller.signal.aborted) setError(String(reason.message || reason)); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => { controller.abort(); request.current?.abort(); };
  }, []);
  async function refresh() {
    request.current?.abort();
    const controller = new AbortController(); request.current = controller;
    setBusy(true); setError(''); setReport(null);
    try {
      const response = await fetch(`/api/experiments/plans/${encodeURIComponent(selected)}/progress`, { signal: controller.signal });
      const value = await response.json();
      if (!response.ok) throw new Error(typeof value.detail === 'string' ? value.detail : 'Progress could not be read.');
      if (!controller.signal.aborted) setReport(value);
    } catch (reason) {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : 'Progress could not be read.');
    } finally { if (!controller.signal.aborted) setBusy(false); }
  }
  return <section className="panel form-body" aria-label="Experiment sweep histories">
    <h2>Saved sweep progress</h2><p>Read recorded histories from configured experiment bundles. This does not launch training.</p>
    {loading && <p role="status">Listing experiment bundles…</p>}
    {!loading && !plans.length && <p>No experiment bundles are available.</p>}
    <label>Experiment bundle<select value={selected} onChange={event => {
      request.current?.abort(); setBusy(false); setReport(null); setError(''); setSelected(event.target.value);
    }}><option value="">Select a bundle</option>{plans.map(name => <option key={name}>{name}</option>)}</select></label>
    <button className="button compact" disabled={!selected || busy} onClick={() => void refresh()}>Refresh saved progress</button>
    {busy && <p role="status">Reading saved histories…</p>}
    {error && <p role="alert" className="inline-error">{error}</p>}
    {report && <SweepProgressResults key={selected} report={report} />}
  </section>;
}
