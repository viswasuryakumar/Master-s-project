import React, { useEffect, useRef, useState } from 'react';

type Summary = {
  coverage: { total: number; evaluated: number; excluded: number };
  metrics: Record<string, number | null>;
};
type Group = Summary & { group: string; eligible: boolean; delta_from_overall: Record<string, number | null> };
type Report = {
  groups: Group[];
  overall: Summary;
  ungrouped: Summary;
  group_count: number;
  eligible_groups: number;
  minimum_support: number;
  interpretation: string;
};
const percentage = (value: number | null) => value == null ? 'N/A' : `${(value * 100).toFixed(1)}%`;
const metrics = ['accuracy', 'precision', 'recall', 'f1'];

export function GroupResults({ report }: { report: Report }) {
  const [query, setQuery] = useState('');
  const [sort, setSort] = useState('name');
  const rows = report.groups.filter(row => row.group.toLocaleLowerCase().includes(query.toLocaleLowerCase()));
  rows.sort((a, b) => sort === 'support' ? b.coverage.evaluated - a.coverage.evaluated || a.group.localeCompare(b.group)
    : sort === 'errors' ? (a.metrics.accuracy ?? 2) - (b.metrics.accuracy ?? 2) || a.group.localeCompare(b.group)
      : a.group.localeCompare(b.group));
  return <div aria-label="Group evaluation results">
    <p className="note">{report.interpretation}</p>
    <p>{report.group_count} groups · {report.eligible_groups} meet the minimum of {report.minimum_support} evaluated rows.</p>
    <p>{report.ungrouped.coverage.total} ungrouped records remain included in overall metrics.</p>
    <div className="row wrap">
      <label>Search groups<input type="search" value={query} onChange={event => setQuery(event.target.value)} /></label>
      <label>Sort groups<select value={sort} onChange={event => setSort(event.target.value)}>
        <option value="name">Group name</option><option value="support">Most evaluated</option>
        <option value="errors">Lowest accuracy</option>
      </select></label>
    </div>
    {!report.group_count && <p>No named groups were supplied. Choose a group column in the CSV mapping.</p>}
    {!!report.group_count && <div className="table-wrap"><table aria-label="Metrics by dataset group">
      <thead><tr><th>Group</th><th>Evaluated / total</th><th>Excluded</th>
        {metrics.map(metric => <th key={metric}>{metric}</th>)}<th>Accuracy difference</th><th>Support</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.group}>
        <th>{row.group}</th><td>{row.coverage.evaluated} / {row.coverage.total}</td><td>{row.coverage.excluded}</td>
        {metrics.map(metric => <td key={metric}>{percentage(row.metrics[metric])}</td>)}
        <td>{row.delta_from_overall.accuracy == null ? 'N/A' : `${row.delta_from_overall.accuracy >= 0 ? '+' : ''}${(row.delta_from_overall.accuracy * 100).toFixed(1)} pp`}</td>
        <td>{row.eligible ? 'Meets minimum' : 'Low support'}</td>
      </tr>)}</tbody>
    </table>{!rows.length && <p>No groups match your search.</p>}</div>}
    <p className="small muted">Differences use overall accuracy, including ungrouped rows. Percentage points are not relative percent changes.</p>
  </div>;
}

export default function GroupAnalysis({ csvText, columns, name }: {
  csvText: string; columns: Record<string, string>; name: string;
}) {
  const [minimum, setMinimum] = useState(5);
  const [report, setReport] = useState<Report | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const controller = useRef<AbortController | null>(null);
  useEffect(() => {
    controller.current?.abort(); setReport(null); setBusy(false); setError('');
    return () => controller.current?.abort();
  }, [csvText, columns, minimum, name]);
  async function analyze() {
    controller.current?.abort();
    const request = new AbortController(); controller.current = request;
    setBusy(true); setError(''); setReport(null);
    try {
      const response = await fetch('/api/evaluation/groups', {
        method: 'POST', signal: request.signal, headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ csv_text: csvText, columns, name, minimum_support: minimum }),
      });
      const value = await response.json();
      if (!response.ok) throw new Error(typeof value.detail === 'string' ? value.detail : 'Group analysis failed.');
      if (!request.signal.aborted) setReport(value);
    } catch (reason) {
      if (!request.signal.aborted) setError(reason instanceof Error ? reason.message : 'Group analysis failed.');
    } finally {
      if (!request.signal.aborted) setBusy(false);
    }
  }
  return <section className="panel form-body" aria-label="Dataset group analysis">
    <h2>Evaluate dataset groups</h2>
    <p>Compare saved predictions across the supplied group column. No models are loaded.</p>
    <label>Minimum evaluated rows per group<input type="number" min={1} max={100000} step={1} value={minimum}
      onChange={event => setMinimum(Number(event.target.value))} /></label>
    <button className="button primary" disabled={busy || !csvText || !columns.group || !Number.isInteger(minimum) || minimum < 1 || minimum > 100000}
      onClick={() => void analyze()}>{busy ? 'Analyzing groups…' : 'Analyze dataset groups'}</button>
    {error && <p className="inline-error" role="alert">{error}</p>}
    {report && <GroupResults report={report} />}
  </section>;
}
