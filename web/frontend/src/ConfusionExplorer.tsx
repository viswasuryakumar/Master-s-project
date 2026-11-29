import React, { useEffect, useState } from 'react';

type Outcome = 'all' | 'tp' | 'fp' | 'tn' | 'fn' | 'excluded';
type Counts = Record<Exclude<Outcome, 'all'>, number>;
type ResultRow = {
  sequence_id: string;
  label: number | null;
  prediction: number | null;
  outcome: string;
  response: string;
};
type ResultPage = { items: ResultRow[]; total: number; pages: number; outcome_counts: Counts };
const names: Record<Outcome, string> = {
  all: 'All predictions', tp: 'True positives', fp: 'False positives',
  tn: 'True negatives', fn: 'False negatives', excluded: 'Excluded predictions',
};
const label = (value: number | null) => value == null ? 'Not provided' : value === 1 ? 'Anomalous' : 'Normal';

export function ConfusionMatrix({ counts, selected, onSelect }: {
  counts: Counts; selected: Outcome; onSelect: (outcome: Outcome) => void;
}) {
  function cell(outcome: Exclude<Outcome, 'all' | 'excluded'>) {
    return <td><button className="button compact" aria-pressed={selected === outcome}
      aria-label={`${names[outcome]}: ${counts[outcome]}`} onClick={() => onSelect(outcome)}>
      {outcome.toUpperCase()} · {counts[outcome]}
    </button></td>;
  }
  return <div className="table-wrap">
    <table aria-label="Filter predictions by confusion outcome">
      <caption>Select a cell to inspect matching predictions</caption>
      <thead><tr><th>Reference label</th><th>Predicted anomalous</th><th>Predicted normal</th></tr></thead>
      <tbody><tr><th>Anomalous</th>{cell('tp')}{cell('fn')}</tr>
        <tr><th>Normal</th>{cell('fp')}{cell('tn')}</tr></tbody>
    </table>
    <div className="row">
      <button className="text-button" aria-pressed={selected === 'all'} onClick={() => onSelect('all')}>All predictions</button>
      <button className="text-button" aria-pressed={selected === 'excluded'} onClick={() => onSelect('excluded')}>
        Excluded · {counts.excluded}
      </button>
    </div>
  </div>;
}

export function PredictionRows({ items }: { items: ResultRow[] }) {
  return <div className="table-wrap"><table aria-label="Filtered prediction results">
    <thead><tr><th>Sequence</th><th>Reference</th><th>Prediction</th><th>Outcome</th><th>Generated response</th></tr></thead>
    <tbody>{items.map(item => <tr key={item.sequence_id}>
      <th className="mono">{item.sequence_id}</th><td>{label(item.label)}</td><td>{label(item.prediction)}</td>
      <td>{item.outcome.toUpperCase()}</td><td style={{ overflowWrap: 'anywhere', whiteSpace: 'pre-wrap' }}>{item.response || 'No response text'}</td>
    </tr>)}</tbody>
  </table>{items.length === 0 && <p>No predictions match these filters.</p>}</div>;
}

export default function ConfusionExplorer({ jobId }: { jobId: string }) {
  const [outcome, setOutcome] = useState<Outcome>('all');
  const [query, setQuery] = useState('');
  const [search, setSearch] = useState('');
  const [page, setPage] = useState(1);
  const [data, setData] = useState<ResultPage | null>(null);
  const [counts, setCounts] = useState<Counts | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    setOutcome('all'); setQuery(''); setSearch(''); setPage(1); setCounts(null);
  }, [jobId]);
  useEffect(() => {
    const timer = setTimeout(() => { setSearch(query); setPage(1); }, 250);
    return () => clearTimeout(timer);
  }, [query]);
  useEffect(() => {
    const controller = new AbortController();
    setLoading(true); setError(''); setData(null);
    const parameters = new URLSearchParams({ outcome, search, page: String(page), size: '25' });
    fetch(`/api/evaluation/jobs/${encodeURIComponent(jobId)}/results?${parameters}`, { signal: controller.signal })
      .then(async response => {
        const value = await response.json();
        if (!response.ok) throw new Error(typeof value.detail === 'string' ? value.detail : 'Could not read prediction results.');
        return value as ResultPage;
      })
      .then(value => {
        if (!controller.signal.aborted) { setData(value); setCounts(value.outcome_counts); }
      })
      .catch(reason => {
        if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : 'Could not load predictions.');
      })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [jobId, outcome, search, page, attempt]);

  function select(value: Outcome) { setOutcome(value); setPage(1); }
  return <section className="evaluation-results" aria-label="Prediction error explorer">
    <h3>Inspect classification outcomes</h3>
    <p>Counts cover the complete prediction artifact. Search and pagination filter the rows below.</p>
    {counts && <ConfusionMatrix counts={counts} selected={outcome} onSelect={select} />}
    <div className="filterbar">
      <label>Outcome<select value={outcome} onChange={event => select(event.target.value as Outcome)}>
        {(Object.keys(names) as Outcome[]).map(key => <option key={key} value={key}>{names[key]}</option>)}
      </select></label>
      <label>Search predictions<input type="search" value={query} placeholder="Sequence ID or generated response"
        onChange={event => setQuery(event.target.value)} /></label>
    </div>
    {loading && <p role="status">Loading prediction results…</p>}
    {error && <div className="inline-error" role="alert">{error}
      <button className="text-button" onClick={() => setAttempt(value => value + 1)}>Retry results</button></div>}
    {data && <>
      <p>{names[outcome]} · {data.total} matching sequences</p>
      <PredictionRows items={data.items} />
      <div className="pager"><span>Page {page} of {Math.max(data.pages, 1)}</span><div className="row">
        <button className="button compact" disabled={page <= 1} onClick={() => setPage(value => value - 1)}>Previous</button>
        <button className="button compact" disabled={page >= data.pages} onClick={() => setPage(value => value + 1)}>Next</button>
      </div></div>
    </>}
    <p className="small muted">Excluded rows have a missing reference or prediction. They are not counted as correct or incorrect classifications.</p>
  </section>;
}
