import SweepProgress from './SweepProgress';
import TrainingComparison from './TrainingComparison';
import GroupAnalysis from './GroupAnalysis';
import TrainingHistory from './TrainingHistory';
import ThresholdAnalysis from './ThresholdAnalysis';
import RunComparison from './RunComparison';
import EvaluationJobs from './EvaluationJobs';
import ModelReadiness from './ModelReadiness';
import React, { useEffect, useRef, useState } from 'react';
import Papa from 'papaparse';

type Mapping = Record<'identifier' | 'label' | 'prediction' | 'response' | 'score' | 'group', string>;
type Report = {
  name: string;
  coverage: { total: number; evaluated: number; excluded: number; unlabeled: number; abstained: number };
  confusion: { tp: number; fp: number; tn: number; fn: number };
  metrics: Record<string, number | null>;
};
const defaults: Mapping = { identifier: 'sequence_index', label: 'label', prediction: 'prediction', response: 'response', score: 'score', group: 'group' };
const labels: Record<keyof Mapping, string> = {
  identifier: 'Sequence identifier', label: 'Reference label', prediction: 'Predicted label',
  response: 'Generated response', score: 'Supplied score', group: 'Dataset group',
};

export function EvaluationResults({ report }: { report: Report }) {
  function download() {
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }));
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `${report.name.replace(/[^a-z0-9_-]/gi, '_') || 'evaluation'}.json`;
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 0);
  }
  return <section className="panel evaluation-results" aria-label="Evaluation report">
    <div className="panel-heading"><div><h2>{report.name}</h2><p>Calculated from uploaded predictions and reference labels.</p></div>
      <button className="button compact" onClick={download}>Download JSON</button></div>
    <div className="metrics-grid">
      <div><small>TOTAL SEQUENCES</small><strong>{report.coverage.total}</strong></div>
      <div><small>EVALUATED</small><strong>{report.coverage.evaluated}</strong></div>
      <div><small>EXCLUDED</small><strong>{report.coverage.excluded}</strong></div>
    </div>
    <p className="note">{report.coverage.unlabeled} missing reference labels · {report.coverage.abstained} missing predictions.
      A sequence missing both is excluded only once.</p>
    <div className="evaluation-columns">
      <div className="table-wrap"><table aria-label="Confusion counts">
        <caption>Reference labels versus predictions</caption>
        <thead><tr><th>Reference</th><th>Predicted anomalous</th><th>Predicted normal</th></tr></thead>
        <tbody>
          <tr><th>Anomalous</th><td>TP {report.confusion.tp}</td><td>FN {report.confusion.fn}</td></tr>
          <tr><th>Normal</th><td>FP {report.confusion.fp}</td><td>TN {report.confusion.tn}</td></tr>
        </tbody>
      </table></div>
      <div className="table-wrap"><table aria-label="Evaluation metrics">
        <thead><tr><th>Metric</th><th>Value</th></tr></thead>
        <tbody>{Object.entries(report.metrics).map(([key, value]) => <tr key={key}>
          <th>{key.replaceAll('_', ' ')}</th>
          <td>{value == null ? 'N/A' : key === 'matthews_correlation' ? value.toFixed(3) : `${(value * 100).toFixed(1)}%`}</td>
        </tr>)}</tbody>
      </table></div>
    </div>
    <p className="small muted">N/A means the metric has an undefined denominator. Missing predictions are not classified as normal.</p>
  </section>;
}

export default function EvaluationWorkspace() {
  const [name, setName] = useState('Evaluation report');
  const [text, setText] = useState('');
  const [filename, setFilename] = useState('');
  const [headers, setHeaders] = useState<string[]>([]);
  const [mapping, setMapping] = useState<Mapping>(defaults);
  const [report, setReport] = useState<Report | null>(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const request = useRef<AbortController | null>(null);
  const fileVersion = useRef(0);
  useEffect(() => () => { request.current?.abort(); fileVersion.current += 1; }, []);

  async function read(file: File) {
    const version = ++fileVersion.current;
    request.current?.abort();
    setBusy(false); setReport(null); setError(''); setText(''); setHeaders([]);
    try {
      if (file.size > 4000000) throw new Error('Choose a CSV file smaller than 4 MB.');
      const content = await file.text();
      if (version !== fileVersion.current) return;
      const parsed = Papa.parse<Record<string, string>>(content, { header: true, preview: 1, skipEmptyLines: true });
      const columns = parsed.meta.fields || [];
      if (!columns.length) throw new Error('The file needs a CSV header.');
      const find = (choices: string[], fallback = '') => columns.find(column => choices.includes(column.toLowerCase())) || fallback;
      setMapping({
        identifier: find(['sequence_index', 'sequence_id', 'id']),
        label: find(['label', 'ground_truth', 'truth']),
        prediction: find(['prediction', 'predicted_label', 'guess']),
        response: find(['response']), score: find(['score', 'confidence']), group: find(['group', 'profile', 'dataset']),
      });
      setText(content); setHeaders(columns); setFilename(file.name);
      setName(file.name.replace(/\.csv$/i, '') || 'Evaluation report');
    } catch (reason) {
      if (version === fileVersion.current) setError(reason instanceof Error ? reason.message : 'Could not read the file.');
    }
  }

  async function submit(event: React.FormEvent) {
    event.preventDefault();
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setBusy(true); setError(''); setReport(null);
    try {
      const response = await fetch('/api/evaluation/reports', {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: controller.signal,
        body: JSON.stringify({ name, csv_text: text, columns: mapping }),
      });
      const value = await response.json();
      if (!response.ok) throw new Error(typeof value.detail === 'string' ? value.detail : 'Check the CSV format and column selections.');
      if (!controller.signal.aborted) setReport(value);
    } catch (reason) {
      if (!controller.signal.aborted) setError(reason instanceof Error ? reason.message : 'Report request failed.');
    } finally {
      if (!controller.signal.aborted) setBusy(false);
    }
  }

  return <div className="evaluation-workspace">
    <ModelReadiness />
    <EvaluationJobs />
    <RunComparison />
    <TrainingHistory />
    <TrainingComparison />
    <SweepProgress />
    <section className="panel">
      <div className="panel-heading"><div><h2>Evaluate saved predictions</h2>
        <p>Upload exported predictions to calculate metrics. This view does not load or run models.</p></div></div>
      <form className="form-body" onSubmit={submit}>
        <label>Prediction CSV<input type="file" accept=".csv,text/csv" onChange={event => {
          const file = event.target.files?.[0]; if (file) void read(file);
        }} /></label>
        {filename && text && <p className="small muted">Selected: {filename}</p>}
        <label>Report name<input value={name} maxLength={100} required onChange={event => setName(event.target.value)} /></label>
        {headers.length > 0 && <fieldset><legend>Map CSV columns</legend><div className="mapping-grid">
          {(Object.keys(labels) as (keyof Mapping)[]).map(key => <label key={key}>{labels[key]}
            <select value={mapping[key]} required={['identifier', 'label', 'prediction'].includes(key)}
              onChange={event => setMapping(previous => ({ ...previous, [key]: event.target.value }))}>
              <option value="">Not supplied</option>
              {headers.map(header => <option key={header} value={header}>{header}</option>)}
            </select>
          </label>)}
        </div></fieldset>}
        <p className="note">Labels accept 0/1 or normal/anomalous. Empty labels and predictions remain missing.
          Supplied scores are optional; they are not inferred from generated text.</p>
        {error && <div className="inline-error" role="alert">{error}</div>}
        <button className="button primary" disabled={busy || !text || !mapping.identifier || !mapping.label || !mapping.prediction}>
          {busy ? 'Calculating report…' : 'Calculate evaluation report'}
        </button>
        {busy && <p role="status">Processing saved prediction records…</p>}
      </form>
    </section>
    {report && <EvaluationResults report={report} />}
    <GroupAnalysis csvText={text} columns={mapping} name={name} />
    <ThresholdAnalysis csvText={text} columns={mapping} name={name} />
  </div>;
}
