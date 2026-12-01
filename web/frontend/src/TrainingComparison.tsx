import React, { useEffect, useRef, useState } from 'react';

type Epoch = { loss: number; class_token_accuracy: number | null };
type Report = {
  recorded_configuration_matches: boolean;
  different_fields: string[];
  missing_fields: string[];
  interpretation: string;
  configuration: { field: string; left: unknown; right: unknown; status: string }[];
  stages: { stage: string; presence: string; common_epochs: number; last_loss_delta: number | null;
    epochs: { epoch: number; left: Epoch | null; right: Epoch | null; loss_delta: number | null;
      class_token_accuracy_delta: number | null }[] }[];
};
const number = (value: number | null | undefined) => value == null ? 'N/A' : value.toFixed(4);

export function TrainingComparisonResults({ report }: { report: Report }) {
  return <div aria-label="Training comparison results">
    <p className="note">{report.interpretation}</p>
    {!report.recorded_configuration_matches && <p role="alert">Recorded configurations differ or contain missing settings. Interpret loss deltas with care.</p>}
    <details><summary>Recorded configuration</summary><div className="table-wrap"><table aria-label="Training configuration differences">
      <thead><tr><th>Setting</th><th>Left</th><th>Right</th><th>Status</th></tr></thead>
      <tbody>{report.configuration.map(row => <tr key={row.field}><th>{row.field.replaceAll('_', ' ')}</th>
        <td>{JSON.stringify(row.left)}</td><td>{JSON.stringify(row.right)}</td><td>{row.status}</td></tr>)}</tbody>
    </table></div></details>
    {!report.stages.length && <p>Neither history contains recorded training stages.</p>}
    {report.stages.map(stage => <section key={stage.stage}>
      <h3>{stage.stage.replaceAll('_', ' ')}</h3>
      <p>{stage.presence.replaceAll('_', ' ')} · {stage.common_epochs} shared epochs · final-loss delta {number(stage.last_loss_delta)}</p>
      <div className="table-wrap"><table aria-label={`${stage.stage} training differences`}>
        <thead><tr><th>Epoch</th><th>Left loss</th><th>Right loss</th><th>Loss delta</th><th>Training-token accuracy delta</th></tr></thead>
        <tbody>{stage.epochs.map(row => <tr key={row.epoch}><th>{row.epoch}</th>
          <td>{number(row.left?.loss)}</td><td>{number(row.right?.loss)}</td><td>{number(row.loss_delta)}</td>
          <td>{row.class_token_accuracy_delta == null ? 'N/A' : `${(row.class_token_accuracy_delta * 100).toFixed(1)} pp`}</td>
        </tr>)}</tbody>
      </table></div>
    </section>)}
  </div>;
}

export default function TrainingComparison() {
  const [left, setLeft] = useState<File | null>(null);
  const [right, setRight] = useState<File | null>(null);
  const [report, setReport] = useState<Report | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const controller = useRef<AbortController | null>(null);
  useEffect(() => {
    controller.current?.abort(); setBusy(false); setReport(null); setError('');
    return () => controller.current?.abort();
  }, [left, right]);
  async function compare() {
    if (!left || !right) return;
    controller.current?.abort();
    const request = new AbortController(); controller.current = request;
    setBusy(true); setError(''); setReport(null);
    try {
      if (left.size > 1000000 || right.size > 1000000) throw new Error('Each history must be at most 1 MB.');
      const [leftJson, rightJson] = await Promise.all([left.text(), right.text()]);
      if (request.signal.aborted) return;
      const response = await fetch('/api/evaluation/training-comparison', {
        method: 'POST', signal: request.signal, headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ left_json: leftJson, right_json: rightJson }),
      });
      const value = await response.json();
      if (!response.ok) throw new Error(typeof value.detail === 'string' ? value.detail : 'Training comparison failed.');
      if (!request.signal.aborted) setReport(value);
    } catch (reason) {
      if (!request.signal.aborted) setError(reason instanceof Error ? reason.message : 'Training comparison failed.');
    } finally { if (!request.signal.aborted) setBusy(false); }
  }
  return <section className="panel form-body" aria-label="Compare training histories">
    <h2>Compare training histories</h2>
    <p>Choose saved training.json files. This compares recorded training, without starting models.</p>
    <label>Left baseline<input type="file" accept=".json,application/json" onChange={event => setLeft(event.target.files?.[0] ?? null)} /></label>
    <label>Right candidate<input type="file" accept=".json,application/json" onChange={event => setRight(event.target.files?.[0] ?? null)} /></label>
    <button className="button primary" disabled={busy || !left || !right} onClick={() => void compare()}>
      {busy ? 'Comparing training histories…' : 'Compare saved histories'}</button>
    {busy && <p role="status">Reading saved metadata…</p>}
    {error && <p role="alert" className="inline-error">{error}</p>}
    {report && <TrainingComparisonResults report={report} />}
  </section>;
}
