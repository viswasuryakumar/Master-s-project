import React, { useEffect, useState } from 'react';

type Epoch = { epoch: number; loss: number; optimizer_updates: number; target_tokens: number; class_token_accuracy: number | null };
type Stage = { stage: string; status: string; recorded_epochs: number; expected_epochs: number | null; first_loss: number | null; last_loss: number | null; loss_change: number | null; epochs: Epoch[] };
type History = { status: string; total_epochs: number; total_optimizer_updates: number; total_target_tokens: number; stages: Stage[]; interpretation: string };
const loss = (value: number | null) => value == null ? 'N/A' : value.toFixed(4);

export function HistoryReport({ report }: { report: History }) {
  return <div aria-label="Recorded training stages">
    <p className="note">{report.interpretation}</p>
    <p>{report.total_epochs} epochs · {report.total_optimizer_updates} optimizer updates · {report.total_target_tokens} target tokens</p>
    {report.status === 'incomplete' && <p role="alert">The saved history does not contain all configured epochs.</p>}
    {report.stages.length === 0 && <p>No training stages were recorded.</p>}
    {report.stages.map(stage => <details key={stage.stage} open>
      <summary>{stage.stage.replaceAll('_', ' ')} · {stage.status} · {stage.recorded_epochs}/{stage.expected_epochs ?? 'unspecified'} epochs</summary>
      <p>First loss: {loss(stage.first_loss)} · Last loss: {loss(stage.last_loss)} · Change: {loss(stage.loss_change)}</p>
      <div className="table-wrap"><table aria-label={`${stage.stage} epoch history`}>
        <thead><tr><th>Epoch</th><th>Loss</th><th>Class-token accuracy</th><th>Updates</th><th>Target tokens</th></tr></thead>
        <tbody>{stage.epochs.map(epoch => <tr key={epoch.epoch}>
          <th>{epoch.epoch}</th><td>{loss(epoch.loss)}</td><td>{epoch.class_token_accuracy == null ? 'N/A' : `${(epoch.class_token_accuracy * 100).toFixed(1)}%`}</td>
          <td>{epoch.optimizer_updates}</td><td>{epoch.target_tokens}</td>
        </tr>)}</tbody>
      </table></div>
    </details>)}
  </div>;
}

export default function TrainingHistory() {
  const [dataset, setDataset] = useState('Liberty');
  const [report, setReport] = useState<History | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setLoading(true); setReport(null); setError('');
    fetch(`/api/evaluation/training-history?dataset=${encodeURIComponent(dataset)}`, { signal: controller.signal })
      .then(async response => {
        const value = await response.json();
        if (!response.ok) throw new Error(typeof value.detail === 'string' ? value.detail : 'Training history could not be read.');
        return value as History;
      }).then(value => { if (!controller.signal.aborted) setReport(value); })
      .catch(reason => { if (!controller.signal.aborted) setError(reason.message); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [dataset, attempt]);
  return <section className="panel form-body" aria-label="Training history">
    <h2>Training stage history</h2>
    <label>Dataset<select value={dataset} onChange={event => setDataset(event.target.value)}>
      {['BGL', 'HDFS', 'Liberty', 'Thunderbird'].map(name => <option key={name}>{name}</option>)}
    </select></label>
    <button className="button compact" disabled={loading} onClick={() => setAttempt(value => value + 1)}>Refresh training history</button>
    {loading && <p role="status">Reading saved training history…</p>}
    {error && <p className="inline-error" role="alert">{error}</p>}
    {report && <HistoryReport report={report} />}
  </section>;
}
